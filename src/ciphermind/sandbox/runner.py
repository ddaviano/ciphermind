"""Subprocess sandbox runner untuk mengeksekusi skrip solver Python yang dihasilkan AI.

Mekanisme isolasi dan keamanan dasar yang diterapkan:
1. Direktori sementara terpisah (tempfile.TemporaryDirectory) per eksekusi.
2. Environment variables minimal (hanya PATH & locale) agar API key host tidak bocor.
3. Batas waktu eksekusi (default 60 detik) dengan penghentian paksa jika timeout.
4. Batas resource OS pada Linux (RLIMIT_CPU dan RLIMIT_FSIZE).
5. Guard statis berbasis AST untuk memblokir import modul jaringan/sistem berbahaya.
"""

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pydantic import BaseModel, Field

_CTF_FLAG_RE = re.compile(r"CTF\{[A-Za-z0-9_!@#$%^&*()+=\-.:;/?]+\}")

_BLOCKED_MODULES: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "aiohttp",
        "shutil",
        "ctypes",
        "multiprocessing",
        "pty",
        "fcntl",
    }
)

_BLOCKED_OS_ATTRS: frozenset[str] = frozenset(
    {"system", "popen", "spawnl", "spawnlp", "execv", "execl", "fork", "kill"}
)


class SandboxResult(BaseModel):
    """Hasil eksekusi satu skrip Python di dalam sandbox."""

    success: bool = Field(..., description="True jika exit_code == 0 dan tidak timeout/diblokir.")
    exit_code: int = Field(..., description="Exit code proses Python (-1 jika timeout/diblokir).")
    stdout: str = Field(default="", description="Keluaran standar (stdout) yang ditangkap.")
    stderr: str = Field(default="", description="Keluaran error (stderr) yang ditangkap.")
    timed_out: bool = Field(default=False, description="True jika melebihi batas timeout.")
    duration_seconds: float = Field(..., description="Durasi eksekusi dalam detik.")
    blocked_reason: str | None = Field(
        default=None, description="Alasan penolakan jika gagal pemeriksaan keamanan statis."
    )
    extracted_flag: str | None = Field(
        default=None, description="Pola CTF{...} yang ditemukan di stdout jika ada."
    )


def _check_static_safety(code: str) -> str | None:
    """Memeriksa AST skrip Python untuk mendeteksi import atau panggilan sistem berbahaya.

    Mengembalikan pesan alasan jika diblokir, atau None jika aman dijalankan.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg in _BLOCKED_MODULES:
                    return f"Import modul '{root_pkg}' diblokir oleh kebijakan sandbox."
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_pkg = node.module.split(".")[0]
            if root_pkg in _BLOCKED_MODULES:
                return f"Import dari modul '{root_pkg}' diblokir oleh kebijakan sandbox."
        elif isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr in _BLOCKED_OS_ATTRS
            ):
                return f"Pemanggilan 'os.{node.attr}' diblokir oleh kebijakan sandbox."
    return None


def _truncate(text: str, limit: int) -> str:
    """Memotong output yang terlalu panjang agar tidak memenuhi context window LLM."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [terpotong, total {len(text)} karakter]"


def _apply_resource_limits(cpu_seconds: int) -> None:
    """Menerapkan batas CPU dan ukuran file output pada child process (Linux/POSIX)."""
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        max_file_bytes = 10 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))
    except Exception:
        pass


class SandboxRunner:
    """Menjalankan skrip Python solver di subprocess terisolasi dengan batas waktu."""

    def __init__(
        self,
        timeout_seconds: int = 60,
        max_output_chars: int = 16000,
        enforce_safety_guard: bool = True,
        python_executable: str | None = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars
        self.enforce_safety_guard = enforce_safety_guard
        self.python_executable = python_executable or sys.executable

    def run(self, code: str, read_only_dir: str | Path | None = None) -> SandboxResult:
        """Menulis kode ke file sementara dan mengeksekusinya di subprocess terisolasi.

        Args:
            code: Kode sumber Python yang akan dijalankan.
            read_only_dir: Direktori challenge opsional; file di dalamnya disalin ke
                direktori sementara agar skrip dapat membacanya tanpa memodifikasi file asli.
        """
        start = time.perf_counter()

        if self.enforce_safety_guard:
            blocked = _check_static_safety(code)
            if blocked:
                return SandboxResult(
                    success=False,
                    exit_code=-1,
                    stderr=blocked,
                    duration_seconds=round(time.perf_counter() - start, 4),
                    blocked_reason=blocked,
                )

        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        with tempfile.TemporaryDirectory(prefix="ciphermind_sbx_") as tmp_dir:
            tmp_path = Path(tmp_dir)

            if read_only_dir is not None:
                src_dir = Path(read_only_dir)
                if src_dir.is_dir():
                    for item in src_dir.iterdir():
                        if item.is_file() and item.stat().st_size <= 2 * 1024 * 1024:
                            shutil.copy2(item, tmp_path / item.name)

            script_path = tmp_path / "solver.py"
            script_path.write_text(code, encoding="utf-8")

            preexec = (
                (lambda: _apply_resource_limits(self.timeout_seconds + 1))
                if os.name == "posix"
                else None
            )

            try:
                proc = subprocess.run(
                    [self.python_executable, str(script_path)],
                    cwd=str(tmp_path),
                    env=safe_env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    preexec_fn=preexec,
                )
                duration = round(time.perf_counter() - start, 4)
                stdout = _truncate(proc.stdout, self.max_output_chars)
                stderr = _truncate(proc.stderr, self.max_output_chars)
                flag_match = _CTF_FLAG_RE.search(stdout)
                extracted = (
                    flag_match.group(0)
                    if flag_match and flag_match.group(0) != "CTF{...}"
                    else None
                )

                return SandboxResult(
                    success=proc.returncode == 0,
                    exit_code=proc.returncode,
                    stdout=stdout,
                    stderr=stderr,
                    timed_out=False,
                    duration_seconds=duration,
                    extracted_flag=extracted,
                )
            except subprocess.TimeoutExpired as exc:
                duration = round(time.perf_counter() - start, 4)
                raw_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                raw_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                return SandboxResult(
                    success=False,
                    exit_code=-1,
                    stdout=_truncate(raw_out, self.max_output_chars),
                    stderr=_truncate(
                        f"TimeoutError: Eksekusi melebihi batas {self.timeout_seconds} detik.\n{raw_err}",
                        self.max_output_chars,
                    ),
                    timed_out=True,
                    duration_seconds=duration,
                )
