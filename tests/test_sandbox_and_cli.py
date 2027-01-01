"""Unit tests untuk SandboxRunner, CTF file tools, auto-retry agent, dan CLI."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from typer.testing import CliRunner

from ciphermind.agent.orchestrator import AgentOrchestrator
from ciphermind.agent.tools import build_default_registry
from ciphermind.cli import app
from ciphermind.core.codec import encode_base64, rot13
from ciphermind.providers.base import LLMProvider, LLMResponse, ToolCall
from ciphermind.sandbox.runner import SandboxRunner

runner = CliRunner()


def test_sandbox_executes_valid_script_and_extracts_flag() -> None:
    """Sandbox harus menjalankan skrip valid, menangkap stdout, dan mengekstrak CTF{...}."""
    sbx = SandboxRunner(timeout_seconds=5)
    code = "print('hitung:', 2 + 2)\nprint('CTF{sandbox_ok_123}')"
    res = sbx.run(code)

    assert res.success is True
    assert res.exit_code == 0
    assert "hitung: 4" in res.stdout
    assert res.extracted_flag == "CTF{sandbox_ok_123}"
    assert res.timed_out is False


def test_sandbox_default_timeout_is_60_seconds() -> None:
    """Sandbox harus memberi waktu cukup untuk komputasi solver matematika."""
    assert SandboxRunner().timeout_seconds == 60


def test_sandbox_enforces_timeout() -> None:
    """Skrip infinite loop harus dihentikan paksa saat melewati batas timeout."""
    sbx = SandboxRunner(timeout_seconds=1)
    res = sbx.run("while True:\n    pass")

    assert res.success is False
    assert res.timed_out is True
    assert "TimeoutError" in res.stderr


def test_sandbox_blocks_dangerous_imports_and_calls() -> None:
    """Kebijakan keamanan statis harus memblokir modul/fungsi sistem berbahaya."""
    sbx = SandboxRunner(timeout_seconds=5)

    res_sub = sbx.run("import subprocess\nsubprocess.run(['ls'])")
    assert res_sub.success is False
    assert res_sub.blocked_reason is not None
    assert "subprocess" in res_sub.blocked_reason

    res_os = sbx.run("import os\nos.system('id')")
    assert res_os.success is False
    assert res_os.blocked_reason is not None
    assert "os.system" in res_os.blocked_reason


def test_sandbox_isolates_environment_variables(monkeypatch) -> None:
    """API key di environment host tidak boleh bocor ke dalam proses sandbox."""
    monkeypatch.setenv("CIPHERMIND_API_KEY", "super-secret-host-key")
    sbx = SandboxRunner(timeout_seconds=5)
    res = sbx.run("import os\nprint('KEY=' + os.environ.get('CIPHERMIND_API_KEY', 'MISSING'))")

    assert res.success is True
    assert "KEY=MISSING" in res.stdout


def test_ctf_file_tools_and_path_traversal_guard(tmp_path: Path) -> None:
    """read_ctf_file harus bisa membaca file lokal tetapi menolak path traversal."""
    (tmp_path / "chall.py").write_text("e = 3\n", encoding="utf-8")
    registry = build_default_registry(workspace_dir=tmp_path)

    listed = json.loads(registry.execute("list_ctf_files", {}))
    assert listed["ok"] is True
    assert "chall.py" in listed["result"]["files"]

    read_ok = json.loads(registry.execute("read_ctf_file", {"filename": "chall.py"}))
    assert read_ok["ok"] is True
    assert "e = 3" in read_ok["result"]["content"]

    traversal = json.loads(registry.execute("read_ctf_file", {"filename": "../etc/passwd"}))
    assert traversal["ok"] is False
    assert "di luar direktori" in traversal["error"]


class _RetryScriptedProvider(LLMProvider):
    """Mock provider yang sengaja membuat bug di skrip ke-1 lalu memperbaikinya di iterasi ke-2."""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages, tools=None, temperature=0.1) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="try_1",
                        name="run_python_solver",
                        arguments={"code": "print(1 / 0)"},
                    )
                ]
            )
        if self.calls == 2:
            assert any("ZeroDivisionError" in m.content for m in messages if m.role == "tool")
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="try_2",
                        name="run_python_solver",
                        arguments={"code": "print('CTF{auto_retry_works}')"},
                    )
                ]
            )
        return LLMResponse(content="Berhasil memperbaiki skrip! Flag: CTF{auto_retry_works}")


def test_agent_auto_retry_on_sandbox_error(tmp_path: Path) -> None:
    """Agent harus membaca stderr dari sandbox dan melakukan auto-retry hingga berhasil."""
    registry = build_default_registry(workspace_dir=tmp_path)
    orchestrator = AgentOrchestrator(provider=_RetryScriptedProvider(), registry=registry)
    result = orchestrator.run("Pecahkan tantangan CTF.")

    assert result.success is True
    assert result.iterations == 3
    assert result.extracted_flag == "CTF{auto_retry_works}"


def test_cli_scan_string_and_file(tmp_path: Path) -> None:
    """Perintah `ciphermind scan` harus berjalan untuk input string maupun file."""
    res_str = runner.invoke(app, ["scan", "5d41402abc4b2a76b9719d911017c592"])
    assert res_str.exit_code == 0
    assert "MD5" in res_str.stdout
    assert "Layers Peeled" not in res_str.stdout

    sample_file = tmp_path / "encoded.txt"
    sample_file.write_text("Q1RGe2NsaV9zY2FuX29rfQ==", encoding="utf-8")
    res_file = runner.invoke(app, ["scan", str(sample_file)])
    assert res_file.exit_code == 0
    assert "Base64" in res_file.stdout
    assert "Layers Peeled" in res_file.stdout
    assert "base64" in res_file.stdout
    assert "CTF{cli_scan_ok}" in res_file.stdout


def test_hardware_telemetry_reads_cpu_and_nvidia_smi() -> None:
    """Telemetry memakai data CPU lokal dan pemanggilan nvidia-smi fixed-args."""
    with (
        patch("ciphermind.cli.Path.read_text", return_value="model name : Test CPU\n"),
        patch(
            "ciphermind.cli.subprocess.run",
            return_value=SimpleNamespace(
                returncode=0,
                stdout="Test GPU, 128, 4096\n",
            ),
        ) as run,
    ):
        from ciphermind.cli import _get_hardware_telemetry

        cpu, gpu = _get_hardware_telemetry()

    assert cpu == "Test CPU"
    assert gpu == "Test GPU (VRAM 128/4096 MB)"
    assert run.call_args.args[0][0] == "nvidia-smi"
    assert run.call_args.kwargs["timeout"] <= 10


def test_cli_solve_with_mocked_provider(tmp_path: Path) -> None:
    """Perintah `ciphermind solve` harus memanggil AgentOrchestrator dan menampilkan flag."""
    chall_file = tmp_path / "chall.txt"
    chall_file.write_text("Q1RGe2NsaV9zb2x2ZV9va30=", encoding="utf-8")

    class _DoneProvider(LLMProvider):
        def chat(self, messages, tools=None, temperature=0.1) -> LLMResponse:
            return LLMResponse(content="Verified flag found: CTF{cli_solve_ok}")

    with patch("ciphermind.cli.create_provider", return_value=_DoneProvider()):
        res = runner.invoke(app, ["solve", str(chall_file)])

    assert res.exit_code == 0
    assert "CTF{cli_solve_ok}" in res.stdout


def test_cli_solve_inlines_small_utf8_file_in_initial_prompt(tmp_path: Path) -> None:
    """solve harus menyertakan isi file UTF-8 kecil tanpa meminta model membacanya dulu."""
    challenge = tmp_path / "small.txt"
    challenge.write_text("ciphertext: UNIQUE_FILE_CONTENT", encoding="utf-8")

    class _PromptProvider(LLMProvider):
        prompt = ""

        def chat(self, messages, tools=None, temperature=0.1) -> LLMResponse:
            if not self.prompt:
                self.prompt = messages[-1].content
            return LLMResponse(content="No flag found.")

    mock_provider = _PromptProvider()
    with patch("ciphermind.cli.create_provider", return_value=mock_provider):
        result = runner.invoke(app, ["solve", str(challenge)])

    assert result.exit_code == 0
    assert "UNIQUE_FILE_CONTENT" in mock_provider.prompt
    assert "The complete contents of challenge file" in mock_provider.prompt
    assert "run_python_solver" in mock_provider.prompt
    assert "sympy.factorint" in mock_provider.prompt
    assert "list_ctf_files" not in mock_provider.prompt
    assert "read_ctf_file" not in mock_provider.prompt


def test_cli_solve_adds_hint_at_start_of_initial_prompt() -> None:
    """--hint/-H harus ditambahkan sebagai konteks utama sebelum deskripsi target."""
    hint = "Referensi RFC 6238 dan panjang ciphertext yang tidak lazim."
    target_hash = hashlib.sha256(b"not in fixed dictionary").hexdigest()

    class _PromptProvider(LLMProvider):
        prompt = ""

        def chat(self, messages, tools=None, temperature=0.1) -> LLMResponse:
            if not self.prompt:
                self.prompt = messages[-1].content
            return LLMResponse(content="No flag found.")

    mock_provider = _PromptProvider()
    with patch("ciphermind.cli.create_provider", return_value=mock_provider):
        result = runner.invoke(
            app,
            ["solve", target_hash, "-H", hint, "--max-iterations", "1"],
        )

    assert result.exit_code == 0
    assert mock_provider.prompt.startswith(f"Primary context from the user (--hint):\n{hint}")
    assert target_hash in mock_provider.prompt


def test_cli_hash_short_circuit_solves_known_local_wordlist_hash() -> None:
    """Hash dalam wordlist lokal harus selesai tanpa memanggil LLM."""
    digest = hashlib.sha256(b"ctf").hexdigest()

    with patch(
        "ciphermind.cli.create_provider",
        side_effect=AssertionError("Hash short-circuit must skip the LLM"),
    ):
        result = runner.invoke(app, ["solve", digest])

    assert result.exit_code == 0
    assert "SOLVED" in result.stdout
    assert "0 iterations" in result.stdout
    assert "SHA-256 hash matched the local wordlist: ctf" in result.stdout


def test_cli_hash_short_circuit_stops_when_local_wordlist_has_no_match() -> None:
    """Hash yang tidak cocok harus selesai sebagai UNSOLVED tanpa memanggil LLM."""
    digest = hashlib.sha256(b"not in fixed dictionary").hexdigest()

    with patch(
        "ciphermind.cli.create_provider",
        side_effect=AssertionError("Unknown one-way hash must not reach the LLM"),
    ):
        result = runner.invoke(app, ["solve", digest])

    assert result.exit_code == 0
    assert "UNSOLVED (Hash Not Found in Wordlist)" in result.stdout
    assert "0 iterations" in result.stdout
    assert "Hash Not Found in Wordlist" in result.stdout


def test_cli_solve_adds_deterministic_prepass_to_initial_prompt() -> None:
    """solve harus menyertakan hasil kupasan Base64/wrapper sebelum panggilan LLM."""
    plaintext = "Prepass plaintext"
    target = encode_base64(f"b'{rot13(plaintext)}'")

    class _PromptProvider(LLMProvider):
        prompt = ""

        def chat(self, messages, tools=None, temperature=0.1) -> LLMResponse:
            if not self.prompt:
                self.prompt = messages[-1].content
            return LLMResponse(content="No flag found.")

    mock_provider = _PromptProvider()
    with patch("ciphermind.cli.create_provider", return_value=mock_provider):
        result = runner.invoke(app, ["solve", target])

    assert result.exit_code == 0
    assert "Steps: base64 -> strip_byte_wrapper" in mock_provider.prompt
    assert f"Decoded text: {rot13(plaintext)}" in mock_provider.prompt


def test_cli_solve_preprocesses_single_file_content(tmp_path: Path) -> None:
    """solve harus menjalankan pra-pemrosesan pada isi file tunggal UTF-8."""
    plaintext = "File prepass"
    challenge = tmp_path / "challenge.txt"
    challenge.write_text(encode_base64(f"b'{rot13(plaintext)}'"), encoding="utf-8")

    class _PromptProvider(LLMProvider):
        prompt = ""

        def chat(self, messages, tools=None, temperature=0.1) -> LLMResponse:
            if not self.prompt:
                self.prompt = messages[-1].content
            return LLMResponse(content="No flag found.")

    mock_provider = _PromptProvider()
    with patch("ciphermind.cli.create_provider", return_value=mock_provider):
        result = runner.invoke(app, ["solve", str(challenge)])

    assert result.exit_code == 0
    assert "Steps: base64 -> strip_byte_wrapper" in mock_provider.prompt
    assert f"Decoded text: {rot13(plaintext)}" in mock_provider.prompt


def test_cli_solve_skips_llm_and_exports_writeup_when_prepass_finds_flag(
    tmp_path: Path,
) -> None:
    """Flag resmi dari pre-pass harus langsung dilaporkan dengan nol iterasi LLM."""
    flag = "CTF{direct_prepass}"
    target = encode_base64(f"b'{rot13(flag)}'")
    writeup = tmp_path / "writeup.md"

    with patch(
        "ciphermind.cli.create_provider",
        side_effect=AssertionError("LLM provider must not be created for solved pre-pass"),
    ):
        result = runner.invoke(app, ["solve", target, "--writeup", str(writeup)])

    assert result.exit_code == 0
    assert "SOLVED" in result.stdout
    assert "0 iterations" in result.stdout
    assert flag in result.stdout
    assert "Resolution steps:" in result.stdout
    assert writeup.is_file()
    report = writeup.read_text(encoding="utf-8")
    assert flag in report
    assert "not used; deterministic pre-pass" in report


def test_cli_solve_skips_llm_when_math_prepass_finds_flag() -> None:
    """Plaintext RSA hasil auto-solver harus bisa menyelesaikan solve tanpa LLM."""
    p, q, exponent = 1_000_000_007, 1_000_000_009, 17
    modulus = p * q
    plaintext = b"CTF{a}"
    message = int.from_bytes(plaintext, "big")
    ciphertext = pow(message, exponent, modulus)
    target = f"n={modulus} e={exponent} ct={ciphertext}"

    with patch(
        "ciphermind.cli.create_provider",
        side_effect=AssertionError("LLM provider must not be created for solved pre-pass"),
    ):
        result = runner.invoke(app, ["solve", target])

    assert result.exit_code == 0
    assert "SOLVED" in result.stdout
    assert "0 iterations" in result.stdout
    assert plaintext.decode("ascii") in result.stdout
