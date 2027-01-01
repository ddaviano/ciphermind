"""Antarmuka Command Line Interface (CLI) CipherMind bergaya Monochrome Unix.

Menyediakan dua perintah utama:
- `scan`: Analisis deterministik cepat (entropi & deteksi hash/encoding) tanpa LLM.
- `solve`: Agen AI otonom (ReAct + Sandbox) untuk mendekode atau memecahkan file CTF.
"""

import csv
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from ciphermind.agent.orchestrator import (
    AgentOrchestrator,
    AgentResult,
    AgentStep,
    _extract_flag,
)
from ciphermind.agent.tools import build_default_registry
from ciphermind.config import create_provider, load_settings
from ciphermind.core.auto_crypto import try_auto_solve_math
from ciphermind.core.codec import peel_encoding_layers
from ciphermind.core.detector import detect_all
from ciphermind.core.entropy import analyze_entropy
from ciphermind.core.hasher import lookup_hash_wordlist
from ciphermind.core.writeup import export_writeup

app = typer.Typer(
    name="ciphermind",
    help="CipherMind Agent: Hybrid Deterministic + AI CTF Cryptography Toolkit.",
    add_completion=False,
)
console = Console(highlight=False)

_DIVIDER = "─" * 64


def _get_hardware_telemetry() -> tuple[str, str]:
    """Ambil identitas CPU dan telemetry GPU tanpa dependensi eksternal."""
    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip().lower() in {"model name", "hardware"}:
                cpu_model = value.strip()
                if cpu_model:
                    break
    except (OSError, UnicodeError):
        pass
    cpu_model = cpu_model or platform.processor() or platform.machine() or "Unknown CPU"

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=1.5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return cpu_model, "CPU Only"

    if result.returncode != 0:
        return cpu_model, "CPU Only"
    gpu_entries = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) >= 3:
            name, used, total = (value.strip() for value in row[:3])
            gpu_entries.append(f"{name} (VRAM {used}/{total} MB)")
    return cpu_model, " | ".join(gpu_entries) if gpu_entries else "CPU Only"


def _print_banner() -> tuple[str, str]:
    """Ambil informasi hardware untuk metadata writeup tanpa mencetak banner duplikat."""
    return _get_hardware_telemetry()


def _print_header(section_title: str) -> None:
    console.print(f"[dim white]{_DIVIDER}[/dim white]")
    console.print("[bold white]    .---.---.[/bold white]      [bold white]C I P H E R M I N D[/bold white]")
    console.print("[white]   ( (  |  ) )[/white]     [dim white]HYBRID CRYPTOGRAPHY & REASONING SUITE[/dim white]")
    console.print("[white]   ( (  |  ) )[/white]     [dim white]─────────────────────────────────────[/dim white]")
    console.print("[bold white]    '---'---'[/bold white]      [dim white]Autonomous ReAct & Deterministic Engine[/dim white]")
    console.print(f"[dim white]{_DIVIDER}[/dim white]")
    console.print(f"[bold white]{section_title}[/bold white]")

@app.command()
def scan(
    target: Annotated[
        str,
        typer.Argument(help="String ciphertext/hash atau path ke file teks yang akan dipindai."),
    ],
) -> None:
    """Memindai entropi dan pola hash/encoding secara deterministik (tanpa LLM)."""
    
    target_path = Path(target)
    if target_path.is_file():
        raw_text = target_path.read_text(encoding="utf-8", errors="replace").strip()
        source_label = str(target_path)
    else:
        raw_text = target.strip()
        source_label = "stdin/string"

    report = analyze_entropy(raw_text)
    detections = detect_all(raw_text)

    _print_header("[CIPHERMIND // SCAN]")
    console.print(f"[dim white]Source          :[/dim white] [white]{source_label}[/white]")
    console.print(
        f"[dim white]Length          :[/dim white] [white]{report.distribution.total_length} chars[/white] "
        f"[dim]({report.distribution.unique_count} unique)[/dim]"
    )
    console.print(
        f"[dim white]Shannon Entropy :[/dim white] [white]{report.shannon_entropy:.4f} bits/symbol[/white] "
        f"[dim](norm={report.normalized_entropy:.4f}, level={report.classification})[/dim]"
    )
    console.print(
        f"[dim white]Printable Ratio :[/dim white] [white]{report.distribution.printable_ratio:.2%}[/white]"
    )
    console.print(f"[dim white]{_DIVIDER}[/dim white]")

    if not detections:
        console.print("[dim]No matching hash or encoding patterns detected.[/dim]")
    else:
        table = Table(
            box=box.SIMPLE,
            show_edge=False,
            pad_edge=False,
            header_style="bold white",
            border_style="dim white",
        )
        table.add_column("TYPE", style="dim", no_wrap=True)
        table.add_column("PATTERN", style="bold white", no_wrap=True)
        table.add_column("CONFIDENCE", justify="right", style="white", no_wrap=True)
        table.add_column("REASON", style="dim")

        for item in detections:
            table.add_row(item.kind, item.name, f"{item.confidence:.0%}", item.reason)

        console.print(table)

    peel = peel_encoding_layers(raw_text)
    if peel["layers_peeled"] >= 1:
        console.print(f"[dim white]{_DIVIDER}[/dim white]")
        console.print("[bold white]Peel Summary[/bold white]")
        steps_line = " -> ".join(peel["steps"]) if peel["steps"] else "-"
        console.print(
            f"[dim white]Layers Peeled :[/dim white] [white]{peel['layers_peeled']}[/white] "
            f"[dim]({steps_line})[/dim]"
        )
        final_text = peel["final_text"]
        if len(final_text) > 200:
            final_text = final_text[:200] + "..."
        console.print(f"[dim white]Final Text     :[/dim white] [white]{final_text}[/white]")


@app.command()
def solve(
    target: Annotated[
        str,
        typer.Argument(help="String tantangan, path file CTF, atau direktori soal CTF."),
    ],
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path ke file konfigurasi YAML."),
    ] = Path("config/settings.yaml"),
    provider: Annotated[
        Optional[str],
        typer.Option("--provider", "-p", help="Override provider aktif ('ollama' atau 'openai_api')."),
    ] = None,
    model: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Override nama model LLM."),
    ] = None,
    max_iterations: Annotated[
        Optional[int],
        typer.Option("--max-iterations", help="Batas maksimum iterasi ReAct agent."),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Tampilkan detail pemanggilan tool di setiap iterasi."),
    ] = False,
    writeup: Annotated[
        Optional[Path],
        typer.Option("--writeup", help="Simpan write-up Markdown jika tantangan berhasil diselesaikan."),
    ] = None,
    hint: Annotated[
        Optional[str],
        typer.Option("--hint", "-H", help="Konteks atau petunjuk tambahan tentang tantangan."),
    ] = None,
) -> None:
    """Memecahkan tantangan CTF atau encoding berlapis menggunakan Autonomous AI Agent."""
    cpu_model, gpu_telemetry = _print_banner()
    settings = load_settings(config)
    if provider is not None:
        if provider not in ("ollama", "openai_api"):
            console.print(f"[bold white]Error:[/bold white] [white]Unknown provider '{provider}'[/white]")
            raise typer.Exit(code=1)
        settings.active_provider = provider

    if model is not None:
        if settings.active_provider == "ollama":
            settings.providers.ollama.model = model
        else:
            settings.providers.openai_api.model = model

    if max_iterations is not None:
        settings.agent.max_iterations = max_iterations

    target_path = Path(target).expanduser()
    preprocess_text: str | None = None
    if target_path.is_dir():
        workspace_dir = target_path.resolve()
        file_names = sorted(p.name for p in workspace_dir.iterdir() if p.is_file())
        files_info = ", ".join(file_names) if file_names else "(empty)"
        task_prompt = (
            f"Analisis dan pecahkan tantangan kriptografi CTF di direktori '{workspace_dir.name}'. "
            f"File yang tersedia: {files_info}. "
            "Baca file tantangan dengan `read_ctf_file`, lalu tulis dan jalankan skrip Python solver "
            "menggunakan `run_python_solver` (file di direktori ini tersedia di working directory sandbox) "
            "hingga mencetak flag CTF{...}."
        )
    elif target_path.is_file():
        resolved_file = target_path.resolve()
        workspace_dir = resolved_file.parent
        inline_content: str | None = None
        if resolved_file.stat().st_size <= 50 * 1024:
            try:
                inline_content = resolved_file.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                pass
        preprocess_text = inline_content
        if inline_content is not None:
            task_prompt = (
                f"Seluruh isi file tantangan '{resolved_file.name}' sudah diberikan secara lengkap "
                "di bawah ini. Gunakan konten tersebut secara langsung; jangan membuang iterasi "
                "untuk membaca ulang file. Langsung analisis, tulis, dan jalankan skrip Python solver "
                "melalui `run_python_solver` untuk memfaktorkan atau memecahkan tantangan dan "
                "mencetak flag CTF{...}. Untuk tantangan RSA, gunakan `sympy.factorint` bila sesuai."
            )
            task_prompt += (
                f"\n\nKonten file '{resolved_file.name}' (UTF-8):\n{inline_content}"
            )
        else:
            task_prompt = (
                f"Analisis dan pecahkan tantangan kriptografi CTF dari file '{resolved_file.name}'. "
                "(Periksa file pendukung lain di direktori yang sama dengan `list_ctf_files` jika ada.) "
                "Gunakan `read_ctf_file` untuk membaca file tantangan, lalu gunakan tools yang sesuai "
                "atau `run_python_solver` hingga menemukan flag CTF{...}."
            )
    else:
        workspace_dir = Path.cwd().resolve()
        preprocess_text = target
        task_prompt = (
            "Analisis dan pecahkan string tantangan kriptografi/encoding berikut hingga "
            f"mendapatkan plaintext akhir atau flag CTF{{...}}:\n{target}"
        )

    if hint and hint.strip():
        task_prompt = (
            f"Konteks utama dari pengguna (--hint):\n{hint.strip()}\n\n{task_prompt}"
        )

    prepass_started = time.perf_counter()
    preprocessing: dict | None = None
    auto_solution: dict | None = None
    if preprocess_text is not None:
        preprocessing = peel_encoding_layers(preprocess_text)
        auto_solution = try_auto_solve_math(preprocessing["final_text"])

    prepass_flag = (
        _extract_flag(preprocessing["final_text"]) if preprocessing is not None else None
    )
    if prepass_flag is None and auto_solution is not None:
        prepass_flag = auto_solution.get("flag") or _extract_flag(auto_solution["plaintext"])

    hash_short_circuit = False
    hash_lookup_result = None
    if preprocessing is not None and not (hint and hint.strip()):
        hash_candidate = preprocessing["final_text"].strip()
        if len(hash_candidate) in {32, 40, 56, 64, 128} and re.fullmatch(
            r"[0-9a-fA-F]+", hash_candidate
        ):
            hash_short_circuit = True
            hash_lookup_result = lookup_hash_wordlist(hash_candidate)

    active_model = (
        settings.providers.ollama.model
        if settings.active_provider == "ollama"
        else settings.providers.openai_api.model
    )

    if prepass_flag is not None:
        solution_steps = (
            list(preprocessing["steps"]) if preprocessing is not None else []
        )
        if auto_solution is not None:
            solution_steps.append(
                f"{auto_solution['algorithm']}:{auto_solution['method']}"
            )
        if not solution_steps:
            solution_steps.append("validasi_prefix_kompetisi")
        steps_summary = " -> ".join(solution_steps)
        result = AgentResult(
            success=True,
            final_answer=(
                f"Flag berhasil ditemukan dan diverifikasi: {prepass_flag}"
                f"\nLangkah penyelesaian: {steps_summary}"
            ),
            iterations=0,
            latency_seconds=round(time.perf_counter() - prepass_started, 4),
            extracted_flag=prepass_flag,
            status="solved",
            steps=[
                AgentStep(
                    iteration=0,
                    thought=f"[deterministic pre-pass: {steps_summary}]",
                )
            ],
        )
    elif hash_short_circuit:
        if hash_lookup_result is not None:
            result = AgentResult(
                success=True,
                final_answer=(
                    f"Hash {hash_lookup_result.algorithm} cocok dengan wordlist lokal: "
                    f"{hash_lookup_result.plaintext}"
                ),
                iterations=0,
                latency_seconds=round(time.perf_counter() - prepass_started, 4),
                extracted_flag=_extract_flag(hash_lookup_result.plaintext),
                status="solved",
                steps=[
                    AgentStep(
                        iteration=0,
                        thought=(
                            "[deterministic hash lookup: "
                            f"{hash_lookup_result.algorithm} matched local wordlist]"
                        ),
                    )
                ],
            )
        else:
            result = AgentResult(
                success=False,
                final_answer="Hash Not Found in Wordlist",
                iterations=0,
                latency_seconds=round(time.perf_counter() - prepass_started, 4),
                status="unsolved",
                steps=[
                    AgentStep(
                        iteration=0,
                        thought="[deterministic hash lookup: no local wordlist match]",
                    )
                ],
            )
    else:
        if preprocessing is not None and preprocessing["layers_peeled"] > 0:
            steps = " -> ".join(preprocessing["steps"])
            task_prompt += (
                "\n\nHasil pra-pemrosesan deterministik (gunakan sebagai konteks awal):"
                f"\nLangkah: {steps}"
                f"\nTeks hasil: {preprocessing['final_text']}"
            )
        if auto_solution is not None:
            task_prompt += (
                "\n\nHasil auto-solver matematis deterministik "
                f"({auto_solution['algorithm']} / {auto_solution['method']}):\n"
                f"{auto_solution['plaintext']}"
            )

        llm = create_provider(settings)
        registry = build_default_registry(workspace_dir=workspace_dir)
        orchestrator = AgentOrchestrator(
            provider=llm,
            registry=registry,
            max_iterations=settings.agent.max_iterations,
            temperature=settings.agent.temperature,
        )
        result = _run_solve_with_spinner(orchestrator, task_prompt)

    display_target = target
    if target_path.is_file() and inline_content is not None:
        preview = inline_content.strip().splitlines()[0] if inline_content.strip() else ""
        if len(preview) > 80:
            preview = preview[:77] + "..."
        display_target = f"{preview} ({target_path.name})" if preview else target

    _print_header("[CIPHERMIND // SOLVE]")
    console.print(f"[dim white]Target     :[/dim white] [white]{display_target}[/white]")
    if result.iterations == 0:
        console.print(
            "[dim white]Backend    :[/dim white] "
            "[white]deterministic pre-pass (LLM skipped)[/white]"
        )
    else:
        console.print(
            f"[dim white]Backend    :[/dim white] [white]{settings.active_provider}[/white] "
            f"[dim](model={active_model})[/dim]"
        )

    if verbose and result.steps:
        console.print(f"[dim white]{_DIVIDER}[/dim white]")
        console.print("[bold white]Trace[/bold white]")
        for step in result.steps:
            tools_used = ", ".join(c["name"] for c in step.tool_calls) or "final_answer"
            console.print(f"  [dim]iter {step.iteration:02d} :[/dim] [white]{tools_used}[/white]")

    console.print(f"[dim white]{_DIVIDER}[/dim white]")
    if result.extracted_flag or result.status == "solved":
        status_label = "SOLVED"
    elif hash_short_circuit and hash_lookup_result is None:
        status_label = "UNSOLVED (Hash Not Found in Wordlist)"
    elif result.status == "refused":
        status_label = "REFUSED"
    elif result.status == "max_iterations":
        status_label = "UNSOLVED (Max Iterations)"
    else:
        status_label = "UNSOLVED (No Valid Flag)"
    console.print(f"[dim white]Status     :[/dim white] [bold white]{status_label}[/bold white]")
    console.print(
        f"[dim white]Metrics    :[/dim white] [white]{result.iterations} iterations[/white] "
        f"[dim]({result.latency_seconds:.2f}s)[/dim]"
    )
    if result.extracted_flag:
        console.print(f"[dim white]Flag       :[/dim white] [bold white]{result.extracted_flag}[/bold white]")

    if result.final_answer:
        console.print(f"[dim white]{_DIVIDER}[/dim white]")
        console.print(f"[white]{result.final_answer}[/white]")

    if writeup is not None and result.status == "solved" and result.extracted_flag:
        methods = [item.name for item in detect_all(preprocess_text or target)]
        if preprocessing is not None:
            methods.extend(preprocessing["steps"])
        if auto_solution is not None:
            methods.append(f"{auto_solution['algorithm']}:{auto_solution['method']}")
        scripts = [
            call["arguments"]["code"]
            for step in result.steps
            for call in step.tool_calls
            if call["name"] == "run_python_solver"
            and isinstance(call.get("arguments", {}).get("code"), str)
        ]
        llm_model = (
            active_model
            if result.iterations
            else f"{active_model} (not used; deterministic pre-pass)"
        )
        try:
            output_path = export_writeup(
                writeup,
                target=target,
                cpu_model=cpu_model,
                gpu_telemetry=gpu_telemetry,
                llm_model=llm_model,
                methods=methods,
                trace=[step.model_dump() for step in result.steps],
                solution_scripts=scripts,
                flag=result.extracted_flag,
            )
        except OSError as exc:
            console.print(f"[bold white]Write-up error:[/bold white] [white]{exc}[/white]")
            raise typer.Exit(code=1) from exc
        console.print(f"[dim white]Write-up  :[/dim white] [white]{output_path}[/white]")


def _run_solve_with_spinner(orchestrator: AgentOrchestrator, task_prompt: str):
    """Menjalankan orchestrator dengan spinner monochrome rich yang mengikuti progres agent.

    Teks spinner diperbarui secara dinamis lewat ``status_callback`` orchestrator
    (contoh: ``Iteration 1 // calling peel_encoding_layers...``) dan otomatis dibersihkan
    saat konteks ``console.status`` keluar, sebelum hasil akhir dicetak.
    """
    with console.status(
        "[white]Iteration 00 // starting CipherMind agent...[/white]",
        spinner="dots",
        spinner_style="white",
        refresh_per_second=12,
    ) as spinner:
        return orchestrator.run(
            task_prompt,
            status_callback=lambda text: spinner.update(f"[white]{text}[/white]"),
        )


def main() -> None:
    """Entry point CLI untuk pyproject.toml."""
    app()


if __name__ == "__main__":
    app()
