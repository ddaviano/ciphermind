"""Skrip evaluasi kuantitatif untuk eksperimen jurnal CipherMind Agent.

Menguji 10 sampel sintetis pada `benchmarks/dataset.json` (hash, nested encoding,
XOR, dan file CTF), lalu mencatat:
- Solve Rate (%)
- Jumlah iterasi ReAct agent
- Latensi eksekusi (detik)
ke dalam file CSV (`benchmarks/results.csv` secara default).
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from ciphermind.agent.orchestrator import AgentOrchestrator
from ciphermind.agent.tools import build_default_registry
from ciphermind.config import create_provider, load_settings
from ciphermind.core.detector import detect_all
from ciphermind.providers.base import LLMProvider

BENCHMARKS_DIR = Path(__file__).resolve().parent


def _evaluate_sample(
    sample: dict[str, Any],
    provider: LLMProvider,
    max_iterations: int,
    temperature: float,
) -> dict[str, Any]:
    """Menjalankan evaluasi satu sampel uji dan mengembalikan metrik baris CSV."""
    sample_id = sample["id"]
    category = sample["category"]
    difficulty = sample["difficulty"]
    expected = sample["expected"]
    mode = sample["mode"]

    start = time.perf_counter()
    predicted = ""
    iterations = 0
    solved = False
    error_msg = ""

    try:
        if mode == "scan":
            detections = detect_all(sample["input"])
            iterations = 0
            predicted = detections[0].name if detections else ""
            solved = predicted.lower() == expected.lower()
        else:
            workspace_dir = (
                BENCHMARKS_DIR / sample["challenge_dir"]
                if mode == "ctf_dir"
                else BENCHMARKS_DIR
            )
            registry = build_default_registry(workspace_dir=workspace_dir)
            orchestrator = AgentOrchestrator(
                provider=provider,
                registry=registry,
                max_iterations=max_iterations,
                temperature=temperature,
            )
            result = orchestrator.run(sample["prompt"])
            iterations = result.iterations
            predicted = result.extracted_flag or result.final_answer.splitlines()[0][:120]
            solved = (result.extracted_flag == expected) or (expected in result.final_answer)
            if result.status == "refused":
                error_msg = "model_refusal"
    except Exception as exc:
        error_msg = str(exc)

    latency = round(time.perf_counter() - start, 4)
    return {
        "sample_id": sample_id,
        "category": category,
        "difficulty": difficulty,
        "expected": expected,
        "predicted": predicted,
        "solved": solved,
        "iterations": iterations,
        "latency_seconds": latency,
        "error": error_msg,
    }


def run_evaluation(
    dataset_path: Path = BENCHMARKS_DIR / "dataset.json",
    output_csv: Path = BENCHMARKS_DIR / "results.csv",
    config_path: Path = BENCHMARKS_DIR.parent / "config" / "settings.yaml",
    provider_override: str | None = None,
    model_override: str | None = None,
    limit: int | None = None,
    provider_instance: LLMProvider | None = None,
) -> list[dict[str, Any]]:
    """Menjalankan seluruh benchmark dataset, menyimpan ke CSV, dan mengembalikan hasilnya."""
    samples: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    if limit is not None:
        samples = samples[:limit]

    settings = load_settings(config_path)
    if provider_override is not None:
        settings.active_provider = provider_override
    if model_override is not None:
        if settings.active_provider == "ollama":
            settings.providers.ollama.model = model_override
        else:
            settings.providers.openai_api.model = model_override

    provider = provider_instance or create_provider(settings)
    rows: list[dict[str, Any]] = []

    for sample in samples:
        row = _evaluate_sample(
            sample=sample,
            provider=provider,
            max_iterations=settings.agent.max_iterations,
            temperature=settings.agent.temperature,
        )
        rows.append(row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "category",
        "difficulty",
        "expected",
        "predicted",
        "solved",
        "iterations",
        "latency_seconds",
        "error",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def print_summary(rows: list[dict[str, Any]], output_csv: Path) -> None:
    """Menampilkan ringkasan Solve Rate (%), rata-rata iterasi, dan latensi ke terminal."""
    console = Console()
    table = Table(title="CipherMind Benchmark Evaluation Results")
    table.add_column("Sample ID", style="cyan")
    table.add_column("Category", style="magenta")
    table.add_column("Solved", justify="center")
    table.add_column("Iterations", justify="right")
    table.add_column("Latency (s)", justify="right")

    for r in rows:
        status = "[green]PASS[/green]" if r["solved"] else "[red]FAIL[/red]"
        table.add_row(
            r["sample_id"],
            r["category"],
            status,
            str(r["iterations"]),
            f"{r['latency_seconds']:.2f}",
        )

    console.print(table)

    total = len(rows)
    solved_count = sum(1 for r in rows if r["solved"])
    solve_rate = (solved_count / total * 100.0) if total else 0.0
    avg_iters = (sum(r["iterations"] for r in rows) / total) if total else 0.0
    avg_latency = (sum(r["latency_seconds"] for r in rows) / total) if total else 0.0

    console.print(
        f"\n[bold]Solve Rate:[/bold] {solved_count}/{total} ({solve_rate:.1f}%) | "
        f"[bold]Avg Iterations:[/bold] {avg_iters:.2f} | "
        f"[bold]Avg Latency:[/bold] {avg_latency:.2f}s"
    )
    console.print(f"[dim]Hasil CSV disimpan ke: {output_csv}[/dim]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan benchmark evaluasi CipherMind Agent.")
    parser.add_argument("--config", type=Path, default=BENCHMARKS_DIR.parent / "config" / "settings.yaml")
    parser.add_argument("--output", type=Path, default=BENCHMARKS_DIR / "results.csv")
    parser.add_argument("--provider", type=str, default=None, help="Override provider ('ollama' atau 'openai_api').")
    parser.add_argument("--model", type=str, default=None, help="Override nama model LLM.")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah sampel yang diuji.")
    args = parser.parse_args()

    rows = run_evaluation(
        output_csv=args.output,
        config_path=args.config,
        provider_override=args.provider,
        model_override=args.model,
        limit=args.limit,
    )
    print_summary(rows, args.output)


if __name__ == "__main__":
    main()
