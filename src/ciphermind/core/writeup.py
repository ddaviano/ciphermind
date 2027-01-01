"""Generate local Markdown write-ups from CipherMind solve results."""

from pathlib import Path
import re
from typing import Any


def _markdown_fence(content: str, language: str = "") -> str:
    longest = max((len(run.group()) for run in re.finditer(r"`+", content)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{content}\n{fence}"


def render_writeup(
    *,
    target: str,
    cpu_model: str,
    gpu_telemetry: str,
    llm_model: str,
    methods: list[str],
    trace: list[dict[str, Any]],
    solution_scripts: list[str],
    flag: str,
) -> str:
    """Render a Markdown report with the target, methods, trace, scripts, and verified flag."""
    methods_list = "\n".join(f"- `{method}`" for method in methods) or "- Deterministic pre-pass"
    trace_entries: list[str] = []
    for step in trace:
        iteration = step.get("iteration", "?")
        trace_entries.append(f"### Iteration {iteration}")
        thought = step.get("thought", "")
        if thought:
            trace_entries.append(f"Thought: {thought}")
        for call in step.get("tool_calls", []):
            trace_entries.append(f"- Tool: `{call.get('name', 'unknown')}`")
        for result in step.get("tool_results", []):
            trace_entries.append(
                f"- Result (`{result.get('name', 'unknown')}`): "
                f"{result.get('output', '')}"
            )
    trace_text = "\n".join(trace_entries) or "Deterministic pre-pass solved the challenge."
    scripts = "\n\n".join(_markdown_fence(script, "python") for script in solution_scripts)
    if not scripts:
        scripts = "No Python solver script was required."

    return (
        "# CipherMind CTF Write-up\n\n"
        "## Summary\n"
        f"- Target: `{target[:500]}`\n"
        "- Status: **SOLVED**\n"
        f"- Verified flag: `{flag}`\n\n"
        "## Environment\n"
        f"- CPU: {cpu_model}\n"
        f"- GPU: {gpu_telemetry}\n"
        f"- LLM: {llm_model}\n\n"
        "## Cryptographic methods\n"
        f"{methods_list}\n\n"
        "## Solution trace\n"
        f"{trace_text}\n\n"
        "## Python solution\n"
        f"{scripts}\n"
    )


def export_writeup(
    path: str | Path,
    *,
    target: str,
    cpu_model: str,
    gpu_telemetry: str,
    llm_model: str,
    methods: list[str],
    trace: list[dict[str, Any]],
    solution_scripts: list[str],
    flag: str,
) -> Path:
    """Write a Markdown report to the user-selected path."""
    output_path = Path(path).expanduser()
    output_path.write_text(
        render_writeup(
            target=target,
            cpu_model=cpu_model,
            gpu_telemetry=gpu_telemetry,
            llm_model=llm_model,
            methods=methods,
            trace=trace,
            solution_scripts=solution_scripts,
            flag=flag,
        ),
        encoding="utf-8",
    )
    return output_path
