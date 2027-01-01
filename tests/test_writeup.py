"""Unit tests for local Markdown write-up generation."""

from pathlib import Path

from ciphermind.core.writeup import export_writeup, render_writeup


def test_render_writeup_includes_target_methods_trace_script_and_flag() -> None:
    report = render_writeup(
        target="n=3233, e=17, ct=65",
        cpu_model="Example CPU",
        gpu_telemetry="CPU Only",
        llm_model="qwen2.5-coder:7b",
        methods=["RSA:fermat"],
        trace=[
            {
                "iteration": 1,
                "thought": "deterministic trace",
                "tool_calls": [{"name": "run_python_solver"}],
                "tool_results": [],
            }
        ],
        solution_scripts=["print('CTF{writeup}')"],
        flag="CTF{writeup}",
    )

    assert "# CipherMind CTF Write-up" in report
    assert "n=3233, e=17, ct=65" in report
    assert "Example CPU" in report
    assert "RSA:fermat" in report
    assert "deterministic trace" in report
    assert "run_python_solver" in report
    assert "print('CTF{writeup}')" in report
    assert "CTF{writeup}" in report


def test_export_writeup_writes_markdown_to_requested_path(tmp_path: Path) -> None:
    destination = tmp_path / "report.md"

    output = export_writeup(
        destination,
        target="toy challenge",
        cpu_model="CPU",
        gpu_telemetry="CPU Only",
        llm_model="Not used",
        methods=["Base64"],
        trace=[],
        solution_scripts=[],
        flag="CTF{exported}",
    )

    assert output == destination
    assert "CTF{exported}" in destination.read_text(encoding="utf-8")
