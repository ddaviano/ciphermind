"""Unit tests untuk dataset benchmark (30 sampel) dan skrip evaluasi run_eval.py."""

import csv
import json
from collections import Counter
from pathlib import Path

from benchmarks.run_eval import BENCHMARKS_DIR, run_evaluation
from ciphermind.providers.base import LLMProvider, LLMResponse


def test_benchmark_dataset_has_thirty_structured_samples() -> None:
    """Memastikan dataset.json berisi 30 sampel (10 hash, 10 nested_encoding, 10 ctf_file)."""
    dataset_path = BENCHMARKS_DIR / "dataset.json"
    samples = json.loads(dataset_path.read_text(encoding="utf-8"))

    assert len(samples) == 30
    category_counts = Counter(s["category"] for s in samples)
    assert category_counts["hash"] == 10
    assert category_counts["nested_encoding"] == 10
    assert category_counts["ctf_file"] == 10

    seen_ids: set[str] = set()
    for sample in samples:
        assert sample["id"] not in seen_ids
        seen_ids.add(sample["id"])
        assert sample["expected"]
        if sample["mode"] == "ctf_dir":
            chal_path = BENCHMARKS_DIR / sample["challenge_dir"]
            assert chal_path.is_dir()
            assert (chal_path / "chall.py").is_file()


def test_run_evaluation_writes_csv(tmp_path: Path) -> None:
    """Menguji alur run_evaluation() dan penulisan file CSV menggunakan mock provider."""

    class _DummyProvider(LLMProvider):
        def chat(self, messages, tools=None, temperature=0.1) -> LLMResponse:
            return LLMResponse(content="Selesai tanpa tool.")

    out_csv = tmp_path / "eval_results.csv"
    rows = run_evaluation(
        output_csv=out_csv,
        limit=10,
        provider_instance=_DummyProvider(),
    )

    assert len(rows) == 10
    assert out_csv.is_file()

    assert all(row["solved"] is True for row in rows)
    assert all(row["iterations"] == 0 for row in rows)

    with out_csv.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 10
    assert set(csv_rows[0].keys()) == {
        "sample_id",
        "category",
        "difficulty",
        "expected",
        "predicted",
        "solved",
        "iterations",
        "latency_seconds",
        "error",
    }
