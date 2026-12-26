"""Result-file sanity tests. Standard library only; pytest compatible."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(rel):
    with open(ROOT / rel, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def find_summary(task, strategy, budget):
    for row in read_csv("results/active_learning_summary.csv"):
        if row["task"] == task and row["strategy"] == strategy and int(float(row["budget"])) == budget:
            return row
    raise AssertionError(f"missing summary row {task} {strategy} {budget}")


def test_required_files_exist():
    for rel in [
        "README.md", "LICENSE", "DATA_LICENSE.md", "demo.html",
        "docs/portfolio-summary.md", "docs/LOCAL_VALIDATION.md",
        "reports/report_v1.pdf", "reports/report_v2.pdf",
        "requirements.txt", "env_check.py",
    ]:
        assert (ROOT / rel).exists(), rel


def test_kenya_uncertainty_100_labels():
    row = find_summary("kenya_maize", "uncertainty", 100)
    assert abs(float(row["f1_mean"]) - 0.664) < 0.002, row


def test_togo_hybrid_50_labels():
    row = find_summary("togo_crop", "hybrid", 50)
    assert abs(float(row["f1_mean"]) - 0.771) < 0.002, row


def test_results_ranges_and_json():
    for rel in ["results/active_learning_summary.csv", "results/baselines.csv",
                "results/calibration.csv", "results/v2_summary_stageA.csv"]:
        assert read_csv(rel), rel
    manifest = json.loads((ROOT / "results/source_manifest.json").read_text(encoding="utf-8"))
    assert manifest["licence"] == "CC BY-SA 4.0"


def test_caveats_present():
    text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "not reliably better than random" in text
    assert "brazil" in text and "must not be generalised" in text
    assert "not state of the art" in text


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for _, fn in tests:
        fn()
    print(f"{len(tests)} passed")
