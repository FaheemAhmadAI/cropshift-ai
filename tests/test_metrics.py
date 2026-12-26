"""Metric and loader tests. Standard library only; pytest compatible."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_baselines, load_data_audit, verify_no_leakage
from src.metrics import (
    auc_score,
    brier_score,
    calibration_error,
    check_label_leakage,
    f1_score,
    selective_accuracy,
)


def test_f1_perfect():
    assert f1_score([0, 1, 1], [0.1, 0.9, 0.8]) == 1.0


def test_f1_worst():
    assert f1_score([0, 1], [0.9, 0.1]) == 0.0


def test_f1_all_positive():
    assert abs(f1_score([1, 1], [0.9, 0.8]) - 1.0) < 1e-12


def test_f1_threshold_effect():
    assert f1_score([1], [0.4], threshold=0.5) == 0.0
    assert f1_score([1], [0.4], threshold=0.3) == 1.0


def test_auc_perfect():
    assert auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_auc_worst():
    assert auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


def test_auc_degenerate():
    assert auc_score([1, 1], [0.8, 0.9]) == 0.5


def test_brier_perfect():
    assert brier_score([0, 1], [0.0, 1.0]) == 0.0


def test_brier_random():
    assert abs(brier_score([0, 1], [0.5, 0.5]) - 0.25) < 1e-12


def test_calibration_perfect():
    assert calibration_error([0, 1], [0.0, 1.0]) == 0.0


def test_calibration_random():
    assert abs(calibration_error([0, 1], [0.5, 0.5]) - 0.0) < 1e-12


def test_selective_accuracy_basic():
    assert selective_accuracy([0, 1], [0.01, 0.99], coverage=1.0) == 1.0


def test_selective_accuracy_80pct():
    y = [0, 0, 1, 1, 1]
    scores = [0.01, 0.45, 0.99, 0.98, 0.55]
    assert selective_accuracy(y, scores, coverage=0.8) == 1.0


def test_no_leakage():
    assert check_label_leakage([1, 2], [3, 4]) == []
    assert verify_no_leakage([1, 2], [3, 4]) is True


def test_with_leakage():
    assert check_label_leakage([1, 2], [2, 3]) == [2]


def test_load_baselines_exists():
    assert load_baselines()


def test_load_audit_exists():
    assert load_data_audit()


def test_verify_no_leakage_kenya():
    # Placeholder ID split check mirroring the Kenya spatial-eval rule:
    # adaptation/query IDs must never overlap evaluation IDs.
    assert verify_no_leakage(range(100), range(100, 200)) is True


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for _, fn in tests:
        fn()
    print(f"{len(tests)} passed")
