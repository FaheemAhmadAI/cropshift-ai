"""Loaders for saved CropShift result tables.

Raw CropHarvest data is intentionally not bundled with this repository.
These helpers read the summary CSV/JSON files under `results/`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read_csv(name):
    """Read a CSV file from results/ as a list of dictionaries."""
    path = RESULTS / name
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(name):
    """Read a JSON file from results/."""
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def load_baselines():
    return read_csv("baselines.csv")


def load_active_learning_summary():
    return read_csv("active_learning_summary.csv")


def load_calibration():
    return read_csv("calibration.csv")


def load_data_audit():
    return read_csv("data_audit.csv")


def load_source_manifest():
    return read_json("source_manifest.json")


def verify_no_leakage(train_ids, eval_ids):
    """Raise ValueError if any evaluation ID also appears in training IDs."""
    overlap = sorted(set(train_ids) & set(eval_ids))
    if overlap:
        raise ValueError(f"label leakage: {len(overlap)} overlapping IDs")
    return True
