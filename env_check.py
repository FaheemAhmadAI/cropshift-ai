"""Environment check for CropShift. No installs, no downloads."""
import importlib.util
import platform
import sys
from pathlib import Path

PACKAGES = ["numpy", "pandas", "sklearn", "matplotlib", "h5py", "reportlab", "pytest"]
REQUIRED = [
    "README.md", "LICENSE", "DATA_LICENSE.md", "demo.html", "requirements.txt",
    "docs/portfolio-summary.md", "docs/LOCAL_VALIDATION.md",
    "reports/report_v1.pdf", "reports/report_v2.pdf",
    "results/active_learning_summary.csv", "results/baselines.csv",
    "results/calibration.csv", "results/v2_summary_stageA.csv",
    "results/source_manifest.json",
]


def main():
    root = Path(__file__).resolve().parent
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Repo root: {root}")
    print("Packages:")
    for name in PACKAGES:
        print(f"  {name}: {'found' if importlib.util.find_spec(name) else 'missing'}")
    missing = []
    print("Required files:")
    for rel in REQUIRED:
        exists = (root / rel).exists()
        print(f"  {rel}: {'found' if exists else 'MISSING'}")
        if not exists:
            missing.append(rel)
    if missing:
        print(f"FAIL: missing {missing}")
        return 1
    print("OK: required CropShift files present. Missing packages are only needed for full reruns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
