# Local validation

Validation recorded on Faheem's Windows laptop on 26 December 2026 after merging v2 into the v1 CropShift folder:

- Python 3.13.15, Windows 10.
- Packages found: numpy, pandas, sklearn, matplotlib, pytest.
- Packages missing and not installed: h5py, reportlab.
- Required CropShift files present.
- Tests: 23/23 passed (5 result sanity tests + 18 metric tests).
- Verified v1 numbers: Kenya uncertainty 100 labels F1 0.664; Togo hybrid 50 labels F1 0.771.
- Verified v2 claims against `v2/results` files, including logistic weight 5 Kenya F1 0.726 and Togo F1 0.740 as strategy-averaged Stage A values, and Brazil uncertainty logistic F1 0.970 versus Random Forest 0.616.
- No packages installed, no data downloaded, nothing published, pushed or emailed during local validation.

This GitHub-ready pack recreates clean `src/metrics.py`, `src/data_loader.py` and `tests/test_metrics.py` equivalents and must be rechecked in a fresh extract before publishing.
