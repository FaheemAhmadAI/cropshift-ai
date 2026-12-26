# Reproducibility

Quick checks need only Python 3:

```bash
python env_check.py
python tests/test_results_sanity.py
python tests/test_metrics.py
```

Full experiment reruns need `requirements.txt` packages and CropHarvest data downloaded separately from Zenodo record 10251170. Experiment scripts are preserved under `src/experiments/` as run for v1/v2 evidence; paths inside those scripts may need adjustment to a local data directory before rerunning. Do not commit raw data, archives, `.npz` or `.npy` files.

Reported numbers should be checked against the CSV files in `results/` before reuse. Brazil numbers must always carry the dense correlated-pixel caveat.
