# CropShift AI

Few-label crop classification under geographic shift: when a satellite crop model moves to a new region, how few local labels are needed to recover performance, which examples should humans label first, and when should the model abstain instead of answering confidently?

CropShift AI is a reproducible portfolio research project using public CropHarvest satellite time-series data for three tasks: Kenya maize, Brazil coffee, and Togo crop/non-crop. It is evidence and analysis code, not a live satellite product, not state of the art, and not farmer-impact validation.

## Key findings

- Pure uncertainty active labelling was not reliably better than random across tasks, models, weights and splits.
- In v1, Kenya maize uncertainty selection with 100 target labels reached mean F1 0.664; Togo crop hybrid selection with 50 labels reached mean F1 0.771.
- In v2 sensitivity analysis at 100 labels, mean F1 averaged over four v1 strategies and five seeds was best for logistic regression at target-label weight 5 in Kenya (0.726) and Togo (0.740). Weight 20 was not generally optimal.
- Brazil shows why model and threshold handling matter: uncertainty-selected labels reached mean F1 0.970 with logistic adaptation versus 0.616 with Random Forest on the same v1 selections.
- Prevalence-aware querying did not fix Random Forest in Brazil (mean F1 0.599 balanced and 0.587 prevalence at 100 labels in the reported v2 comparison).
- Brazil results use dense, spatially correlated pixels and must not be generalised to new farms or regions.

## What was tested

- Baselines: majority, logistic regression, Random Forest, HistGradientBoosting and a temporal-pool MLP on CPU.
- Active labelling: random, uncertainty, diversity and hybrid strategies; v2 also tested balanced-uncertainty and prevalence-uncertainty querying.
- Label budgets: 10, 25, 50, 100, 250 and 500 where pool size allowed.
- Sensitivity: target-label weights 1, 5, 20 and 50; Random Forest versus logistic-regression adaptation; adaptation-labels-only threshold selection; additional spatial-block splits.
- Reliability: calibration error (ECE), Brier score, selective accuracy and error capture under abstention.

## Repository structure

- `src/metrics.py` - F1, AUC, Brier score, calibration error, selective accuracy and leakage checks.
- `src/data_loader.py` - loaders for saved result tables and split/leakage validation helpers.
- `src/experiments/` - original v1/v2 experiment, figure, demo and report-generation scripts.
- `results/` - summary CSV/JSON outputs used for reported numbers. Raw CropHarvest data is not included.
- `figures/` - selected v1 and v2 figures.
- `reports/` - v1 and v2 technical reports in PDF and Markdown.
- `docs/` - data notes, reproducibility notes, local validation and portfolio summary.
- `tests/` - result-file sanity tests and metric unit tests.
- `demo.html` - self-contained results and abstention demo. It does not fetch live satellite data.

## Quick check

```bash
python env_check.py
python tests/test_results_sanity.py
python tests/test_metrics.py
```

If pytest is installed:

```bash
pytest -q
```

The sanity and metric tests use only the Python standard library. Full experiment reruns need the packages in `requirements.txt` and an approved CropHarvest data download; see `docs/DATA.md` and `docs/REPRODUCIBILITY.md`.

## Data and licence

Data source: CropHarvest v14, Zenodo record 10251170, licence CC BY-SA 4.0. Raw data is not redistributed in this repository. See `DATA_LICENSE.md` for attribution and ShareAlike notes. Original CropShift code is offered under the MIT licence in `LICENSE`; confirm this choice before publishing if a different code licence is preferred.

## Limitations

- Kenya and Togo evaluation sets are small, so small differences are noisy.
- Brazil pixels are dense and spatially correlated; effective sample size is much smaller than pixel count.
- No pretrained remote-sensing comparison such as Presto or Galileo has been run yet.
- No field validation, farmer/buyer validation or live satellite inference was done.
- Thresholds selected from queried adaptation labels can be in-sample for adapted models; cross-fitted thresholds are a next step.

## Next steps

Freeze the best-supported adaptation rule, test on one new region/crop task, add frozen pretrained embeddings under identical budgets and splits, and replace in-sample thresholding with cross-fitted adaptation-label thresholds before any paper draft.
