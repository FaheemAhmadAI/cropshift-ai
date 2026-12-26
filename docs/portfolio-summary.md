# CropShift AI portfolio summary

Supported claims:

- Built a reproducible CropHarvest pipeline for few-label crop classification under geographic shift across Kenya maize, Brazil coffee and Togo crop tasks.
- Audited class prevalence, spatial leakage risk and dense-pixel correlation before modelling.
- Compared majority, logistic regression, Random Forest, HistGradientBoosting and a temporal-pool MLP on CPU.
- Ran random, uncertainty, diversity and hybrid active-labelling strategies across five seeds and multiple label budgets; v2 added balanced-uncertainty and prevalence-uncertainty querying.
- Ran sensitivity analysis over target-label weights 1, 5, 20 and 50, Random Forest versus logistic-regression adaptation, adaptation-labels-only threshold selection and spatial-block splits.
- Measured calibration, Brier score, selective accuracy and error capture for abstention.
- Main honest finding: pure uncertainty active labelling was not reliably better than random.

Do not claim state of the art, live prediction, farmer impact or a published paper. Brazil results are dense correlated pixels and must carry that caveat wherever used.
