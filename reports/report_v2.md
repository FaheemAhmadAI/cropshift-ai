# CropShift AI v2: Sensitivity evidence for few-label crop classification under geographic shift

Sensitivity follow-up to v1, 26 December 2026. Prepared for Faheem Ahmad. V1 files are unchanged; this report adds weight, model, threshold, prevalence-aware querying and spatial-split sensitivity checks.

## Research question

When a crop-classification model moves to a new region, how few local labels recover performance, and can uncertainty-guided active labelling beat random labelling while calibrated abstention flags unreliable predictions? V2 asks whether the v1 answer survives changes in target-label weight, adaptation model, decision threshold, querying prevalence and spatial split.

## Short answer

- Weight 20 was not generally optimal. At 100 labels, logistic adaptation was best at weight 5 in Kenya and Togo and weight 20 in Brazil; Random Forest was best at weight 1 in Togo, weight 5 in Brazil, and weight 20 in Kenya by a small margin over weight 5. Weight 50 hurt Kenya and Togo.
- Logistic-regression adaptation changed the Brazil story: uncertainty-selected labels reached mean F1 0.970 at 100 labels with logistic adaptation versus 0.616 with Random Forest on the same v1 selections. The v1 Brazil failure is partly a model and threshold failure, not only a querying failure.
- Prevalence-aware querying did not fix Random Forest in Brazil. Balanced and prevalence uncertainty still queried almost only positives at small budgets because the source Random Forest scores sit below the 0.5 predicted-positive side, so the quota falls back to plain uncertainty. At 100 labels their mean F1 was 0.599 and 0.587, still far below random and hybrid.
- Hybrid remained the best Togo Random Forest strategy on the v1 split at 100 labels, but random was best averaged over the five spatial splits. Hybrid was not best in Kenya. No strategy reliably beat random across tasks, models and splits.
- Adaptation-label thresholding is unsafe as tested. It rescued source-only Brazil Random Forest, but after adaptation it often hurt, and prevalence matching failed badly in Kenya where pool and evaluation prevalence differ.
- Kenya spatial splits are degenerate: the official target contains two spatial blocks, so split seeds only flip pool and evaluation regions. Random Forest F1 fell to 0.000 on the flipped region. That is a geographic-transfer warning, not five independent splits.

## What changed from v1

- Target-label weights 1, 5, 20 and 50 tested on fixed v1 selections at 100 labels (Stage A).
- Logistic-regression adaptation added beside Random Forest (Stages A, B and C).
- Thresholds chosen from adaptation labels only: F1 grid on queried labels, and prevalence matching using queried prevalence with unlabelled pool scores. Evaluation labels were never used for selection, weighting or thresholds.
- Prevalence-aware querying added: balanced uncertainty (half the budget from the predicted-positive side, half from predicted-negative) and prevalence uncertainty (predicted-side quota proportional to mean predicted probability).
- Four additional spatial-block splits (seeds 43-46 beside v1 seed 42), one-shot selection at 100 labels (Stage C).
- V2 Random Forest uses 100 trees; v1 used 300. Comparisons are made within v2, and v1 numbers are labelled where shown.

## Design

| Stage | Question | Setup |
|---|---|---|
| A | Weight, model and threshold sensitivity | Fixed v1 selections, 100 labels, weights 1/5/20/50, Random Forest and logistic, five seeds |
| B | Does prevalence-aware querying fix uncertainty failure? | Sequential querying, weight 20, budgets 25-500 where pool allows, five seeds |
| C | Does the ranking survive new spatial splits? | Split seeds 42-46, one-shot selection, 100 labels, weight 20 |

Data are the same official CropHarvest v14 processed files as v1 (Zenodo record 10251170, CC BY-SA 4.0). Brazil active learning uses the same fixed 20,001-pixel stratified universe as v1; dense correlated pixels must not be read as independent farms. Kenya and Togo evaluation sets remain small.

## Weight and model sensitivity at 100 labels

| Task | Model | Weight 1 | Weight 5 | Weight 20 | Weight 50 |
|---|---|---|---|---|---|
| Kenya maize | Random Forest | 0.610 +/- 0.040 | 0.643 +/- 0.052 | 0.644 +/- 0.043 | 0.576 +/- 0.062 |
| Kenya maize | Logistic regression | 0.718 +/- 0.006 | 0.726 +/- 0.013 | 0.657 +/- 0.049 | 0.532 +/- 0.089 |
| Brazil coffee | Random Forest | 0.872 +/- 0.146 | 0.878 +/- 0.153 | 0.875 +/- 0.156 | 0.876 +/- 0.152 |
| Brazil coffee | Logistic regression | 0.939 +/- 0.019 | 0.984 +/- 0.014 | 0.991 +/- 0.015 | 0.984 +/- 0.032 |
| Togo crop | Random Forest | 0.760 +/- 0.019 | 0.755 +/- 0.015 | 0.751 +/- 0.017 | 0.734 +/- 0.017 |
| Togo crop | Logistic regression | 0.737 +/- 0.009 | 0.740 +/- 0.013 | 0.714 +/- 0.028 | 0.701 +/- 0.034 |

Mean F1 over four v1 strategies and five seeds. Best tested weight by task and model: Brazil coffee Logistic regression weight 20 (0.991); Brazil coffee Random Forest weight 5 (0.878); Kenya maize Logistic regression weight 5 (0.726); Kenya maize Random Forest weight 20 (0.644); Togo crop Logistic regression weight 5 (0.740); Togo crop Random Forest weight 1 (0.760).

## Strategy comparison at 100 labels, weight 20

| Task | Model | Strategy | Mean F1 | AUC | Queried prevalence | ECE | Brier | Selective acc. 80% |
|---|---|---|---|---|---|---|---|---|
| Brazil coffee | Logistic regression | Diversity | 0.999 +/- 0.000 | 1.000 | 0.36 | 0.029 | 0.003 | 1.000 |
| Brazil coffee | Logistic regression | Random | 0.999 +/- 0.001 | 1.000 | 0.34 | 0.027 | 0.003 | 1.000 |
| Brazil coffee | Logistic regression | Hybrid | 0.996 +/- 0.004 | 1.000 | 0.76 | 0.042 | 0.006 | 1.000 |
| Brazil coffee | Logistic regression | Uncertainty | 0.970 +/- 0.017 | 0.999 | 0.89 | 0.063 | 0.021 | 0.999 |
| Brazil coffee | Random Forest | Diversity | 0.964 +/- 0.022 | 0.999 | 0.36 | 0.066 | 0.022 | 0.998 |
| Brazil coffee | Random Forest | Hybrid | 0.963 +/- 0.037 | 1.000 | 0.76 | 0.061 | 0.019 | 1.000 |
| Brazil coffee | Random Forest | Random | 0.957 +/- 0.033 | 1.000 | 0.34 | 0.063 | 0.021 | 1.000 |
| Brazil coffee | Random Forest | Uncertainty | 0.616 +/- 0.029 | 0.879 | 0.89 | 0.141 | 0.144 | 0.867 |
| Kenya maize | Logistic regression | Diversity | 0.681 +/- 0.018 | 0.788 | 0.73 | 0.144 | 0.202 | 0.756 |
| Kenya maize | Logistic regression | Random | 0.659 +/- 0.021 | 0.791 | 0.81 | 0.153 | 0.207 | 0.742 |
| Kenya maize | Logistic regression | Hybrid | 0.650 +/- 0.045 | 0.758 | 0.63 | 0.128 | 0.215 | 0.727 |
| Kenya maize | Logistic regression | Uncertainty | 0.638 +/- 0.086 | 0.781 | 0.74 | 0.154 | 0.212 | 0.727 |
| Kenya maize | Random Forest | Uncertainty | 0.668 +/- 0.019 | 0.864 | 0.74 | 0.203 | 0.188 | 0.753 |
| Kenya maize | Random Forest | Random | 0.653 +/- 0.061 | 0.864 | 0.81 | 0.208 | 0.190 | 0.739 |
| Kenya maize | Random Forest | Diversity | 0.634 +/- 0.040 | 0.859 | 0.73 | 0.205 | 0.192 | 0.733 |
| Kenya maize | Random Forest | Hybrid | 0.622 +/- 0.041 | 0.862 | 0.63 | 0.214 | 0.193 | 0.715 |
| Togo crop | Logistic regression | Diversity | 0.745 +/- 0.021 | 0.893 | 0.40 | 0.115 | 0.130 | 0.887 |
| Togo crop | Logistic regression | Random | 0.729 +/- 0.009 | 0.872 | 0.37 | 0.114 | 0.144 | 0.864 |
| Togo crop | Logistic regression | Uncertainty | 0.699 +/- 0.003 | 0.862 | 0.38 | 0.127 | 0.154 | 0.841 |
| Togo crop | Logistic regression | Hybrid | 0.685 +/- 0.017 | 0.861 | 0.35 | 0.120 | 0.158 | 0.830 |
| Togo crop | Random Forest | Hybrid | 0.760 +/- 0.017 | 0.898 | 0.35 | 0.137 | 0.137 | 0.882 |
| Togo crop | Random Forest | Random | 0.750 +/- 0.008 | 0.897 | 0.37 | 0.133 | 0.139 | 0.882 |
| Togo crop | Random Forest | Uncertainty | 0.748 +/- 0.010 | 0.898 | 0.38 | 0.137 | 0.140 | 0.877 |
| Togo crop | Random Forest | Diversity | 0.747 +/- 0.029 | 0.896 | 0.40 | 0.132 | 0.139 | 0.874 |
| Brazil coffee | Logistic regression | Prevalence uncertainty (v2 sequential) | 1.000 +/- 0.000 | - | 0.32 | - | - | - |
| Brazil coffee | Logistic regression | Balanced uncertainty (v2 sequential) | 0.999 +/- 0.000 | - | 0.39 | - | - | - |
| Brazil coffee | Random Forest | Balanced uncertainty (v2 sequential) | 0.599 +/- 0.015 | - | 0.96 | - | - | - |
| Brazil coffee | Random Forest | Prevalence uncertainty (v2 sequential) | 0.587 +/- 0.008 | - | 0.95 | - | - | - |
| Kenya maize | Logistic regression | Balanced uncertainty (v2 sequential) | 0.758 +/- 0.000 | - | 0.38 | - | - | - |
| Kenya maize | Random Forest | Prevalence uncertainty (v2 sequential) | 0.679 +/- 0.063 | - | 0.76 | - | - | - |
| Kenya maize | Random Forest | Balanced uncertainty (v2 sequential) | 0.642 +/- 0.061 | - | 0.73 | - | - | - |
| Togo crop | Logistic regression | Balanced uncertainty (v2 sequential) | 0.722 +/- 0.000 | - | 0.32 | - | - | - |
| Togo crop | Random Forest | Prevalence uncertainty (v2 sequential) | 0.751 +/- 0.006 | - | 0.29 | - | - | - |
| Togo crop | Random Forest | Balanced uncertainty (v2 sequential) | 0.731 +/- 0.004 | - | 0.28 | - | - | - |

Paired seed-by-seed differences against random are in results/v2_paired_vs_random.csv. A positive mean in one cell is not a general active-learning claim.

## Brazil prevalence-aware querying

| Budget | Random (v1) | Uncertainty (v1) | Hybrid (v1) | Balanced uncertainty (v2) | Prevalence uncertainty (v2) |
|---|---|---|---|---|---|
| 25 | 0.896 (q=0.37) | 0.534 (q=1.00) | 0.864 (q=0.89) | 0.264 (q=1.00) | 0.264 (q=1.00) |
| 50 | 0.941 (q=0.36) | 0.584 (q=1.00) | 0.952 (q=0.84) | 0.566 (q=1.00) | 0.572 (q=1.00) |
| 100 | 0.961 (q=0.34) | 0.623 (q=0.89) | 0.965 (q=0.76) | 0.599 (q=0.96) | 0.587 (q=0.95) |
| 250 | 0.981 (q=0.34) | 0.648 (q=0.74) | 0.994 (q=0.70) | 0.628 (q=0.60) | 0.640 (q=0.42) |
| 500 | 0.995 (q=0.34) | 0.766 (q=0.49) | 0.999 (q=0.66) | 0.852 (q=0.61) | 0.989 (q=0.68) |

Cell shows mean F1 and queried positive prevalence q. V1 used Random Forest 300 trees; v2 uses 100 trees, so small differences across versions are not attributed to strategy alone.

## Threshold selection from adaptation labels only

| Task | Model | Source thr 0.5 | Source thr F1-queried | Source thr prevalence-match | Adapted thr 0.5 | Adapted thr F1-queried | Adapted thr prevalence-match | Mean F1-queried thr | Mean prevalence-match thr |
|---|---|---|---|---|---|---|---|---|---|
| Kenya maize | Random Forest | 0.630 | 0.704 | 0.753 | 0.644 | 0.615 | 0.213 | 0.51 | 0.70 |
| Kenya maize | Logistic regression | 0.691 | 0.703 | 0.693 | 0.657 | 0.336 | 0.181 | 0.76 | 0.84 |
| Brazil coffee | Random Forest | 0.000 | 0.878 | 0.696 | 0.875 | 0.875 | 0.728 | 0.50 | 0.08 |
| Brazil coffee | Logistic regression | 0.935 | 0.904 | 0.726 | 0.991 | 0.991 | 0.740 | 0.50 | 0.13 |
| Togo crop | Random Forest | 0.746 | 0.704 | 0.665 | 0.751 | 0.751 | 0.659 | 0.50 | 0.59 |
| Togo crop | Logistic regression | 0.724 | 0.730 | 0.703 | 0.714 | 0.716 | 0.709 | 0.55 | 0.62 |

Mean F1 at 100 labels over strategies and seeds. The F1-queried threshold is chosen on labels the adapted model trained on, so it is in-sample and optimistic as a selection rule; it is reported as a sensitivity check, not a recommended deployment rule. Prevalence matching uses queried prevalence and unlabelled pool scores only.

## Additional spatial splits

| Task | Split seed | Pool n | Pool prevalence | Eval n | Eval prevalence |
|---|---|---|---|---|---|
| Kenya maize | 42 | 360 | 0.79 | 538 | 0.54 |
| Kenya maize | 43 | 538 | 0.54 | 360 | 0.79 |
| Kenya maize | 44 | 538 | 0.54 | 360 | 0.79 |
| Kenya maize | 45 | 360 | 0.79 | 538 | 0.54 |
| Kenya maize | 46 | 538 | 0.54 | 360 | 0.79 |
| Brazil coffee | 42 | 10001 | 0.34 | 10000 | 0.31 |
| Brazil coffee | 43 | 10378 | 0.31 | 9623 | 0.34 |
| Brazil coffee | 44 | 10020 | 0.33 | 9981 | 0.31 |
| Brazil coffee | 45 | 10005 | 0.34 | 9996 | 0.31 |
| Brazil coffee | 46 | 10105 | 0.32 | 9896 | 0.32 |
| Togo crop | 42 | 153 | 0.37 | 153 | 0.32 |
| Togo crop | 43 | 153 | 0.38 | 153 | 0.31 |
| Togo crop | 44 | 157 | 0.34 | 149 | 0.36 |
| Togo crop | 45 | 153 | 0.35 | 153 | 0.35 |
| Togo crop | 46 | 153 | 0.37 | 153 | 0.33 |

| Task | Model | Strategy (one-shot, 100 labels) | Mean F1 over five spatial splits |
|---|---|---|---|
| Brazil coffee | Logistic regression | Hybrid | 0.999 +/- 0.001 |
| Brazil coffee | Logistic regression | Random | 0.998 +/- 0.001 |
| Brazil coffee | Logistic regression | Balanced uncertainty | 0.993 +/- 0.005 |
| Brazil coffee | Logistic regression | Uncertainty | 0.993 +/- 0.006 |
| Brazil coffee | Random Forest | Random | 0.951 +/- 0.018 |
| Brazil coffee | Random Forest | Hybrid | 0.881 +/- 0.051 |
| Brazil coffee | Random Forest | Balanced uncertainty | 0.640 +/- 0.214 |
| Brazil coffee | Random Forest | Uncertainty | 0.640 +/- 0.214 |
| Kenya maize | Logistic regression | Random | 0.666 +/- 0.029 |
| Kenya maize | Logistic regression | Balanced uncertainty | 0.661 +/- 0.039 |
| Kenya maize | Logistic regression | Hybrid | 0.649 +/- 0.026 |
| Kenya maize | Logistic regression | Uncertainty | 0.633 +/- 0.046 |
| Kenya maize | Random Forest | Balanced uncertainty | 0.271 +/- 0.370 |
| Kenya maize | Random Forest | Uncertainty | 0.271 +/- 0.370 |
| Kenya maize | Random Forest | Hybrid | 0.260 +/- 0.356 |
| Kenya maize | Random Forest | Random | 0.253 +/- 0.348 |
| Togo crop | Logistic regression | Uncertainty | 0.715 +/- 0.015 |
| Togo crop | Logistic regression | Balanced uncertainty | 0.712 +/- 0.022 |
| Togo crop | Logistic regression | Hybrid | 0.710 +/- 0.031 |
| Togo crop | Logistic regression | Random | 0.697 +/- 0.033 |
| Togo crop | Random Forest | Random | 0.769 +/- 0.032 |
| Togo crop | Random Forest | Uncertainty | 0.762 +/- 0.045 |
| Togo crop | Random Forest | Hybrid | 0.761 +/- 0.046 |
| Togo crop | Random Forest | Balanced uncertainty | 0.755 +/- 0.030 |

Stage C selection is one-shot from source-model scores, unlike the sequential selection in v1 and Stage B. Split-to-split standard deviation is part of the result, not noise to hide.

## Interpretation

The strongest v2 finding is reliability, not a winning active-learning strategy. Pure uncertainty is fragile when source scores are badly calibrated under prevalence shift: in Brazil it queries positives almost exclusively, and predicted-side quotas cannot repair that when no pool point crosses the predicted-positive threshold. Logistic adaptation, lower target-label weight in Kenya and Togo, and honest spatial-split reporting mattered more than the querying rule. Calibration after adaptation at 100 labels and weight 20 was best in Brazil logistic (mean ECE 0.040) and worst in Kenya Random Forest (mean ECE 0.208); abstaining on the least confident 20 percent captured a disproportionate share of errors in Brazil and Togo, less so in Kenya. Selective accuracy and error capture per strategy are in the strategy table and results/v2_summary_stageA.csv.

## Limitations

- Sensitivity evidence only: not state of the art, not a paper, not live satellite prediction, not farmer-impact evidence.
- No Presto, Galileo or other pretrained remote-sensing comparison was run.
- Brazil pixels are dense and spatially correlated; near-perfect Brazil F1 must not be generalised to new farms or regions.
- Kenya and Togo evaluation sets are small; small F1 differences are noisy.
- Stage A weight/model results use v1 Random-Forest-selected label sets for logistic adaptation too; Stage B logistic selection is sequential and separate.
- F1-queried thresholds are in-sample for adapted models.
- The official CropHarvest repository code was not run or imported; the v1 independent loader was reused.

## Next research step

1. Freeze the best-supported querying rule and test it on one new region or crop task before any general claim.
2. Compare frozen pretrained remote-sensing embeddings under the same label budgets and splits.
3. Replace in-sample threshold selection with cross-fitted adaptation-label thresholds.
4. Only then draft a workshop paper around the verified reliability finding.

## Reproduction

See README.md in the v2 evidence pack for exact commands. Raw CropHarvest data are not redistributed; download from Zenodo record 10251170 under CC BY-SA 4.0.

## Citation

Tseng, G., Zvonkov, I., Nakalembe, C. L., and Kerner, H. CropHarvest: A global dataset for crop-type classification. NeurIPS Datasets and Benchmarks Track, 2021. https://openreview.net/forum?id=JtjzUXPEaCu
