# CropShift AI v1: Few-label crop classification under geographic shift

Weekend evidence pack, 24-27 December 2026. Prepared for Faheem Ahmad.

## Research question

When a crop-classification model moves to a new region, how few local labels recover performance, and can uncertainty-guided active labelling beat random labelling while calibrated abstention flags unreliable predictions?

## Short answer

- Kenya maize: source-only Random Forest F1 was 0.624 on the spatial evaluation split. The best tested adaptation was Uncertainty with 100 target labels, mean F1 0.664 plus/minus 0.024 across five seeds.
- Brazil coffee: source-only Random Forest F1 was 0.000 on the spatial evaluation split. The best tested adaptation was Hybrid with 500 target labels, mean F1 0.999 plus/minus 0.000 across five seeds.
- Togo crop: source-only Random Forest F1 was 0.757 on the spatial evaluation split. The best tested adaptation was Hybrid with 50 target labels, mean F1 0.771 plus/minus 0.024 across five seeds.

These are v1 experimental results, not a claim of state of the art and not a live farm prediction system.

## Data and licence

CropHarvest v14 was downloaded from the official Zenodo record 10251170. The official GitHub repository is https://github.com/nasaharvest/cropharvest. The dataset licence recorded on Zenodo is CC BY-SA 4.0. Only the processed files were downloaded: features.tar.gz, labels.geojson and test_features.tar.gz. The 26.7 GB raw eo_data.tar.gz archive was not downloaded. File sizes and SHA-256 hashes are in results/source_manifest.json.

Each sample is a 12-timestep by 18-channel satellite and climate time series, flattened to 216 features for most models. The temporal-pool MLP used mean, standard deviation, minimum, maximum and slope per channel.

## Data audit

| Task | Source train | Source positives | Official labelled test | Test positives | Adaptation pool | Spatial evaluation |
|---|---:|---:|---:|---:|---:|---:|
| Kenya maize | 6,608 | 264 (4.0%) | 898 | 575 (64.0%) | 360 | 538 |
| Brazil coffee | 4,255 | 30 (0.7%) | 537,454 | 174,026 (32.4%) | 270,632 | 266,822 |
| Togo crop | 994 | 574 (57.7%) | 306 | 106 (34.6%) | 153 | 153 |

Important audit findings:

- Kenya and Brazil source pools contain very few positive examples compared with their official test regions. This prevalence shift makes the fixed 0.5 threshold fragile.
- Brazil official test data are dense pixels from two years in the same coffee region. Neighbouring pixels are highly correlated, so 537,454 labelled pixels must not be read as 537,454 independent farms or fields.
- For Brazil active learning only, a fixed class-and-file stratified subset of 20,000 labelled pixels was used as the experiment universe. Baselines used the full labelled official test set.
- No missing or infinite values were found in the loaded source or labelled test arrays.
- Source training rows include duplicated other-crop negatives for Kenya and Brazil, following the documented CropHarvest balancing idea. Unique source rows are recorded in results/data_audit.csv.
- Leakage control: adaptation labels and evaluation labels came from disjoint spatial blocks of the official test arrays. Queried labels were never part of the evaluation set.

## Baseline results on the full labelled official test set

| Task | Model | F1 | AUC | Balanced accuracy | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| Kenya maize | Majority | 0.000 | 0.500 | 0.500 | 0.000 | 0.000 |
| Kenya maize | Logistic regression | 0.721 | 0.598 | 0.522 | 0.653 | 0.805 |
| Kenya maize | Random Forest | 0.398 | 0.646 | 0.580 | 0.821 | 0.263 |
| Kenya maize | HistGradientBoosting | 0.544 | 0.576 | 0.611 | 0.793 | 0.414 |
| Kenya maize | Temporal-pool MLP | 0.054 | 0.727 | 0.511 | 0.889 | 0.028 |
| Brazil coffee | Majority | 0.000 | 0.500 | 0.500 | 0.000 | 0.000 |
| Brazil coffee | Logistic regression | 0.938 | 0.994 | 0.962 | 0.906 | 0.972 |
| Brazil coffee | Random Forest | 0.000 | 0.997 | 0.500 | 0.000 | 0.000 |
| Brazil coffee | HistGradientBoosting | 0.000 | 0.973 | 0.500 | 0.000 | 0.000 |
| Brazil coffee | Temporal-pool MLP | 0.000 | 0.607 | 0.500 | 0.000 | 0.000 |
| Togo crop | Majority | 0.515 | 0.500 | 0.500 | 0.346 | 1.000 |
| Togo crop | Logistic regression | 0.734 | 0.871 | 0.803 | 0.627 | 0.887 |
| Togo crop | Random Forest | 0.763 | 0.904 | 0.832 | 0.641 | 0.943 |
| Togo crop | HistGradientBoosting | 0.738 | 0.895 | 0.808 | 0.623 | 0.906 |
| Togo crop | Temporal-pool MLP | 0.709 | 0.874 | 0.781 | 0.591 | 0.887 |

Interpretation: AUC and F1 can disagree sharply under prevalence and threshold shift. Brazil Random Forest ranked coffee pixels very well by AUC but predicted no positives at the 0.5 threshold, so its F1 was 0. Logistic regression handled that task much better at the same threshold. Kenya was the hardest geographic transfer: the two official maize regions behaved differently, and no baseline was strong on both.

## Few-label adaptation

Adaptation retrained Random Forest on all source rows plus queried target labels. Each queried target label had sample weight 20. Budgets were 10, 25, 50, 100, 250 and 500 where the adaptation pool allowed. Togo allowed up to 100 and Kenya up to 250 in this split. Five seeds were run for every strategy.

| Task | Strategy | Best budget | Mean F1 | F1 std | Mean AUC |
|---|---|---:|---:|---:|---:|
| Brazil coffee | Hybrid | 500 | 0.999 | 0.000 | 1.000 |
| Brazil coffee | Random | 500 | 0.995 | 0.002 | 1.000 |
| Brazil coffee | Diversity | 500 | 0.993 | 0.001 | 1.000 |
| Brazil coffee | Uncertainty | 500 | 0.766 | 0.166 | 0.995 |
| Kenya maize | Uncertainty | 100 | 0.664 | 0.024 | 0.878 |
| Kenya maize | Random | 50 | 0.660 | 0.064 | 0.870 |
| Kenya maize | Diversity | 25 | 0.656 | 0.022 | 0.869 |
| Kenya maize | Hybrid | 50 | 0.641 | 0.022 | 0.871 |
| Togo crop | Hybrid | 50 | 0.771 | 0.024 | 0.902 |
| Togo crop | Diversity | 50 | 0.769 | 0.011 | 0.906 |
| Togo crop | Uncertainty | 50 | 0.765 | 0.019 | 0.898 |
| Togo crop | Random | 100 | 0.753 | 0.016 | 0.897 |

At 100 target labels:

| Task | Random F1 | Uncertainty F1 | Diversity F1 | Hybrid F1 | Source-only F1 |
|---|---:|---:|---:|---:|---:|
| Kenya maize | 0.634 | 0.664 | 0.637 | 0.617 | 0.624 |
| Brazil coffee | 0.961 | 0.623 | 0.965 | 0.965 | 0.000 |
| Togo crop | 0.753 | 0.750 | 0.756 | 0.750 | 0.757 |

Paired seed-by-seed differences against random are saved in results/paired_active_vs_random.csv. A positive mean difference in one task or budget is not enough to claim active learning generally beats random; the claim must survive more regions, more seeds and sensitivity checks on target-label weight.

Main active-learning finding: pure uncertainty was not reliably better than random. It helped Kenya at 100 labels, was close in Togo, and failed badly in Brazil because it queried almost only positive pixels at small budgets, distorting the adapted training prevalence. Hybrid uncertainty plus diversity was more robust in Brazil and Togo, but Brazil dense-pixel correlation means its near-perfect F1 must not be generalised to new farms or regions.

## Calibration and abstention

| Task | Model | ECE | Brier | Selective accuracy at 80% coverage | Errors captured by abstaining on 20% |
|---|---|---:|---:|---:|---:|
| Kenya maize | Logistic regression | 0.192 | 0.278 | 58.8% | 25.6% |
| Kenya maize | Random Forest | 0.179 | 0.191 | 71.9% | 30.1% |
| Kenya maize | HistGradientBoosting | 0.084 | 0.155 | 82.3% | 33.9% |
| Kenya maize | Temporal-pool MLP | 0.309 | 0.282 | 54.9% | 30.5% |
| Brazil coffee | Logistic regression | 0.080 | 0.037 | 99.7% | 93.7% |
| Brazil coffee | Random Forest | 0.271 | 0.243 | 86.2% | 64.5% |
| Brazil coffee | HistGradientBoosting | 0.310 | 0.310 | 85.1% | 61.5% |
| Brazil coffee | Temporal-pool MLP | 0.249 | 0.268 | 75.2% | 36.0% |
| Togo crop | Logistic regression | 0.148 | 0.157 | 82.8% | 34.4% |
| Togo crop | Random Forest | 0.156 | 0.150 | 85.2% | 40.0% |
| Togo crop | HistGradientBoosting | 0.195 | 0.181 | 81.1% | 30.3% |
| Togo crop | Temporal-pool MLP | 0.168 | 0.181 | 77.9% | 34.1% |

Abstention is useful only if low-confidence predictions contain a disproportionate share of errors. The selective-accuracy curves and calibration bins are saved as CSV files and figures. Confidence is not treated as truth.

## Limitations

- This is a weekend v1, not a finished paper. No comparison with Presto, Galileo or other pretrained remote-sensing models was run.
- The country bounding-box loader was reimplemented from the documented CropHarvest task logic; the official package code was not imported.
- Target-label weight 20 was fixed before seeing active-learning outcomes and was not tuned. Sensitivity analysis is required.
- Brazil dense pixels are spatially correlated. Effective sample size is far smaller than pixel count.
- Kenya adaptation and evaluation regions are small. Results may change with another spatial split.
- Togo has only 306 official evaluation points, so small differences are noisy.
- No field validation, farmer interview, buyer validation or live satellite inference was done.

## Next steps

1. Repeat with more spatial splits and target-label weights 1, 5, 20 and 50.
2. Add logistic-regression adaptation, because it was the strongest Brazil baseline and may adapt differently from Random Forest.
3. Compare frozen pretrained remote-sensing embeddings if compute and licence checks allow.
4. Add threshold selection on adaptation labels only, never on evaluation labels.
5. Test one new region or crop task before making a general claim.
6. Turn the strongest verified result into a workshop paper draft only after the sensitivity checks.

## Portfolio claims that are supported

- Built a reproducible CropHarvest experiment pipeline for few-label crop classification under geographic shift across Kenya maize, Brazil coffee and Togo crop tasks.
- Audited class prevalence, spatial leakage risk and dense-pixel correlation before modelling.
- Compared majority, logistic regression, Random Forest, HistGradientBoosting and a temporal-pool MLP on CPU.
- Ran random, uncertainty, diversity and hybrid active-labelling strategies across five seeds and multiple label budgets.
- Measured calibration, Brier score, selective accuracy and error capture for abstention.

Do not claim state of the art, live prediction, farmer impact or a published paper from v1.

## Reproduction

See README.md in the evidence pack for exact commands. Raw CropHarvest data are not redistributed in the zip; download them from Zenodo record 10251170 under CC BY-SA 4.0.

## Citation

Tseng, G., Zvonkov, I., Nakalembe, C. L., and Kerner, H. CropHarvest: A global dataset for crop-type classification. NeurIPS Datasets and Benchmarks Track, 2021. https://openreview.net/forum?id=JtjzUXPEaCu

