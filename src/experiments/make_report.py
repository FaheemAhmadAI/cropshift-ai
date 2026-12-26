#!/usr/bin/env python3
"""Generate CropShift AI v1 markdown + PDF report from saved CSV outputs only."""
from pathlib import Path
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak, KeepTogether)

ROOT=Path(__file__).resolve().parents[1]; R=ROOT/"results"; F=ROOT/"figures"
TASK={"kenya_maize":"Kenya maize","brazil_coffee":"Brazil coffee","togo_crop":"Togo crop"}
MODEL={"majority":"Majority","logistic":"Logistic regression","random_forest":"Random Forest",
"hist_gradient_boosting":"HistGradientBoosting","temporal_pool_mlp":"Temporal-pool MLP"}
STRAT={"random":"Random","uncertainty":"Uncertainty","diversity":"Diversity","hybrid":"Hybrid"}

audit=pd.read_csv(R/"data_audit.csv"); base=pd.read_csv(R/"baselines.csv")
act=pd.read_csv(R/"active_learning.csv"); summ=pd.read_csv(R/"active_learning_summary.csv")
cal=pd.read_csv(R/"calibration.csv"); sel=pd.read_csv(R/"selective_accuracy.csv")
src=pd.read_csv(R/"source_only_active_eval.csv")
manifest=json.loads((R/"source_manifest.json").read_text())

def f3(x): return f"{x:.3f}"
def pct(x): return f"{100*x:.1f}%"

# Paired active-vs-random differences by seed
piv=act.pivot_table(index=["task","seed","budget"],columns="strategy",values="f1").reset_index()
paired=[]
for task in TASK:
    for strat in ["uncertainty","diversity","hybrid"]:
        d=piv[piv.task==task].copy(); d["diff"]=d[strat]-d["random"]
        by=d.groupby("budget")["diff"].agg(["mean","std","count"]).reset_index()
        for _,r in by.iterrows():
            paired.append({"task":task,"strategy":strat,"budget":int(r.budget),
                           "mean_f1_diff_vs_random":r["mean"],"std_diff":r["std"],"seeds":int(r["count"])})
paired=pd.DataFrame(paired); paired.to_csv(R/"paired_active_vs_random.csv",index=False)

# Best row per task/strategy and at budget 100
best=summ.loc[summ.groupby(["task","strategy"]).f1_mean.idxmax()].sort_values(["task","f1_mean"],ascending=[True,False])
at100=summ[summ.budget==100].copy()
source_mean=src.groupby("task").agg(f1_mean=("f1","mean"),f1_std=("f1","std"),auc_mean=("auc","mean")).reset_index()

lines=[]
lines += ["# CropShift AI v1: Few-label crop classification under geographic shift","",
"Weekend evidence pack, 24-27 December 2026. Prepared for Faheem Ahmad.","",
"## Research question","",
"When a crop-classification model moves to a new region, how few local labels recover performance, and can uncertainty-guided active labelling beat random labelling while calibrated abstention flags unreliable predictions?","",
"## Short answer",""]
for task in TASK:
    s=source_mean[source_mean.task==task].iloc[0]
    b=best[best.task==task].iloc[0]
    lines.append(f"- {TASK[task]}: source-only Random Forest F1 was {f3(s.f1_mean)} on the spatial evaluation split. The best tested adaptation was {STRAT[b.strategy]} with {int(b.budget)} target labels, mean F1 {f3(b.f1_mean)} plus/minus {f3(b.f1_std)} across five seeds.")
lines += ["",
"These are v1 experimental results, not a claim of state of the art and not a live farm prediction system.","",
"## Data and licence","",
"CropHarvest v14 was downloaded from the official Zenodo record 10251170. The official GitHub repository is https://github.com/nasaharvest/cropharvest. The dataset licence recorded on Zenodo is CC BY-SA 4.0. Only the processed files were downloaded: features.tar.gz, labels.geojson and test_features.tar.gz. The 26.7 GB raw eo_data.tar.gz archive was not downloaded. File sizes and SHA-256 hashes are in results/source_manifest.json.","",
"Each sample is a 12-timestep by 18-channel satellite and climate time series, flattened to 216 features for most models. The temporal-pool MLP used mean, standard deviation, minimum, maximum and slope per channel.","",
"## Data audit","",
"| Task | Source train | Source positives | Official labelled test | Test positives | Adaptation pool | Spatial evaluation |",
"|---|---:|---:|---:|---:|---:|---:|"]
for task in TASK:
    a=audit[audit.task==task].set_index("split")
    lines.append(f"| {TASK[task]} | {int(a.loc['source_train','n']):,} | {int(a.loc['source_train','positives']):,} ({pct(a.loc['source_train','positive_rate'])}) | {int(a.loc['official_test_all','n']):,} | {int(a.loc['official_test_all','positives']):,} ({pct(a.loc['official_test_all','positive_rate'])}) | {int(a.loc['adaptation_pool','n']):,} | {int(a.loc['spatial_eval','n']):,} |")
lines += ["",
"Important audit findings:","",
"- Kenya and Brazil source pools contain very few positive examples compared with their official test regions. This prevalence shift makes the fixed 0.5 threshold fragile.",
"- Brazil official test data are dense pixels from two years in the same coffee region. Neighbouring pixels are highly correlated, so 537,454 labelled pixels must not be read as 537,454 independent farms or fields.",
"- For Brazil active learning only, a fixed class-and-file stratified subset of 20,000 labelled pixels was used as the experiment universe. Baselines used the full labelled official test set.",
"- No missing or infinite values were found in the loaded source or labelled test arrays.",
"- Source training rows include duplicated other-crop negatives for Kenya and Brazil, following the documented CropHarvest balancing idea. Unique source rows are recorded in results/data_audit.csv.",
"- Leakage control: adaptation labels and evaluation labels came from disjoint spatial blocks of the official test arrays. Queried labels were never part of the evaluation set.","",
"## Baseline results on the full labelled official test set","",
"| Task | Model | F1 | AUC | Balanced accuracy | Precision | Recall |",
"|---|---|---:|---:|---:|---:|---:|"]
for _,r in base[base.split=="official_test_all"].iterrows():
    lines.append(f"| {TASK[r.task]} | {MODEL[r.model]} | {f3(r.f1)} | {f3(r.auc)} | {f3(r.balanced_accuracy)} | {f3(r.precision)} | {f3(r.recall)} |")
lines += ["",
"Interpretation: AUC and F1 can disagree sharply under prevalence and threshold shift. Brazil Random Forest ranked coffee pixels very well by AUC but predicted no positives at the 0.5 threshold, so its F1 was 0. Logistic regression handled that task much better at the same threshold. Kenya was the hardest geographic transfer: the two official maize regions behaved differently, and no baseline was strong on both.","",
"## Few-label adaptation","",
"Adaptation retrained Random Forest on all source rows plus queried target labels. Each queried target label had sample weight 20. Budgets were 10, 25, 50, 100, 250 and 500 where the adaptation pool allowed. Togo allowed up to 100 and Kenya up to 250 in this split. Five seeds were run for every strategy.","",
"| Task | Strategy | Best budget | Mean F1 | F1 std | Mean AUC |",
"|---|---|---:|---:|---:|---:|"]
for _,r in best.iterrows():
    lines.append(f"| {TASK[r.task]} | {STRAT[r.strategy]} | {int(r.budget)} | {f3(r.f1_mean)} | {f3(r.f1_std)} | {f3(r.auc_mean)} |")
lines += ["","At 100 target labels:","","| Task | Random F1 | Uncertainty F1 | Diversity F1 | Hybrid F1 | Source-only F1 |","|---|---:|---:|---:|---:|---:|"]
for task in TASK:
    vals={r.strategy:r.f1_mean for _,r in at100[at100.task==task].iterrows()}
    s=source_mean[source_mean.task==task].f1_mean.iloc[0]
    lines.append(f"| {TASK[task]} | {f3(vals.get('random',float('nan')))} | {f3(vals.get('uncertainty',float('nan')))} | {f3(vals.get('diversity',float('nan')))} | {f3(vals.get('hybrid',float('nan')))} | {f3(s)} |")
lines += ["",
"Paired seed-by-seed differences against random are saved in results/paired_active_vs_random.csv. A positive mean difference in one task or budget is not enough to claim active learning generally beats random; the claim must survive more regions, more seeds and sensitivity checks on target-label weight.","",
"Main active-learning finding: pure uncertainty was not reliably better than random. It helped Kenya at 100 labels, was close in Togo, and failed badly in Brazil because it queried almost only positive pixels at small budgets, distorting the adapted training prevalence. Hybrid uncertainty plus diversity was more robust in Brazil and Togo, but Brazil dense-pixel correlation means its near-perfect F1 must not be generalised to new farms or regions.","",
"## Calibration and abstention","",
"| Task | Model | ECE | Brier | Selective accuracy at 80% coverage | Errors captured by abstaining on 20% |",
"|---|---|---:|---:|---:|---:|"]
for _,r in cal.iterrows():
    s=sel[(sel.task==r.task)&(sel.model==r.model)&(sel.coverage==0.8)].iloc[0]
    lines.append(f"| {TASK[r.task]} | {MODEL[r.model]} | {f3(r.ece)} | {f3(r.brier)} | {pct(s.selective_accuracy)} | {pct(s.errors_captured_in_abstained)} |")
lines += ["",
"Abstention is useful only if low-confidence predictions contain a disproportionate share of errors. The selective-accuracy curves and calibration bins are saved as CSV files and figures. Confidence is not treated as truth.","",
"## Limitations","",
"- This is a weekend v1, not a finished paper. No comparison with Presto, Galileo or other pretrained remote-sensing models was run.",
"- The country bounding-box loader was reimplemented from the documented CropHarvest task logic; the official package code was not imported.",
"- Target-label weight 20 was fixed before seeing active-learning outcomes and was not tuned. Sensitivity analysis is required.",
"- Brazil dense pixels are spatially correlated. Effective sample size is far smaller than pixel count.",
"- Kenya adaptation and evaluation regions are small. Results may change with another spatial split.",
"- Togo has only 306 official evaluation points, so small differences are noisy.",
"- No field validation, farmer interview, buyer validation or live satellite inference was done.","",
"## Next steps","",
"1. Repeat with more spatial splits and target-label weights 1, 5, 20 and 50.",
"2. Add logistic-regression adaptation, because it was the strongest Brazil baseline and may adapt differently from Random Forest.",
"3. Compare frozen pretrained remote-sensing embeddings if compute and licence checks allow.",
"4. Add threshold selection on adaptation labels only, never on evaluation labels.",
"5. Test one new region or crop task before making a general claim.",
"6. Turn the strongest verified result into a workshop paper draft only after the sensitivity checks.","",
"## Portfolio claims that are supported","",
"- Built a reproducible CropHarvest experiment pipeline for few-label crop classification under geographic shift across Kenya maize, Brazil coffee and Togo crop tasks.",
"- Audited class prevalence, spatial leakage risk and dense-pixel correlation before modelling.",
"- Compared majority, logistic regression, Random Forest, HistGradientBoosting and a temporal-pool MLP on CPU.",
"- Ran random, uncertainty, diversity and hybrid active-labelling strategies across five seeds and multiple label budgets.",
"- Measured calibration, Brier score, selective accuracy and error capture for abstention.",
"",
"Do not claim state of the art, live prediction, farmer impact or a published paper from v1.","",
"## Reproduction","",
"See README.md in the evidence pack for exact commands. Raw CropHarvest data are not redistributed in the zip; download them from Zenodo record 10251170 under CC BY-SA 4.0.","",
"## Citation","",
"Tseng, G., Zvonkov, I., Nakalembe, C. L., and Kerner, H. CropHarvest: A global dataset for crop-type classification. NeurIPS Datasets and Benchmarks Track, 2021. https://openreview.net/forum?id=JtjzUXPEaCu",""]

md="\n".join(lines)+"\n"
(ROOT/"report.md").write_text(md)

# PDF
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name="Small",parent=styles["BodyText"],fontSize=9,leading=12))
story=[]
def H(text,level=1): story.append(Paragraph(text,styles[f"Heading{level}"]))
def P(text): story.append(Paragraph(text.replace("\n","<br/>"),styles["BodyText"])); story.append(Spacer(1,3*mm))
def bullets(items):
    for x in items: story.append(Paragraph(x,styles["BodyText"],bulletText="-"))
    story.append(Spacer(1,3*mm))
def table(data,widths=None):
    t=Table(data,colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#315c4d")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#cbd5cb")),
        ("FONTSIZE",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#eef4ef")])]))
    story.append(t); story.append(Spacer(1,4*mm))
def fig(name,caption):
    p=F/name
    if p.exists():
        story.append(Image(str(p),width=170*mm,height=58*mm))
        story.append(Paragraph(caption,styles["Small"])); story.append(Spacer(1,4*mm))

H("CropShift AI v1",1); P("Few-label crop classification under geographic shift. Weekend evidence pack, 24-27 December 2026. Prepared for Faheem Ahmad.")
H("Research question",2); P("When a crop-classification model moves to a new region, how few local labels recover performance, and can uncertainty-guided active labelling beat random labelling while calibrated abstention flags unreliable predictions?")
H("Short answer",2)
bullets([f"{TASK[t]}: source-only Random Forest F1 {f3(source_mean[source_mean.task==t].f1_mean.iloc[0])}; best tested adaptation {STRAT[best[best.task==t].iloc[0].strategy]} with {int(best[best.task==t].iloc[0].budget)} labels, mean F1 {f3(best[best.task==t].iloc[0].f1_mean)} plus/minus {f3(best[best.task==t].iloc[0].f1_std)}." for t in TASK])
P("These are v1 experimental results, not state of the art and not a live farm prediction system.")
H("Data and audit",2)
P("CropHarvest v14, Zenodo record 10251170, CC BY-SA 4.0. Processed files only; the 26.7 GB raw archive was not downloaded. Each sample is 12 timesteps by 18 channels.")
data=[["Task","Source","Source pos.","Official test","Test pos.","Adapt pool","Spatial eval"]]
for task in TASK:
    a=audit[audit.task==task].set_index("split")
    data.append([TASK[task],f"{int(a.loc['source_train','n']):,}",f"{int(a.loc['source_train','positives']):,}",
                 f"{int(a.loc['official_test_all','n']):,}",f"{int(a.loc['official_test_all','positives']):,}",
                 f"{int(a.loc['adaptation_pool','n']):,}",f"{int(a.loc['spatial_eval','n']):,}"])
table(data)
fig("class_balance.png","Class balance by split. Brazil counts are dense correlated pixels, not independent fields.")
bullets(["Kenya and Brazil have severe source-to-test prevalence shift.",
"Brazil active learning used a fixed 20,000-pixel stratified subset; baselines used the full labelled official test set.",
"Adaptation and evaluation labels came from disjoint spatial blocks.",
"No missing or infinite values were found in loaded arrays."])
H("Baselines: full labelled official test",2)
data=[["Task","Model","F1","AUC","Balanced acc.","Precision","Recall"]]
for _,r in base[base.split=="official_test_all"].iterrows():
    data.append([TASK[r.task],MODEL[r.model],f3(r.f1),f3(r.auc),f3(r.balanced_accuracy),f3(r.precision),f3(r.recall)])
table(data)
fig("baseline_f1.png","Baseline F1 at threshold 0.5. AUC and F1 can disagree under prevalence shift.")
fig("confusion_matrices_rf.png","Random Forest confusion matrices on the full labelled official test set.")
P("Brazil Random Forest ranked pixels well by AUC but predicted no positives at threshold 0.5, so F1 was 0. Logistic regression handled Brazil far better at that threshold. Kenya was the hardest geographic transfer.")
H("Few-label adaptation",2)
P("Random Forest was retrained on source rows plus queried target labels, target-label weight 20, five seeds per strategy.")
data=[["Task","Strategy","Best budget","Mean F1","Std","Mean AUC"]]
for _,r in best.iterrows(): data.append([TASK[r.task],STRAT[r.strategy],int(r.budget),f3(r.f1_mean),f3(r.f1_std),f3(r.auc_mean)])
table(data)
fig("label_budget_curves.png","Label-budget curves on the disjoint spatial evaluation split. Dashed line is source-only Random Forest on the same split.")
H("Calibration and abstention",2)
data=[["Task","Model","ECE","Brier","Selective acc. 80%","Errors captured"]]
for _,r in cal.iterrows():
    s=sel[(sel.task==r.task)&(sel.model==r.model)&(sel.coverage==0.8)].iloc[0]
    data.append([TASK[r.task],MODEL[r.model],f3(r.ece),f3(r.brier),pct(s.selective_accuracy),pct(s.errors_captured_in_abstained)])
table(data)
fig("selective_accuracy.png","Selective accuracy as coverage falls. Lower coverage means more abstention.")
fig("calibration.png","Calibration: mean predicted probability against observed positive rate.")
H("Limitations and next steps",2)
bullets(["Weekend v1 only; no Presto or Galileo comparison.",
"Target-label weight 20 was fixed and needs sensitivity analysis.",
"Brazil pixels are spatially correlated; effective sample size is much smaller than pixel count.",
"Kenya and Togo evaluation sets are small, so differences are noisy.",
"No field validation, buyer validation or live satellite inference."])
P("Pure uncertainty failed in Brazil because it queried almost only positive pixels at small budgets, distorting adapted training prevalence. Hybrid uncertainty plus diversity was more robust, but Brazil dense-pixel correlation prevents generalising its near-perfect F1 to new farms or regions.")
P("Next: more spatial splits, target-weight sensitivity, logistic adaptation, threshold selection on adaptation labels only, pretrained embedding comparison, and one new region before any general claim.")
H("Supported portfolio claims",2)
bullets(["Built a reproducible CropHarvest pipeline across Kenya maize, Brazil coffee and Togo crop tasks.",
"Audited prevalence shift, spatial leakage risk and dense-pixel correlation.",
"Compared five CPU baselines and four active-labelling strategies across five seeds.",
"Measured calibration and abstention with ECE, Brier score, selective accuracy and error capture."])
P("Do not claim state of the art, live prediction, farmer impact or a published paper from v1.")
H("Citation",2); P("Tseng, G., Zvonkov, I., Nakalembe, C. L., and Kerner, H. CropHarvest: A global dataset for crop-type classification. NeurIPS Datasets and Benchmarks Track, 2021.")
doc=SimpleDocTemplate(str(ROOT/"report.pdf"),pagesize=A4,leftMargin=16*mm,rightMargin=16*mm,topMargin=16*mm,bottomMargin=16*mm,
                      title="CropShift AI v1",author="Faheem Ahmad")
doc.build(story)
print("wrote",ROOT/"report.md",ROOT/"report.pdf")
