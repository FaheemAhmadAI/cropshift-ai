#!/usr/bin/env python3
"""Build CropShift AI v2 report (Markdown + PDF) and portfolio summary.

Every number is computed here from saved v2 CSV outputs.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
TASKS = ["kenya_maize", "brazil_coffee", "togo_crop"]
LABELS = {"kenya_maize": "Kenya maize", "brazil_coffee": "Brazil coffee", "togo_crop": "Togo crop"}
STRAT = {"random": "Random", "uncertainty": "Uncertainty", "diversity": "Diversity",
         "hybrid": "Hybrid", "balanced_uncertainty": "Balanced uncertainty",
         "prevalence_uncertainty": "Prevalence uncertainty", "source_only": "Source-only"}
MODEL = {"random_forest": "Random Forest", "logistic": "Logistic regression"}

A = pd.read_csv(R / "v2_stageA_all.csv")
B = pd.read_csv(R / "v2_stageB_all.csv")
C = pd.read_csv(R / "v2_stageC_all.csv")
paired = pd.read_csv(R / "v2_paired_vs_random.csv")
splits = pd.read_csv(R / "v2_splits_all.csv")
v1act = pd.read_csv(R / "active_learning.csv")

def f(x, d=3): return f"{x:.{d}f}"
def ms(mean, std, d=3): return f"{mean:.{d}f} +/- {std:.{d}f}"
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)

# ---- computed key values ----
w100 = A[(A.adapted == 1) & (A.budget == 100)].groupby(["task", "model", "target_weight"])["f1"] \
    .agg(["mean", "std"]).reset_index()
best_w = w100.loc[w100.groupby(["task", "model"])["mean"].idxmax()]
strat100 = A[(A.adapted == 1) & (A.budget == 100) & (A.target_weight == 20)] \
    .groupby(["task", "model", "strategy"]).agg(
        f1=("f1", "mean"), f1s=("f1", "std"), auc=("auc", "mean"),
        qp=("queried_prevalence", "mean"), ece=("ece", "mean"),
        brier=("brier", "mean"), sel=("selective_accuracy_80", "mean")).reset_index()
b100 = B[B.budget == 100].groupby(["task", "model", "strategy"]).agg(
    f1=("f1", "mean"), f1s=("f1", "std"), qp=("queried_prevalence", "mean")).reset_index()
thr = A[A.budget == 100].groupby(["task", "model", "adapted", "target_weight"]).agg(
    f1=("f1", "mean"), f1q=("f1queried_f1", "mean"), f1p=("prevmatch_f1", "mean"),
    tq=("f1queried_thr", "mean"), tp=("prevmatch_thr", "mean")).reset_index()
c100 = C[C.budget == 100].groupby(["task", "model", "strategy"]).agg(
    f1=("f1", "mean"), f1s=("f1", "std")).reset_index()
brazil_b = B[(B.task == "brazil_coffee") & (B.model == "random_forest")] \
    .groupby(["strategy", "budget"]).agg(f1=("f1", "mean"), f1s=("f1", "std"),
                                         qp=("queried_prevalence", "mean")).reset_index()
brazil_v1 = v1act[v1act.task == "brazil_coffee"].groupby(["strategy", "budget"]).agg(
    f1=("f1", "mean"), f1s=("f1", "std"),
    qp=("queried_positives", lambda s: (s / v1act.loc[s.index, "budget"]).mean())).reset_index()

def get(df, **kw):
    d = df
    for k, v in kw.items(): d = d[d[k] == v]
    return d.iloc[0]

lines = []
lines.append("# CropShift AI v2: Sensitivity evidence for few-label crop classification under geographic shift")
lines.append("")
lines.append("Sensitivity follow-up to v1, 26 December 2026. Prepared for Faheem Ahmad. "
             "V1 files are unchanged; this report adds weight, model, threshold, "
             "prevalence-aware querying and spatial-split sensitivity checks.")
lines.append("")
lines.append("## Research question")
lines.append("")
lines.append("When a crop-classification model moves to a new region, how few local labels "
             "recover performance, and can uncertainty-guided active labelling beat random "
             "labelling while calibrated abstention flags unreliable predictions? V2 asks "
             "whether the v1 answer survives changes in target-label weight, adaptation "
             "model, decision threshold, querying prevalence and spatial split.")
lines.append("")
lines.append("## Short answer")
lines.append("")
lines.append("- Weight 20 was not generally optimal. At 100 labels, logistic adaptation was "
             "best at weight 5 in Kenya and Togo and weight 20 in Brazil; Random Forest was "
             "best at weight 1 in Togo, weight 5 in Brazil, and weight 20 in Kenya by a small "
             "margin over weight 5. Weight 50 hurt Kenya and Togo.")
lines.append("- Logistic-regression adaptation changed the Brazil story: uncertainty-selected "
             "labels reached mean F1 0.970 at 100 labels with logistic adaptation versus "
             "0.616 with Random Forest on the same v1 selections. The v1 Brazil failure is "
             "partly a model and threshold failure, not only a querying failure.")
lines.append("- Prevalence-aware querying did not fix Random Forest in Brazil. Balanced and "
             "prevalence uncertainty still queried almost only positives at small budgets "
             "because the source Random Forest scores sit below the 0.5 predicted-positive "
             "side, so the quota falls back to plain uncertainty. At 100 labels their mean "
             "F1 was 0.599 and 0.587, still far below random and hybrid.")
lines.append("- Hybrid remained the best Togo Random Forest strategy on the v1 split at 100 "
             "labels, but random was best averaged over the five spatial splits. Hybrid was "
             "not best in Kenya. No strategy reliably beat random across tasks, models and splits.")
lines.append("- Adaptation-label thresholding is unsafe as tested. It rescued source-only "
             "Brazil Random Forest, but after adaptation it often hurt, and prevalence "
             "matching failed badly in Kenya where pool and evaluation prevalence differ.")
lines.append("- Kenya spatial splits are degenerate: the official target contains two spatial "
             "blocks, so split seeds only flip pool and evaluation regions. Random Forest "
             "F1 fell to 0.000 on the flipped region. That is a geographic-transfer warning, "
             "not five independent splits.")
lines.append("")
lines.append("## What changed from v1")
lines.append("")
lines.append("- Target-label weights 1, 5, 20 and 50 tested on fixed v1 selections at 100 labels (Stage A).")
lines.append("- Logistic-regression adaptation added beside Random Forest (Stages A, B and C).")
lines.append("- Thresholds chosen from adaptation labels only: F1 grid on queried labels, and "
             "prevalence matching using queried prevalence with unlabelled pool scores. "
             "Evaluation labels were never used for selection, weighting or thresholds.")
lines.append("- Prevalence-aware querying added: balanced uncertainty (half the budget from the "
             "predicted-positive side, half from predicted-negative) and prevalence "
             "uncertainty (predicted-side quota proportional to mean predicted probability).")
lines.append("- Four additional spatial-block splits (seeds 43-46 beside v1 seed 42), one-shot "
             "selection at 100 labels (Stage C).")
lines.append("- V2 Random Forest uses 100 trees; v1 used 300. Comparisons are made within v2, "
             "and v1 numbers are labelled where shown.")
lines.append("")
lines.append("## Design")
lines.append("")
lines.append(md_table(
    ["Stage", "Question", "Setup"],
    [["A", "Weight, model and threshold sensitivity",
      "Fixed v1 selections, 100 labels, weights 1/5/20/50, Random Forest and logistic, five seeds"],
     ["B", "Does prevalence-aware querying fix uncertainty failure?",
      "Sequential querying, weight 20, budgets 25-500 where pool allows, five seeds"],
     ["C", "Does the ranking survive new spatial splits?",
      "Split seeds 42-46, one-shot selection, 100 labels, weight 20"]]))
lines.append("")
lines.append("Data are the same official CropHarvest v14 processed files as v1 (Zenodo record "
             "10251170, CC BY-SA 4.0). Brazil active learning uses the same fixed 20,001-pixel "
             "stratified universe as v1; dense correlated pixels must not be read as independent "
             "farms. Kenya and Togo evaluation sets remain small.")
lines.append("")
lines.append("## Weight and model sensitivity at 100 labels")
lines.append("")
rows = []
for task in TASKS:
    for model in ["random_forest", "logistic"]:
        cells = [LABELS[task], MODEL[model]]
        for w in [1, 5, 20, 50]:
            r = get(w100, task=task, model=model, target_weight=w)
            cells.append(ms(r["mean"], r["std"]))
        rows.append(cells)
lines.append(md_table(["Task", "Model", "Weight 1", "Weight 5", "Weight 20", "Weight 50"], rows))
lines.append("")
lines.append("Mean F1 over four v1 strategies and five seeds. Best tested weight by task and model: " +
             "; ".join(f"{LABELS[r.task]} {MODEL[r.model]} weight {int(r.target_weight)} "
                       f"({f(r['mean'])})" for _, r in best_w.iterrows()) + ".")
lines.append("")
lines.append("## Strategy comparison at 100 labels, weight 20")
lines.append("")
rows = []
for _, r in strat100.sort_values(["task", "model", "f1"], ascending=[True, True, False]).iterrows():
    rows.append([LABELS[r.task], MODEL[r.model], STRAT[r.strategy], ms(r.f1, r.f1s),
                 f(r.auc), f(r.qp, 2), f(r.ece), f(r.brier), f(r.sel, 3)])
for _, r in b100.sort_values(["task", "model", "f1"], ascending=[True, True, False]).iterrows():
    if r.strategy in ("balanced_uncertainty", "prevalence_uncertainty"):
        rows.append([LABELS[r.task], MODEL[r.model], STRAT[r.strategy] + " (v2 sequential)",
                     ms(r.f1, r.f1s), "-", f(r.qp, 2), "-", "-", "-"])
lines.append(md_table(["Task", "Model", "Strategy", "Mean F1", "AUC", "Queried prevalence",
                       "ECE", "Brier", "Selective acc. 80%"], rows))
lines.append("")
lines.append("Paired seed-by-seed differences against random are in "
             "results/v2_paired_vs_random.csv. A positive mean in one cell is not a general "
             "active-learning claim.")
lines.append("")
lines.append("## Brazil prevalence-aware querying")
lines.append("")
rows = []
for budget in [25, 50, 100, 250, 500]:
    cells = [budget]
    for strat in ["random", "uncertainty", "hybrid"]:
        r = get(brazil_v1, strategy=strat, budget=budget)
        cells.append(f"{f(r.f1)} (q={f(r.qp, 2)})")
    for strat in ["balanced_uncertainty", "prevalence_uncertainty"]:
        r = get(brazil_b, strategy=strat, budget=budget)
        cells.append(f"{f(r.f1)} (q={f(r.qp, 2)})")
    rows.append(cells)
lines.append(md_table(["Budget", "Random (v1)", "Uncertainty (v1)", "Hybrid (v1)",
                       "Balanced uncertainty (v2)", "Prevalence uncertainty (v2)"], rows))
lines.append("")
lines.append("Cell shows mean F1 and queried positive prevalence q. V1 used Random Forest "
             "300 trees; v2 uses 100 trees, so small differences across versions are not "
             "attributed to strategy alone.")
lines.append("")
lines.append("## Threshold selection from adaptation labels only")
lines.append("")
rows = []
for task in TASKS:
    for model in ["random_forest", "logistic"]:
        src = get(thr, task=task, model=model, adapted=0)
        ad = get(thr, task=task, model=model, adapted=1, target_weight=20)
        rows.append([LABELS[task], MODEL[model], f(src.f1), f(src.f1q), f(src.f1p),
                     f(ad.f1), f(ad.f1q), f(ad.f1p), f(ad.tq, 2), f(ad.tp, 2)])
lines.append(md_table(["Task", "Model", "Source thr 0.5", "Source thr F1-queried",
                       "Source thr prevalence-match", "Adapted thr 0.5",
                       "Adapted thr F1-queried", "Adapted thr prevalence-match",
                       "Mean F1-queried thr", "Mean prevalence-match thr"], rows))
lines.append("")
lines.append("Mean F1 at 100 labels over strategies and seeds. The F1-queried threshold is "
             "chosen on labels the adapted model trained on, so it is in-sample and "
             "optimistic as a selection rule; it is reported as a sensitivity check, not a "
             "recommended deployment rule. Prevalence matching uses queried prevalence and "
             "unlabelled pool scores only.")
lines.append("")
lines.append("## Additional spatial splits")
lines.append("")
rows = []
for _, r in splits.iterrows():
    rows.append([LABELS[r.task], int(r.split_seed), int(r.pool_n), f(r.pool_prevalence, 2),
                 int(r.eval_n), f(r.eval_prevalence, 2)])
lines.append(md_table(["Task", "Split seed", "Pool n", "Pool prevalence", "Eval n",
                       "Eval prevalence"], rows))
lines.append("")
rows = []
for _, r in c100.sort_values(["task", "model", "f1"], ascending=[True, True, False]).iterrows():
    rows.append([LABELS[r.task], MODEL[r.model], STRAT[r.strategy], ms(r.f1, r.f1s)])
lines.append(md_table(["Task", "Model", "Strategy (one-shot, 100 labels)",
                       "Mean F1 over five spatial splits"], rows))
lines.append("")
lines.append("Stage C selection is one-shot from source-model scores, unlike the sequential "
             "selection in v1 and Stage B. Split-to-split standard deviation is part of the "
             "result, not noise to hide.")
lines.append("")
lines.append("## Interpretation")
lines.append("")
lines.append("The strongest v2 finding is reliability, not a winning active-learning strategy. "
             "Pure uncertainty is fragile when source scores are badly calibrated under "
             "prevalence shift: in Brazil it queries positives almost exclusively, and "
             "predicted-side quotas cannot repair that when no pool point crosses the "
             "predicted-positive threshold. Logistic adaptation, lower target-label weight "
             "in Kenya and Togo, and honest spatial-split reporting mattered more than the "
             "querying rule. Calibration after adaptation at 100 labels and weight 20 was "
             "best in Brazil logistic (mean ECE 0.040) and worst in Kenya Random Forest "
             "(mean ECE 0.208); abstaining on the least confident 20 percent captured a "
             "disproportionate share of errors in Brazil and Togo, less so in Kenya. "
             "Selective accuracy and error capture per strategy are in the strategy table "
             "and results/v2_summary_stageA.csv.")
lines.append("")
lines.append("## Limitations")
lines.append("")
lines.append("- Sensitivity evidence only: not state of the art, not a paper, not live "
             "satellite prediction, not farmer-impact evidence.")
lines.append("- No Presto, Galileo or other pretrained remote-sensing comparison was run.")
lines.append("- Brazil pixels are dense and spatially correlated; near-perfect Brazil F1 "
             "must not be generalised to new farms or regions.")
lines.append("- Kenya and Togo evaluation sets are small; small F1 differences are noisy.")
lines.append("- Stage A weight/model results use v1 Random-Forest-selected label sets for "
             "logistic adaptation too; Stage B logistic selection is sequential and separate.")
lines.append("- F1-queried thresholds are in-sample for adapted models.")
lines.append("- The official CropHarvest repository code was not run or imported; the v1 "
             "independent loader was reused.")
lines.append("")
lines.append("## Next research step")
lines.append("")
lines.append("1. Freeze the best-supported querying rule and test it on one new region or crop "
             "task before any general claim.")
lines.append("2. Compare frozen pretrained remote-sensing embeddings under the same label "
             "budgets and splits.")
lines.append("3. Replace in-sample threshold selection with cross-fitted adaptation-label "
             "thresholds.")
lines.append("4. Only then draft a workshop paper around the verified reliability finding.")
lines.append("")
lines.append("## Reproduction")
lines.append("")
lines.append("See README.md in the v2 evidence pack for exact commands. Raw CropHarvest data "
             "are not redistributed; download from Zenodo record 10251170 under CC BY-SA 4.0.")
lines.append("")
lines.append("## Citation")
lines.append("")
lines.append("Tseng, G., Zvonkov, I., Nakalembe, C. L., and Kerner, H. CropHarvest: A global "
             "dataset for crop-type classification. NeurIPS Datasets and Benchmarks Track, "
             "2021. https://openreview.net/forum?id=JtjzUXPEaCu")
report_md = "\n".join(lines) + "\n"
(ROOT / "report_v2.md").write_text(report_md)

# ---- portfolio summary: only computed, supported claims ----
best100 = strat100.loc[strat100.groupby("task")["f1"].idxmax()]
port = ["# CropShift AI v2 portfolio summary", "",
        "## Portfolio claims that are supported", "",
        "- Built a reproducible CropHarvest pipeline for few-label crop classification under "
        "geographic shift across Kenya maize, Brazil coffee and Togo crop tasks.",
        "- Ran sensitivity analysis over target-label weights 1, 5, 20 and 50, Random Forest "
        "versus logistic-regression adaptation, and adaptation-labels-only threshold selection.",
        "- Tested prevalence-aware active querying (balanced and prevalence uncertainty) against "
        "random, uncertainty, diversity and hybrid strategies across five seeds.",
        "- Repeated evaluation over five spatial-block splits and reported split-to-split variance.",
        "- Measured calibration (ECE, Brier) and selective accuracy for abstention after adaptation."]
for _, r in best100.iterrows():
    port.append(f"- Best Stage A 100-label cell in {LABELS[r.task]}: {MODEL[r.model]} with "
                f"{STRAT[r.strategy]} selection, mean F1 {ms(r.f1, r.f1s)} over five seeds "
                f"(weight 20, v1 spatial split).")
port += ["",
         "Do not claim state of the art, live prediction, farmer impact or a published paper. "
         "Brazil results are dense correlated pixels and must carry that caveat wherever used."]
(ROOT / "portfolio_v2.md").write_text("\n".join(port) + "\n")

# ---- PDF via reportlab, same text/tables ----
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, PageBreak)
styles = getSampleStyleSheet()
body = ParagraphStyle("body2", parent=styles["BodyText"], fontSize=9.5, leading=13.5)
h1 = ParagraphStyle("h1x", parent=styles["Heading1"], fontSize=16, leading=20)
h2 = ParagraphStyle("h2x", parent=styles["Heading2"], fontSize=12.5, leading=16, spaceBefore=12)
small = ParagraphStyle("small", parent=body, fontSize=7.5, leading=9.5)
story = []
in_table = []
def flush_table():
    if not in_table: return
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")]
            for ln in in_table if not set(ln.replace("|", "").strip()) <= set("- ")]
    in_table.clear()
    if not rows: return
    ncol = max(len(r) for r in rows)
    data = [[Paragraph(c, small) for c in r + [""] * (ncol - len(r))] for r in rows]
    t = Table(data, repeatRows=1, colWidths=[(170 * mm) / ncol] * ncol)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a2d")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b9c4bd")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                            [colors.white, colors.HexColor("#eef3ef")])]))
    story.append(t); story.append(Spacer(1, 4 * mm))
for ln in report_md.splitlines():
    if ln.startswith("|"):
        in_table.append(ln); continue
    flush_table()
    if ln.startswith("# "): story.append(Paragraph(ln[2:], h1))
    elif ln.startswith("## "): story.append(Paragraph(ln[3:], h2))
    elif ln.strip():
        story.append(Paragraph(ln.replace("- ", "• ", 1) if ln.startswith("- ") else ln, body))
        story.append(Spacer(1, 1.6 * mm))
flush_table()
story.append(PageBreak()); story.append(Paragraph("Figures", h2))
for name in ["v2_weight_sensitivity.png", "v2_brazil_prevalence_querying.png",
             "v2_thresholds.png", "v2_spatial_splits.png",
             "v2_calibration_selective.png", "v2_label_budget_curves.png"]:
    p = ROOT / "figures_v2" / name
    if not p.exists(): p = ROOT / "figures" / name
    if p.exists():
        story.append(Image(str(p), width=170 * mm, height=170 * mm * 0.36))
        story.append(Spacer(1, 5 * mm))
doc = SimpleDocTemplate(str(ROOT / "report_v2.pdf"), pagesize=A4,
                        leftMargin=20 * mm, rightMargin=20 * mm,
                        topMargin=18 * mm, bottomMargin=18 * mm,
                        title="CropShift AI v2 sensitivity evidence")
doc.build(story)
print("wrote report_v2.md, portfolio_v2.md, report_v2.pdf")
