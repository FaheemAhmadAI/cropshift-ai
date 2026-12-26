#!/usr/bin/env python3
"""Merge CropShift v2 stage outputs, summaries, paired diffs and figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"; FIG = ROOT / "figures_v2"; FIG.mkdir(exist_ok=True)
TASKS = ["kenya_maize", "brazil_coffee", "togo_crop"]
LABELS = {"kenya_maize": "Kenya maize", "brazil_coffee": "Brazil coffee", "togo_crop": "Togo crop"}

def load(stage):
    return pd.concat([pd.read_csv(R / f"v2_stage{stage}_{t}.csv") for t in TASKS],
                     ignore_index=True)

A, B, C = load("A"), load("B"), load("C")
A.to_csv(R / "v2_stageA_all.csv", index=False)
B.to_csv(R / "v2_stageB_all.csv", index=False)
C.to_csv(R / "v2_stageC_all.csv", index=False)
splits = pd.concat([pd.read_csv(R / f"v2_splits_{t}.csv") for t in TASKS], ignore_index=True)
splits.to_csv(R / "v2_splits_all.csv", index=False)

METRICS = ["f1", "auc", "balanced_accuracy", "precision", "recall", "ece", "brier",
           "selective_accuracy_80", "errors_captured_abstain20",
           "f1queried_f1", "prevmatch_f1", "f1queried_thr", "prevmatch_thr",
           "queried_prevalence"]
def summarize(df, keys, out):
    g = df.groupby(keys)[METRICS].agg(["mean", "std", "count"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index(); g.to_csv(R / out, index=False); return g

sumA = summarize(A, ["task", "model", "strategy", "budget", "target_weight", "adapted"],
                 "v2_summary_stageA.csv")
sumB = summarize(B, ["task", "model", "strategy", "budget"], "v2_summary_stageB.csv")
sumC = summarize(C, ["task", "model", "strategy", "budget"], "v2_summary_stageC.csv")

# Paired differences vs random, same task/model/budget/weight/seed.
def paired(df, ref_df, stage_name, pair_keys):
    rows = []
    ref = ref_df[ref_df.strategy == "random"].set_index(pair_keys)["f1"]
    for _, r in df[df.strategy != "random"].iterrows():
        key = tuple(r[k] for k in pair_keys)
        if key in ref.index:
            rows.append({"stage": stage_name, "task": r.task, "model": r.model,
                         "strategy": r.strategy, "budget": r.budget,
                         "target_weight": r.target_weight,
                         "pair_id": str(key), "f1": r.f1,
                         "f1_random": float(ref.loc[key]),
                         "diff": r.f1 - float(ref.loc[key])})
    return pd.DataFrame(rows)

pA = paired(A[A.adapted == 1], A[A.adapted == 1], "A",
            ["task", "model", "budget", "target_weight", "seed"])
# Stage B RF random reference is Stage A RF random weight 20 (same sequential
# protocol and seeds); Stage B LR random was run inside Stage B.
refB = pd.concat([A[(A.adapted == 1) & (A.target_weight == 20) &
                    (A.model == "random_forest") & (A.strategy == "random")],
                  B[B.strategy == "random"]], ignore_index=True)
pB = paired(B, refB, "B", ["task", "model", "budget", "target_weight", "seed"])
pC = paired(C[C.adapted == 1], C[C.adapted == 1], "C",
            ["task", "model", "budget", "target_weight", "split_seed"])
paired_all = pd.concat([pA, pB, pC], ignore_index=True)
paired_all.to_csv(R / "v2_paired_vs_random_rows.csv", index=False)
paired_sum = paired_all.groupby(["stage", "task", "model", "strategy", "budget", "target_weight"])["diff"] \
    .agg(["mean", "std", "count"]).reset_index() \
    .rename(columns={"mean": "mean_diff_vs_random", "std": "std_diff", "count": "pairs"})
paired_sum.to_csv(R / "v2_paired_vs_random.csv", index=False)

# ---------- figures ----------
plt.rcParams.update({"figure.dpi": 150, "font.size": 9})
# 1 weight sensitivity, budget 100, averaged over strategies
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
d = A[(A.adapted == 1) & (A.budget == 100)]
for ax, task in zip(axes, TASKS):
    for model, style in [("random_forest", "-o"), ("logistic", "-s")]:
        g = d[(d.task == task) & (d.model == model)].groupby("target_weight")["f1"].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=g["std"], fmt=style, capsize=3, label=model)
    ax.set_xscale("log"); ax.set_xticks([1, 5, 20, 50]); ax.get_xaxis().set_major_formatter(
        matplotlib.ticker.ScalarFormatter())
    ax.set_title(LABELS[task]); ax.set_xlabel("Target-label weight"); ax.grid(alpha=.3)
axes[0].set_ylabel("Mean F1 at 100 labels"); axes[0].legend()
fig.suptitle("Weight sensitivity (mean over strategies and seeds, error bar = std)")
fig.tight_layout(); fig.savefig(FIG / "v2_weight_sensitivity.png"); plt.close(fig)

# 2 Brazil prevalence-aware querying: F1 and queried prevalence vs budget, RF
v1act = pd.read_csv(R / "active_learning.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for strat in ["random", "uncertainty", "hybrid"]:
    g = v1act[(v1act.task == "brazil_coffee") & (v1act.strategy == strat)] \
        .groupby("budget").agg(f1=("f1", "mean"), f1s=("f1", "std"),
                               qp=("queried_positives", "mean"))
    axes[0].errorbar(g.index, g.f1, yerr=g.f1s, fmt="-o", capsize=3, label=f"{strat} (v1 RF300)")
    axes[1].plot(g.index, g.qp / g.index, "-o", label=f"{strat} (v1)")
for strat in ["balanced_uncertainty", "prevalence_uncertainty"]:
    g = B[(B.task == "brazil_coffee") & (B.model == "random_forest") & (B.strategy == strat)] \
        .groupby("budget").agg(f1=("f1", "mean"), f1s=("f1", "std"), qp=("queried_prevalence", "mean"))
    axes[0].errorbar(g.index, g.f1, yerr=g.f1s, fmt="-s", capsize=3, label=f"{strat} (v2 RF100)")
    axes[1].plot(g.index, g.qp, "-s", label=f"{strat} (v2)")
for ax in axes: ax.set_xscale("log"); ax.set_xlabel("Label budget"); ax.grid(alpha=.3); ax.legend(fontsize=7)
axes[0].set_ylabel("Mean F1"); axes[0].set_title("Brazil coffee: F1 by querying strategy")
axes[1].set_ylabel("Queried positive prevalence"); axes[1].set_title("Brazil coffee: what the strategy queried")
fig.tight_layout(); fig.savefig(FIG / "v2_brazil_prevalence_querying.png"); plt.close(fig)

# 3 threshold comparison, budget 100 weight 20 adapted + source-only
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, task in zip(axes, TASKS):
    labels, vals = [], []
    for model in ["random_forest", "logistic"]:
        for adapted, tag in [(0, "source"), (1, "adapted w20")]:
            dd = A[(A.task == task) & (A.model == model) & (A.budget == 100) &
                   (A.adapted == adapted) & ((A.target_weight == 20) | (adapted == 0))]
            labels.append(f"{model[:4]} {tag}")
            vals.append([dd.f1.mean(), dd.f1queried_f1.mean(), dd.prevmatch_f1.mean()])
    vals = np.array(vals); x = np.arange(len(labels)); w = 0.25
    for i, name in enumerate(["thr 0.5", "thr F1-queried", "thr prevalence-match"]):
        ax.bar(x + (i - 1) * w, vals[:, i], width=w, label=name)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    ax.set_title(LABELS[task]); ax.grid(axis="y", alpha=.3)
axes[0].set_ylabel("Mean F1 at 100 labels"); axes[0].legend(fontsize=7)
fig.suptitle("Threshold choice from adaptation labels only (never evaluation labels)")
fig.tight_layout(); fig.savefig(FIG / "v2_thresholds.png"); plt.close(fig)

# 4 spatial splits, budget 100, RF
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
for ax, task in zip(axes, TASKS):
    dd = C[(C.task == task) & (C.model == "random_forest") & (C.budget == 100) & (C.adapted == 1)]
    for strat, g in dd.groupby("strategy"):
        ax.plot(g.split_seed, g.f1, "-o", label=strat)
    src = C[(C.task == task) & (C.model == "random_forest") & (C.strategy == "source_only")]
    ax.plot(src.split_seed, src.f1, "--k", label="source-only")
    ax.set_title(LABELS[task]); ax.set_xlabel("Spatial split seed"); ax.grid(alpha=.3)
axes[0].set_ylabel("F1 at 100 labels (RF, one-shot)"); axes[0].legend(fontsize=7)
fig.suptitle("Additional spatial-block splits")
fig.tight_layout(); fig.savefig(FIG / "v2_spatial_splits.png"); plt.close(fig)

# 5 calibration / selective, stage A budget 100 w20
fig, ax = plt.subplots(figsize=(6.5, 4.2))
dd = A[(A.adapted == 1) & (A.budget == 100) & (A.target_weight == 20)] \
    .groupby(["task", "model"]).agg(ece=("ece", "mean"), sel=("selective_accuracy_80", "mean"),
                                    err=("errors_captured_abstain20", "mean")).reset_index()
for _, r in dd.iterrows():
    ax.scatter(r.ece, r.sel, s=90)
    ax.annotate(f"{LABELS[r.task]} {r.model[:4]}", (r.ece, r.sel), fontsize=7,
                xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("Mean ECE (lower is better)"); ax.set_ylabel("Selective accuracy at 80% coverage")
ax.set_title("Calibration and abstention after adaptation (100 labels, weight 20)")
ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "v2_calibration_selective.png"); plt.close(fig)

# 6 Kenya/Togo budget curves with new strategies (v1 old + v2 new, RF)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
for ax, task in zip(axes, ["kenya_maize", "togo_crop"]):
    for strat in ["random", "uncertainty", "diversity", "hybrid"]:
        g = v1act[(v1act.task == task) & (v1act.strategy == strat)].groupby("budget")["f1"].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=g["std"], fmt="-o", capsize=3, label=f"{strat} (v1)")
    for strat in ["balanced_uncertainty", "prevalence_uncertainty"]:
        g = B[(B.task == task) & (B.model == "random_forest") & (B.strategy == strat)] \
            .groupby("budget")["f1"].agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], yerr=g["std"], fmt="-s", capsize=3, label=f"{strat} (v2)")
    ax.set_xscale("log"); ax.set_xlabel("Label budget"); ax.set_title(LABELS[task])
    ax.grid(alpha=.3); ax.legend(fontsize=7)
axes[0].set_ylabel("Mean F1")
fig.suptitle("Label-budget curves: v1 strategies (RF300) and v2 prevalence-aware (RF100)")
fig.tight_layout(); fig.savefig(FIG / "v2_label_budget_curves.png"); plt.close(fig)

print("rows A/B/C", len(A), len(B), len(C))
print(splits.to_string())
print("\nStage A budget100 mean F1 by task/model/weight (adapted):")
print(A[(A.adapted == 1) & (A.budget == 100)].groupby(["task", "model", "target_weight"])["f1"]
      .agg(["mean", "std"]).round(3).to_string())
print("\nStage A strategy F1 budget100 w20:")
print(sumA[(sumA.budget == 100) & (sumA.target_weight == 20) & (sumA.adapted == 1)]
      [["task", "model", "strategy", "f1_mean", "f1_std", "queried_prevalence_mean"]]
      .round(3).to_string(index=False))
print("\nStage B summary:")
print(sumB[["task", "model", "strategy", "budget", "f1_mean", "f1_std",
            "queried_prevalence_mean"]].round(3).to_string(index=False))
print("\nPaired vs random (key budgets):")
print(paired_sum[paired_sum.budget.isin([50, 100])].round(3).to_string(index=False))
print("\nStage C summary:")
print(sumC[["task", "model", "strategy", "budget", "f1_mean", "f1_std"]].round(3).to_string(index=False))
print("\nThresholds budget100:")
dd = A[A.budget == 100].groupby(["task", "model", "adapted", "target_weight"])[
    ["f1", "f1queried_f1", "prevmatch_f1", "f1queried_thr", "prevmatch_thr"]].mean()
print(dd.round(3).to_string())
