#!/usr/bin/env python3
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/"results"; F=ROOT/"figures"; F.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.titlesize":12,"axes.labelsize":10})
TASK={"kenya_maize":"Kenya maize","brazil_coffee":"Brazil coffee","togo_crop":"Togo crop"}
MODEL={"majority":"Majority","logistic":"Logistic","random_forest":"Random Forest",
"hist_gradient_boosting":"HistGradientBoosting","temporal_pool_mlp":"Temporal-pool MLP"}
STRAT={"random":"Random","uncertainty":"Uncertainty","diversity":"Diversity","hybrid":"Hybrid"}

audit=pd.read_csv(R/"data_audit.csv")
fig,axes=plt.subplots(1,3,figsize=(11,3.6),sharey=False)
for ax,task in zip(axes,TASK):
    d=audit[(audit.task==task)&audit.split.isin(["source_train","official_test_all","adaptation_pool","spatial_eval"])]
    x=np.arange(len(d)); ax.bar(x,d.negatives,label="Negative",color="#8aa8a5"); ax.bar(x,d.positives,bottom=d.negatives,label="Positive",color="#315c4d")
    ax.set_xticks(x); ax.set_xticklabels(["Source","Official test","Adapt pool","Spatial eval"],rotation=25,ha="right")
    ax.set_title(TASK[task]); ax.set_ylabel("Samples")
axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(F/"class_balance.png",dpi=200); plt.close(fig)

base=pd.read_csv(R/"baselines.csv"); d=base[base.split=="official_test_all"]
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
for ax,task in zip(axes,TASK):
    s=d[d.task==task]; x=np.arange(len(s))
    ax.bar(x,s.f1,color="#315c4d"); ax.set_xticks(x); ax.set_xticklabels([MODEL[m] for m in s.model],rotation=30,ha="right")
    ax.set_title(TASK[task]); ax.set_ylim(0,1); ax.set_ylabel("F1")
    for i,v in enumerate(s.f1): ax.text(i,v+.02,f"{v:.3f}",ha="center",fontsize=8)
fig.tight_layout(); fig.savefig(F/"baseline_f1.png",dpi=200); plt.close(fig)

act=pd.read_csv(R/"active_learning_summary.csv")
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
for ax,task in zip(axes,TASK):
    for strat in STRAT:
        s=act[(act.task==task)&(act.strategy==strat)].sort_values("budget")
        ax.plot(s.budget,s.f1_mean,marker="o",label=STRAT[strat])
        ax.fill_between(s.budget,s.f1_mean-s.f1_std,s.f1_mean+s.f1_std,alpha=.15)
    # source-only RF spatial eval reference
    ref_df=pd.read_csv(R/"source_only_active_eval.csv")
    ref=ref_df[ref_df.task==task].f1.mean()
    ax.axhline(ref,color="black",linestyle="--",linewidth=1,label="Source only")
    ax.set_xscale("log"); ax.set_xticks(sorted(act.budget.unique())); ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title(TASK[task]); ax.set_xlabel("Target labels queried"); ax.set_ylabel("Spatial-eval F1"); ax.grid(alpha=.25)
axes[0].legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig(F/"label_budget_curves.png",dpi=200); plt.close(fig)

sel=pd.read_csv(R/"selective_accuracy.csv")
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
for ax,task in zip(axes,TASK):
    for model in ["logistic","random_forest","hist_gradient_boosting","temporal_pool_mlp"]:
        s=sel[(sel.task==task)&(sel.model==model)].sort_values("coverage")
        ax.plot(s.coverage,s.selective_accuracy,marker="o",label=MODEL[model])
    ax.set_title(TASK[task]); ax.set_xlabel("Coverage kept"); ax.set_ylabel("Selective accuracy"); ax.grid(alpha=.25); ax.set_xlim(.1,1)
axes[0].legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig(F/"selective_accuracy.png",dpi=200); plt.close(fig)

bins=pd.read_csv(R/"calibration_bins.csv")
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharex=True,sharey=True)
for ax,task in zip(axes,TASK):
    ax.plot([0,1],[0,1],"--",color="black",linewidth=1)
    for model in ["logistic","random_forest","hist_gradient_boosting","temporal_pool_mlp"]:
        s=bins[(bins.task==task)&(bins.model==model)]
        ax.plot(s.mean_pred,s.positive_rate,marker="o",label=MODEL[model])
    ax.set_title(TASK[task]); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed positive rate"); ax.grid(alpha=.25)
axes[0].legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig(F/"calibration.png",dpi=200); plt.close(fig)

# Confusion matrices for RF official test
fig,axes=plt.subplots(1,3,figsize=(10,3.4))
for ax,task in zip(axes,TASK):
    r=base[(base.task==task)&(base.model=="random_forest")&(base.split=="official_test_all")].iloc[0]
    cm=np.array([[r.tn,r.fp],[r.fn,r.tp]])
    ax.imshow(cm,cmap="Greens")
    for i in range(2):
        for j in range(2): ax.text(j,i,f"{int(cm[i,j]):,}",ha="center",va="center")
    ax.set_xticks([0,1]); ax.set_xticklabels(["Pred neg","Pred pos"]); ax.set_yticks([0,1]); ax.set_yticklabels(["True neg","True pos"])
    ax.set_title(TASK[task]+" RF")
fig.tight_layout(); fig.savefig(F/"confusion_matrices_rf.png",dpi=200); plt.close(fig)
print("figures written",sorted(p.name for p in F.glob("*.png")))
