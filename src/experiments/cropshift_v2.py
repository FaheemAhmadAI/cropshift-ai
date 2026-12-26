#!/usr/bin/env python3
"""CropShift AI v2 sensitivity experiments.

Reuses the v1 independent loader and official CropHarvest processed data.
Does not import or run CropHarvest package code.

Stage A: fixed v1 selections; target-label weights 1/5/20/50; Random Forest
  and logistic-regression adaptation; thresholds chosen from adaptation
  labels only (queried-set F1 grid, and prevalence matching on unlabelled
  pool scores). Test/evaluation labels are never used for selection,
  weighting, or threshold choice.
Stage B: sequential prevalence-aware querying (balanced-uncertainty and
  prevalence-uncertainty) plus logistic sequential uncertainty, weight 20.
Stage C: additional spatial-block splits (seeds 42-46), one-shot selection
  from source-model scores, weight 20, budget 100.

V2 Random Forest uses 100 trees (v1 used 300) to keep the sensitivity grid
CPU-feasible; comparisons are made within v2.
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cropshift_experiments as v1
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]
WEIGHTS = [1, 5, 20, 50]
BUDGETS_A = {"kenya_maize": [100], "togo_crop": [100], "brazil_coffee": [100]}
BUDGETS_B = {"kenya_maize": [25, 50, 100, 250], "togo_crop": [25, 50, 100],
             "brazil_coffee": [25, 50, 100, 250, 500]}

def load_task(task):
    labels = v1.load_labels(); mean, std = v1.load_norm()
    X, y, meta, _ = v1.load_source(task, labels, mean, std)
    cache = RESULTS / f"v2_target_{task}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return X, y, z["Xt"], z["yt"], z["lats"], z["lons"], z["src"]
    Xt, yt, la, lo, src, files = v1.load_target(task, mean, std)
    if len(yt) > 25000:  # Brazil: same fixed universe as v1 active learning
        chosen = np.load(RESULTS / f"active_universe_indices_{task}.npy")
        Xt, yt, la, lo, src = Xt[chosen], yt[chosen], la[chosen], lo[chosen], src[chosen]
    np.savez(cache, Xt=Xt, yt=yt, lats=la, lons=lo, src=src)
    return X, y, Xt, yt, la, lo, src

def make_model(name, seed):
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=2, random_state=seed)
    return make_pipeline(StandardScaler(),
        LogisticRegression(max_iter=300, class_weight="balanced", alpha=10.0))

def fit_predict(name, Xtr, ytr, Xte, seed, sample_weight=None):
    t = time.time(); model = make_model(name, seed)
    kwargs = {}
    if sample_weight is not None:
        kwargs = {"sample_weight": sample_weight} if name == "random_forest" \
            else {"logisticregression__sample_weight": sample_weight}
    model.fit(Xtr.reshape(len(Xtr), -1), ytr, **kwargs)
    p = np.concatenate([model.predict_proba(Xte[i:i+20000].reshape(min(20000, len(Xte)-i), -1))[:, 1]
                        for i in range(0, len(Xte), 20000)])
    return p, time.time() - t

def thr_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    return {"thr": float(thr), "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": prec, "recall": rec,
            "balanced_accuracy": 0.5 * (rec + (tn / (tn + fp) if tn + fp else 0.0)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}

def choose_thresholds(p_pool, p_queried, y_queried):
    """Adaptation-labels-only thresholds. No evaluation labels used."""
    # 1) F1 grid on queried labels (in-sample for adapted model: optimistic).
    cand = np.unique(np.concatenate([[0.01, 0.05], np.quantile(p_queried, np.linspace(0, 1, 41)),
                                     [0.5, 0.95, 0.99]]))
    scores = [(float(thr), f1_score(y_queried, (p_queried >= thr).astype(int), zero_division=0))
              for thr in cand]
    best_f1 = max(f for _, f in scores)
    # Tie-break toward 0.5: in-sample queried scores often tie over wide ranges.
    best_thr = min((thr for thr, f in scores if f >= best_f1 - 0.001),
                   key=lambda thr: abs(thr - 0.5))
    # 2) Prevalence matching: pool predicted-positive rate = queried prevalence.
    prev = float(y_queried.mean())
    thr_prev = float(np.quantile(p_pool, 1 - prev)) if 0 < prev < 1 else 0.5
    return best_thr, thr_prev

def eval_row(base, yt, eval_idx, pool_idx, sel, p):
    y_ev, p_ev = yt[eval_idx], p[eval_idx]
    row = dict(base)
    row.update({"queried_positives": int(yt[sel].sum()),
                "queried_prevalence": float(yt[sel].mean()),
                "pool_prevalence_true_audit_only": float(yt[pool_idx].mean()),
                "eval_prevalence": float(y_ev.mean())})
    m = v1.metrics(y_ev, p_ev); row.update(m)
    e, _ = v1.ece(y_ev, p_ev); row["ece"] = e
    sel80 = [s for s in v1.selective(y_ev, p_ev) if s["coverage"] == 0.8][0]
    row["selective_accuracy_80"] = sel80["selective_accuracy"]
    row["errors_captured_abstain20"] = sel80["errors_captured_in_abstained"]
    thr_f1, thr_prev = choose_thresholds(p[pool_idx], p[sel], yt[sel])
    for tag, thr in [("f1queried", thr_f1), ("prevmatch", thr_prev)]:
        tm = thr_metrics(y_ev, p_ev, thr)
        for k, val in tm.items(): row[f"{tag}_{k}"] = val
    return row

def adapt_and_eval(task, X, y, Xt, yt, pool_idx, eval_idx, sel, model, weight, seed, base):
    Xtr = np.concatenate([X, Xt[sel]]); ytr = np.concatenate([y, yt[sel]])
    w = np.concatenate([np.ones(len(y)), np.full(len(sel), float(weight))])
    p, runtime = fit_predict(model, Xtr, ytr, Xt, seed, sample_weight=w)
    row = eval_row(base, yt, eval_idx, pool_idx, sel, p)
    row["runtime_sec"] = runtime
    return row, p

# ---------------- Stage A ----------------
def stage_a(task):
    X, y, Xt, yt, la, lo, src = load_task(task)
    adapt_mask, _ = v1.spatial_split(yt, la, lo, seed=42)
    pool_idx = np.where(adapt_mask)[0]; eval_idx = np.where(~adapt_mask)[0]
    sels = np.load(RESULTS / f"active_selections_{task}.npz")
    rows = []
    # Source-only predictions per model/seed, thresholded with queried labels.
    source_p = {}
    for model in ["random_forest", "logistic"]:
        for seed in SEEDS:
            p, rt = fit_predict(model, X, y, Xt, seed)
            source_p[(model, seed)] = p
    for strategy in ["random", "uncertainty", "diversity", "hybrid"]:
        for seed in SEEDS:
            for budget in BUDGETS_A[task]:
                sel = sels[f"{task}|{strategy}|{seed}|{budget}"]
                for model in ["random_forest", "logistic"]:
                    base = {"task": task, "stage": "A", "strategy": strategy, "seed": seed,
                            "budget": budget, "model": model, "split_seed": 42}
                    # source-only, thresholds from this queried set
                    r = eval_row({**base, "target_weight": 0, "adapted": 0},
                                 yt, eval_idx, pool_idx, sel, source_p[(model, seed)])
                    rows.append(r)
                    for weight in WEIGHTS:
                        r, _ = adapt_and_eval(task, X, y, Xt, yt, pool_idx, eval_idx, sel,
                                              model, weight, seed,
                                              {**base, "target_weight": weight, "adapted": 1})
                        rows.append(r)
                print(task, "A", strategy, seed, budget, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"v2_stageA_{task}.csv", index=False)

# ---------------- selection helpers ----------------
_SUMMARY = {}
def summary_cached(task, Xt):
    if task not in _SUMMARY: _SUMMARY[task] = v1.summary_features(Xt)
    return _SUMMARY[task]

def choose_diversity(task, Xt, available, k, seed, uncertainty=None):
    if k >= len(available): return available.copy()
    feats = summary_cached(task, Xt)[available]
    Z = StandardScaler().fit_transform(feats)
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(Z)
    chosen = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        if uncertainty is None:
            d = np.linalg.norm(Z[idx] - km.cluster_centers_[c], axis=1)
            chosen.append(available[idx[np.argmin(d)]])
        else:
            chosen.append(available[idx[np.argmax(uncertainty[available[idx]])]])
    return np.array(chosen)

def pick(strategy, task, Xt, available, need, p, rng, seed):
    unc = 1 - np.abs(p - 0.5) * 2
    order = available[np.argsort(-unc[available])]
    if strategy == "random":
        return rng.choice(available, size=need, replace=False)
    if strategy == "uncertainty":
        return order[:need]
    if strategy in ("balanced_uncertainty", "prevalence_uncertainty"):
        pos_side = [i for i in order if p[i] >= 0.5]
        neg_side = [i for i in order if p[i] < 0.5]
        if strategy == "balanced_uncertainty":
            quota_pos = need // 2
        else:
            quota_pos = int(round(need * float(np.mean(p[available]))))
        quota_pos = max(0, min(need, quota_pos))
        take_pos = pos_side[:quota_pos]; take_neg = neg_side[:need - len(take_pos)]
        chosen = list(take_pos) + list(take_neg)
        if len(chosen) < need:  # fill from remaining uncertain
            rest = [i for i in order if i not in set(chosen)]
            chosen += rest[:need - len(chosen)]
        return np.array(chosen, dtype=int)
    if strategy == "diversity":
        return choose_diversity(task, Xt, available, need, seed)
    if strategy == "hybrid":
        half = need // 2
        first = order[:half] if half else np.array([], int)
        rest = np.array([i for i in available if i not in set(first.tolist())])
        second = choose_diversity(task, Xt, rest, need - half, seed, uncertainty=unc)
        return np.concatenate([first, second]).astype(int)
    raise ValueError(strategy)

# ---------------- Stage B ----------------
def stage_b(task):
    X, y, Xt, yt, la, lo, src = load_task(task)
    adapt_mask, _ = v1.spatial_split(yt, la, lo, seed=42)
    pool_idx = np.where(adapt_mask)[0]; eval_idx = np.where(~adapt_mask)[0]
    lr_strats = ["uncertainty", "balanced_uncertainty", "random"] + \
        (["prevalence_uncertainty", "hybrid"] if task == "brazil_coffee" else [])
    plan = [("random_forest", ["balanced_uncertainty", "prevalence_uncertainty"]),
            ("logistic", lr_strats)]
    rows = []; selections = {}
    for model, strategies in plan:
        for strategy in strategies:
            for seed in SEEDS:
                rng = np.random.default_rng(1000 + seed)
                selected = []
                p, _ = fit_predict(model, X, y, Xt, seed)  # source-only scores
                for budget in BUDGETS_B[task]:
                    need = budget - len(selected)
                    available = np.array([i for i in pool_idx if i not in set(selected)])
                    new = pick(strategy, task, Xt, available, need, p, rng, seed)
                    selected.extend(new.tolist()); sel = np.array(selected)
                    base = {"task": task, "stage": "B", "strategy": strategy, "seed": seed,
                            "budget": budget, "model": model, "split_seed": 42,
                            "target_weight": 20, "adapted": 1}
                    r, p = adapt_and_eval(task, X, y, Xt, yt, pool_idx, eval_idx, sel,
                                          model, 20, seed, base)
                    rows.append(r)
                    selections[f"{task}|{model}|{strategy}|{seed}|{budget}"] = sel
                print(task, "B", model, strategy, seed, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"v2_stageB_{task}.csv", index=False)
    np.savez_compressed(RESULTS / f"v2_stageB_selections_{task}.npz", **selections)

# ---------------- Stage C ----------------
def stage_c(task):
    X, y, Xt, yt, la, lo, src = load_task(task)
    rows = []; split_rows = []
    source_p = {}
    for model in ["random_forest", "logistic"]:
        source_p[model], _ = fit_predict(model, X, y, Xt, 0)
    for split_seed in [42, 43, 44, 45, 46]:
        adapt_mask, blocks = v1.spatial_split(yt, la, lo, seed=split_seed)
        pool_idx = np.where(adapt_mask)[0]; eval_idx = np.where(~adapt_mask)[0]
        split_rows.append({"task": task, "split_seed": split_seed,
                           "pool_n": len(pool_idx), "pool_positives": int(yt[pool_idx].sum()),
                           "pool_prevalence": float(yt[pool_idx].mean()),
                           "eval_n": len(eval_idx), "eval_positives": int(yt[eval_idx].sum()),
                           "eval_prevalence": float(yt[eval_idx].mean()),
                           "n_blocks": int(len(np.unique(blocks))),
                           "pool_blocks": int(len(np.unique(blocks[pool_idx])))})
        for model in ["random_forest", "logistic"]:
            p_src = source_p[model]
            for strategy in ["random", "uncertainty", "hybrid", "balanced_uncertainty"]:
                for budget in [100]:
                    if budget > len(pool_idx): continue
                    rng = np.random.default_rng(100 + split_seed)
                    sel = pick(strategy, task, Xt, pool_idx, budget, p_src, rng, split_seed)
                    base = {"task": task, "stage": "C", "strategy": strategy, "seed": 0,
                            "budget": budget, "model": model, "split_seed": split_seed,
                            "target_weight": 20, "adapted": 1}
                    r, _ = adapt_and_eval(task, X, y, Xt, yt, pool_idx, eval_idx, sel,
                                          model, 20, 0, base)
                    rows.append(r)
            # source-only on this split, threshold from random-100 queried set for reference
            rng = np.random.default_rng(100 + split_seed)
            sel_ref = rng.choice(pool_idx, size=min(100, len(pool_idx)), replace=False)
            r = eval_row({"task": task, "stage": "C", "strategy": "source_only", "seed": 0,
                          "budget": 0, "model": model, "split_seed": split_seed,
                          "target_weight": 0, "adapted": 0},
                         yt, eval_idx, pool_idx, sel_ref, p_src)
            rows.append(r)
        print(task, "C", split_seed, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"v2_stageC_{task}.csv", index=False)
    pd.DataFrame(split_rows).to_csv(RESULTS / f"v2_splits_{task}.csv", index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(v1.TASKS))
    ap.add_argument("--stage", required=True, choices=["A", "B", "C", "all"])
    a = ap.parse_args()
    if a.stage in ("A", "all"): stage_a(a.task)
    if a.stage in ("B", "all"): stage_b(a.task)
    if a.stage in ("C", "all"): stage_c(a.task)

if __name__ == "__main__":
    main()
