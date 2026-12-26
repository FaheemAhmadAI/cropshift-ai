#!/usr/bin/env python3
"""CropShift AI v1 experiments.

Own loader for official CropHarvest processed files. It does not import or run
CropHarvest package code. Source pools follow the documented benchmark idea:
country bounding box, non-test labels, target crop vs other/non-crop for
Kenya/Brazil, crop vs non-crop for Togo. Target adaptation uses a spatially
blocked split of the official test arrays so queried labels and evaluation
labels are disjoint.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, math, os, time
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
BANDS = ["VV","VH","B2","B3","B4","B5","B6","B7","B8","B8A","B9","B11","B12",
         "temperature_2m","total_precipitation","elevation","slope","NDVI"]
TASKS = {
    "kenya_maize": {"country":"Kenya","target":"maize","bbox":(-4.68,5.51,33.89,41.86),
                    "test_prefix":"Kenya_maize"},
    "brazil_coffee": {"country":"Brazil","target":"coffee","bbox":(-33.75,5.27,-73.99,-34.79),
                      "test_prefix":"Brazil_coffee"},
    "togo_crop": {"country":"Togo","target":None,"bbox":(6.10,10.60,-0.15,1.82),
                  "test_prefix":"togo-eval"},
}
BUDGETS = [10,25,50,100,250,500]
SEEDS = [0,1,2,3,4]

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def load_norm():
    with h5py.File(DATA/"extracted/features/normalizing_dict.h5") as h:
        return h["mean"][:], h["std"][:]

def normalize(x, mean, std):
    return ((x-mean)/std).astype(np.float32)

def summary_features(x):
    """x: n x 12 x 18. Mean/std/min/max and linear slope per band."""
    t=np.arange(x.shape[1],dtype=np.float32); t=(t-t.mean())/(t.std()+1e-9)
    slope=np.einsum("ntb,t->nb",x,t)/x.shape[1]
    return np.concatenate([x.mean(1),x.std(1),x.min(1),x.max(1),slope],axis=1).astype(np.float32)

def load_labels():
    raw=json.loads((DATA/"labels.geojson").read_text())
    rows=[]
    feature_dir=DATA/"extracted/features/arrays"
    available=set(os.listdir(feature_dir))
    for feat in raw["features"]:
        r=dict(feat["properties"])
        r["feature_file"]=f"{r['index']}_{r['dataset']}.h5"
        r["has_feature"]=r["feature_file"] in available
        rows.append(r)
    return pd.DataFrame(rows)

def task_rows(labels, task):
    cfg=TASKS[task]; a,b,c,d=cfg["bbox"]
    df=labels[(~labels.is_test.astype(bool)) & labels.has_feature &
              labels.lat.between(a,b) & labels.lon.between(c,d)].copy()
    if cfg["target"] is None:
        df["y"]=df.is_crop.astype(int)
        return df, {"duplication_multiplier":1}
    pos=df[df.label==cfg["target"]].copy(); pos["y"]=1
    other=df[(df.is_crop==1)&df.label.notna()&(df.label!=cfg["target"])].copy(); other["y"]=0
    non=df[df.is_crop==0].copy(); non["y"]=0
    mult=math.ceil(len(non)/max(1,len(other))) if len(other) else 1
    train=pd.concat([pos]+[other]*mult+[non],ignore_index=True)
    return train, {"positive_unique":len(pos),"other_crop_unique":len(other),
                   "non_crop_unique":len(non),"duplication_multiplier":mult}

def load_source(task, labels, mean, std):
    cache=RESULTS/f"source_{task}.npz"
    df,meta=task_rows(labels,task)
    if cache.exists():
        z=np.load(cache,allow_pickle=True)
        return z["X"],z["y"],pd.DataFrame(json.loads(str(z["meta_json"]))),meta
    arrays=[]
    base=DATA/"extracted/features/arrays"
    # Load unique files once, then expand duplicates.
    unique={}
    for fn in df.feature_file.unique():
        with h5py.File(base/fn) as h: unique[fn]=h["array"][:]
    X=np.stack([unique[fn] for fn in df.feature_file])
    X=normalize(X,mean,std); y=df.y.to_numpy(int)
    meta_df=df[["index","dataset","label","is_crop","lat","lon","export_end_date","feature_file","y"]].copy()
    np.savez_compressed(cache,X=X,y=y,meta_json=json.dumps(meta_df.to_dict("records")))
    return X,y,meta_df,meta

def load_target(task, mean, std):
    prefix=TASKS[task]["test_prefix"]
    files=sorted((DATA/"extracted/test_features").glob(prefix+"*.h5"))
    if not files: raise FileNotFoundError(f"No test files for {prefix}")
    xs,ys,lats,lons,src=[],[],[],[],[]
    for p in files:
        with h5py.File(p) as h:
            y=h["y"][:]; keep=np.where(y!=-1)[0]
            x=h["x"][keep]; la=h["lats"][keep]; lo=h["lons"][keep]
        xs.append(normalize(x,mean,std)); ys.append(y[keep].astype(int))
        lats.append(la); lons.append(lo); src += [p.name]*len(keep)
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(lats),np.concatenate(lons),np.array(src),[p.name for p in files]

def spatial_split(y,lats,lons,seed=42):
    """Assign spatial blocks to adaptation/evaluation, roughly half each."""
    # Adaptive block size: about 12 x 12 grid over observed extent.
    def bins(v):
        lo,hi=np.nanmin(v),np.nanmax(v)
        if hi==lo: return np.zeros(len(v),int)
        return np.minimum(11,((v-lo)/(hi-lo)*12).astype(int))
    blocks=bins(lats)*12+bins(lons)
    rng=np.random.default_rng(seed)
    uniq=np.unique(blocks); rng.shuffle(uniq)
    # Greedy balance total and positives.
    adapt_blocks=set(); adapt_n=0; adapt_pos=0
    for b in uniq:
        m=blocks==b; n=int(m.sum()); p=int(y[m].sum())
        score_now=abs(adapt_n-len(y)/2)+2*abs(adapt_pos-y.sum()/2)
        score_new=abs(adapt_n+n-len(y)/2)+2*abs(adapt_pos+p-y.sum()/2)
        if score_new<score_now or adapt_n==0:
            adapt_blocks.add(b); adapt_n+=n; adapt_pos+=p
    adapt=np.array([b in adapt_blocks for b in blocks])
    if len(np.unique(y[adapt]))<2 or len(np.unique(y[~adapt]))<2:
        raise RuntimeError("Spatial split produced one-class partition")
    return adapt,blocks

def metrics(y,p):
    pred=(p>=0.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"n":int(len(y)),"positives":int(y.sum()),"negatives":int((1-y).sum()),
            "f1":float(f1_score(y,pred,zero_division=0)),
            "auc":float(roc_auc_score(y,p)) if len(np.unique(y))>1 else None,
            "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "accuracy":float(accuracy_score(y,pred)),
            "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),
            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
            "brier":float(brier_score_loss(y,p))}

def ece(y,p,bins=10):
    edges=np.linspace(0,1,bins+1); total=0.0; rows=[]
    for i in range(bins):
        m=(p>=edges[i])&(p<edges[i+1] if i<bins-1 else p<=edges[i+1])
        if m.sum():
            gap=abs(y[m].mean()-p[m].mean()); total+=m.mean()*gap
            rows.append({"bin":i,"lo":float(edges[i]),"hi":float(edges[i+1]),"n":int(m.sum()),
                         "mean_pred":float(p[m].mean()),"positive_rate":float(y[m].mean())})
    return float(total),rows

def selective(y,p):
    conf=np.maximum(p,1-p); pred=(p>=0.5).astype(int); correct=(pred==y)
    order=np.argsort(-conf); rows=[]
    for cov in [1,.95,.9,.8,.7,.6,.5,.4,.3,.2,.1]:
        k=max(1,int(round(cov*len(y)))); idx=order[:k]
        rows.append({"coverage":cov,"kept":int(k),"selective_accuracy":float(correct[idx].mean()),
                     "selective_f1":float(f1_score(y[idx],pred[idx],zero_division=0)),
                     "error_rate_kept":float(1-correct[idx].mean()),
                     "errors_captured_in_abstained":float((~correct[order[k:]]).sum()/max(1,(~correct).sum())) if k<len(y) else 0.0,
                     "confidence_threshold":float(conf[idx].min())})
    return rows

def make_model(name,seed=0):
    if name=="majority": return DummyClassifier(strategy="prior")
    if name=="logistic": return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced",C=0.1))
    if name=="random_forest": return RandomForestClassifier(n_estimators=300,min_samples_leaf=2,
        class_weight="balanced_subsample",n_jobs=4,random_state=seed)
    if name=="hist_gradient_boosting": return HistGradientBoostingClassifier(max_iter=250,
        learning_rate=.06,max_leaf_nodes=31,l2_regularization=.1,random_state=seed)
    if name=="temporal_pool_mlp": return make_pipeline(StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64,),alpha=.1,max_iter=250,early_stopping=True,random_state=seed))
    raise ValueError(name)

def model_X(name,X):
    return summary_features(X) if name=="temporal_pool_mlp" else X.reshape(len(X),-1)

def fit_predict(name,Xtr,ytr,Xte,seed=0,sample_weight=None):
    t=time.time(); model=make_model(name,seed)
    kwargs={}
    if sample_weight is not None:
        if name=="random_forest": kwargs={"sample_weight":sample_weight}
        elif name=="logistic": kwargs={"logisticregression__sample_weight":sample_weight}
    model.fit(model_X(name,Xtr),ytr,**kwargs)
    p=np.concatenate([model.predict_proba(model_X(name,Xte[i:i+50000]))[:,1] for i in range(0,len(Xte),50000)])
    return p,time.time()-t,model

def audit(labels):
    rows=[]; details={}
    mean,std=load_norm()
    for task in TASKS:
        X,y,meta,meta2=load_source(task,labels,mean,std)
        Xt,yt,la,lo,src,files=load_target(task,mean,std)
        adapt,blocks=spatial_split(yt,la,lo)
        details[task]={"source_meta":meta2,"test_files":files,
            "source_datasets":meta.dataset.value_counts().to_dict(),
            "source_export_years":pd.to_datetime(meta.export_end_date).dt.year.value_counts().sort_index().to_dict(),
            "target_files_counts":collections.Counter(src).most_common()}
        for split,Xs,ys in [("source_train",X,y),("official_test_all",Xt,yt),
                            ("adaptation_pool",Xt[adapt],yt[adapt]),("spatial_eval",Xt[~adapt],yt[~adapt])]:
            rows.append({"task":task,"split":split,"n":len(ys),"positives":int(ys.sum()),
                "negatives":int((1-ys).sum()),"positive_rate":float(ys.mean()),
                "timesteps":int(Xs.shape[1]),"channels":int(Xs.shape[2]),
                "flattened_features":int(Xs.shape[1]*Xs.shape[2]),
                "missing_values":int(np.isnan(Xs).sum()),"infinite_values":int(np.isinf(Xs).sum()),
                "unique_source_rows":int(meta.feature_file.nunique()) if split=="source_train" else None})
    pd.DataFrame(rows).to_csv(RESULTS/"data_audit.csv",index=False)
    (RESULTS/"data_audit_details.json").write_text(json.dumps(details,indent=2,default=str))
    return rows

def baselines(labels):
    mean,std=load_norm(); rows=[]; preds={}
    for task in TASKS:
        X,y,meta,_=load_source(task,labels,mean,std)
        Xt,yt,la,lo,src,files=load_target(task,mean,std)
        adapt,_=spatial_split(yt,la,lo)
        for name in ["majority","logistic","random_forest","hist_gradient_boosting","temporal_pool_mlp"]:
            p,runtime,_=fit_predict(name,X,y,Xt,seed=0)
            for split,mask in [("official_test_all",np.ones(len(yt),bool)),("spatial_eval",~adapt)]:
                r={"task":task,"model":name,"split":split,"seed":0,"runtime_sec":runtime,
                   "train_n":len(y),"train_positives":int(y.sum())}
                r.update(metrics(yt[mask],p[mask])); rows.append(r)
            preds[f"{task}|{name}"]=p
            print(task,name,rows[-2]["f1"],rows[-2]["auc"],flush=True)
        np.savez_compressed(RESULTS/f"baseline_predictions_{task}.npz",y=yt,lats=la,lons=lo,
                            adapt_mask=adapt,**{k.split("|")[1]:v for k,v in preds.items() if k.startswith(task)})
    pd.DataFrame(rows).to_csv(RESULTS/"baselines.csv",index=False)
    return rows

_SUMMARY_CACHE={}
def choose_diversity(Xpool,available,k,seed,uncertainty=None):
    if k>=len(available): return available.copy()
    if id(Xpool) not in _SUMMARY_CACHE: _SUMMARY_CACHE[id(Xpool)]=summary_features(Xpool)
    feats=_SUMMARY_CACHE[id(Xpool)][available]
    scaler=StandardScaler().fit(feats); Z=scaler.transform(feats)
    km=KMeans(n_clusters=k,n_init=4,random_state=seed).fit(Z)
    chosen=[]
    for c in range(k):
        idx=np.where(km.labels_==c)[0]
        if uncertainty is None:
            d=np.linalg.norm(Z[idx]-km.cluster_centers_[c],axis=1); chosen.append(available[idx[np.argmin(d)]])
        else:
            chosen.append(available[idx[np.argmax(uncertainty[available[idx]])]])
    return np.array(chosen)

def active(labels):
    mean,std=load_norm(); rows=[]; selections={}
    for task in TASKS:
        X,y,meta,_=load_source(task,labels,mean,std)
        Xt,yt,la,lo,src,files=load_target(task,mean,std)
        if len(yt)>25000:
            # Dense Brazil pixels are highly spatially correlated. Use a fixed
            # class/file-stratified 20,000-pixel experiment universe for active
            # learning; full official test is still used for baselines.
            rng=np.random.default_rng(42); chosen=[]
            strata={}
            for i,(yy,ss) in enumerate(zip(yt,src)): strata.setdefault((yy,ss),[]).append(i)
            for key,idx in strata.items():
                k=max(1,int(round(20000*len(idx)/len(yt))))
                chosen.extend(rng.choice(idx,size=min(k,len(idx)),replace=False).tolist())
            chosen=np.array(sorted(chosen)); Xt,yt,la,lo,src=Xt[chosen],yt[chosen],la[chosen],lo[chosen],src[chosen]
            np.save(RESULTS/f"active_universe_indices_{task}.npy",chosen)
        adapt_mask,_=spatial_split(yt,la,lo)
        pool=np.where(adapt_mask)[0]; eval_idx=np.where(~adapt_mask)[0]
        budgets=[b for b in BUDGETS if b<=len(pool)]
        for strategy in ["random","uncertainty","diversity","hybrid"]:
            for seed in SEEDS:
                rng=np.random.default_rng(1000+seed); selected=[]; current_p=None
                # Source-only model gives first uncertainty scores.
                source_p,_,_=fit_predict("random_forest",X,y,Xt,seed=seed)
                current_p=source_p
                for budget in budgets:
                    need=budget-len(selected)
                    available=np.array([i for i in pool if i not in set(selected)])
                    if strategy=="random":
                        new=rng.choice(available,size=need,replace=False)
                    elif strategy=="uncertainty":
                        unc=1-np.abs(current_p-.5)*2
                        new=available[np.argsort(-unc[available])[:need]]
                    elif strategy=="diversity":
                        new=choose_diversity(Xt,available,need,seed)
                    else:
                        unc=1-np.abs(current_p-.5)*2
                        half=need//2
                        first=available[np.argsort(-unc[available])[:half]] if half else np.array([],int)
                        rest=np.array([i for i in available if i not in set(first)])
                        second=choose_diversity(Xt,rest,need-half,seed,uncertainty=unc)
                        new=np.concatenate([first,second]).astype(int)
                    selected.extend(new.tolist()); sel=np.array(selected)
                    # Adapted model: all source rows plus queried target labels.
                    # Target weight 20 makes 100 labels comparable to a meaningful
                    # local sample without erasing source data; sensitivity is a limitation.
                    Xtr=np.concatenate([X,Xt[sel]]); ytr=np.concatenate([y,yt[sel]])
                    w=np.concatenate([np.ones(len(y)),np.full(len(sel),20.0)])
                    p,runtime,_=fit_predict("random_forest",Xtr,ytr,Xt,seed=seed,sample_weight=w)
                    current_p=p
                    r={"task":task,"strategy":strategy,"seed":seed,"budget":budget,
                       "queried_positives":int(yt[sel].sum()),"queried_negatives":int((1-yt[sel]).sum()),
                       "runtime_sec":runtime,"target_weight":20}
                    r.update(metrics(yt[eval_idx],p[eval_idx])); rows.append(r)
                    selections[f"{task}|{strategy}|{seed}|{budget}"]=sel
                    print(task,strategy,seed,budget,round(r["f1"],4),flush=True)
        np.savez_compressed(RESULTS/f"active_selections_{task}.npz",
                            **{k:v for k,v in selections.items() if k.startswith(task)})
    df=pd.DataFrame(rows); df.to_csv(RESULTS/"active_learning.csv",index=False)
    summary=df.groupby(["task","strategy","budget"]).agg(
        f1_mean=("f1","mean"),f1_std=("f1","std"),auc_mean=("auc","mean"),auc_std=("auc","std"),
        balanced_accuracy_mean=("balanced_accuracy","mean"),
        queried_positives_mean=("queried_positives","mean")).reset_index()
    summary.to_csv(RESULTS/"active_learning_summary.csv",index=False)
    return df

def calibration(labels):
    rows=[]; sel_rows=[]; bin_rows=[]
    for task in TASKS:
        z=np.load(RESULTS/f"baseline_predictions_{task}.npz")
        y=z["y"]; mask=~z["adapt_mask"]
        for model in ["logistic","random_forest","hist_gradient_boosting","temporal_pool_mlp"]:
            p=z[model][mask]; yy=y[mask]; e,bins=ece(yy,p)
            r={"task":task,"model":model,"split":"spatial_eval"}; r.update(metrics(yy,p)); r["ece"]=e; rows.append(r)
            for s in selective(yy,p): sel_rows.append({"task":task,"model":model,**s})
            for b in bins: bin_rows.append({"task":task,"model":model,**b})
    pd.DataFrame(rows).to_csv(RESULTS/"calibration.csv",index=False)
    pd.DataFrame(sel_rows).to_csv(RESULTS/"selective_accuracy.csv",index=False)
    pd.DataFrame(bin_rows).to_csv(RESULTS/"calibration_bins.csv",index=False)

def source_manifest():
    files=[]
    for name in ["features.tar.gz","labels.geojson","test_features.tar.gz"]:
        p=DATA/name
        files.append({"file":name,"bytes":p.stat().st_size,"sha256":sha256(p),
                      "url":f"https://zenodo.org/api/records/10251170/files/{name}/content"})
    manifest={"dataset":"CropHarvest","zenodo_record":10251170,"version":"v14",
      "record_url":"https://zenodo.org/records/10251170",
      "github_url":"https://github.com/nasaharvest/cropharvest",
      "licence":"CC BY-SA 4.0","files":files,
      "not_downloaded":"eo_data.tar.gz raw archive, 26.7 GB in Zenodo v14 listing"}
    (RESULTS/"source_manifest.json").write_text(json.dumps(manifest,indent=2))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--stage",choices=["audit","baselines","active","calibration","all"],default="all")
    args=ap.parse_args(); RESULTS.mkdir(parents=True,exist_ok=True)
    labels=load_labels(); source_manifest()
    if args.stage in ["audit","all"]: audit(labels)
    if args.stage in ["baselines","all"]: baselines(labels)
    if args.stage in ["active","all"]: active(labels)
    if args.stage in ["calibration","all"]: calibration(labels)

if __name__=="__main__": main()
