#!/usr/bin/env python3
"""Source-only RF reference on exactly the active-learning evaluation split."""
from pathlib import Path
import numpy as np, pandas as pd
import cropshift_experiments as ce
labels=ce.load_labels(); mean,std=ce.load_norm(); rows=[]
for task in ce.TASKS:
    X,y,meta,_=ce.load_source(task,labels,mean,std)
    Xt,yt,la,lo,src,files=ce.load_target(task,mean,std)
    idx_path=ce.RESULTS/f"active_universe_indices_{task}.npy"
    if idx_path.exists():
        chosen=np.load(idx_path); Xt,yt,la,lo,src=Xt[chosen],yt[chosen],la[chosen],lo[chosen],src[chosen]
    adapt,_=ce.spatial_split(yt,la,lo); ev=np.where(~adapt)[0]
    for seed in ce.SEEDS:
        p,runtime,_=ce.fit_predict("random_forest",X,y,Xt[ev],seed=seed)
        r={"task":task,"seed":seed,"budget":0,"strategy":"source_only","runtime_sec":runtime}
        r.update(ce.metrics(yt[ev],p)); rows.append(r); print(task,seed,r["f1"],r["auc"])
pd.DataFrame(rows).to_csv(ce.RESULTS/"source_only_active_eval.csv",index=False)
