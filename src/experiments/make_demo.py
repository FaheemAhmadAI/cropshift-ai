#!/usr/bin/env python3
"""Build a self-contained HTML demo from saved results. No live satellite claim."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/"results"; OUT=ROOT/"demo.html"
act=pd.read_csv(R/"active_learning_summary.csv")
sel=pd.read_csv(R/"selective_accuracy.csv")
base=pd.read_csv(R/"baselines.csv")
src=pd.read_csv(R/"source_only_active_eval.csv")
data={"active":act.to_dict("records"),"selective":sel.to_dict("records"),
      "baselines":base[base.split=="official_test_all"].to_dict("records"),
      "source":src.groupby("task").agg(f1_mean=("f1","mean"),f1_std=("f1","std"),auc_mean=("auc","mean")).reset_index().to_dict("records")}
html="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CropShift AI v1 demo</title><style>
body{font-family:Arial,sans-serif;margin:0;background:#f4f6f3;color:#17231d}main{max-width:980px;margin:auto;padding:28px}
.card{background:white;border:1px solid #d8dfd8;border-radius:14px;padding:20px;margin:16px 0}h1{margin-bottom:6px}
label{font-weight:bold}select,input{margin:8px 12px 8px 4px;padding:7px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}
.metric{background:#eef4ef;border-radius:10px;padding:14px}.metric b{font-size:24px;display:block}small{color:#526158}
table{width:100%;border-collapse:collapse}th,td{padding:8px;border-bottom:1px solid #e2e7e2;text-align:left}
</style></head><body><main>
<h1>CropShift AI v1</h1><p>Few-label crop classification under geographic shift. This demo uses saved CropHarvest experiment results. It does not fetch live satellite data and does not predict a new farm.</p>
<section class="card"><h2>Label budget explorer</h2>
<label>Task <select id="task"><option value="kenya_maize">Kenya maize</option><option value="brazil_coffee">Brazil coffee</option><option value="togo_crop">Togo crop</option></select></label>
<label>Strategy <select id="strategy"><option>random</option><option>uncertainty</option><option>diversity</option><option>hybrid</option></select></label>
<label>Budget <select id="budget"></select></label>
<div class="grid"><div class="metric">Mean F1<b id="f1"></b><small id="f1std"></small></div>
<div class="metric">Mean AUC<b id="auc"></b><small>Five seeds</small></div>
<div class="metric">Source-only F1<b id="source"></b><small>Same spatial evaluation split</small></div>
<div class="metric">Change vs source<b id="delta"></b><small>Percentage points of F1</small></div></div></section>
<section class="card"><h2>Abstention explorer</h2>
<label>Model <select id="model"><option>logistic</option><option selected>random_forest</option><option>hist_gradient_boosting</option><option>temporal_pool_mlp</option></select></label>
<label>Coverage kept <input id="coverage" type="range" min="10" max="100" step="10" value="80"><span id="covlabel">80%</span></label>
<div class="grid"><div class="metric">Selective accuracy<b id="selacc"></b><small>Accuracy on kept predictions</small></div>
<div class="metric">Selective F1<b id="self1"></b><small>F1 on kept predictions</small></div>
<div class="metric">Errors sent to abstain<b id="errcap"></b><small>Share of all errors in abstained set</small></div>
<div class="metric">Confidence threshold<b id="thr"></b><small>Minimum kept confidence</small></div></div>
<p><small>Abstention means: do not trust this prediction automatically; ask for a human label or review.</small></p></section>
<section class="card"><h2>How to read this</h2><p>Adaptation labels came from one spatial part of the official CropHarvest test region. Evaluation used a disjoint spatial part. Brazil active learning used a fixed 20,000-pixel stratified subset of the dense labelled test pixels; baselines used the full labelled official test set.</p></section>
</main><script>
const D=__DATA__; const $=id=>document.getElementById(id); const fmt=x=>(100*x).toFixed(1)+'%';
function budgets(){const t=$('task').value,s=$('strategy').value;const bs=[...new Set(D.active.filter(x=>x.task==t&&x.strategy==s).map(x=>x.budget))].sort((a,b)=>a-b);
$('budget').innerHTML=bs.map(b=>`<option>${b}</option>`).join(''); if(bs.includes(100))$('budget').value=100; update();}
function update(){const t=$('task').value,s=$('strategy').value,b=+$('budget').value;
const r=D.active.find(x=>x.task==t&&x.strategy==s&&x.budget==b); const src=D.source.find(x=>x.task==t);
$('f1').textContent=fmt(r.f1_mean);$('f1std').textContent='Standard deviation '+(100*r.f1_std).toFixed(1)+' points';
$('auc').textContent=r.auc_mean.toFixed(3);$('source').textContent=fmt(src.f1_mean);
$('delta').textContent=((r.f1_mean-src.f1_mean)*100>=0?'+':'')+((r.f1_mean-src.f1_mean)*100).toFixed(1);
const cov=+$('coverage').value/100;$('covlabel').textContent=$('coverage').value+'%';
const q=D.selective.filter(x=>x.task==t&&x.model==$('model').value).sort((a,b)=>Math.abs(a.coverage-cov)-Math.abs(b.coverage-cov))[0];
$('selacc').textContent=fmt(q.selective_accuracy);$('self1').textContent=fmt(q.selective_f1);
$('errcap').textContent=fmt(q.errors_captured_in_abstained);$('thr').textContent=q.confidence_threshold.toFixed(3);}
['task','strategy'].forEach(id=>$(id).addEventListener('change',budgets));
['budget','model','coverage'].forEach(id=>$(id).addEventListener('input',update)); budgets();
</script></body></html>"""
OUT.write_text(html.replace("__DATA__",json.dumps(data)))
print(OUT,OUT.stat().st_size)
