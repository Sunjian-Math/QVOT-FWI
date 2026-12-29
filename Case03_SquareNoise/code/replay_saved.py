#!/usr/bin/env python3
"""Replay a stored true prefix under the strict 20-step/40-window rule. No PDE solver or GPU."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--method',required=True,choices=['NL2','GSOT','VUOT','QVOT'])
parser.add_argument('--case',required=True)
parser.add_argument('--out',required=True,type=Path)
args=parser.parse_args()
if args.out.exists():parser.error('Choose a new output directory.')
rule=json.loads((root/'config/rule_and_methods.json').read_text())
w,jtol,ptol,persist,cap=rule['window'],rule['max_relative_objective_change'],rule['cumulative_relative_model_update'],rule['sustained_overlapping_windows'],rule['max_accepted_steps']
assert (w,jtol,ptol,persist,cap)==(20,.000002,.0007,40,600)
case=root/'results'/args.method/args.case
h=json.loads((case/'native_history.json').read_text())
with np.load(case/'accepted_parameters.npz',allow_pickle=False) as f:p=f['p']
d=np.r_[abs(h[0]['relative_objective_change']),abs(np.diff([v['objective'] for v in h]))/np.maximum(abs(np.array([v['objective'] for v in h[:-1]])),1e-30)]
n=np.linalg.norm(p[:,:4661],axis=1);j=np.linalg.norm(np.diff(p[:,:4661],axis=0),axis=1)
ej={i:float(d[i-w:i].max()) for i in range(w,len(h)+1)}
em={i:float(j[i-w:i].sum()/n[i-w]) for i in range(w,len(h)+1)}
ok={i:ej[i]<=jtol and em[i]<=ptol for i in range(w,len(h)+1)}
k=next((i for i in range(w+persist-1,min(cap,len(h))+1) if all(ok[q] for q in range(i-persist+1,i+1))),None)
assert k is not None and k==len(h) and len(p)==len(h)+1
row=next(r for r in csv.DictReader((root/'metrics.csv').open()) if (r['method'],r['case'])==(args.method,args.case))
assert int(row['first_accepted_step'])==k
model=p[k,:4661].reshape(59,79);assert hashlib.sha256(np.ascontiguousarray(model).tobytes()).hexdigest()==row['model_sha256_native_km_s']
with np.load(case/'final_model.npz',allow_pickle=False) as f:np.testing.assert_array_equal(model,f['model'])
EJ=max(ej[i] for i in range(k-persist+1,k+1));EM=max(em[i] for i in range(k-persist+1,k+1))
np.testing.assert_allclose([100*EJ,100*EM],[float(row['E_J_pct']),float(row['E_m_pct'])],rtol=1e-10,atol=1e-13)
args.out.mkdir(parents=True)
np.savez_compressed(args.out/'first_or_cap.npz',p=p[k],model=model,step=k,accepted_parameters=p)
report=dict(method=args.method,case=args.case,step=k,stop='joint_rule',E_J=EJ,E_m=EM,E_J_last_window=ej[k],E_m_last_window=em[k],persistence_windows=persist,streak_start_step=k-persist+1,historical_metrics=row,replay='read_only_saved_native_history',history=h[:k])
(args.out/'first_or_cap.json').write_text(json.dumps(report,indent=2))
print('PASS saved strict first-hit replay',args.out,k)
