#!/usr/bin/env python3
"""Post-hoc model scoring of a real newly saved Square first-or-cap checkpoint.
This is never imported by or called inside the optimizer or stopping callback.
"""
from pathlib import Path
import argparse,csv,json
import numpy as np
from scipy.ndimage import uniform_filter
ROOT=Path(__file__).resolve().parents[1]
def score(v,t):
 v=np.asarray(v,dtype=np.float64);t=np.asarray(t,dtype=np.float64)
 assert v.shape==t.shape==(59,79) and np.isfinite(v).all() and np.isfinite(t).all()
 e=v-t;k=49/48
 u,w=uniform_filter(t,7),uniform_filter(v,7)
 vx=k*(uniform_filter(t*t,7)-u*u);vy=k*(uniform_filter(v*v,7)-w*w);c=k*(uniform_filter(t*v,7)-u*w)
 s=((2*u*w+.011**2)*(2*c+.033**2))/((u*u+w*w+.011**2)*(vx+vy+.033**2))
 return dict(rmse_m_s=float(1000*np.sqrt(np.mean(e*e))),relative_l2_pct=float(100*np.linalg.norm(e)/np.linalg.norm(t)),ssim=float(s[3:-3,3:-3].mean()),center_rmse_m_s=float(1000*np.sqrt(np.mean(e[24:35,34:45]**2))))
def truth(case):
 with np.load(ROOT/"data"/case/"controlled_observations.npz",allow_pickle=False) as f:return np.array(f["truth_parameter"],copy=True)
def selftest():
 rows=list(csv.DictReader((ROOT/"metrics.csv").open()))
 assert len(rows)==28
 for r in rows:
  with np.load(ROOT/"results"/r["method"]/r["case"]/"final_model.npz",allow_pickle=False) as f:
   values=score(f["model"],truth(r["case"]))
  np.testing.assert_allclose([values[k] for k in values],[float(r[k]) for k in values],rtol=1e-9,atol=1e-10)
 print("PASS post-hoc Square physical model scorer on 28 actual saved selected models; no optimizer/GPU.")
def main():
 p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true");p.add_argument("--case");p.add_argument("--output-dir",type=Path);a=p.parse_args()
 if a.self_test:
  selftest();return
 if not a.case or not a.output_dir:p.error("Provide --case and actual fresh --output-dir.")
 out=a.output_dir.resolve();assert out!=ROOT and ROOT not in out.parents
 meta=json.loads((out/"first_or_cap.json").read_text())
 with np.load(out/"first_or_cap.npz",allow_pickle=False) as f:
  v=np.array(f["model"],copy=True);k=int(f["step"])
 assert k==int(meta["step"]) and 1<=k<=600
 values=score(v,truth(a.case))
 result={"case":a.case,"accepted_steps":k,"stop_reason_as_recorded":meta.get("trigger",meta.get("stop_reason")),"post_hoc_only":True,**values}
 q=out/"posthoc_model_metrics.json"
 if q.exists():p.error("Refuse overwrite of an existing score receipt.")
 q.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");print(json.dumps(result,indent=2))
if __name__=="__main__":main()
