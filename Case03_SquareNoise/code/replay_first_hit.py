#!/usr/bin/env python3
"""New prospective rule with unchanged frozen native training code; supply one method/one dataset."""
import argparse,json,os,sys,runpy
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--method',required=True,choices=['nl2','gsot','vuot','qvot']);parser.add_argument('--case',required=True)
parser.add_argument('--out',required=True,type=Path);args=parser.parse_args()
root=Path(__file__).resolve().parents[1];W=root/'code/runtime';m,c=args.method,args.case
proto=root/'data'/c/'observation_protocol.json'
if c not in json.loads((root/'config/cases.json').read_text()): parser.error('Unknown case')
if args.out.exists():parser.error('Output directory already exists. Choose a new folder.')
out=args.out.resolve();out.mkdir(parents=True);train=out/'training_only';train.mkdir()
import numpy as np
from stop_rule import stop_status
from scipy import optimize
meta=json.loads(proto.read_text()); rule=json.loads((root/'config/rule_and_methods.json').read_text()); cfg=rule['methods'][m]
assert (rule['window'],rule['max_relative_objective_change'],rule['cumulative_relative_model_update'],rule['sustained_overlapping_windows'],rule['max_accepted_steps'])==(20,.000002,.0007,40,600)
with np.load(proto.parent/'controlled_observations.npz',allow_pickle=False) as obs:
 a={k:obs[k] for k in obs.files if k not in ('test','held')}
for k in ('test','held'):
 for key in ('sha256','clean_sha256'):meta.get(key,{}).pop(k,None)
np.savez_compressed(train/'controlled_observations.npz',**a);(train/'observation_protocol.json').write_text(json.dumps(meta))
driver=root/'code/drivers'/(m+'.py')
os.environ.update(R137_ROOT=str(W),R132_GATE=str(W/'payload/gpu_stencil_gate.py'),R145_BATCH=str(W/'baseline'),R208_REF=str(W/'payload'),R208_METHOD=m,R208_ROOT=str(train),R136_OUT=str(out),R132_OUT=str(out),R137_LEDGER_NAME=m,R137_PHASE='setup',R233_STAGE='formal',R233_STEPS='600',R233_ALPHA_MULT='1.0',R233_NOISE=str(meta['noise_relative_l2']),R289S_CFG=json.dumps(cfg),R289S_SOLVER=json.dumps(dict(maxls=20,maxcor=100)),MPLBACKEND='Agg')
os.environ.pop('R298_AUDIT_MODEL',None)
sys.path.insert(0,str(W/'patch'))
class FirstHit(BaseException):pass
native_min=optimize.minimize
def monitored(*a,**kw):
 cb=kw['callback']
 def callback(x):
  g=cb.__globals__;n0=len(g['hist'])
  try:cb(x)
  except Exception as exc:
   # Native callback records its accepted 600th step before raising its own iteration-budget signal.
   # Do not swallow any premature solver failure or user abort.
   if len(g['hist'])!=n0+1 or len(g['hist'])!=600 or str(exc)!='iteration_budget_600':raise
  hist=g['hist'];k=len(hist);bank=g['accepted'];assert k==n0+1
  if k<59:return
  full=np.vstack([g['p0'],*bank]);r=stop_status(full[:,:4661],[v['objective'] for v in hist],hist[0]['relative_objective_change'])
  if r is not None:
   p=bank[-1];np.savez_compressed(out/'first_or_cap.npz',p=p,model=p[:4661].reshape(59,79),step=k,accepted_parameters=np.asfortranarray(full))
   (out/'first_or_cap.json').write_text(json.dumps(dict(step=k,trigger=r['stop_reason'],E_J=r['E_J'],E_m=r['E_m'],E_J_last_window=r['last_window_E_J'],E_m_last_window=r['last_window_E_m'],persistence_windows=r['persistence_windows'],streak_start_step=r['streak_start_step'],history=hist),indent=2));raise FirstHit
 kw['callback']=callback
 kw['options']=dict(kw['options'],maxiter=600,maxfun=2400)
 return native_min(*a,**kw)
optimize.minimize=monitored
try:
 sys.argv=[str(driver),'sparse_fixed']; runpy.run_path(str(driver),run_name='__main__')
except FirstHit: pass
finally: optimize.minimize=native_min
if not (out/'first_or_cap.json').is_file():sys.exit('Native optimizer exited before common criterion or cap. See native output; do not count this as convergence.')
print((out/'first_or_cap.json').resolve())
