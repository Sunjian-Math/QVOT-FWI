"""Re-run the four frozen methods on a CUDA device in a fresh, separate directory."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
C=Path(__file__).resolve().parent; D=C.parent
def main():
 p=argparse.ArgumentParser(); p.add_argument('--method',choices=['all','NL2','GSOT','VUOT','QVOT'],default='all');p.add_argument('--out',type=Path);p.add_argument('--plan',action='store_true',help='Inspect all stages/settings without a GPU or creating files');a=p.parse_args()
 fs=['8','10','15','20','full']; cfg=json.loads((D/'config/methods.json').read_text());methods=list(cfg) if a.method=='all' else [a.method]
 if a.plan:
  print(json.dumps({m:{'stages':fs,**cfg[m]} for m in methods},indent=2));return
 if a.out is None:p.error('Pass --out pointing to a new, separate directory.')
 out=a.out.resolve()
 if out.exists() or D==out or D in out.parents:p.error('Output must be new and outside the frozen case package.')
 import torch
 if not torch.cuda.is_available():p.error('CUDA is required for the actual archived inversion; use verify.py for CPU checks.')
 out.mkdir(parents=True)
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1',PYTHONOPTIMIZE='0',TZ='UTC',R137_ROOT=str(C),R132_GATE=str(C/'gpu_stencil_gate.py'),R137_LEDGER_NAME='precondition',R137_PHASE='precondition',R288E_ARCHIVE=str(D/'data/grid_diagnostic.npz'),R288E_SELECTION=str(D/'data/window_gate.json'),R288E_TRACK='full_joint')
 for m in methods:
  prev='';t0=time.perf_counter()
  for st in fs:
   dest=out/m/st;dest.mkdir(parents=True)
   env.update(R288E_METHOD=cfg[m]['driver_tag'],R288E_STAGE=st,R288E_PREV=prev,R288E_CFG=json.dumps(dict(cfg[m]['config'],solver=cfg[m]['solver'])),R136_OUT=str(dest),R132_OUT=str(dest),R208_ROOT=str(dest))
   print(m,st,flush=True)
   with (dest/'run.log').open('w') as log:
    done=subprocess.run([sys.executable,'-B','-u',str(C/'direct280.py')],env=env,stdout=log,stderr=subprocess.STDOUT)
   (dest/'exit_code').write_text(str(done.returncode)+'\n')
   if done.returncode:raise SystemExit(f'{m}/{st}: see {dest}/run.log')
   r=json.loads((dest/'summary.json').read_text());assert r['optimizer_success'] and all(r[k] for k in ('original_audit','initial_audit','endpoint_audit'))
   prev=str(dest)
  (out/m/'wall_seconds.json').write_text(json.dumps({'inclusive_method_wall_s':time.perf_counter()-t0},indent=2)+'\n')
if __name__=='__main__':main()

