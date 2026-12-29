#!/usr/bin/env python3
"""Independent CPU checkpoint reviewer. Mirrors the archived acceptance/safety rules.
True model is read only here, never by the training objective. No truth-based selection of the final stop.
"""
import sys,hashlib,json,io
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter

import os,json
from pathlib import Path
def _vuot_tol():
    return float(json.loads((Path(os.environ["MARM_CASE_PACKAGE"])/"config/VUOT.json").read_text())["native_data_parameters"]["inner_tol"])
C,L=map(Path,sys.argv[1:3]);node,k=int(sys.argv[3]),int(sys.argv[4]);phase,method=sys.argv[5:]
truth=np.load(C/'data/truth.npy',allow_pickle=False).astype(np.float64)
b=(L/str(node)/f'live_input/{k:04}.npz').read_bytes()
with np.load(io.BytesIO(b),allow_pickle=False) as f:a=f['model'];m=json.loads(f['meta'].item())
sha=lambda q:hashlib.sha256(q).hexdigest()
h=sha(np.ascontiguousarray(a).tobytes())
assert a.shape==(141,681) and np.isfinite(a).all() and h==m['array_sha256']==m['row']['model_sha'] and m['node']==node and m['step']==k and m['method']==method
buf=io.BytesIO();np.save(buf,a,allow_pickle=False);assert sha(buf.getvalue())==m['file_sha256']
q=m['row'];f=q.get('frequency')
allow=(k==0 or (q.get('Q_descended',False) and q['Q_after']<=q['Q_before'] and f==(3 if k<=25 else 6 if k<=100 else 12)))
if method=='VUOT' and k:
    pc=q['pcg_after'];allow=allow and pc['max_gap']<=_vuot_tol() and pc['max_residual']<=_vuot_tol() and pc['max_dual_constraint']<=1+1e-12
c1=(.01*np.ptp(truth))**2;c2=(.03*np.ptp(truth))**2
u=uniform_filter(a,7);w=uniform_filter(truth,7)
va=49/48*(uniform_filter(a*a,7)-u*u);vb=49/48*(uniform_filter(truth*truth,7)-w*w);ca=49/48*(uniform_filter(a*truth,7)-u*w)
ss=(2*u*w+c1)*(2*ca+c2)/((u*u+w*w+c1)*(va+vb+c2))
row={'node':node,'step':k,'frequency':f,'q':q.get('Q_after'),'RMSE':float(np.sqrt(np.mean((a-truth)**2))),'deep_RMSE':float(np.sqrt(np.mean((a[80:]-truth[80:])**2))),'SSIM':float(ss[3:-3,3:-3].mean()),'deep_SSIM':float(ss[83:-3,3:-3].mean()),'RE':float(np.linalg.norm(a-truth)/np.linalg.norm(truth))}
# Truth metrics are emitted for independent evaluation only and cannot hold a fresh trajectory.
# Historical reused boundary checkpoints retain their original identity verification.
dest=L/'local_cpu_scores';dest.mkdir(exist_ok=True)
if ((k==100 and phase.endswith('12') and not __import__('os').environ.get('MARM_FRESH_PREFIX')) or
        (k==273 and phase=='VUOTrestart' and not __import__('os').environ.get('MARM_FRESH_RESTART_PREFIX'))):
    src=(C/'evidence'/method/'score_0100.json') if k==100 else (C/'evidence/VUOT/restart_273/score_0273.json')
    old=json.loads(src.read_text())
    allow=allow and old['array_sha256']==h and old['file_sha256']==m['file_sha256'] and all(abs(row[key]-old[key])<1e-8 for key in ('RMSE','SSIM','RE','deep_RMSE','deep_SSIM'))
(dest/f's{node}-{k:04}.json').write_text(json.dumps(row,allow_nan=False))
print(json.dumps(dict(node=node,step=k,array_sha256=h,allow=bool(allow))))

