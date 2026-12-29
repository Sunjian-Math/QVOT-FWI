"""Independent CPU verification: unchanged original arrays, metrics and first-hit rule."""
from pathlib import Path
import numpy as np,hashlib,json
from scipy.ndimage import uniform_filter
root=Path(__file__).resolve().parent.parent/'data'
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
z=np.load(root/'observations.npz');t=z['truth'];assert sha(z['observed'])=='35f8291aa64de5f68283e5c91f905ef2c89077e35cf4cbe3ebf361e4eaaa575c'
for method,stop in [('NL2',263),('GSOT',261),('VUOT',251),('QVOT',312)]:
 d=root/method;h={r['step']:r for r in json.loads((d/'history.json').read_text())};scores=json.loads((d/'scores.json').read_text())
 if isinstance(scores,dict):scores=scores.get('records',scores.get('scores',[]))
 r=next(r for r in scores if r['step']==stop)
 a=np.load(d/'models'/f'm_{stop:03}.npy'); assert sha(a)==r['model_sha']==h[stop]['model_sha']
 for i,k in enumerate(('vp','vs')):
  x=a[i];y=t[i];u=uniform_filter(x,7);v=uniform_filter(y,7);vx=49/48*(uniform_filter(x*x,7)-u*u);vy=49/48*(uniform_filter(y*y,7)-v*v);cv=49/48*(uniform_filter(x*y,7)-u*v)
  c1=(.01*[1.2,.7][i])**2;c2=(.03*[1.2,.7][i])**2
  rmse=float(np.sqrt(np.mean((1000*(x-y))**2)));ssim=float((((2*u*v+c1)*(2*cv+c2))/((u*u+v*v+c1)*(vx+vy+c2)))[3:-3,3:-3].mean())
  assert abs(rmse-r[k]['RMSE'])<1e-8 and abs(ssim-r[k]['SSIM'])<1e-8
 count=0
 for j in range(130,stop+1):
  ej=100*max(abs(h[i]['relative_decrease']) for i in range(j-4,j+1))
  prev=np.load(d/'models'/f'm_{j-5:03}.npy');den=np.linalg.norm(prev);num=0.
  for i in range(j-4,j+1):
   now=np.load(d/'models'/f'm_{i:03}.npy');num+=np.linalg.norm(now-prev);prev=now
  count=count+1 if ej<=1. and 100*num/den<=.1 else 0
  assert count<20 or j==stop
 assert count==20
 print('ELASTIC_REPLAY_OK',method,stop,r['vp']['RMSE'],r['vs']['RMSE'],flush=True)
