"""Verify all files and all four actual accepted-step histories; no GPU required."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
from scipy.ndimage import uniform_filter
D=Path(__file__).resolve().parents[1]; methods=['NL2','GSOT','VUOT','QVOT']; bands=['8','10','15','20','full']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def ssim(t,v):
 # Exact scikit-image 0.24.0 default uniform population means; sample covariance; border crop; unit km/s.
 a=t/1000.;b=v/1000.;ua=uniform_filter(a,size=7);ub=uniform_filter(b,size=7)
 scale=49./48.;va=scale*(uniform_filter(a*a,size=7)-ua*ua);vb=scale*(uniform_filter(b*b,size=7)-ub*ub);cov=scale*(uniform_filter(a*b,size=7)-ua*ub)
 c1=(.01*.7)**2;c2=(.03*.7)**2
 S=((2*ua*ub+c1)*(2*cov+c2))/((ua*ua+ub*ub+c1)*(va+vb+c2))
 return S[3:-3,3:-3].mean()
def score(v,t):
 return [np.mean((v-t)**2)**.5,np.linalg.norm((v-t).ravel())/np.linalg.norm(t.ravel()),ssim(t,v)]
def close(a,b,eps): np.testing.assert_allclose(a,b,atol=eps,rtol=0)
def verify(check_manifest=True):
 checks=0
 if check_manifest:
  for line in (D/'MANIFEST.sha256').read_text().splitlines():
   h,p=line.split('  ',1);assert digest(D/p)==h,p;checks+=1
 method_cfg=read(D/'config/methods.json');ct=0;assembled={}
 import csv
 metrics={r['method']:r for r in csv.DictReader((D/'metrics.csv').open(encoding='utf-8-sig'))}
 audit_rows=list(csv.DictReader((D/'results/per_frequency_stops.csv').open(encoding='utf-8-sig')))
 plot=np.load(D/'data/plot_arrays.npz');ref=np.load(D/'data/controlled_observations.npz')
 for i in ('initial','truth'): np.testing.assert_array_equal(ref[i],plot[i])
 for m in methods:
  total=0;stages=[]; rel_max=0
  for band in bands:
   p=D/'results'/m/band;r=read(p/'summary.json');hist=read(p/'history.json');ev=read(p/'evaluation_history.json');f=np.load(p/'final.npz')
   assert r['config']==method_cfg[m]['config'] and r['solver']==method_cfg[m]['solver']; assert r['optimizer_success'] and 'CONVERGENCE' in r['stop'] and r['iterations']<50
   assert r['endpoint_audit'] and r['initial_audit'] and r['original_audit']
   assert r['iterations']==len(hist)==len(list(p.glob('accepted_*.npz'))) and r['evaluations']==len(ev)
   assert (p/'exit_code').read_text().strip()=='0'
   assert len(next(x for x in audit_rows if x['method']==m and x['frequency_stage']==band))>0
   for key in ('truth','initial'):np.testing.assert_array_equal(f[key],plot[key])
   for j,h in enumerate(hist,1):
    a=np.load(p/f'accepted_{j:03d}.npz');v=a['model']
    # Native accepted models, final.npz, and plot grids are all in m/s.
    if v.shape!=f['model'].shape:raise ValueError((p,j,v.shape))
    assert v.max()>1000
    vals=score(v,f['truth'])
    close(vals[0],h['rmse_m_s'],5e-9);close(vals[1],h['relative_l2'],1e-10);close(vals[2],h['ssim'],2e-9)
    rel_max=max(rel_max,abs(vals[0]-h['rmse_m_s']))
   close(score(f['model'],f['truth'])[0],r['rmse_m_s'],1e-9)
   close(np.linalg.norm(f['prediction']-f['observation'])/np.linalg.norm(f['observation']),r['waveform_error'],1e-12)
   assert r['data_sha256']==hashlib.sha256(f['observation'].tobytes()).hexdigest()
   assert len(read(p/'block_scan.json')['trials'])==(601 if band=='full' else 0)
   if m=='VUOT':assert r['inner_solver']['max_residual']<=2e-6
   total+=len(hist);stages.append(len(hist))
  f=np.load(D/'results'/m/'full/final.npz');np.testing.assert_array_equal(f['model'],plot['velocity_'+m]);np.testing.assert_array_equal(ref['observation'],f['observation'])
  sc=score(f['model'],f['truth']);row=metrics[m];close(sc,[float(row[k]) for k in ('rmse_m_s','model_relative_error','ssim')],2.e-9)
  assert total==int(plot['step_'+m])==int(row['accepted_total'])
  assembled[m]={'steps':total,'stages':stages,'RMSE_m_s':sc[0],'relative_L2_percent':100*sc[1],'SSIM':sc[2],
  'max_accepted_RMSE_error_m_s':rel_max,'full_model_array_sha256':hashlib.sha256(f['model'].tobytes(order='C')).hexdigest(),
  'full_model_npz_sha256':digest(D/'results'/m/'full/final.npz')}
  ct+=total
 assert ct==269
 result=dict(verified_files=checks,stages=20,accepted_models=ct,methods=assembled)
 print(json.dumps(result,indent=2));return result
if __name__=='__main__':verify()

