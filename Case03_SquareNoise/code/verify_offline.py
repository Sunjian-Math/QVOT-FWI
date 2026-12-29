#!/usr/bin/env python3
"""Verify first-hit decisions, primary reconstruction metrics, all input arrays and package manifest without using a GPU."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
root=Path(__file__).resolve().parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def ah(x):return sha(np.ascontiguousarray(x).tobytes())
def native_ssim(t,m):
 u,v=uniform_filter(t,7),uniform_filter(m,7);k=49/48
 vx=k*(uniform_filter(t*t,7)-u*u);vy=k*(uniform_filter(m*m,7)-v*v);c=k*(uniform_filter(t*m,7)-u*v)
 return float((((2*u*v+.011**2)*(2*c+.033**2))/((u*u+v*v+.011**2)*(vx+vy+.033**2)))[3:-3,3:-3].mean())
def check():
 man=root/'MANIFEST.sha256'; lines=man.read_text().splitlines()
 for line in lines:
  d,n=line.split("  ",1);assert sha((root/n).read_bytes())==d,n
 assert {line.split('  ',1)[1] for line in lines}=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=man}
 r=list(csv.DictReader((root/'metrics.csv').open()));assert len(r)==28; assert len({(q['method'],q['case']) for q in r})==28
 for row in r:
  m,c=row['method'],row['case'];d=root/'results'/m/c
  with np.load(d/'accepted_parameters.npz',allow_pickle=False) as a:p=a['p']
  with np.load(root/'data'/c/'controlled_observations.npz',allow_pickle=False) as o:
   meta=json.loads((root/'data'/c/'observation_protocol.json').read_text())
   assert {k:ah(o[k]) for k in o.files}==meta['sha256']
   t=o['truth_parameter'];initial=o['initial_parameter']
  with np.load(root/'plot_data'/(c+'.npz'),allow_pickle=False) as f:
   np.testing.assert_array_equal(f['velocity_'+m],p[-1,:4661].reshape(t.shape)*1000);np.testing.assert_array_equal(f['truth'],t*1000)
  np.testing.assert_array_equal(p[0,:4661].reshape(t.shape),initial)
  h=json.loads((d/'native_history.json').read_text())
  assert p.shape==(len(h)+1,4663) and [int(x['step']) for x in h]==list(range(1,len(h)+1))
  assert len(h)==int(row['first_accepted_step'])
  L=np.array([v['objective'] for v in h]);dc=np.r_[abs(h[0]['relative_objective_change']),abs(np.diff(L))/np.maximum(abs(L[:-1]),1e-30)]
  jump=np.linalg.norm(np.diff(p[:,:4661],axis=0),axis=1);ns=np.linalg.norm(p[:,:4661],axis=1)
  ej={i:float(dc[i-20:i].max()) for i in range(20,len(p))}
  em={i:float(jump[i-20:i].sum()/ns[i-20]) for i in range(20,len(p))}
  ok={i:ej[i]<=.000002 and em[i]<=.0007 for i in range(20,len(p))}
  hits=[k for k in range(59,len(p)) if all(ok[i] for i in range(k-39,k+1))]
  assert hits==[len(h)]==[int(row['first_accepted_step'])],(m,c,hits)
  k=len(h);assert int(row['streak_start_accepted_step'])==k-39 and int(row['persistence_windows'])==40 and row['stop_reason']=='joint_rule'
  np.testing.assert_allclose([100*max(ej[i] for i in range(k-39,k+1)),100*max(em[i] for i in range(k-39,k+1)),100*ej[k],100*em[k]],[float(row[q]) for q in ('E_J_pct','E_m_pct','E_J_last_window_pct','E_m_last_window_pct')],rtol=1e-10,atol=1e-13)
  with np.load(d/'final_model.npz',allow_pickle=False) as f: v=f['model']; np.testing.assert_array_equal(v,p[-1,:4661].reshape(t.shape))
  e=v-t;np.testing.assert_allclose([1000*np.sqrt(np.mean(e**2)),100*np.linalg.norm(e)/np.linalg.norm(t),native_ssim(t,v),1000*np.sqrt(np.mean(e[24:35,34:45]**2))], [float(row[q]) for q in ('rmse_m_s','relative_l2_pct','ssim','center_rmse_m_s')],rtol=1e-9,atol=1e-10)
  receipt=json.loads((d/'waveform_cpu_receipt.json').read_text())
  assert receipt['step']==int(row['first_accepted_step']) and receipt['model_sha256_native_km_s']==ah(v)
  assert max(receipt['terminal_CPU_vs_GPU_relative_l2'].values())<=1e-10 and receipt['terminal_parity_verified_prior_run']==51902203205 and receipt['prior_verified_package_sha256']=='5b0d963f6c7c00a753e09a3e048ea236a05add55f15e8a44d729c60cc5388c31'
  with np.load(d/'waveforms_first_hit.npz',allow_pickle=False) as waves, np.load(root/'data'/c/'controlled_observations.npz',allow_pickle=False) as obs:
   for sp,key in (('training','sparse'),('held','held'),('test','test')):
    y,b=waves[sp+'_prediction'],obs[key];s=receipt['metrics'][sp]
    assert ah(y)==s['prediction_sha256'] and ah(b)==s['observation_sha256'] and y.shape==b.shape
    np.testing.assert_allclose([np.linalg.norm(y-b)/np.linalg.norm(b),np.linalg.norm(y/np.linalg.norm(y)-b/np.linalg.norm(b))],[float(row[sp+'_raw_relative_l2']),float(row[sp+'_unit_normalized_relative'])],rtol=1e-12,atol=1e-14)
  assert abs(float(row['total_s'])-sum(float(row[k]) for k in ('preparation_s','initial_objective_s','optimizer_s')))<1e-9
 print('PASS: package hashes, 7 input sets, 28 strict first hits, 40-window sustained gates, actual reconstructions, timing and validated held/test waveform scores')
if __name__=='__main__':check()