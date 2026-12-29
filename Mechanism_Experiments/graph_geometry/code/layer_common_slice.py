"""Common physical two-parameter layer objective landscape, same forward and four frozen loss values.
Only CPU forward evaluations, no optimization or model comparison ranking by this slice.
"""
from pathlib import Path
import argparse,time,json,csv,hashlib,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse.linalg import factorized
import layer_native_cpu as cpu
import layer_native_losses as native_loss
from qvvw2.core import lift,frozen_objective_grad,normalized_l2_objective_grad
from shot_graph_mechanism import native_edges,laplacian,write_csv
R=Path(__file__).resolve().parent.parent; D=R/"data/layer";O=R/"results"
METHODS=("NL2","GSOT","VUOT","QVOT")
G={}
def initialize():
 a=np.load(D/"archived_waveforms.npz",allow_pickle=False);raw=np.load(D/"grid_diagnostic.npz",allow_pickle=False)
 gate=json.loads((D/"window_gate.json").read_text())["selected"]
 receipt=json.loads((D/"source_receipt.json").read_text())
 d=a["observation"];y0=a["initial_prediction"]
 assert d.shape==y0.shape==(1,14,66)
 dt_data=float(np.diff(a["sample_times_s"]).mean())
 gwt=receipt["archived_references"]["QVOT"]["formal_config"]
 assert gwt=={"eps":2.4,"graph_weights":[.2,1.,8.],"cross_weight":.25}
 fac=int(gate["fac"]); assert fac==6 and int(gate["ref"])==12
 nz,nx,ad,dt,h,nt,sig,_,__,___,____,ts=cpu.geometry(fac)
 cpu.nz=nz;cpu.nx=nx;cpu.a=ad;cpu.dt=dt;cpu.h=h;cpu.nt=nt;cpu.sig=sig
 cpu.sz=np.array([ad+fac]);cpu.sx=np.array([19*fac+ad]);cpu.rz=np.full(15,ad+fac)
 cpu.rx=np.array(tuple(range(5,34,2)))*fac+ad;cpu.ts=ts;cpu.fac=fac
 assert np.allclose(ts*dt,raw["times"],atol=1e-12,rtol=0)
 w,_=cpu.wave(np.array([0.,0.]))
 native_loss.d=d;native_loss.y0=y0;native_loss.RMS=float(np.sqrt(np.mean(d*d)));native_loss.dt=dt_data
 gs=native_loss.GraphLoss(receipt["archived_references"]["GSOT"]["formal_config"])
 vu=native_loss.AuditedVUOT(d,receipt["archived_references"]["VUOT"]["formal_config"])
 eps=gwt["eps"];rd,_=lift(d.ravel(),eps)
 I,J,W,F=native_edges(d.shape,rd)
 B=laplacian(I,J,W,2*d.size)
 qsetup=dict(d=d.ravel(),rho_d=rd,B=B,eps=eps,shape=d.shape,solver=factorized(B[:-1,:-1].tocsc()))
 loss={"NL2":lambda y:normalized_l2_objective_grad(y.ravel(),d.ravel()),
       "GSOT":gs,"VUOT":vu,"QVOT":lambda y:frozen_objective_grad(y.ravel(),qsetup)}
 bases={m:float(loss[m](y0)[0]) for m in METHODS}
 assert min(bases.values())>0
 G.update(a=a,raw=raw,gate=gate,receipt=receipt,loss=loss,bases=bases,vu=vu,w=w,ad=ad,fac=fac,ts=ts)
def model(q):
 fac=G["fac"];z=np.arange(29*fac+1)*10./fac
 v=2.+.5*q[2]*(1+np.tanh((z-q[0])/5))+.5*q[3]*(1+np.tanh((z-q[1])/5))
 return np.broadcast_to(v[:,None],(29*fac+1,39*fac+1)).copy()
def predict(q,raw=False):
 g=G;ad=g["ad"];fac=g["fac"]
 d,_=cpu.cpu_forward(np.pad(model(q)*1000,ad,mode="edge"),g["w"],ad+fac,need=False)
 y=d[g["ts"]].T[None,:,:]
 if raw:return y
 ri=np.asarray(g["gate"]["receivers"]);ti=np.asarray(g["gate"]["samples"])
 return y[:,ri,:][:,:,ti]
def evaluate(task):
 ix,jx,dv,d2=task
 q=np.array([80.,d2,dv,.3])
 y=predict(q)
 row=dict(d2_index=jx,dv_index=ix,d1_m=80.,d2_m=float(d2),dv_km_s=float(dv),db_km_s=.3)
 for m in METHODS:
  value,gradient=G["loss"][m](y)
  assert np.isfinite(value) and np.isfinite(gradient).all() and value>0,(task,m,value)
  row["raw_"+m]=float(value)
  row["normalized_"+m]=float(value/G["bases"][m])
  if m=="VUOT":
   rec=G["vu"].last
   row["VUOT_inner_iterations"]=max(int(r["iterations"]) for r in rec)
   row["VUOT_certified_gap"]=max(float(r["gap"]) for r in rec)
   row["VUOT_certified_residual"]=max(float(r["residual"]) for r in rec)
   assert max(row["VUOT_certified_gap"],row["VUOT_certified_residual"])<=G["vu"].tol
 return ix,jx,row,y
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--workers",type=int,default=3);args=ap.parse_args()
 assert 1<=args.workers<=4
 t0=time.perf_counter();initialize()
 d=G["a"];raw=G["raw"];receipt=G["receipt"]
 parity={}
 for name in ("truth","initial"):
  y=predict(raw[name+"_parameters"],raw=True);ref=raw[name+"_6"]
  er=float(np.linalg.norm(y-ref)/np.linalg.norm(ref));assert er<1e-12
  parity[name]=er
 endpoint={}
 for m in METHODS:
  original=receipt["archived_references"][m]["objective_relative"]
  value=G["loss"][m](d["final_prediction_"+m])[0]/G["bases"][m]
  error=abs(value-original)/max(abs(value),abs(original),1e-20)
  assert error<2e-6,(m,value,original,error)
  endpoint[m]={"cpu_loss_ratio":float(value),"archived_loss_ratio":original,"relative_diff":float(error)}
 print("PASS actual CPU/CUDA archive parity and native frozen loss endpoints",endpoint,flush=True)
 proto=receipt["new_slice_protocol"];d2=np.array(proto["d2_m"]);dv=np.array(proto["dv_km_s"])
 tasks=[(i,j,float(v),float(z)) for i,v in enumerate(dv) for j,z in enumerate(d2)]
 waveforms=np.zeros((len(dv),len(d2),*d["observation"].shape));rows=[]
 if args.workers==1:
  it=map(evaluate,tasks)
  ex=None
 else:
  ex=ProcessPoolExecutor(max_workers=args.workers,initializer=initialize);it=ex.map(evaluate,tasks,chunksize=1)
 try:
  for ix,jx,row,y in it:
   rows.append(row);waveforms[ix,jx]=y
   if len(rows)%12==0 or len(rows)==len(tasks):print(f"COMMON_SLICE {len(rows)}/{len(tasks)} {time.perf_counter()-t0:.1f}s",flush=True)
 finally:
  if ex:ex.shutdown()
 assert len(rows)==120 and np.isfinite(waveforms).all()
 write_csv(O/"layer_common_slice_values.csv",rows)
 np.savez_compressed(O/"layer_common_slice_waveforms.npz",d2_m=d2,dv_km_s=dv,predictions=waveforms,truth_reference=d["observation"],original_initial_prediction=d["initial_prediction"],receiver_x_m=d["receiver_x_m"],sample_times_s=d["sample_times_s"])
 summaries={}
 for m in METHODS:
  mat=np.array([r["normalized_"+m] for r in rows]).reshape(len(dv),len(d2))
  k,j=np.unravel_index(mat.argmin(),mat.shape)
  # Distinguish a sampled discrete local minimum from any continuous/global convexity claim.
  minima=[]
  for i in range(len(dv)):
   for z in range(len(d2)):
    lo=mat[max(0,i-1):min(i+2,len(dv)),max(0,z-1):min(z+2,len(d2))]
    if mat[i,z]==lo.min():minima.append({"dv_km_s":float(dv[i]),"d2_m":float(d2[z]),"ratio":float(mat[i,z])})
  summaries[m]={"sampled_min_ratio":float(mat[k,j]),"sampled_min_d2_m":float(d2[j]),"sampled_min_dv_km_s":float(dv[k]),"sampled_max_ratio":float(mat.max()),"sampled_n_local_minima_including_boundary":len(minima),"sampled_minima":minima,"native_initial_loss_divisor":G["bases"][m],"normalized_value_at_true_fix_slice":float(mat[np.argmin(abs(dv-.4)),np.argmin(abs(d2-150))])}
 archived={}
 for m in METHODS:
  q=json.loads((D/f"archived_block_scan_{m}.json").read_text())
  assert len(q["trials"])==601 and q["forward_calls"]==601
  pp=np.array([r["parameters"] for r in q["trials"][1:]])
  assert np.unique(pp[:,0]).size==1 and len(np.unique(pp[:,1]))==25 and len(np.unique(pp[:,2]))==6 and len(np.unique(pp[:,3]))==4
  archived[m]={"original_inherited_d1_m":float(pp[0,0]),"archived_scan_points":601,"comparison_not_same_d1":True}
 report={"status":"PASS","no_gpu":True,"no_inversion":True,"forward_evaluations":122,"common_slice_points":len(rows),"all_same_cpu_forward":True,"parity_actual_original_forward":parity,"endpoint_loss_parity":endpoint,"native_initial_normalization":G["bases"],"max_vuot_certified_gap":max(r["VUOT_certified_gap"] for r in rows),"max_vuot_certified_residual":max(r["VUOT_certified_residual"] for r in rows),"original_vuot_inner_tol":G["vu"].tol,"sampled_landscapes":summaries,"archived_scan_audit":archived,"interpretation":"fixed two coordinates at known synthetic truth for local diagnostic only; original full joint inversion was untouched; sampled local minima not proof of convexity/generic basin","wall_seconds":time.perf_counter()-t0}
 (O/"layer_common_slice_audit.json").write_text(json.dumps(report,indent=2)+"\n")
 print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":main()
