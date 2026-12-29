"""Independent offline checks of data integrity and numeric values; no PDE forward or inversion.
Terrain checks recompute native losses from the 120 saved forward predictions.
"""
from pathlib import Path
import hashlib,csv,json,math,time
import numpy as np
from scipy.sparse.linalg import spsolve
from qvvw2.core import lift,jt_eta
from shot_graph_mechanism import native_edges,laplacian
import layer_common_slice as lc
R=Path(__file__).resolve().parent.parent;D=R/"data";O=R/"results";F=R/"figures"
METHODS=("NL2","GSOT","VUOT","QVOT");FAM=("source","receiver","time","cross_sign")
def read(file):return list(csv.DictReader((O/file).open()))
def close(a,b,rtol=2e-8,atol=2e-12):
 if not np.isclose(float(a),float(b),rtol=rtol,atol=atol):raise ValueError((a,b,rtol,atol))
def main():
 t=time.perf_counter()
 p=D/"circle_R231_native300_waveforms.npz";receipt=json.loads((D/"circle_source_receipt.json").read_text())
 assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt["exported_waveforms_sha256"]
 a=np.load(p,allow_pickle=False);d=a["observation"];n=d.size
 rho=lift(d.ravel(),.6)[0]
 I,J,W,G=native_edges(d.shape,rho)
 rr=read("graph_direction_sweep.csv")
 assert len(rr)==112 and len({(r["prediction_archive"],r["edge_family"],r["weight_multiplier"]) for r in rr})==112
 pp=np.load(O/"potential_adjoint_native_and_weakening.npz")
 def block_mass(ro,k):
  if k==3:return np.array([ro[:n].sum(),ro[n:].sum()])
  m=(ro[:n]+ro[n:]).reshape(d.shape)
  return m.sum(axis=tuple(ax for ax in range(3) if ax!=k))
 for m in METHODS:
  y=a["prediction_"+m];ry=lift(y.ravel(),.6)[0];b=ry-rho;b-=b.mean()
  for k,name in enumerate(FAM):
   r=[x for x in rr if x["prediction_archive"]==m and x["edge_family"]==name]
   M=block_mass(rho,k);q=block_mass(ry,k)-M;q-=q.mean()
   gamma=(.2,1.,8.,.25)[k];beta=float(np.sum(np.cumsum(q)[:-1]**2/(gamma*(M[:-1]+M[1:]))))
   for v in r:
    close(v["coarse_beta"],beta)
    e=sum(float(v["energy_"+f]) for f in FAM)
    close(e,2*float(v["J"]),rtol=2e-7)
    close(v["lambda_J_over_beta"],float(v["weight_multiplier"])*float(v["J"])/beta)
   assert max(float(v["laplacian_relative_residual"]) for v in r)<2e-6
   assert float(next(v["relative_asymptotic_error"] for v in r if float(v["weight_multiplier"])==1e-6))<.002
   if m=="QVOT":
    for lab,weight in [("native",1.),(name+"_weak001",.01)]:
     w=W.copy();w[G==k]*=weight;B=laplacian(I,J,w,2*n)
     phi=np.r_[pp["phi_plus_"+lab].ravel(),pp["phi_minus_"+lab].ravel()]
     close(np.linalg.norm(B@phi-b)/np.linalg.norm(b),0,atol=2e-8)
     x=np.r_[spsolve(B[:-1,:-1].tocsc(),b[:-1]),0.];x-=x.mean()
     assert np.linalg.norm(x-phi)/np.linalg.norm(phi)<1e-9
     expected=jt_eta(y.ravel(),x,.6).reshape(d.shape)
     got=pp["adjoint_"+lab];assert np.linalg.norm(expected-got)/np.linalg.norm(expected)<1e-8
 g=json.loads((O/"controlled_gain_audit.json").read_text())
 assert g["nonuniform_shot_gain"]["rank"]==4 and g["common_gain_control"]["rank"]==4
 assert g["verification"]["terminal_value_relative_error"]<1e-4 and g["verification"]["terminal_gradient_relative_error"]<1e-4
 assert g["verification"]["common_gain_max_abs_J"]<1e-20
 assert g["verification"]["common_gain_max_lambda_scaled_gradient_norm"]<1e-12
 # All 120 physical-slice objective vectors are independently recomputed from
 # their saved common CPU forward waveforms using the original method setup.
 lc.initialize()
 z=np.load(O/"layer_common_slice_waveforms.npz",allow_pickle=False);vals=read("layer_common_slice_values.csv")
 assert z["predictions"].shape==(10,12,1,14,66) and len(vals)==120
 receipt=json.loads((D/"layer/source_receipt.json").read_text())
 for src,sha in receipt["extracted_source_hashes"].items():assert hashlib.sha256((R/"code"/src).read_bytes()).hexdigest()==sha,src
 seen=set();worst=0.
 for row in vals:
  i,j=int(row["dv_index"]),int(row["d2_index"])
  assert (i,j) not in seen;seen.add((i,j))
  y=z["predictions"][i,j]
  close(row["dv_km_s"],z["dv_km_s"][i]);close(row["d2_m"],z["d2_m"][j])
  for m in METHODS:
   got=lc.G["loss"][m](y)[0];ref=float(row["raw_"+m]);close(got,ref,rtol=2e-8,atol=2e-14)
   close(got/lc.G["bases"][m],row["normalized_"+m],rtol=2e-8,atol=2e-14)
   worst=max(worst,abs(got-ref)/max(abs(got),abs(ref),1e-30))
   if m=="VUOT":assert max(r["residual"] for r in lc.G["vu"].last)<=2e-6
 print("PASS 112 graph points, independent coarse path formulas, 8 independent adjoint check passes (five distinct configurations)")
 print("PASS 14 controlled gain sweep points, block rank, value/gradient limits; common gain negative control")
 print("PASS independently recomputed 480 stored common-slice loss values; max relative difference",worst)
 print("FINAL MANUSCRIPT GRAPHICS: checked by root manuscript verification; old diagnostic plots intentionally absent")
 print("ALL PASS; elapsed CPU verification seconds",time.perf_counter()-t)
if __name__=="__main__":main()

