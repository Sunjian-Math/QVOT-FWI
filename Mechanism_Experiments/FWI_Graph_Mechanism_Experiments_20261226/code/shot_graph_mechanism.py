"""Actual R231 multi-shot graph mechanism. Positive-weight every solve; no re-inversion.
The only varied quantity is a predeclared multiplier of one complete family of graph edges.
"""
from pathlib import Path
import os,time,csv,json,hashlib
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized
from qvvw2.core import lift,jt_eta,frozen_objective_grad
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/"data/circle_R231_native300_waveforms.npz"
OUT=ROOT/"results"
FAMILIES=("source","receiver","time","cross_sign")
PREDICTIONS=("NL2","GSOT","VUOT","QVOT")
EPS=.6;ORIGINAL=(.2,1.,8.,.25)
LAM=np.array([1.,.1,.01,.001,.0001,.00001,.000001])
RES_TOL=2e-6
def write_csv(path,rows):
 with path.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def laplacian(i,j,w,n):
 diag=np.bincount(np.r_[i,j],weights=np.r_[w,w],minlength=n)
 k=np.arange(n)
 return sp.coo_matrix((np.r_[-w,-w,diag],(np.r_[i,j,k],np.r_[j,i,k])),shape=(n,n)).tocsr()
def native_edges(shape,rho):
 n=int(np.prod(shape));nodes=np.arange(n).reshape(shape)
 I=[];J=[];weights=[];family=[]
 for axis,weight in enumerate(ORIGINAL[:3]):
  a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
  u=nodes[tuple(a)].ravel();v=nodes[tuple(b)].ravel()
  I.extend((u,u+n));J.extend((v,v+n));weights.extend([np.full(u.size,weight)]*2);family.extend([np.full(u.size,axis)]*2)
 I.append(np.arange(n));J.append(np.arange(n,2*n));weights.append(np.full(n,ORIGINAL[3]));family.append(np.full(n,3))
 i,j,w,g=np.concatenate(I),np.concatenate(J),np.concatenate(weights),np.concatenate(family)
 return i,j,w*.5*(rho[i]+rho[j]),g
def projected_potential(B,b,solve):
 phi=np.r_[solve(b[:-1]),0.];phi-=phi.mean()
 return phi
def main():
 start=time.perf_counter()
 with np.load(DATA,allow_pickle=False) as a:
  d=a["observation"].copy();Y={m:a["prediction_"+m].copy() for m in PREDICTIONS}
 assert all(y.shape==(5,14,66) for y in Y.values()) and d.shape==(5,14,66)
 n=d.size;flat=d.ravel();rho_d,_=lift(flat,EPS)
 dr={m:lift(y.ravel(),EPS)[0]-rho_d for m,y in Y.items()}
 b={m:delta-delta.mean() for m,delta in dr.items()}
 i,j,w,fam=native_edges(d.shape,rho_d)
 assert np.min(w)>0
 baseB=laplacian(i,j,w,2*n); assert np.max(np.abs(np.asarray(baseB.sum(axis=1))))<1e-12
 coarse={};components=[]
 for k,name in enumerate(FAMILIES):
  keep=(fam!=k)
  topology=sp.csr_matrix((np.ones(2*int(keep.sum())),(np.r_[i[keep],j[keep]],np.r_[j[keep],i[keep]])),shape=(2*n,2*n))
  ncomp,label=connected_components(topology,directed=False,return_labels=True)
  assert ncomp==(d.shape[k] if k<3 else 2),(name,ncomp)
  cross=(fam==k)
  assert np.all(label[i[cross]]!=label[j[cross]])
  C=laplacian(label[i[cross]],label[j[cross]],w[cross],ncomp)
  assert connected_components(C,directed=False,return_labels=False)==1
  cs=factorized(C[:-1,:-1].tocsc())
  for m in PREDICTIONS:
   q=np.bincount(label,weights=b[m],minlength=ncomp)
   q=q-q.mean()
   pot=projected_potential(C,q,cs)
   beta=.5*float(q@pot)
   assert beta>0, (m,name,beta) # if zero, use finite-limit diagnostic instead
   coarse[m,k]=beta
   # Report actual components; label acquisition coordinate(s) explicitly.
   for component in range(ncomp):
    indices=np.nonzero(label[:n]==component)[0]
    if indices.size and k<3:
     coords=np.unravel_index(indices,d.shape)[k];assert np.unique(coords).size==1
     ident=int(coords[0])
    else:ident=("+" if (label[:n]==component).any() else "-")
    components.append(dict(prediction_archive=m,edge_family=name,component=component,coordinate_index=ident,component_node_count=int(sum(label==component)),imbalance=float(q[component]),coarse_potential=float(pot[component]),beta=beta))
 assert len(components)==4*sum((5,14,66,2))
 rows=[];vis={};derivatives=[];base_values={};base_energy={};base_checks={}
 def evaluate(family,lam,extra=False):
  weights=w.copy()
  if family>=0:weights[fam==family]*=lam
  B=baseB if family<0 else laplacian(i,j,weights,2*n)
  solver=factorized(B[:-1,:-1].tocsc())
  out={}
  for m in PREDICTIONS:
   vec=projected_potential(B,b[m],solver)
   val=.5*float(dr[m]@vec)
   err=float(np.linalg.norm(B@vec-b[m])/max(np.linalg.norm(b[m]),1e-30))
   energy=np.bincount(fam,weights=weights*(vec[i]-vec[j])**2,minlength=4)
   energy_err=float(abs(energy.sum()-2*val)/max(abs(2*val),1e-30))
   g=jt_eta(Y[m].ravel(),vec,EPS).reshape(d.shape)
   scale_null=abs(float(g.ravel()@Y[m].ravel()))/max(np.linalg.norm(g)*np.linalg.norm(Y[m]),1e-30)
   assert val>0 and err<RES_TOL and energy_err<RES_TOL and scale_null<1e-10,(family,lam,m,err,energy_err,scale_null)
   if family<0:
    # The original code path is directly executed on the exact same setup.
    nv,ng=frozen_objective_grad(Y[m].ravel(),dict(d=flat,rho_d=rho_d,B=B,eps=EPS,shape=d.shape,solver=solver))
    assert np.isclose(nv,val,rtol=1e-10,atol=1e-13) and np.allclose(ng.reshape(d.shape),g,rtol=1e-9,atol=1e-12)
    base_values[m]=val;base_energy[m]=energy;base_checks[m]=(err,energy_err,scale_null,float(np.linalg.norm(g)))
   if not extra and family>=0:
    be=coarse[m,family]
    rr=dict(prediction_archive=m,edge_family=FAMILIES[family],weight_multiplier=float(lam),native_J=base_values[m],J=val,lambda_times_J=lam*val,coarse_beta=be,relative_asymptotic_error=abs(lam*val-be)/be,lambda_J_over_beta=lam*val/be,laplacian_relative_residual=err,energy_identity_relative_error=energy_err,gradient_scale_null_relative=scale_null,gradient_norm=float(np.linalg.norm(g)))
    rr.update({"energy_"+FAMILIES[k]:float(energy[k]) for k in range(4)})
    rows.append(rr)
   if not extra and m=="QVOT" and (family<0 or abs(lam-.01)<1e-14):
    label="native" if family<0 else FAMILIES[family]+"_weak001"
    vis["phi_plus_"+label]=vec[:n].reshape(d.shape);vis["phi_minus_"+label]=vec[n:].reshape(d.shape);vis["adjoint_"+label]=g.copy()
    # Data-space gradient finite differences, fixing the observation factorization.
    if family in (-1,0):
     rng=np.random.default_rng(20261226)
     random=rng.normal(size=d.shape);local=np.zeros_like(d);local[d.shape[0]//2]=Y[m][d.shape[0]//2]
     for dname,hh in (("full_random",random),("middle_shot_gain",local)):
      h=(hh/np.linalg.norm(hh)*np.linalg.norm(Y[m])).ravel()
      ad=float(g.ravel()@h)
      for step in (1e-3,1e-4,1e-5,1e-6):
       plus=frozen_objective_grad(Y[m].ravel()+step*h,dict(d=flat,rho_d=rho_d,B=B,eps=EPS,shape=d.shape,solver=solver))[0]
       minus=frozen_objective_grad(Y[m].ravel()-step*h,dict(d=flat,rho_d=rho_d,B=B,eps=EPS,shape=d.shape,solver=solver))[0]
       fd=(plus-minus)/(2*step)
       relative=abs(fd-ad)/max(abs(fd),abs(ad),abs(val)*1e-8,1e-30)
       derivatives.append(dict(config=label,direction=dname,step=step,adjoint=ad,finite_difference=float(fd),relative_error=float(relative)))
     for dname in ("full_random","middle_shot_gain"):
      assert min(r["relative_error"] for r in derivatives if r["config"]==label and r["direction"]==dname)<1e-5
   out[m]=(val,g,energy)
  return {m:(r[0],r[2]) for m,r in out.items()}
 evaluate(-1,1.)
 # One family at a time, all four archived predictions per same matrix/factorization.
 for k,name in enumerate(FAMILIES):
  for lam in LAM:
   if lam==1:
    for m in PREDICTIONS:
     val=base_values[m];be=coarse[m,k];energy=base_energy[m]
     # Reuse the exact native sample, no duplicate factorization. All native residual checks are already done.
     rr=dict(prediction_archive=m,edge_family=name,weight_multiplier=1.,native_J=val,J=val,lambda_times_J=val,coarse_beta=be,relative_asymptotic_error=abs(val-be)/be,lambda_J_over_beta=val/be,laplacian_relative_residual=base_checks[m][0],energy_identity_relative_error=base_checks[m][1],gradient_scale_null_relative=base_checks[m][2],gradient_norm=base_checks[m][3])
     rr.update({"energy_"+FAMILIES[l]:float(energy[l]) for l in range(4)})
     rows.append(rr)
   else:evaluate(k,float(lam))
  # Independently finite-difference log-conductance scale against exact energy formula at native scale.
  h=1e-3;plus=evaluate(k,float(np.exp(h)),extra=True);minus=evaluate(k,float(np.exp(-h)),extra=True)
  for m in PREDICTIONS:
   fd=(plus[m][0]-minus[m][0])/(2*h);exact=-.5*base_energy[m][k]
   err=abs(fd-exact)/max(abs(fd),abs(exact),1e-30)
   assert err<2e-5,(m,name,err)
   derivatives.append(dict(config="native_log_"+name,direction=m,step=h,adjoint=float(exact),finite_difference=float(fd),relative_error=float(err)))
  print("DONE",name,"seconds elapsed",round(time.perf_counter()-start,2),flush=True)
 assert len(rows)==4*4*len(LAM) and len(derivatives)==32
 assert all(r["J"]>=r["coarse_beta"]/r["weight_multiplier"]*(1-1e-6) for r in rows)
 for m in PREDICTIONS:
  for name in FAMILIES:
   rr=sorted((r for r in rows if r["prediction_archive"]==m and r["edge_family"]==name),key=lambda r:r["weight_multiplier"],reverse=True)
   assert all(rr[k+1]["J"]>=rr[k]["J"]*(1-1e-8) for k in range(len(rr)-1))
 write_csv(OUT/"graph_direction_sweep.csv",rows);write_csv(OUT/"component_imbalance.csv",components);write_csv(OUT/"finite_difference_audit.csv",derivatives)
 np.savez_compressed(OUT/"potential_adjoint_native_and_weakening.npz",**vis)
 rec={"status":"PASS","native_graph_eps":EPS,"native_graph_weights":dict(zip(FAMILIES,ORIGINAL)),"shape":list(d.shape),"node_count":2*n,"edge_count":int(len(w)),"edge_count_by_family":dict(zip(FAMILIES,map(int,np.bincount(fam)))),"prediction_archives":list(PREDICTIONS),"samples":len(rows),"predeclared_lambda_grid":LAM.tolist(),"lambda_min":LAM[-1],"max_laplacian_residual":max(r["laplacian_relative_residual"] for r in rows if r["laplacian_relative_residual"] is not None),"max_energy_identity_rel":max(r["energy_identity_relative_error"] for r in rows if r["energy_identity_relative_error"] is not None),"log_weight_fd_max_relative_error":max(r["relative_error"] for r in derivatives if r["config"].startswith("native_log_")),"asymptotic_terminal":{m:{name:next(r["relative_asymptotic_error"] for r in rows if r["prediction_archive"]==m and r["edge_family"]==name and r["weight_multiplier"]==LAM[-1]) for name in FAMILIES} for m in PREDICTIONS},"native_frozen_parity":"PASS","zero_edges_only_for_component_topology_not_loss":"true","no_gpu":True,"no_inversion":True,"runtime_cpu_s":time.perf_counter()-start,"input_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest()}
 (OUT/"graph_mechanism_audit.json").write_text(json.dumps(rec,indent=2)+"\n")
 print(json.dumps(rec,indent=2),flush=True)
if __name__=="__main__":main()
