"""R132 original observation pilot; frozen R74 common prepass; R131 losses, R129 GN.
GPU PDE, CPU objective/optimization. No cross-objective fallback. Not final end-to-end benchmark.
"""
import os,sys,json,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.optimize import minimize,linear_sum_assignment
from scipy.ndimage import gaussian_filter,gaussian_filter1d
HERE=Path(__file__).resolve().parent
OUT=Path(os.environ['R132_OUT']);OUT.mkdir(parents=True,exist_ok=True)
# Same gate source as the passed CUDA test. No fallback.
spec=importlib.util.spec_from_file_location('gate',os.environ['R132_GATE']);gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
from qvvw2.core import lift,jt_eta,frozen_objective_grad as qgrad,normalized_l2_objective_grad as l2
from exact_w2 import OT
from uot_warm import UOT
from awi_native import ReverseAWI
assert torch.cuda.is_available()
a=np.load(HERE/'circle_inputs.npz');d=a['observed_train'];dh=a['observed_held'];truth=a['truth'];p0=a['p0'];shape=truth.shape;n=truth.size;assert shape==(59,79) and d.shape==(5,14,66) and p0.size==n+2
# Frozen 5m -> independent 3.33m PDE interpolation (R68 param_refined.py).
z,x=np.indices((gate.nz,gate.nx));z=z.ravel()*2/3;x=x.ravel()*2/3;iz=np.minimum(np.floor(z).astype(int),shape[0]-2);ix=np.minimum(np.floor(x).astype(int),shape[1]-2);dz=z-iz;dx=x-ix;row=np.arange(gate.nz*gate.nx);ids=[iz*shape[1]+ix,iz*shape[1]+ix+1,(iz+1)*shape[1]+ix,(iz+1)*shape[1]+ix+1];weights=[(1-dz)*(1-dx),(1-dz)*dx,dz*(1-dx),dz*dx];P=sparse.coo_matrix((np.concatenate(weights),(np.tile(row,4),np.concatenate(ids))),shape=(row.size,n)).tocsr()
lo=np.r_[np.full(n,1.5),-1.,-1.];hi=np.r_[np.full(n,2.6),1.,1.]
train_shots=np.array([4,9,14,19,24]);hold_shots=np.array([7,21]);train_sz=train_shots*gate.fac+gate.a
# GPU batch state holds sensitivities on device across tangent/adjoint products.
class PDE:
 def __init__(self):self.gpus={};self.count={};self.seconds={};self.reset()
 def reset(self):self.count=dict(forward=0,adjoint=0,tangent=0,held_forward=0);self.seconds={k:0. for k in self.count}
 def activate(self,shots):
  key=tuple(shots);gate.sz=np.array(shots)*gate.fac+gate.a
  if key not in self.gpus:self.gpus[key]=gate.GPU()
  return self.gpus[key]
 def timed(self,k,fn):
  torch.cuda.synchronize();t=time.monotonic();out=fn();torch.cuda.synchronize();self.seconds[k]+=time.monotonic()-t;self.count[k]+=1;return out
 def predict(self,p,need=False,held=False):
  gpu=self.activate(hold_shots if held else train_shots);v=np.pad((P@p[:n]).reshape(gate.nz,gate.nx)*1000,gate.a,mode='edge');w,dw=gate.wave(p[-2:]);V,W=gpu.to(v),gpu.to(w)
  dd,s=self.timed('held_forward' if held else 'forward',lambda:gpu.forward(V,W,need));y=gate.sample(gate.host(dd));return y,(V,s,dw)
 def adj(self,cache,adj):
  V,s,dw=cache;gpu=self.activate(train_shots);rr=np.zeros((gate.nt,len(train_shots),len(gate.rz)));rr[gate.ts]=adj.transpose(2,0,1);R=gpu.to(rr);g,gw=self.timed('adjoint',lambda:gpu.adjoint(V,s,R));return np.r_[P.T@gate.fold(gate.host(g)).ravel(),gate.host(gw)@dw]
 def tangent(self,cache,h):
  V,s,dw=cache;gpu=self.activate(train_shots);dv=np.pad((P@h[:n]).reshape(gate.nz,gate.nx)*1000,gate.a,mode='edge');DV,DW=gpu.to(dv),gpu.to(dw@h[-2:]);dd=self.timed('tangent',lambda:gpu.tangent(V,s,DV,DW));return gate.sample(gate.host(dd))
 def illum(self,cache):
  # R131 illumination, same positive normalization; keep reduction on device.
  _,s,_=cache;ill=gate.host(torch.einsum('tsij,tsij->ij',s,s));v=P.T@(gate.fold(ill).ravel()/1000);return np.clip(v/max(np.median(v),1e-30),.2,5.)
 def units(self):return self.count['forward']+self.count['adjoint']+self.count['tangent']
pde=PDE()
def C(y):return gaussian_filter1d(y,1.5,axis=-1,mode='reflect')[...,::2]
def CT(z,sh):
 a=np.zeros(sh);a[...,::2]=z.reshape(a[...,::2].shape);return gaussian_filter1d(a,1.5,axis=-1,mode='reflect')
# R04_fast frozen graph assembly, same fixed lift and sparse solver.
def fast_setup(d,shape):
 rho,_=lift(d);n=d.size;ix=np.arange(n).reshape(shape);ia=[];ja=[];wa=[]
 for ax in range(len(shape)):
  a=[slice(None)]*len(shape);b=a.copy();a[ax]=slice(None,-1);b[ax]=slice(1,None);i=ix[tuple(a)].ravel();j=ix[tuple(b)].ravel();w=np.full(i.size,.2 if ax==0 else 1.);ia.extend([i,i+n]);ja.extend([j,j+n]);wa.extend([w,w])
 ia.append(np.arange(n));ja.append(np.arange(n,2*n));wa.append(np.full(n,.25));i=np.concatenate(ia);j=np.concatenate(ja);w=np.concatenate(wa)*.5*(rho[i]+rho[j]);diag=np.bincount(np.r_[i,j],weights=np.r_[w,w],minlength=2*n);k=np.arange(2*n);B=sparse.coo_matrix((np.r_[-w,-w,diag],(np.r_[i,j,k],np.r_[j,i,k])),shape=(2*n,2*n)).tocsr();return {'d':d,'rho_d':rho,'B':B,'eps':.15,'shape':shape,'solver':factorized(B[:-1,:-1].tocsc())}
ref=fast_setup(C(d).ravel(),C(d).shape)
amp=np.linalg.norm(d,axis=-1,keepdims=True);W=np.clip(np.median(amp)/np.maximum(amp,1e-15),.5,2.)*(1+.5*(np.arange(d.shape[-1])[None,None,:]>=np.argmax(np.abs(d),axis=-1,keepdims=True)+3))
# R125 common data-derived edge weighting, not truth-derived.
ids=np.arange(n).reshape(shape);i=np.r_[ids[:,:-1].ravel(),ids[:-1,:].ravel()];j=np.r_[ids[:,1:].ravel(),ids[1:,:].ravel()];m=i.size;D=sparse.coo_matrix((np.r_[-2*np.ones(m),2*np.ones(m)],(np.r_[np.arange(m),np.arange(m)],np.r_[i,j])),shape=(m,n)).tocsr();eps=.002;lam=.04

def edge(p):
 dp=D@p[:n];return np.sqrt(np.bincount(i,weights=dp**2,minlength=n)+eps**2),dp
edge0,_=edge(p0);ew=np.maximum(.025,1/(1+(np.maximum(edge0**2-eps**2,0)/.05**2)))
def reg(p,mat=False):
 w,dp=edge(p);k=lam*ew[i]/(n*w[i]);rv=lam*np.mean(ew*(w-eps));g=np.r_[D.T@(k*dp),0.,0.];R=sparse.block_diag((D.T@sparse.diags(k)@D,sparse.csr_matrix((2,2))),format='csr') if mat else None;return rv,g,R

def nl(y,weighted=False):
 if weighted:
  f,g=l2((W*y).ravel(),(W*d).ravel());return f,W*g.reshape(y.shape)
 f,g=l2(y.ravel(),d.ravel());return f,g.reshape(y.shape)
class GSOT:
 def __init__(self,d,y):
  self.d=d/np.sqrt(np.mean(d*d));v=y/np.sqrt(np.mean(y*y));self.A=max(np.max(np.abs(v-self.d)),1e-8);t=np.arange(d.shape[-1])*float(np.diff(gate.ts)[0]*gate.dt)/.05;self.tc=(t[:,None]-t[None,:])**2
 def __call__(self,y):
  sy=np.sqrt(np.mean(y*y));v=y/sy;nt=v.shape[-1];vv=v.reshape(-1,nt);zz=self.d.reshape(-1,nt);g=np.zeros_like(vv);f=0.
  for k in range(len(vv)):
   delta=(vv[k,:,None]-zz[k,None,:])/self.A;cost=self.tc+delta**2;i,j=linear_sum_assignment(cost);f+=cost[i,j].sum();g[k,i]=delta[i,j]/self.A
  g=g.reshape(y.shape);return .5*f/y.size,(g-v*np.mean(v*g))/(y.size*sy)
def q(y):
 f,g=qgrad(C(y).ravel(),ref);return f,CT(g,y.shape)
def lj(z,h):
 rho,(a,Z,s2,w)=lift(z);da=(z*h+.15**2*np.mean(z*h))/a;return np.r_[da+h,da-h]/(2*Z)-rho*da.sum()/Z

def qm(z,h):
 b=lj(z,h);b-=b.mean();eta=np.r_[ref['solver'](b[:-1]),0.];eta-=eta.mean();return jt_eta(z,eta)
def am(y,h):
 u=(W*y).ravel();ny=np.linalg.norm(u);u/=ny;a=(W*h).ravel();a-=u*(u@a);return W*(a.reshape(y.shape)/ny**2)

def metrics(p):
 m=p[:n].reshape(shape);mask=truth>2.2;pred=m>2.2;y,_=pde.predict(p);yh,_=pde.predict(p,held=True);return dict(rmse=float(1000*np.sqrt(np.mean((m-truth)**2))),iou=float(np.sum(mask&pred)/np.sum(mask|pred)),contrast=float(1000*(m[mask].mean()-m[~mask].mean())),train=float(l2(y.ravel(),d.ravel())[0]),held=float(l2(yh.ravel(),dh.ravel())[0]),freq=float(25+3*p[-2]),delay_ms=float(4*p[-1]))

class Budget(Exception):pass

def run(method,cap):
 pde.reset();t0=time.monotonic();hist=[];p=p0.copy();loss_seconds=0.;loss_calls=0;accepted=0
 y0,cache=pde.predict(p,True);illum=pde.illum(cache);a0=nl(y0,True)[0];qs=q(y0)[0];qscale=a0/qs;dt=float(np.diff(gate.ts)[0]*gate.dt)
 if method in ('nl2',):obj=nl
 elif method in ('weighted_nl2','nl2_gn'):obj=lambda y:nl(y,True)
 elif method.startswith('exact'):obj=OT(d,'w2_exp' if method.endswith('exp') else 'w2_square',dt)
 elif method.startswith('entropic'):obj=OT(d,'sink_exp_0.03' if method.endswith('exp') else 'sink_square_0.03',dt)
 elif method=='gsot':obj=GSOT(d,y0)
 elif method=='vuot':obj=UOT(d,'vuot_fixed_1.0',dt)
 elif method=='awi':obj=ReverseAWI(d)
 elif method in ('q_gn','mix_wave_gn'):
  def obj(y):
   f,a=nl(y,True);g,b=q(y);return .75*f+.25*qscale*g,.75*a+.25*qscale*b
 else:raise ValueError(method)
 gn=method.endswith('_gn');f0=obj(y0)[0];scale=1. if gn else a0/max(f0,1e-30)
 def loss(y):
  nonlocal loss_seconds,loss_calls
  t=time.monotonic();f,a=obj(y);loss_seconds+=time.monotonic()-t;loss_calls+=1;return scale*f,scale*a
 def val(p):
  if pde.units()+1>cap:raise Budget
  y,_=pde.predict(p);return loss(y)[0]+reg(p)[0]
 def vg(p):
  if pde.units()+2>cap:raise Budget
  y,c=pde.predict(p,True);f,a=loss(y);r,g,_=reg(p);return f+r,pde.adj(c,a)+g
 f,a=loss(y0);rv,rg,R=reg(p,gn);f+=rv;g=pde.adj(cache,a)+rg;initial_obj=float(f);accepted_state=[p.copy(),float(f)];status='budget';curv=None
 def save(p,f,extra):
  nonlocal accepted
  accepted+=1;accepted_state[:]=[p.copy(),float(f)];hist.append(dict(step=accepted,units=pde.units(),objective=float(f),**extra));np.savez_compressed(OUT/(method+'_accepted.npz'),p=p);(OUT/(method+'_history.json')).write_text(json.dumps(hist,indent=2));print('R132_BATCH_STEP',method,hist[-1],flush=True)
 if gn:
  try:
   while pde.units()+10<=cap:
    y=y0 if accepted==0 else None
    if accepted>0:
     # Avoid an uncounted stale cache: recompute both prediction and gradient together.
     y,cache=pde.predict(p,True);f,a=loss(y);rv,rg,R=reg(p,True);f+=rv;g=pde.adj(cache,a)+rg
    def H(h,wave=False):
     j=pde.tangent(cache,h)
     if wave or method!='q_gn':v=am(y,j)
     else:v=.75*am(y,j)+.25*qscale*CT(qm(C(y).ravel(),C(j).ravel()),y.shape)
     return pde.adj(cache,v)+R@h
    if curv is None:
     h=np.random.default_rng(9124).normal(size=p.size);h/=np.linalg.norm(h);curv=max(float(h@H(h,True)),1e-9)
    dd=np.r_[np.full(n,.00005*curv),np.full(2,.0000005*curv)];M=factorized((R+sparse.diags(np.full(p.size,.001*curv)+dd)).tocsc());A=lambda h:H(h)+dd*h
    b=-g;delta=np.zeros_like(b);r=b.copy();w=M(r);direction=w.copy();rho=r@w;bnorm=np.linalg.norm(b);kmax=min(19,(cap-pde.units()-7)//2)
    if bnorm<1e-15 or kmax<1:break
    for k in range(1,kmax+1):
     Ad=A(direction);den=direction@Ad;assert den>0 and rho>0;al=rho/den;delta+=al*direction;r-=al*Ad
     if np.linalg.norm(r)/bnorm<.02:break
     w=M(r);rh=r@w;direction=w+(rh/rho)*direction;rho=rh
    rr=float(np.linalg.norm(b-A(delta))/bnorm);delta*=min(1.,.15/max(np.max(np.abs(delta[:n])),1e-30),.2/max(np.max(np.abs(delta[-2:])),1e-30));ok=False
    for al in (1.,.5,.25,.125,.0625):
     pp=np.clip(p+al*delta,lo,hi);fn=val(pp);slope=g@(pp-p)
     if slope<0 and fn<f+1e-4*slope:p=pp;save(p,fn,dict(alpha=al,pcg_iterations=k,relres=rr));ok=True;break
    if not ok:status='line_search_failed';break
    del cache
  except Budget:pass
 elif method not in ('gsot','awi'):
  del cache;cached=[p.copy(),f,g.copy()]
  def fn(x):
   if not np.array_equal(x,cached[0]):ff,gg=vg(x);cached[:]=[x.copy(),ff,gg.copy()]
   return cached[1]/initial_obj,cached[2]/initial_obj
  def cb(x):
   assert np.array_equal(x,cached[0]);save(x,cached[1],{})
  try:
   res=minimize(fn,p,jac=True,method='L-BFGS-B',bounds=list(zip(lo,hi)),callback=cb,options=dict(maxfun=cap//2+1,maxiter=cap//2+1,ftol=1e-12,gtol=1e-8,maxls=20));status=str(res.message)
  except Budget:pass
 else:
  del cache;pairs=[]
  def S(x):return gaussian_filter(x.reshape(shape),2.,mode='reflect').ravel()
  def H0(x):return np.r_[S(S(x[:n])/illum) if method=='gsot' else x[:n]/illum,x[-2:]]
  try:
   while pde.units()+3<=cap:
    pg=g.copy();pg[(p<=lo)&(g>0)|(p>=hi)&(g<0)]=0
    if np.linalg.norm(pg,np.inf)/max(initial_obj,1e-30)<1e-8:status='projected_gradient';break
    q0=pg.copy();alphas=[]
    for s,b,rho in pairs[::-1]:al=rho*(s@q0);alphas.append(al);q0-=al*b
    h=H0(q0)
    if pairs:
     s,b,rho=pairs[-1];h*=max(1e-12,(s@b)/max(b@H0(b),1e-30))
    for (s,b,rho),al in zip(pairs,alphas[::-1]):h+=s*(al-rho*(b@h))
    direction=-h;direction[(p<=lo)&(direction<0)|(p>=hi)&(direction>0)]=0
    if direction@pg>=0:direction=-H0(pg);pairs=[]
    direction*=min(1e12,.10/max(np.max(np.abs(direction[:n])),1e-30),.2/max(np.max(np.abs(direction[-2:])),1e-30));ok=False
    for al in (1.,.5,.25,.125,.0625,.03125,.015625,.0078125):
     if pde.units()+3>cap:raise Budget
     pp=np.clip(p+al*direction,lo,hi);s=pp-p;slope=g@s
     if slope>=0:continue
     fn=val(pp)
     if fn<=f+1e-4*slope:
      fn,gnext=vg(pp);b=gnext-g;sy=s@b
      if method=='gsot' and sy>1e-10*np.linalg.norm(s)*np.linalg.norm(b):pairs=(pairs+[(s,b,1/sy)])[-7:]
      p,f,g=pp,fn,gnext;save(p,f,dict(alpha=al));ok=True;break
    if not ok:status='line_search_failed';break
  except Budget:pass
 p,final_obj=accepted_state;opt_count=pde.count.copy();opt_sec=pde.seconds.copy();local_seconds=time.monotonic()-t0;m=metrics(p);m.update(method=method,initial_rmse=float(1000*np.sqrt(np.mean((p0[:n].reshape(shape)-truth)**2))),initial_obj=initial_obj,final_obj=final_obj,objective_scale=scale,accepted=accepted,cap=cap,local_units=sum(opt_count[k] for k in ('forward','adjoint','tangent')),optimization_counts=opt_count,pde_seconds=opt_sec,loss_calls=loss_calls,loss_seconds=loss_seconds,local_seconds=local_seconds,status=status,common_prepass_historical_calls=190,common_prepass_reported_units=380,prepass_calibration_not_fully_counted=True)
 np.savez_compressed(OUT/(method+'.npz'),p=p,model=p[:n].reshape(shape),initial=p0[:n].reshape(shape),truth=truth);(OUT/(method+'.json')).write_text(json.dumps(m,indent=2));print('R132_BATCH_DONE',json.dumps(m),flush=True);return m

def audit():
 pde.reset();rng=np.random.default_rng(132);h=rng.normal(size=p0.size);h/=np.linalg.norm(h);y,c=pde.predict(p0,True);j=pde.tangent(c,h);z=rng.normal(size=y.shape);v=pde.adj(c,z);e=1e-5;plus=pde.predict(p0+e*h)[0];minus=pde.predict(p0-e*h)[0];fd=(plus-minus)/(2*e);checks=dict(parameter_tangent_fd=float(np.linalg.norm(fd-j)/np.linalg.norm(j)),parameter_adjoint_dot=float(abs(np.sum(j*z)-h@v)/max(abs(np.sum(j*z)),abs(h@v),1e-30)),input_sha256=hashlib.sha256((HERE/'circle_inputs.npz').read_bytes()).hexdigest(),initial_rmse=float(1000*np.sqrt(np.mean((p0[:n].reshape(shape)-truth)**2))))
 (OUT/'actual_input_checks.json').write_text(json.dumps(checks,indent=2));print('R132_ACTUAL_INPUT_CHECK',checks,flush=True);assert max(checks['parameter_tangent_fd'],checks['parameter_adjoint_dot'])<1e-5
if __name__=='__main__':
 audit();methods=os.getenv('R132_METHODS','nl2,exact,entropic,gsot,vuot,awi,q_gn,nl2_gn,exact_exp,entropic_exp,mix_wave_gn').split(',');cap=int(os.getenv('R132_CAP','32'));results=[];errors={}
 for method in methods:
  try:results.append(run(method,cap))
  except Exception as ex:
   import traceback;errors[method]=str(ex);traceback.print_exc();torch.cuda.empty_cache()
  (OUT/'batch_summary.json').write_text(json.dumps(dict(results=results,errors=errors),indent=2))
 assert not errors,errors
