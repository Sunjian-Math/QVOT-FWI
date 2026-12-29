import os,sys,time,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity
BASE=Path(sys.argv[1]); OUT=Path(__file__).resolve().parent; PKG=BASE/'work41/r19/package';sys.path[:0]=[str(PKG),str(PKG/'synthetic')]
from r08 import Grid,smooth
from r07 import StopStage
from r04_fast import fast_setup
from qvvw2.core import frozen_objective_grad as qgrad,normalized_l2_objective_grad as l2
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':11})
g=Grid(1,(4,9,14,19,24),tuple(range(2,29,2))); data=np.load(BASE/'R50_final_experiments/results/circle_1.7/Q/arrays.npz');truth=data['truth'];mask=truth>2.2;p0=np.r_[g.expand(np.r_[data['cp'],0.,0.]).ravel(),0.,0.];d=data['observed_train'];dc=smooth(d)[...,::2];ref=fast_setup(dc.ravel(),dc.shape)
def iso(p,eps):
 m=p[:-2].reshape(g.nz,g.nx); dx=np.zeros_like(m);dz=np.zeros_like(m);dx[:,:-1]=np.diff(m,axis=1);dz[:-1,:]=np.diff(m,axis=0);w=np.sqrt(dx*dx+dz*dz+eps**2);delta=float(os.getenv('LOG_DELTA','0')); coeff=1/(1+(w-eps)/delta) if delta else 1.; a=coeff*dx/w/m.size;b=coeff*dz/w/m.size;grad=np.zeros_like(m);grad[:,:-1]-=a[:,:-1];grad[:,1:]+=a[:,:-1];grad[:-1]-=b[:-1];grad[1:]+=b[:-1];return np.mean(delta*np.log1p((w-eps)/delta) if delta else w-eps),np.r_[grad.ravel(),0.,0.]
def filt(p,s):
 return np.r_[gaussian_filter(p[:-2].reshape(g.nz,g.nx),s,mode='reflect').ravel(),p[-2:]] if s else p.copy()
def metrics(p):
 m=g.expand(p);yp=g.predict(p)[0];yh=g.predict(p,(7,21))[0];pred=m>2.2
 return dict(rmse=1000*np.sqrt(np.mean((m-truth)**2)),ssim=structural_similarity(truth,m,data_range=1.1),contrast=1000*(m[mask].mean()-m[~mask].mean()),iou=np.sum(mask&pred)/max(1,np.sum(mask|pred)),train=l2(yp.ravel(),d.ravel())[0],held=l2(yh.ravel(),data['observed_held'].ravel())[0],freq=25+3*p[-2],delay_ms=4*p[-1])
def plot(name,p):
 old=np.load(OUT/'R67_reference.npz')['model_96'];models=[truth,data['model'],old,g.expand(p),1000*(g.expand(p)-truth)];fig,ax=plt.subplots(1,5,figsize=(13.2,3.0),layout='constrained'); titles=['(a) Truth','(b) R55','(c) R67','(d) '+name,'(e) Error (d−a)'];
 for i,(a,m,t) in enumerate(zip(ax,models,titles)):
  im=a.imshow(m*1000 if i<4 else m,cmap='turbo' if i<4 else 'RdBu_r',vmin=1500 if i<4 else -400,vmax=2600 if i<4 else 400,extent=[0,390,290,0],interpolation='nearest');a.set_title(t);a.set_xlabel('x (m)');a.set_yticks([0,100,200,290]);a.set_ylabel('z (m)' if i==0 else '')
  if i==3:fig.colorbar(im,ax=ax[:4],shrink=.75,label='m/s')
  if i==4:fig.colorbar(im,ax=a,shrink=.75,label='m/s')
 fig.savefig(OUT/(name+'.png'),dpi=140);plt.close(fig)
def run(name,s,lam,eps,mix,cap):
 t=time.time(); start=np.load(OUT/(os.getenv("START_FROM")+".npz"))["p"] if os.getenv("START_FROM") else p0.copy(); calls=0;best=[np.inf,start.copy()];scale=None;hist=[];qp=None;ap=None
 def fun(x):
  nonlocal calls,scale,qp,ap
  if calls>=cap:raise StopStage
  p=filt(x,s); y,v,ss,dw=g.predict(p,need=True);a,da=l2(y.ravel(),d.ravel());res=da.reshape(y.shape);q=0.
  if mix:
   yc=smooth(y)[...,::2];q,dq=qgrad(yc.ravel(),ref);adj=np.zeros_like(y);adj[...,::2]=dq.reshape(yc.shape);adj=smooth(adj)
   if qp is None:qp=max(q,1e-14);ap=max(a,1e-14)
   res=(1-mix)*res+mix*(ap/qp)*adj;a2=(1-mix)*a+mix*(ap/qp)*q
  else:a2=a
  r,dr=iso(p,eps);f=a2+lam*r;grad=filt(g.grad(p,v,ss,dw,res)+lam*dr,s);calls+=1
  if scale is None:scale=max(f,1e-14)
  if f<best[0]:best[:]=[f,x.copy()]
  hist.append(dict(call=calls,obj=f,train=a,q=q,regularizer=r,best=best[0]));return f/scale,grad/scale
 try:minimize(fun,start,jac=True,method='L-BFGS-B',bounds=[(1.5,2.6)]*g.N+[(-1,1)]*2,options=dict(maxfun=cap,maxiter=cap,ftol=1e-12,gtol=1e-9))
 except StopStage:pass
 p=filt(best[1],s);m=metrics(p);m.update(name=name,sigma=s,lam=lam,eps=eps,mix=mix,calls=calls,units=8+2*calls+int(os.getenv("EXTRA_UNITS","0")),seconds=time.time()-t,start_from=os.getenv("START_FROM","coarse"),log_delta=float(os.getenv("LOG_DELTA","0")));np.savez_compressed(OUT/(name+'.npz'),p=p,model=g.expand(p),truth=truth);pd.DataFrame(hist).to_csv(OUT/(name+'_history.csv'),index=False);plot(name,p);print(json.dumps(m),flush=True);return m
if __name__=='__main__':
 for spec in sys.argv[2:]:
  name,s,lam,eps,mix,cap=spec.split(':');m=run(name,float(s),float(lam),float(eps),float(mix),int(cap));path=OUT/'metrics.csv';pd.concat([pd.read_csv(path) if path.exists() else pd.DataFrame(),pd.DataFrame([m])],ignore_index=True).to_csv(path,index=False)
