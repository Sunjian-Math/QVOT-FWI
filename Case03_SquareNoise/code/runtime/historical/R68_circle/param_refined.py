"""5 m model mesh, independent 3.33 m PDE mesh. Free pixel unknowns, no shape template."""
import os,sys,time,json
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import RegularGridInterpolator
from scipy import sparse
import circle_pilot as r
from r08 import Grid,smooth
from r07 import StopStage
from qvvw2.core import frozen_objective_grad as qgrad,normalized_l2_objective_grad as l2
from skimage.metrics import structural_similarity
import matplotlib.pyplot as plt
OUT=r.OUT; g=r.g; par=Grid(2,g.shots,tuple(range(2,29,2))); fine=Grid(3,g.shots,tuple(range(2,29,2)));d=r.d
# Bilinear parameter-to-PDE map, with exact transpose pullback.
z,x=np.indices((fine.nz,fine.nx));z=z.ravel()*2/3;x=x.ravel()*2/3;iz=np.minimum(np.floor(z).astype(int),par.nz-2);ix=np.minimum(np.floor(x).astype(int),par.nx-2);dz=z-iz;dx=x-ix;row=np.arange(fine.N);ids=[iz*par.nx+ix,iz*par.nx+ix+1,(iz+1)*par.nx+ix,(iz+1)*par.nx+ix+1];weights=[(1-dz)*(1-dx),(1-dz)*dx,dz*(1-dx),dz*dx];P=sparse.coo_matrix((np.concatenate(weights),(np.tile(row,4),np.concatenate(ids))),shape=(fine.N,par.N)).tocsr()
def exp(p):return np.r_[P@p[:-2],p[-2:]]
def pull(gp):return np.r_[P.T@gp[:-2],gp[-2:]]
def reg(p,eps=.002,delta=.04):
 m=p[:-2].reshape(par.nz,par.nx); dx=np.zeros_like(m);dz=np.zeros_like(m);dx[:,:-1]=2*np.diff(m,axis=1);dz[:-1,:]=2*np.diff(m,axis=0);w=np.sqrt(dx*dx+dz*dz+eps**2);c=1/(1+(w-eps)/delta);a=2*c*dx/w/m.size;b=2*c*dz/w/m.size;grad=np.zeros_like(m);grad[:,:-1]-=a[:,:-1];grad[:,1:]+=a[:,:-1];grad[:-1]-=b[:-1];grad[1:]+=b[:-1];return np.mean(delta*np.log1p((w-eps)/delta)),np.r_[grad.ravel(),0.,0.]
def fn_raw(p,lam,mix,scale):
 x=exp(p);y,v,ss,dw=fine.predict(x,need=True);a,da=l2(y.ravel(),d.ravel());yc=smooth(y)[...,::2];q,dq=qgrad(yc.ravel(),r.ref);adj=np.zeros_like(y);adj[...,::2]=dq.reshape(yc.shape);adj=smooth(adj)
 if scale[0] is None:scale[0]=max(a,1e-14)/max(q,1e-14)
 val=(1-mix)*a+mix*scale[0]*q;res=(1-mix)*da.reshape(y.shape)+mix*scale[0]*adj;rv,dr=reg(p);return val+lam*rv,pull(fine.grad(x,v,ss,dw,res))+lam*dr,a,q,rv
if __name__=='__main__':
 name,start,lam,mix,cap=sys.argv[2:];lam=float(lam);mix=float(mix);cap=int(cap);old=np.load(OUT/(start+'.npz'))['p'];zz,xx=np.indices((par.nz,par.nx));interp=RegularGridInterpolator((np.arange(g.nz)*10,np.arange(g.nx)*10),old[:-2].reshape(g.nz,g.nx));p0=np.r_[interp(np.stack([zz*5,xx*5],-1)).ravel(),old[-2:]];scale=[None];hist=[];calls=0;best=[np.inf,p0.copy()];c0=None;t0=time.time()
 def fn(p):
  global calls,c0
  if calls>=cap:raise StopStage
  f,v,a,q,rv=fn_raw(p,lam,mix,scale);calls+=1
  if c0 is None:c0=max(f,1e-14)
  if f<best[0]:best[:]=[f,p.copy()]
  hist.append(dict(call=calls,obj=f,data=a,q=q,regularizer=rv,best=best[0]))
  if calls%5==0:print(name,calls,f,best[0],time.time()-t0,flush=True)
  return f/c0,v/c0
 try:minimize(fn,p0,jac=True,method='L-BFGS-B',bounds=[(1.5,2.6)]*par.N+[(-1,1)]*2,options=dict(maxfun=cap,maxiter=cap,ftol=1e-12,gtol=1e-9))
 except StopStage:pass
 p=best[1];m=p[:-2].reshape(par.nz,par.nx);tr=np.load(r.BASE/'work41/R36_geometry_pilot/circle_models.npz')['fine_truth'];mask=tr>2.2;pred=m>2.2;coarse=m[::2,::2];met=r.metrics(np.r_[coarse.ravel(),p[-2:]]);y=fine.predict(exp(p))[0];h=fine.predict(exp(p),(7,21))[0];met.update(name=name,sigma=0,lam=lam,eps=.002,mix=mix,calls=calls,units=int(pd.read_csv(OUT/'metrics.csv').query('name == @start').iloc[-1].units)+2*calls,seconds=time.time()-t0,start_from=start,log_delta=.04,forward_grid_m=fine.h,param_grid_m=5.,refined_train=l2(y.ravel(),d.ravel())[0],refined_held=l2(h.ravel(),r.data['observed_held'].ravel())[0],native_rmse=1000*np.sqrt(np.mean((m-tr)**2)),native_ssim=structural_similarity(tr,m,data_range=1.1),native_contrast=1000*(m[mask].mean()-m[~mask].mean()),native_iou=np.sum(mask&pred)/np.sum(mask|pred));np.savez_compressed(OUT/(name+'.npz'),p=p,model=m,truth=tr);pd.DataFrame(hist).to_csv(OUT/(name+'_history.csv'),index=False);path=OUT/'metrics.csv';pd.concat([pd.read_csv(path),pd.DataFrame([met])],ignore_index=True).to_csv(path,index=False)
 fig,ax=plt.subplots(1,4,figsize=(11,3),layout='constrained');models=[tr,old[:-2].reshape(g.nz,g.nx),m,1000*(m-tr)];titles=['(a) Truth (5 m)','(b) Previous (10 m)','(c) Refined (5 m)','(d) Error (c−a)']
 for i,(a,v,t) in enumerate(zip(ax,models,titles)):
  im=a.imshow(v*1000 if i<3 else v,cmap='turbo' if i<3 else 'RdBu_r',vmin=1500 if i<3 else -400,vmax=2600 if i<3 else 400,extent=[0,390,290,0],interpolation='nearest');a.set_title(t);a.set_xlabel('x (m)');a.set_yticks([0,100,200,290]);a.set_ylabel('z (m)' if i==0 else '')
  if i==2:fig.colorbar(im,ax=ax[:3],shrink=.75,label='m/s')
  if i==3:fig.colorbar(im,ax=a,shrink=.75,label='m/s')
 fig.savefig(OUT/(name+'.png'),dpi=160);plt.close(fig);print(json.dumps(met),flush=True)
