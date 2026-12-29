"""Scalar-pressure restriction of vector L1 transport, quadratic imbalance penalty."""
import numpy as np
from scipy.fft import dctn,idctn
class UOT:
 max_gap=0.;max_iters=0;tol=2e-7
 def __init__(self,d,k,dt,hx=.2):
  self.shape=d.shape;self.lam=float(k.split('_')[-1]);self.norm=k.startswith('vuot_norm');self.scale=np.sqrt(np.mean(d*d));self.d=self.lift(d/self.scale);self.hx=hx;self.ht=dt/.05
  nr,nt=d.shape[-2:];self.eigs=(4*np.sin(np.pi*np.arange(nr)/(2*nr))**2/self.hx**2)[:,None]+(4*np.sin(np.pi*np.arange(nt)/(2*nt))**2/self.ht**2)[None,:];self.eigs=self.eigs[None,:,:,None]
 @staticmethod
 def lift(y):return np.stack((y,np.abs(y)),axis=-1)
 def D(self,z):
  a=np.zeros(z.shape+(2,));a[:,:-1,:,:,0]=(z[:,1:]-z[:,:-1])/self.hx;a[:,:,:-1,:,1]=(z[:,:,1:]-z[:,:,:-1])/self.ht;return a
 def DT(self,a):
  z=np.zeros(a.shape[:-1]);v=a[:,:-1,:,:,0]/self.hx;z[:,:-1]-=v;z[:,1:]+=v;v=a[:,:,:-1,:,1]/self.ht;z[:,:,:-1]-=v;z[:,:,1:]+=v;return z
 def solve(self,r):
  lam=self.lam;rho=2.;w=np.zeros(r.shape+(2,));u=w.copy();shape=r.shape[:-1];gap=np.inf
  if hasattr(self,"warm"):w,u=(x.copy() for x in self.warm)
  for it in range(30000):
   v=w-u;rhs=r-self.DT(v);p=idctn(dctn(rhs,axes=(1,2),norm='ortho')/(self.eigs+rho/lam),axes=(1,2),norm='ortho');sig=1.6*(v+self.D(p))-.6*w;a=sig+u;w=a*np.maximum(0,1-1/(rho*np.maximum(np.linalg.norm(a,axis=(-2,-1),keepdims=True),1e-30)));u+=sig-w
   if it%25==0:
    delta=r-self.DT(w);pr=np.sum(np.linalg.norm(w,axis=(-2,-1)))+.5*lam*np.sum(delta*delta);phi=lam*delta;mx=np.max(np.linalg.norm(self.D(phi),axis=(-2,-1)),axis=(1,2),keepdims=True);phi=phi/np.maximum(1,mx[...,None]);du=np.sum(phi*r)-np.sum(phi*phi)/(2*lam);gap=(pr-du)/max(abs(pr),1e-30)
    if gap<self.tol:break
  if gap>=self.tol:raise RuntimeError(f'uncertified UOT: {it} gap={gap}')
  self.warm=(w.copy(),u.copy());UOT.max_gap=max(UOT.max_gap,gap);UOT.max_iters=max(UOT.max_iters,it+1);return du/np.prod(shape),phi/np.prod(shape)
 def __call__(self,y):
  s=np.sqrt(np.mean(y*y)) if self.norm else self.scale;z=y/s;r=self.lift(z)-self.d;f,p=self.solve(r);g=p[...,0]+np.sign(z)*p[...,1];return f,(g-z*np.mean(z*g))/s if self.norm else g/s
