"""VUOT scalar-pressure adaptation of Todeschi et al. (2025).
Eq. (4.3), Algorithm 1, Remark 4.4, Eq. (5.2)-(5.3), Fig. 9.
No extra TV, entropy, alternative solver, or parameter search.
The unit-square aspect and fixed observed RMS are declared adaptations.
"""
import numpy as np
from scipy.fft import dctn,idctn

class PaperVUOT:
    def __init__(self,d):
        d=np.asarray(d,dtype=float)
        assert d.ndim==3 and min(d.shape[1:])>1
        self.shape=d.shape
        self.scale=float(np.sqrt(np.mean(d*d)))
        assert self.scale>0
        self.ell=float(d.shape[1]-1)
        self.hx=1.;self.ht=self.ell/(d.shape[2]-1)
        self.lam=.05*self.ell
        self.tau=.9;self.tol=.01;self.maxiter=30000
        nr,nt=d.shape[1:]
        self.den=1+((4*np.sin(np.pi*np.arange(nr)/(2*nr))**2/self.hx**2)[:,None]+(4*np.sin(np.pi*np.arange(nt)/(2*nt))**2/self.ht**2)[None,:])[...,None]
        self.d=self.lift(d/self.scale)
        self.last=[]
    @staticmethod
    def lift(y):return np.stack((y,np.abs(y)),axis=-1)
    def D(self,z):
        a=np.zeros(z.shape+(2,));a[:-1,:,:,0]=(z[1:]-z[:-1])/self.hx;a[:,:-1,:,1]=(z[:,1:]-z[:,:-1])/self.ht
        return a
    def DT(self,a):
        z=np.zeros(a.shape[:-1]);v=a[:-1,:,:,0]/self.hx;z[:-1]-=v;z[1:]+=v;v=a[:,:-1,:,1]/self.ht;z[:,:-1]-=v;z[:,1:]+=v
        return z
    @staticmethod
    def blocknorm(w):return np.sqrt(np.sum(w*w,axis=(-2,-1),keepdims=True))
    def solve_shot(self,r,*,diagnostic_tol=None):
        # diagnostic_tol is for reference tests only, never used by inversion.
        tol=self.tol if diagnostic_tol is None else diagnostic_tol
        if not np.any(r):return 0.,np.zeros_like(r),dict(iterations=0,gap=0.,residual=0.)
        tau=self.tau;lam=self.lam
        y1=np.zeros_like(r);z1=y1.copy()
        y2=np.zeros(r.shape+(2,));z2=y2.copy()
        for it in range(1,self.maxiter+1):
            phi=idctn(dctn(y1-z1+self.DT(y2-z2),axes=(0,1),norm="ortho")/self.den,axes=(0,1),norm="ortho")
            dp=self.D(phi)
            # Remark 4.4 uses y^n,z^n,phi^n at the same iteration.
            f1=.5*np.sum(y1*y1)/lam-np.sum(y1*r)
            sigma=z2/tau;delta=r-self.DT(sigma)
            primal=np.sum(self.blocknorm(sigma))+.5*lam*np.sum(delta*delta)
            gap=abs(primal+f1)/max(abs(f1),1e-300)
            residual=(np.linalg.norm(phi-y1)+np.linalg.norm(dp-y2))/max(np.linalg.norm(phi)+np.linalg.norm(dp),np.linalg.norm(y1)+np.linalg.norm(y2),1e-300)
            if max(gap,residual)<=tol:
                # Approximate dual value and optimal potential from the same
                # iterate; no additional optimization or projection.
                val=np.sum(phi*r)-.5*np.sum(phi*phi)/lam
                return float(val),phi,dict(iterations=it,gap=float(gap),residual=float(residual),dual_constraint=float(np.max(self.blocknorm(dp))))
            y1=(phi+z1+tau*r)/(1+tau/lam)
            a=dp+z2;y2=a/np.maximum(1,self.blocknorm(a))
            z1+=phi-y1;z2+=dp-y2
        raise RuntimeError(f"SDMM safety cap: gap={gap}, residual={residual}")
    def __call__(self,y):
        z=np.asarray(y)/self.scale;r=self.lift(z)-self.d
        assert r.shape==self.d.shape
        f=0.;g=np.zeros_like(z);self.last=[]
        for k in range(len(z)):
            v,p,rec=self.solve_shot(r[k]);f+=v;g[k]=(p[...,0]+np.sign(z[k])*p[...,1])/self.scale;self.last.append(rec)
        n=z.size
        return f/n,g/n
