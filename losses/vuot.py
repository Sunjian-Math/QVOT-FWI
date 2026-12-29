"""Quadratically penalized vector-valued unbalanced L1 transport.

Scalar-pressure lift and original certified CPU SDMM implementation of the
first three cases (Todeschi, Métivier & Mirebeau, 2025). This raw data
objective is not the Marmousi GPU production solver. Numerical certificate
failure raises, rather than silently accepting an inexact update.
"""
import numpy as np
from scipy.fft import dctn,idctn
from ._common import inputs, source_files as _sources

NAME = "VUOT"

def source_files(case_root, *, verify=True):
    return _sources(case_root, NAME, verify=verify)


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


class AuditedVUOT(PaperVUOT):
    """Same lifted quadratic mass penalty and L1 flux; feasible dual bounds.
    Independent RMS variants are explicit adaptations, not author's code.
    """
    def __init__(self,target,cfg):
        super().__init__(target)
        self.mode=cfg['norm'];self.floor=1e-8*self.scale
        self.smooth=cfg.get('smooth',0.)
        self.lam*=cfg['mass'];self.ht*=cfg['time_factor'];self.tol=cfg['inner_tol'];self.tau=cfg.get('sdmm_tau',.9)
        nr,nt=target.shape[1:]
        self.den=1+((4*np.sin(np.pi*np.arange(nr)/(2*nr))**2/self.hx**2)[:,None]+(4*np.sin(np.pi*np.arange(nt)/(2*nt))**2/self.ht**2)[None,:])[...,None]
        self.d=self.lift(self.normalize(target)[0])
        self.worst_gap=0.;self.worst_residual=0.;self.worst_constraint=0.;self.max_inner_iterations=0
    def lift(self,z):
        # Original scalar specialization by default. Optional smooth abs
        # explicitly declared as numerical adaptation, not Q geometry.
        eps=getattr(self,'smooth',0.);a=np.sqrt(z*z+eps**2)-eps if eps else np.abs(z)
        return np.stack((z,a),axis=-1)
    def lift_deriv(self,z):
        return z/np.sqrt(z*z+self.smooth**2) if self.smooth else np.sign(z)
    def normalize(self,y):
        if self.mode=='fixed':return y/self.scale,None,None
        axis=None if self.mode=='global' else ((1,2) if self.mode=='shot' else -1)
        scale=np.sqrt(np.mean(y*y,axis=axis,keepdims=True)+self.floor**2)
        return y/scale,scale,axis
    def solve_shot(self,r,*,diagnostic_tol=None):
        tol=self.tol if diagnostic_tol is None else diagnostic_tol
        if not np.any(r):return 0.,np.zeros_like(r),dict(iterations=0,gap=0.,residual=0.,dual_constraint=0.,primal=0.,dual=0.)
        tau=self.tau;lam=self.lam
        y1=np.zeros_like(r);z1=y1.copy();y2=np.zeros(r.shape+(2,));z2=y2.copy()
        for it in range(1,self.maxiter+1):
            phi=idctn(dctn(y1-z1+self.DT(y2-z2),axes=(0,1),norm='ortho')/self.den,axes=(0,1),norm='ortho')
            dp=self.D(phi)
            # sigma is an unconstrained primal flux; eliminate mass residual.
            sigma=z2/tau;delta=r-self.DT(sigma)
            primal=np.sum(self.blocknorm(sigma))+.5*lam*np.sum(delta*delta)
            # Global scaling enforces the pointwise unit Frobenius constraint.
            norm=float(np.max(self.blocknorm(dp)));feasible=phi/max(1.,norm)
            dual=float(np.sum(feasible*r)-.5*np.sum(feasible*feasible)/lam)
            gap=float((primal-dual)/max(abs(primal),abs(dual),1e-30))
            residual=float((np.linalg.norm(phi-y1)+np.linalg.norm(dp-y2))/max(np.linalg.norm(phi)+np.linalg.norm(dp),np.linalg.norm(y1)+np.linalg.norm(y2),1e-30))
            if gap < -1e-8:raise RuntimeError(('negative certified gap',gap))
            if max(gap,residual)<=tol:
                con=float(np.max(self.blocknorm(self.D(feasible))))
                self.worst_gap=max(self.worst_gap,gap);self.worst_residual=max(self.worst_residual,residual)
                self.worst_constraint=max(self.worst_constraint,con);self.max_inner_iterations=max(self.max_inner_iterations,it)
                return dual,feasible,dict(iterations=it,gap=gap,residual=residual,dual_constraint=con,primal=float(primal),dual=dual)
            y1=(phi+z1+tau*r)/(1+tau/lam)
            aa=dp+z2;y2=aa/np.maximum(1,self.blocknorm(aa))
            z1+=phi-y1;z2+=dp-y2
        raise RuntimeError(('certified SDMM safety cap',gap,residual))
    def __call__(self,y):
        z,scale,axis=self.normalize(np.asarray(y));r=self.lift(z)-self.d
        f=0.;g=np.zeros_like(z);self.last=[]
        for k in range(len(z)):
            v,p,rec=self.solve_shot(r[k]);f+=v;g[k]=p[...,0]+self.lift_deriv(z[k])*p[...,1];self.last.append(rec)
        if scale is None:g=g/self.scale
        else:g=(g-z*np.mean(g*z,axis=axis,keepdims=True))/scale
        return f/z.size,g/z.size


def create(observed, *, mass, inner_tol, time_factor=1.0):
    """Build certified native scalar VUOT fidelity (global RMS normalization)."""
    d = inputs(observed)
    pars = np.asarray([mass, inner_tol, time_factor], dtype=float)
    if min(d.shape[1:]) <= 1 or not np.isfinite(pars).all() or np.any(pars<=0):
        raise ValueError("Need nondegenerate receiver/time grid and positive parameters")
    return AuditedVUOT(d, dict(norm="global", mass=float(mass),
                              time_factor=float(time_factor), inner_tol=float(inner_tol)))
