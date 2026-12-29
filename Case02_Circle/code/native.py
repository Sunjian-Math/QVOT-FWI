"""Frozen R231 scalar objectives applied to both complete elastic components.
GSOT and VUOT retain the scalar componentwise transport; global normalization
spans both components. No QVOT graph enters any comparator.
"""
import ctypes as C
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from vuot_reference import AuditedVUOT
import os,json
def parameters(method):
    return json.loads(Path(os.environ["QVOT_CASE_PARAMETERS"]).read_text())[method]
class NativeLoss:
    def __init__(self,method,d,y0):
        self.method=method; self.shape=d.shape; self.calls=0
        self.d=d; self.d0=self.order(d);self.floor=1e-8*np.sqrt(np.mean(d*d))
        self.target=self.norm(self.d0)[0]
        self.worst_gap=self.worst_residual=self.worst_constraint=self.max_inner=0.
        self.tol=float(parameters("VUOT")["inner_tol"]) if method=="VUOT" else .01
        if method=="GSOT":
            self.target=self.target.reshape(-1,145); init=self.norm(self.order(y0))[0].reshape(-1,145)
            a=np.maximum(np.max(np.abs(init-self.target),axis=-1),1e-12*np.max(np.abs(self.target)))
            t=np.arange(145)*.0045
            self.tc=(t[:,None]-t[None,:])**2;self.eta=(a/float(parameters("GSOT")["tau"]))**2
        if method=="VUOT":
            self.ref=AuditedVUOT(self.d0,dict(norm="global",mass=float(parameters("VUOT")["mass"]),time_factor=1.,inner_tol=self.tol))
            lib=Path(__file__).with_name("_sdmm.so")
            self.kernel=C.CDLL(str(lib)).sdmm if lib.exists() else None
            if self.kernel:
                ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
                self.kernel.argtypes=[ptr,ptr,ptr,C.c_double,C.c_double,C.c_double];self.kernel.restype=C.c_int
            z=self.norm(self.order(y0))[0];r=self.ref.lift(z)-self.ref.d
            # independently evaluate one actual gather by unmodified frozen SciPy solver
            v,p,s=self.ref.solve_shot(r[0]); vv,pp,ss=self.solve(r[0])
            err=np.linalg.norm(pp-p)/max(np.linalg.norm(p),1e-30)
            assert abs(v-vv)<=1e-8*max(abs(v),1e-30) and err<1e-7,(v,vv,err,s,ss)
            print("NATIVE_VUOT_EQUIVALENCE",dict(relative_potential_error=err,reference=s,accelerated=ss),flush=True)
        self.base=1.
        if method!="NL2":
            v,g=self.raw(y0);assert v>0 and np.isfinite(g).all()
            self.base=v
        v,g=self.raw(d)
        assert abs(v)<1e-12 and np.linalg.norm(g)<1e-6,(method,v,np.linalg.norm(g))
    def order(self,y):return y.transpose(0,3,1,2).reshape(10,14,145)
    def unorder(self,y):return y.reshape(5,2,14,145).transpose(0,2,3,1)
    def norm(self,y):
        s=np.sqrt(np.mean(y*y)+self.floor**2);return y/s,s
    def solve(self,r):
        if not np.any(r):return 0.,np.zeros_like(r),dict(iterations=0,gap=0.,residual=0.,dual_constraint=0.)
        if not self.kernel:
            self.ref.tol=self.tol
            return self.ref.solve_shot(r)
        rr=np.ascontiguousarray(r,dtype=np.float64);p=np.empty_like(rr);s=np.zeros(6)
        rc=self.kernel(rr,p,s,self.tol,.9,float(parameters("VUOT")["mass"]))
        if rc<=0:raise RuntimeError(("VUOT SDMM hard cap",rc,s.tolist()))
        constraint=float(np.max(self.ref.blocknorm(self.ref.D(p))))
        dual=float(np.sum(p*rr)-.5*np.sum(p*p)/self.ref.lam)
        gap=float((s[4]-dual)/max(abs(s[4]),abs(dual),1e-30))
        assert -1e-8<=gap<=self.tol+1e-12 and s[2]<=self.tol and constraint<=1+1e-12
        assert abs(dual-s[5])<=1e-10*max(abs(dual),1e-30)
        return dual,p,dict(iterations=int(s[0]),gap=gap,residual=float(s[2]),dual_constraint=constraint)
    def raw(self,y):
        if self.method=="NL2":
            ny=np.linalg.norm(y);nd=np.linalg.norm(self.d); v=y/ny; w=self.d/nd;r=v-w
            return float(.5*np.sum(r*r)), (r-v*np.sum(v*r))/ny
        z,scale=self.norm(self.order(y))
        if self.method=="GSOT":
            vv=z.reshape(-1,145);g=np.zeros_like(vv);f=0.
            for k in range(len(vv)):
                delta=vv[k,:,None]-self.target[k,None,:]
                ii,jj=linear_sum_assignment(self.eta[k]*self.tc+delta**2)
                f+=np.sum(self.eta[k]*self.tc[ii,jj]+delta[ii,jj]**2);g[k,ii]=delta[ii,jj]
            g=g.reshape(z.shape)/z.size;f=.5*f/z.size
        else:
            r=self.ref.lift(z)-self.ref.d;g=np.zeros_like(z);f=0.
            for k in range(len(z)):
                v,p,s=self.solve(r[k]);f+=v;g[k]=p[...,0]+np.sign(z[k])*p[...,1]
                self.worst_gap=max(self.worst_gap,s["gap"]);self.worst_residual=max(self.worst_residual,s["residual"])
                self.worst_constraint=max(self.worst_constraint,s["dual_constraint"]);self.max_inner=max(self.max_inner,s["iterations"])
            f/=z.size;g/=z.size
        g=(g-z*np.mean(g*z))/scale
        return float(f),self.unorder(g)
    def __call__(self,y):
        self.calls+=1;f,g=self.raw(y)
        return f/self.base,g/self.base
