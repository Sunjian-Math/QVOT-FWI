import numpy as np
from scipy.fft import dctn,idctn
from scipy.optimize import linear_sum_assignment
from paper_vuot import PaperVUOT
# Exact class bodies extracted from direct280.py: globals d, y0, RMS, dt are initialized explicitly.

class GraphLoss:
    def __init__(self,cfg):
        self.mode=cfg['norm'];self.tau=cfg['tau'];self.floor=1e-8*max(RMS,1e-30)
        self.target=self.normalize(d)[0].reshape(-1,d.shape[-1])
        init=self.normalize(y0)[0].reshape(self.target.shape)
        self.nt=d.shape[-1];t=np.arange(self.nt)*dt
        self.tc=(t[:,None]-t[None,:])**2
        A0=np.max(np.abs(init-self.target),axis=1)
        A0=np.maximum(A0,1e-12*max(float(np.max(np.abs(self.target))),1e-30))
        self.eta=(A0/self.tau)**2
    def normalize(self,y):
        if self.mode=='none':return y,None,None
        axis=None if self.mode=='global' else -1
        scale=np.sqrt(np.mean(y*y,axis=axis,keepdims=True)+self.floor**2)
        return y/scale,scale,axis
    def __call__(self,y):
        v,scale,axis=self.normalize(y)
        vv=v.reshape(self.target.shape);g=np.zeros_like(vv);f=0.
        for k in range(len(vv)):
            delta=vv[k,:,None]-self.target[k,None,:]
            cost=self.eta[k]*self.tc+delta**2
            ii,jj=linear_sum_assignment(cost)
            f+=cost[ii,jj].sum();g[k,ii]=delta[ii,jj]
        g=g.reshape(y.shape)/y.size
        if scale is not None:
            # Derivative of independent predicted RMS normalization, with floor.
            g=(g-v*np.mean(g*v,axis=axis,keepdims=True))/scale
        return .5*f/y.size,g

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
