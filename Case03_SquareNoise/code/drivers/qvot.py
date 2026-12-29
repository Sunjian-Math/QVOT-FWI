"""R233 square pure-noise: frozen R228 configuration, bounded steps, full trajectory and milestone reports."""
import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np
case=sys.argv[1]
root=Path(os.environ["R208_ROOT"])
reference=Path(os.environ["R208_REF"])
METHOD=os.environ.get("R208_METHOD","nl2")
FROZEN={k:{} for k in ("nl2","gsot","vuot","qvot")}
bg=2.;ratio=1.0
order=["sparse_fixed"]
idx=0;stage=os.environ.get("R233_STAGE","pilot");cfg=FROZEN[METHOD].copy();target=int(os.environ.get("R233_STEPS","80"));budget=4*target
assert target in (80,300,600)
mult=float(os.environ.get("R233_ALPHA_MULT","1"));assert 0 < mult <= 50
cfg.update(__import__("json").loads(os.environ["R289S_CFG"]))
noise=float(os.environ.get("R233_NOISE","0"));assert noise in (0.,.05,.10)
import torch
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.optimize import minimize
import circle_single_grid as c
from accelerate import install
torch.cuda.set_per_process_memory_fraction(.18)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
# Reuse the audited R230 area-matched square and original R231 acquisition.
sparse_shots=(4,9,14,19,24);dense_shots=sparse_shots
sparse_rec=tuple(range(2,29,2));dense_rec=tuple(range(2,29))
hold=(7,21);test_shots=(12,26)
true_ab=np.zeros(2);gain=1.
def analytic(fac):
    zz,xx=np.indices((29*fac+1,39*fac+1))
    half=30*np.sqrt(np.pi)
    return np.where((np.abs(zz*10-145*fac)<=half*fac)&(np.abs(xx*10-195*fac)<=half*fac),2.4,2.0)
c.truth=analytic(2)
assert c.truth.shape==c.shape and np.count_nonzero(c.truth>2.2)==441
n=c.n;initial=np.full(c.shape,2.);p0=np.r_[initial.ravel(),true_ab]
def cfl_check(grid):
    cfl=2600*float(grid.dt)/float(grid.h)
    assert cfl<np.sqrt(3/8),(cfl,grid.dt,grid.h)
    print("R233_CFL",json.dumps(dict(dt=float(grid.dt),h=float(grid.h),cfl=cfl)),flush=True)
def sha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
assert case in order
out=Path(os.environ["R136_OUT"])
a=np.load(root/"controlled_observations.npz")
density,source_mode=case.split("_")
d=a[density]
assert np.array_equal(a["truth_parameter"],c.truth) and np.array_equal(a["true_ab"],true_ab) and np.array_equal(a["initial_parameter"],initial)
shots=sparse_shots;receivers=sparse_rec
c.fine=c.c.Grid(3,shots,receivers);cfl_check(c.fine)
sys.path.insert(0,os.environ["R145_BATCH"])
import batch as b
from paper_vuot import PaperVUOT
A=float(np.max(np.abs(d)));RMS=float(np.sqrt(np.mean(d*d)))
dt=float(np.diff(c.fine.ts)[0]*c.fine.dt)
assert abs(dt-.0045)<1e-12
meta=json.loads((root/"observation_protocol.json").read_text())
assert meta["case"]=="square_pure_noise" and meta["noise_relative_l2"]==noise
for key,sh in meta["sha256"].items():assert sha(a[key])==sh,key
assert d.shape==(5,14,66)
from qvvw2.core import normalized_l2_objective_grad as native_nl
import inspect
def nl_for(y,target):
    f,g=native_nl(y.ravel(),target.ravel())
    return float(f),np.asarray(g).reshape(y.shape)
y0=None
from scipy.optimize import linear_sum_assignment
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
class AWILoss:
    """Reverse AWI using existing audited filter implementation.
    Optional independent RMS normalization, differentiated explicitly.
    """
    def __init__(self,cfg):
        self.mode=cfg['norm'];self.floor=1e-8*max(RMS,1e-30)
        self.obj=b.ReverseAWI(self.normalize(d)[0],noise=cfg['noise'])
        if cfg.get('weight','gaussian')=='gaussian':
            self.obj.T2=np.exp(-(self.obj.lags/(cfg['width']*self.obj.nt))**2)
        elif cfg["weight"] in ("quadratic","absolute"):
            x=np.abs(self.obj.lags)/max(self.obj.nt-1,1)
            self.obj.T2=1-x**(2 if cfg["weight"]=="quadratic" else 1)
        else:
            raise ValueError("unsupported weight")
    def normalize(self,y):
        if self.mode=='none':return y,None,None
        axis=None if self.mode=='global' else -1
        scale=np.sqrt(np.mean(y*y,axis=axis,keepdims=True)+self.floor**2)
        return y/scale,scale,axis
    def __call__(self,y):
        v,scale,axis=self.normalize(y);f,g=self.obj(v)
        if scale is not None:g=(g-v*np.mean(g*v,axis=axis,keepdims=True))/scale
        return f,g

class ForwardAWILoss:
    """Forward AWI: predicted finite convolution operator maps filter to observations.
    Differentiate both the convolution operator and relative Tikhonov damping.
    """
    def __init__(self,cfg):
        assert cfg["norm"]=="none"
        self.cfg=cfg; self.nt=d.shape[-1]
        n=self.nt;device="cuda";dtype=torch.float64
        self.d=torch.as_tensor(d.reshape(-1,n),dtype=dtype,device=device)
        lags=torch.arange(-n+1,n,device=device)
        idx=torch.arange(n,device=device)[:,None]-lags
        self.indices=idx.clamp(0,n-1)
        self.valid=(idx>=0)&(idx<n)
        self.eye=torch.eye(n,dtype=dtype,device=device)
        if cfg["weight"]=="gaussian":
            self.pen=1-torch.exp(-(lags.to(dtype)/(cfg["width"]*n)).square())
        elif cfg["weight"] in ("quadratic","absolute"):
            self.pen=(lags.abs().to(dtype)/max(n-1,1))**(2 if cfg["weight"]=="quadratic" else 1)
        else:raise ValueError(cfg["weight"])
    def __call__(self,y):
        with torch.enable_grad():
            z=torch.as_tensor(y.reshape(-1,self.nt),dtype=torch.float64,device="cuda").detach().requires_grad_(True)
            P=z[:,self.indices]*self.valid
            lam=self.cfg["noise"]*z.square().sum(-1)
            A=P@P.transpose(-1,-2)+lam[:,None,None]*self.eye
            w=(P.transpose(-1,-2)@torch.linalg.solve(A,self.d[...,None]))[...,0]
            den=w.square().sum(-1)
            assert bool(torch.all(den>0).item())
            f=.5*((self.pen*w.square()).sum(-1)/den).mean()
            g,=torch.autograd.grad(f,z)
        return float(f.detach().cpu()),g.detach().cpu().numpy().reshape(y.shape)

from scipy.fft import dctn,idctn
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
def fd_audit(obj,y,seed,base=None):
    """Check independent sign-preserving waveform directions, exact lift
    chain rule, and certified transport intervals. No truth used.
    The diagnostic uses tighter inner solves than training; record uncertainty.
    """
    rng=np.random.default_rng(seed);old=obj.tol
    strict=isinstance(obj,AuditedVUOT)
    if strict:obj.tol=min(old,2e-6)
    try:
        f,g=obj(y)
        z,sc,axis=obj.normalize(y) if strict else (y/obj.scale,None,None)
        dirs=[y*rng.uniform(-1,1,size=y.shape),y*np.sin(np.linspace(0,2*np.pi,y.shape[-1]))]
        records=[]
        for direction in dirs:
            nrm=np.linalg.norm(direction)
            if nrm==0:raise ValueError('zero audit direction')
            direction=direction/nrm*np.linalg.norm(y)
            nz=np.abs(direction)>0
            safe=float(np.min(np.abs(y[nz]/direction[nz])))
            ad=float(np.sum(g*direction))
            scales=[]
            for h in (.02,.008,.003,.001):
                h=min(h,.2*safe)
                yp=y+h*direction;ym=y-h*direction
                assert not np.any((yp*ym<0)), 'audit crosses sign'
                fp,_=obj(yp);gp=sum(max(0.,r.get('primal',0.)-r.get('dual',0.)) for r in obj.last)/y.size if strict else 0.
                fm,_=obj(ym);gm=sum(max(0.,r.get('primal',0.)-r.get('dual',0.)) for r in obj.last)/y.size if strict else 0.
                fd=(fp-fm)/(2*h)
                scale=max(abs(ad),abs(fd),1e-6*max(abs(f),1e-30))
                er=abs(fd-ad)/scale
                uncert=(gp+gm)/(2*h*scale)
                scales.append(dict(h=h,fd=float(fd),adjoint=ad,error=float(er),interval_uncertainty=float(uncert)))
            # Demand actual agreement, not merely a wide interval covering the answer.
            best=min(scales,key=lambda q:q['error'])
            records.append(dict(safe_step=safe,best=best,scales=scales))
        return max(q['best']['error'] for q in records),records
    finally:obj.tol=old

def solver_audit(obj):
    """Independent tests in lifted coordinates; the exact constant residual
    solution and a small grid reference primal solved by accelerated prox."""
    obj=AuditedVUOT(np.ones((1,4,6)),dict(norm='fixed',mass=1.,time_factor=1.,inner_tol=2e-6))
    rng=np.random.default_rng(194)
    a=rng.normal(size=(4,6,2));w=rng.normal(size=a.shape+(2,))
    dot=abs(np.sum(obj.D(a)*w)-np.sum(a*obj.DT(w)))/max(abs(np.sum(obj.D(a)*w)),abs(np.sum(a*obj.DT(w))),1e-30)
    r=np.broadcast_to(np.array([.13,-.21]),a.shape).copy()
    val,phi,rec=obj.solve_shot(r,diagnostic_tol=2e-6)
    exact=.5*obj.lam*np.sum(r*r)
    constant=max(abs(val-exact)/exact,np.linalg.norm(phi-obj.lam*r)/np.linalg.norm(obj.lam*r))
    # Independent accelerated primal prox: min ||sigma||_2,1 + lambda/2||r-D^T sigma||².
    # Use an operator norm upper bound; same discrete geometry, different solver.
    r=rng.normal(size=a.shape)*.5;sig=np.zeros(a.shape+(2,));u=sig.copy();t=1.
    step=.95/(obj.lam*4*(1/obj.hx**2+1/obj.ht**2))
    for k in range(6000):
        v=u-step*obj.lam*obj.D(obj.DT(u)-r)
        nn=obj.blocknorm(v);new=v*np.maximum(0.,1-step/np.maximum(nn,1e-30))
        tn=(1+np.sqrt(1+4*t*t))/2;u=new+(t-1)/tn*(new-sig);sig=new;t=tn
    upper=float(np.sum(obj.blocknorm(sig))+.5*obj.lam*np.sum((r-obj.DT(sig))**2))
    value,pot,rec=obj.solve_shot(r,diagnostic_tol=2e-6)
    agreement=abs(upper-value)/max(abs(upper),abs(value),1e-30)
    return dict(adjoint_dot=float(dot),constant_error=float(constant),independent_primal=float(upper),sdmm_dual=float(value),reference_rel=float(agreement),dual_constraint=rec.get('dual_constraint',0.))

class Entropic:
    """Balanced 1-D entropic transport, KL relative to the product
    marginals. Stabilized kernel scaling, converged marginal checks and
    explicit envelope derivatives; no differentiation through iterations.
    Positive lifts/normalizations remain differentiable in the input."""
    def __init__(self,cfg):
        self.cfg=cfg;self.eps=float(cfg["eps"]);self.debias=cfg["debias"]
        self.d=torch.as_tensor(d,dtype=torch.float64,device="cuda")
        self.floor=max(float(RMS)*1e-8,1e-30)
        self.nt=d.shape[-1]
        t=torch.linspace(0,1,self.nt,dtype=torch.float64,device="cuda")
        self.cost=(t[:,None]-t[None,:]).square()
        self.schedule=sorted(set([max(.05,self.eps),max(.015,self.eps),self.eps]),reverse=True)
        self.kernels={e:torch.exp(-self.cost/e) for e in self.schedule}
        self.calls=0;self.max_residual=0.;self.max_inner=0
    def normalize(self,z):
        mode=self.cfg["norm"]
        if mode=="fixed":return z/max(float(RMS),self.floor)
        dims={"global":tuple(range(z.ndim)),"shot":(-2,-1),"trace":(-1,)}[mode]
        return z/torch.sqrt(torch.mean(z.square(),dim=dims,keepdim=True)+self.floor**2)
    def weights(self,z,w):
        z=self.normalize(z);w=self.normalize(w);mode=self.cfg["map"]
        if mode in ("shift","shift_global"):
            dims=(-1,) if mode=="shift" else tuple(range(z.ndim))
            if self.cfg.get("smooth_p"):
                # Smooth upper bound of both trace maxima; retains common shift and positivity.
                q=self.cfg["smooth_p"]
                shift=self.cfg.get("shift_factor",1.1)*(z.pow(q).sum(dim=dims,keepdim=True)+w.pow(q).sum(dim=dims,keepdim=True)).pow(1./q)+1e-6
            else:
                shift=1.1*torch.maximum(z.abs().amax(dim=dims,keepdim=True),w.abs().amax(dim=dims,keepdim=True))+1e-6
            a,b=z+shift,w+shift
        elif mode=="softplus":
            a,b=torch.nn.functional.softplus(z),torch.nn.functional.softplus(w)
        elif mode=="exp":
            a,b=torch.exp(4*torch.tanh(z/4)),torch.exp(4*torch.tanh(w/4))
        elif mode=="square":a,b=z.square(),w.square()
        elif mode=="abs":a,b=torch.sqrt(z.square()+1e-6),torch.sqrt(w.square()+1e-6)
        elif mode=="split":
            # Two independently balanced scalar polarity channels, not Q-vvW2.
            def split(x):
                s=torch.sqrt(x.square()+1e-6)
                return torch.stack(((s+x)/2,(s-x)/2),dim=-2)
            a,b=split(z),split(w)
        else:raise ValueError(mode)
        a=(a.reshape(-1,self.nt)+1e-8);b=(b.reshape(-1,self.nt)+1e-8)
        return a/a.sum(-1,keepdim=True),b/b.sum(-1,keepdim=True)
    @staticmethod
    def solve(a,b,schedule,kernels,tol=2e-11):
        la=a.log();lb=b.log()
        f=torch.zeros_like(a);g=torch.zeros_like(b)
        tiny=torch.finfo(a.dtype).tiny
        def product(h,k,e):
            s=h.amax(-1,keepdim=True)
            p=torch.exp((h-s)/e)@k
            return p.clamp_min(tiny).log()+s/e
        total=0
        for k,e in enumerate(schedule):
            K=kernels[e];final=k==len(schedule)-1
            limit=12000 if final else 40
            for i in range(limit):
                f=e*(la-product(g,K,e))
                g=e*(lb-product(f,K,e))
                # Gauge removal stabilizes the potentials, preserving the plan.
                s=(a*f).sum(-1,keepdim=True);f=f-s;g=g+s
                if (i+1)%20==0 or i+1==limit:
                    am=torch.exp(f/e+product(g,K,e))
                    err=float((am-a).abs().sum(-1).amax().item())
                    if err<tol if final else err<1e-4:break
            total+=i+1
            if final and (not np.isfinite(err) or err>=tol):
                raise RuntimeError("Sinkhorn marginal error %.3e after %d iterations"%(err,total))
        # KL(P||a tensor b) = negative-entropy dual value minus marginal entropies.
        e=schedule[-1]
        pa=f-e*la;pb=g-e*lb
        val=(a*pa+b*pb).sum(-1)
        return val,pa,pb,err,total
    def audit(self):
        # Independent log-domain scipy reference on a small asymmetric measure.
        from scipy.special import logsumexp
        x=np.array([.05,.25,.7,1.]);A=np.array([[.13,.31,.17,.39]]);B=np.array([[.32,.11,.42,.15]])
        C=(x[:,None]-x[None,:])**2;e=self.eps
        aa=torch.as_tensor(A,dtype=torch.float64,device="cuda");bb=torch.as_tensor(B,dtype=torch.float64,device="cuda")
        K={ee:torch.as_tensor(np.exp(-C/ee),dtype=torch.float64,device="cuda") for ee in self.schedule}
        v,_,_,r,_=self.solve(aa,bb,self.schedule,K)
        f=np.zeros_like(A[0]);g=np.zeros_like(B[0])
        for i in range(20000):
            f=e*(np.log(A[0])-logsumexp((g[None,:]-C)/e,axis=1))
            g=e*(np.log(B[0])-logsumexp((f[:,None]-C)/e,axis=0))
            if i%25==0:
                P=np.exp((f[:,None]+g[None,:]-C)/e)
                if np.sum(np.abs(P.sum(1)-A[0]))<1e-11:break
        ref=np.sum(A[0]*(f-e*np.log(A[0])))+np.sum(B[0]*(g-e*np.log(B[0])))
        assert abs(float(v.item())-ref)<2e-7,(float(v.item()),ref,r)
        print("R214_SINKHORN_AUDIT",json.dumps(dict(eps=e,reference=float(ref),computed=float(v.item()),marginal=r)),flush=True)
    def __call__(self,y):
        with torch.enable_grad():
            z=torch.as_tensor(y,dtype=torch.float64,device="cuda").detach().requires_grad_(True)
            a,b=self.weights(z,self.d)
            with torch.no_grad():
                def run(x,w):
                    v,p,q,r,n=self.solve(x,w,self.schedule,self.kernels,tol=self.cfg.get("sinkhorn_tol",2e-11))
                    self.max_residual=max(self.max_residual,r);self.max_inner=max(self.max_inner,n)
                    return v,p,q
                v,p,q=run(a,b)
                if self.debias:
                    va,pa,qa=run(a,a);vb,pb,qb=run(b,b)
                    v=v-.5*(va+vb);p=p-.5*(pa+qa);q=q-.5*(pb+qb)
            surrogate=(a*p+b*q).sum(-1).mean()
            g,=torch.autograd.grad(surrogate,z)
        self.calls+=1
        if getattr(c.cu,"PHASE","")!="optimization" and (self.calls==1 or self.calls%50==0):
            print("R214_SINKHORN_SOLVER",json.dumps(dict(calls=self.calls,max_marginal_error=self.max_residual,max_inner_iterations=self.max_inner)),flush=True)
        return float(v.mean().cpu()),g.detach().cpu().numpy().reshape(y.shape)
# Time all indispensable method-specific construction, including initial
# prediction used for objective scaling, Q factorization, and GPU kernel setup.
# Fixed data loading, imports, reference hash checks and diagnostic audits excluded.
torch.cuda.synchronize()
prep_start=time.monotonic()
c.cu.PHASE="preparation"
if METHOD=="qvot":
    N=d.size;ix=np.arange(N).reshape(d.shape);rho,_=c.lift(d.ravel(),eps=cfg["eps"])
    ia=[];ja=[];wa=[]
    for axis,weight in enumerate(cfg["graph_weights"]):
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        ii=ix[tuple(left)].ravel();jj=ix[tuple(right)].ravel()
        ia.extend([ii,ii+N]);ja.extend([jj,jj+N]);wa.extend([np.full(ii.size,weight),np.full(ii.size,weight)])
    ia.append(np.arange(N));ja.append(np.arange(N,2*N));wa.append(np.full(N,cfg["cross_weight"]))
    ii=np.concatenate(ia);jj=np.concatenate(ja);ww=np.concatenate(wa)*.5*(rho[ii]+rho[jj])
    diag=np.bincount(np.r_[ii,jj],weights=np.r_[ww,ww],minlength=2*N);kk=np.arange(2*N)
    B=sparse.coo_matrix((np.r_[-ww,-ww,diag],(np.r_[ii,jj,kk],np.r_[jj,ii,kk])),shape=(2*N,2*N)).tocsr()
    assert np.all(ww>0) and np.max(np.abs(np.asarray(B.sum(axis=1))))<1e-12
    solve=factorized(B[:-1,:-1].tocsc())
    c.ref=dict(d=d.ravel(),rho_d=rho,B=B,eps=cfg["eps"],shape=d.shape,solver=solve)
    c.C=lambda y:y
    c.CT=lambda v,shape:np.asarray(v).reshape(shape)
    c.gn_lambda=cfg["alpha"]
    loss=c.qloss
    base=1.
elif METHOD in ("l2","nl2"):
    if METHOD=="l2":
        den=float(np.sum(d*d))
        def loss(y):
            v=y-d;return .5*float(np.sum(v*v))/den,v/den
    else:loss=lambda y:nl_for(y,d)
    c.qloss=loss
    c.gn_lambda=cfg["alpha"]
    base=1.
else:
    y0=c.fine.predict(c.r.exp(p0),need=False)[0]
    if METHOD=="gsot":loss=GraphLoss(cfg)
    elif METHOD=="awi":loss=ForwardAWILoss(cfg)
    elif METHOD=="vuot":loss=AuditedVUOT(d,cfg)
    else:loss=Entropic(cfg)
    base,initial_raw_grad=loss(y0)
    assert np.isfinite(base) and base>0 and np.isfinite(initial_raw_grad).all()
    def normalized_loss(y):
        f,g=loss(y);return f/base,g/base
    c.qloss=normalized_loss
    c.gn_lambda=cfg["alpha"]
torch.cuda.synchronize()
preparation_seconds=time.monotonic()-prep_start
c.cu.PHASE="audit"
if METHOD=="nl2":
    probe=np.random.default_rng(207).normal(size=b.d.shape)+b.d
    f,g=b.nl(probe);ff,gg=nl_for(probe,b.d)
    assert abs(f-ff)<1e-12 and np.allclose(g,gg,rtol=1e-12,atol=1e-12),"native NL2 mismatch"
    (out/"native_nl2_source.txt").write_text(inspect.getsource(b.nl)+"\n"+inspect.getsource(native_nl))
self_f,self_g=loss(d)
assert np.isfinite(self_f) and np.isfinite(self_g).all()
if METHOD in ("qvot","nl2","l2","gsot","vuot"):
    assert abs(self_f)<1e-7 and np.linalg.norm(self_g)<1e-6
if METHOD=="vuot":
    check=solver_audit(None)
    assert check["adjoint_dot"]<1e-10 and check["constant_error"]<.002 and check["reference_rel"]<.002,check
    (out/"solver_audit.json").write_text(json.dumps(check,indent=2))
if METHOD=="entropy":loss.audit()
def tolerance_audit(y,tag):
    requested=cfg["sinkhorn_tol"]
    torch.cuda.synchronize();v,g=loss(y);torch.cuda.synchronize()
    try:
        cfg["sinkhorn_tol"]=2e-11
        vr,gr=loss(y)
    finally:cfg["sinkhorn_tol"]=requested
    row=dict(tag=tag,tolerance=requested,reference_tolerance=2e-11,value=float(v),reference_value=float(vr),relative_value_error=float(abs(v-vr)/max(abs(vr),1e-30)),relative_gradient_error=float(np.linalg.norm(g-gr)/max(np.linalg.norm(gr),1e-30)))
    (out/("tolerance_"+tag+".json")).write_text(json.dumps(row,indent=2))
    print("R228_TOLERANCE",json.dumps(row),flush=True)
    assert row["relative_value_error"]<=1e-6 and row["relative_gradient_error"]<=1e-3,row
print("R208_DATA_AND_LOSS_GATE",json.dumps(dict(method=METHOD,config=cfg,loss_divisor=base,self_value=self_f,self_grad=float(np.linalg.norm(self_g)),data_sha256=hashlib.sha256(d.tobytes()).hexdigest())),flush=True)
n=c.n;fixed=source_mode=="fixed";ab=true_ab.copy();assert fixed
lo=np.r_[np.full(n,1.5*ratio),ab if fixed else [-1.,-1.]]
hi=np.r_[np.full(n,2.6*ratio),ab if fixed else [1.,1.]]
span=hi-lo
scale=np.ones(p0.size);scale[-2:]=1.
z0=p0/scale;zl=lo/scale;zh=hi/scale
assert np.array_equal(p0[:n].reshape(c.shape),initial) and np.array_equal(p0[-2:],true_ab) and fixed
print("R233_INITIAL",json.dumps(dict(config=cfg,velocity_m_s=1000*bg,source_initial=p0[-2:].tolist(),model_sha256=hashlib.sha256(p0.tobytes()).hexdigest(),outer=0)),flush=True)
restore=install("lazy_graph_borrow")
def active_branch(y):
    # Only the hard common-shift mapping has active-peak branches.
    if METHOD!="entropy" or cfg.get("smooth_p"):
        return np.zeros(1,dtype=int),np.ones(1,dtype=int)
    with torch.no_grad():
        zz=loss.normalize(torch.as_tensor(y,dtype=torch.float64,device="cuda"))
        ww=loss.normalize(loss.d)
        v=torch.cat((zz,ww),dim=-1)
        ids=v.abs().argmax(dim=-1,keepdim=True)
        signs=torch.gather(v,-1,ids).sign()
        return ids.cpu().numpy(),signs.cpu().numpy()
def data_fd(y,seed,gate=True,tag=""):
    if METHOD=="vuot":
        err,details=fd_audit(loss,y,seed)
        (out/("vuot_fd_"+str(seed)+"_"+tag+".json")).write_text(json.dumps(details,indent=2))
        assert err<.05,err
        return err
    f,g=c.qloss(y);records=[];best=[]
    for direction_seed in (seed,seed+1009,seed+2017):
        h=np.random.default_rng(direction_seed).normal(size=y.shape)
        h*=np.linalg.norm(y)/np.linalg.norm(h)
        ad=float(np.sum(g*h));trials=[]
        center=active_branch(y)
        for e in (3e-4,1e-4,3e-5,1e-5,3e-6,1e-6,3e-7,1e-7):
            yp=y+e*h;ym=y-e*h
            fp=c.qloss(yp)[0];fm=c.qloss(ym)[0]
            fd=(fp-fm)/(2*e)
            plus=active_branch(yp);minus=active_branch(ym)
            changed=int(np.count_nonzero((center[0]!=plus[0])|(center[0]!=minus[0])|(center[1]!=plus[1])|(center[1]!=minus[1])))
            eligible=bool(cfg.get("smooth_p")) or changed==0
            er=float(abs(fd-ad)/max(abs(fd),abs(ad),1e-12))
            trials.append(dict(h=e,fd=float(fd),ad=ad,error=er,active_peak_changes=changed,eligible=eligible,plus=float(fp),minus=float(fm)))
        valid=[r["error"] for r in trials if r["eligible"]]
        v=min(valid) if valid else None
        records.append(dict(seed=direction_seed,best=v,trials=trials))
        best.append(v)
    result=dict(tag=tag,seed=seed,records=records,passed=all(v is not None and v<(2e-4 if METHOD in ("qvot","nl2","l2") else .02) for v in best))
    (out/("fd_"+str(seed)+"_"+tag+".json")).write_text(json.dumps(result,indent=2))
    print("R217_FD",json.dumps(result),flush=True)
    if gate:assert result["passed"],best
    return max(best) if all(v is not None for v in best) else float("inf")
def model_fd_at(p,seed,tag):
    _,gg,_=c.obj(p,True);records=[]
    for s in (seed,seed+1009):
        h=np.random.default_rng(s).normal(size=p.size)
        h[(p<=lo+1e-8)|(p>=hi-1e-8)]=0.
        h/=np.linalg.norm(h);ad=float(gg@h);trials=[]
        for e in (1e-4,3e-5,1e-5,3e-6,1e-6):
            if np.any(p+e*h>hi) or np.any(p-e*h<lo) or np.any(p+e*h<lo) or np.any(p-e*h>hi):continue
            fp=c.obj(p+e*h);fm=c.obj(p-e*h);fd=(fp-fm)/(2*e)
            trials.append(dict(h=e,ad=ad,fd=float(fd),error=float(abs(fd-ad)/max(abs(fd),abs(ad),1e-12))))
        records.append(dict(seed=s,trials=trials,best=min((t["error"] for t in trials),default=float("inf"))))
    print("R217_MODEL_FD",json.dumps(dict(tag=tag,records=records)),flush=True)
    (out/("model_fd_"+tag+".json")).write_text(json.dumps(records,indent=2))
    if tag!="endpoint": assert max(x["best"] for x in records)<(.05 if METHOD=="vuot" else .02),records
    return max(x["best"] for x in records)
def snapshot(p,path):
    np.savez_compressed(path,p=p,model=p[:n].reshape(c.shape),truth=c.truth,initial=p0[:n].reshape(c.shape))
snapshot(p0,out/"iter0.npz")
try:
    c.cu.PHASE="initial_objective"
    torch.cuda.synchronize()
    initial_start=time.monotonic()
    f0,g0,cache=c.obj(p0,True)
    torch.cuda.synchronize()
    initial_objective_seconds=time.monotonic()-initial_start
    assert np.isfinite(f0) and f0>0 and np.isfinite(g0).all() and cache[0].shape==d.shape
    c.cu.PHASE="audit"
    fd_data=data_fd(cache[0],196,tag="initial")
    if METHOD=="entropy":tolerance_audit(cache[0],"initial")
    del cache
    if METHOD=="vuot":
        old=loss.tol;loss.tol=min(old,2e-6)
        try:fd_model=model_fd_at(p0,153,"initial")
        finally:loss.tol=old
    else:fd_model=model_fd_at(p0,153,"initial")
    if METHOD in ("qvot","nl2","l2"):assert fd_model<2e-4,fd_model
    print("R208_GATE",case,json.dumps(dict(data_fd=fd_data,model_fd=fd_model,objective=f0)),flush=True)
    def pg(p,g):
        a=g.copy();a[((p<=lo+1e-10)&(g>0))|((p>=hi-1e-10)&(g<0))]=0
        return float(np.linalg.norm(span*a,np.inf))
    solver=__import__("json").loads(os.environ["R289S_SOLVER"])
    if solver.get("precondition",0):
        from scipy.ndimage import gaussian_filter
        mag=gaussian_filter(np.abs(g0[:n]).reshape(c.shape),solver["precondition"])
        floor=max(float(np.percentile(mag,20)),1e-14)
        scale[:n]=np.clip(np.sqrt(max(float(np.median(mag)),floor)/np.maximum(mag,floor)),.25,4.).ravel()
    z0=p0/scale;zl=lo/scale;zh=hi/scale
    np.save(out/"coordinate_scale.npy",scale)
    init_pg=max(pg(p0,g0),1e-30)
    class Stop(Exception):pass
    hist=[];accepted=[];evals=0;stable=0
    last=(p0.copy(),float(f0),g0.copy());cache=[z0.copy(),float(f0),g0.copy()]
    excluded_reporting_seconds=0.
    first_convergence_step=None
    def fun(z):
        global evals
        if not np.array_equal(z,cache[0]):
            p=scale*z
            if evals>=budget:raise Stop("evaluation_budget_"+str(budget))
            f,g,aux=c.obj(p,True);del aux
            assert np.isfinite(f) and np.isfinite(g).all()
            evals+=1;cache[:]=[z.copy(),float(f),g.copy()]
        return cache[1]/f0,scale*cache[2]/f0
    def cb(z):
        global last,stable,excluded_reporting_seconds,first_convergence_step
        fun(z);p=scale*z;f,g=cache[1:];rp=pg(p,g)/init_pg;dec=abs(last[1]-f)/max(abs(last[1]),1e-30)
        stable=stable+1 if rp<=1e-5 and dec<=1e-4 else 0
        last=(p.copy(),f,g.copy())
        accepted.append(p.copy())
        row=dict(alpha=float(c.gn_lambda),evaluations=evals,step=len(hist)+1,objective=f,projected_gradient_relative=rp,relative_objective_change=dec,consecutive=stable,optimization_elapsed_seconds=time.monotonic()-t0-excluded_reporting_seconds)
        hist.append(row)
        if stable>=5 and first_convergence_step is None:first_convergence_step=len(hist)
        if len(hist)%50==0:
            tick=time.monotonic()
            snapshot(p,out/("iter"+str(len(hist))+".npz"))
            np.savez_compressed(out/"accepted_models_partial.tmp.npz",p=np.stack(accepted))
            os.replace(out/"accepted_models_partial.tmp.npz",out/"accepted_models_partial.npz")
            (out/"history_partial.tmp.json").write_text(json.dumps(hist,indent=2))
            os.replace(out/"history_partial.tmp.json",out/"history_partial.json")
            excluded_reporting_seconds+=time.monotonic()-tick
        if len(hist)%25==0:
            tick=time.monotonic()
            print("R233_STEP",METHOD,json.dumps(row),flush=True)
            excluded_reporting_seconds+=time.monotonic()-tick
        if len(hist)>=target:raise Stop("iteration_budget_"+str(target))
        if evals>=budget:raise Stop("evaluation_budget_"+str(budget))
    if METHOD=="entropy":
        loss.calls=0;loss.max_residual=0.;loss.max_inner=0
    if METHOD=="vuot":
        loss.worst_gap=0.;loss.worst_residual=0.;loss.worst_constraint=0.;loss.max_inner_iterations=0
    c.cu.PHASE="optimization"
    torch.cuda.synchronize()
    t0=time.monotonic()
    tv_schedule=solver.get("tv_schedule")
    if tv_schedule is None:
        try:
            res=minimize(fun,z0,jac=True,method="L-BFGS-B",bounds=list(zip(zl,zh)),callback=cb,options=dict(maxiter=target,maxfun=budget,ftol=0.,gtol=0.,maxls=int(solver.get("maxls",20)),maxcor=int(solver.get("maxcor",100))))
            status="native_stop:"+str(res.message)
        except Stop as exc:status=str(exc)
    else:
        assert target==300 and len(tv_schedule)==3 and all(a>0 for a in tv_schedule)
        base_alpha=float(c.gn_lambda);stage_records=[]
        for si,am in enumerate(tv_schedule):
            c.gn_lambda=base_alpha*float(am)
            pstart=last[0].copy();zstart=pstart/scale
            cache[:]=[None,None,None]
            stable=0
            # Refresh objective and derivative under the new TV coefficient, charge this call.
            fun(zstart)
            last=(pstart.copy(),cache[1],cache[2].copy())
            init_pg=max(pg(pstart,cache[2]),1e-30)
            start_iter=len(hist);start_evals=evals
            try:
                res=minimize(fun,zstart,jac=True,method="L-BFGS-B",bounds=list(zip(zl,zh)),callback=cb,options=dict(maxiter=100,maxfun=budget-evals,ftol=0.,gtol=0.,maxls=int(solver.get("maxls",20)),maxcor=int(solver.get("maxcor",100))))
                status="native_stop:"+str(res.message)
            except Stop as exc:status=str(exc)
            stage_records.append(dict(stage=si+1,alpha=float(c.gn_lambda),iterations=len(hist)-start_iter,evaluations=evals-start_evals+1,stop=status))
            (out/"tv_stages.json").write_text(json.dumps(stage_records,indent=2))
            if evals>=budget:break
        status="staged_tv:"+status
    torch.cuda.synchronize()
    optimization_seconds=time.monotonic()-t0-excluded_reporting_seconds
    total_compute_seconds=preparation_seconds+initial_objective_seconds+optimization_seconds
    assert hist and evals<=budget and len(hist)<=target
    p,f,g=last
    c.cu.PHASE="reporting"
    snapshot(p,out/"final.npz")
    np.savez_compressed(out/"accepted_models.npz",p=np.stack(accepted))
    for row,pp in zip(hist,accepted):
        row.update(center_m_s=1000*float(pp[:n].reshape(c.shape)[c.shape[0]//2,c.shape[1]//2]),**c.diagnostics(pp[:n].reshape(c.shape),pp))
        if row["step"]%50==0:snapshot(pp,out/("iter"+str(row["step"])+".npz"))
    (out/"history.json").write_text(json.dumps(hist,indent=2))
    (out/"accepted_models_partial.npz").unlink(missing_ok=True)
    (out/"history_partial.json").unlink(missing_ok=True)
    if METHOD=="vuot":
        (out/"optimization_solver_stats.json").write_text(json.dumps(dict(max_gap=loss.worst_gap,max_residual=loss.worst_residual,max_dual_constraint=loss.worst_constraint,max_inner_iterations=loss.max_inner_iterations),indent=2))
    if METHOD=="entropy":
        (out/"optimization_solver_stats.json").write_text(json.dumps(dict(calls=loss.calls,max_marginal_error=loss.max_residual,max_inner_iterations=loss.max_inner),indent=2))
    y=c.fine.predict(c.r.exp(p),need=False)[0]
    c.cu.PHASE="audit"
    if METHOD=="entropy":tolerance_audit(y,"endpoint")
    endpoint=data_fd(y,197,tag="endpoint")
    if METHOD=="vuot":
        old=loss.tol;loss.tol=min(old,2e-6)
        try:endpoint_model_fd=model_fd_at(p,218,"endpoint")
        finally:loss.tol=old
    else:endpoint_model_fd=model_fd_at(p,218,"endpoint")
    # Legacy model FD value is mandatory evidence; independent same-threshold endpoint audit runs on every case.
finally:
    restore()
# Retained post-fit immutable receipt. No held/test observations are available to this process.
_lock_fit_summary=dict(method=METHOD,config=cfg,dataset=meta["dataset"],stage=stage,
   alpha=c.gn_lambda,outer_iterations=len(hist),evaluations=evals,total_optimizer_evaluations=evals+1,
   last_accepted_evaluations=hist[-1]["evaluations"],stop=status,objective=float(f),
   converged_at_endpoint=bool(stable>=5),first_practical_convergence_step=first_convergence_step,
   data_fd=float(fd_data),model_fd=float(fd_model),endpoint_data_fd=float(endpoint),endpoint_model_fd=float(endpoint_model_fd),
   optimization_seconds=float(optimization_seconds),preparation_seconds=float(preparation_seconds),
   initial_objective_seconds=float(initial_objective_seconds),excluded_reporting_seconds=float(excluded_reporting_seconds),
   total_compute_seconds=float(total_compute_seconds))
(out/"fit_receipt.json").write_text(json.dumps(_lock_fit_summary,indent=2,allow_nan=False)+"\n")
