"""R241 direct two-parameter inversion. No loss surface, no gain perturbation."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
import circle_single_grid as c
from accelerate import install
torch.cuda.set_per_process_memory_fraction(.18)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
out=Path(os.environ["R136_OUT"]);out.mkdir(parents=True,exist_ok=True)
def surface_grid(fac,shots,receivers):
    g=c.c.Grid(fac,shots,receivers)
    g.rz=np.full(len(receivers),g.a+fac,dtype=int)
    g.rx=np.asarray(receivers,dtype=int)*fac+g.a
    return g
def surface_activate(g,shots):
    shots=tuple(shots);gate=c.cu.gate
    gate.fac=g.fac;gate.nz=g.nz;gate.nx=g.nx;gate.a=g.a;gate.dt=g.dt;gate.h=g.h;gate.nt=g.nt;gate.sig=g.sig
    gate.sz=np.full(len(shots),g.a+g.fac,dtype=int)
    # Persist index tensors for the entire CUDA graph lifetime.
    if not hasattr(g,"_surface_indices"):g._surface_indices={}
    if shots not in g._surface_indices:
        g._surface_indices[shots]=(torch.as_tensor(np.asarray(shots)*g.fac+g.a,dtype=torch.long,device="cuda"),torch.as_tensor(g.rx,dtype=torch.long,device="cuda"))
    gate.sx,gate.rx=g._surface_indices[shots];gate.rz=g.rz;gate.ts=g.ts
    if not hasattr(g,"_cuda_instances"):g._cuda_instances={}
    if shots not in g._cuda_instances:g._cuda_instances[shots]=gate.GPU()
    return g._cuda_instances[shots]
c.cu.activate=surface_activate
def cfl_check(grid):
    cfl=3000*float(grid.dt)/float(grid.h)
    assert cfl<np.sqrt(3/8),(cfl,grid.dt,grid.h)
    print("R232_CFL",json.dumps(dict(dt=float(grid.dt),h=float(grid.h),cfl=cfl)),flush=True)

# Parameter units: m for depth, km/s for speed contrast.
truth=np.array([80.,150.,.4,.3]); scales=np.array([10.,10.,.1,.1]); ell=5.
shots=(19,); receivers=tuple(range(5,34,2))
def model(q,fac):
    z=np.arange(29*fac+1)*10./fac
    v=2.+.5*q[2]*(1+np.tanh((z-q[0])/ell))+.5*q[3]*(1+np.tanh((z-q[1])/ell))
    return np.broadcast_to(v[:,None],(29*fac+1,39*fac+1)).copy()
def parameter(q):return np.r_[model(q,2).ravel(),0.,0.]
c.truth=model(truth,2)
assert c.truth.shape==c.shape



import sys,inspect
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.optimize import minimize
from skimage.metrics import structural_similarity
from paper_vuot import PaperVUOT
FROZEN={k:{} for k in ("nl2","gsot","vuot","qvvw2")} 
METHOD=os.environ['R288E_METHOD']
assert METHOD in ("nl2","gsot","vuot","qvvw2")
cfg=FROZEN[METHOD].copy()
cfg.pop("alpha",None)
cfg.update(json.loads(os.environ["R288E_CFG"]))
solver=cfg.pop("solver",{"maxcor":10,"maxls":20})
scales=np.array(solver.get("scales",[10.,10.,.1,.1]),dtype=float)
assert scales.shape==(4,) and np.all(scales>0)
assert solver["maxcor"] in (3,5,10,20,40,80) and solver["maxls"] in (20,40,60)
if METHOD=="awi":assert cfg["direction"]=="forward" and cfg["weight"]=="gaussian" and cfg["norm"]=="none"
# Same data term as R232; no model penalty. All six use identical reduced
# coordinate scales and the same bounded quasi-Newton optimizer.
archive=Path(os.environ["R288E_ARCHIVE"])
selection=json.loads(Path(os.environ["R288E_SELECTION"]).read_text())
assert selection["passed"] and selection["selected"]["passed"]
assert hashlib.sha256(archive.read_bytes()).hexdigest()==selection["source_sha256"]
# Preserve the R249 no-zero receiver mask. Use the full observed time interval.
qsel=selection['selected'];fac=int(qsel['fac']);ref=int(qsel['ref'])
(out/'selected_window.json').write_text(json.dumps(qsel,indent=2))
print('R288E_PHYSICAL_WINDOW',json.dumps(qsel),flush=True)
assert fac==6 and ref==12
a=np.load(archive);ri=np.asarray(qsel["receivers"],dtype=int);ti=np.asarray(qsel["samples"],dtype=int)
assert np.array_equal(a["truth_parameters"],truth)
from scipy.signal import butter,sosfiltfilt
stage=os.environ["R288E_STAGE"];assert stage in ("8","10","15","20","full")
times=a["times"][ti];dt_data=float(np.diff(times).mean())
raw_d=a[f"truth_{ref}"][:,ri,:][:,:,ti].copy()
assert raw_d.shape==(1,14,66)
if stage=="full":
    def transform(v):return v.copy()
else:
    sos=butter(4,float(stage),fs=1/dt_data,output="sos")
    # Fixed smooth reflection weighting, not hard truncation: same operator for predicted and observed traces.
    r=np.clip((times-.08)/.06,0.,1.);temporal_weight=.1+.9*.5*(1-np.cos(np.pi*r))
    temporal_weight.setflags(write=False)
    def transform(v,filter_sos=sos,time_weights=temporal_weight):return sosfiltfilt(filter_sos,v,axis=-1)*time_weights[None,None,:]
d=transform(raw_d)
energy_ratio=float(np.linalg.norm(d)/np.linalg.norm(raw_d))
print("R288E_STAGE_DATA",stage,"norm_ratio",energy_ratio,flush=True)
assert np.isfinite(d).all() and energy_ratio>1e-4,"insufficient retained measured signal"
g=surface_grid(fac,shots,receivers);c.fine=g;cfl_check(g)
assert np.allclose(np.asarray(g.ts)*g.dt,a["times"],rtol=0,atol=1e-12)
RMS=float(np.sqrt(np.mean(d*d)));dt=float(np.diff(a["times"][ti]).mean())
q0=a["initial_parameters"].copy();u0=q0/scales
lo=np.array([45.,140.,.05,.05])/scales;hi=np.array([135.,245.,.6,.4])/scales
assert np.all(lo<u0) and np.all(u0<hi) and np.all(lo<truth/scales) and np.all(truth/scales<hi)
if os.environ["R288E_PREV"]:
    prev=Path(os.environ["R288E_PREV"])
    assert (prev/"exit_code").read_text().strip()=="0"
    previous=json.loads((prev/"summary.json").read_text())
    assert previous["method"]==METHOD and previous["endpoint_audit"] and previous["initial_audit"] and previous["config"]==cfg
    assert previous["frequency_stage"]=={"10":"8","15":"10","20":"15","full":"20"}[stage]
    u0=np.asarray(previous["final_parameters"],dtype=float)/scales
assert np.isfinite(u0).all() and np.all(u0>=lo-1e-12) and np.all(u0<=hi+1e-12)
u0=np.clip(u0,lo,hi);stage_q0=u0*scales
receiver_x_m=np.asarray(receivers)[ri]*10;sample_times_s=a["times"][ti]
nforward=0
def predict(u):
    global nforward,last_raw
    p=np.r_[model(np.asarray(u)*scales,6).ravel(),0.,0.]
    last_raw=np.asarray(g.predict(p,need=False)[0]).copy()[:,ri,:][:,:,ti]
    y=transform(last_raw)
    nforward+=1
    assert y.shape==d.shape and np.isfinite(y).all()
    return y
def rel(y,z):return float(np.linalg.norm(y-z)/np.linalg.norm(z))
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
            limit=60000 if final else 40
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

restore=install("lazy_graph_borrow")
try:
    c.cu.PHASE="preparation"
    start=time.monotonic()
    # Keep method-specific data calibrations tied to the original shared initial model, not the continuation endpoint.
    y0=predict(q0/scales)
    for qq,key in ((truth,"truth"),(q0,"initial")):
        assert rel(predict(qq/scales),transform(a[f"{key}_{fac}"][:,ri,:][:,:,ti]))<1e-8
    stage_y0=predict(u0)
    if METHOD=="qvvw2":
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
        c.gn_lambda=0.
        loss=c.qloss
    elif METHOD=="nl2":loss=lambda y:nl_for(y,d)
    elif METHOD=="gsot":loss=GraphLoss(cfg)
    elif METHOD=="awi":loss=ForwardAWILoss(cfg)
    elif METHOD=="vuot":loss=AuditedVUOT(d,cfg)
    else:loss=Entropic(cfg)
    f0,g0=loss(y0)
    assert np.isfinite(f0) and f0>0 and np.isfinite(g0).all()
    base=float(f0)
    prep=time.monotonic()-start
    c.cu.PHASE="audit"
    fs,gs=loss(d)
    assert np.isfinite(fs) and np.isfinite(gs).all()
    if METHOD in ("qvvw2","nl2","gsot","vuot"):assert abs(fs)<1e-7 and np.linalg.norm(gs)<1e-6,(fs,np.linalg.norm(gs))
    if METHOD=="entropy":loss.audit()
    if METHOD=="vuot":
        check=solver_audit(None)
        (out/"solver_audit.json").write_text(json.dumps(check,indent=2))
        assert check["adjoint_dot"]<1e-10 and check["constant_error"]<.002 and check["reference_rel"]<.002,check
    def evaluate(u,step=.0001):
        global evaluation_raw
        y=predict(u);evaluation_raw=last_raw.copy();f,dy=loss(y)
        cols=[]
        for k in range(4):
            e=np.zeros(4);e[k]=step
            cols.append((predict(u+e)-predict(u-e))/(2*step))
        grad=np.array([np.sum(dy*j) for j in cols])/base
        assert np.isfinite(f) and np.isfinite(grad).all()
        return float(f/base),grad,y
    audit_reference=None
    def audit(u,tag):
        global audit_reference
        c.cu.PHASE="audit"
        oldtol=loss.tol if METHOD=="vuot" else None
        if METHOD=="vuot":loss.tol=min(oldtol,2e-8)
        try:
            f,gg,y=evaluate(u);_,gh,_=evaluate(u,.00005)
            if audit_reference is None:audit_reference=max(float(np.linalg.norm(gg)),float(np.linalg.norm(gh)),1e-12)
            abs_tol=1e-6*audit_reference
            rows=[]
            for e in np.eye(4):
                ad=float(gg@e);trials=[]
                for h in (.01,.003,.001,.0003,.0001,.00003):
                    fp=loss(predict(u+h*e))[0]/base;fm=loss(predict(u-h*e))[0]/base
                    fd=float((fp-fm)/(2*h))
                    trials.append(dict(h=h,fd=fd,ad=ad,error=abs(fd-ad)/max(abs(fd),abs(ad),1e-12),absolute_error=abs(fd-ad),accepted=bool(abs(fd-ad)<=abs_tol+.02*max(abs(fd),abs(ad)))))
                rows.append(dict(trials=trials,best=min(t["error"] for t in trials),accepted=any(t["accepted"] for t in trials)))
            thresh=.02
            jac_error=float(np.linalg.norm(gg-gh)/max(np.linalg.norm(gg),np.linalg.norm(gh),1e-8))
            result=dict(tag=tag,method=METHOD,gradient=gg.tolist(),half_step_gradient=gh.tolist(),jacobian_step_error=jac_error,rows=rows,absolute_tolerance=abs_tol,jacobian_absolute_error=float(np.linalg.norm(gg-gh)),passed=bool(np.linalg.norm(gg-gh)<=abs_tol+.02*max(np.linalg.norm(gg),np.linalg.norm(gh)) and all(r["accepted"] for r in rows)))
            (out/("audit_"+tag+".json")).write_text(json.dumps(result,indent=2))
            print("R241_AUDIT",json.dumps(result),flush=True)
            return result
        finally:
            if METHOD=="vuot":loss.tol=oldtol
    # Audit against a fixed reference gradient at the common original model, never a tiny near-stationary gradient.
    original_audit=audit(q0/scales,"original")
    assert original_audit["passed"],"common-original gradient gate"
    mt=model(truth,2)
    def diagnostics(u,y,raw):
        mm=model(np.asarray(u)*scales,2)
        return dict(relative_l2=rel(mm,mt),rmse_m_s=float(1000*np.sqrt(np.mean((mm-mt)**2))),ssim=float(structural_similarity(mt,mm,data_range=.7)),stage_waveform_error=rel(y,d),full_waveform_error=rel(raw,raw_d))
    track=os.environ["R288E_TRACK"]
    trials=[];scan_calls=0;scan_seconds=0.
    if stage==track.split('_')[0]:
        tscan=time.monotonic();before=nforward
        def trial(q):
            val=float(loss(predict(q/scales))[0]/base)
            assert np.isfinite(val)
            trials.append(dict(parameters=q.tolist(),objective=val))
        trial(u0*scales)
        for depth in np.linspace(lo[1]*scales[1],hi[1]*scales[1],25):
            for dv in ([u0[2]*scales[2]] if track.endswith('depth') else np.linspace(.07,.58,6)):
                for db in ([u0[3]*scales[3]] if track.endswith('depth') else np.linspace(.065,.385,4)):
                    trial(np.array([u0[0]*scales[0],depth,dv,db]))
        u0=np.clip(np.array(min(trials,key=lambda t:t['objective'])['parameters'])/scales,lo,hi)
        scan_calls=nforward-before;scan_seconds=time.monotonic()-tscan
    stage_q0=u0*scales;stage_y0=predict(u0)
    (out/"block_scan.json").write_text(json.dumps(dict(trials=trials,seconds=scan_seconds,forward_calls=scan_calls),indent=2))
    ai=audit(u0,"initial")
    assert ai["passed"],"initial reduced gradient gate"
    c.cu.PHASE="optimization"
    history=[];evaluation_history=[];cache=None;evals=0;best=u0.copy()
    class Budget(Exception):pass
    def fun(u):
        global cache,evals
        if cache is None or not np.array_equal(u,cache[0]):
            if evals>=160:raise Budget()
            f,gg,y=evaluate(u)
            evals+=1;metrics=diagnostics(u,y,evaluation_raw);cache=(u.copy(),f,gg,metrics)
            erow=dict(evaluation=evals,parameters=(u*scales).tolist(),objective=f,gradient_norm=float(np.linalg.norm(gg)),**metrics)
            evaluation_history.append(erow)
            (out/"evaluation_history.json").write_text(json.dumps(evaluation_history,indent=2))
        return cache[1],cache[2]
    def cb(u):
        global best
        f,gg=fun(u);best=u.copy()
        row=dict(iteration=len(history)+1,evaluations=evals,parameters=(u*scales).tolist(),objective=f,gradient_norm=float(np.linalg.norm(gg)),**cache[3])
        row.update(forward_calls=nforward-nf,elapsed_s=time.monotonic()-start)
        history.append(row)
        np.savez_compressed(out/("accepted_%03d.npz"%len(history)),model=1000*model(u*scales,2),raw=evaluation_raw.copy(),gradient=gg)
        (out/"history.json").write_text(json.dumps(history,indent=2))
        print("R241_STEP",METHOD,json.dumps(row),flush=True)
    start=time.monotonic();nf=nforward
    fstart,gstart=fun(u0)
    (out/"iteration_zero.json").write_text(json.dumps(dict(iteration=0,evaluations=evals,parameters=(u0*scales).tolist(),objective=fstart,gradient_norm=float(np.linalg.norm(gstart)),**cache[3]),indent=2))
    (out/"history.json").write_text("[]")
    try:
        res=minimize(fun,u0,jac=True,method="L-BFGS-B",bounds=list(zip(lo,hi)),callback=cb,options=dict(maxiter=50,maxfun=160,ftol=1e-13,gtol=1e-9,maxls=solver["maxls"],maxcor=solver["maxcor"]))
        u=res.x.copy();stop=str(res.message);success=bool(res.success)
    except Budget:
        u=best.copy();stop="objective evaluation cap";success=False
    elapsed=time.monotonic()-start;forward_calls=nforward-nf
    qend=u*scales;y=predict(u);m=model(qend,2);m0=model(q0,2);mt=model(truth,2)
    ff=float(loss(y)[0]/base)
    np.savez_compressed(out/"final.npz",model=m*1000,initial=m0*1000,truth=mt*1000,initial_parameters=q0,final_parameters=qend,truth_parameters=truth,prediction=y,initial_prediction=y0,stage_initial_prediction=stage_y0,stage_initial_parameters=stage_q0,observation=d,x_m=np.arange(m.shape[1])*5,z_m=np.arange(m.shape[0])*5,sample_times_s=sample_times_s,receiver_x_m=receiver_x_m)
    def stats(m):return dict(rmse_m_s=float(1000*np.sqrt(np.mean((m-mt)**2))),ssim=float(structural_similarity(mt,m,data_range=.7)))
    row=dict(method=METHOD,config=cfg,initial_parameters=q0.tolist(),final_parameters=qend.tolist(),truth_parameters=truth.tolist(),depth_errors_m=np.abs(qend[:2]-truth[:2]).tolist(),layer_velocities_m_s=(1000*(2+np.cumsum(qend[2:]))).tolist(),initial=stats(m0),**stats(m),initial_waveform_error=rel(y0,d),waveform_error=rel(y,d),iterations=len(history),evaluations=evals,optimization_forward_calls=forward_calls,preparation_seconds=prep,optimization_seconds=elapsed,objective_relative=ff,stop=stop,optimizer_success=success,initial_audit=ai["passed"],data_sha256=hashlib.sha256(d.tobytes()).hexdigest())
    (out/"summary.json").write_text(json.dumps(row,indent=2))
    ae=audit(u,"endpoint");row["endpoint_audit"]=ae["passed"]
    if METHOD=="vuot":row["inner_solver"]=dict(max_gap=loss.worst_gap,max_residual=loss.worst_residual,max_constraint=loss.worst_constraint,max_iterations=loss.max_inner_iterations)
    if METHOD=="entropy":row["inner_solver"]=dict(max_marginal_error=loss.max_residual,max_iterations=loss.max_inner)
    (out/"summary.json").write_text(json.dumps(row,indent=2))
    # Full nonzero-offset waveform diagnostic is not used to select the endpoint.
    full_ref=a[f"truth_{ref}"][:,ri,:]
    full_initial=a[f"initial_{fac}"][:,ri,:]
    full_final=np.asarray(g.predict(np.r_[model(qend,fac).ravel(),0.,0.],need=False)[0]).copy()[:,ri,:]
    row.update(full_initial_waveform_error=rel(full_initial,full_ref),full_waveform_error=rel(full_final,full_ref),frequency_stage=stage,stage_initial_parameters=stage_q0.tolist(),stage_initial_waveform_error=rel(stage_y0,d),stage_initial=stats(model(stage_q0,2)),retained_norm_ratio=energy_ratio,block_scan_calls=scan_calls,block_scan_seconds=scan_seconds,track=os.environ["R288E_TRACK"],solver=solver,max_iterations=50,max_evaluations=160,total_counted_predict_calls=nforward,original_audit=original_audit["passed"])
    (out/"summary.json").write_text(json.dumps(row,indent=2))
    print("R241_RESULT",json.dumps(row),flush=True)
    assert ae["passed"],"endpoint gradient audit failed; result retained but not certified"
finally:restore()
