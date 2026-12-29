"""Bounded elastic refinement, fixed R231 graph and original pilot observations."""
import os, sys, time, json, hashlib, inspect
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
from scipy.optimize import minimize
from qvvw2.core import lift, frozen_objective_grad, normalized_l2_objective_grad
OUT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path("elastic-results").resolve()
OUT.mkdir(parents=True,exist_ok=True)
def log(event, **kw):
    row={"event":event,**kw}
    print("ELASTIC_CIRCLE "+json.dumps(row,allow_nan=False),flush=True)
    with (OUT/"events.jsonl").open("a") as f: f.write(json.dumps(row,allow_nan=False)+"\n")
def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
SHAPE=(59,79); EPS=.6; WEIGHTS=(.2,1.,8.,.2); CROSS=.25
# Four axes: shot, receiver, time, physical component. Original shot/receiver/time
# and polarity weights, one positive component edge at each matching sample.
def setup(d):
    n=d.size; ix=np.arange(n).reshape(d.shape); rho,_=lift(d.ravel(),EPS)
    ia=[];ja=[];wa=[]
    for axis,w in enumerate(WEIGHTS):
        i=[slice(None)]*4;j=i.copy();i[axis]=slice(None,-1);j[axis]=slice(1,None)
        x=ix[tuple(i)].ravel();y=ix[tuple(j)].ravel()
        ia.extend([x,x+n]);ja.extend([y,y+n]);wa.extend([np.full(x.size,w)]*2)
    ia.append(np.arange(n));ja.append(np.arange(n,2*n));wa.append(np.full(n,CROSS))
    i=np.concatenate(ia);j=np.concatenate(ja);w=np.concatenate(wa)*.5*(rho[i]+rho[j])
    q=np.arange(2*n);diag=np.bincount(np.r_[i,j],weights=np.r_[w,w],minlength=2*n)
    B=sp.coo_matrix((np.r_[-w,-w,diag],(np.r_[i,j,q],np.r_[j,i,q])),shape=(2*n,2*n)).tocsr()
    assert np.all(w>0) and np.max(np.abs(np.asarray(B.sum(axis=1))))<1e-12
    t=time.monotonic();solve=factorized(B[:-1,:-1].tocsc())
    return dict(d=d.ravel(),rho_d=rho,B=B,eps=EPS,shape=d.shape,solver=solve),time.monotonic()-t
def data_audit(d,y,ref):
    f,g=frozen_objective_grad(y.ravel(),ref)
    f2,g2=frozen_objective_grad(2.4*y.ravel(),ref)
    assert abs(f-f2)<=1e-11*max(abs(f),1e-12) and rel(2.4*g2,g)<1e-10
    b=lift(y.ravel(),EPS)[0]-ref["rho_d"];b-=b.mean()
    eta=np.r_[ref["solver"](b[:-1]),0.]
    rr=rel(ref["B"]@eta,b); assert rr<1e-9,rr
    h=np.random.default_rng(20).normal(size=y.size); h*=np.linalg.norm(y)/np.linalg.norm(h)
    ad=float(g@h)
    errs=[]
    for a in [1e-4,3e-5,1e-5,3e-6]:
        fd=(frozen_objective_grad(y.ravel()+a*h,ref)[0]-frozen_objective_grad(y.ravel()-a*h,ref)[0])/(2*a)
        errs.append(abs(fd-ad)/max(abs(fd),abs(ad),1e-14))
    assert min(errs)<2e-4,errs
    log("DATA_GATE",scale_invariant=True,laplacian_residual=rr,relative_fd=min(errs))
if "--graph-only" in sys.argv:
    rng=np.random.default_rng(3); d=rng.normal(size=(2,3,9,2)); y=d+.2*rng.normal(size=d.shape)
    ref,t=setup(d); data_audit(d,y,ref);sys.exit(0)
import torch
import deepwave
from importlib.metadata import version
from torch.nn.functional import interpolate
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available()
DEV=torch.device("cuda"); DTYPE=torch.float64
log("RUNTIME",torch=str(torch.__version__),deepwave=version("deepwave"),gpu=torch.cuda.get_device_name(0),dtype="float64")
# 5 m physical model, 2.5 m propagation grid, .5 ms time step, .0045 s recording.
DX=2.5; DT=.0005; NT=1297; SAMPLE=9
initial=np.stack([np.full(SHAPE,2.),np.full(SHAPE,1.05)])
# 45-degree body force excites both polarizations; fixed source waveform during pilot.
# Old geometry: 5 sources at x=30 m, 14 receivers at x=360 m.
src=np.array([[[int(k/DX),int(30/DX)]] for k in (40,90,140,190,240)],np.int64)
rec=np.tile(np.array([[int(k/DX),int(360/DX)] for k in range(20,281,20)],np.int64)[None],(5,1,1))
tt=np.arange(NT)*DT
w=(1-2*(np.pi*25*(tt-.06))**2)*np.exp(-(np.pi*25*(tt-.06))**2)/np.sqrt(2.)
def wave(p,shot=None,device=DEV,gain=1.,only=None):
    p=p.reshape(2,*SHAPE)
    vx=interpolate(p[None],size=(117,157),mode="bilinear",align_corners=True)[0]*1000
    vp,vs=vx[0],vx[1]
    rho=torch.full_like(vp,2000.)
    assert bool(torch.all(vs>0)) and bool(torch.all(vp.square()>4/3*vs.square()))
    lamb=rho*(vp.square()-2*vs.square());mu=rho*vs.square(); buoy=1/rho
    s=src if shot is None else src[shot:shot+1];r=rec if shot is None else rec[shot:shot+1]
    S=torch.as_tensor(s,device=device);R=torch.as_tensor(r,device=device)
    amp=torch.as_tensor(w,device=device,dtype=DTYPE).repeat(len(s),1,1)*gain
    kw=dict(source_amplitudes_y=amp,source_amplitudes_x=amp,source_locations_y=S,source_locations_x=S,
            pml_freq=25.,pml_width=20,accuracy=4,max_vel=3000.)
    if only in (None,"y"):kw["receiver_locations_y"]=R
    if only in (None,"x"):kw["receiver_locations_x"]=R
    out=deepwave.elastic(lamb,mu,buoy,DX,DT,**kw)
    if hasattr(out,"receiver_amplitudes_y"):
        chans=[getattr(out,"receiver_amplitudes_"+k) for k in ("y","x") if only in (None,k)]
    else:
        # Pinned older 2-D API returns receiver tensors at end. Indexing must
        # agree with independently requested single-channel calls below.
        chans=[out[-2] for _ in [0] if only in (None,"y")]+[out[-1] for _ in [0] if only in (None,"x")]
    for c in chans:
        assert tuple(c.shape)==(len(s),14,NT), (c.shape,only)
    return torch.stack([c[...,::SAMPLE] for c in chans],dim=-1)
def arr(p,device=DEV):return torch.tensor(p,dtype=DTYPE,device=device)
def pred(p,shot=None,device=DEV,gain=1.,only=None):
    with torch.no_grad():return wave(arr(p,device),shot,device,gain,only).cpu().numpy()
# Train exclusively from the verified earlier elastic observations.
PILOT=Path(sys.argv[2]); all_data=np.load(PILOT/"observations.npz")
d=all_data["observed"]
assert sha(d)=="35f8291aa64de5f68283e5c91f905ef2c89077e35cf4cbe3ebf361e4eaaa575c"
assert np.array_equal(all_data["initial"],initial)
assert np.array_equal(all_data["source"],src) and np.array_equal(all_data["receivers"],rec)
del all_data
SOURCE=Path(sys.argv[3]); source=SOURCE/"COARSE_BAND_TV"
pstart=np.load(source/"m_125.npy")
prior=json.loads((source/"history.json").read_text())
if "--fresh-coarse" in sys.argv[4:]:
    assert len(prior)==125 and prior[-1].get("model_sha")==sha(pstart)
    assert pstart.shape==(2,*SHAPE) and np.isfinite(pstart).all()
else:
    assert sha(pstart)=="3c4291175ddc6ad7ee0999a817d781cb16c7827f4a8074f4745b9d276f408f74"
assert [r["step"] for r in prior[:125]]==list(range(1,126))
prior_seconds=prior[124]["seconds"]
log("REFINE_INPUT",observed_sha=sha(d),source_step=125,source_sha=sha(pstart),initial_sha=sha(initial),prior_seconds=prior_seconds)
# exact same source, FP64 forward, and observations with optional symmetric
# low-pass transform of both data and predictions. Complete original samples.
def filt(y,cut):
    if cut is None:return y
    n=y.shape[2];length=2*n
    freq=torch.fft.rfftfreq(length,d=.0045,device=DEV,dtype=DTYPE)
    multiplier=torch.exp(-.5*(freq/cut)**8)[None,None,:,None]
    return torch.fft.irfft(torch.fft.rfft(y,n=length,dim=2)*multiplier,n=length,dim=2)[:,:,:n,:]
def tv(m,alpha):
    dx=torch.nn.functional.pad(2*(m[:,:,1:]-m[:,:,:-1]),(0,1,0,0))
    dz=torch.nn.functional.pad(2*(m[:,1:,:]-m[:,:-1,:]),(0,0,0,1))
    return alpha*(torch.sqrt(dx.square()+dz.square()+.002**2)-.002).mean()
def expand(p,shape):
    return p.reshape(2,*shape) if shape==SHAPE else interpolate(p.reshape(1,2,*shape),size=SHAPE,mode="bilinear",align_corners=True)[0]
def coord(m,shape):
    if shape==SHAPE:return m.copy()
    return interpolate(arr(m)[None],size=shape,mode="bilinear",align_corners=True)[0].cpu().numpy()
def metric_objective(p,shape,cut,ref,alpha,grad=True):
    t=time.monotonic();v=arr(p).reshape(2,*shape).requires_grad_(grad)
    with torch.set_grad_enabled(grad):
        m=expand(v,shape); y=filt(wave(m),cut)
        yy=y.detach().cpu().numpy()
        f,g=frozen_objective_grad(yy.ravel(),ref)
        reg=tv(m,alpha); val=float(f+reg.detach().cpu())
        if grad:
            g=torch.autograd.grad((y*arr(g.reshape(y.shape))).sum()+reg,v)[0].detach().cpu().numpy().ravel()
            assert np.isfinite(g).all()
        else:g=None
    assert np.isfinite(val)
    return val,g,time.monotonic()-t

ref,tm=setup(d);log("STAGE_GRAPH",cutoff=None,filtered_sha=sha(d),seconds=tm,nodes=2*d.size)
data_audit(d,pred(pstart),ref)
def gate(p):
    v,g,_=metric_objective(p,SHAPE,None,ref,.001)
    errs=[]
    for field in range(2):
        h=np.zeros((2,*SHAPE));h[field]=np.random.default_rng(151+field).normal(size=SHAPE)
        h=h.ravel();h/=np.linalg.norm(h);ad=float(g@h)
        ee=[]
        for e in (3e-4,1e-4,3e-5):
            fd=(metric_objective(p+e*h,SHAPE,None,ref,.001,False)[0]-metric_objective(p-e*h,SHAPE,None,ref,.001,False)[0])/(2*e)
            ee.append(abs(fd-ad)/max(abs(fd),abs(ad),1e-14))
        errs.append(min(ee))
    assert v>0 and max(errs)<2e-3,errs
    return v,g,errs
nn=int(np.prod(SHAPE))
lo=np.r_[np.full(nn,1.8),np.full(nn,.8)];hi=np.r_[np.full(nn,3.),np.full(nn,1.5)]

import shutil
class CommonStop(Exception):pass
variants=[("VP225_M100",2.25,100,None)]
for name,mult,maxcor,resume in variants:
    root=OUT/name;root.mkdir(exist_ok=False)
    m=pstart.copy();total=125;hist=[];begin=time.monotonic();elapsed_offset=0.
    np.save(root/"m_125.npy",m)
    if resume is not None:
        old=json.loads((resume/"history.json").read_text())
        assert [r["step"] for r in old]==list(range(126,301))
        for r in old:
            step=r["step"];f=resume/f"m_{step:03}.npy"
            assert sha(np.load(f))==r["model_sha"]
            shutil.copy2(f,root/f.name)
        hist=old;total=300;m=np.load(root/"m_300.npy")
        assert sha(m)=="a515cb0cada9c04fca0feeb6472f327a458013679042010eb7375e309f70b65c"
        elapsed_offset=old[-1]["seconds"]
        (root/"history.json").write_text(json.dumps(hist,indent=2))
    def window(k):
        if k<130:return None
        ix=range(k-4,k+1)
        ej=100*max(abs(hist[i-126]["relative_decrease"]) for i in ix)
        prev=np.load(root/f"m_{k-5:03}.npy")
        den=np.linalg.norm(prev);num=0.
        for i in ix:
            now=np.load(root/f"m_{i:03}.npy");num+=np.linalg.norm(now-prev);prev=now
        em=100*num/den
        return float(ej),float(em)
    count=0
    for k in range(130,total+1):
        a,b=window(k);count=count+1 if a<=1. and b<=.1 else 0
        assert count<20,"Resume trajectory already converged"
    segments=[175,300] if total==125 else [300]
    config=dict(arm=name,offset=125,source_sha=sha(pstart),resume_step=total,resume_sha=sha(m),cutoff=None,alpha=.001,maxcor=maxcor,vp_multiplier=mult,segments=segments,prior_seconds=prior_seconds,stop={"window":5,"objective_pct":1.,"physical_model_pct":.1,"confirmation":20,"cap":600})
    (root/"config.json").write_text(json.dumps(config,indent=2));log("ARM_START",**config)
    stopped=False
    for k,limit in enumerate(segments):
        p0=m.ravel().copy()
        fv,g0,errs=gate(p0)
        gp=np.linalg.norm(g0[:nn]);gs=np.linalg.norm(g0[nn:])
        scale=np.ones(2*nn);scale[:nn]=float(np.clip(mult*np.sqrt(gs/max(gp,1e-30)),.5,12.))
        bounds=list(zip((lo-p0)/scale,(hi-p0)/scale))
        log("MODEL_FD_GATE",arm=name,stage=k+1,cutoff=None,vp=errs[0],vs=errs[1],gradient_norms=[float(gp),float(gs)],scale_vp=float(scale[0]),alpha=.001,maxcor=maxcor)
        cache=[np.zeros_like(p0),fv,g0];evals=0;last=fv;accepted=0;prevp=p0.copy()
        before=time.monotonic()
        if hist:assert abs(hist[-1]["objective"]-fv)<=1e-9*max(fv,1e-12)
        def fun(z):
            global evals
            if not np.array_equal(z,cache[0]):
                val,grad,_=metric_objective(p0+scale*z,SHAPE,None,ref,.001)
                cache[:]=[z.copy(),val,grad];evals+=1
            return cache[1]/fv,scale*cache[2]/fv
        def cb(z):
            global total,last,accepted,prevp,count
            fun(z);p=p0+scale*z;val=cache[1]
            assert val<=last+max(1e-12,1e-8*abs(last)),(name,k,total,val,last)
            total+=1;accepted+=1
            model=p.reshape(2,*SHAPE).copy();assert np.isfinite(model).all()
            fn=root/f"m_{total:03}.npy";np.save(fn,model)
            rec=dict(step=total,stage=k+1,stage_step=accepted,cutoff=None,objective=val,relative_decrease=(last-val)/max(abs(last),1e-30),relative_update=float(np.linalg.norm(p-prevp)/max(np.linalg.norm(prevp),1e-30)),seconds=elapsed_offset+time.monotonic()-begin,evaluations=evals,model_sha=sha(model))
            hist.append(rec);last=val;prevp=p.copy()
            if total>=130:
                ej,em=window(total)
                count=count+1 if ej<=1. and em<=.1 else 0
                rec.update(common_E_J_pct=ej,common_E_m_pct=em,common_consecutive_windows=count)
            tmp=root/"history.tmp";tmp.write_text(json.dumps(hist,indent=2));tmp.replace(root/"history.json")
            if total%10==0 or accepted==limit or count>=20:log("CHECKPOINT",arm=name,**rec)
            if count>=20:raise CommonStop()
        try:
            opt=minimize(fun,np.zeros_like(p0),jac=True,method="L-BFGS-B",bounds=bounds,callback=cb,options=dict(maxiter=limit,maxfun=max(80,limit*5),maxls=25,ftol=1e-12,gtol=1e-10,maxcor=maxcor))
            m=(p0+scale*opt.x).reshape(2,*SHAPE)
            message=str(opt.message)
        except CommonStop:
            m=np.load(root/f"m_{total:03}.npy");stopped=True;message="COMMON_STOP_FIRST_HIT"
        assert accepted>0 and sha(m)==hist[-1]["model_sha"]
        log("STAGE_END",arm=name,stage=k+1,accepted=accepted,total=total,objective=float(cache[1]),seconds=time.monotonic()-before,model_sha=sha(m),message=message)
        if stopped or accepted<limit:break
    log("ARM_COMPLETE",arm=name,total=total,seconds=elapsed_offset+time.monotonic()-begin,model_sha=sha(m),common_converged=stopped)
log("REFINE_COMPLETE",arms=[a[0] for a in variants])
