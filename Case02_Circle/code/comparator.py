"""Bounded elastic refinement, fixed R231 graph and original pilot observations."""
import os, sys, time, json, hashlib, inspect
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
from scipy.optimize import minimize
from native import NativeLoss, parameters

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
z,x=np.indices(SHAPE)*5
mask=(z-145)**2+(x-195)**2<=60**2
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
METHOD=sys.argv[3]; assert METHOD in ("NL2","GSOT","VUOT")
root=OUT/METHOD;root.mkdir(exist_ok=False)
hist=[];m=initial.copy();total=0;begin=time.monotonic()
np.save(root/"m_000.npy",m)
# Established R231 regularization in each method's original objective units.
# Same 3x low-band TV schedule as successful QVOT, with R231 native weights.
a=float(parameters(METHOD)["alpha"])
stages=[(12.,(30,40),50,3*a),(18.,(30,40),75,3*a),(None,SHAPE,175,a),(None,SHAPE,300,a)]
(root/"config.json").write_text(json.dumps(dict(method=METHOD,offset=0,stages=stages,original_R231=True),indent=2))
log("NATIVE_INPUT",method=METHOD,data_sha=sha(d),data_shape=list(d.shape),source="fixed 25Hz two-component",stage_schedule=stages)
# Same forward test on identical known initial prediction across machines;
# truth is read only by independent scorer.
yinit=pred(initial)
ycpu=pred(initial,shot=0,device=torch.device("cpu"))
forward_err=rel(yinit[:1],ycpu);assert forward_err<1e-10,forward_err
log("NATIVE_FORWARD_GATE",method=METHOD,cpu_gpu_error=forward_err,prediction_sha=sha(yinit))
np.save(OUT/"initial_prediction.npy",yinit)
refs={}
def metric(p,shape,cut,ref,alpha,grad=True):
    v=arr(p).reshape(2,*shape).requires_grad_(grad)
    with torch.set_grad_enabled(grad):
        y=filt(wave(expand(v,shape)),cut);yy=y.detach().cpu().numpy()
        f,g=ref(yy);reg=tv(expand(v,shape),alpha);val=float(f+reg.detach().cpu())
        assert np.isfinite(val) and val>=0
        gg=torch.autograd.grad((y*arr(g)).sum()+reg,v)[0].detach().cpu().numpy().ravel() if grad else None
        if grad:assert np.isfinite(gg).all()
    return val,gg
def save_history():
    path=root/"history.tmp";path.write_text(json.dumps(hist,indent=2));os.replace(path,root/"history.json")
class FirstHit(Exception):pass
count=0
for k,(cut,shape,limit,alpha) in enumerate(stages):
    if cut not in refs:
        dd=filt(arr(d),cut).cpu().numpy();yy=filt(arr(yinit),cut).cpu().numpy()
        refs[cut]=NativeLoss(METHOD,dd,yy)
        log("NATIVE_STAGE",cutoff=cut,initial_raw_objective=refs[cut].base,filtered_sha=sha(dd))
    ref=refs[cut];p0=coord(m,shape).ravel()
    # Stricter numerical audit when VUOT is nonsmooth; protect against sign
    # crossing by checking two physical field directions and multiple scales.
    if METHOD=="VUOT":ref.tol=float(parameters("VUOT")["audit_tol"])
    fv,g0=metric(p0,shape,cut,ref,alpha);assert fv>0
    errs=[]
    for field in range(2):
        h=np.zeros((2,*shape));h[field]=np.random.default_rng(151+field).normal(size=shape)
        h=h.ravel();h/=np.linalg.norm(h);ad=float(g0@h)
        ee=[]
        for e in ((.01,.003,.001) if METHOD=="VUOT" else (3e-4,1e-4,3e-5)):
            fd=(metric(p0+e*h,shape,cut,ref,alpha,False)[0]-metric(p0-e*h,shape,cut,ref,alpha,False)[0])/(2*e)
            ee.append(abs(fd-ad)/max(abs(fd),abs(ad),1e-14))
        errs.append(min(ee))
    log("NATIVE_FD",method=METHOD,stage=k+1,errors=errs)
    assert max(errs)<(.05 if METHOD=="VUOT" else .002),errs
    if METHOD=="VUOT":ref.tol=float(parameters("VUOT")["inner_tol"]);fv,g0=metric(p0,shape,cut,ref,alpha)
    nn=int(np.prod(shape));gp=np.linalg.norm(g0[:nn]);gs=np.linalg.norm(g0[nn:])
    scale=np.ones(2*nn);scale[:nn]=float(np.clip(np.sqrt(gs/max(gp,1e-30)),.5,4.))
    lo=np.r_[np.full(nn,1.8),np.full(nn,.8)];hi=np.r_[np.full(nn,3.),np.full(nn,1.5)]
    bounds=list(zip((lo-p0)/scale,(hi-p0)/scale))
    cache=[np.zeros_like(p0),fv,g0];evals=0;last=fv;accepted=0;prevp=p0.copy()
    t0=time.monotonic()
    def fun(z):
        global evals
        if not np.array_equal(z,cache[0]):
            v,g=metric(p0+scale*z,shape,cut,ref,alpha);cache[:]=[z.copy(),v,g];evals+=1
        return cache[1]/fv,scale*cache[2]/fv
    def cb(z):
        global total,accepted,last,prevp,count
        fun(z);p=p0+scale*z;v=cache[1]
        assert v<=last+max(1e-12,1e-8*abs(last)),(v,last)
        total+=1;accepted+=1
        data=expand(arr(p),shape).detach().cpu().numpy()
        # Each accepted model is saved in the run-local archive, with its own hash.
        fn=root/f"m_{total:03}.npy";np.save(fn,data)
        rec=dict(step=total,stage=k+1,stage_step=accepted,cutoff=cut,objective=v,relative_decrease=(last-v)/max(abs(last),1e-30),relative_update=float(np.linalg.norm(p-prevp)/max(np.linalg.norm(prevp),1e-30)),seconds=time.monotonic()-begin,evaluations=evals,model_sha=sha(data))
        hist.append(rec);save_history();last=v;prevp=p.copy()
        if cut is None and total>=130:
            ej=100*max(abs(r["relative_decrease"]) for r in hist[-5:])
            prev=np.load(root/f"m_{total-5:03}.npy");den=np.linalg.norm(prev);num=0.
            for i in range(total-4,total+1):
                now=np.load(root/f"m_{i:03}.npy");num+=np.linalg.norm(now-prev);prev=now
            em=100*num/den
            count=count+1 if ej<=1. and em<=.1 else 0
            rec.update(common_E_J_pct=float(ej),common_E_m_pct=float(em),common_consecutive_windows=count);save_history()
            if count>=20:raise FirstHit()
        if accepted in (3,10) or total%25==0:log("NATIVE_STEP",method=METHOD,**rec)
    try:
        opt=minimize(fun,np.zeros_like(p0),jac=True,method="L-BFGS-B",bounds=bounds,callback=cb,options=dict(maxiter=limit,maxfun=max(80,limit*5),maxls=25,ftol=1e-12,gtol=1e-10))
    except FirstHit:
        m=np.load(root/f"m_{total:03}.npy");log("COMMON_STOP_FIRST_HIT",method=METHOD,total=total);break
    m=expand(arr(p0+scale*opt.x),shape).detach().cpu().numpy()
    assert accepted>0 and sha(m)==hist[-1]["model_sha"]
    log("NATIVE_STAGE_END",method=METHOD,stage=k+1,accepted=accepted,total=total,objective=float(cache[1]),seconds=time.monotonic()-t0,scale_vp=float(scale[0]),max_gap=ref.worst_gap,max_residual=ref.worst_residual,max_constraint=ref.worst_constraint,max_inner=ref.max_inner,optimizer_message=str(opt.message))
    if accepted<limit:log("EARLY_NATIVE_STOP",method=METHOD,stage=k+1,reason=str(opt.message))
log("NATIVE_COMPLETE",method=METHOD,total=total,seconds=time.monotonic()-begin,model_sha=sha(m))
