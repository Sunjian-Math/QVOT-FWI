"""R316: original SWEEP 25 m problem, author-75 anchor and paired 12 Hz budget.
No refinement, no 18 Hz, no legacy warm start. The patched adjoint is audited
against the stock forward on this grid before use. This is not a claim of
continuous-grid physical convergence."""
import os,json,sys,time,math
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import uniform_filter
import r307_audit as r
from r307_math import *
from r307_audit import OUT, IN, DEVICE, EdgePadding, write, event, tnorm
AUTHOR_OBS="4c70104cfe77c81d9245c32409a1ae8ebb484ebdc77c0970947df4894e373afb"
AUTHOR_TRUTH="8f90d8cd80e2e6312a1ddd1ef4cbc97a11422fc8f768cec80164504c73c662d4"
SHOT_HASH="e92505cd8d36618aa83e4b6b1649cb15bdbd30dae78e457b773d14716a93ac53"
FREQ=(3.,6.,12.)
BLOCKS=((25,30.,3.),(75,18.,6.),(700,10.,12.))

def schedule():
    rng=np.random.default_rng(0)
    ids=np.stack([rng.choice(20,8,replace=False) for _ in range(800)])
    plan=[]
    for k,(n,base,hz) in enumerate(BLOCKS):
        for i in range(n):
            lr=base*(1. if i<n//2 else .2+.8*.5*(1+np.cos(np.pi*(i-n//2)/max(1,n-1-n//2))))
            plan.append((k,i,hz,float(lr)))
    assert [j+1 for j,v in enumerate(plan) if v[1]==0]==[1,26,101]
    assert len(ids)==len(plan)==800 and array_sha(ids)==SHOT_HASH
    return ids,plan

def extra(s):
    x=s[:,0]
    mid=(x[:-1]+x[1:])//2
    held=mid[np.linspace(0,18,8).astype(int)]
    # Neither historical validation midpoints nor R292's 1/3 locations.
    old=(x[:-1]+(x[1:]-x[:-1])//3)[::2][:8]
    test=(x[:-1]+2*(x[1:]-x[:-1])//3)[1::2][:8]
    assert len(set(np.r_[x,mid,old,test].tolist()))==20+19+8+8
    assert test.tolist()==[115,172,230,287,344,402,459,516]
    return [np.stack([v,np.full(8,2,dtype=np.int64)],1) for v in (held,test)]

def model_metrics(a,v):
    a=np.asarray(a,np.float64);v=np.asarray(v,np.float64)
    def rm(x,y):return float(np.sqrt(np.mean((x-y)**2)))
    dr=float(np.ptp(v)); C1=(.01*dr)**2; C2=(.03*dr)**2
    ua=uniform_filter(a,7);ub=uniform_filter(v,7)
    va=49/48*(uniform_filter(a*a,7)-ua*ua);vb=49/48*(uniform_filter(v*v,7)-ub*ub)
    cab=49/48*(uniform_filter(a*v,7)-ua*ub)
    z=(2*ua*ub+C1)*(2*cab+C2)/((ua*ua+ub*ub+C1)*(va+vb+C2))
    return dict(rmse_m_s=rm(a,v),ssim=float(z[3:-3,3:-3].mean()),relative_l2=relative(a,v),
                shallow_rmse=rm(a[:80],v[:80]),deep_rmse=rm(a[80:],v[80:]),interior_rmse=rm(a[80:,68:-68],v[80:,68:-68]),
                vmin=float(a.min()),vmax=float(a.max()))
def lp(x,hz):
    n=x.shape[1]; freq=torch.fft.rfftfreq(n,d=COARSE_DT,device=x.device)
    lo=hz-.5
    mask=torch.where(freq<=lo,torch.ones_like(freq),torch.where(freq>=hz,torch.zeros_like(freq),.5*(1+torch.cos(np.pi*(freq-lo)/.5))))
    return torch.fft.irfft(torch.fft.rfft(x,dim=1)*mask.view(1,-1,1,1),n=n,dim=1)

def locks():
    r.control_runtime()
    EdgePadding.backward=staticmethod(r.corrected_backward)
    coarse=json.loads((OUT/"evidence/coarse_gate.json").read_text())
    assert coarse["passed"] and coarse["checks"]["forward_bitwise_vs_full"] and coarse["checks"]["serial_forward_bitwise_vs_batched"]
    fd=json.loads((OUT/"evidence/coarse_fd_ladder.json").read_text())
    assert len(fd)==4 and all(ladder_ok(o["ladder"]) for o in fd)
    d=r.load_base()
    assert array_sha(d["observed"])==AUTHOR_OBS and array_sha(d["truth"])==AUTHOR_TRUTH
    spec=r.build(d,False)
    assert spec["shape"]==COARSE and (spec["dh"],spec["dt"],spec["nt"],spec["stride"],spec["abcn"])==(25.,.002,2000,1,50)
    spec["s"]=np.concatenate([d["sources"]]+extra(d["sources"]))
    spec["r"]=np.repeat(d["receivers"][:1],36,axis=0)
    ids,plan=schedule()
    return d,spec,ids,plan

def memory():
    free,total=torch.cuda.mem_get_info()
    assert free>=FREE_MIN and torch.cuda.max_memory_reserved()<=ALLOC_CAP,(free,total)
    return dict(free_bytes=free,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())

def safe(x):
    a=x.detach()
    assert tuple(a.shape)==COARSE and a.dtype==torch.float32 and torch.isfinite(a).all()
    assert float(a.min())>0 and float(a.max())*COARSE_DT/COARSE_DH<.5,"Unsafe speed / CFL; stop without clipping."

def predict(p,spec,x,batch):
    return r.forward(p,spec,x.detach(),np.asarray(batch,dtype=np.int64))

def check_layout(b,n):
    law=memory_bounds(b.shape_cuda,b._aux_slab_len(2),b._aux_slab_len(0),COARSE_NT,batch=n)
    assert len(b.checkpoints)==6 and {int(t.shape[0]) for t in b.checkpoints}=={law["expected_count"]}
    assert len(b.checkpoint_replay)==1 and tuple(b.checkpoint_replay[0].shape)==(CHUNK,n,*b.shape_cuda)
    assert sum(t.numel()*t.element_size() for t in (*b.checkpoints,*b.checkpoint_replay))==law["principal_bytes"]<4*GIB
    assert all(t.is_cuda and t.dtype==torch.float32 for t in (*b.checkpoints,*b.checkpoint_replay))

def batch(ctx,spec,x,obs,ids,f,expected=None):
    memory()
    p,b,pad=ctx
    model=x.detach().requires_grad_(True)
    raw=p(spec["w"],spec["s"][ids],spec["r"][ids],models=[model])
    assert r.assert_active_ckpt(raw) and tuple(raw.shape)==(len(ids),2000,200,1)
    pv=b.models_padded[0]
    audit=expected is not None
    if audit:
        assert torch.equal(raw.detach(),expected[ids])
        pv.retain_grad()
    diff=lp(raw,f)-lp(obs[ids],f)
    loss=diff.square().mean()
    assert torch.isfinite(loss)
    if audit:
        cot,=torch.autograd.grad(loss,(raw,),retain_graph=True)
        expected_cot=2.*lp(diff.detach(),f)/raw.numel()
        err=r.trr(cot,expected_cot)
        assert err<=CHAIN_TOL
    loss.backward()
    assert torch.isfinite(model.grad).all() and tnorm(model.grad)>0
    check_layout(b,len(ids))
    if audit:
        halo=r.trr(model.grad,r.replicate_transpose(pv.grad,pad))
        assert halo<=CHAIN_TOL
        rec=(cot.detach().clone(),dict(halo_error=halo,LP_error=err,**memory()))
    else:rec=None
    return float(loss.detach()),model.grad.detach().clone(),rec

def evaluate(pred,obs,ids,hz):
    return float((lp(pred[ids],hz)-lp(obs[ids],hz)).double().square().mean())

def metrics(x,true,pred,obs):
    z=model_metrics(x.detach().cpu().numpy(),true)
    for key,sl in (("train",slice(0,20)),("held",slice(20,28))):
        z[key+"_raw_relative"]=r.trr(pred[sl],obs[sl])
    z["train_12Hz_MSE"]=evaluate(pred,obs,slice(0,20),12.)
    assert all(math.isfinite(v) for v in z.values())
    return z

def author(d,spec,p):
    with np.load(IN/"author_result.npz",allow_pickle=False) as old,np.load(OUT/"author75/author_result.npz",allow_pickle=False) as new:
        for k in ("truth","initial","wavelet","sources","receivers","observed"):
            assert np.array_equal(new[k],old[k]) and np.array_equal(d[k],old[k]),k
        assert new["history"].shape[0]==75 and new["stage_snapshots"].shape[0]==4
        gap=relative(new["final"],old["final"]); a=new["final"].copy()
        assert gap<=REPLAY_TOL
    stock=np.load(OUT/"author75/initial_prediction.npy",allow_pickle=False)
    truth=torch.tensor(d["truth"],device=DEVICE)
    x0=torch.tensor(d["initial"],device=DEVICE)
    full=np.arange(20);held=np.arange(20,28)
    obs=predict(p,spec,truth,full)
    y0=predict(p,spec,x0,full)
    assert array_sha(obs.cpu().numpy())==AUTHOR_OBS and np.array_equal(y0.cpu().numpy(),stock)
    obs=torch.cat((obs,predict(p,spec,truth,held)),0)
    y0=torch.cat((y0,predict(p,spec,x0,held)),0)
    anchor=torch.tensor(a,device=DEVICE)
    y75=torch.cat((predict(p,spec,anchor,full),predict(p,spec,anchor,held)),0)
    rec=dict(author75=metrics(anchor,d["truth"],y75,obs),initial=metrics(x0,d["truth"],y0,obs),reference_endpoint_relative=gap,
             stock_observations_bitwise=True,stock_initial_bitwise=True,truth_sha=AUTHOR_TRUTH,obs_sha=AUTHOR_OBS,
             initial_sha=array_sha(stock),initial_model_sha=array_sha(d["initial"]),stock_step_count=75)
    write("author_anchor.json",rec);event("R316_AUTHOR_ANCHOR",rec)
    return obs,y0,rec

# Numerical cross-check protocol (applied by projection condition, not result).
# The installed C callback _require_float32_models refuses FP64 (stock _c.py
# SHA 6a00324b..., lines 384-400). No wave physics, PDE dtype or data are changed.
WEAK_COS=math.sqrt(float(np.finfo(np.float32).eps))
def stable_pair(plus,minus,obs,cot,h,f):
    # Polarization of the quadratic: no subtraction of two reduced MSEs.
    # Evaluate only diagnostic lowpass and reductions in FP64.
    delta=plus.double()-minus.double()
    center=plus.double()+minus.double()-2*obs.double()
    slope=float((lp(delta,f)*lp(center,f)).mean())/(2*h)
    recv=float((delta*cot.double()).sum())/(2*h)
    return slope,recv

CUDA_STENCIL=r"""// Independent same-stencil calculation of SWEEP acoustic2d (1b834a0d).
// u[-1],u[0]=0; update, inject, sample, rotate. One cell per thread.
constexpr int Z=249, X=789, S=Z*X;
template<class T> __device__ inline T sub_rn(T a,T b){return a-b;}
template<> __device__ inline float sub_rn(float a,float b){return __fsub_rn(a,b);}
template<class T> __device__ inline T tap(const T* u,int d){
    return sub_rn(u[-d],*u)+sub_rn(u[d],*u);
}
template<class T> __device__ inline T grad(T d1,T d2,T d3,T d4){
    return (T(4.f/5.f)*d1+T(-1.f/5.f)*d2+T(4.f/105.f)*d3+T(-1.f/280.f)*d4)/T(25);
}
template<class T, int D, int L>
__device__ inline T axis(const T* u, const T* coeff, T* psi, T* nxt, T* zeta, int i){
    constexpr float c1=8.f/5.f, c2=-1.f/5.f, c3=8.f/315.f;
    constexpr float c4=((.5f*(205.f/72.f)-c1)-c2)-c3;
    T lap=(T(c1)*tap(u,D)+T(c2)*tap(u,2*D)+T(c3)*tap(u,3*D)+T(c4)*tap(u,4*D))/T(625);
    if(i>=58 && i<L-58)return lap;
    const T* a=coeff+i;
    T b=a[L],db=a[2*L];
    T du=grad(u[D]-u[-D],u[2*D]-u[-2*D],u[3*D]-u[-3*D],u[4*D]-u[-4*D]);
    // Fused D(a psi), not a D(psi)+(Da)psi.
    T dp=grad(a[1]*psi[D]-a[-1]*psi[-D],a[2]*psi[2*D]-a[-2]*psi[-2*D],
              a[3]*psi[3*D]-a[-3]*psi[-3*D],a[4]*psi[4*D]-a[-4]*psi[-4*D]);
    T tmp=((T(1)+b)*lap+db*du)+dp;
    T w=(T(1)+b)*tmp+(*a)*(*zeta);
    *nxt=b*du+(*a)*(*psi);
    *zeta=b*tmp+(*a)*(*zeta);
    return w;
}
template<class T,bool TLM>
__device__ inline void wave(T* state,const T* model,const T* coeff,const T* source,
        const int* sx,const int* rx,T* output,int t,int n){
    int j=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
    if(j>=n)return;
    int b=j/S,k=j-b*S,z=k/X,x=k-z*X;
    if(x<4||x>=X-4||z<4||z>=Z-4)return;
    T v=model[k],dt=T(.002f),c=(v*v)*dt*dt,w0=T(0);
    for(int s=0;s<(TLM?2:1);++s){
        T* p=state+j+9*s*n;
        T* u=p+((t+1)%3)*n;
        T* a=p+3*n;
        int now=t%2, next=1-now;
        T wx=axis<T,1,X>(u,coeff+3*Z,a+now*n,a+next*n,a+4*n,x);
        T wz=axis<T,X,Z>(u,coeff,a+(2+now)*n,a+(2+next)*n,a+5*n,z);
        T w=wx+wz, val=T(2)*(*u)-p[(t%3)*n]+c*w;
        if(s==0){
            w0=w;
            if(z==56 && x==sx[b])val+=source[t];
        }else val+=T(2)*v*model[S+k]*dt*dt*w0;
        p[((t+2)%3)*n]=val;
        if(z==58 && rx[x]>=0)output[((s*(n/S)+b)*2000+t)*200+rx[x]]=val;
    }
}
#define WRAP(T,B,NAME) extern "C" __global__ void NAME(T* a,const T* b,const T* c,const T* d,const int* e,const int* f,T* g,int t,int n){wave<T,B>(a,b,c,d,e,f,g,t,n);}
WRAP(float,false,f32)
WRAP(double,false,f64)
WRAP(double,true,j64)"""
class Discrete:
    """Audit-only native geometry. No changes to the production forward/adjoint."""
    def __init__(self,p,spec,ids):
        import ctypes as c
        from ctypes import c_void_p as P,byref as ref
        b=p._backend_impl
        assert not b.free_surface and not any(b.fs_faces) and not b._image_method_active
        assert not getattr(b,"_dd_cut_mask",0) and tuple(b._runtime_padding())==(54,)*4
        assert tuple(b.shape_cuda)==(249,789) and (spec["nt"],spec["dh"],spec["dt"])==(2000,25.,.002)
        s,r0,_=geometry()
        assert np.array_equal(spec["s"][ids],s[ids]) and np.array_equal(spec["r"][ids],r0[ids])
        self.n=len(ids)
        self.s=torch.tensor(s[ids,0]+54,dtype=torch.int32,device=DEVICE)
        rec=np.full(789,-1,dtype=np.int32);rec[r0[0,:,0]+54]=np.arange(200)
        self.r=torch.tensor(rec,device=DEVICE)
        self.src=torch.as_tensor(spec["w"],device=DEVICE).flatten().contiguous()
        assert self.src.numel()==2000 and self.src.dtype==torch.float32
        cp=[v.detach().to(DEVICE).flatten() for v in b.equation.b]
        assert [t.numel() for t in cp]==[249]*3+[789]*3
        self.cp=torch.cat(cp)
        assert self.cp.dtype==torch.float32 and torch.isfinite(self.cp).all()
        self.hashes=[array_sha(t.cpu().numpy()) for t in cp]
        np.save(OUT/"preflight"/"cpml_z_x_triplets.npy",self.cp.cpu().numpy())
        vlib=Path(torch.__file__).resolve().parents[1]/"nvidia"/"cuda_nvrtc"/"lib"/"libnvrtc.so.12"
        self.rtc=rtc=c.CDLL(str(vlib) if vlib.exists() else "libnvrtc.so.12")
        self.driver=d=c.CDLL("libcuda.so.1")
        prog=P();size=c.c_size_t()
        assert rtc.nvrtcCreateProgram(ref(prog),CUDA_STENCIL.encode(),b"exact.cu",0,None,None)==0
        major,minor=torch.cuda.get_device_capability()
        arch=f"--gpu-architecture=compute_{min(major*10+minor,90)}".encode()
        flags=(c.c_char_p*2)(arch,b"--std=c++17")
        code=rtc.nvrtcCompileProgram(prog,2,flags)
        assert rtc.nvrtcGetProgramLogSize(prog,ref(size))==0
        buf=c.create_string_buffer(size.value)
        assert rtc.nvrtcGetProgramLog(prog,buf)==0
        (OUT/"preflight"/"nvrtc.txt").write_bytes(buf.value)
        assert code==0,buf.value
        assert rtc.nvrtcGetPTXSize(prog,ref(size))==0
        ptx=c.create_string_buffer(size.value)
        assert rtc.nvrtcGetPTX(prog,ptx)==0 and rtc.nvrtcDestroyProgram(ref(prog))==0
        self.module=P();self.fn={}
        assert d.cuModuleLoadData(ref(self.module),ptx)==0
        for name in ("f32","f64","j64"):
            k=P()
            assert d.cuModuleGetFunction(ref(k),self.module,name.encode())==0
            self.fn[name]=k
    def close(self):
        torch.cuda.synchronize()
        assert self.driver.cuModuleUnload(self.module)==0
    def run(self,x,q=None):
        import ctypes as c
        from ctypes import c_void_p as P
        dtype=x.dtype; nt=2 if q is not None else 1
        name="j64" if nt==2 else ("f32" if dtype==torch.float32 else "f64")
        assert x.shape==COARSE and dtype in (torch.float32,torch.float64)
        assert q is None or (q.dtype==dtype==torch.float64 and q.shape==COARSE)
        m=(x,) if q is None else (x,q)
        # Forward EdgePadding, including the external 4-cell halo.
        v=torch.nn.functional.pad(torch.stack(m),(54,)*4,mode="replicate").contiguous()
        assert v.shape==(nt,249,789)
        n=self.n*249*789
        state=torch.zeros((nt,9,n),device=DEVICE,dtype=dtype)
        y=torch.full((nt,self.n,2000,200,1),float("nan"),device=DEVICE,dtype=dtype)
        blocks=[state,v,self.cp.to(dtype),self.src.to(dtype),self.s,self.r,y]
        assert all(u.is_cuda and u.is_contiguous() for u in blocks)
        tick=c.c_int(0)
        args=[P(t.data_ptr()) for t in blocks]+[tick,c.c_int(n)]
        params=(P*9)(*[c.addressof(z) for z in args])
        stream=P(torch.cuda.current_stream().cuda_stream)
        for it in range(2000):
            tick.value=it
            rc=self.driver.cuLaunchKernel(self.fn[name],(n+255)//256,1,1,256,1,1,0,stream,params,None)
            assert rc==0,(name,it,rc)
        assert torch.isfinite(y).all()
        memory()
        return y

def assess64(levels,ad,scalar,receiver):
    assert len(levels)==len(FD_H)==5
    assert all(math.isfinite(t) for t in (ad,scalar,receiver))
    rows=[]
    for a,b in zip(levels,levels[1:]):
        assert a["h"]==2*b["h"]
        d=(4*b["fd"]-a["fd"])/3
        rcv=(4*b["receiver"]-a["receiver"])/3
        # Compare independent objective, native output cotangent and
        # production dot. Keep an error budget without signed cancellation.
        tri=(abs(ad-receiver)+abs(receiver-scalar)+abs(scalar-d))/max(abs(ad),1e-20)
        trir=(abs(ad-receiver)+abs(receiver-rcv))/max(abs(ad),1e-20)
        e=[scalar_relative(d,ad),scalar_relative(rcv,ad),scalar_relative(d,scalar),scalar_relative(rcv,receiver),tri,trir]
        assert all(math.isfinite(v) for v in e)
        rows.append(dict(h=b["h"],fd=d,receiver=rcv,relative=e[0],receiver_relative=e[1],
                        tangent_err=e[2],receiver_tangent_err=e[3],budget=tri,receiver_budget=trir,passed=max(e)<=FDTOL))
    return rows,bool(any(u["passed"] and v["passed"] for u,v in zip(rows,rows[1:])))

def cross64(p,spec,x,q,ids,f,cot,ad,direction,scalar_tangent,paired):
    key=f"{len(ids)}_{f}_{direction}"
    path=f"preflight/precision_{key}.json"
    native=predict(p,spec,x,ids)
    np.save(OUT/"preflight"/f"native_cot_{key}.npy",cot.cpu().numpy())
    engine=Discrete(p,spec,ids)
    try:
        ref32=engine.run(x)[0]
        ref64,jvp=engine.run(x.double(),q.double())
        e32=r.trr(ref32,native)
        e64=r.trr(ref64,native.double())
        ep=torch.linalg.vector_norm((ref64-native.double()).flatten(1),dim=1)/torch.linalg.vector_norm(native.double().flatten(1),dim=1)
        rp=dict(key=key,native=ad,fp32_relative=e32,fp32_bitwise=torch.equal(ref32,native),
            fp64_relative=e64,fp64_per_shot=ep.cpu().tolist(),cpml_sha256=engine.hashes,
            reference="Exact SWEEP acoustic2d 8th order; same frozen taps, dt, CPML, coordinates, source, and no free surface; D(a psi); no recentering.")
        write(path,rp);event("R316_FP_CHECK",rp)
        assert max(e32,e64,float(ep.max()))<=REPLAY_TOL,"Independent stepper mismatch; stop"
        recv=float((cot.double()*jvp).sum())
        scalar=scalar_tangent(ref64,jvp)
        rp.update(objective_jvp=scalar,native_cot_jvp=recv,adjoint_vs_jvp=scalar_relative(ad,recv),
            base_residual_difference=scalar_relative(recv,scalar),levels=[])
        np.savez(OUT/"preflight"/f"fp64_receivers_{key}.npz",base=ref64.cpu().numpy(),jvp=jvp.cpu().numpy(),q=q.cpu().numpy())
        write(path,rp);event("R316_TANGENT",rp)
        for h in FD_H:
            yp=engine.run(x.double()+h*q.double())[0]
            ym=engine.run(x.double()-h*q.double())[0]
            scalar_d2,receiver_d2=paired(yp,ym,h)
            rp["levels"].append(dict(h=h,fd=scalar_d2,receiver=receiver_d2))
            write(path,rp)
        rows,ok=assess64(rp["levels"],ad,scalar,recv)
        rp.update(order4=rows,passed=ok)
        write(path,rp);event("R316_PRECISION_RESULT",dict(key=key,order4=rows,passed=ok))
        return rows,ok
    finally:engine.close()

def precision_cross(p,spec,x,q,ids,f,obs,cot,ad,direction):
    def objective(raw,jvp):
        return float((2*lp(raw-obs[ids].double(),f)*lp(jvp,f)).mean())
    def evaluate_pair(yp,ym,h):
        return stable_pair(yp,ym,obs[ids],cot,h,f)
    return cross64(p,spec,x,q,ids,f,cot,ad,direction,objective,evaluate_pair)

def preflight(d,spec,seq,plan):
    p=r.make(spec)[0]
    x=torch.tensor(d["initial"],device=DEVICE)
    obs,y0,anchor=author(d,spec,p)
    assert tuple(obs.shape)==tuple(y0.shape)==(28,2000,200,1)
    np.savez(OUT/"acquisition.npz",obs=obs.cpu().numpy(),initial=y0.cpu().numpy(),truth_model=d["truth"],initial_model=d["initial"],
             sources=spec["s"],receivers=spec["r"],wavelet=spec["w"])
    np.save(OUT/"shots.npy",seq)
    write("protocol.json",dict(source="R282 75-step stock reference; R287 long800 preselected by held on the same acquisition",
          stock_run=49698443624,calibration_run=49712896946,repair_runs=[49840839252,49852555666],
          inversion_and_forward_shape=COARSE,dh_m=25,dt_s=.002,nt=2000,source_hz=10,delay_s=.14,abcn=50,space_order=8,
          data="Exact stock author observations. No fitted gain, decimation, extrapolation, 18 Hz, or warm start.",
          blocks=BLOCKS,plan=plan,shots_sha256=array_sha(seq),seed=0,train=list(range(20)),held=list(range(20,28)),
          reserved_test=list(range(28,36)),test_x=spec["s"][28:,0].tolist(),fd_threshold=FDTOL,fd_ladder=FD_H,
          gate="stock replay + bitwise forward, 24 FD checks; both errors <=1% at adjacent scales. Precision classification before FD; three-step full 3Hz descent",
          reference_failed_runs=[49872498972,49874135669],raw_reference="evidence/r314/ladder.json",
          acceptance="800 complete finite updates; 12 Hz MSE, raw train and raw held all improve over both initial and author75. Fixed endpoint; no truth/test selection.",
          caveat="Acoustic discrete benchmark, not a certification of cross-grid physical convergence or of field-data robustness."))
    full=np.arange(20)
    groups=[("batch8",seq[0]),("full20",full)]
    adjs={};chain=[]
    for name,ids in groups:
        ctx=r.make(spec)
        for f in FREQ:
            loss,g,(cot,receipt)=batch(ctx,spec,x,obs,ids,f,expected=y0)
            assert scalar_relative(evaluate(y0,obs,ids,f),loss)<CHAIN_TOL
            adjs[f,name]=(g,cot)
            np.save(OUT/"preflight"/f"gradient_{name}_{f}.npy",g.cpu().numpy())
            rec=dict(case=name,frequency=f,loss=loss,grad_norm=tnorm(g),**receipt)
            chain.append(rec);write("preflight/chains.json",chain);event("R316_ADJOINT",rec)
        del ctx
        r.cleanup()
    results=[]
    probes=r.probes(False)
    indicators=[]
    for direction,q in enumerate(probes):
        for f in FREQ:
            for name,ids in groups:
                g,cot=adjs[f,name]
                ad=float((g.double()*q.double()).sum())
                cosine=abs(ad)/max(tnorm(g)*tnorm(q),1e-30)
                indicators.append(dict(direction=direction,case=name,frequency=f,projection_cosine=cosine,
                                       weak=bool(cosine<=WEAK_COS),adjoint=ad))
    # Freeze classification before the first perturbed wave simulation.
    write("preflight/projection.json",dict(threshold=WEAK_COS,reason="sqrt(eps_float32): half-significand directional cancellation",
          rule="Strong: both direct and FP64 polarized FD. Weak: independent FP64 same-stencil tangent & D4, both paths and uncancelled budgets <=1% for two adjacent scales. No new h or direction.",
          fp_replay_tol=REPLAY_TOL,groups=indicators))
    for direction,q in enumerate(probes):
        ladders={(f,n):[] for f in FREQ for n,_ in groups}
        for h in FD_H:
            plus=predict(p,spec,x+h*q,full);minus=predict(p,spec,x-h*q,full)
            for f in FREQ:
                for name,ids in groups:
                    g,cot=adjs[f,name]
                    ad=float((g.double()*q.double()).sum())
                    original=(evaluate(plus,obs,ids,f)-evaluate(minus,obs,ids,f))/(2*h)
                    fd,dot=stable_pair(plus[ids],minus[ids],obs[ids],cot,h,f)
                    ladders[f,name].append(dict(h=h,adjoint=ad,fd=fd,receiver_vjp=dot,relative=scalar_relative(fd,ad),
                                   receiver_relative=scalar_relative(dot,ad),original_fd=original,original_relative=scalar_relative(original,ad)))
        for (f,name),lad in ladders.items():
            info=next(t for t in indicators if (t["direction"],t["case"],t["frequency"])==(direction,name,f))
            direct=ladder_ok([dict(t,relative=t["original_relative"]) for t in lad])
            stable=ladder_ok(lad)
            row=dict(**info,ladder=lad,direct_passed=direct,polarized_passed=stable)
            if info["weak"]:
                ids=dict(groups)[name]
                _,cot=adjs[f,name]
                cross,passed=precision_cross(p,spec,x,q,ids,f,obs,cot,info["adjoint"],direction)
                row.update(precision=cross,passed=passed,assessment="independent_FP64_JVP_D4")
            else:row.update(passed=bool(direct and stable),assessment="direct_and_polarized")
            results.append(row);event("R316_FD",row)
            write("preflight/ladder.json",results)
    assert len(results)==24 and all(z["passed"] for z in results),"FD failed. No optimized inversion."
    ctx=r.make(spec)
    test=x.clone().requires_grad_(True)
    opt=torch.optim.Adam([test],lr=30.,eps=1e-16)
    before=evaluate(y0,obs,full,3.);descent=[]
    for j in range(3):
        opt.zero_grad(set_to_none=True)
        val,test.grad,_=batch(ctx,spec,test,obs,seq[j],3.)
        opt.step();safe(test)
        now=evaluate(predict(p,spec,test,full),obs,full,3.)
        descent.append(dict(trial=j+1,first_full_MSE=before,full_MSE=now,**memory()))
        write("preflight/trials.json",descent);event("R316_TRIAL",descent[-1])
    assert now<before,"Trial did not descend. No optimized inversion."
    receipt=dict(passed=True,groups=2,FD_groups=len(results),bands=FREQ,adam_three_step_ratio=now/before,
                 raw_direct_pass_count=sum(z["direct_passed"] for z in results),cross_checked=sum(z["weak"] for z in results),
                 x0_sha=array_sha(d["initial"]),joint_obs_sha=array_sha(obs.cpu().numpy()),**memory())
    write("preflight.json",receipt);event("R316_PREFLIGHT_PASS",receipt)
    return obs,y0,anchor

def check_history(rows,seq,plan):
    assert len(rows)==len(plan)==len(seq)==800
    for j,w in enumerate(rows):
        k,i,hz,lr=plan[j]
        assert (w["step"],w["block"],w["i"],w["hz"],w["lr"],w["shots"])==(j+1,k,i,hz,lr,seq[j].tolist())
        assert math.isfinite(w["loss"]) and math.isfinite(w["grad"]) and w["grad"]>0
    return True

def train(d,spec,seq,plan,obs,y0,anchor):
    assert json.loads((OUT/"preflight.json").read_text())["passed"] is True
    dest=OUT/"optimized800"
    dest.mkdir()
    model=torch.tensor(d["initial"],device=DEVICE,requires_grad=True)
    safe(model)
    assert array_sha(model.detach().cpu().numpy())==anchor["initial_model_sha"]
    p=r.make(spec)[0];ctx=r.make(spec)
    t0=time.monotonic();training_time=0.
    event("R316_L2_BEGIN",dict(step=1,stop=800,initial=anchor["initial"],**memory()))
    with (dest/"history.jsonl").open("x") as log:
        for j,(k,i,hz,lr) in enumerate(plan):
            if i==0:opt=torch.optim.Adam([model],lr=lr,eps=1e-16)
            opt.param_groups[0]["lr"]=lr
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize();stamp=time.monotonic()
            loss,model.grad,_=batch(ctx,spec,model,obs,seq[j],hz)
            gn=tnorm(model.grad)
            opt.step();safe(model)
            torch.cuda.synchronize();training_time+=time.monotonic()-stamp
            row=dict(step=j+1,block=k,i=i,hz=hz,lr=lr,loss=loss,grad=gn,shots=seq[j].tolist(),
                     training_seconds=training_time,**memory())
            if (j+1)%25==0:
                x=model.detach().cpu().numpy()
                np.save(dest/f"velocity_{j+1:04d}.npy",x)
                held=predict(p,spec,model,range(20,28))
                row.update(model_metrics(x,d["truth"]),held_raw_relative=r.trr(held,obs[20:28]),sha=array_sha(x))
                tmp=dest/"restart.tmp"
                torch.save(dict(step=j+1,model=model.detach().cpu(),opt=opt.state_dict(),schedule_sha=array_sha(seq),
                                next_shot_row=j+1,training_seconds=training_time),tmp)
                os.replace(tmp,dest/"restart.pt")
                event("R316_L2_PROGRESS",row)
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
    rows=[json.loads(line) for line in (dest/"history.jsonl").read_text().splitlines()]
    assert check_history(rows,seq,plan)
    x=model.detach().cpu().numpy()
    assert rows[-1]["sha"]==array_sha(x)
    np.save(dest/"endpoint.npy",x)
    pred=torch.cat((predict(p,spec,model,range(20)),predict(p,spec,model,range(20,28))),0)
    final=metrics(model,d["truth"],pred,obs)
    np.save(dest/"predictions.npy",pred.cpu().numpy())
    # This panel is generated only after the fixed terminal update.
    test=range(28,36)
    with np.load(OUT/"author75/author_result.npz",allow_pickle=False) as q:
        arrays=[d["truth"],d["initial"],q["final"],x]
    testpred=[predict(p,spec,torch.tensor(a,device=DEVICE),test) for a in arrays]
    np.savez(OUT/"test8.npz",**{k:y.cpu().numpy() for k,y in zip(("obs","initial","author75","optimized800"),testpred)})
    testdiag={k:r.trr(y,testpred[0]) for k,y in zip(("initial","author75","optimized800"),testpred[1:])}
    criteria=("train_raw_relative","train_12Hz_MSE","held_raw_relative")
    checks={key:final[key]<anchor["initial"][key] for key in criteria}
    vs_author={key:final[key]<anchor["author75"][key] for key in criteria}
    accepted=all(checks.values()) and all(vs_author.values())
    rec=dict(full_l2_accepted=accepted,run=os.environ["GITHUB_RUN_ID"],commit=os.environ["GITHUB_SHA"],
             steps=800,endpoint_sha=array_sha(x),train_gradient_shots=6400,training_seconds=training_time,
             wall_seconds=time.monotonic()-t0,checks=checks,improved_vs_stock75=vs_author,train_shots_sha=SHOT_HASH,
             final=final,author75=anchor["author75"],initial=anchor["initial"],extra_test_raw_relative=testdiag,
             test_selection=False,qvot_started=False,qvot_requires_own_preflight=True,preflight=json.loads((OUT/"preflight.json").read_text()),**memory())
    write("verdict.json",rec)
    event("R316_L2_VERDICT",rec)
    assert accepted,"Paired L2 acceptance or author-reference improvement failed. No QVOT."

def main():
    assert __debug__ and sys.argv[1]=="author"
    try:
        d,spec,seq,plan=locks()
        obs,y0,anchor=preflight(d,spec,seq,plan)
        r.cleanup()
        train(d,spec,seq,plan,obs,y0,anchor)
    except Exception as ex:
        write("blocker.json",dict(full_l2_accepted=False,reason=repr(ex),qvot_started=False))
        raise
    finally:EdgePadding.backward=staticmethod(r.ORIGINAL)
if __name__=="__main__":main()
