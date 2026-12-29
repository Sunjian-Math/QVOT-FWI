"""Bounded native adjoint A/B, then fine-grid only after certified coarse equivalence."""
import gc, importlib.metadata as md, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
import sweep
from sweep.datasets import MARMOUSI_DH,load_marmousi
from sweep.equations import Acoustic
from sweep.propagator.options import Ckpt
from sweep.propagator.torch import PropTorch
from sweep.backend.c import loader,abi
from sweep.signal import ricker
from sweep.utils.torch import EdgePadding
import sweep.propagator._c as native
import sweep.propagator._torch_eager as eager
from r306_loader import resolved_maps
from r307_math import *

CORE_SHA="a6027ad4e5756d1b161c76d8e66946ff9af7676baccaaba28bc7394a986ec160"
WRAPPER_SHA="6a00324be1d34cb70d787ffa7a8add770d3b6fa63f2e3dce2c591fca4cf25372"
LIB_SHA="969051031bddeb9b281d04191e3590138825b6446bf5d558e5cdaed211a20dac"
ELEMS="Server 3 / channel 8 only; bounded native derivative diagnosis; no optimization or lane 9."
ROOT=Path(os.environ["R307_ROOT"]).resolve(strict=True)
OUT=ROOT/"results"
IN=ROOT/"input"
DEVICE=torch.device("cuda")
ORIGINAL=EdgePadding.backward
TORCH_FWD=EdgePadding.forward

def read(name):return json.loads((IN/name).read_text())

def write(name,obj):
    path=OUT/name
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)

def event(name,obj):print(name,json.dumps(obj,allow_nan=False),flush=True)

def tnorm(a):return float(torch.linalg.vector_norm(a.double()).item())

def trr(a,b):return tnorm(a-b)/max(tnorm(b),1e-30)

def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

def replicate_transpose(q,pad):
    for j in range(len(pad)//2):
        l,r=int(pad[2*j]),int(pad[2*j+1]);a=q.dim()-1-j
        n=q.shape[a]-l-r
        assert n>0
        if not(l or r):continue
        v=q.narrow(a,l,n).clone()
        if l:v.narrow(a,0,1).add_(q.narrow(a,0,l).sum(dim=a,keepdim=True))
        if r:v.narrow(a,n-1,1).add_(q.narrow(a,l+n,r).sum(dim=a,keepdim=True))
        q=v
    return q

def corrected_backward(ctx,grad):return replicate_transpose(grad,ctx.pad),None

def lowpass(x):
    # Exactly R306/R300-adjoint spectral window on the *sampled* 2 ms clock.
    n=x.shape[1];f=torch.fft.rfftfreq(n,d=COARSE_DT,device=x.device)
    fade=11.5
    mask=torch.where(f<=fade,torch.ones_like(f),torch.where(f>=12.,torch.zeros_like(f),.5*(1.+torch.cos(np.pi*(f-fade)/.5))))
    return torch.fft.irfft(torch.fft.rfft(x,dim=1)*mask.view(1,-1,1,1),n=n,dim=1)

def control_runtime():
    assert torch.__version__=="2.6.0+cu126" and md.version("sweep-solver")=="0.3.7" and md.version("sweepx")=="0.4.2"
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert list(torch.cuda.get_device_capability(0))==[8,9] and "4090" in torch.cuda.get_device_name(0)
    assert Path(sweep.__file__).resolve().parent==ROOT/"overlay/sweep"
    assert path_sha(Path(native.__file__).resolve())==WRAPPER_SHA
    assert native.EdgePadding is eager.EdgePadding is EdgePadding
    c=ROOT/"core_patched/libsweep_core.so"
    lib=Path(os.environ["LD_PRELOAD"]).resolve(strict=True)
    a=read("r306_patched_dlopen.json")
    assert a["passed"] and a["variant"]=="patched" and a["core_sha256"]==CORE_SHA and a["runtime_sha256"]==LIB_SHA
    assert path_sha(c)==CORE_SHA and path_sha(lib)==LIB_SHA and lib==Path(a["runtime"])
    assert str(c)==os.environ["SWEEP_CORE"]
    assert resolved_maps("libstdc++.so.6")=={lib}
    d=loader.core_lib("cuda")
    assert Path(d._name).resolve()==c and d.sweep_core_abi_version()==5 and abi.ABI_VERSION==5
    assert resolved_maps("libstdc++.so.6")=={lib} and resolved_maps("libsweep_core.so")=={c}
    assert resolved_maps("libcufft.so.11")=={Path(a["cufft"]).resolve(strict=True)}
    assert d.sweep_entry_count()==a["entry_count"] and d.sweep_layout_count()==a["layout_count"]
    tab=[(d.sweep_entry_name(i).decode(),d.sweep_entry_kind(i)) for i in range(d.sweep_entry_count())]
    entry=__import__("hashlib").sha256(json.dumps(tab).encode()).hexdigest()
    g=read("r306_gradient_gate.json")
    assert g["gradient_pass"] is True and all(g["criteria"].values()) and g["original_fd_tolerance"]==FDTOL
    assert g["c_full_native_and_transpose"]["entry_table_sha256"]==entry and g["c_full_native_and_transpose"]["core_sha256"]==CORE_SHA
    free,total=torch.cuda.mem_get_info()
    assert free>=FREE_MIN and total>ALLOC_CAP,(free,total)
    torch.cuda.set_per_process_memory_fraction(ALLOC_CAP/total,0)
    torch.set_num_threads(1)
    details=dict(core_sha256=CORE_SHA,entry_table_sha256=entry,runtime_sha256=LIB_SHA,gpu=torch.cuda.get_device_name(0),capacity=total,
                 initially_free=free,bounded_allocator_cap=ALLOC_CAP)
    write("runtime_"+sys.argv[1]+".json",details)
    event("R307_RUNTIME",details)

def load_base():
    s,r,sp=geometry()
    assert MARMOUSI_DH*2==COARSE_DH
    ref=read("author_summary.json")
    with np.load(IN/"author_result.npz",allow_pickle=False) as z:
        d={k:z[k].copy() for k in ("truth","initial","observed","wavelet","sources","receivers")}
    for n,v in (("truth","true"),("initial","smooth")):
        assert d[n].dtype==np.float32 and d[n].shape==COARSE
        assert np.array_equal(d[n],load_marmousi(v)[::2,::2]),n
    assert array_sha(d["truth"])==ref["truth_sha256"] and array_sha(d["observed"])==ref["observed_sha256"]
    assert d["observed"].shape==(20,COARSE_NT,NREC,1) and d["observed"].dtype==np.float32
    assert np.array_equal(s,d["sources"]) and np.array_equal(r,d["receivers"])
    t=np.arange(COARSE_NT,dtype=np.float32)*COARSE_DT
    assert np.array_equal(ricker(t-.14,f=10.).astype(np.float32),d["wavelet"])
    d["sample"]=sp
    return d

def build(data,fine):
    if not fine:return dict(shape=COARSE,dh=COARSE_DH,dt=COARSE_DT,nt=COARSE_NT,abcn=ABCN_COARSE,stride=1,
                             s=data["sources"],r=data["receivers"],w=data["wavelet"],truth=data["truth"],initial=data["initial"],target=data["observed"])
    t=np.arange(NT_FINE,dtype=np.float32)*(COARSE_DT/TIME_FACTOR)
    unit=ricker(t-.14,f=10.).astype(np.float32)
    assert np.allclose(unit[::TIME_FACTOR],data["wavelet"],rtol=1e-7,atol=1e-7)
    final=dict(shape=FINE,dh=COARSE_DH/RATIO,dt=COARSE_DT/TIME_FACTOR,nt=NT_FINE,abcn=ABCN_FINE,stride=TIME_FACTOR,
               s=data["sources"]*RATIO,r=data["receivers"]*RATIO,w=(unit*(RATIO/TIME_FACTOR)**2).astype(np.float32))
    for label in ("truth","initial"):
        coarse=torch.tensor(data[label],device=DEVICE)
        fine_tensor=F.interpolate(coarse[None,None],size=FINE,mode="bilinear",align_corners=True)[0,0].contiguous()
        final[label]=fine_tensor.cpu().numpy().copy()
    received=dict(shape=list(FINE),fine_dt_s=final["dt"],fine_dh_m=final["dh"],nt=NT_FINE,abcn=ABCN_FINE,
                  source_hz=10.,source_delay_s=.14,source_multiplier=9/64,source_sha256=array_sha(final["s"]),
                  receiver_sha256=array_sha(final["r"]),wavelet_sha256=array_sha(final["w"]),sample_sha256=array_sha(data["sample"]),
                  truth_model_sha256=array_sha(final["truth"]),initial_model_sha256=array_sha(final["initial"]))
    write("fine_inputs.json",received)
    return final

def make(spec):
    x=PropTorch(Acoustic(device=DEVICE,spatial_order=8),shape=spec["shape"],dh=spec["dh"],dt=spec["dt"],nt=spec["nt"],
                abcn=spec["abcn"],impl="c",memory=Ckpt(mode="chunk",chunks=CHUNK,storage="gpu"))
    b=x._backend_impl
    assert x.impl=="c" and b.use_ckpt and b.ckpt_mode=="chunk" and b.ckpt_storage=="gpu" and b.ckpt_chunks==CHUNK
    assert b.backward_ckpt_func is not None and not (b.boundary_saving_config or {}).get("enabled",False)
    assert not getattr(b,"_image_method_active",False) and not getattr(b,"_dd_cut_mask",0)
    pad=tuple(map(int,b._runtime_padding()))
    assert pad==(spec["abcn"]+M,)*4,pad
    sh=(spec["shape"][0]+pad[2]+pad[3],spec["shape"][1]+pad[0]+pad[1])
    assert tuple(b.shape_cuda)==sh
    return x,b,pad

def assert_active_ckpt(y):
    todo=[y.grad_fn];seen=set();matches=[]
    while todo:
        o=todo.pop()
        if o is None or o in seen:continue
        seen.add(o)
        if type(o).__name__=="WrapperBackward":matches.append(o)
        todo.extend(c for c,_ in o.next_functions if c is not None)
    assert len(matches)==1,(len(matches),[type(x).__name__ for x in seen])
    x=matches[0]
    assert x.use_checkpoint is True and x.use_recursive_checkpoint is False and x.use_boundary_saving is False
    return True

def samples(raw,spec,n):
    assert tuple(raw.shape)==(n,spec["nt"],NREC,1) and raw.dtype==torch.float32
    y=raw[:,spec["stride"]-1::spec["stride"]]
    assert tuple(y.shape)==(n,COARSE_NT,NREC,1)
    return y

def forward(p,spec,v,ids):
    ids=np.asarray(ids,dtype=np.int64)
    with torch.no_grad():
        y=p(spec["w"],spec["s"][ids],spec["r"][ids],models=[v])
        assert y.grad_fn is None and not y.requires_grad
        s=samples(y,spec,len(ids)).clone()
        assert torch.isfinite(s).all()
    return s

def truth_and_initial_replay(spec):
    gate=read("r300_physical_gate.json")
    check_physical_gate(gate)
    p,b,_=make(spec)
    waves={}
    rows=[]
    for n,want in PHYSICS_SHA.items():
        v=torch.tensor(spec[n],device=DEVICE)
        ys=[]
        tick=time.monotonic()
        for i in range(20):ys.append(forward(p,spec,v,[i]).cpu().numpy().copy())
        y=np.concatenate(ys,axis=0)
        got=array_sha(y)
        row=dict(model=n,shape=list(y.shape),actual_sha256=got,archived_r300_sha256=want,
                    bitwise_same=got==want,seconds=time.monotonic()-tick)
        rows.append(row);write("fine_forward_replay.json",rows);event("R307_FINE_FORWARD_REPLAY",row)
        assert got==want,"Fine-grid single-shot replay did not match R300 archive; do not differentiate a new operator."
        waves[n]=y
    assert not b.checkpoints and not b.checkpoint_replay,"No-grad call allocated checkpoint buffers."
    del p,b
    cleanup()
    spec["target"]=waves["truth"]
    return waves["initial"][list(SHOT_IDS)]

def vjp(spec,ids,weight):
    cleanup()
    free,_=torch.cuda.mem_get_info()
    assert free>=FREE_MIN,free
    torch.cuda.reset_peak_memory_stats()
    tick=time.monotonic()
    p,b,pad=make(spec)
    sh=tuple(b.shape_cuda)
    lay=b._cuda_layout()
    assert list(lay.checkpoint_slot_axes)==[None,None,"x","z","x","z"]
    bound=memory_bounds(sh,b._aux_slab_len(2),b._aux_slab_len(0),spec["nt"],batch=len(ids))
    assert bound["principal_bytes"]<4*GIB,bound
    assert spec["stride"]==1 or len(ids)==1,"Fine B>1 not authorized by the memory gate."
    a=np.asarray(ids,dtype=np.int64)
    yref=torch.from_numpy(spec["target"][a]).to(DEVICE)
    vr=torch.tensor(spec["initial"],device=DEVICE,requires_grad=True)
    inner=(slice(pad[2],-pad[3]),slice(pad[0],-pad[1]))
    assert tuple(vr.shape)==spec["shape"]
    assert EdgePadding.forward is TORCH_FWD
    EdgePadding.backward=staticmethod(corrected_backward)
    try:
        raw=p(spec["w"],spec["s"][a],spec["r"][a],models=[vr])
        assert assert_active_ckpt(raw)
        y=samples(raw,spec,len(a))
        pv=b.models_padded[0]
        assert pv.requires_grad and pv[inner].shape==vr.shape and tuple(pv.shape)==sh
        pv.retain_grad()
        a_y=lowpass(y)
        a_ref=lowpass(yref)
        L=(a_y-a_ref).square().mean()*weight
        sy,w_raw=torch.autograd.grad(L,(y,raw),retain_graph=True)
        expected=2.*lowpass(a_y.detach()-a_ref,)/y.numel()*weight
        s_exp=torch.zeros_like(raw);s_exp[:,spec["stride"]-1::spec["stride"]]=expected
        L.backward()
        assert vr.grad is not None and pv.grad is not None and torch.isfinite(vr.grad).all() and torch.isfinite(pv.grad).all()
        # Runtime tape/snapshot dimensions certify no silent Full fallback.
        counts={int(x.shape[0]) for x in b.checkpoints}
        assert counts=={bound["expected_count"]} and len(b.checkpoints)==6
        assert len(b.checkpoint_replay)==1 and tuple(b.checkpoint_replay[0].shape)==(CHUNK,len(a),*sh)
        store_bytes=lambda ts:sum(x.numel()*x.element_size() for x in ts)
        assert store_bytes(b.checkpoints)==bound["snapshot_bytes"] and store_bytes(b.checkpoint_replay)==bound["replay_bytes"]
        assert all(x.is_cuda and x.dtype==torch.float32 for x in (*b.checkpoints,*b.checkpoint_replay))
        vg=vr.grad.detach(); bg=pv.grad.detach()
        folded=replicate_transpose(bg,pad)
        outside=bg.clone();outside[inner]=0.
        desc=dict(shots=ids,weight=weight,mode="native_cuda_Ckpt_chunk_gpu",loss=float(L.detach()),
                  padding=list(pad),model_shape=list(vr.shape),physical_chain_relative=trr(vg,folded),
                  sampled_cotangent_relative=trr(sy,expected),raw_sampling_transpose_relative=trr(w_raw,s_exp),
                  halo_ratio=tnorm(outside)/max(tnorm(bg),1e-30),halo_fold_relative=trr(folded,bg[inner]),
                  observed_sha256=array_sha(spec["target"][a]),predicted_sha256=array_sha(y.detach().cpu().numpy()),
                  layout=bound,allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                  reserved_peak_bytes=torch.cuda.max_memory_reserved(),elapsed_s=time.monotonic()-tick)
        assert 0<desc["allocated_peak_bytes"]<=desc["reserved_peak_bytes"]<=ALLOC_CAP
        assert max(desc[k] for k in ("physical_chain_relative","sampled_cotangent_relative","raw_sampling_transpose_relative"))<=CHAIN_TOL
        assert min(desc["halo_ratio"],desc["halo_fold_relative"])>1e-8
        return dict(desc=desc,v=vg.cpu().numpy().copy(),p=bg.cpu().numpy().copy(),prediction=y.detach().cpu().numpy().copy(),
                    cotangent=sy.detach().cpu().numpy().copy())
    finally:EdgePadding.backward=staticmethod(ORIGINAL)

def combine(z):
    return dict(v=sum(x["v"].astype(np.float64) for x in z),p=sum(x["p"].astype(np.float64) for x in z),
                prediction=np.concatenate([x["prediction"] for x in z]),cotangent=np.concatenate([x["cotangent"] for x in z]),
                loss=sum(x["desc"]["loss"] for x in z))

def probes(fine):
    rng=np.random.default_rng(1234)
    qs=[]
    for _ in range(4):
        a=gaussian_filter(rng.normal(size=COARSE),sigma=5)
        q=torch.tensor(a/np.max(np.abs(a)),device=DEVICE,dtype=torch.float32)
        if fine:
            q=F.interpolate(q[None,None],size=FINE,mode="bilinear",align_corners=True)[0,0].contiguous()
        qs.append(q)
    return qs

def audit_fd(spec,z,stage):
    p,b,_=make(spec)
    qlist=probes(spec["stride"]>1)
    v=torch.tensor(spec["initial"],device=DEVICE)
    tgt=torch.from_numpy(spec["target"][list(SHOT_IDS)]).to(DEVICE)
    lp=lowpass(tgt)
    cot=torch.from_numpy(z["cotangent"]).to(DEVICE)
    def predict(v):
        return torch.cat([forward(p,spec,v,[i]) for i in SHOT_IDS],dim=0)
    rows=[]
    for i,q in enumerate(qlist):
        ad=float(np.sum(z["v"]*q.cpu().numpy(),dtype=np.float64))
        ladder=[]
        for h in FD_H:
            yp=predict(v+h*q); ym=predict(v-h*q)
            f=lambda y:(lowpass(y)-lp).square().mean()
            fd=float((f(yp).double()-f(ym).double()).item())/(2*h)
            dot=float(((yp.double()-ym.double())*cot.double()).sum().item())/(2*h)
            ladder.append(dict(h=h,fd=fd,relative=scalar_relative(fd,ad),receiver_vjp=dot,receiver_relative=scalar_relative(dot,ad)))
        row=dict(direction=i,sha256=array_sha(q.cpu().numpy()),adjoint=ad,ladder=ladder,passed=ladder_ok(ladder))
        rows.append(row)
        write(stage+"_fd_ladder.json",rows)
        event("R307_FD",dict(stage=stage,direction=i,passed=row["passed"],relative=[r["relative"] for r in ladder]))
    return all(x["passed"] for x in rows)

def coarse(data):
    spec=build(data,False)
    batch=vjp(spec,list(SHOT_IDS),1.)
    one=combine([batch])
    write("coarse_batched_ckpt.json",batch["desc"])
    serial=[vjp(spec,[i],.5) for i in SHOT_IDS]
    z=combine(serial)
    for i,x in zip(SHOT_IDS,serial):write(f"coarse_ckpt_shot{i}.json",x["desc"])
    with np.load(IN/"r306_patched_raw.npz",allow_pickle=False) as a:
        ref=yref=a["prediction"]
        expected_pad=a["pad"]
        r306=read("r306_gradient_gate.json")["c_full_native_and_transpose"]
        assert array_sha(ref)==r306["forward_sha256"] and list(expected_pad)==r306["pad"]
        assert np.array_equal(batch["desc"]["padding"],expected_pad)
        checks=dict(forward_bitwise_vs_full=bool(np.array_equal(one["prediction"],ref)),
                    folded_gradient_vs_full=relative(one["v"],a["gradient"]),
                    padded_gradient_vs_full=relative(one["p"],a["padded_gradient"]),
                    loss_vs_full=scalar_relative(one["loss"],r306["fp32_objective"]),
                    serial_forward_bitwise_vs_batched=bool(np.array_equal(z["prediction"],one["prediction"])),
                    serial_folded_vs_batch=relative(z["v"],one["v"]),serial_padded_vs_batch=relative(z["p"],one["p"]),
                    serial_loss_vs_batch=scalar_relative(z["loss"],one["loss"]))
    allowed=checks["forward_bitwise_vs_full"] and checks["serial_forward_bitwise_vs_batched"] and all(x<=REPLAY_TOL for k,x in checks.items() if "bitwise" not in k)
    write("coarse_equivalence.json",dict(mode_comparison=checks,equivalent=allowed,tolerance=REPLAY_TOL,
        archived_r306_core_sha256=CORE_SHA,planned_next="fine only after equivalent and original FD pass"))
    event("R307_COARSE_EQUIVALENCE",dict(passed=allowed,**checks))
    np.savez_compressed(OUT/"coarse_ckpt.npz",prediction=z["prediction"],gradient=z["v"],padded_gradient=z["p"],data_cotangent=z["cotangent"])
    assert allowed,"Coarse Ckpt did not match repaired Full. Fine gradient not started."
    passed=audit_fd(spec,z,"coarse")
    proof=dict(passed=passed,stage="coarse",checks=checks,ckpt_segment_steps=CHUNK,fd_tolerance=FDTOL,notes=ELEMS)
    write("coarse_gate.json",proof)
    event("R307_COARSE_GATE",proof)
    assert passed,"Coarse Ckpt failed original finite difference gate; fine gradient not started."

def fine(data):
    prev=json.loads((OUT/"coarse_gate.json").read_text())
    assert prev["passed"] is True and prev["ckpt_segment_steps"]==CHUNK
    assert prev["checks"]["forward_bitwise_vs_full"] is True and prev["checks"]["serial_forward_bitwise_vs_batched"] is True
    spec=build(data,True)
    v0=truth_and_initial_replay(spec)
    arms=[]
    for i in SHOT_IDS:
        x=vjp(spec,[i],1./len(SHOT_IDS))
        j=list(SHOT_IDS).index(i)
        assert np.array_equal(x["prediction"],v0[j:j+1]),"Fine Ckpt changed baseline observed forward."
        write(f"fine_ckpt_shot{i}.json",x["desc"])
        event("R307_FINE_SHOT",x["desc"])
        arms.append(x)
    z=combine(arms)
    np.savez_compressed(OUT/"fine_ckpt.npz",prediction=z["prediction"],gradient=z["v"],
                        padded_gradient=z["p"],data_cotangent=z["cotangent"],shots=np.array(SHOT_IDS))
    passed=audit_fd(spec,z,"fine")
    result=dict(passed=passed,stage="fine_native",scope=ELEMS,shape=FINE,dh_m=COARSE_DH/3,dt_s=COARSE_DT/8,
                shots=list(SHOT_IDS),fine_R300_truth_initial_bitwise=True,
                original_fd_tolerance=FDTOL,original_native_vs_eager="coarse R306 only; fine eager not evaluated",
                no_l2_or_qvot=True,no_channel9=True,notes="Native Ckpt on fixed fine grid only; not a 20-shot gradient or inversion acceptance.")
    write("fine_gate.json",result)
    event("R307_FINE_GATE",result)
    assert passed,"Fine native original 1% FD ladder not satisfied. Preserve logs and stop."

def main():
    mode=sys.argv[1]
    assert mode in ("coarse","fine")
    try:
        control_runtime()
        f=coarse if mode=="coarse" else fine
        f(load_base())
    except Exception as exc:
        write(mode+"_blocker.json",dict(passed=False,stage=mode,reason=repr(exc),fresh_fine_in_coarse_process=False,no_channel9=True))
        raise

if __name__=="__main__":main()
