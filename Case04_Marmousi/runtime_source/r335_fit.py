"""R335 paired exact R285 nodal Adam schedule on common original-grid FP64.
Only training gathers enter this process. No cone, spline, gain tuning, or adaptive budget.
"""
import hashlib,json,math,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
import r307_audit as r
import r316_l2 as a
from r307_math import *
from r307_audit import DEVICE,OUT,write,event,tnorm
from r316_l2 import Discrete,assess64,lp,memory,predict
from qgraph import JointGraph
from fp64_candidate_launcher import ExactFP64Acoustic

INPUT=Path(os.environ["R335_TRAIN_INPUT"])
CUDA=OUT/"same_grid_fp64_prototype.cu"
METHODS=("L2","Q")
FULL=np.arange(20)
BLOCKS=((25,30.,3.),(75,18.,6.),(200,10.,12.))
EPS=2.4
WEIGHTS=(.25,.2,1.,8.)
FP64_PCG_RTOL=1.e-9
FD_REF_GRAPH_RTOL=5.e-11
OBS_SHOT_HASH="993db9ef09c7c2b6af10fd6b5fe42df0c0fa68ccb96a8164ef66010a60bf8f02"
LR_HASH="21c5bbb6ad5939d6f9004d495db5e0f17987276a87e25ffa5741ec6f2882211b"
FULL_TRAIN_MASK_SHA="015f64db5629820ac0fcba8236a64a6f4a7bdb6d3ed7b09ce8eeabfe1925a327"
FRESH_GAPS=(1,3,5,7,10,12,14,17)
FRESH_X=(100,158,215,272,358,416,473,559)
FRESH_HASH="333d7330911bfd3fbc5a9b505232a83654e194cf9d19ac08c86037bf3a9d9132"
INPUT_SHA={
 "initial":"db640ea7ecb1510605a1022b97c55f7f03caaff1f21bc3327e5b6fcca4445247",
 "observed":"4c70104cfe77c81d9245c32409a1ae8ebb484ebdc77c0970947df4894e373afb",
 "wavelet":"e7e142ae4c73ac0d32211ebec60582c8f70e32fc5376af106b65f0a0bb1964e1",
 "sources":"bf6176e9efb4a299a1af5f4b8fb91ed009885ca030ba1ea8ce8b3074237cff11",
 "receivers":"46e1c60ded3d864235023f60c16fcf69be811a3596907f86551a65371712d82a"}

def safe(x):
    assert tuple(x.shape)==COARSE and x.dtype==torch.float64 and x.is_cuda and torch.isfinite(x).all()
    assert float(x.min())>0. and float(x.max())*.002/25.<.5,"Unsafe speed/CFL; no model or step clipping"

def thermo():
    raw=subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],text=True,timeout=15).strip()
    assert raw.isdigit() and 0<int(raw)<87,"Temperature guard; preserve partial, never touch another process"
    return {"temperature_c":int(raw),**memory()}

def nsave(path,v):
    assert isinstance(v,np.ndarray) and np.isfinite(v).all()
    temp=path.with_name(path.name+".tmp")
    with temp.open("xb") as f:
        np.save(f,v,allow_pickle=False);f.flush();os.fsync(f.fileno())
    assert not path.exists()
    os.replace(temp,path);path.chmod(0o444)
    return {"array_sha":array_sha(v),"file_sha":path_sha(path),"dtype":str(v.dtype),"shape":list(v.shape)}

def acquire_cp(spec,x):
    p=r.make(spec)[0]
    stock=predict(p,spec,x.float(),FULL)
    assert array_sha(stock.cpu().numpy())=="1a551dd894ca699c3d6972bf5ba72f8dccef21eb2dfd389f46088b3b4eb82536"
    D=Discrete(p,spec,FULL)
    cp=D.cp.detach().clone().double().contiguous()
    D.close()
    return cp

def say(k,v):event("R335S3_"+k,v)
def get(path):return json.loads(path.read_text())
def sdot(x,y):return float((x.double()*y.double()).sum())

def schedule():
    rng=np.random.default_rng(0)
    values=[];idx=[]
    for stage,(count,lr,hz) in enumerate(BLOCKS):
        for i in range(count):
            factor=1.0 if i<count//2 else .2+.8*.5*(1+np.cos(np.pi*(i-count//2)/max(1,count-1-count//2)))
            idx.append(rng.choice(20,size=8,replace=False))
            values.append((stage,i,hz,float(lr*factor)))
    seq=np.stack(idx)
    assert len(seq)==len(values)==300 and array_sha(seq)==OBS_SHOT_HASH
    assert array_sha(np.asarray([x[3] for x in values],dtype="<f8"))==LR_HASH
    assert [i+1 for i,v in enumerate(values) if v[1]==0]==[1,26,101]
    return seq,values

def geometry_report(s):
    x=s[:,0]
    gaps=np.asarray(FRESH_GAPS)
    diff=x[1:]-x[:-1]
    old=np.concatenate((x,(x[:-1]+x[1:])//2,x[:-1]+diff//3,x[:-1]+2*diff//3,x[:-1]+5*diff//6))
    new=x[gaps]+diff[gaps]//6
    fresh=np.column_stack((new,np.full(8,2,dtype=np.int64))).astype("<i8")
    assert tuple(new.tolist())==FRESH_X and array_sha(fresh)==FRESH_HASH and not set(new).intersection(old)
    return fresh

def locked():
    r.control_runtime()
    with np.load(INPUT,allow_pickle=False) as data:
        assert set(data.files)==set(INPUT_SHA)
        d={k:data[k].copy() for k in INPUT_SHA}
    assert all(array_sha(d[k])==v for k,v in INPUT_SHA.items())
    assert d["initial"].dtype==np.float32 and d["initial"].shape==COARSE
    assert d["observed"].dtype==np.float32 and d["observed"].shape==(20,2000,200,1)
    assert hashlib.sha256(b"\x01"*d["observed"].size).hexdigest()==FULL_TRAIN_MASK_SHA
    assert d["wavelet"].dtype==np.float32 and d["wavelet"].shape==(2000,)
    assert all(np.isfinite(x).all() for x in d.values())
    s,recv,_=geometry()
    assert np.array_equal(s,d["sources"]) and np.array_equal(recv,d["receivers"])
    t=np.arange(COARSE_NT,dtype=np.float32)*COARSE_DT
    assert np.array_equal(r.ricker(t-.14,f=10.).astype(np.float32),d["wavelet"])
    spec=dict(shape=COARSE,dh=COARSE_DH,dt=COARSE_DT,nt=COARSE_NT,abcn=50,stride=1,s=s,r=recv,w=d["wavelet"])
    x=torch.as_tensor(d["initial"],device=DEVICE).double().contiguous()
    obs=torch.as_tensor(d["observed"],device=DEVICE).double().contiguous()
    assert array_sha(x.float().cpu().numpy())==INPUT_SHA["initial"]
    safe(x)
    return d,spec,x,obs

def gp_signal(y,ids,hz):
    ix=torch.as_tensor(np.argsort(ids),dtype=torch.long,device=y.device)
    return lp(y,hz).index_select(0,ix)[:,:,:,0].transpose(1,2).contiguous()

def graph(d,ids,f):
    return JointGraph(gp_signal(d[ids],ids,f),eps=EPS,q=WEIGHTS)

def data_value(y,d,ids,f,arm,G=None,rtol=FP64_PCG_RTOL):
    z=y.detach().requires_grad_(True)
    if arm=="L2":
        # Native R285 full mean square, not half-mean square.
        diff=lp(z,f)-lp(d,f)
        loss=diff.square().mean()
        co,=torch.autograd.grad(loss,(z,))
        assert r.trr(co,2.*lp(diff.detach(),f)/z.numel())<=1.e-11 and co.dtype==torch.float64
        return float(loss.detach()),co.detach().contiguous(),None
    assert arm=="Q" and G is not None
    zs=gp_signal(z,ids,f)
    val,dt,stat=G.solve(zs.detach(),tol=rtol,limit=600)
    co,=torch.autograd.grad(zs,(z,),grad_outputs=dt)
    undo=torch.as_tensor(np.argsort(np.argsort(ids)),dtype=torch.long,device=z.device)
    exp=lp(dt.transpose(1,2).unsqueeze(-1).index_select(0,undo),f)
    assert co.dtype==torch.float64 and r.trr(co,exp)<=1.e-11
    assert stat["residual"]<=rtol and stat["iterations"]<=600 and stat["scale"]<=1.e-6
    return val,co.detach().contiguous(),stat

def audit_pairs(G,yp,ym,obs,ids,f,h,arm):
    if arm=="L2":
        ep,em=lp(yp,f)-lp(obs,f),lp(ym,f)-lp(obs,f)
        return float(ep.square().mean()-em.square().mean())/(2.*h),float(((ep-em)*(ep+em)).mean())/(2.*h)
    def val(y):
        b=G.lift(gp_signal(y,ids,f))[0]-G.rho
        b-=b.mean();b*=G.m
        u,n,err=G.inverse(b,FD_REF_GRAPH_RTOL,600)
        assert n<=600 and err<=FD_REF_GRAPH_RTOL
        return b,u,float((b*u).sum())/(2.*G.m)
    bp,up,fp=val(yp);bm,um,fm=val(ym)
    return (fp-fm)/(2.*h),float(((bp-bm)*(up+um)).sum())/(4.*h*G.m)

def raw_report(y,obs,f):
    q=y-obs
    lpq=lp(y,f)-lp(obs,f)
    return dict(raw_relative=tnorm(q)/tnorm(obs),band_relative=tnorm(lpq)/tnorm(lp(obs,f)),band_MSE=float(lpq.square().mean()))

def whole_record(backend,v,obs,f,arm):
    y=backend.predict(v,FULL)
    G=graph(obs,FULL,f) if arm=="Q" else None
    f0,_,pc=data_value(y,obs,FULL,f,arm,G)
    return {**raw_report(y,obs,f),"primary":f0,"pcg":pc,"array_sha":array_sha(v.cpu().numpy()),
            "vmin":float(v.min()),"vmax":float(v.max())}

def audit(backend,spec,v,obs,ids,f,arm,dest):
    # R316's independent discrete probe object preserves caller shot order even when unsorted.
    p=r.make(spec)[0];_=predict(p,spec,v.float(),ids)
    D=Discrete(p,spec,ids)
    try:
        assert torch.equal(backend.cp,D.cp.double()),'FP64 CPML mismatch'
        ref=D.run(v)[0];now=backend.predict(v,ids);wave_error=r.trr(now,ref)
        assert wave_error<=2.e-8
        G=graph(obs,ids,f) if arm=="Q" else None
        fp,cot,_=data_value(now,obs[ids],ids,f,arm,G)
        fr,ct,_=data_value(ref,obs[ids],ids,f,arm,G,rtol=FD_REF_GRAPH_RTOL)
        resolution=100.*64.*np.finfo(np.float64).eps*max(abs(fp),abs(fr),1.e-20)/min(FD_H)
        yy,V=backend.value_receiver_pullback(v,ids,cot[None].contiguous())
        assert torch.equal(yy,now)
        rows=[];scope="batch8" if len(ids)==8 else "full20"
        for i,q in enumerate(r.probes(False)):
            q=q.double().contiguous()
            yy,jv=D.run(v,q);assert r.trr(yy,ref)<=1.e-12
            ad,j0,cj=sdot(V[0],q),sdot(ct,jv),sdot(cot,jv)
            s=[];d=[]
            for h in FD_H:
                plus,minus=v+h*q,v-h*q
                safe(plus);safe(minus)
                yp,ym=D.run(plus)[0],D.run(minus)[0]
                f1,f2=audit_pairs(G,yp,ym,obs[ids],ids,f,h,arm)
                recv=sdot(yp-ym,cot)/(2.*h)
                s.append(dict(h=h,fd=f2,receiver=recv));d.append(dict(h=h,fd=f1,receiver=recv))
            sr,sp=assess64(s,ad,j0,cj);dr,dp=assess64(d,ad,j0,cj)
            row=dict(arm=arm,band=f,scope=scope,direction=i,production_adjoint=ad,
                     independent_jvp=j0,receiver_jvp=cj,objective_roundoff_resolution=resolution,
                     direction_resolved=bool(min(abs(ad),abs(j0))>resolution),
                     passed=bool(sp and dp and min(abs(ad),abs(j0))>resolution),
                     stable_ladder=sr,direct_ladder=dr,reference_wave_relative=wave_error)
            rows.append(row)
            write(str((dest/(scope+"_fixed_derivative_gate.json")).relative_to(OUT)),rows)
        count=sum(x["passed"] for x in rows)
        say("DERIVATIVE_GATE",dict(arm=arm,band=f,scope=scope,passes=count,total=4,start_sha=array_sha(v.cpu().numpy()),**thermo()))
        return count==4
    finally:D.close()

def arm_train(backend,spec,initial,obs,seq,plan,name):
    model=initial.detach().clone().requires_grad_(True)
    assert array_sha(model.detach().cpu().numpy())==array_sha(initial.cpu().numpy())
    dest=OUT/("arm_"+name);dest.mkdir()
    nsave(dest/"velocity_0000.npy",model.detach().cpu().numpy())
    stage_sums=[];stamp_sum=0.;j=0
    with (dest/"training_history.jsonl").open("x") as record:
        for stage,(count,start_lr,f) in enumerate(BLOCKS):
            # The exact R285 state reset; default no weight decay, no AMSGrad.
            opt=torch.optim.Adam([model],lr=start_lr,eps=1.e-16)
            param=opt.param_groups[0]
            assert param["betas"]==(.9,.999) and param["eps"]==1.e-16 and param["weight_decay"]==0 and not param["amsgrad"]
            st=dest/f"band_{int(f)}Hz";st.mkdir()
            first_j=j
            gates=[]
            for ids in (seq[j],FULL):
                gates.append(audit(backend,spec,model.detach(),obs,ids,f,name,st))
                r.cleanup()
            assert all(gates),f"{name} {f} Hz derivative gate failed before optimizer phase"
            start=whole_record(backend,model.detach(),obs,f,name)
            prev_stamp=stamp_sum
            for i in range(count):
                k,ii,hz,lr=plan[j]
                assert (k,ii,hz)==(stage,i,f)
                param["lr"]=lr;idx=seq[j]
                before_v=model.detach().contiguous();safe(before_v)
                # Train forward and gradients identical across arms except data objective.
                torch.cuda.synchronize();ts=time.monotonic()
                opt.zero_grad()
                y=backend.predict(before_v,idx)
                G=graph(obs,idx,f) if name=="Q" else None
                loss,co,pc=data_value(y,obs[idx],idx,f,name,G)
                yf,v=backend.value_receiver_pullback(before_v,idx,co[None].contiguous())
                assert torch.equal(y,yf)
                g=v[0].detach().contiguous()
                gn=tnorm(g)
                assert math.isfinite(loss) and loss>=0 and math.isfinite(gn) and gn>=0 and torch.isfinite(g).all()
                model.grad=g
                opt.step()
                safe(model.detach())
                torch.cuda.synchronize();stamp_sum+=time.monotonic()-ts
                j+=1
                entry=dict(arm=name,stage=stage+1,frequency=f,step=j,step_in_band=i+1,lr=lr,
                           loss_before_optimizer=loss,gradient_norm=gn,shot_order=idx.tolist(),
                           pcg=pc,training_seconds=stamp_sum)
                if j%25==0 or i+1==count:
                    tmp=model.detach().cpu().numpy()
                    entry.update(nsave(dest/f"velocity_{j:04d}.npy",tmp))
                    entry.update(vmin=float(tmp.min()),vmax=float(tmp.max()),**thermo())
                    small={k:entry[k] for k in ("arm","frequency","step","lr","loss_before_optimizer","gradient_norm",
                                                "array_sha","file_sha","vmin","vmax","training_seconds","peak_reserved","temperature_c")}
                    say("CHECKPOINT",small)
                record.write(json.dumps(entry,allow_nan=False)+"\n");record.flush()
                del y,yf,G,co,v,g,before_v
            finish=whole_record(backend,model.detach(),obs,f,name)
            row=dict(arm=name,band=f,end_step=j,start_step=first_j+1,steps=count,
                     derivative_gates_passed=all(gates),start=start,finish=finish,
                     training_seconds=stamp_sum-prev_stamp,
                     no_success_or_winner_gate_on_misfit=True)
            stage_sums.append(row);say("STAGE",row)
            write(str((st/"stage_overview.json").relative_to(OUT)),row)
            del opt
            r.cleanup()
    assert j==300 and [x["steps"] for x in stage_sums]==[25,75,200]
    endpoint=nsave(OUT/f"sealed_{name}_v0300.npy",model.detach().cpu().numpy())
    assert endpoint["array_sha"]==stage_sums[-1]["finish"]["array_sha"]
    return dict(arm=name,steps=j,endpoint=endpoint,stages=stage_sums,training_seconds=stamp_sum)

def main():
    assert __debug__ and sys.argv[1:]==["paired300"]
    t0=time.monotonic()
    d,spec,x,obs=locked();thermo()
    seq,plan=schedule()
    fresh=geometry_report(spec["s"])
    p=dict(original_25m_full_grid=True,archetype="R285 redistributed300_decay via shared R332 exact-discrete FP64",
           source_combo=[141,681,25.,.002,2000,20,200,10.],
           same_init_author_sha=INPUT_SHA["initial"],training_obs_sha=INPUT_SHA["observed"],training_mask_sha=FULL_TRAIN_MASK_SHA,
           exact_precheck_shot_order_sha=OBS_SHOT_HASH,learning_rate_sha=LR_HASH,
           optimizer="Nodal Adam reset at every band; exact original epsilon, betas and rate curve; no cone, clipping or loss rescaling.",
           objectives={"L2":"R285 full low-pass waveform mean square (not half)","Q":"frozen joint R317 QVOT graph value"},
           bands=[3,6,12],steps_per_band=[25,75,200],both_complete_required_before_score=True,
           no_truth_held_fresh_input_to_optimizer=True,never_optimize_on_score=True,
           Q_weights=WEIGHTS,Q_epsilon=EPS,first_attempt_only=True,min_velocity_only_positive_guard=True,
           fresh_shot_geometry_sha=FRESH_HASH,fresh_shot_grid_indices=fresh.tolist(),
           legacy_R285_reference={"commit":"790d4e70d15092ed367c0a2179e7c002ca8e7e82",
                                 "run":49710367264,"job":153129184373,"score_comparable_to_matched_FP64_arm":False},
           former_constrained_R333_not_used_as_init_or_reference_control=True)
    write("protocol.json",p);say("PROTOCOL",p)
    cp=acquire_cp(spec,x)
    nsave(OUT/"cpml_coefficients_fp64.npy",cp.cpu().numpy())
    r.cleanup()
    runs={}
    with ExactFP64Acoustic(CUDA,cp,spec["w"],spec["s"],spec["r"]) as backend:
        for arm in METHODS:
            runs[arm]=arm_train(backend,spec,x,obs,seq,plan,arm)
            r.cleanup()
    assert [runs[x]["steps"] for x in METHODS]==[300,300]
    z=dict(complete_both=True,can_score=True,held_and_truth_opened_by_trainer=False,
           steps_by_arm={k:v["steps"] for k,v in runs.items()},
           endpoints={k:v["endpoint"] for k,v in runs.items()},
           fitness_stages={k:v["stages"] for k,v in runs.items()},
           training_seconds={k:v["training_seconds"] for k,v in runs.items()},
           observed_sha=INPUT_SHA["observed"],ordered_shot_sha=OBS_SHOT_HASH,
           fresh_sha=FRESH_HASH,wall_training_plus_gates=time.monotonic()-t0,
           no_gate_on_Q_beating_L2_and_no_posthoc_refit=True)
    write("training_seal.json",z)
    (OUT/"training_seal.json").chmod(0o444)
    say("TRAIN_SEALED",z)

if __name__=="__main__":
    try:main()
    except Exception as e:
        alert=dict(error=repr(e),paired_seal_complete=False,held_truth_scoring_allowed=False,
                   no_manual_fallback=True)
        write("training_blocker.json",alert);say("BLOCKER",alert)
        raise
