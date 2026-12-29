import json,math,os,time,sys,subprocess
from pathlib import Path
import numpy as np,torch
import r335_fit as b
import r307_audit as r
from r307_audit import trr
from r307_math import array_sha
from fp64_candidate_launcher import workspace_persistent_bytes
FULL=np.arange(20); BASE_W=(.25,.2,1.,8.); BASE_E=2.4
H=(.025,.0125); STEP=.25; BANDS=(3.,6.,12.)
OUT=Path(os.environ["R307_ROOT"])/"results"
def say(k,obj):print("R447_"+k,json.dumps(obj,allow_nan=False),flush=True)
def atomic(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2,sort_keys=True)+"\n");os.replace(tmp,p)
def graph(obs,f,eps,weights,groups=1):
    ids_list=np.array_split(FULL,groups)
    assert all(len(ids)>=2 for ids in ids_list)
    return [(ids,b.JointGraph(b.gp_signal(obs[ids],ids,f),eps=eps,q=weights)) for ids in ids_list]
def nl2_value(p,d):
    # Exact full-data native_global normalization. For nonzero data,
    # J=0.5*||p/||p||_2-d/||d||_2||_2^2.
    assert p.dtype==d.dtype==torch.float64 and p.shape==d.shape
    pf=p.reshape(-1);df=d.reshape(-1)
    a=torch.linalg.vector_norm(pf);b=torch.linalg.vector_norm(df)
    assert torch.isfinite(a) and torch.isfinite(b) and float(a)>0 and float(b)>0
    return .5*((pf/a-df/b).square().sum())
def native_test():
    # Analytic and autograd independent checks; compare original sealed NL2 function
    # if its exact source and runtime are still on this S2 installation.
    records=[]
    rng=np.random.default_rng(207)
    for shape,sc,sd in [((2,3,12),1.,1.),((3,4,13),.15,3.2),((2,5,7),12.,.2)]:
        pp=rng.normal(size=shape)*sc;dd=rng.normal(size=shape)*sd
        direction=rng.normal(size=shape);direction/=np.linalg.norm(direction)
        p=torch.tensor(pp,dtype=torch.float64,requires_grad=True);d=torch.tensor(dd,dtype=torch.float64)
        j=nl2_value(p,d);ga,=torch.autograd.grad(j,p)
        pf=pp.ravel();df=dd.ravel();a=np.linalg.norm(pf);b=np.linalg.norm(df);rho=np.dot(pf,df)/(a*b)
        jref=1.-rho;gref=(rho*pf/(a*a)-df/(a*b)).reshape(pp.shape)
        fd=(float(nl2_value(p.detach()+1e-5*torch.tensor(direction),d))-float(nl2_value(p.detach()-1e-5*torch.tensor(direction),d)))/2e-5
        deriv=float(np.sum(ga.numpy()*direction))
        inv=abs(float(nl2_value(7*p.detach(),.2*d))-float(j))
        errs=dict(shape=shape,objective=abs(float(j)-jref),gradient=float(np.linalg.norm(ga.numpy()-gref)/max(np.linalg.norm(gref),1e-30)),fd=abs(fd-deriv)/max(abs(deriv),1e-30),positive_scale_invariance=inv)
        assert errs["objective"]<1e-12 and errs["gradient"]<1e-12 and errs["fd"]<1e-6 and inv<1e-12,errs
        records.append(errs)
    p=torch.tensor(rng.normal(size=(2,3,12)),dtype=torch.float64,requires_grad=True)
    j=nl2_value(p,p.detach().clone());g,=torch.autograd.grad(j,p)
    assert float(j)<1e-25 and float(torch.linalg.vector_norm(g))<1e-12
    native=OUT/"native_reference.npz";source=[]
    if native.is_file():
        with np.load(native,allow_pickle=False) as z:
            for i in range(3):
                p=torch.tensor(z["p%d"%i],dtype=torch.float64,requires_grad=True);d=torch.tensor(z["d%d"%i],dtype=torch.float64)
                j=nl2_value(p,d);g,=torch.autograd.grad(j,p)
                fref=float(z["f%d"%i]);gref=z["g%d"%i].reshape(tuple(p.shape))
                valerr=abs(float(j)-fref);graderr=float(np.linalg.norm(g.numpy()-gref)/max(np.linalg.norm(gref),1e-30))
                assert valerr<=1e-10 and graderr<=1e-9,(i,valerr,graderr)
                source.append(dict(case=i,objective_error=valerr,gradient_relative_error=graderr))
    assert len(source)==3,"historical native NL2 equivalence gate is mandatory for formal run"
    receipt=dict(passed=True,analytic_autograd_fd=records,native_frozen_source_checked=bool(source),native_frozen_source_equivalence=source,independent_global_normalization=True,loss="half summed squared difference of separately L2-normalized full vectors")
    atomic(OUT/"nl2_native_audit.json",receipt);say("NATIVE_AUDIT",receipt)
def qeval(y,obs,f,G,method='NL2'):
    assert method=="NL2"
    z=y.detach().requires_grad_(True)
    p=b.lp(z,f)
    d=b.lp(obs,f).detach()
    assert tuple(p.shape)==tuple(d.shape)==(20,2000,200,1), (p.shape,d.shape)
    loss=nl2_value(p,d);co,=torch.autograd.grad(loss,z)
    v=float(loss)
    assert math.isfinite(v) and v>=0 and torch.isfinite(co).all()
    return v,co.detach().contiguous(),dict(method="NL2",residual=0.,groups=[],global_samples=p.numel())
def pull(eng,x,cot,y):
    r.cleanup();b.thermo()
    free,_=torch.cuda.mem_get_info();_,n=workspace_persistent_bytes(8,1)
    assert free>=n+12*(1<<30)
    yp,g=eng.value_receiver_pullback(x,FULL,cot[None].contiguous())
    assert trr(yp,y)<=2e-12 and torch.isfinite(g).all()
    return g[0].detach().contiguous()
def dot(a,b):return float((a.double()*b.double()).sum())
def refs(y,obs):
    results={}
    for f in BANDS:
        G=graph(obs,f,BASE_E,BASE_W)
        q,c,p=qeval(y,obs,f,G);del c,G
        results[str(int(f))]=q
    return results
def audit(eng,x,u,g,obs,f,G,method='Q'):
    adj=dot(g,u);rows=[]
    assert math.isfinite(adj) and adj<0
    for h in H:
        xp=x+h*u;xm=x-h*u;b.safe(xp);b.safe(xm)
        yp=eng.predict(xp,FULL);ym=eng.predict(xm,FULL)
        assert method=='NL2'
        d=b.lp(obs,f).detach()
        fd=(float(nl2_value(b.lp(yp,f),d))-float(nl2_value(b.lp(ym,f),d)))/(2*h)
        rows.append(dict(h=h,fd=fd,relative_error=abs(fd-adj)/max(abs(adj),1e-30)))
        del yp,ym
    return dict(adjoint=adj,fd=rows,pass_fd=max(z["relative_error"] for z in rows)<=.01)
import fp64_candidate_launcher as launch
import inspect,textwrap,hashlib,statistics,traceback
GIB=1<<30
def build_group():
    assert hashlib.sha256(Path(launch.__file__).read_bytes()).hexdigest()=="aee8485967643b13800e1025971731cd30d2546c0777b4bf8554558d9b0d4ab1"
    src=textwrap.dedent(inspect.getsource(launch.ExactFP64Acoustic._group))
    def change(old,new):
        nonlocal src
        assert src.count(old)==1,old
        src=src.replace(old,new)
    change("def _group(self,v,ids,cot):","def _group_reuse(self,v,ids,cot,saved=None,keep=False):")
    change("        _,K=self._args((state,v,self.cp,self.src,sx,self.rx,yu,None,0,t,n))\n        for i in range(NT):\n            t.value=i;self._launch(\"primal\",n,K,stream)", "        assert keep and saved is None\n        groups=(NT+self.chunk-1)//self.chunk\n        free,_=torch.cuda.mem_get_info(self.device)\n        assert free>=groups*STATES*n*8+12*(1<<30)\n        ck=torch.empty((groups,STATES,n),dtype=torch.float64,device=self.device)\n        life,K=self._args((state,v,self.cp,self.src,sx,self.rx,yu,None,0,t,n))\n        for i in range(NT):\n            if i%self.chunk==0:ck[i//self.chunk].copy_(state)\n            t.value=i;self._launch(\"primal\",n,K,stream)")
    change("        return yu\n","        return yu,ck\n")
    change("    assert free>=nbytes+round(12*(1<<30)),\"insufficient verified VRAM headroom\"\n    groups=(NT+self.chunk-1)//self.chunk\n    ck=torch.empty((groups,STATES,n),dtype=torch.float64,device=self.device)\n    lifetime,K=self._args((state,v,self.cp,self.src,sx,self.rx,yu,None,0,t,n))\n    for i in range(NT):\n        if i%self.chunk==0:ck[i//self.chunk].copy_(state)\n        t.value=i;self._launch(\"primal\",n,K,stream)","    assert saved is not None and not keep\n    groups=(NT+self.chunk-1)//self.chunk\n    yu,ck=saved\n    assert ck.shape==(groups,STATES,n) and ck.dtype==torch.float64 and yu.shape==(B,NT,NR,1)\n    assert free>=nbytes-ck.numel()*8+12*(1<<30),\"insufficient retained-checkpoint VRAM headroom\"")
    (OUT/"group_reuse.py").write_text(src)
    ns={};exec(compile(src,"group_reuse.py","exec"),vars(launch),ns)
    return ns["_group_reuse"]
def one(eng,group,x,obs,f,G,fast,method):
    r.cleanup();torch.cuda.reset_peak_memory_stats();b.thermo()
    torch.cuda.synchronize();t=time.perf_counter()
    if fast:
        v=eng._safe(x);saved=[]
        for i in range(0,len(FULL),8):
            ids=FULL[i:i+8];saved.append((ids,group(eng,v,ids,None,keep=True)))
        y=torch.cat([z[1][0] for z in saved],dim=0)
    else:y=eng.predict(x,FULL)
    torch.cuda.synchronize();t1=time.perf_counter()
    q,c,pc=qeval(y,obs,f,G,method);torch.cuda.synchronize();t2=time.perf_counter()
    if fast:
        r.cleanup();b.thermo();grads=[];i=0
        while saved:
            ids,pair=saved.pop(0)
            yi,gi=group(eng,v,ids,c[None,i:i+len(ids)].contiguous(),saved=pair)
            assert torch.equal(yi,y[i:i+len(ids)])
            grads.append(gi);i+=len(ids);del pair,yi,gi
        g=torch.stack(grads).sum(dim=0,dtype=torch.float64)[0].detach().contiguous()
        assert i==20 and torch.isfinite(g).all()
    else:g=pull(eng,x,c,y)
    torch.cuda.synchronize();t3=time.perf_counter()
    return (y.detach(),c.detach(),g.detach(),q),dict(seconds=t3-t,forward=t1-t,q_seconds=t2-t1,pull=t3-t2,peak_reserved=torch.cuda.max_memory_reserved(),peak_alloc=torch.cuda.max_memory_allocated(),pcg=pc)
def compare(a,b):
    err=dict(wave=trr(a[0],b[0]),cotangent=trr(a[1],b[1]),gradient=trr(a[2],b[2]),Q=abs(a[3]-b[3])/max(abs(b[3]),1.e-30))
    assert err["wave"]<=2.e-12 and err["cotangent"]<=1.e-9 and err["gradient"]<=1.e-9 and err["Q"]<=1.e-10,err
    return err
EARLY=(3.,6.,12.)
ANCHOR=json.loads(os.environ["ANCHOR_CONFIG"]); AE=tuple(map(float,ANCHOR["eps"])); AT=tuple(map(float,ANCHOR["time"])); AS=tuple(map(float,ANCHOR["species"])); AH=tuple(map(float,ANCHOR["shot"])); AR=tuple(map(float,ANCHOR["receiver"]))
assert len(AE)==len(AT)==3 and min(AE)>0 and min(AT)>0
def arm(name,qt=None,eps=None,species=None,shot=None,receiver=None,method="Q",trial=4.):
    qt=AT if qt is None else qt;eps=AE if eps is None else eps
    species=AS if species is None else species;shot=AH if shot is None else shot;receiver=AR if receiver is None else receiver
    assert len(qt)==len(eps)==3 and min(qt)>0 and min(eps)>0
    seq=lambda x: tuple(x) if isinstance(x,(tuple,list)) else (float(x),)*3
    sw,hw,rw=map(seq,(species,shot,receiver));assert all(len(v)==3 and min(v)>0 for v in (sw,hw,rw))
    return dict(name=name,method=method,eps_by_stage=eps,weights_by_stage=tuple(zip(sw,hw,rw,qt)),fixed_scale=0.,unit_trial_RMS=trial,depth_balance=True,depth_power=1.,depth_cap=8.,local_balance=False,frequencies=EARLY,steps=(25,75,200),maxcor=100,maxls=20,eval_per_step=3,velocity_bounds=[1000.,6000.])
def candidates(mode):
    assert mode=="nl2_formal300"
    p=arm("nl2_formal300",method="NL2")
    p.update(steps=(25,75,200),formal_plan=(25,75,200),diagnostic_only=False,objective="global_normalized_L2")
    return [p]
class BudgetStop(Exception):pass
def run_arm(eng,start,obs,p,reference_initial,group):
    from scipy.optimize import minimize
    name=p["name"];d=OUT/("arm_"+name);d.mkdir()
    x=start.clone().detach();t=time.monotonic();trace=[];audits=[];evals=[];stages=[];forward=reverse=nstep=0;path_length=0.;geometry_probes=[];qualifications=[];fast_count=0;standard_count=0;qualification_extra_forward=0;qualification_extra_reverse=0
    np.save(d/"velocity_0000.npy",x.cpu().numpy(),allow_pickle=False)
    lower,upper=p["velocity_bounds"];shape=tuple(x.shape)
    assert float(x.min())>lower and float(x.max())<upper
    for stage,(f,ns) in enumerate(zip(p["frequencies"],p["steps"])):
        G=graph(obs,f,p["eps_by_stage"][stage],p["weights_by_stage"][stage]) if p["method"]=="Q" else [(FULL,None)];base=x.cpu().numpy().copy();stage_start=nstep
        # Stage-wise numerical qualification of the exact R371 cached path.
        baseline,bt=one(eng,group,x,obs,f,G,False,p["method"])
        fast=True
        try:
            candidate,ft=one(eng,group,x,obs,f,G,True,p["method"])
            qualification_extra_forward+=1;qualification_extra_reverse+=1
            err=compare(candidate,baseline)
            fast=bt["seconds"]/ft["seconds"]>=1.03
            record=dict(stage=stage,frequency=f,passed=True,fast=fast,errors=err,baseline=bt,reuse=ft)
            del candidate
        except (AssertionError,RuntimeError) as exc:
            fast=False;record=dict(stage=stage,frequency=f,passed=False,fast=False,error=repr(exc))
        qualifications.append(record);atomic(d/"reuse_qualification.json",qualifications);say("REUSE_QUALIFICATION",dict(arm=name,**record))
        # The reference evaluation above supplies the exact stage gradient; subsequent
        # optimizer evaluations use reuse only if the stage qualification passes.
        y,c,g,q0=baseline;pc=bt["pcg"];del baseline
        forward+=1;reverse+=1;standard_count+=1
        r.cleanup()
        assert q0>0 and math.isfinite(q0)
        # Data-space sensitivity only; no additional inversion objective, no L2,
        # no true model. Perturb one geometry axis on exactly the same waveform.
        for axis in ((0,1,2,3) if p["method"]=="Q" else ()):
            alt=None;ac=None
            try:
                w=list(p["weights_by_stage"][stage]);w[axis]*=2.
                alt=graph(obs,f,p["eps_by_stage"][stage],tuple(w))
                aq,ac,ap=qeval(y,obs,f,alt,"Q")
                nc=math.sqrt(max(dot(c,c),1e-300));na=math.sqrt(max(dot(ac,ac),1e-300))
                cos=max(-1.,min(1.,dot(c,ac)/(nc*na)))
                z=dict(stage=stage,frequency=f,axis=axis,weight_multiplier=2.,Q_ratio=aq/q0,cotangent_cosine=cos,cotangent_direction_distance=math.sqrt(max(0.,2.-2.*cos)),cotangent_norm_ratio=na/nc,passed=True)
            except (RuntimeError,AssertionError) as exc:
                z=dict(stage=stage,frequency=f,axis=axis,passed=False,error=repr(exc))
            finally:
                del alt,ac;r.cleanup()
            geometry_probes.append(z);atomic(d/"geometry_sensitivity.json",geometry_probes);say("GEOMETRY_SENSITIVITY",dict(arm=name,**z))
        g0=g.cpu().numpy().copy();rms=lambda v:float(np.sqrt(np.mean(v*v)))
        gp=rms(g0);assert gp>0
        P=np.ones(shape,dtype=np.float64)
        if p["depth_balance"]:
            row=np.sqrt(np.mean(g0*g0,axis=1))
            P[:]=np.clip((gp/np.maximum(row,.01*gp))**p["depth_power"],.25,p["depth_cap"])[:,None]
            if p["local_balance"]:
                from scipy.ndimage import gaussian_filter
                local=np.sqrt(np.maximum(gaussian_filter(g0*g0,sigma=(6.,12.),mode="reflect"),0.))
                ratio=np.sqrt(np.maximum(row,.01*gp)[:,None]/np.maximum(local,.01*gp))
                P=np.clip(P*np.clip(ratio,.5,2.),.25,8.)
        np.save(d/("preconditioner_stage%d.npy"%stage),P,allow_pickle=False)
        scale=p["fixed_scale"] or math.sqrt(p["unit_trial_RMS"]*q0/rms(P*g0))
        D=np.ascontiguousarray(scale*np.sqrt(P));assert np.isfinite(D).all() and np.min(D)>0
        np.save(d/("variable_scale_stage%d.npy"%stage),D,allow_pickle=False)
        gg=torch.as_tensor(P,device=x.device,dtype=x.dtype)*g
        u=(-gg/gg.square().mean().sqrt()).contiguous()
        if stage==0:np.save(d/"initial_raw_gradient.npy",g0,allow_pickle=False)
        check=audit(eng,x,u,g,obs,f,G,p["method"]);forward+=4
        zu=u.cpu().numpy()/D;trans=float(np.sum((D*g0/q0)*zu));physical=dot(g,u)/q0
        check.update(stage=stage,frequency=f,step_before=nstep,scaled_derivative=trans,physical_derivative_div_q0=physical,scaled_error=abs(trans-physical)/max(abs(physical),1e-30))
        audits.append(check);atomic(d/"gradient_audits.json",audits);say("AUDIT",dict(arm=name,**check));assert check["pass_fd"] and check["scaled_error"]<=1.e-10
        raw=b.raw_report(y,obs,f);zero=np.zeros(base.size,dtype=np.float64)
        cache=dict(z=zero.copy(),model=base.copy(),q=q0,grad=(D*g0/q0).ravel().copy(),raw=raw,pc=pc)
        del y,c,g,gg,u
        count=1;cap=ns*p["eval_per_step"];last_q=q0
        def fun(z):
            nonlocal cache,count,forward,reverse,fast_count,standard_count
            if np.array_equal(z,cache["z"]):return cache["q"]/q0,cache["grad"].copy()
            if count>=cap:raise BudgetStop("hard objective/gradient budget")
            v=base+D*z.reshape(shape);vt=torch.as_tensor(v,device=x.device,dtype=x.dtype).contiguous();b.safe(vt)
            assert float(vt.min())>=lower-1.e-8 and float(vt.max())<=upper+1.e-8
            b.thermo();vals,tm=one(eng,group,vt,obs,f,G,fast,p["method"]);pred,c,g,q=vals;pc=tm["pcg"];del vals
            forward+=1;reverse+=1;count+=1
            if fast:fast_count+=1
            else:standard_count+=1
            gz=(D*g.cpu().numpy()/q0).ravel().copy();assert np.isfinite(gz).all()
            raw=b.raw_report(pred,obs,f)
            cache=dict(z=z.copy(),model=v.copy(),q=q,grad=gz,raw=raw,pc=pc)
            e=dict(stage=stage,frequency=f,objective_evals=count,accepted_before=nstep,Q=q,normalized_Q=q/q0,gradient_inf=float(np.max(np.abs(gz))),explicit_forward_calls=forward,reverse_calls=reverse)
            evals.append(e);atomic(d/"evaluations.json",evals);say("EVAL",dict(arm=name,**e))
            del pred,c,g,vt
            return q/q0,gz.copy()
        def callback(z):
            nonlocal x,nstep,path_length,last_q
            if not np.array_equal(z,cache["z"]):fun(z)
            v=torch.as_tensor(cache["model"],device=x.device,dtype=x.dtype).contiguous();b.safe(v)
            step=float((v-x).square().mean().sqrt());path_length+=step;nstep+=1
            assert cache["q"]<=last_q and step>0, "formal step must be non-increasing and nonzero"
            row=dict(arm=name,step=nstep,stage=stage,frequency=f,Q_before=last_q,Q_after=cache["q"],Q_descended=True,step_rms=step,cumulative_RMS_path=path_length,net_RMS_from_initial=float((v-start).square().mean().sqrt()),explicit_forward_calls=forward,reverse_calls=reverse,raw_after=cache["raw"],pcg_after=cache["pc"],model_sha=array_sha(v.cpu().numpy()),elapsed_seconds=time.monotonic()-t)
            np.save(d/("velocity_%04d.npy"%nstep),v.cpu().numpy(),allow_pickle=False);trace.append(row);atomic(d/"trace.json",trace);say("STEP",row)
            x=v.detach();last_q=cache["q"]
        bounds=list(zip(((lower-base)/D).ravel(),((upper-base)/D).ravel()))
        setting=dict(stage=stage,frequency=f,eps=p["eps_by_stage"][stage],weights=p["weights_by_stage"][stage],Q0=q0,scale=scale,scale_min=float(D.min()),scale_max=float(D.max()),raw_gradient_rms=gp,unit_gradient_physical_rms=rms(D*D*g0/q0),maxiter=ns,maxfun=cap,maxcor=p["maxcor"],maxls=p["maxls"])
        say("STAGE",dict(arm=name,**setting))
        reason="";status=None
        try:
            res=minimize(fun,zero,method="L-BFGS-B",jac=True,bounds=bounds,callback=callback,options=dict(maxiter=ns,maxfun=cap,maxcor=p["maxcor"],maxls=p["maxls"],ftol=0.,gtol=0.))
            reason=str(res.message);status=int(res.status)
            if not res.success and status!=1:raise RuntimeError("L-BFGS-B failure: "+reason)
        except BudgetStop as e:reason=str(e);status=1
        finally:
            stages.append(dict(**setting,accepted_steps=nstep-stage_start,evals=count,termination=reason,status=status,first_step=stage_start,last_step=nstep))
            atomic(d/"stage_receipts.json",stages);say("STAGE_END",dict(arm=name,**stages[-1]))
        assert nstep-stage_start==ns and count<=cap
        del G,cache;r.cleanup()
    y=eng.predict(x,FULL);forward+=1;rf={};ratios={}
    receipt=dict(complete=True,config=p,steps=nstep,planned_steps=sum(p["steps"]),stages=stages,non_descending_steps=sum(not z["Q_descended"] for z in trace),total_RMS_path=path_length,net_RMS_from_initial=float((x-start).square().mean().sqrt()),forward_calls=forward,forward_shots=forward*20,reverse_calls=reverse,reverse_shots=reverse*20,reference_Q_initial=reference_initial,reference_Q_final=rf,reference_ratios=ratios,reference_ratio_mean=None,raw_final=b.raw_report(y,obs,12.),elapsed_seconds=time.monotonic()-t,reuse_qualifications=qualifications,geometry_probes=geometry_probes,geometry_probe_extra_Q_evals=len(geometry_probes),reused_evaluations=fast_count,standard_evaluations=standard_count,qualification_extra_forward=qualification_extra_forward,qualification_extra_reverse=qualification_extra_reverse,completed_full_shot_forward_passes_excluding_failed_qualifications=forward+standard_count+qualification_extra_forward,method=p["method"],only_Q_updates=False,only_L2_updates=False,only_NL2_updates=True,diagnostic_only=False,formal_plan=(25,75,200))
    atomic(d/"receipt.json",receipt);say("ARM_COMPLETE",receipt)
    return receipt
def single(p):
    _,spec,x,obs=b.locked()
    assert tuple(obs.shape)==(20,2000,200,1)
    assert array_sha(x.cpu().numpy())=="c51f5fd1bcc175ca895203995de75867368566aa2152aa6912d50d696f690d72"
    cp=b.acquire_cp(spec,x);r.cleanup()
    assert launch.MAX_BATCH==8
    group=build_group();total=torch.cuda.mem_get_info()[1];cap=20*GIB if total>=40*GIB else 10*GIB
    torch.cuda.set_per_process_memory_fraction(cap/total,0)
    with b.ExactFP64Acoustic(b.CUDA,cp,spec["w"],spec["s"],spec["r"]) as eng:
        def guard():
            free,_=torch.cuda.mem_get_info()
            assert free>=12*GIB and torch.cuda.max_memory_reserved()<=cap
        eng._guard=guard
        y0=eng.predict(x,FULL);ref0={};raw=b.raw_report(y0,obs,3.)
        assert abs(raw["raw_relative"]-.8383512912448663)<=2.e-8*.8383512912448663
        say("INITIAL",dict(arm=p["name"],reference_Q=ref0,raw=raw,preflight_forward_calls=1))
        atomic(OUT/("preflight_"+p["name"]+".json"),dict(passed=True,reference_Q=ref0,raw=raw))
        del y0;run_arm(eng,x,obs,p,ref0,group)
def main():
    mode=os.environ["MODE"];plan=candidates(mode);assert len(plan)==1 and all(p["method"]=="NL2" and p["unit_trial_RMS"]==4. and p["depth_cap"]==8. for p in plan)
    if len(sys.argv)>2 and sys.argv[2]=="--arm":
        p=next(p for p in plan if p["name"]==sys.argv[3]);native_test();single(p);return
    atomic(OUT/"pure_protocol.json",dict(mode=mode,anchor=ANCHOR,arms=plan,training_only=True,pure_Q_only=False,no_truth_or_heldout=True,raw_metrics_for_reporting_only=True,fixed_plan_from_sealed_prior=True,no_new_L2_runs=True,reference_eps=BASE_E,reference_weights=BASE_W,ref_frequencies=[3,6,12],primary_budget_300_steps_max=True,validated_pilot_run=51812487256,validated_pilot_head='8a04032120d09ff16846f23817c0d9a7d0b88dc9',formal_plan=(25,75,200),diagnostic_only=False,score_every_accepted_step_after_seal=True,physical_time_weight_variants=False,max_objective_gradient_evals=900,independent_process_per_arm=True))
    rows=[];abort=False
    for p in plan:
        name=p["name"];say("ARM_START",p)
        if abort:
            rows.append(dict(arm=name,config=p,status="skipped_shared_preflight_failure"))
            atomic(OUT/"overnight_progress.json",dict(mode=mode,planned=len(plan),rows=rows))
            continue
        try:
            child=subprocess.run([sys.executable,"-u",__file__,mode,"--arm",name],timeout=5400)
            code=child.returncode
        except subprocess.TimeoutExpired:code=124
        result=OUT/("arm_"+name)/"receipt.json"
        if code==0 and result.is_file():
            rows.append(dict(arm=name,status="complete",receipt=json.loads(result.read_text())))
        else:
            rows.append(dict(arm=name,status="failed",exit_code=code,config=p))
            # A missing common preflight is an infrastructure gate, not a candidate result.
            if not (OUT/("preflight_"+name+".json")).is_file():abort=True
        atomic(OUT/"overnight_progress.json",dict(mode=mode,planned=len(plan),rows=rows))
        say("ARM_STATUS",rows[-1])
    final=dict(queue_finished=True,complete_count=sum(z["status"]=="complete" for z in rows),planned_count=len(plan),mode=mode,rows=rows,training_only=True,no_mixed_objectives=True,no_amplitude_term=True,no_superiority_claim=True)
    atomic(OUT/"pure_receipt.json",final);say("COMPLETE",final)
    if final["complete_count"]!=len(plan):sys.exit(2)
if __name__=="__main__":main()
