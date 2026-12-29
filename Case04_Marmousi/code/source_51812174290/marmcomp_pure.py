import json,math,os,time,sys,subprocess
from pathlib import Path

def native_parameters(method):
    return json.loads((Path(os.environ["MARM_CASE_PACKAGE"])/"config"/(method+".json")).read_text())["native_data_parameters"]
def vuot_tol():
    return float(native_parameters("VUOT")["inner_tol"])

import numpy as np,torch
import r335_fit as b
import r307_audit as r
from r307_audit import trr
from r307_math import array_sha
from fp64_candidate_launcher import workspace_persistent_bytes
FULL=np.arange(20); BASE_W=(.25,.2,1.,8.); BASE_E=2.4
H=(.025,.0125); STEP=.25; BANDS=(3.,6.,12.)
OUT=Path(os.environ["R307_ROOT"])/"results"
def say(k,obj):print("MARMCOMP_"+k,json.dumps(obj,allow_nan=False),flush=True)
def atomic(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2,sort_keys=True)+"\n");os.replace(tmp,p)
from scipy.optimize import linear_sum_assignment
from scipy.fft import dctn,idctn
class PaperVUOT:
    def __init__(self,d):
        d=np.asarray(d,dtype=float)
        assert d.ndim==3 and min(d.shape[1:])>1
        self.shape=d.shape
        self.scale=float(np.sqrt(np.mean(d*d)))
        assert self.scale>0
        self.ell=float(d.shape[1]-1)
        self.hx=1.;self.ht=self.ell/(d.shape[2]-1)
        self.lam=.05*self.ell
        self.tau=.9;self.tol=.01;self.maxiter=30000
        nr,nt=d.shape[1:]
        self.den=1+((4*np.sin(np.pi*np.arange(nr)/(2*nr))**2/self.hx**2)[:,None]+(4*np.sin(np.pi*np.arange(nt)/(2*nt))**2/self.ht**2)[None,:])[...,None]
        self.d=self.lift(d/self.scale)
        self.last=[]
    @staticmethod
    def lift(y):return np.stack((y,np.abs(y)),axis=-1)
    def D(self,z):
        a=np.zeros(z.shape+(2,));a[:-1,:,:,0]=(z[1:]-z[:-1])/self.hx;a[:,:-1,:,1]=(z[:,1:]-z[:,:-1])/self.ht
        return a
    def DT(self,a):
        z=np.zeros(a.shape[:-1]);v=a[:-1,:,:,0]/self.hx;z[:-1]-=v;z[1:]+=v;v=a[:,:-1,:,1]/self.ht;z[:,:-1]-=v;z[:,1:]+=v
        return z
    @staticmethod
    def blocknorm(w):return np.sqrt(np.sum(w*w,axis=(-2,-1),keepdims=True))
    def solve_shot(self,r,*,diagnostic_tol=None):
        # diagnostic_tol is for reference tests only, never used by inversion.
        tol=self.tol if diagnostic_tol is None else diagnostic_tol
        if not np.any(r):return 0.,np.zeros_like(r),dict(iterations=0,gap=0.,residual=0.)
        tau=self.tau;lam=self.lam
        y1=np.zeros_like(r);z1=y1.copy()
        y2=np.zeros(r.shape+(2,));z2=y2.copy()
        for it in range(1,self.maxiter+1):
            phi=idctn(dctn(y1-z1+self.DT(y2-z2),axes=(0,1),norm="ortho")/self.den,axes=(0,1),norm="ortho")
            dp=self.D(phi)
            # Remark 4.4 uses y^n,z^n,phi^n at the same iteration.
            f1=.5*np.sum(y1*y1)/lam-np.sum(y1*r)
            sigma=z2/tau;delta=r-self.DT(sigma)
            primal=np.sum(self.blocknorm(sigma))+.5*lam*np.sum(delta*delta)
            gap=abs(primal+f1)/max(abs(f1),1e-300)
            residual=(np.linalg.norm(phi-y1)+np.linalg.norm(dp-y2))/max(np.linalg.norm(phi)+np.linalg.norm(dp),np.linalg.norm(y1)+np.linalg.norm(y2),1e-300)
            if max(gap,residual)<=tol:
                # Approximate dual value and optimal potential from the same
                # iterate; no additional optimization or projection.
                val=np.sum(phi*r)-.5*np.sum(phi*phi)/lam
                return float(val),phi,dict(iterations=it,gap=float(gap),residual=float(residual),dual_constraint=float(np.max(self.blocknorm(dp))))
            y1=(phi+z1+tau*r)/(1+tau/lam)
            a=dp+z2;y2=a/np.maximum(1,self.blocknorm(a))
            z1+=phi-y1;z2+=dp-y2
        raise RuntimeError(f"SDMM safety cap: gap={gap}, residual={residual}")
    def __call__(self,y):
        z=np.asarray(y)/self.scale;r=self.lift(z)-self.d
        assert r.shape==self.d.shape
        f=0.;g=np.zeros_like(z);self.last=[]
        for k in range(len(z)):
            v,p,rec=self.solve_shot(r[k]);f+=v;g[k]=(p[...,0]+np.sign(z[k])*p[...,1])/self.scale;self.last.append(rec)
        n=z.size
        return f/n,g/n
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
from concurrent.futures import ThreadPoolExecutor
from copy import copy
def gsot_eval(obj,y):
    v,scale,axis=obj.normalize(y);vv=v.reshape(obj.target.shape)
    def worker(k):
        delta=vv[k,:,None]-obj.target[k,None,:]
        cost=obj.eta[k]*obj.tc+delta**2
        ii,jj=linear_sum_assignment(cost)
        g=np.zeros(obj.nt,dtype=np.float64);g[ii]=delta[ii,jj]
        return float(cost[ii,jj].sum()),g
    with ThreadPoolExecutor(max_workers=8) as pool: rows=list(pool.map(worker,range(len(vv))))
    f=sum(z[0] for z in rows);g=np.stack([z[1] for z in rows]).reshape(y.shape)/y.size
    if scale is not None:g=(g-v*np.mean(g*v,axis=axis,keepdims=True))/scale
    return .5*f/y.size,g
def vuot_eval(obj,y):
    z,scale,axis=obj.normalize(y);rr=obj.lift(z)-obj.d
    def worker(k):
        local=copy(obj);v,p,rec=local.solve_shot(rr[k])
        return v,p[...,0]+obj.lift_deriv(z[k])*p[...,1],rec
    with ThreadPoolExecutor(max_workers=4) as pool: rows=list(pool.map(worker,range(len(z))))
    f=sum(v for v,g,rec in rows);g=np.stack([g for v,g,rec in rows]);obj.last=[rec for v,g,rec in rows]
    if scale is None:g=g/obj.scale
    else:g=(g-z*np.mean(g*z,axis=axis,keepdims=True))/scale
    return f/z.size,g/z.size
def native_test(method):
    global d,y0,RMS,dt
    rng=np.random.default_rng(130);d=rng.normal(size=(2,3,12));y0=d+.15*rng.normal(size=d.shape);RMS=float(np.sqrt(np.mean(d*d)));dt=.002
    obj=GraphLoss(native_parameters("GSOT")) if method=='GSOT' else AuditedVUOT(d,native_parameters("VUOT"))
    a,g=obj(y0);aa,gg=(gsot_eval if method=='GSOT' else vuot_eval)(obj,y0)
    assert np.isclose(a,aa,rtol=1e-12) and np.allclose(g,gg,rtol=1e-12,atol=1e-14)
    say("NATIVE_EQUIVALENCE",dict(method=method,objective=a,error=float(np.max(np.abs(g-gg)))))
def qeval(y,obs,f,G,method):
    global d,y0,RMS,dt
    assert method in ('GSOT','VUOT')
    t=time.monotonic();z=y.detach().requires_grad_(True)
    filtered=b.gp_signal(z,FULL,f);yy=filtered.detach().cpu().numpy()
    if "obj" not in G:
        d=b.gp_signal(obs,FULL,f).detach().cpu().numpy();y0=yy.copy()
        RMS=float(np.sqrt(np.mean(d*d)));dt=.002
        obj=GraphLoss(native_parameters("GSOT")) if method=='GSOT' else AuditedVUOT(d,native_parameters("VUOT"))
        obj.night_band=f;G["obj"]=obj
        self_f,self_g=(gsot_eval if method=='GSOT' else vuot_eval)(obj,d)
        assert abs(self_f)<1e-7 and np.linalg.norm(self_g)<1e-6
        say("NATIVE_SELF_MATCH",dict(method=method,frequency=f,value=self_f,gradient_norm=float(np.linalg.norm(self_g))))
    obj=G["obj"];v,gg=(gsot_eval if method=="GSOT" else vuot_eval)(obj,yy)
    co,=torch.autograd.grad(filtered,(z,),grad_outputs=torch.as_tensor(gg,device=z.device,dtype=z.dtype))
    assert math.isfinite(v) and v>=0 and torch.isfinite(co).all()
    stat=dict(method=method,seconds=time.monotonic()-t,shape=list(yy.shape))
    if method=='VUOT':
        stat.update(max_gap=max(x["gap"] for x in obj.last),max_residual=max(x["residual"] for x in obj.last),max_dual_constraint=max(x["dual_constraint"] for x in obj.last),max_inner_iterations=max(x["iterations"] for x in obj.last))
        assert stat["max_gap"]<=vuot_tol() and stat["max_residual"]<=vuot_tol() and stat["max_dual_constraint"]<=1+1e-12
    say("NATIVE_OBJECTIVE",dict(frequency=f,value=v,**stat))
    return v,co.detach().contiguous(),stat
def pull(eng,x,cot,y):
    r.cleanup();b.thermo()
    free,_=torch.cuda.mem_get_info();_,n=workspace_persistent_bytes(8,1)
    assert free>=n+12*(1<<30)
    yp,g=eng.value_receiver_pullback(x,FULL,cot[None].contiguous())
    assert trr(yp,y)<=2e-12 and torch.isfinite(g).all()
    return g[0].detach().contiguous()
def dot(a,b):return float((a.double()*b.double()).sum())
def audit(eng,x,u,g,obs,f,G,method='Q'):
    adj=dot(g,u);rows=[]
    assert math.isfinite(adj) and adj<0
    for h in H:
        xp=x+h*u;xm=x-h*u;b.safe(xp);b.safe(xm)
        yp=eng.predict(xp,FULL);ym=eng.predict(xm,FULL)
        fd=(qeval(yp,obs,f,G,method)[0]-qeval(ym,obs,f,G,method)[0])/(2*h)
        rows.append(dict(h=h,fd=fd,relative_error=abs(fd-adj)/max(abs(adj),1e-30)))
        del yp,ym
    return dict(adjoint=adj,fd=rows,pass_fd=max(z["relative_error"] for z in rows)<=(.02 if method=="GSOT" else .05))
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
    assert mode in ("gsotpilot","vuotpilot","vuotverify")
    method=os.environ["COMPARATOR"]
    p=arm(method.lower(),method=method)
    p.update(native_data_parameters=native_parameters("GSOT") if method=="GSOT" else native_parameters("VUOT"),common_model_regularization="none; same as R384",legacy_Q_graph_metadata_inactive=True,steps=(25,75,200),frequencies=(3.,6.,12.),unit_trial_RMS=4.,diagnostic_only=False,phase=mode,solver="certified repair + exact JV" if method=="GSOT" else "FP64 SDMM tri_t reuse + compact_5 fallback")
    return [p]
class BudgetStop(Exception):pass
def run_arm(eng,start,obs,p,reference_initial,group):
    from scipy.optimize import minimize
    name=p["name"];d=OUT/("arm_"+name);d.mkdir()
    from marmcomp_live import previous,req
    run=req("/actions/runs/51599577521")
    assert run["head_sha"]=="ec1eae6d3de54b728e6012108180db08710fdd9e" and run["run_attempt"]==1
    job=req("/actions/jobs/"+str({1:159484739498,3:159484739508}[NODE]))
    assert job["run_id"]==51599577521 and job["conclusion"]=="success","source job did not finish successfully"
    import io
    source=json.loads(previous(NODE,"live_input/terminal.json"))
    tr=source["trace"];audits=source["audits"];rec=source["receipt"]
    assert source["node"]==NODE and rec["complete"] and rec["steps"]==len(tr)==100
    assert rec["method"]==p["method"] and rec["only_native_updates"] and not rec["only_L2_updates"] and not rec["only_Q_updates"]
    assert not rec["non_descending_steps"] and [z["accepted_steps"] for z in rec["stages"]]==[25,75]
    assert len(audits)==2 and all(u["pass_fd"] and u["scaled_error"]<=1e-10 and u["stage"]==i for i,u in enumerate(audits))
    assert all(z["step"]==i and z["frequency"]==(3 if i<=25 else 6) and z["Q_after"]<=z["Q_before"] and z["Q_descended"] for i,z in enumerate(tr,1))
    for key in ("native_data_parameters","eps_by_stage","weights_by_stage","maxcor","maxls","unit_trial_RMS","depth_cap","depth_power","velocity_bounds"):
        assert rec["config"][key]==json.loads(json.dumps(p[key])),key
    sealed=previous(NODE,"live_input/0100.npz")
    with np.load(io.BytesIO(sealed),allow_pickle=False) as data:
        a=data["model"];m=json.loads(data["meta"].item())
    assert m["run"]=="51599577521" and m["node"]==NODE and m["method"]==p["method"] and m["step"]==100
    assert a.shape==(141,681) and a.dtype==np.float64 and np.isfinite(a).all()
    ah=array_sha(a)
    assert ah==m["array_sha256"]==tr[-1]["model_sha"]==m["row"]["model_sha"]
    assert json.loads(previous("score","live_ack/s%d-0100.json"%NODE))==dict(node=NODE,step=100,array_sha256=ah,allow=True)
    np.save(d/"velocity_0000.npy",start.cpu().numpy(),allow_pickle=False)
    np.save(d/"velocity_0100.npy",a,allow_pickle=False)
    assert live_sha((d/"velocity_0100.npy").read_bytes())==m["file_sha256"]
    x=torch.as_tensor(a,device=start.device,dtype=start.dtype).clone().contiguous()
    b.safe(x)
    assert abs(float((x-start).square().mean().sqrt())-rec["net_RMS_from_initial"])<1e-7
    assert abs(sum(z["step_rms"] for z in tr)-rec["total_RMS_path"])<1e-7
    t=time.monotonic()-rec["elapsed_seconds"];trace=list(tr);evals=[];stages=list(rec["stages"])
    forward=rec["forward_calls"];reverse=rec["reverse_calls"];nstep=100;path_length=rec["total_RMS_path"]
    geometry_probes=[];qualifications=list(rec["reuse_qualifications"]);fast_count=rec["reused_evaluations"];standard_count=rec["standard_evaluations"]
    qualification_extra_forward=rec["qualification_extra_forward"];qualification_extra_reverse=rec["qualification_extra_reverse"]
    atomic(d/"trace.json",trace);atomic(d/"gradient_audits.json",audits);atomic(d/"source_receipt.json",rec)
    say("RESUME_VERIFIED",dict(source_run=m["run"],model_sha=ah,file_sha=m["file_sha256"],step=100))
    live_checkpoint(d,100,tr[-1])
    lower,upper=p["velocity_bounds"];shape=tuple(x.shape)
    assert float(x.min())>=lower-1e-8 and float(x.max())<=upper+1e-8
    for stage in (2,):
        f,ns=p["frequencies"][stage],p["steps"][stage]
        assert f==12. and ns==200
        G={};base=x.cpu().numpy().copy();stage_start=nstep
        # Stage-wise numerical qualification of the exact R371 cached path.
        baseline,bt=one(eng,group,x,obs,f,G,False,p["method"])
        fast=False;record=dict(stage=stage,frequency=f,passed=True,fast=False,baseline=bt,reason="exact original uncached pullback; no duplicate expensive native objective")
        qualifications.append(record);atomic(d/"reuse_qualification.json",qualifications);say("REUSE_QUALIFICATION",dict(arm=name,**record))
        # The reference evaluation above supplies the exact stage gradient; subsequent
        # optimizer evaluations use reuse only if the stage qualification passes.
        y,c,g,q0=baseline;pc=bt["pcg"];del baseline
        G["obj"].accepted=G["obj"].pending
        G["obj"].accepted_model_sha=array_sha(x.cpu().numpy())
        baseline_state=G["obj"].accepted
        forward+=1;reverse+=1;standard_count+=1
        r.cleanup()
        assert q0>0 and math.isfinite(q0)
        # Data-space sensitivity only; no additional inversion objective, no L2,
        # no true model. Perturb one geometry axis on exactly the same waveform.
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
        np.save(d/"raw_gradient_12Hz.npy",g0,allow_pickle=False)
        check=audit(eng,x,u,g,obs,f,G,p["method"]);forward+=4
        zu=u.cpu().numpy()/D;trans=float(np.sum((D*g0/q0)*zu));physical=dot(g,u)/q0
        check.update(stage=stage,frequency=f,step_before=nstep,scaled_derivative=trans,physical_derivative_div_q0=physical,scaled_error=abs(trans-physical)/max(abs(physical),1e-30))
        audits.append(check);atomic(d/"gradient_audits.json",audits);say("AUDIT",dict(arm=name,**check));assert check["pass_fd"] and check["scaled_error"]<=1.e-10
        raw=b.raw_report(y,obs,f);zero=np.zeros(base.size,dtype=np.float64)
        cache=dict(z=zero.copy(),model=base.copy(),q=q0,grad=(D*g0/q0).ravel().copy(),raw=raw,pc=pc,certified_state=baseline_state)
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
            cache=dict(z=z.copy(),model=v.copy(),q=q,grad=gz,raw=raw,pc=pc,certified_state=G["obj"].pending)
            e=dict(stage=stage,frequency=f,objective_evals=count,accepted_before=nstep,Q=q,normalized_Q=q/q0,gradient_inf=float(np.max(np.abs(gz))),explicit_forward_calls=forward,reverse_calls=reverse,timing=tm)
            evals.append(e);atomic(d/"evaluations.json",evals);say("EVAL",dict(arm=name,**e))
            del pred,c,g,vt
            return q/q0,gz.copy()
        def callback(z):
            nonlocal x,nstep,path_length,last_q
            if not np.array_equal(z,cache["z"]):fun(z)
            v=torch.as_tensor(cache["model"],device=x.device,dtype=x.dtype).contiguous();b.safe(v)
            step=float((v-x).square().mean().sqrt());path_length+=step;nstep+=1
            row=dict(arm=name,step=nstep,stage=stage,frequency=f,Q_before=last_q,Q_after=cache["q"],Q_descended=cache["q"]<=last_q,step_rms=step,cumulative_RMS_path=path_length,net_RMS_from_initial=float((v-start).square().mean().sqrt()),explicit_forward_calls=forward,reverse_calls=reverse,raw_after=cache["raw"],pcg_after=cache["pc"],model_sha=array_sha(v.cpu().numpy()),elapsed_seconds=time.monotonic()-t)
            import shutil
            assert shutil.disk_usage(d).free>1024**3,"disk safety stop before writing checkpoint"
            np.save(d/("velocity_%04d.npy"%nstep),v.cpu().numpy(),allow_pickle=False);trace.append(row);atomic(d/"trace.json",trace);say("STEP",row)
            live_checkpoint(d,nstep,row)
            G["obj"].accepted=cache["certified_state"]
            G["obj"].accepted_model_sha=row["model_sha"]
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
    receipt=dict(complete=(nstep==sum(p["steps"])),config=p,steps=nstep,planned_steps=sum(p["steps"]),stages=stages,non_descending_steps=sum(not z["Q_descended"] for z in trace),total_RMS_path=path_length,net_RMS_from_initial=float((x-start).square().mean().sqrt()),forward_calls=forward,forward_shots=forward*20,reverse_calls=reverse,reverse_shots=reverse*20,reference_Q_initial=reference_initial,reference_Q_final=rf,reference_ratios=ratios,reference_ratio_mean=None,only_native_updates=True,raw_final=b.raw_report(y,obs,12.),elapsed_seconds=time.monotonic()-t,reuse_qualifications=qualifications,geometry_probes=geometry_probes,geometry_probe_extra_Q_evals=len(geometry_probes),reused_evaluations=fast_count,standard_evaluations=standard_count,qualification_extra_forward=qualification_extra_forward,qualification_extra_reverse=qualification_extra_reverse,completed_full_shot_forward_passes_excluding_failed_qualifications=forward+standard_count+qualification_extra_forward,method=p["method"],only_Q_updates=p["method"]=="Q",only_L2_updates=p["method"]=="L2")
    atomic(d/"receipt.json",receipt);say("ARM_COMPLETE",receipt)
    return receipt
def night_log(key, row):
    say(key,row)
    with (OUT/"overnight.jsonl").open("a") as f: f.write(json.dumps(dict(kind=key,**row),allow_nan=False)+"\n")
def budget(seconds=0):
    return time.time()+seconds < float(os.environ["NIGHT_DEADLINE"])
def gpu_group(obj,arr,taus,alpha=1.,limit=180.,check_every=20,save=None):
    # Per-shot FP64 consensus SDMM; batch dimension never enters the spatial norms.
    dev="cuda";R=torch.as_tensor(np.ascontiguousarray(arr),device=dev,dtype=torch.float64)
    assert R.ndim==4 and R.shape[-1]==2
    B,N,M,_=R.shape;den=torch.as_tensor(obj.den,device=dev,dtype=torch.float64)[None,...]
    tau=torch.as_tensor(taus,device=dev,dtype=torch.float64).reshape(B,1,1,1)
    phase={}
    for axis,n in ((1,N),(2,M)):
        shape=[1]*4;shape[axis]=n
        phase[axis]=torch.exp(-1j*torch.pi*torch.arange(n,device=dev,dtype=torch.float64)/(2*n)).reshape(shape)
    def dct(a,axis):
        n=a.shape[axis]
        z=torch.fft.rfft(torch.cat((a,a.flip((axis,))),dim=axis),dim=axis).narrow(axis,0,n)
        z=(z*phase[axis]).real/math.sqrt(2*n);z.select(axis,0).div_(math.sqrt(2));return z
    def idct(a,axis):
        n=a.shape[axis];z=a*math.sqrt(2*n);z.select(axis,0).mul_(math.sqrt(2));z=z*phase[axis].conj()
        shape=list(z.shape);shape[axis]=1
        return torch.fft.irfft(torch.cat((z,torch.zeros(shape,device=dev,dtype=z.dtype)),dim=axis),n=2*n,dim=axis).narrow(axis,0,n)
    def D(a):
        z=torch.zeros(a.shape+(2,),device=dev,dtype=a.dtype);z[:,:-1,:,:,0]=(a[:,1:]-a[:,:-1])/obj.hx;z[:,:,:-1,:,1]=(a[:,:,1:]-a[:,:,:-1])/obj.ht;return z
    def DT(a):
        z=torch.zeros(a.shape[:-1],device=dev,dtype=a.dtype);v=a[:,:-1,:,:,0]/obj.hx;z[:,:-1]-=v;z[:,1:]+=v;v=a[:,:,:-1,:,1]/obj.ht;z[:,:,:-1]-=v;z[:,:,1:]+=v;return z
    def bn(w):return w.square().sum(dim=(-2,-1),keepdim=True).sqrt()
    def vn(w):return torch.linalg.vector_norm(w.reshape(B,-1),dim=1)
    def sm(w):return w.reshape(B,-1).sum(dim=1)
    y1=torch.zeros_like(R);z1=y1.clone();y2=torch.zeros(R.shape+(2,),device=dev,dtype=R.dtype);z2=y2.clone()
    rec=[None]*B;pot=[None]*B;torch.cuda.synchronize();start=time.monotonic()
    for it in range(1,30001):
        phi=idct(idct(dct(dct(y1-z1+DT(y2-z2),1),2)/den,2),1);dp=D(phi)
        if it==1 or it%check_every==0 or it==30000:
            sigma=z2/tau[...,None];delta=R-DT(sigma)
            primal=sm(bn(sigma))+.5*obj.lam*sm(delta.square())
            feasible=phi/bn(dp).reshape(B,-1).amax(1).clamp_min(1.).reshape(B,1,1,1)
            dual=sm(feasible*R)-.5*sm(feasible.square())/obj.lam
            gap=(primal-dual)/torch.maximum(primal.abs(),dual.abs()).clamp_min(1e-30)
            residual=(vn(phi-y1)+vn(dp-y2))/torch.maximum(vn(phi)+vn(dp),vn(y1)+vn(y2)).clamp_min(1e-30)
            g=gap.cpu().numpy();rr=residual.cpu().numpy()
            if np.any(g < -1e-8):raise RuntimeError("negative certified gap")
            for j in range(B):
                if rec[j] is not None or max(g[j],rr[j])>obj.tol:continue
                p=feasible[j].cpu().numpy();flux=sigma[j].cpu().numpy()
                a=arr[j];dd=a-obj.DT(flux);pv=float(obj.blocknorm(flux).sum()+.5*obj.lam*np.sum(dd*dd));dv=float(np.sum(p*a)-.5*np.sum(p*p)/obj.lam)
                cg=(pv-dv)/max(abs(pv),abs(dv),1e-30);con=float(obj.blocknorm(obj.D(p)).max())
                ph=phi[j].cpu().numpy();yp=y1[j].cpu().numpy();dp0=dp[j].cpu().numpy();yq=y2[j].cpu().numpy()
                cr=float((np.linalg.norm(ph-yp)+np.linalg.norm(dp0-yq))/max(np.linalg.norm(ph)+np.linalg.norm(dp0),np.linalg.norm(yp)+np.linalg.norm(yq),1e-30))
                if -1e-8<=cg<=obj.tol and cr<=obj.tol and con<=1+1e-12:
                    rec[j]=dict(passed=True,iterations=it,gap=cg,residual=cr,constraint=con,primal=pv,dual=dv,tau=float(taus[j]),alpha=alpha)
                    pot[j]=p
                    if save is not None:save[j]=dict(potential=p,flux=flux,tau=float(taus[j]))
            if all(v is not None for v in rec) or time.monotonic()-start>=limit or not budget(45):break
        # Over-relaxed ADMM/SDMM on unchanged split; alpha=1 is original.
        h1=alpha*phi+(1-alpha)*y1;h2=alpha*dp+(1-alpha)*y2
        y1=(h1+z1+tau*R)/(1+tau/obj.lam);aa=h2+z2;y2=aa/bn(aa).clamp_min(1.)
        z1+=h1-y1;z2+=h2-y2
    torch.cuda.synchronize()
    for j in range(B):
        if rec[j] is None:rec[j]=dict(passed=False,iterations=it,gap=float(g[j]),residual=float(rr[j]),tau=float(taus[j]),alpha=alpha)
    return time.monotonic()-start,rec,pot

def assign_variant(a,b,tc,eta,mode):
    n=len(a);ix=np.arange(n)
    if mode=="baseline":
        return exact_assign(a,b,tc,eta,False)[:3]
    # Row/column gauges remove a_i^2+b_j^2 without changing any permutation cost ordering.
    # Permutations merely reindex the full dense problem, never restrict edges.
    if "gauge" in mode:
        C=eta*tc
        C-=2.*a[:,None]*b[None,:]
    else:
        C=a[:,None]-b[None,:];np.square(C,out=C);C+=eta*tc
    iorder=np.argsort(a,kind="stable") if "rows" in mode or "sort" in mode else ix
    jorder=np.argsort(b,kind="stable") if "sort" in mode else ix
    if "sort" in mode or "rows" in mode:C=C[np.ix_(iorder,jorder)]
    ii,jj=linear_sum_assignment(C)
    perm=np.empty(n,dtype=np.int64);perm[iorder[ii]]=jorder[jj]
    assert np.array_equal(np.sort(perm),ix)
    delta=a-b[perm]
    return float(np.sum(delta**2+eta*tc[ix,perm])),delta,perm


from marmcomp_live import init as live_init,put as live_put,put_json as live_json,get as live_get,sha as live_sha
NODE=int(os.environ["NODE_ID"])
def live_checkpoint(d,k,row):
    assert NODE in (1,3) and 100<=k<=300
    raw=(d/("velocity_%04d.npy"%k)).read_bytes()
    a=np.load(__import__("io").BytesIO(raw),allow_pickle=False)
    assert a.shape==(141,681) and np.isfinite(a).all()
    assert array_sha(a)==row["model_sha"]
    data=__import__("io").BytesIO()
    np.savez_compressed(data,model=a,meta=np.array(json.dumps(dict(node=NODE,method=os.environ["COMPARATOR"],run=os.environ["GITHUB_RUN_ID"],step=k,file_sha256=live_sha(raw),array_sha256=row["model_sha"],row=row),allow_nan=False)))
    live_put(NODE,"live_input/%04d.npz"%k,data.getvalue())
    say("LIVE_INPUT_SEALED",dict(node=NODE,step=k,array_sha256=row["model_sha"]))
    end=time.monotonic()+900
    while time.monotonic()<end:
        ack=live_get("score","live_ack/s%d-%04d.json"%(NODE,k))
        if ack is not None:
            result=json.loads(ack)
            assert result==dict(node=NODE,step=k,array_sha256=row["model_sha"],allow=True),"independent review hold"
            say("LIVE_SCORING_GATE",dict(node=NODE,step=k,passed=True));return
        time.sleep(12)
    raise RuntimeError("independent score acknowledgement missing")
def accelerated_gsot(obj,y):
    v,scale,axis=obj.normalize(y);vv=v.reshape(obj.target.shape)
    mode="gauge_sort" if obj.night_band==12. else "sort"
    import ctypes
    dt=.002
    old=ctypes.CDLL(str(OUT/"repair.so")).repair
    D=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS");I=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    old.argtypes=[ctypes.c_int,D,D,D,ctypes.c_double,D,I,D,D,ctypes.c_int]
    nt=vv.shape[-1];tt=np.arange(nt)*dt;ix=np.arange(nt);prior=getattr(obj,"accepted",{})
    def task(k):
        a=np.ascontiguousarray(vv[k]);bv=np.ascontiguousarray(obj.target[k])
        if obj.night_band==3.:
            previous=prior.get(k)
            v0=np.zeros(nt) if previous is None else np.ascontiguousarray(previous)
            out=np.empty(nt,np.int32);du=np.empty(nt);cert=np.empty(3)
            rc=old(nt,a,bv,tt,float(obj.eta[k]),v0,out,du,cert,int(previous is not None))
            if rc==0 and np.array_equal(np.sort(out),ix) and np.isfinite(cert).all() and np.isfinite(du).all():
                delta=a-bv[out];val=float(np.sum(delta**2+obj.eta[k]*obj.tc[ix,out]))
                bound=(abs(val-cert[1])+nt*max(0.,cert[2]))/max(1.,abs(val))
                if bound<=1e-10:return val,delta,du,bound
        return assign_variant(a,bv,obj.tc,obj.eta[k],mode)[:2]+(None,0.)
    with ThreadPoolExecutor(max_workers=16) as pool:rows=list(pool.map(task,range(len(vv))))
    obj.pending={k:z[2] for k,z in enumerate(rows) if z[2] is not None}
    say("GSOT_CERT",dict(band=obj.night_band,repair=len(obj.pending),exact_jv=len(rows)-len(obj.pending),max_bound=max(z[3] for z in rows)))
    g=np.stack([z[1] for z in rows]).reshape(y.shape)/y.size
    return .5*sum(z[0] for z in rows)/y.size,(g-v*np.mean(g*v,axis=axis,keepdims=True))/scale
def report(key,**kw):say(key,kw)
import triton
import triton.language as tl
@triton.jit
def dual_row_unique(A,B,V,P,E,O,N:tl.constexpr,DT:tl.constexpr,K:tl.constexpr):
    k=tl.program_id(0);b=k//N;i=k%N;j=tl.arange(0,K)
    av=tl.load(A+k).to(tl.float64);pv=tl.load(P+k);e=tl.load(E+b).to(tl.float64)
    bv=tl.load(B+b*N+j,j<N,0.).to(tl.float64);v=tl.load(V+b*N+j,j<N,0.).to(tl.float64)
    bt=tl.load(B+b*N+pv).to(tl.float64);vt=tl.load(V+b*N+pv).to(tl.float64)
    dt=(i-j).to(tl.float64)*DT;dp=(i-pv).to(tl.float64)*DT
    aa=(av-bv)*(av-bv);bb=e*(dt*dt);cc=(av-bt)*(av-bt);dd=e*(dp*dp)
    diff=(aa+bb-v)-(cc+dd-vt)
    margin=diff-1e-12*(1.+tl.abs(aa)+tl.abs(bb)+tl.abs(v)+tl.abs(cc)+tl.abs(dd)+tl.abs(vt))
    mn=tl.min(tl.where((j<N)&(j!=pv),margin,float("inf")),0)
    tl.store(O+k,mn)

@triton.jit
def combine_affine(a1,b1,a2,b2):
    return a2*a1,a2*b1+b2

@triton.jit
def tri_forward(B,L,T,N:tl.constexpr,M:tl.constexpr,R:tl.constexpr,K:tl.constexpr,C:tl.constexpr,AX:tl.constexpr):
    i=tl.arange(0,K)[:,None];j=tl.program_id(0)*C+tl.arange(0,C)[None,:]
    ok=(i<R)&(j<(M if AX==0 else N)*2)
    ix=i*M*2+j if AX==0 else ((j//2)*M+i)*2+j%2
    coeff=tl.load(L+i*((M if AX==0 else N))+j//2,ok,0.).to(tl.float64)
    rhs=tl.load(B+ix,ok,0.).to(tl.float64)
    _,y=tl.associative_scan((-coeff,rhs),0,combine_affine)
    tl.store(T+ix,y,ok)

@triton.jit
def tri_back(T,F,O,N:tl.constexpr,M:tl.constexpr,R:tl.constexpr,K:tl.constexpr,C:tl.constexpr,AX:tl.constexpr,OFF:tl.constexpr):
    i=R-1-tl.arange(0,K)[:,None];j=tl.program_id(0)*C+tl.arange(0,C)[None,:]
    ok=(i>=0)&(j<(M if AX==0 else N)*2)
    ix=i*M*2+j if AX==0 else ((j//2)*M+i)*2+j%2
    inv=tl.load(F+i*((M if AX==0 else N))+j//2,ok,0.).to(tl.float64)
    y=tl.load(T+ix,ok,0.).to(tl.float64)
    a=tl.where(i<R-1,-OFF*inv,0.)
    _,xx=tl.associative_scan((a,y*inv),0,combine_affine)
    tl.store(O+ix,xx,ok)

@triton.jit
def diff_k(P,O,N:tl.constexpr,M:tl.constexpr,HX:tl.constexpr,HT:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<N*M*2
    rr=i//(M*2);tt=(i//2)%M
    v=tl.load(P+i,ok,0.).to(tl.float64)
    a=(tl.load(P+i+M*2,ok&(rr<N-1),0.).to(tl.float64)-v)/HX
    z=(tl.load(P+i+2,ok&(tt<M-1),0.).to(tl.float64)-v)/HT
    tl.store(O+2*i,tl.where(rr<N-1,a,0.),ok);tl.store(O+2*i+1,tl.where(tt<M-1,z,0.),ok)
@triton.jit
def rhs_k(Y,Z,U,V,O,N:tl.constexpr,M:tl.constexpr,HX:tl.constexpr,HT:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<N*M*2;rr=i//(M*2);tt=(i//2)%M
    # Same boundary and signs as DT. Two directional differences, no omitted terms.
    dn=ok&(rr<N-1);up=ok&(rr>0);rt=ok&(tt<M-1);lt=ok&(tt>0)
    a=(tl.load(U+2*i,dn,0.).to(tl.float64)-tl.load(V+2*i,dn,0.).to(tl.float64))/HX
    c=(tl.load(U+2*(i-M*2),up,0.).to(tl.float64)-tl.load(V+2*(i-M*2),up,0.).to(tl.float64))/HX
    f=(tl.load(U+2*i+1,rt,0.).to(tl.float64)-tl.load(V+2*i+1,rt,0.).to(tl.float64))/HT
    g=(tl.load(U+2*(i-2)+1,lt,0.).to(tl.float64)-tl.load(V+2*(i-2)+1,lt,0.).to(tl.float64))/HT
    rhs=tl.load(Y+i,ok,0.).to(tl.float64)-tl.load(Z+i,ok,0.).to(tl.float64)+((-a+c)-f+g)
    tl.store(O+i,rhs,ok)
@triton.jit
def prox1_k(P,R,Y,Z,A:tl.constexpr,TAU:tl.constexpr,LAM:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<N
    p=tl.load(P+i,ok,0.).to(tl.float64);y=tl.load(Y+i,ok,0.).to(tl.float64);z=tl.load(Z+i,ok,0.).to(tl.float64)
    r=tl.load(R+i,ok,0.).to(tl.float64);h=A*p+(1.-A)*y;yn=(h+z+TAU*r)/(1.+TAU/LAM)
    tl.store(Y+i,yn,ok);tl.store(Z+i,z+h-yn,ok)
@triton.jit
def prox1_dynamic_k(P,R,Y,Z,A:tl.constexpr,TAU,LAM:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<N
    p=tl.load(P+i,ok,0.).to(tl.float64);y=tl.load(Y+i,ok,0.).to(tl.float64);z=tl.load(Z+i,ok,0.).to(tl.float64)
    r=tl.load(R+i,ok,0.).to(tl.float64);h=A*p+(1.-A)*y;tv=tl.load(TAU);yn=(h+z+tv*r)/(1.+tv/LAM)
    tl.store(Y+i,yn,ok);tl.store(Z+i,z+h-yn,ok)
@triton.jit
def prox2_k(P,Y,Z,A:tl.constexpr,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<N
    # 2 field components x 2 flux directions per point; same Frobenius projection.
    h0=A*tl.load(P+4*i,ok,0.).to(tl.float64)+(1.-A)*tl.load(Y+4*i,ok,0.).to(tl.float64)
    h1=A*tl.load(P+4*i+1,ok,0.).to(tl.float64)+(1.-A)*tl.load(Y+4*i+1,ok,0.).to(tl.float64)
    h2=A*tl.load(P+4*i+2,ok,0.).to(tl.float64)+(1.-A)*tl.load(Y+4*i+2,ok,0.).to(tl.float64)
    h3=A*tl.load(P+4*i+3,ok,0.).to(tl.float64)+(1.-A)*tl.load(Y+4*i+3,ok,0.).to(tl.float64)
    z0=tl.load(Z+4*i,ok,0.).to(tl.float64);z1=tl.load(Z+4*i+1,ok,0.).to(tl.float64);z2=tl.load(Z+4*i+2,ok,0.).to(tl.float64);z3=tl.load(Z+4*i+3,ok,0.).to(tl.float64)
    q0=h0+z0;q1=h1+z1;q2=h2+z2;q3=h3+z3
    nn=tl.maximum(1.,tl.sqrt(q0*q0+q1*q1+q2*q2+q3*q3))
    u0=q0/nn;u1=q1/nn;u2=q2/nn;u3=q3/nn
    tl.store(Y+4*i,u0,ok);tl.store(Y+4*i+1,u1,ok);tl.store(Y+4*i+2,u2,ok);tl.store(Y+4*i+3,u3,ok)
    tl.store(Z+4*i,z0+h0-u0,ok);tl.store(Z+4*i+1,z1+h1-u1,ok);tl.store(Z+4*i+2,z2+h2-u2,ok);tl.store(Z+4*i+3,z3+h3-u3,ok)

def optimized_shot(o,a,tau,alpha,check_every,variant,warm=None):
    begin=time.monotonic()
    R=torch.as_tensor(np.ascontiguousarray(a),device="cuda",dtype=torch.float64);N,M,_=R.shape
    den=torch.as_tensor(o.den,device="cuda",dtype=torch.float64)
    aa_enabled=variant.startswith("aa")
    half=variant.startswith("half") or variant.startswith("adapt_half")
    adaptive=variant.startswith("adapt")
    tri=variant.startswith("tri_")
    compact=variant.startswith("compact") or variant.startswith("aaC") or half or adaptive or tri
    fused=variant.startswith("fused") or compact or aa_enabled
    if aa_enabled:
        aa_depth,aa_stride=map(int,variant.split("_")[1:]);chunk=5
    else:aa_depth=0;aa_stride=0;chunk=int(variant.rsplit("_",1)[-1])
    perm={};inv={}
    if compact:
        for axis,n in ((0,N),(1,M)):
            perm[axis]=torch.cat((torch.arange(0,n,2,device="cuda"),torch.arange(1,n,2,device="cuda").flip((0,))))
            inv[axis]=torch.argsort(perm[axis])
    phase={}
    for axis,n in ((0,N),(1,M)):
        shape=[1]*3;shape[axis]=n
        phase[axis]=torch.exp(-1j*torch.pi*torch.arange(n,device="cuda",dtype=torch.float64)/(2*n)).reshape(shape)
    def dct(v,axis):
        n=v.shape[axis]
        if half:
            h=n//2+1
            r=torch.fft.rfft(v.index_select(axis,perm[axis]),dim=axis)
            z=torch.cat(((r*phase[axis].narrow(axis,0,h)).real,(r.narrow(axis,1,n-h).flip((axis,)).conj()*phase[axis].narrow(axis,h,n-h)).real),dim=axis)*math.sqrt(2/n)
            z.select(axis,0).div_(math.sqrt(2));return z
        if compact:
            z=(torch.fft.fft(v.index_select(axis,perm[axis]),dim=axis)*phase[axis]).real*math.sqrt(2/n)
            z.select(axis,0).div_(math.sqrt(2));return z
        z=torch.fft.rfft(torch.cat((v,v.flip((axis,))),dim=axis),dim=axis).narrow(axis,0,n)
        z=(z*phase[axis]).real/math.sqrt(2*n);z.select(axis,0).div_(math.sqrt(2));return z
    def idct(v,axis):
        n=v.shape[axis]
        if half:
            h=n//2+1
            z=v*math.sqrt(n/2);z.select(axis,0).mul_(math.sqrt(2))
            imag=torch.cat((torch.zeros_like(z.narrow(axis,0,1)),-z.narrow(axis,n-h+1,h-1).flip((axis,))),dim=axis)
            q=torch.fft.irfft(torch.complex(z.narrow(axis,0,h),imag)*phase[axis].narrow(axis,0,h).conj(),n=n,dim=axis)
            return q.index_select(axis,inv[axis])
        if compact:
            z=v*math.sqrt(n/2);z.select(axis,0).mul_(math.sqrt(2))
            imag=torch.cat((torch.zeros_like(z.narrow(axis,0,1)),-z.narrow(axis,1,n-1).flip((axis,))),dim=axis)
            q=torch.fft.ifft(torch.complex(z,imag)*phase[axis].conj(),dim=axis).real
            return q.index_select(axis,inv[axis])
        z=v*math.sqrt(2*n);z.select(axis,0).mul_(math.sqrt(2));z=z*phase[axis].conj()
        shape=list(z.shape);shape[axis]=1
        return torch.fft.irfft(torch.cat((z,torch.zeros(shape,device="cuda",dtype=z.dtype)),dim=axis),n=2*n,dim=axis).narrow(axis,0,n)
    if tri:
        ax=0 if variant.startswith("tri_x") else 1
        other=1-ax;rr=(N,M)[ax];ff=(N,M)[other]
        h=(o.hx,o.ht)[ax];hf=(o.hx,o.ht)[other];off=-1./h**2
        eigen=4*np.sin(np.pi*np.arange(ff)/(2*ff))**2/hf**2
        diag=np.broadcast_to(1+eigen[None,:]-2*off,(rr,ff)).copy()
        diag[0]+=off;diag[-1]+=off
        low=np.zeros_like(diag)
        for i in range(1,rr):
            low[i]=off/diag[i-1];diag[i]-=low[i]*off
        assert np.min(diag)>0
        factors=torch.as_tensor(np.ascontiguousarray(low),device="cuda",dtype=R.dtype)
        invdiag=torch.as_tensor(np.ascontiguousarray(1/diag),device="cuda",dtype=R.dtype)
        width=4 if ax==0 else 2
        def direct_solve(rhs):
            freq=dct(rhs,other).contiguous();tmp=torch.empty_like(freq);out=torch.empty_like(freq)
            grid=(triton.cdiv(ff*2,width),)
            tri_forward[grid](freq,factors,tmp,N,M,rr,triton.next_power_of_2(rr),width,ax,num_warps=4,enable_fp_fusion=False)
            tri_back[grid](tmp,invdiag,out,N,M,rr,triton.next_power_of_2(rr),width,ax,off,num_warps=4,enable_fp_fusion=False)
            return idct(out,other).contiguous()
        # Full original data grid, both components, same D^T D boundary condition.
        t0=time.monotonic();original=idct(idct(dct(dct(R,0),1)/den,1),0).contiguous()
        candidate=direct_solve(R);torch.cuda.synchronize()
        rel=float(torch.linalg.vector_norm(original-candidate)/torch.linalg.vector_norm(original).clamp_min(1e-30))
        report("TRIDIAG_LINEAR_GATE",axis=ax,variant=variant,shape=[N,M,2],relative_error=rel,passed=bool(rel<=1e-11),validation_seconds=time.monotonic()-t0)
        assert rel<=1e-11,"exact linear solve equivalence failed"
        del original,candidate
    def D(v):
        z=torch.zeros(v.shape+(2,),device="cuda",dtype=v.dtype);z[:-1,:,:,0]=(v[1:]-v[:-1])/o.hx;z[:,:-1,:,1]=(v[:,1:]-v[:,:-1])/o.ht;return z
    def DT(v):
        z=torch.zeros(v.shape[:-1],device="cuda",dtype=v.dtype);w=v[:-1,:,:,0]/o.hx;z[:-1]-=w;z[1:]+=w;w=v[:,:-1,:,1]/o.ht;z[:,:-1]-=w;z[:,1:]+=w;return z
    def bn(v):return v.square().sum(dim=(-2,-1),keepdim=True).sqrt()
    Y=torch.zeros_like(R);Z=Y.clone();U=torch.zeros(R.shape+(2,),device="cuda",dtype=R.dtype);V=U.clone()
    if warm is not None:
        Y.copy_(torch.as_tensor(warm["potential"],device="cuda",dtype=R.dtype));U.copy_(D(Y))
        Z.copy_(tau*(Y/o.lam-R));V.copy_(tau*torch.as_tensor(warm["flux"],device="cuda",dtype=R.dtype))
    def values():
        if fused:
            rhs=torch.empty_like(R)
            rhs_k[(triton.cdiv(R.numel(),128),)](Y,Z,U,V,rhs,N,M,o.hx,o.ht,128,enable_fp_fusion=False)
        else:rhs=Y-Z+DT(U-V)
        ph=direct_solve(rhs) if tri else idct(idct(dct(dct(rhs,0),1)/den,1),0).contiguous()
        if fused:
            dp=torch.empty_like(U)
            diff_k[(triton.cdiv(R.numel(),128),)](ph,dp,N,M,o.hx,o.ht,128,enable_fp_fusion=False)
        else:dp=D(ph)
        return ph,dp
    tau_dev=torch.tensor(tau,device="cuda",dtype=R.dtype);tau_changes=[]
    def update(ph,dp):
        if fused:
            if adaptive:prox1_dynamic_k[(triton.cdiv(R.numel(),128),)](ph,R,Y,Z,alpha,tau_dev,o.lam,R.numel(),128,enable_fp_fusion=False)
            else:prox1_k[(triton.cdiv(R.numel(),128),)](ph,R,Y,Z,alpha,tau,o.lam,R.numel(),128,enable_fp_fusion=False)
            prox2_k[(triton.cdiv(N*M,128),)](dp,U,V,alpha,N*M,128,enable_fp_fusion=False)
        else:
            h1=alpha*ph+(1-alpha)*Y;h2=alpha*dp+(1-alpha)*U
            yn=(h1+Z+tau*R)/(1+tau/o.lam);aa=h2+V;un=aa/bn(aa).clamp_min(1.)
            Z.add_(h1-yn);V.add_(h2-un);Y.copy_(yn);U.copy_(un)
    def step(): 
        ph,dp=values();update(ph,dp)
    # Check each fused primitive against ordinary FP64 before relying on it.
    if fused:
        test=torch.as_tensor(a,device="cuda",dtype=R.dtype)
        out=torch.empty_like(U);diff_k[(triton.cdiv(R.numel(),128),)](test,out,N,M,o.hx,o.ht,128,enable_fp_fusion=False)
        assert torch.allclose(out,D(test),atol=1e-12,rtol=1e-12)
        del out,test
    state=[x.clone() for x in (Y,Z,U,V)]
    graph=None
    if chunk:
        # Warm up on a dedicated stream before capture, then restore exact initial state.
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            step();step()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for x,s in zip((Y,Z,U,V),state):x.copy_(s)
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            for _ in range(chunk):step()
        torch.cuda.synchronize()
        for x,s in zip((Y,Z,U,V),state):x.copy_(s)
        torch.cuda.synchronize()
    del state
    setup=time.monotonic()-begin;started=time.monotonic();it=1;last_gap=last_res=1.
    aa_history=[];aa_trials=0;aa_accepts=0;aa_seconds=0.
    def snapshot():return torch.cat([q.reshape(-1) for q in (Y,Z,U,V)])
    def restore(w):
        pos=0
        for q in (Y,Z,U,V):
            n=q.numel();q.copy_(w[pos:pos+n].reshape(q.shape));pos+=n
    aa_origin=snapshot() if aa_enabled else None
    def aa_metrics():
        p0,d0=values();sg=V/tau;dl=R-DT(sg)
        pr=bn(sg).sum()+.5*o.lam*dl.square().sum()
        f0=p0/bn(d0).max().clamp_min(1.)
        du=(f0*R).sum()-.5*f0.square().sum()/o.lam
        ga=((pr-du)/torch.maximum(pr.abs(),du.abs()).clamp_min(1e-30)).item()
        rs=((torch.linalg.vector_norm(p0-Y)+torch.linalg.vector_norm(d0-U))/torch.maximum(torch.linalg.vector_norm(p0)+torch.linalg.vector_norm(d0),torch.linalg.vector_norm(Y)+torch.linalg.vector_norm(U)).clamp_min(1e-30)).item()
        return ga,rs
    while it<=60000:
        if it==1 or it%check_every==0 or it==60000:
            ph,dp=values();sigma=V/tau;delta=R-DT(sigma)
            primal=bn(sigma).sum()+.5*o.lam*delta.square().sum()
            feasible=ph/bn(dp).max().clamp_min(1.)
            dual=(feasible*R).sum()-.5*feasible.square().sum()/o.lam
            last_gap=((primal-dual)/torch.maximum(primal.abs(),dual.abs()).clamp_min(1e-30)).item()
            last_res=((torch.linalg.vector_norm(ph-Y)+torch.linalg.vector_norm(dp-U))/torch.maximum(torch.linalg.vector_norm(ph)+torch.linalg.vector_norm(dp),torch.linalg.vector_norm(Y)+torch.linalg.vector_norm(U)).clamp_min(1e-30)).item()
            assert last_gap>=-1e-8
            if max(last_gap,last_res)<=o.tol:
                p=feasible.cpu().numpy();flux=sigma.cpu().numpy();dd=a-o.DT(flux)
                pv=float(o.blocknorm(flux).sum()+.5*o.lam*np.sum(dd*dd));dv=float(np.sum(p*a)-.5*np.sum(p*p)/o.lam)
                cg=(pv-dv)/max(abs(pv),abs(dv),1e-30);con=float(o.blocknorm(o.D(p)).max())
                ph0=ph.cpu().numpy();yp=Y.cpu().numpy();dp0=dp.cpu().numpy();yq=U.cpu().numpy()
                cr=float((np.linalg.norm(ph0-yp)+np.linalg.norm(dp0-yq))/max(np.linalg.norm(ph0)+np.linalg.norm(dp0),np.linalg.norm(yp)+np.linalg.norm(yq),1e-30))
                if -1e-8<=cg<=o.tol and cr<=o.tol and con<=1+1e-12:
                    torch.cuda.synchronize()
                    rec=dict(passed=True,iterations=it,gap=cg,residual=cr,constraint=con,primal=pv,dual=dv,tau=tau,alpha=alpha,setup_seconds=setup,iteration_seconds=time.monotonic()-started,warm=warm is not None,variant=variant,aa_trials=aa_trials,aa_accepted=aa_accepts,aa_seconds=aa_seconds,tau_changes=tau_changes)
                    return time.monotonic()-begin,rec,p,dict(potential=p,flux=flux,tau=tau)
            if time.monotonic()-begin>=180. or not budget(40) or it==60000:break
            # Guarded Anderson on the exact full-grid SDMM fixed-point map.
            # The independent NumPy certificate above is unchanged. Reject any
            # trial that worsens both primal-dual gap and fixed-point residual.
            if aa_enabled and it%(check_every*aa_stride)==0:
                at=time.monotonic();current=snapshot();rrr=current-aa_origin
                aa_history.append((current,rrr));aa_history=aa_history[-aa_depth:]
                if len(aa_history)>=2:
                    k=len(aa_history);G=np.empty((k,k),dtype=np.float64)
                    for ii in range(k):
                        for jj in range(ii+1):G[ii,jj]=G[jj,ii]=float(torch.dot(aa_history[ii][1],aa_history[jj][1]))
                    scale_g=max(float(np.trace(G))/k,1e-300)
                    try:
                        coef=np.linalg.solve(G+np.eye(k)*(scale_g*1e-10),np.ones(k));coef/=coef.sum()
                    except (np.linalg.LinAlgError,FloatingPointError):coef=np.full(k,np.nan)
                    if np.isfinite(coef).all() and float(np.sum(np.abs(coef)))<=20.:
                        aa_trials+=1;mixed=torch.zeros_like(current)
                        for c0,(q0,_) in zip(coef,aa_history):mixed.add_(q0,alpha=float(c0))
                        restore(mixed)
                        ng,nr=aa_metrics()
                        good=math.isfinite(ng) and math.isfinite(nr) and -1e-8<=ng<=max(last_gap,1e-15)*1.05 and nr<=max(last_res,1e-15)*1.05 and max(ng,nr)<=.98*max(last_gap,last_res)
                        if good:
                            aa_accepts+=1;ph,dp=values();last_gap=ng;last_res=nr
                        else:
                            restore(current)
                            # Prevent accumulated bad directions.
                            aa_history=aa_history[-1:]
                        del mixed
                aa_origin=snapshot();aa_seconds+=time.monotonic()-at
            if adaptive and it%(check_every*10)==0 and len(tau_changes)<5:
                h1=alpha*ph+(1-alpha)*Y;h2=alpha*dp+(1-alpha)*U
                yn=(h1+Z+tau*R)/(1+tau/o.lam);qq=h2+V;un=qq/bn(qq).clamp_min(1.)
                dtv=float(torch.linalg.vector_norm(yn-Y+DT(un-U))/torch.linalg.vector_norm(Z+DT(V)).clamp_min(1e-30))
                new_tau=max(.05,tau*.7) if last_res>5*dtv else min(.9,tau*1.4) if dtv>5*last_res else tau
                if new_tau!=tau:
                    Z.mul_(new_tau/tau);V.mul_(new_tau/tau);tau=new_tau;tau_dev.fill_(tau);tau_changes.append((it,tau));ph,dp=values()
            update(ph,dp);it+=1
        else:
            until=min(60000,((it//check_every)+1)*check_every)-it
            if graph is not None and until>=chunk:
                graph.replay();it+=chunk
            else:step();it+=1
    torch.cuda.synchronize()
    return time.monotonic()-begin,dict(passed=False,iterations=it,gap=last_gap,residual=last_res,tau=tau,alpha=alpha,setup_seconds=setup,iteration_seconds=time.monotonic()-started,variant=variant,aa_trials=aa_trials,aa_accepted=aa_accepts,aa_seconds=aa_seconds,tau_changes=tau_changes),None,None

REUSE_CONTEXT={}
def reused_shot(o,a,tau,alpha,check_every,variant,warm=None):
    begin=time.monotonic()
    assert variant in ("tri_t_5","tri_t_10")
    key=(id(o),tuple(a.shape),float(o.hx),float(o.ht),float(o.lam),float(alpha),variant)
    cache_hit=key in REUSE_CONTEXT
    if not cache_hit:
        # One live graph only: bound VRAM, and charge preparation to this evaluation.
        REUSE_CONTEXT.clear()
        R=torch.as_tensor(np.ascontiguousarray(a),device="cuda",dtype=torch.float64);N,M,_=R.shape
        den=torch.as_tensor(o.den,device="cuda",dtype=torch.float64)
        aa_enabled=variant.startswith("aa")
        half=variant.startswith("half") or variant.startswith("adapt_half")
        adaptive=variant.startswith("adapt")
        tri=variant.startswith("tri_")
        compact=variant.startswith("compact") or variant.startswith("aaC") or half or adaptive or tri
        fused=variant.startswith("fused") or compact or aa_enabled
        if aa_enabled:
            aa_depth,aa_stride=map(int,variant.split("_")[1:]);chunk=5
        else:aa_depth=0;aa_stride=0;chunk=int(variant.rsplit("_",1)[-1])
        perm={};inv={}
        if compact:
            for axis,n in ((0,N),(1,M)):
                perm[axis]=torch.cat((torch.arange(0,n,2,device="cuda"),torch.arange(1,n,2,device="cuda").flip((0,))))
                inv[axis]=torch.argsort(perm[axis])
        phase={}
        for axis,n in ((0,N),(1,M)):
            shape=[1]*3;shape[axis]=n
            phase[axis]=torch.exp(-1j*torch.pi*torch.arange(n,device="cuda",dtype=torch.float64)/(2*n)).reshape(shape)
        def dct(v,axis):
            n=v.shape[axis]
            if half:
                h=n//2+1
                r=torch.fft.rfft(v.index_select(axis,perm[axis]),dim=axis)
                z=torch.cat(((r*phase[axis].narrow(axis,0,h)).real,(r.narrow(axis,1,n-h).flip((axis,)).conj()*phase[axis].narrow(axis,h,n-h)).real),dim=axis)*math.sqrt(2/n)
                z.select(axis,0).div_(math.sqrt(2));return z
            if compact:
                z=(torch.fft.fft(v.index_select(axis,perm[axis]),dim=axis)*phase[axis]).real*math.sqrt(2/n)
                z.select(axis,0).div_(math.sqrt(2));return z
            z=torch.fft.rfft(torch.cat((v,v.flip((axis,))),dim=axis),dim=axis).narrow(axis,0,n)
            z=(z*phase[axis]).real/math.sqrt(2*n);z.select(axis,0).div_(math.sqrt(2));return z
        def idct(v,axis):
            n=v.shape[axis]
            if half:
                h=n//2+1
                z=v*math.sqrt(n/2);z.select(axis,0).mul_(math.sqrt(2))
                imag=torch.cat((torch.zeros_like(z.narrow(axis,0,1)),-z.narrow(axis,n-h+1,h-1).flip((axis,))),dim=axis)
                q=torch.fft.irfft(torch.complex(z.narrow(axis,0,h),imag)*phase[axis].narrow(axis,0,h).conj(),n=n,dim=axis)
                return q.index_select(axis,inv[axis])
            if compact:
                z=v*math.sqrt(n/2);z.select(axis,0).mul_(math.sqrt(2))
                imag=torch.cat((torch.zeros_like(z.narrow(axis,0,1)),-z.narrow(axis,1,n-1).flip((axis,))),dim=axis)
                q=torch.fft.ifft(torch.complex(z,imag)*phase[axis].conj(),dim=axis).real
                return q.index_select(axis,inv[axis])
            z=v*math.sqrt(2*n);z.select(axis,0).mul_(math.sqrt(2));z=z*phase[axis].conj()
            shape=list(z.shape);shape[axis]=1
            return torch.fft.irfft(torch.cat((z,torch.zeros(shape,device="cuda",dtype=z.dtype)),dim=axis),n=2*n,dim=axis).narrow(axis,0,n)
        if tri:
            ax=0 if variant.startswith("tri_x") else 1
            other=1-ax;rr=(N,M)[ax];ff=(N,M)[other]
            h=(o.hx,o.ht)[ax];hf=(o.hx,o.ht)[other];off=-1./h**2
            eigen=4*np.sin(np.pi*np.arange(ff)/(2*ff))**2/hf**2
            diag=np.broadcast_to(1+eigen[None,:]-2*off,(rr,ff)).copy()
            diag[0]+=off;diag[-1]+=off
            low=np.zeros_like(diag)
            for i in range(1,rr):
                low[i]=off/diag[i-1];diag[i]-=low[i]*off
            assert np.min(diag)>0
            factors=torch.as_tensor(np.ascontiguousarray(low),device="cuda",dtype=R.dtype)
            invdiag=torch.as_tensor(np.ascontiguousarray(1/diag),device="cuda",dtype=R.dtype)
            width=4 if ax==0 else 2
            def direct_solve(rhs):
                freq=dct(rhs,other).contiguous();tmp=torch.empty_like(freq);out=torch.empty_like(freq)
                grid=(triton.cdiv(ff*2,width),)
                tri_forward[grid](freq,factors,tmp,N,M,rr,triton.next_power_of_2(rr),width,ax,num_warps=4,enable_fp_fusion=False)
                tri_back[grid](tmp,invdiag,out,N,M,rr,triton.next_power_of_2(rr),width,ax,off,num_warps=4,enable_fp_fusion=False)
                return idct(out,other).contiguous()
            # Full original data grid, both components, same D^T D boundary condition.
            t0=time.monotonic();original=idct(idct(dct(dct(R,0),1)/den,1),0).contiguous()
            candidate=direct_solve(R);torch.cuda.synchronize()
            rel=float(torch.linalg.vector_norm(original-candidate)/torch.linalg.vector_norm(original).clamp_min(1e-30))
            report("TRIDIAG_LINEAR_GATE",axis=ax,variant=variant,shape=[N,M,2],relative_error=rel,passed=bool(rel<=1e-11),validation_seconds=time.monotonic()-t0)
            assert rel<=1e-11,"exact linear solve equivalence failed"
            del original,candidate
        def D(v):
            z=torch.zeros(v.shape+(2,),device="cuda",dtype=v.dtype);z[:-1,:,:,0]=(v[1:]-v[:-1])/o.hx;z[:,:-1,:,1]=(v[:,1:]-v[:,:-1])/o.ht;return z
        def DT(v):
            z=torch.zeros(v.shape[:-1],device="cuda",dtype=v.dtype);w=v[:-1,:,:,0]/o.hx;z[:-1]-=w;z[1:]+=w;w=v[:,:-1,:,1]/o.ht;z[:,:-1]-=w;z[:,1:]+=w;return z
        def bn(v):return v.square().sum(dim=(-2,-1),keepdim=True).sqrt()
        Y=torch.zeros_like(R);Z=Y.clone();U=torch.zeros(R.shape+(2,),device="cuda",dtype=R.dtype);V=U.clone()
        if warm is not None:
            Y.copy_(torch.as_tensor(warm["potential"],device="cuda",dtype=R.dtype));U.copy_(D(Y))
            Z.copy_(tau*(Y/o.lam-R));V.copy_(tau*torch.as_tensor(warm["flux"],device="cuda",dtype=R.dtype))
        def values():
            if fused:
                rhs=torch.empty_like(R)
                rhs_k[(triton.cdiv(R.numel(),128),)](Y,Z,U,V,rhs,N,M,o.hx,o.ht,128,enable_fp_fusion=False)
            else:rhs=Y-Z+DT(U-V)
            ph=direct_solve(rhs) if tri else idct(idct(dct(dct(rhs,0),1)/den,1),0).contiguous()
            if fused:
                dp=torch.empty_like(U)
                diff_k[(triton.cdiv(R.numel(),128),)](ph,dp,N,M,o.hx,o.ht,128,enable_fp_fusion=False)
            else:dp=D(ph)
            return ph,dp
        tau_dev=torch.tensor(tau,device="cuda",dtype=R.dtype);tau_changes=[]
        def update(ph,dp):
            if fused:
                if adaptive:prox1_dynamic_k[(triton.cdiv(R.numel(),128),)](ph,R,Y,Z,alpha,tau_dev,o.lam,R.numel(),128,enable_fp_fusion=False)
                else:prox1_dynamic_k[(triton.cdiv(R.numel(),128),)](ph,R,Y,Z,alpha,tau_dev,o.lam,R.numel(),128,enable_fp_fusion=False)
                prox2_k[(triton.cdiv(N*M,128),)](dp,U,V,alpha,N*M,128,enable_fp_fusion=False)
            else:
                h1=alpha*ph+(1-alpha)*Y;h2=alpha*dp+(1-alpha)*U
                yn=(h1+Z+tau*R)/(1+tau/o.lam);aa=h2+V;un=aa/bn(aa).clamp_min(1.)
                Z.add_(h1-yn);V.add_(h2-un);Y.copy_(yn);U.copy_(un)
        def step(): 
            ph,dp=values();update(ph,dp)
        # Check each fused primitive against ordinary FP64 before relying on it.
        if fused:
            test=torch.as_tensor(a,device="cuda",dtype=R.dtype)
            out=torch.empty_like(U);diff_k[(triton.cdiv(R.numel(),128),)](test,out,N,M,o.hx,o.ht,128,enable_fp_fusion=False)
            assert torch.allclose(out,D(test),atol=1e-12,rtol=1e-12)
            del out,test
        state=[x.clone() for x in (Y,Z,U,V)]
        graph=None
        if chunk:
            # Warm up on a dedicated stream before capture, then restore exact initial state.
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                step();step()
            torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                for x,s in zip((Y,Z,U,V),state):x.copy_(s)
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                for _ in range(chunk):step()
            torch.cuda.synchronize()
            for x,s in zip((Y,Z,U,V),state):x.copy_(s)
            torch.cuda.synchronize()
        del state
        REUSE_CONTEXT[key]=(R,Y,Z,U,V,values,update,step,graph,D,DT,bn,tau_dev,direct_solve,dct,idct,den,N,M)
    else:
        (R,Y,Z,U,V,values,update,step,graph,D,DT,bn,tau_dev,direct_solve,dct,idct,den,N,M)=REUSE_CONTEXT[key]
    # All per-shot buffers reset at stable captured addresses. Never carry stale
    # flux or potential except the same explicitly supplied certified warm start.
    R.copy_(torch.as_tensor(np.ascontiguousarray(a),device="cuda",dtype=torch.float64))
    tau_dev.fill_(tau)
    for v0 in (Y,Z,U,V):v0.zero_()
    if warm is not None:
        Y.copy_(torch.as_tensor(warm["potential"],device="cuda",dtype=R.dtype));U.copy_(D(Y))
        Z.copy_(tau*(Y/o.lam-R));V.copy_(tau*torch.as_tensor(warm["flux"],device="cuda",dtype=R.dtype))
    aa_enabled=False;adaptive=False;aa_depth=aa_stride=0;chunk=int(variant.rsplit("_",1)[-1]);tau_changes=[]
    # Check the current RHS (not merely the first shot) and graph replay against
    # ordinary uncaptured identical steps, then restore the pristine initial state.
    q0=idct(idct(dct(dct(R,0),1)/den,1),0).contiguous();q1=direct_solve(R)
    linear_error=float(torch.linalg.vector_norm(q0-q1)/torch.linalg.vector_norm(q0).clamp_min(1e-30))
    assert linear_error<=1e-11
    del q0,q1
    pristine=[v0.clone() for v0 in (Y,Z,U,V)]
    for _ in range(chunk):step()
    direct=[v0.clone() for v0 in (Y,Z,U,V)]
    for v0,src in zip((Y,Z,U,V),pristine):v0.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    replay_error=max(float(torch.linalg.vector_norm(v0-src)/torch.linalg.vector_norm(src).clamp_min(1e-30)) for v0,src in zip((Y,Z,U,V),direct))
    assert replay_error<=1e-11,"stale captured input or graph replay mismatch"
    for v0,src in zip((Y,Z,U,V),pristine):v0.copy_(src)
    del pristine,direct
    torch.cuda.synchronize()
    setup=time.monotonic()-begin;started=time.monotonic();it=1;last_gap=last_res=1.
    aa_history=[];aa_trials=0;aa_accepts=0;aa_seconds=0.
    def snapshot():return torch.cat([q.reshape(-1) for q in (Y,Z,U,V)])
    def restore(w):
        pos=0
        for q in (Y,Z,U,V):
            n=q.numel();q.copy_(w[pos:pos+n].reshape(q.shape));pos+=n
    aa_origin=snapshot() if aa_enabled else None
    def aa_metrics():
        p0,d0=values();sg=V/tau;dl=R-DT(sg)
        pr=bn(sg).sum()+.5*o.lam*dl.square().sum()
        f0=p0/bn(d0).max().clamp_min(1.)
        du=(f0*R).sum()-.5*f0.square().sum()/o.lam
        ga=((pr-du)/torch.maximum(pr.abs(),du.abs()).clamp_min(1e-30)).item()
        rs=((torch.linalg.vector_norm(p0-Y)+torch.linalg.vector_norm(d0-U))/torch.maximum(torch.linalg.vector_norm(p0)+torch.linalg.vector_norm(d0),torch.linalg.vector_norm(Y)+torch.linalg.vector_norm(U)).clamp_min(1e-30)).item()
        return ga,rs
    while it<=60000:
        if it==1 or it%check_every==0 or it==60000:
            ph,dp=values();sigma=V/tau;delta=R-DT(sigma)
            primal=bn(sigma).sum()+.5*o.lam*delta.square().sum()
            feasible=ph/bn(dp).max().clamp_min(1.)
            dual=(feasible*R).sum()-.5*feasible.square().sum()/o.lam
            last_gap=((primal-dual)/torch.maximum(primal.abs(),dual.abs()).clamp_min(1e-30)).item()
            last_res=((torch.linalg.vector_norm(ph-Y)+torch.linalg.vector_norm(dp-U))/torch.maximum(torch.linalg.vector_norm(ph)+torch.linalg.vector_norm(dp),torch.linalg.vector_norm(Y)+torch.linalg.vector_norm(U)).clamp_min(1e-30)).item()
            assert last_gap>=-1e-8
            if max(last_gap,last_res)<=o.tol:
                p=feasible.cpu().numpy();flux=sigma.cpu().numpy();dd=a-o.DT(flux)
                pv=float(o.blocknorm(flux).sum()+.5*o.lam*np.sum(dd*dd));dv=float(np.sum(p*a)-.5*np.sum(p*p)/o.lam)
                cg=(pv-dv)/max(abs(pv),abs(dv),1e-30);con=float(o.blocknorm(o.D(p)).max())
                ph0=ph.cpu().numpy();yp=Y.cpu().numpy();dp0=dp.cpu().numpy();yq=U.cpu().numpy()
                cr=float((np.linalg.norm(ph0-yp)+np.linalg.norm(dp0-yq))/max(np.linalg.norm(ph0)+np.linalg.norm(dp0),np.linalg.norm(yp)+np.linalg.norm(yq),1e-30))
                if -1e-8<=cg<=o.tol and cr<=o.tol and con<=1+1e-12:
                    torch.cuda.synchronize()
                    rec=dict(passed=True,iterations=it,gap=cg,residual=cr,constraint=con,primal=pv,dual=dv,tau=tau,alpha=alpha,cache_hit=cache_hit,replay_error=replay_error,linear_error=linear_error,setup_seconds=setup,iteration_seconds=time.monotonic()-started,warm=warm is not None,variant=variant,aa_trials=aa_trials,aa_accepted=aa_accepts,aa_seconds=aa_seconds,tau_changes=tau_changes)
                    return time.monotonic()-begin,rec,p,dict(potential=p,flux=flux,tau=tau)
            if time.monotonic()-begin>=180. or not budget(40) or it==60000:break
            # Guarded Anderson on the exact full-grid SDMM fixed-point map.
            # The independent NumPy certificate above is unchanged. Reject any
            # trial that worsens both primal-dual gap and fixed-point residual.
            if aa_enabled and it%(check_every*aa_stride)==0:
                at=time.monotonic();current=snapshot();rrr=current-aa_origin
                aa_history.append((current,rrr));aa_history=aa_history[-aa_depth:]
                if len(aa_history)>=2:
                    k=len(aa_history);G=np.empty((k,k),dtype=np.float64)
                    for ii in range(k):
                        for jj in range(ii+1):G[ii,jj]=G[jj,ii]=float(torch.dot(aa_history[ii][1],aa_history[jj][1]))
                    scale_g=max(float(np.trace(G))/k,1e-300)
                    try:
                        coef=np.linalg.solve(G+np.eye(k)*(scale_g*1e-10),np.ones(k));coef/=coef.sum()
                    except (np.linalg.LinAlgError,FloatingPointError):coef=np.full(k,np.nan)
                    if np.isfinite(coef).all() and float(np.sum(np.abs(coef)))<=20.:
                        aa_trials+=1;mixed=torch.zeros_like(current)
                        for c0,(q0,_) in zip(coef,aa_history):mixed.add_(q0,alpha=float(c0))
                        restore(mixed)
                        ng,nr=aa_metrics()
                        good=math.isfinite(ng) and math.isfinite(nr) and -1e-8<=ng<=max(last_gap,1e-15)*1.05 and nr<=max(last_res,1e-15)*1.05 and max(ng,nr)<=.98*max(last_gap,last_res)
                        if good:
                            aa_accepts+=1;ph,dp=values();last_gap=ng;last_res=nr
                        else:
                            restore(current)
                            # Prevent accumulated bad directions.
                            aa_history=aa_history[-1:]
                        del mixed
                aa_origin=snapshot();aa_seconds+=time.monotonic()-at
            if adaptive and it%(check_every*10)==0 and len(tau_changes)<5:
                h1=alpha*ph+(1-alpha)*Y;h2=alpha*dp+(1-alpha)*U
                yn=(h1+Z+tau*R)/(1+tau/o.lam);qq=h2+V;un=qq/bn(qq).clamp_min(1.)
                dtv=float(torch.linalg.vector_norm(yn-Y+DT(un-U))/torch.linalg.vector_norm(Z+DT(V)).clamp_min(1e-30))
                new_tau=max(.05,tau*.7) if last_res>5*dtv else min(.9,tau*1.4) if dtv>5*last_res else tau
                if new_tau!=tau:
                    Z.mul_(new_tau/tau);V.mul_(new_tau/tau);tau=new_tau;tau_dev.fill_(tau);tau_changes.append((it,tau));ph,dp=values()
            update(ph,dp);it+=1
        else:
            until=min(60000,((it//check_every)+1)*check_every)-it
            if graph is not None and until>=chunk:
                graph.replay();it+=chunk
            else:step();it+=1
    torch.cuda.synchronize()
    return time.monotonic()-begin,dict(passed=False,iterations=it,gap=last_gap,residual=last_res,tau=tau,alpha=alpha,cache_hit=cache_hit,replay_error=replay_error,linear_error=linear_error,setup_seconds=setup,iteration_seconds=time.monotonic()-started,variant=variant,aa_trials=aa_trials,aa_accepted=aa_accepts,aa_seconds=aa_seconds,tau_changes=tau_changes),None,None

def alternative_seed(o,a,warm,variant):
    begin=time.monotonic()
    R=torch.as_tensor(a,device="cuda",dtype=torch.float64);N,M,_=R.shape
    zeros=torch.zeros_like(R);zero_flux=torch.zeros(R.shape+(2,),device="cuda",dtype=R.dtype)
    def D(q):
        q=q.contiguous();z=torch.empty_like(zero_flux)
        diff_k[(triton.cdiv(q.numel(),128),)](q,z,N,M,o.hx,o.ht,128,enable_fp_fusion=False);return z
    def DT(q):
        z=torch.empty_like(R)
        rhs_k[(triton.cdiv(R.numel(),128),)](zeros,zeros,q,zero_flux,z,N,M,o.hx,o.ht,128,enable_fp_fusion=False);return z
    def bn(v):return v.square().sum(dim=(-2,-1),keepdim=True).sqrt()
    def shrink(v,t):return v*(1-t/bn(v).clamp_min(1e-30)).clamp_min(0.)
    S=zero_flux.clone();P=zeros.clone()
    if warm is not None:
        S.copy_(torch.as_tensor(warm["flux"],device="cuda",dtype=R.dtype));P.copy_(torch.as_tensor(warm["potential"],device="cuda",dtype=R.dtype))
    L=4/o.hx**2+4/o.ht**2
    AUX=S.clone() if variant=="fista" else P.clone()
    t=torch.ones((),device="cuda",dtype=R.dtype)
    scale=math.sqrt(o.lam) if variant=="pdhg_acc" else 1.
    ts=torch.full((),.99*scale/math.sqrt(L),device="cuda",dtype=R.dtype)
    tp=torch.full((),.99/scale/math.sqrt(L),device="cuda",dtype=R.dtype)
    def step():
        if variant=="fista":
            lr=.99/(o.lam*L);s=shrink(AUX+lr*o.lam*D(R-DT(AUX)),lr)
            tn=(1+torch.sqrt(1+4*t*t))*.5
            AUX.copy_(s+((t-1)/tn)*(s-S));S.copy_(s);t.copy_(tn)
        else:
            s=shrink(S+ts*D(AUX),ts)
            pn=(P+tp*(R-DT(s)))/(1+tp/o.lam)
            th=(1+2*tp/o.lam).rsqrt() if variant=="pdhg_acc" else torch.ones_like(tp)
            AUX.copy_(pn+th*(pn-P));S.copy_(s);P.copy_(pn)
            if variant=="pdhg_acc":tp.mul_(th);ts.div_(th)
    def cert_guess():
        p=o.lam*(R-DT(S)) if variant=="fista" else P
        p=p/bn(D(p)).max().clamp_min(1.)
        pr=bn(S).sum()+.5*o.lam*(R-DT(S)).square().sum();du=(p*R).sum()-.5*p.square().sum()/o.lam
        gap=float((pr-du)/torch.maximum(pr.abs(),du.abs()).clamp_min(1e-30))
        return p,gap
    p,gap=cert_guess();best=gap;bestp=p.clone();bests=S.clone()
    state=[q.clone() for q in (S,P,AUX,t,ts,tp)]
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):step();step()
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for q,v in zip((S,P,AUX,t,ts,tp),state):q.copy_(v)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for _ in range(10):step()
    torch.cuda.synchronize()
    for q,v in zip((S,P,AUX,t,ts,tp),state):q.copy_(v)
    torch.cuda.synchronize();del state
    it=0
    for k in range(160):
        graph.replay();it+=10
        if it%100==0:
            pp,gg=cert_guess()
            if math.isfinite(gg) and -1e-8<=gg<best:
                best=gg;bestp=pp.clone();bests=S.clone()
            if best<=o.tol or time.monotonic()-begin>=4. or not budget(90):break
    torch.cuda.synchronize()
    seed=dict(potential=bestp.cpu().numpy(),flux=bests.cpu().numpy())
    # This intermediate guess is NOT a result. The original full FP64 SDMM
    # final solver must satisfy independent gap/residual/constraint and gradient comparisons.
    return seed,dict(algorithm=variant,iterations=it,initial_gap=gap,best_gap=best,seconds=time.monotonic()-begin)

def certified_vuot(obj,y,reference=False):
    z,scale,axis=obj.normalize(y);rr=obj.lift(z)-obj.d
    if not np.any(rr):
        obj.pending={}
        obj.last=[dict(iterations=0,gap=0.,residual=0.,dual_constraint=0.) for _ in range(len(z))]
        return 0.,np.zeros_like(z)
    obj.num_calls=getattr(obj,"num_calls",0)+1
    t=time.monotonic();records=[];gg=[];fsum=0.;pending={}
    prior=getattr(obj,"accepted",{})
    REUSE_CONTEXT.clear();torch.cuda.synchronize()
    for j in range(len(z)):
        if not budget(120):raise RuntimeError("formal deadline before complete certified evaluation")
        band=obj.night_band
        warm=prior.get(j)
        assert band==12.
        # Exact same FP64 objective and independent vuot_tol() certificates.
        # Prefer the successful R444 solver setting, then bounded fallback.
        alpha=1.9;interval=40;tau=.5
        order=[("tri_t_10",alpha,tau,interval,warm is not None)]
        order.extend([("compact_5",alpha,.5,interval,False),("tri_t_10",alpha,.3,interval,warm is not None),("compact_5",alpha,.4,interval,False),("compact_5",alpha,.6,interval,False)])
        seen=set();rec=None;pot=None;state=None;elapsed=0.
        for mode,a,tt,c,hot in order:
            if (mode,a,tt,c,hot) in seen:continue
            if not budget(100):break
            seen.add((mode,a,tt,c,hot));attempt=time.monotonic()
            try:
                seed=warm if hot else None
                if band==3. and hot:
                    seed,st=alternative_seed(obj,rr[j],seed,"pdhg")
                    night_log("PREDICTOR",dict(shot=j,**st))
                if mode=="compact_5" and REUSE_CONTEXT:
                    REUSE_CONTEXT.clear();torch.cuda.synchronize()
                solver=reused_shot if mode.startswith("tri_t_") else optimized_shot
                sec,rec,pot,state=solver(obj,rr[j],tt,a,c,mode,warm=seed)
            except Exception as e:
                night_log("VUOT_PILOT_BLOCKED",dict(frequency=band,shot=j,variant=mode,error=str(e)[:500],seconds=time.monotonic()-attempt))
                # Do not silently conceal a kernel/graph error or switch objectives.
                raise
            elapsed+=time.monotonic()-attempt
            night_log("VUOT_PILOT_SHOT",dict(frequency=band,eval=obj.num_calls,shot=j,reference=mode=="reference",check_every=c,cap=60000,attempt=len(seen),seconds=sec,**rec))
            if rec["passed"]:break
        if rec is None or not rec["passed"] or state is None:raise RuntimeError("VUOT independent certificate failed: no approximate update")
        pending[j]=state
        fsum+=rec["dual"];gg.append(pot[...,0]+obj.lift_deriv(z[j])*pot[...,1])
        records.append(dict(**rec,dual_constraint=rec["constraint"],attempts=len(seen),total_attempt_seconds=elapsed))
    REUSE_CONTEXT.clear()
    g=np.stack(gg);obj.last=records;obj.pending=pending
    g=(g-z*np.mean(g*z,axis=axis,keepdims=True))/scale
    night_log("VUOT_PILOT_FULL_GATE",dict(frequency=obj.night_band,eval=obj.num_calls,shots=len(records),passed_count=len(records),seconds=time.monotonic()-t,fallbacks=sum(q["attempts"]>1 for q in records),warm_count=sum(bool(q.get("warm",False)) for q in records),warm_source_accepted_model_sha=getattr(obj,"accepted_model_sha",None),maxgap=max(q["gap"] for q in records),maxres=max(q["residual"] for q in records),maxconstraint=max(q["dual_constraint"] for q in records)))
    return fsum/z.size,g/z.size
def single(p):
    global gsot_eval,vuot_eval
    _,spec,x,obs=b.locked()
    assert tuple(obs.shape)==(20,2000,200,1)
    assert array_sha(x.cpu().numpy())=="c51f5fd1bcc175ca895203995de75867368566aa2152aa6912d50d696f690d72"
    cp=b.acquire_cp(spec,x);r.cleanup()
    assert launch.MAX_BATCH==8
    native_test(p["method"])
    total=torch.cuda.mem_get_info()[1];cap=20*GIB if total>=40*GIB else 10*GIB
    torch.cuda.set_per_process_memory_fraction(cap/total,0)
    with b.ExactFP64Acoustic(b.CUDA,cp,spec["w"],spec["s"],spec["r"]) as eng:
        def guard():
            free,_=torch.cuda.mem_get_info()
            assert free>=12*GIB and torch.cuda.max_memory_reserved()<=cap
        eng._guard=guard
        y0=eng.predict(x,FULL);raw=b.raw_report(y0,obs,3.)
        assert abs(raw["raw_relative"]-.8383512912448663)<=2.e-8*.8383512912448663
        say("INITIAL",dict(arm=p["name"],raw=raw,preflight_forward_calls=1))
        if p["method"]=="GSOT":gsot_eval=accelerated_gsot
        else:vuot_eval=certified_vuot
        assert p["phase"] in ("gsotpilot","vuotpilot")
        live_init(NODE);receipt=run_arm(eng,x,obs,p,{},None)
        assert receipt["complete"] and receipt["non_descending_steps"]==0
def source_blob(path):
    from marmcomp_live import req
    ref="marmcomp-live-formal300-51609826315-1-3"
    value=req("/contents/"+path+"?ref="+ref)
    import base64
    assert value["encoding"]=="base64"
    blob=base64.b64decode(value["content"])
    assert hashlib.sha1(("blob "+str(len(blob))+"\0").encode()+blob).hexdigest()==value["sha"]
    return blob
def read_restart_model():
    import io
    from marmcomp_live import req
    run=req("/actions/runs/51609826315")
    assert run["head_sha"]=="8b5c735a6fb13e7a9d76d5dcb81c828f7a3027de" and run["run_attempt"]==1
    job=req("/actions/jobs/159642863788")
    assert job["run_id"]==51609826315 and job["conclusion"]=="failure"
    terminal=json.loads(source_blob("live_input/terminal.json"))
    assert terminal["node"]==3 and terminal["receipt"] is None and len(terminal["trace"])==273
    row=terminal["trace"][-1]
    assert row["step"]==273 and row["model_sha"]=="0f284a843c20304e0c2af3f8ba38f412d45234d1fce52a41b1f68ad3d0cc03eb"
    assert row["frequency"]==12 and row["Q_descended"] and row["pcg_after"]["max_gap"]<=vuot_tol() and row["pcg_after"]["max_residual"]<=vuot_tol()
    assert len(terminal["audits"])==3 and all(z["pass_fd"] and z["scaled_error"]<=1e-10 for z in terminal["audits"])
    with np.load(io.BytesIO(source_blob("live_input/0273.npz")),allow_pickle=False) as c:
        a=c["model"].copy(); md=json.loads(c["meta"].item())
    assert a.shape==(141,681) and a.dtype==np.float64 and np.isfinite(a).all()
    assert md["run"]=="51609826315" and md["step"]==273 and md["method"]=="VUOT" and md["node"]==3
    assert array_sha(a)==md["array_sha256"]==row["model_sha"]
    buf=io.BytesIO();np.save(buf,a,allow_pickle=False)
    assert hashlib.sha256(buf.getvalue()).hexdigest()==md["file_sha256"]=="08cb64dc1126687ee225f9965cd07545c2a7ce015ec05233ccf31a6f58d67d59"
    say("RESTART_273_VERIFIED",dict(model_sha=array_sha(a),file_sha=md["file_sha256"],original_Q=row["Q_after"],source_run=51609826315,source_step=273,old_optimizer_and_failed_trial_not_serialized=True))
    return a,row
def verify_pilot():
    from marmcomp_live import req
    run=req("/actions/runs/51811302924")
    assert run["head_sha"]=="5ea9279b1855e6359e0ddf5f65ad69e7b437cc1d" and run["run_attempt"]==1 and run["conclusion"]=="success"
    job=req("/actions/jobs/160176715188")
    assert job["conclusion"]=="success" and job["run_id"]==51811302924
    from datetime import datetime
    spent=(datetime.fromisoformat(job["completed_at"].replace("Z","+00:00"))-datetime.fromisoformat(job["started_at"].replace("Z","+00:00"))).total_seconds()
    d=req("/contents/pilot_receipt.json?ref=vuot-r444-pilot-result-51811302924-1-3")
    import base64
    raw=base64.b64decode(d["content"])
    assert hashlib.sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()==d["sha"]
    pilot=json.loads(raw)
    assert pilot["passed"] and pilot["diagnostic_only"] and pilot["accepted_steps"]==0 and pilot["source_step"]==273
    assert pilot["model_sha"]=="0f284a843c20304e0c2af3f8ba38f412d45234d1fce52a41b1f68ad3d0cc03eb" and pilot["inner_tol"]==vuot_tol() and pilot["inner_cap"]==60000
    assert [x["shot"] for x in pilot["shots"]]==[12,9,15]
    for rr in pilot["shots"]:
        c=rr["certificate"]
        assert c["passed"] and -1e-8<=c["gap"]<=vuot_tol() and c["residual"]<=vuot_tol() and c["constraint"]<=1+1e-12
    assert pilot["shots"][0]["directional_fd"]["passed"]
    return pilot,spent
def restore_stage(d,a):
    import io
    old=Path.home()/"results/marmcomp-formal300-51609826315-1-s3/results"
    old=old.resolve(strict=True)
    arm=old/"arm_vuot"
    manifest={}
    for line in (old/"MANIFEST_pure.sha256").read_text().splitlines():
        h,path=line.split(maxsplit=1);manifest[path.strip().removeprefix("./")]=h
    def locked(path):
        p=arm/path
        data=p.read_bytes()
        hh=hashlib.sha256(data).hexdigest()
        assert manifest["arm_vuot/"+path]==hh,path
        return data,hh
    sources={}
    def save_old(path):
        data,hh=locked(path);sources[path]=hh
        dest=d/path
        assert not dest.exists()
        dest.write_bytes(data)
        return data
    stage=json.loads(save_old("stage_receipts.json"))[-1]
    # Preserve whole 12 Hz objective normalization and model variable scale.
    assert stage["stage"]==2 and stage["first_step"]==100 and stage["last_step"]==273 and stage["accepted_steps"]==173 and stage["evals"]==175
    assert stage["Q0"]==0.15770299281586894 and stage["scale"]==1449.5939427193148
    assert stage["maxcor"]==100 and stage["maxls"]==20 and stage["maxfun"]==600 and stage["maxiter"]==200
    P=np.load(io.BytesIO(save_old("preconditioner_stage2.npy")),allow_pickle=False)
    D=np.load(io.BytesIO(save_old("variable_scale_stage2.npy")),allow_pickle=False)
    g0=np.load(io.BytesIO(save_old("raw_gradient_12Hz.npy")),allow_pickle=False)
    old100=np.load(io.BytesIO(save_old("velocity_0100.npy")),allow_pickle=False)
    old273=np.load(io.BytesIO(locked("velocity_0273.npy")[0]),allow_pickle=False)
    assert np.array_equal(a,old273)
    with np.load(io.BytesIO(source_blob("live_input/0100.npz")),allow_pickle=False) as fs:
        assert np.array_equal(old100,fs["model"])
        md=json.loads(fs["meta"].item())
        assert array_sha(old100)==md["array_sha256"] and md["run"]=="51609826315" and md["step"]==100
    assert P.shape==D.shape==g0.shape==old100.shape==a.shape and all(v.dtype==np.float64 and np.isfinite(v).all() for v in (P,D,g0,old100))
    gp=float(np.sqrt(np.mean(g0*g0)));row=np.sqrt(np.mean(g0*g0,axis=1))
    expect=np.ones(a.shape,np.float64);expect[:]=np.clip(gp/np.maximum(row,.01*gp),.25,8.)[:,None]
    assert np.array_equal(expect,P) and np.array_equal(stage["scale"]*np.sqrt(P),D)
    assert float(D.min())==stage["scale_min"] and float(D.max())==stage["scale_max"]
    assert gp==stage["raw_gradient_rms"]
    z0=(a-old100)/D;back=old100+D*z0
    reconstruction_error=float(np.max(np.abs(back-a)))
    assert reconstruction_error<=2e-12
    # Translation z=(v-v273)/D is an identical affine coordinate map.
    # Recenter avoids roundoff perturbation of the exact sealed 273 baseline.
    receipt=dict(source_file_sha256=sources,original_12Hz_stage=stage,original_base_sha=array_sha(old100),original_variable_scale_sha=array_sha(D),recentered_at_273=True,original_coordinate_reconstruction_max_abs=reconstruction_error,lbfgs_history_restarted=True,old_solver_state_absent=True)
    atomic(d/"original_stage_receipt.json",receipt)
    say("R445_ORIGINAL_STAGE_VERIFIED",receipt)
    return D,stage
def run_restart(eng,start,obs,p,a,oldrow,pilot,spent):
    from scipy.optimize import minimize
    import shutil
    d=OUT/"arm_vuot_restart273";d.mkdir()
    D,setting=restore_stage(d,a)
    atomic(OUT/"progress_config.json",dict(p,restart_step=273,prior_run=51609826315,pilot=51811302924,inner_cap=60000,objective_unchanged=True))
    terminal=json.loads(source_blob("live_input/terminal.json"))
    trace=list(terminal["trace"]);audits=list(terminal["audits"])
    atomic(d/"trace.json",trace);atomic(d/"gradient_audits.json",audits)
    np.save(d/"velocity_0273.npy",a,allow_pickle=False)
    live_checkpoint(d,273,oldrow)
    nstep=273;forward=oldrow["explicit_forward_calls"];reverse=oldrow["reverse_calls"]
    old_elapsed=oldrow["elapsed_seconds"]
    failed_tail_seconds=908.0271462 # source job STEP273 14:11:12.2131046Z through STAGE_END 14:26:20.2402508Z
    t0=time.monotonic()
    elapsed=lambda:old_elapsed+failed_tail_seconds+spent+time.monotonic()-t0
    path_length=oldrow["cumulative_RMS_path"];last_q=oldrow["Q_after"]
    x=torch.as_tensor(a,device=start.device,dtype=start.dtype).clone().contiguous();b.safe(x)
    f=12.;G={}
    # Full accepted-state objective, then full physical directional gradient.
    baseline,tm=one(eng,None,x,obs,f,G,False,"VUOT")
    y,c,g,q=baseline;forward+=1;reverse+=1
    assert abs(q-oldrow["Q_after"])/max(abs(oldrow["Q_after"]),1e-30)<=5e-7
    G["obj"].accepted=G["obj"].pending
    G["obj"].accepted_model_sha=array_sha(a)
    baseline_state=G["obj"].accepted
    q0=setting["Q0"];P=(D/setting["scale"])**2
    gg=torch.as_tensor(P,device=x.device,dtype=x.dtype)*g
    u=(-gg/gg.square().mean().sqrt()).contiguous()
    check=audit(eng,x,u,g,obs,f,G,"VUOT");forward+=4
    zu=u.cpu().numpy()/D;g0=g.cpu().numpy()
    trans=float(np.sum((D*g0/q0)*zu));physical=dot(g,u)/q0
    check.update(stage=2,frequency=f,step_before=273,restart=True,scaled_derivative=trans,physical_derivative_div_q0=physical,scaled_error=abs(trans-physical)/max(abs(physical),1e-30))
    audits.append(check);atomic(d/"gradient_audits.json",audits);say("R445_RESTART_FULL_AUDIT",check)
    assert check["pass_fd"] and check["scaled_error"]<=1e-10
    zero=np.zeros(a.size,dtype=np.float64);base=a.copy();shape=a.shape
    raw=b.raw_report(y,obs,f)
    cache=dict(z=zero.copy(),model=base.copy(),q=q,grad=(D*g0/q0).ravel().copy(),raw=raw,pc=tm["pcg"],certified_state=baseline_state)
    del y,c,g,gg,u,baseline
    # Independent truth-only scorer verifies old sealed state again. Never
    # use its RMSE/SSIM for optimizer selection, acceptance, or stopping.
    last_q=q
    say("R445_BASELINE_REEVALUATED",dict(q=q,old_q=oldrow["Q_after"],q0=q0,relative_error=abs(q-oldrow["Q_after"])/abs(oldrow["Q_after"]),elapsed=elapsed()))
    count=1;limit_new=81;lower,upper=p["velocity_bounds"]
    evals=[]
    def save_candidate(v,z,tag):
        # Last evaluated candidate survives a solver failure; independent
        # source branch, never overwrite old 273 or accepted checkpoint files.
        path=d/("candidate_last_"+tag+".npz");tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as fd:np.savez(fd,model=v,z=z)
        os.replace(tmp,path)
    def fun(z):
        nonlocal cache,count,forward,reverse
        if np.array_equal(z,cache["z"]):return cache["q"]/q0,cache["grad"].copy()
        if count>=limit_new:raise BudgetStop("restart objective budget")
        v=base+D*z.reshape(shape);vt=torch.as_tensor(v,device=x.device,dtype=x.dtype).contiguous();b.safe(vt)
        assert float(vt.min())>=lower-1e-8 and float(vt.max())<=upper+1e-8
        save_candidate(v,z,"input")
        b.thermo();vals,timing=one(eng,None,vt,obs,f,G,False,"VUOT")
        pred,c,g,q=vals;forward+=1;reverse+=1;count+=1
        gz=(D*g.cpu().numpy()/q0).ravel().copy();assert np.isfinite(gz).all()
        raw=b.raw_report(pred,obs,f)
        cache=dict(z=z.copy(),model=v.copy(),q=q,grad=gz,raw=raw,pc=timing["pcg"],certified_state=G["obj"].pending)
        e=dict(stage=2,frequency=f,restart=True,objective_evals=count,accepted_before=nstep,Q=q,normalized_Q=q/q0,gradient_inf=float(np.max(np.abs(gz))),explicit_forward_calls=forward,reverse_calls=reverse,timing=timing)
        evals.append(e);atomic(d/"evaluations_restart.json",evals);say("EVAL",e)
        return q/q0,gz.copy()
    def callback(z):
        nonlocal x,nstep,path_length,last_q
        if not np.array_equal(z,cache["z"]):fun(z)
        v=torch.as_tensor(cache["model"],device=x.device,dtype=x.dtype).contiguous();b.safe(v)
        assert cache["q"]<=last_q and (nstep!=273 or cache["q"]<=oldrow["Q_after"]),"non-descending certified step"
        step=float((v-x).square().mean().sqrt());path_length+=step;nstep+=1
        assert nstep<=300 and shutil.disk_usage(d).free>1024**3
        row=dict(arm="vuot_restart273",step=nstep,stage=2,frequency=f,Q_before=last_q,Q_after=cache["q"],Q_descended=True,step_rms=step,cumulative_RMS_path=path_length,net_RMS_from_initial=float((v-start).square().mean().sqrt()),explicit_forward_calls=forward,reverse_calls=reverse,raw_after=cache["raw"],pcg_after=cache["pc"],model_sha=array_sha(v.cpu().numpy()),elapsed_seconds=elapsed(),prior_source_step=273,optimizer_restart=True)
        np.save(d/("velocity_%04d.npy"%nstep),v.cpu().numpy(),allow_pickle=False)
        # Preserve actual accepted coordinates and gradient for diagnosis.
        np.savez_compressed(d/("outer_%04d.npz"%nstep),z=z,gradient=cache["grad"],objective=cache["q"])
        trace.append(row);atomic(d/"trace.json",trace);say("STEP",row)
        live_checkpoint(d,nstep,row)
        G["obj"].accepted=cache["certified_state"];G["obj"].accepted_model_sha=row["model_sha"]
        x=v.detach();last_q=cache["q"]
    bounds=list(zip(((lower-base)/D).ravel(),((upper-base)/D).ravel()))
    reason="";status=None
    try:
        res=minimize(fun,zero,method="L-BFGS-B",jac=True,bounds=bounds,callback=callback,options=dict(maxiter=27,maxfun=limit_new,maxcor=p["maxcor"],maxls=p["maxls"],ftol=0.,gtol=0.))
        reason=str(res.message);status=int(res.status)
        if not res.success and status!=1:raise RuntimeError("L-BFGS-B failure: "+reason)
    except BudgetStop as e:reason=str(e);status=1
    finally:
        rr=dict(complete=nstep==300,steps=nstep,restart_steps=nstep-273,source_steps=273,old_optimizer_history_missing=True,restart=True,stage=2,frequency=12,original_12Hz_q0=q0,original_D_sha=array_sha(D),new_evals=count,original_successful_evals=175,original_failed_trial_count=1,formal_restart_maxfun=limit_new,new_gradient_audit=check,termination=reason,status=status,elapsed_seconds=elapsed(),original_accepted_elapsed_seconds=old_elapsed,original_failure_tail_seconds=failed_tail_seconds,pilot_job_elapsed_seconds=spent,elapsed_definition="original accepted-step elapsed + old failed tail to stage end + independent R444 pilot job + R445 timing from full baseline (setup and duplicate score excluded)",forward_calls=forward,reverse_calls=reverse,non_descending_steps=sum(not z["Q_descended"] for z in trace),only_native_updates=True,only_Q_updates=False,only_L2_updates=False)
        atomic(d/"receipt.json",rr);say("R445_RESTART_RECEIPT",rr)
    assert nstep==300
def main():
    p=candidates("vuotpilot")[0]
    p.update(restart=True,source_step=273,inner_cap=60000)
    atomic(OUT/"progress_config.json",p)
    pilot,spent=verify_pilot()
    a,oldrow=read_restart_model()
    _,spec,start,obs=b.locked()
    assert tuple(obs.shape)==(20,2000,200,1) and array_sha(start.cpu().numpy())=="c51f5fd1bcc175ca895203995de75867368566aa2152aa6912d50d696f690d72"
    cp=b.acquire_cp(spec,start);r.cleanup();native_test("VUOT")
    total=torch.cuda.mem_get_info()[1];cap=20*GIB if total>=40*GIB else 10*GIB
    torch.cuda.set_per_process_memory_fraction(cap/total,0)
    global vuot_eval
    vuot_eval=certified_vuot
    live_init(NODE)
    try:
        with b.ExactFP64Acoustic(b.CUDA,cp,spec["w"],spec["s"],spec["r"]) as eng:
            def guard():
                free,_=torch.cuda.mem_get_info()
                assert free>=12*GIB and torch.cuda.max_memory_reserved()<=cap
            eng._guard=guard
            run_restart(eng,start,obs,p,a,oldrow,pilot,spent)
    finally:
        d=OUT/"arm_vuot_restart273";rpath=d/"receipt.json";tpath=d/"trace.json";apath=d/"gradient_audits.json"
        load=lambda p,default:json.loads(p.read_text()) if p.is_file() else default
        # Terminal publication is scoped to new branch. It explicitly carries
        # old history and new restart status; original run remains immutable.
        status=dict(node=NODE,receipt=load(rpath,None),trace=load(tpath,[]),audits=load(apath,[]))
        if tpath.is_file():live_json(NODE,"live_input/terminal.json",status)
if __name__=="__main__":main()

