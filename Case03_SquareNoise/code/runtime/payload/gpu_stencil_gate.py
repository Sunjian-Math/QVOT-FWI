"""R132: GPU port gate for the frozen r08/R72 fourth-order acoustic stencil.
Diagnostic synthetic states, not R55 observations. No change to transport losses.
Float64; torch GPU batches shots. CPU reference independently loops over shots.
"""
import json, os, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
OUT=Path(os.environ.get("R132_OUT","r132-results"));OUT.mkdir(parents=True,exist_ok=True)
assert torch.cuda.is_available(), "CUDA required; no CPU fallback"
def lap(u,h):
    a=u[...,2:-2,2:-2]
    return ((4/3)*(u[...,1:-3,2:-2]+u[...,3:-1,2:-2]+u[...,2:-2,1:-3]+u[...,2:-2,3:-1]-4*a)-(1/12)*(u[...,:-4,2:-2]+u[...,4:,2:-2]+u[...,2:-2,:-4]+u[...,2:-2,4:]-4*a))/(h*h)
def geometry(fac=3):
    nz,nx=29*fac+1,39*fac+1;a=10*fac;dt=.0015/fac;h=10/fac;nt=209*fac+1
    z,x=np.indices((nz+2*a,nx+2*a));sig=(-3*2600*np.log(1e-6)/200)*((np.maximum(0,np.maximum(a-x,x-(nx+a-1)))/a)**2+(np.maximum(0,np.maximum(a-z,z-(nz+a-1)))/a)**2)
    return nz,nx,a,dt,h,nt,sig,np.array([4,9,14,19,24])*fac+a,3*fac+a,np.arange(2,29,2)*fac+a,36*fac+a,np.arange(12,210,3)*fac
nz,nx,a,dt,h,nt,sig,sz,sx,rz,rx,ts=geometry()
fac=3
def wave(ab):
    f=25+3*ab[0];tau=.004*ab[1];tt=np.arange(nt)*dt-.04-tau;t=np.pi*f*tt;e=np.exp(-t*t);w=(1-2*t*t)*e;der=(4*t**3-6*t)*e
    return w,np.column_stack((der*np.pi*3*tt,der*(-np.pi*f*.004)))
# Independent CPU reference: same recurrence and indexing as r08/R72, one shot at a time.
def cpu_forward(v,w,shot,need=True):
    prev=np.zeros_like(v);cur=prev.copy();nxt=prev.copy();s=np.zeros((nt-1,*v.shape)) if need else None;d=np.zeros((nt,len(rz)));den=1+sig*dt;b=1-sig*dt;scale=v*v*dt*dt;I=np.s_[2:-2,2:-2]
    for it in range(nt-1):
        L=lap(cur,h);nxt[I]=(2*cur[I]-b[I]*prev[I]+scale[I]*L)/den[I]
        nxt[shot,sx]+=scale[shot,sx]*w[it]*fac**2
        if need:
            s[it][I]=2*v[I]*dt*dt*L/den[I]
            s[it,shot,sx]+=2*v[shot,sx]*dt*dt*w[it]*fac**2
        d[it+1]=nxt[rz,rx];prev,cur,nxt=cur,nxt,prev
    return d,s
def cpu_tangent(v,s,dv,dw,shot):
    prev=np.zeros_like(v);cur=prev.copy();nxt=prev.copy();d=np.zeros((nt,len(rz)));den=1+sig*dt;b=1-sig*dt;scale=v*v*dt*dt;I=np.s_[2:-2,2:-2]
    for it in range(nt-1):
        nxt[I]=(2*cur[I]-b[I]*prev[I]+scale[I]*lap(cur,h))/den[I]+s[it][I]*dv[I]
        nxt[shot,sx]+=scale[shot,sx]*dw[it]*fac**2
        d[it+1]=nxt[rz,rx];prev,cur,nxt=cur,nxt,prev
    return d
def cpu_adjoint(v,s,r,shot):
    den=1+sig*dt;scale=v*v*dt*dt/den;b=-(1-sig*dt)/den;q=np.zeros_like(v);future=q.copy();previous=q.copy();weighted=q.copy();g=q.copy();gw=np.zeros(nt);I=np.s_[2:-2,2:-2]
    for it in range(nt-2,-1,-1):
        q[rz,rx]+=r[it+1];gw[it]=q[shot,sx]*v[shot,sx]**2*dt**2*fac**2
        g[I]+=q[I]*s[it][I];weighted[I]=scale[I]*q[I]
        previous[I]=2*q[I]/den[I]+lap(weighted,h)+b[I]*future[I];future,q,previous=q,previous,future
    return g,gw
class GPU:
    def __init__(self):
        self.dev=torch.device("cuda")
        self.sig=self.to(sig);self.sh=torch.arange(len(sz),device=self.dev);self.sz=torch.as_tensor(sz,device=self.dev);self.rz=torch.as_tensor(rz,device=self.dev);self.I=(slice(None),slice(2,-2),slice(2,-2))
    def to(self,x):return torch.as_tensor(x,dtype=torch.float64,device=self.dev)
    def zero(self,v):return torch.zeros((len(sz),*v.shape),dtype=v.dtype,device=v.device)
    def forward(self,v,w,need=True):
        prev=self.zero(v);cur=prev.clone();nxt=prev.clone();d=torch.zeros((nt,len(sz),len(rz)),dtype=v.dtype,device=v.device)
        s=torch.zeros((nt-1,len(sz),*v.shape),dtype=v.dtype,device=v.device) if need else None
        den=1+self.sig*dt;b=1-self.sig*dt;scale=v*v*dt*dt;I=self.I;J=(slice(2,-2),slice(2,-2));inj=(self.sh,self.sz,sx)
        for it in range(nt-1):
            L=lap(cur,h);nxt[I]=(2*cur[I]-b[J]*prev[I]+scale[J]*L)/den[J]
            nxt[inj]+=scale[self.sz,sx]*w[it]*fac**2
            if need:
                s[it][I]=2*v[J]*dt*dt*L/den[J]
                s[it][inj]+=2*v[self.sz,sx]*dt*dt*w[it]*fac**2
            d[it+1]=nxt[:,self.rz,rx];prev,cur,nxt=cur,nxt,prev
        return d,s
    def tangent(self,v,s,dv,dw):
        prev=self.zero(v);cur=prev.clone();nxt=prev.clone();d=torch.zeros((nt,len(sz),len(rz)),dtype=v.dtype,device=v.device)
        den=1+self.sig*dt;b=1-self.sig*dt;scale=v*v*dt*dt;I=self.I;J=(slice(2,-2),slice(2,-2));inj=(self.sh,self.sz,sx)
        for it in range(nt-1):
            nxt[I]=(2*cur[I]-b[J]*prev[I]+scale[J]*lap(cur,h))/den[J]+s[it][I]*dv[J]
            nxt[inj]+=scale[self.sz,sx]*dw[it]*fac**2
            d[it+1]=nxt[:,self.rz,rx];prev,cur,nxt=cur,nxt,prev
        return d
    def adjoint(self,v,s,r):
        den=1+self.sig*dt;scale=v*v*dt*dt/den;b=-(1-self.sig*dt)/den;q=self.zero(v);future=q.clone();previous=q.clone();weighted=q.clone();g=q.clone();gw=torch.zeros((nt,len(sz)),dtype=v.dtype,device=v.device);I=self.I;J=(slice(2,-2),slice(2,-2));inj=(self.sh,self.sz,sx)
        for it in range(nt-2,-1,-1):
            q[:,self.rz,rx]+=r[it+1];gw[it]=q[inj]*v[self.sz,sx]**2*dt**2*fac**2
            g[I]+=q[I]*s[it][I];weighted[I]=scale[J]*q[I]
            previous[I]=2*q[I]/den[J]+lap(weighted,h)+b[J]*future[I];future,q,previous=q,previous,future
        return g.sum(0),gw.sum(1)
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def timed(fn,gpu=False):
    if gpu:torch.cuda.synchronize()
    t=time.perf_counter();y=fn()
    if gpu:torch.cuda.synchronize()
    return y,time.perf_counter()-t
def host(x):return x.detach().cpu().numpy()
def sample(d):return d[ts].transpose(1,2,0)
def fold(g):
    z=np.clip(np.arange(nz+2*a)-a,0,nz-1);x=np.clip(np.arange(nx+2*a)-a,0,nx-1)
    return 1000*np.bincount((z[:,None]*nx+x).ravel(),weights=g.ravel(),minlength=nz*nx).reshape(nz,nx)
def report(j):
    (OUT/"checks.json").write_text(json.dumps(j,indent=2));print("R132_REPORT",json.dumps(j),flush=True)
def main():
    rng=np.random.default_rng(132);z,x=np.indices((nz,nx));m=1950+25*np.sin(z/17)*np.cos(x/21);v=np.pad(m,a,mode="edge")
    dv=np.pad(rng.normal(size=(nz,nx))*30,a,mode="edge");w,dw0=wave([.1,-.2]);dw=dw0@np.array([.3,-.1]);r=np.zeros((nt,len(sz),len(rz)));r[ts]=rng.normal(size=(len(ts),len(sz),len(rz)))
    gpu=GPU();V,W,DV,DW,R=map(gpu.to,[v,w,dv,dw,r]);torch.cuda.reset_peak_memory_stats()
    print("R132_DEVICE",torch.cuda.get_device_name(0),torch.__version__,flush=True)
    # Warm-up and timed full forward including saved recurrence sensitivities.
    gpu.forward(V,W,False);torch.cuda.synchronize()
    (dg,sg),tg=timed(lambda:gpu.forward(V,W),True)
    jg,tjg=timed(lambda:gpu.tangent(V,sg,DV,DW),True)
    (gg,gwg),tag=timed(lambda:gpu.adjoint(V,sg,R),True)
    dc=[];jc=[];gc=np.zeros_like(v);gwc=np.zeros(nt);tc=tjc=tac=0.;smax=0.
    for k,shot in enumerate(sz):
        (d,s),t=timed(lambda:cpu_forward(v,w,shot));tc+=t;dc.append(d)
        j,t=timed(lambda:cpu_tangent(v,s,dv,dw,shot));tjc+=t;jc.append(j)
        (g,gw),t=timed(lambda:cpu_adjoint(v,s,r[:,k],shot));tac+=t;gc+=g;gwc+=gw
        smax=max(smax,rel(host(sg[:,k]),s));del s
    dc=np.stack(dc,axis=1);jc=np.stack(jc,axis=1);jg=host(jg);gg=host(gg);gwg=host(gwg)
    lhs=float(np.sum(jg*r));rhs=float(np.sum(gg*dv)+gwg@dw)
    eps=1e-4
    plus=host(gpu.forward(V+eps*DV,W+eps*DW,False)[0]);minus=host(gpu.forward(V-eps*DV,W-eps*DW,False)[0])
    checks=dict(device=torch.cuda.get_device_name(0),torch=torch.__version__,dtype="float64",shape=list(v.shape),shots=len(sz),time_steps=nt,forward_rel=rel(host(dg),dc),sensitivity_rel=smax,tangent_rel=rel(jg,jc),adjoint_velocity_rel=rel(gg,gc),adjoint_wave_rel=rel(gwg,gwc),tangent_fd_rel=rel(jg,(plus-minus)/(2*eps)),adjoint_dot_rel=abs(lhs-rhs)/max(abs(lhs),abs(rhs),1e-30),seconds_cpu=dict(forward=tc,tangent=tjc,adjoint=tac),seconds_gpu=dict(forward=tg,tangent=tjg,adjoint=tag),peak_gpu_bytes=torch.cuda.max_memory_allocated(),diagnostic_not_frozen_observations=True)
    report(checks)
    assert max(checks[k] for k in ("forward_rel","sensitivity_rel","tangent_rel","adjoint_velocity_rel","adjoint_wave_rel","adjoint_dot_rel"))<1e-8
    assert checks["tangent_fd_rel"]<1e-5
    del sg,dg
    # Actual three accepted gradient updates on diagnostic circle data, not formal comparison.
    true=np.where((z*h-145)**2+(x*h-195)**2<=65**2,2400.,2000.)
    obs=host(gpu.forward(gpu.to(np.pad(true,a,mode="edge")),W,False)[0]);obs=sample(obs)
    model=np.full((nz,nx),1950.);history=[]
    def value_and_grad(m,need):
        vv=gpu.to(np.pad(m,a,mode="edge"));dd,ss=gpu.forward(vv,W,need);yy=sample(host(dd));yn=np.linalg.norm(yy);dn=np.linalg.norm(obs);u=yy/yn;target=obs/dn;f=.5*np.sum((u-target)**2)
        if not need:return f,None
        adj=(u-target-u*np.sum(u*(u-target)))/yn;rr=np.zeros((nt,len(sz),len(rz)));rr[ts]=adj.transpose(2,0,1);gr,_=gpu.adjoint(vv,ss,gpu.to(rr));return f,fold(host(gr))/1000
    for k in range(3):
        f,g=value_and_grad(model,True);direction=-g*30/max(np.abs(g).max(),1e-30);ok=False
        for al in (1.,.5,.25,.125,.0625):
            trial=np.clip(model+al*direction,1500,2600);fn,_=value_and_grad(trial,False)
            if fn<f+1e-4*np.sum(g*(trial-model)):
                model=trial;ok=True;history.append(dict(step=k+1,loss_before=float(f),loss_after=float(fn),alpha=al,rmse=float(np.sqrt(np.mean((model-true)**2)))));break
        assert ok
        np.savez_compressed(OUT/"diagnostic_model.npz",model=model,truth=true,initial=np.full_like(model,1950.));(OUT/"history.json").write_text(json.dumps(history,indent=2));print("R132_PILOT",history[-1],flush=True)
    print("R132_GPU_GATE_PASS",flush=True)
if __name__=="__main__":main()
