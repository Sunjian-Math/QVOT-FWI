"""R142: pure Q-vvW2 circle GPU inversion, derived from R137/R138.
No waveform L2 loss, L2 calibration, L2 gradient or L2 curvature.
Truth is used only in reports. All PDE operators are R137 CUDA operators.
"""
import os,sys,time,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import RegularGridInterpolator
from scipy import sparse
from scipy.sparse.linalg import LinearOperator,cg,factorized
from skimage.metrics import structural_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cuda_common as cu
ROOT=cu.ROOT; BASE=cu.BASE; OUT=cu.OUT
sys.argv=[__file__,str(BASE)]
import circle_pilot as c
import param_refined as r
from r08 import smooth
from qvvw2.core import lift,jt_eta,frozen_objective_grad as qgrad
fine=r.fine;n=r.par.N;shape=(r.par.nz,r.par.nx);ref=c.ref
truth=np.load(ROOT/'reference/gn_next3.npz')['truth']
assert truth.shape==shape
assert np.all(c.data['cp']==1.7)
eps=.002
warm_lambda=.04
gn_lambda=.01
t0=time.monotonic()
def save_json(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2))
def C(y):return smooth(y)[...,::2]
def CT(q,sh):
    x=np.zeros(sh);x[...,::2]=q.reshape(x[...,::2].shape)
    return smooth(x)
def qloss(y):
    f,a=qgrad(C(y).ravel(),ref)
    return float(f),CT(a,y.shape)
def tv(m,scale):
    dx=np.zeros_like(m);dz=np.zeros_like(m)
    dx[:,:-1]=scale*np.diff(m,axis=1);dz[:-1]=scale*np.diff(m,axis=0)
    w=np.sqrt(dx*dx+dz*dz+eps*eps)
    a=scale*dx/w/m.size;b=scale*dz/w/m.size
    g=np.zeros_like(m);g[:,:-1]-=a[:,:-1];g[:,1:]+=a[:,:-1]
    g[:-1]-=b[:-1];g[1:]+=b[:-1]
    return float(np.mean(w-eps)),g
def diagnostics(model,p):
    return dict(rmse_m_s=float(1000*np.sqrt(np.mean((model-truth)**2))) if model.shape==shape else None,
                ssim=float(structural_similarity(truth,model,data_range=1.1)) if model.shape==shape else None,
                frequency_hz=float(25+3*p[-2]),delay_ms=float(4*p[-1]))
def warm(name,p,limit):
    cu.PHASE=name;start=time.monotonic();hist=[];fscale=None
    isfine=name=='fine';grid=fine if isfine else c.g
    def fun(x):
        nonlocal fscale
        pp=r.exp(x) if isfine else x
        y,v,s,dw=grid.predict(pp,need=True);q,a=qloss(y)
        grad=grid.grad(pp,v,s,dw,a)
        if isfine:
            grad=r.pull(grad);m=x[:-2].reshape(shape);val,g=tv(m,2.)
            gg=g.ravel()
        else:
            m=grid.expand(x);val,g=tv(m,1.)
            gg=np.bincount(grid.block.ravel(),weights=g.ravel(),minlength=50) if len(x)==52 else g.ravel()
        f=q+warm_lambda*val;grad+=warm_lambda*np.r_[gg,0.,0.]
        if fscale is None:fscale=max(f,1e-14)
        hist.append(dict(evaluation=len(hist)+1,objective=f,q=q,tv=val))
        return f/fscale,grad/fscale
    lo=[(1.5,2.6)]*(len(p)-2)+([(0.,0.)]*2 if name=='coarse' else [(-1.,1.)]*2)
    accepted=0
    def cb(x):
        nonlocal accepted
        accepted+=1
        if accepted%10==0:
            np.savez_compressed(OUT/(name+'_checkpoint.npz'),p=x)
            print('WARM',name,accepted,hist[-1],flush=True)
    res=minimize(fun,p,jac=True,method='L-BFGS-B',bounds=lo,callback=cb,
                 options=dict(maxfun=limit,maxiter=limit,ftol=1e-10,gtol=1e-7,maxls=30))
    p=res.x.copy();m=p[:-2].reshape(shape) if isfine else grid.expand(p)
    np.savez_compressed(OUT/(name+'.npz'),p=p,model=m)
    pd.DataFrame(hist).to_csv(OUT/(name+'_history.csv'),index=False)
    rec=dict(stage=name,success=bool(res.success),message=str(res.message),accepted_updates=accepted,
             evaluations=len(hist),seconds=time.monotonic()-start,**diagnostics(m,p))
    save_json(name+'.json',rec);print('WARM_COMPLETE',rec,flush=True)
    return p,rec
ids=np.arange(n).reshape(shape)
ii=np.r_[ids[:,:-1].ravel(),ids[:-1].ravel()]
jj=np.r_[ids[:,1:].ravel(),ids[1:].ravel()]
nn=len(ii)
D=sparse.coo_matrix((np.r_[-2*np.ones(nn),2*np.ones(nn)],
    (np.r_[np.arange(nn),np.arange(nn)],np.r_[ii,jj])),shape=(nn,n)).tocsr()
def reg(p):
    dp=D@p[:n];w=np.sqrt(np.bincount(ii,weights=dp**2,minlength=n)+eps**2)
    k=gn_lambda/(n*w[ii])
    H=sparse.block_diag((D.T@sparse.diags(k)@D,sparse.csr_matrix((2,2))),format='csr')
    return gn_lambda*float(np.mean(w-eps)),np.r_[D.T@(k*dp),0.,0.],H
def obj(p,need=False):
    y,v,s,dw=fine.predict(r.exp(p),need=need)
    q,a=qloss(y);rv,rg,R=reg(p)
    if not need:return q+rv
    return q+rv,r.pull(fine.grad(r.exp(p),v,s,dw,a))+rg,(y,v,s,dw,R)
def jvp(h,v,s,dw):
    gpu=cu.activate(fine,s.shots);hh=r.exp(h)
    hv=np.pad(hh[:-2].reshape(fine.nz,fine.nx)*1000,fine.a,mode='edge')
    hw=dw@hh[-2:];cu.record('tangent',fine,s.shots)
    return cu.gate.sample(cu.gate.host(gpu.tangent(s.V,s.device_S,gpu.to(hv),gpu.to(hw))))
def jt(p,v,s,dw,a):return r.pull(fine.grad(r.exp(p),v,s,dw,a))
def lj(z,h):
    rho,(a,Z,s2,w)=lift(z);da=(z*h+.15**2*np.mean(z*h))/a
    return np.r_[da+h,da-h]/(2*Z)-rho*da.sum()/Z
def qm(z,h):
    b=lj(z,h);b-=b.mean()
    eta=np.r_[ref['solver'](b[:-1]),0.];eta-=eta.mean()
    return jt_eta(z,eta)
def gn(p):
    cu.PHASE='gn';records=[];start=time.monotonic();p=p.copy()
    lo=np.r_[np.full(n,1.5),-1.,-1.];hi=np.r_[np.full(n,2.6),1.,1.]
    first_pg=None;stop='safety_outer_limit';rtol=.03
    for it in range(60):
        f,g,cache=obj(p,True);y,v,s,dw,R=cache;z=C(y).ravel();count=0
        def H(h):
            nonlocal count
            count+=1
            return jt(p,v,s,dw,CT(qm(z,C(jvp(h,v,s,dw)).ravel()),y.shape))+R@h
        if it==0:
            cu.PHASE='audit'
            rng=np.random.default_rng(137);h=rng.normal(size=p.size);h/=np.linalg.norm(h)
            k=rng.normal(size=p.size);k/=np.linalg.norm(k);u=rng.normal(size=y.shape);e=1e-5
            j=jvp(h,v,s,dw)
            fd=(fine.predict(r.exp(p+e*h))[0]-fine.predict(r.exp(p-e*h))[0])/(2*e)
            hh=C(j).ravel();lfd=(lift(z+e*hh)[0]-lift(z-e*hh)[0])/(2*e)
            a=h@H(k);b=k@H(h);ad=float(h@jt(p,v,s,dw,u));jd=float(np.sum(j*u))
            checks=dict(tangent=float(np.linalg.norm(j-fd)/max(np.linalg.norm(fd),1e-30)),
                 adjoint=float(abs(jd-ad)/max(abs(jd),abs(ad),1e-15)),
                 lift=float(np.linalg.norm(lj(z,hh)-lfd)/max(np.linalg.norm(lfd),1e-30)),
                 symmetry=float(abs(a-b)/max(abs(a),abs(b),1e-15)),
                 objective=float(abs((obj(p+e*h)-obj(p-e*h))/(2*e)-g@h)/max(abs(g@h),1e-15)),
                 quadratic=float(h@H(h)))
            save_json('derivative_checks.json',checks);print('Q_ONLY_CHECKS',checks,flush=True)
            assert max(checks[x] for x in ('tangent','adjoint','lift','symmetry','objective'))<2e-4 and checks['quadratic']>0
            cu.PHASE='gn';count=0
        active=((p<=lo+1e-10)&(g>0))|((p>=hi-1e-10)&(g<0))
        free=(~active).astype(float);pg=free*g
        pg_norm=float(np.linalg.norm(pg,np.inf))
        if first_pg is None:first_pg=max(pg_norm,1e-30)
        if pg_norm/first_pg<=1e-5:stop='projected_gradient_tolerance';break
        h=-pg/max(np.linalg.norm(pg),1e-30);curv=max(float(h@H(h)),1e-12)
        ill=np.zeros_like(v)
        for si in s:ill+=np.einsum('tij,tij->ij',si,si)
        illum=r.pull(np.r_[np.bincount(fine.fold,weights=ill.ravel(),minlength=fine.N),0.,0.])[:n]
        illum=np.clip(illum/max(np.median(illum),1e-30),.2,5.)
        accepted=False;trials=[];attempts=[]
        # Retry with increased damping if the linear system or line search fails.
        for damp_mult in (.005,.05,.5):
            damp=damp_mult*curv;dd=np.r_[np.full(n,damp),np.full(2,.01*damp)]
            diag=np.r_[.02*curv*illum,np.full(2,.02*curv)]
            P=factorized((R+sparse.diags(diag+dd)).tocsc())
            A=LinearOperator((p.size,p.size),matvec=lambda x:free*(H(free*x)+dd*free*x)+(1-free)*x,dtype=float)
            M=LinearOperator(A.shape,matvec=lambda x:free*P(free*x)+(1-free)*x,dtype=float)
            delta,info=cg(A,-pg,M=M,rtol=rtol,atol=0,maxiter=100)
            rel=float(np.linalg.norm(A@delta+pg)/max(np.linalg.norm(pg),1e-30))
            attempts.append(dict(damping=damp,pcg_info=int(info),true_relative_residual=rel))
            if not np.isfinite(rel) or rel>rtol*1.0001:continue
            delta*=min(1.,.15/max(np.max(np.abs(delta[:n])),1e-30),.2/max(np.max(np.abs(delta[-2:])),1e-30))
            for alpha in (1.,.5,.25,.125,.0625,.03125,.015625,.0078125):
                pp=np.clip(p+alpha*delta,lo,hi);slope=float(g@(pp-p))
                if slope>=0:continue
                fv=float(obj(pp));trials.append(fv)
                if fv<=f+1e-4*slope:
                    accepted=True;break
            if accepted:break
        rec=dict(step=it+1,objective=float(f),accepted=accepted,projected_grad_inf=pg_norm,
                 attempts=attempts,matvecs=count,trials=trials,seconds=time.monotonic()-start)
        if accepted:
            rec.update(new_objective=fv,alpha=alpha,relative_decrease=(f-fv)/max(abs(f),1e-30),
                       scaled_step_inf=float(np.max(np.abs((pp-p)/(hi-lo)))))
            p=pp
            np.savez_compressed(OUT/'qonly_gn.npz',p=p,model=p[:n].reshape(shape),truth=truth)
            rec.update(diagnostics(p[:n].reshape(shape),p))
        records.append(rec);save_json('gn_history.json',records);print('Q_ONLY_GN',rec,flush=True)
        if not accepted:stop='linear_solver_or_line_search_failed';break
        if rec['relative_decrease']<=1e-8 and rec['scaled_step_inf']<=1e-5:
            stop='objective_and_step_tolerance';break
    return p,records,stop
def main():
    save_json('qonly_protocol.json',dict(data_term='unmodified frozen Q-vvW2 only',l2_used=False,
         initial_velocity_m_s=1700,initial_source=[0,0],warmup=[],multiscale=False,gn_tv=gn_lambda,
         tv_epsilon=eps,gn_safety_cap=60,pcg_rtol=.03,pcg_safety_cap=100,
         truth_usage='reporting only',status='R143 single-grid development candidate',
         decision='No warmup, no interpolation or grid continuation; identical R142 final-grid GN objective and solver'))
    p=np.r_[np.full(n,1.7),0.,0.]
    np.savez_compressed(OUT/'uniform_start.npz',model=np.full(shape,1.7),truth=truth)
    initial=diagnostics(p[:n].reshape(shape),p)
    print('R143_UNIFORM_INITIAL',initial,flush=True)
    p,history,stop=gn(p);model=p[:n].reshape(shape)
    np.savez_compressed(OUT/'final.npz',p=p,model=model,truth=truth)
    report=dict(method='QW2-FWI',data_term='Q-vvW2 only',multiscale=False,stop_reason=stop,
        accepted_gn_updates=sum(x['accepted'] for x in history),warmup=[],initial=initial,
        total_seconds=time.monotonic()-t0,**diagnostics(model,p))
    save_json('summary.json',report)
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix'})
    fig,axs=plt.subplots(1,4,figsize=(15,3.7),layout='constrained')
    for ax,m,title in zip(axs[:3],[truth,np.full(shape,1.7),model],['True Model','Initial Model',r'QW$_2$-FWI']):
        im=ax.imshow(m*1000,cmap='turbo',vmin=1500,vmax=2600,extent=[0,390,290,0],interpolation='nearest')
        ax.set_title(title);ax.set_xlabel('x (m)');ax.set_ylabel('z (m)')
    fig.colorbar(im,ax=axs[:3].tolist(),label='Velocity (m/s)')
    err=(model-truth)*1000
    lim=max(400.,float(np.max(np.abs(err))))
    eim=axs[3].imshow(err,cmap='RdBu_r',vmin=-lim,vmax=lim,extent=[0,390,290,0],interpolation='nearest')
    axs[3].set(title='Error',xlabel='x (m)',ylabel='z (m)')
    fig.colorbar(eim,ax=axs[3],label='Error (m/s)')
    fig.savefig(OUT/'Circle_single_grid.png',dpi=400);plt.close(fig)
    print('R143_SINGLE_GRID_COMPLETE',report,flush=True)
if __name__=='__main__':main()
