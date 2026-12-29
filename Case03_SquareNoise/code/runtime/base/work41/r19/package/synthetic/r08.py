"""Nested-grid feasibility and matched-budget tests; original crop, no field data.
Physical domain 290 x 390 m; f=1,2,4: 30x40,59x79,117x157.
Native 20m model interpolation; acquisition fixed in physical coordinates.
"""
import os,time,json
import numpy as np
import pandas as pd
from numba import njit
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize,linear_sum_assignment
from r04_fast import fast_setup
from qvvw2.core import frozen_objective_grad, normalized_l2_objective_grad
from r06 import gsot
from r07 import StopStage

@njit(inline='always')
def lap(u,z,x,ih2):
    return ((4/3)*(u[z-1,x]+u[z+1,x]+u[z,x-1]+u[z,x+1]-4*u[z,x])-(1/12)*(u[z-2,x]+u[z+2,x]+u[z,x-2]+u[z,x+2]-4*u[z,x]))*ih2
@njit(fastmath=True,cache=True)
def forward(v,w,sz,sx,rz,rx,dt,h,sig,fac,need):
    nz,nx=v.shape;nt=len(w);prev=np.zeros_like(v);cur=np.zeros_like(v);nxt=np.zeros_like(v);s=np.zeros((nt-1 if need else 0,nz,nx));d=np.zeros((nt,len(rz)));den=1+sig*dt;b=1-sig*dt;scale=v*v*dt*dt;ih2=1/(h*h)
    for it in range(nt-1):
        for z in range(2,nz-2):
            for x in range(2,nx-2):
                L=lap(cur,z,x,ih2);nxt[z,x]=(2*cur[z,x]-b[z,x]*prev[z,x]+scale[z,x]*L)/den[z,x]
                if need:s[it,z,x]=2*v[z,x]*dt*dt*L/den[z,x]
        nxt[sz,sx]+=scale[sz,sx]*w[it]*fac*fac
        if need:s[it,sz,sx]+=2*v[sz,sx]*dt*dt*w[it]*fac*fac
        for j in range(len(rz)):d[it+1,j]=nxt[rz[j],rx]
        prev,cur,nxt=cur,nxt,prev
    return d,s
@njit(fastmath=True,cache=True)
def adjoint(v,s,r,sz,sx,rz,rx,dt,h,sig,fac):
    nz,nx=v.shape;nt=len(r);den=1+sig*dt;scale=v*v*dt*dt/den;b=-(1-sig*dt)/den;q=np.zeros_like(v);future=np.zeros_like(v);previous=np.zeros_like(v);weighted=np.zeros_like(v);g=np.zeros_like(v);gw=np.zeros(nt);ih2=1/(h*h)
    for it in range(nt-2,-1,-1):
        for j in range(len(rz)):q[rz[j],rx]+=r[it+1,j]
        gw[it]=q[sz,sx]*v[sz,sx]**2*dt**2*fac**2
        for z in range(2,nz-2):
            for x in range(2,nx-2):g[z,x]+=q[z,x]*s[it,z,x];weighted[z,x]=scale[z,x]*q[z,x]
        for z in range(2,nz-2):
            for x in range(2,nx-2):previous[z,x]=2*q[z,x]/den[z,x]+lap(weighted,z,x,ih2)+b[z,x]*future[z,x]
        future,q,previous=q,previous,future
    return g,gw
class Grid:
    def __init__(self,fac,shots=(5,14,24),receivers=None):
        self.fac=fac;self.nz=29*fac+1;self.nx=39*fac+1;self.N=self.nz*self.nx;self.a=10*fac;self.h=10/fac;self.dt=.0015/fac;self.nt=209*fac+1;self.ts=np.arange(12,210,3)*fac;self.shots=shots
        self.rz=(np.linspace(3,26,10).astype(int) if receivers is None else np.array(receivers))*fac+self.a;self.sx=3*fac+self.a;self.rx=36*fac+self.a
        z,x=np.indices((self.nz+2*self.a,self.nx+2*self.a));a=self.a
        self.sig=(-3*2600*np.log(1e-6)/200)*((np.maximum(0,np.maximum(a-x,x-(self.nx+a-1)))/a)**2+(np.maximum(0,np.maximum(a-z,z-(self.nz+a-1)))/a)**2)
        self.block=(np.arange(self.nz)*5//self.nz)[:,None]*10+(np.arange(self.nx)*10//self.nx)[None,:]
        self.fold=(np.clip(np.arange(self.nz+2*a)-a,0,self.nz-1)[:,None]*self.nx+np.clip(np.arange(self.nx+2*a)-a,0,self.nx-1)[None,:]).ravel()
    def wave(self,ab):
        f=25+3*ab[0];tau0=.004*ab[1];tt=np.arange(self.nt)*self.dt-.04-tau0;t=np.pi*f*tt;e=np.exp(-t*t);w=(1-2*t*t)*e;der=(4*t**3-6*t)*e
        return w,np.column_stack((der*np.pi*3*tt,der*(-np.pi*f*.004)))
    def expand(self,p):return p[:-2][self.block] if len(p)==52 else p[:-2].reshape(self.nz,self.nx)
    def predict(self,p,shots=None,need=False):
        m=self.expand(p);v=np.pad(m*1000,self.a,mode='edge');w,dw=self.wave(p[-2:]);ds=[];ss=[]
        for z in self.shots if shots is None else shots:
            d,s=forward(v,w,z*self.fac+self.a,self.sx,self.rz,self.rx,self.dt,self.h,self.sig,self.fac,need);ds.append(d[self.ts].T);ss.append(s)
        return np.array(ds),v,ss,dw
    def grad(self,p,v,ss,dw,g):
        gg=np.zeros_like(v);gw=np.zeros(self.nt)
        for z,s,a in zip(self.shots,ss,g):
            r=np.zeros((self.nt,len(self.rz)));r[self.ts]=a.T;g1,g2=adjoint(v,s,r,z*self.fac+self.a,self.sx,self.rz,self.rx,self.dt,self.h,self.sig,self.fac);gg+=g1;gw+=g2
        fold=1000*np.bincount(self.fold,weights=gg.ravel(),minlength=self.N)
        if len(p)==52:fold=np.bincount(self.block.ravel(),weights=fold,minlength=50)
        return np.r_[fold,gw@dw]

def smooth(x):return gaussian_filter1d(x,1.5,axis=-1,mode='reflect')
class Problem:
    def __init__(self,grid,d):self.grid=grid;self.d=d;self.dc=smooth(d)[...,::2];self.q=None
    def fun(self,p,k):
        y,v,ss,dw=self.grid.predict(p,need=True);d=self.d;self.chord=normalized_l2_objective_grad(y.ravel(),d.ravel())[0]
        if k in ('q','gs25','nc'):
            yc=smooth(y)[...,::2];dc=self.dc
            if k=='q':
                if self.q is None:self.q=fast_setup(dc.ravel(),dc.shape)
                f,g=frozen_objective_grad(yc.ravel(),self.q)
            elif k=='gs25':f,g=gsot(yc,dc,.025)
            else:f,g=normalized_l2_objective_grad(yc.ravel(),dc.ravel())
            a=np.zeros_like(y);a[...,::2]=g.reshape(yc.shape);g=smooth(a)
        elif k=='env':
            hy=hilbert(y,axis=-1);hd=hilbert(d,axis=-1);aa=np.abs(hy);bb=np.abs(hd);f,g=normalized_l2_objective_grad(aa.ravel(),bb.ravel());g=g.reshape(y.shape)/np.maximum(aa,1e-30);g=g*hy.real-hilbert(g*hy.imag,axis=-1).imag
        else:f,g=normalized_l2_objective_grad(y.ravel(),d.ravel());g=g.reshape(y.shape)
        return f,self.grid.grad(p,v,ss,dw,g)

def fit(grid,d,init,k,budget=24):
    pr=Problem(grid,d);start=time.perf_counter();history=[];total=0
    def stage(p,k,cap,free,gate=None):
        nonlocal total
        calls=0;best=[np.inf,p.copy()];scale=None
        def fun(x):
            nonlocal calls,total,scale
            if calls>=cap:raise StopStage
            f,g=pr.fun(x,k);calls+=1;total+=1
            if scale is None:scale=max(f,1e-14)
            better=f<best[0]
            if better:best[:]=[f,x.copy()]
            history.append(dict(call=total,stage=k,stage_call=calls,dim=len(x)-2,obj=float(f),chord=float(pr.chord),best=bool(better)))
            if gate is not None and calls>=2 and better and pr.chord<=gate:raise StopStage
            return f/scale,g/scale
        bounds=[(1.5,2.6)]*(len(p)-2)+([(-1.,1.)]*2 if free else [(0.,0.)]*2)
        try:minimize(fun,p,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxfun':cap,'maxiter':cap,'ftol':1e-12,'gtol':1e-9})
        except StopStage:pass
        return best[1],calls
    if k!='n':
        p,n0=stage(np.r_[np.full(50,init),0.,0.],k,8,False,.12);p=np.r_[grid.expand(p).ravel(),p[-2:]]
    else:p=np.r_[np.full(grid.N,init),0.,0.];n0=0
    p,_=stage(p,'n',budget-n0,True)
    return p,total,time.perf_counter()-start,n0,history

def truth(grid,crop):
    interp=RegularGridInterpolator((np.arange(16)*20,np.arange(21)*20),crop/1000);z,x=np.indices((grid.nz,grid.nx))*grid.h
    return interp(np.stack([z,x],-1))
def scaled_diff(a,b):
    a,b=a.ravel(),b.ravel();return float(np.linalg.norm(a*(a@b)/(a@a)-b)/np.linalg.norm(b))

def setup(case):
    crop=np.load('marmousi_crop_20m.npy' if case==0 else f'r08_crop_{case}.npy');shots=(5,14,24);hold=(9,20);freq,delay,gain,noise=[(24,.001,2.4,.02),(26,-.002,.45,.025),(23.5,.0025,3.2,.03)][case];ab=np.array([(freq-25)/3,delay/.004]);rng=np.random.default_rng(671240+case)
    fine=Grid(int(os.getenv("TRUTH_FAC","4")),shots);m=truth(fine,crop);p=np.r_[m.ravel(),ab];d=fine.predict(p)[0];dh=fine.predict(p,hold)[0];obs=gain*d+rng.normal(size=d.shape)*noise*gain*np.linalg.norm(d)/np.sqrt(d.size)
    return crop,obs,dh,d,ab,hold

def check():
    from r06 import predict6,FULL
    a=Grid(1);rng=np.random.default_rng(201);p=np.r_[rng.uniform(1.85,2.15,a.N),.1,-.2];x=a.predict(p)[0];y=predict6(p,FULL,need=False)[0];c={'old_forward_relative':float(np.linalg.norm(x-y)/np.linalg.norm(y))}
    g=Grid(2);p=np.r_[np.full(g.N,1.95),.1,-.1];d=g.predict(np.r_[np.full(g.N,2.05),-.1,.2])[0];pr=Problem(g,d)
    for k in ['n','env','q','gs25','nc']:
        f,v=pr.fun(p,k);h=rng.normal(size=p.size);h/=np.linalg.norm(h);e=1e-5;fd=(pr.fun(p+e*h,k)[0]-pr.fun(p-e*h,k)[0])/(2*e);c[k+'_fd']=float(abs(fd-v@h)/max(abs(fd),abs(v@h),1e-14))
    f,v=pr.fun(p,'q');f2,v2=Problem(g,3.1*d).fun(p,'q');c['gain_value']=float(abs(f-f2)/abs(f));c['gain_gradient']=float(np.linalg.norm(v-v2)/np.linalg.norm(v));json.dump(c,open('r08_checks.json','w'),indent=2);print(c,flush=True);assert max(c.values())<1e-4

def main(case,fac,init,methods):
    crop,d,dh,clean,ab,hold=setup(case);g=Grid(fac);m=truth(g,crop);pred=g.predict(np.r_[m.ravel(),ab])[0];diff=scaled_diff(pred,clean);out=f'r08_c{case}_f{fac}_i{round(init*100)}';rows=[];hist=[];models={'truth':m,'observed':d,'holdout':dh,'truth_data':clean};
    if os.getenv('RESUME')=='1' and os.path.exists(out+'.csv'):
        rows=pd.read_csv(out+'.csv').to_dict('records');hist=pd.read_csv(out+'_history.csv').to_dict('records');models=dict(np.load(out+'_models.npz'));methods=[k for k in methods if k not in {r['method'] for r in rows}]
    for k in methods:
        p,c,sec,n0,hh=fit(g,d,init,k);rec=g.expand(p);yh=g.predict(p,hold)[0];row=dict(case=case,fac=fac,nparams=g.N,init=init,method=k,rmse_ms=float(1000*np.sqrt(np.mean((rec-m)**2))),initial_rmse_ms=float(1000*np.sqrt(np.mean((init-m)**2))),held=float(normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0]),seconds=sec,calls=c,coarse_calls=n0,truth_grid_diff=diff,estimated_freq=25+3*p[-2],estimated_delay=.004*p[-1]);rows.append(row);hist.extend(dict(method=k,**h) for h in hh);models[k]=rec;print(row,flush=True);pd.DataFrame(rows).to_csv(out+'.csv',index=False);pd.DataFrame(hist).to_csv(out+'_history.csv',index=False);np.savez_compressed(out+'_models.npz',**models)
if __name__=='__main__':
    if os.getenv('CHECK')=='1':check()
    else:main(int(os.getenv('CASE','0')),int(os.getenv('FAC','2')),float(os.getenv('INIT','1.7')),os.getenv('METHODS','q,env,gs25').split(','))
