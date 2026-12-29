'''Adapted from huxs890/Seismic-Wave-Modeling-and-Imaging/FWI_demo (MIT).
Serial Numba numerical recurrence and adjoint; not a byte-exact source reproduction.'''
import numpy as np,time,csv,json
from numba import njit
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from qvvw2.core import frozen_setup,frozen_objective_grad,normalized_l2_objective_grad,l2_objective_grad
NZ,NX=30,40; A=10; H=10.; DT=.0015; NT=210; SZ=[5,14,24]; HOLD=[9,20]; SX=3; RZ=np.linspace(3,26,10).astype(np.int64); RX=36; T=np.arange(12,NT,3)
C=np.array([4/3,-1/12]); tau=np.pi*25*(np.arange(NT)*DT-.04); W=(1-2*tau*tau)*np.exp(-tau*tau)
z,x=np.mgrid[:NZ+2*A,:NX+2*A]; damping=-3*2600*np.log(1e-6)/(2*A*H); SIG=damping*((np.maximum(0,np.maximum(A-x,x-(NX+A-1)))/A)**2+(np.maximum(0,np.maximum(A-z,z-(NZ+A-1)))/A)**2)
@njit(fastmath=True)
def lap(u,z,x):
    t=0.
    for k in range(2):
        m=k+1;t+=C[k]*(u[z,x+m]+u[z,x-m]+u[z+m,x]+u[z-m,x]-4*u[z,x])/H**2
    return t
@njit(fastmath=True)
def fwd(v,w,sz,need):
    nz,nx=v.shape;prev=np.zeros_like(v);cur=np.zeros_like(v);nxt=np.zeros_like(v);s=np.zeros((NT-1 if need else 0,nz,nx));d=np.zeros((NT,len(RZ)))
    for it in range(NT-1):
        nxt[:,:]=0.
        for z in range(2,nz-2):
            for x in range(2,nx-2):
                L=lap(cur,z,x);den=1+SIG[z,x]*DT
                nxt[z,x]=(2*cur[z,x]-(1-SIG[z,x]*DT)*prev[z,x]+v[z,x]**2*DT**2*L)/den
                if need:s[it,z,x]=2*v[z,x]*DT**2*L/den
        z=sz+A;x=SX+A;nxt[z,x]+=v[z,x]**2*DT**2*w[it]
        if need:s[it,z,x]+=2*v[z,x]*DT**2*w[it]
        for j in range(len(RZ)):d[it+1,j]=nxt[RZ[j]+A,RX+A]
        prev,cur,nxt=cur,nxt,prev
    return d,s
@njit
def adj(v,s,r):
    nz,nx=v.shape;den=1+SIG*DT;scale=v*v*DT**2/den;b=-(1-SIG*DT)/den;q=np.zeros_like(v);future=np.zeros_like(v);previous=np.zeros_like(v);weighted=np.zeros_like(v);g=np.zeros_like(v)
    for it in range(NT-2,-1,-1):
        for j in range(len(RZ)):q[RZ[j]+A,RX+A]+=r[it+1,j]
        for z in range(2,nz-2):
            for x in range(2,nx-2):g[z,x]+=q[z,x]*s[it,z,x];weighted[z,x]=scale[z,x]*q[z,x]
        for z in range(2,nz-2):
            for x in range(2,nx-2):previous[z,x]=2*q[z,x]/den[z,x]+lap(weighted,z,x)+b[z,x]*future[z,x]
        future,q,previous=q,previous,future
    return g
PZ,PX=4,5

def model(p):
    m=np.full((NZ,NX),2.);m[5:25,5:35]=np.repeat(np.repeat(p.reshape(PZ,PX),5,0),6,1);return m

def predict(p,shots=SZ,need=False):
    v=np.pad(model(p)*1000,A,mode='edge');ds=[];ss=[]
    for z in shots:
        d,s=fwd(v,W,z,need);ds.append(d[T].T);ss.append(s)
    return np.array(ds),v,ss

def gradient(v,ss,gs):
    g=np.zeros((NZ,NX))
    for s,y in zip(ss,gs):
        r=np.zeros((NT,len(RZ)));r[T]=y.T;g+=adj(v,s,r)[A:-A,A:-A]
    return 1000*g[5:25,5:35].reshape(PZ,5,PX,6).sum((1,3)).ravel()

def smooth(y):return gaussian_filter1d(y,1.5,axis=-1,mode='reflect')
class Problem:
    def __init__(self,d):self.d=d;self.q={}
    def fun(self,p,k):
        y,v,ss=predict(p,need=True);d=self.d;c=k.endswith('c')
        if c:y=smooth(y);d=smooth(d)
        if k.startswith('q'):
            if k not in self.q:self.q[k]=frozen_setup(d.ravel(),data_shape=d.shape)
            f,g=frozen_objective_grad(y.ravel(),self.q[k])
        elif k=='l2':f,g=l2_objective_grad(y.ravel(),d.ravel())
        elif k=='profile':
            yy=y.ravel();dd=d.ravel();a=max(0.,yy@dd/(yy@yy));r=a*yy-dd;f=.5*(r@r)/(dd@dd);g=a*r/(dd@dd)
        else:f,g=normalized_l2_objective_grad(y.ravel(),d.ravel())
        g=g.reshape(y.shape)
        if c:g=smooth(g)
        return f,gradient(v,ss,g)
class Budget(Exception):pass

def fit(pr,p,stages):
    p=p.copy();t=time.perf_counter();total=0
    for k,cap in stages:
        best=[np.inf,p.copy()];calls=0;scale=None
        def f(x):
            nonlocal calls,scale,total
            if calls>=cap:raise Budget
            val,g=pr.fun(x,k);calls+=1;total+=1
            if scale is None:scale=max(val,1e-14)
            if val<best[0]:best[:]=[val,x.copy()]
            return val/scale,g/scale
        try:minimize(f,p,jac=True,method='L-BFGS-B',bounds=[(1.5,2.6)]*len(p),options={'maxfun':cap,'maxiter':cap,'ftol':1e-12,'gtol':1e-9})
        except Budget:pass
        p=best[1]
    return p,total,time.perf_counter()-t
if __name__=='__main__':
    rng=np.random.default_rng(835);z,x=np.mgrid[:PZ,:PX];truths=[(2.+.42*((z-1.4)**2+(x-2.)**2<2.5)).ravel(),(2.-.35*((z-2.)**2+(x-2.7)**2<2.4)).ravel()]
    d=predict(truths[0])[0];pr=Problem(d*2.4);p=np.full(PZ*PX,1.85);h=rng.normal(size=p.shape);h/=np.linalg.norm(h);checks={}
    for k in ['l2','n','q','qc','profile']:
        f,g=pr.fun(p,k);fd=(pr.fun(p+1e-5*h,k)[0]-pr.fun(p-1e-5*h,k)[0])/2e-5;checks[k]=float(abs(fd-g@h)/max(abs(fd),abs(g@h),1e-12))
    v=np.pad(model(truths[0])*1000,A,mode='edge');d1,_=fwd(v,W,SZ[0],False);d2,_=fwd(v,2.4*W,SZ[0],False);checks['gain_forward_rel']=float(np.linalg.norm(d2-2.4*d1)/np.linalg.norm(d2));checks['q_gain_invariance']=float(abs(pr.fun(p,'q')[0]-Problem(7*pr.d).fun(p,'q')[0])/max(abs(pr.fun(p,'q')[0]),1e-15));print(checks,flush=True);open('checks.json','w').write(json.dumps(checks,indent=2));assert max(checks.values())<1e-4
    methods={'L2':[('l2',18)],'normalized_L2':[('n',18)],'profiled_gain_L2':[('profile',18)],'Q':[('q',18)],'multiscale_L2':[('nc',6),('n',12)],'Q_then_L2':[('qc',6),('n',12)]};rows=[];models={}
    for i,tr in enumerate(truths):
        d=predict(tr)[0];dh=predict(tr,HOLD)[0];gain=[2.4,.45][i];obs=gain*d+rng.normal(size=d.shape)*(.005*gain*np.linalg.norm(d)/np.sqrt(d.size))
        for init in [1.75,2.25]:
            for name,st in methods.items():
                p,c,sec=fit(Problem(obs),np.full_like(tr,init),st);yh=predict(p,HOLD)[0];err=np.sqrt(np.mean((p-tr)**2))*1000;held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0];row=dict(case=i,init=init,gain=gain,method=name,rmse_ms=err,held=held,calls=c,seconds=sec);rows.append(row);models[f'{i}_{init}_{name}']=p;print(row,flush=True)
                with open('results.csv','w') as f:wr=csv.DictWriter(f,fieldnames=list(row));wr.writeheader();wr.writerows(rows)
    np.savez_compressed('models.npz',truths=np.array(truths),**models)
