"""Joint source frequency/delay estimation with one original forward/adjoint per shot.
Velocity and source sensitivity share the same discrete adjoint recurrence.
"""
from r03 import *
from scipy.optimize import minimize
from numba import njit
import time
@njit
def adjjoint(v,s,r,sz):
    nz,nx=v.shape;den=1+SIG*DT;scale=v*v*DT**2/den;b=-(1-SIG*DT)/den;q=np.zeros_like(v);future=np.zeros_like(v);previous=np.zeros_like(v);weighted=np.zeros_like(v);g=np.zeros_like(v);gw=np.zeros(NT)
    for it in range(NT-2,-1,-1):
        for j in range(len(RZ)):q[RZ[j]+A,RX+A]+=r[it+1,j]
        gw[it]=q[sz+A,SX+A]*v[sz+A,SX+A]**2*DT**2
        for z in range(2,nz-2):
            for x in range(2,nx-2):g[z,x]+=q[z,x]*s[it,z,x];weighted[z,x]=scale[z,x]*q[z,x]
        for z in range(2,nz-2):
            for x in range(2,nx-2):previous[z,x]=2*q[z,x]/den[z,x]+lap(weighted,z,x)+b[z,x]*future[z,x]
        future,q,previous=q,previous,future
    return g,gw

def wave(ab):
    freq=25.+3*ab[0];delay=.004*ab[1];tt=np.arange(NT)*DT-.04-delay;tau=np.pi*freq*tt;e=np.exp(-tau*tau);w=(1-2*tau*tau)*e;der=(4*tau**3-6*tau)*e
    return w,np.column_stack((der*np.pi*3*tt,der*(-np.pi*freq*.004)))
def jp(p,shots=SZ,need=True):
    v=np.pad(mod(p[:-2])*1000,A,mode='edge');w,dw=wave(p[-2:]);ds=[];ss=[]
    for z in shots:
        d,s=fwd(v,w,z,need);ds.append(d[T].T);ss.append(s)
    return np.array(ds),v,ss,dw

class Joint(New):
    def fun(self,p,k):
        y,v,ss,dw=jp(p);d=self.d;c=k in ('qc','nc','qp')
        if c:y=smooth(y);d=smooth(d)
        x=y.ravel()
        if k=='qp':
            s,TW=self.setup('qp',d);res=lift(x)[0]-s['rho_d'];eta=applyQ(res,s);eta-=.8*(TW@(TW.T@res));f=.5*float(res@eta);g=jt_eta(x,eta)
        elif k=='qc':
            if k not in self.q:self.q[k]=frozen_setup(d.ravel(),data_shape=d.shape)
            f,g=frozen_objective_grad(x,self.q[k])
        elif k=='env':
            hy=hilbert(y,axis=-1);hd=hilbert(d,axis=-1);aa=np.abs(hy);bb=np.abs(hd);f,g=normalized_l2_objective_grad(aa.ravel(),bb.ravel());g=g.reshape(aa.shape)/np.maximum(aa,1e-30);g=(g*hy.real-hilbert(g*hy.imag,axis=-1).imag).ravel()
        else:f,g=normalized_l2_objective_grad(x,d.ravel())
        g=g.reshape(y.shape)
        if c:g=smooth(g)
        gg=np.zeros_like(v);gw=np.zeros(NT)
        for z,s,a in zip(SZ,ss,g):
            rr=np.zeros((NT,len(RZ)));rr[T]=a.T;g1,g2=adjjoint(v,s,rr,z);gg+=g1;gw+=g2
        gp=1000*gg[A:-A,A:-A][5:25,5:35].reshape(PZ,4,PX,3).sum((1,3)).ravel()
        return f,np.r_[gp,gw@dw]

def fitj(pr,p,stages):
    p=p.copy();t=time.perf_counter();total=0
    for k,cap,free in stages:
        best=[np.inf,p.copy()];calls=0;scale=None
        def f(x):
            nonlocal calls,scale,total
            if calls>=cap:raise Budget
            val,g=pr.fun(x,k);calls+=1;total+=1
            if scale is None:scale=max(val,1e-14)
            if val<best[0]:best[:]=[val,x.copy()]
            return val/scale,g/scale
        b=[(1.5,2.6)]*(len(p)-2)+([(-1.,1.)]*2 if free else [(v,v) for v in p[-2:]])
        try:minimize(f,p,jac=True,method='L-BFGS-B',bounds=b,options={'maxfun':cap,'maxiter':cap,'ftol':1e-12,'gtol':1e-9})
        except Budget:pass
        p=best[1]
    return p,total,time.perf_counter()-t

jmethods={'joint_env':[('env',8,False),('n',16,True)],'joint_Q':[('qc',8,False),('n',16,True)],'joint_Q_all':[('qc',8,True),('n',16,True)],'joint_env_all':[('env',8,True),('n',16,True)]}
def checkj():
    p=np.r_[np.full(PZ*PX,1.89),.1,.15];d=jp(np.r_[np.full(PZ*PX,2.1),-.1,.2],need=False)[0];pr=Joint(d);rng=np.random.default_rng(7);checks={}
    for k in ['qc','env','n','qp']:
        f,g=pr.fun(p,k)
        for axis in ['v','source']:
            h=rng.normal(size=p.size)
            if axis=='v':h[-2:]=0
            else:h[:-2]=0
            h/=np.linalg.norm(h);fd=(pr.fun(p+1e-5*h,k)[0]-pr.fun(p-1e-5*h,k)[0])/2e-5;checks[k+'_'+axis]=float(abs(fd-g@h)/max(abs(fd),abs(g@h),1e-15))
    print(checks,flush=True);json.dump(checks,open('r03_joint_checks.json','w'),indent=2);assert max(checks.values())<1e-4

def runj(split,start,stop,chosen):
    rows=[];models={};oldobs=np.load('r02_observations.npz');oldmod=np.load('r02_models.npz')
    if split=='test':
        oi={};mi={}
        for s in (0,3):oi.update(dict(np.load(f'r03_test_{s}_observations.npz')));mi.update(dict(np.load(f'r03_test_{s}_models.npz')))
    for i in range(start,stop):
        if split=='screen':m=oldmod[f'truth_{i}'];obs=oldobs[f'train_{i}'];dh=oldobs[f'holdout_{i}'];freq=[25,25,23.5,26.5][i];delay=[0,0,.0015,-.0015][i]
        else:m=mi[f'truth_{i}'];obs=oi[f'train_{i}'];dh=oi[f'hold_{i}'];freq=[25,25,23,27,24,26][i];delay=[0,0,.002,-.002,.003,-.003][i]
        for init in [1.75,2.25]:
            for name in chosen:
                pp,c,sec=fitj(Joint(obs),np.r_[np.full(PZ*PX,init),0.,0.],jmethods[name]);rec=mod(pp[:-2]);yh=jp(pp,HOLD,False)[0];rmse=1000*np.sqrt(np.mean((rec[5:25,5:35]-m[5:25,5:35])**2));held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0];row=dict(case=i,init=init,method=name,rmse_ms=rmse,held=held,calls=c,seconds=sec,estimated_freq=25+3*pp[-2],estimated_delay=.004*pp[-1],true_freq=freq,true_delay=delay);rows.append(row);models[f'{i}_{init}_{name}']=rec;print(row,flush=True)
                with open(f'r03_joint_{split}_{start}.csv','w') as o:wr=csv.DictWriter(o,fieldnames=list(row));wr.writeheader();wr.writerows(rows)
        np.savez_compressed(f'r03_joint_{split}_{start}_models.npz',**models)
if __name__=='__main__':
    checkj();split=os.environ.get('SPLIT','screen');runj(split,int(os.environ.get('START','0')),int(os.environ.get('STOP','4' if split=='screen' else '6')),os.environ.get('METHODS',','.join(jmethods)).split(','))
