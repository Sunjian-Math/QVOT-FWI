from r03_joint import *
import pandas as pd

def fit_scaled(pr,p,stages):
    p=p.copy();t=time.perf_counter();total=0; counts=[]
    for k,cap,free,sscale in stages:
        scales=np.r_[np.ones(len(p)-2),[sscale,sscale]]; best=[np.inf,p.copy()];calls=0;scale=None
        def f(x):
            nonlocal calls,scale,total
            if calls>=cap:raise Budget
            px=x*scales;val,g=pr.fun(px,k);calls+=1;total+=1
            if scale is None:scale=max(val,1e-14)
            if val<best[0]:best[:]=[val,px.copy()]
            return val/scale,g*scales/scale
        b=[(1.5,2.6)]*(len(p)-2)+([(-1./sscale,1./sscale)]*2 if free else [(v/sscale,v/sscale) for v in p[-2:]])
        try:minimize(f,p/scales,jac=True,method='L-BFGS-B',bounds=b,options={'maxfun':cap,'maxiter':cap,'ftol':1e-12,'gtol':1e-9})
        except Budget:pass
        p=best[1];counts.append(calls)
    return p,total,time.perf_counter()-t,counts

def stages(kind,cap=8,ss=1):return [(kind,cap,False,1),('n',24-cap,True,ss)]
methods={f'{label}_{cap}_{ss:g}':stages(k,cap,ss) for label,k in [('Q','qc'),('env','env')] for cap,ss in [(8,1),(8,.5),(8,2),(12,1),(4,1)]}
methods['norm_joint']=[('n',24,True,1)]
methods['Q_joint_full']=[('qc',8,False,1),('qc',16,True,1)]

def get_old(i):
    batch=0 if i<3 else 3
    obs=np.load(f'r03_test_{batch}_observations.npz');m=np.load(f'r03_test_{batch}_models.npz');return m[f'truth_{i}'],obs[f'train_{i}'],obs[f'hold_{i}'],[25,25,23,27,24,26][i],[0,0,.002,-.002,.003,-.003][i]

def newmodel(z,x,i):
    rng=np.random.default_rng(290411+i);m=np.full_like(z,2.,dtype=float);m+=rng.uniform(-.045,.045)*(z-15)/15
    for j in range(1+i%3):
        cz=rng.uniform(9,21);cx=rng.uniform(11,29);az=rng.uniform(2.8,5.5);ax=rng.uniform(3.5,7.2);amp=rng.choice([-1,1])*rng.uniform(.18,.40);theta=rng.uniform(-.65,.65);zz=(z-cz)*np.cos(theta)+(x-cx)*np.sin(theta);xx=-(z-cz)*np.sin(theta)+(x-cx)*np.cos(theta);m+=amp*np.exp(-(zz/az)**2-(xx/ax)**2)
    return np.clip(m,1.53,2.55)

def get_new(i):
    z,x=np.mgrid[:NZ,:NX];zz,xx=np.mgrid[:(NZ-1)*2+1,:(NX-1)*2+1]/2; m=newmodel(z,x,i);mf=newmodel(zz,xx,i)
    rng=np.random.default_rng(84291+i);freq=rng.uniform(22.2,27.8);delay=rng.uniform(-.0038,.0038);gain=np.exp(rng.uniform(np.log(.25),np.log(4)));noise=rng.uniform(.01,.035)
    d=vectorized(mf,2,SZ,freq,delay);dh=vectorized(mf,2,HOLD,freq,delay);obs=gain*d+rng.normal(size=d.shape)*noise*gain*np.linalg.norm(d)/np.sqrt(d.size)
    return m,obs,dh,freq,delay

def run4(split,ids,chosen,initials):
    rows=[];models={};obsout={};start=ids[0];out=f'r04_{split}_{start}'
    p=np.r_[np.full(PZ*PX,2.),0.,0.];d=jp(p,need=False)[0];pr=Joint(d)
    for k in ['n','qc','env']:pr.fun(p,k)
    for i in ids:
        m,obs,dh,freq,delay=(get_old if split=='screen' else get_new)(i);models[f'truth_{i}']=m;obsout[f'train_{i}']=obs;obsout[f'hold_{i}']=dh
        for init in initials:
            for name in chosen:
                pp,c,sec,counts=fit_scaled(Joint(obs),np.r_[np.full(PZ*PX,init),0.,0.],methods[name]);rec=mod(pp[:-2]);yh=jp(pp,HOLD,False)[0];rmse=1000*np.sqrt(np.mean((rec[5:25,5:35]-m[5:25,5:35])**2));held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0];row=dict(case=i,init=init,method=name,rmse_ms=rmse,held=held,calls=c,seconds=sec,estimated_freq=25+3*pp[-2],estimated_delay=.004*pp[-1],true_freq=freq,true_delay=delay,stage_calls=';'.join(map(str,counts)));rows.append(row);models[f'{i}_{init}_{name}']=rec;print(row,flush=True)
                pd.DataFrame(rows).to_csv(out+'.csv',index=False)
        np.savez_compressed(out+'_models.npz',**models);np.savez_compressed(out+'_observations.npz',**obsout)
if __name__=='__main__':
    split=os.environ.get('SPLIT','screen');ids=list(map(int,os.environ.get('IDS','0,1').split(',')));chosen=os.environ.get('METHODS',','.join(methods)).split(',');run4(split,ids,chosen,[1.75,2.25] if split=='screen' else [1.7,2.3])
