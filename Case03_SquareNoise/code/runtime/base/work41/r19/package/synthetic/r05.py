"""R05: matched spatial prolongation and bounded alignment-triggered continuation.
Original Q core unchanged; no additional forward solve for gate.
"""
from r04_fast import *
from r04 import get_new
from scipy.optimize import minimize
import pandas as pd
ROI=(slice(5,25),slice(5,35))
class StopStage(Exception):pass

def expand(p,shape):
    nz,nx=shape;m=np.full((NZ,NX),2.);m[ROI]=np.repeat(np.repeat(p[:-2].reshape(shape),20//nz,0),30//nx,1);return m

def prolong(p,shape,target):
    a=np.repeat(np.repeat(p[:-2].reshape(shape),target[0]//shape[0],0),target[1]//shape[1],1)
    return np.r_[a.ravel(),p[-2:]]

def predict5(p,shape,shots=SZ,need=True):
    v=np.pad(expand(p,shape)*1000,A,mode='edge');w,dw=wave(p[-2:]);ds=[];ss=[]
    for z in shots:
        d,s=fwd(v,w,z,need);ds.append(d[T].T);ss.append(s)
    return np.asarray(ds),v,ss,dw

class P5:
    def __init__(self,d,shots=SZ,rec=None):self.d=d;self.dc=smooth(d)[...,::2];self.q=None;self.shots=shots;self.rec=np.arange(len(RZ)) if rec is None else np.asarray(rec,dtype=int)
    def fun(self,p,shape,k):
        y,v,ss,dw=predict5(p,shape,self.shots);y=y[:,self.rec,:];self.chord=normalized_l2_objective_grad(y.ravel(),self.d.ravel())[0]
        if k in ('q','lift','nc'):
            yc=smooth(y)[...,::2];x=yc.ravel();d=self.dc.ravel()
            if k=='q':
                if self.q is None:self.q=fast_setup(d,self.dc.shape)
                f,g=frozen_objective_grad(x,self.q)
            elif k=='lift':
                res=lift(x)[0]-lift(d)[0];f=.5*float(res@res);g=jt_eta(x,res)
            else:f,g=normalized_l2_objective_grad(x,d)
            full=np.zeros_like(y);full[...,::2]=g.reshape(yc.shape);g=smooth(full)
        elif k=='env':
            hy=hilbert(y,axis=-1);hd=hilbert(self.d,axis=-1);aa=np.abs(hy);bb=np.abs(hd);f,g=normalized_l2_objective_grad(aa.ravel(),bb.ravel());g=g.reshape(y.shape)/np.maximum(aa,1e-30);g=g*hy.real-hilbert(g*hy.imag,axis=-1).imag
        else:f,g=normalized_l2_objective_grad(y.ravel(),self.d.ravel());g=g.reshape(y.shape)
        gg=np.zeros_like(v);gw=np.zeros(NT)
        for z,s,a in zip(self.shots,ss,g):
            rr=np.zeros((NT,len(RZ)));rr[T[:,None],self.rec]=a.T;g1,g2=adjjoint(v,s,rr,z);gg+=g1;gw+=g2
        nz,nx=shape;gp=1000*gg[A:-A,A:-A][ROI].reshape(nz,20//nz,nx,30//nx).sum((1,3)).ravel()
        return f,np.r_[gp,gw@dw]

def fit5(pr,init,method,shape=(20,30),budget=24):
    kind,coarse,spatial,gate=method;initial=(5,10) if spatial else shape
    p=np.r_[np.full(np.prod(initial),init),0.,0.];total=0;history=[];start=time.perf_counter()
    def stage(p,sh,k,cap,free,threshold=None):
        nonlocal total
        best=[np.inf,p.copy()];calls=0;scale=None
        def f(x):
            nonlocal calls,scale,total
            if calls>=cap:raise StopStage
            val,g=pr.fun(x,sh,k);calls+=1;total+=1
            if scale is None:scale=max(val,1e-14)
            better=val<best[0]
            if better:best[:]=[val,x.copy()]
            history.append(dict(stage=k,call=total,coarse_call=calls,obj=float(val),chord=float(pr.chord),best=bool(better)))
            # Gate: full-data chordal residual 1-cosine, computed without new forward solve.
            # Switch on best evaluated trial, not necessarily accepted L-BFGS iterate.
            if threshold is not None and calls>=2 and better and pr.chord<=threshold:raise StopStage
            return val/scale,g/scale
        bounds=[(1.5,2.6)]*(len(p)-2)+([(-1.,1.)]*2 if free else [(v,v) for v in p[-2:]])
        try:minimize(f,p,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxfun':cap,'maxiter':cap,'ftol':1e-12,'gtol':1e-9})
        except StopStage:pass
        return best[1],calls
    n0=0
    if coarse:p,n0=stage(p,initial,kind,coarse,False,gate)
    if spatial:p=prolong(p,initial,shape)
    p,n1=stage(p,shape,'n',budget-n0,True)
    return p,total,time.perf_counter()-start,n0,history

METHODS={'Q_direct4':('q',4,False,None),'env_direct4':('env',4,False,None),'Q_spatial4':('q',4,True,None),'env_spatial4':('env',4,True,None),'Q_gate8':('q',8,True,.12),'env_gate8':('env',8,True,.12),'norm_joint':('n',0,False,None),'lift_spatial4':('lift',4,True,None),'nc_spatial4':('nc',4,True,None)}

METHODS.update({"lift_direct4":("lift",4,False,None),"nc_direct4":("nc",4,False,None)})

def check():
    rng=np.random.default_rng(573);shape=(20,30);p=np.r_[rng.uniform(1.88,2.02,600),.15,-.2];d=predict5(np.r_[np.full(600,2.11),-.1,.25],shape,need=False)[0];pr=P5(d);out={};h=rng.normal(size=p.size);h/=np.linalg.norm(h)
    for k in ['q','n','env','lift','nc']:
        f,g=pr.fun(p,shape,k);fd=(pr.fun(p+1e-5*h,shape,k)[0]-pr.fun(p-1e-5*h,shape,k)[0])/2e-5;out[k+'_fd']=float(abs(fd-g@h)/max(abs(fd),abs(g@h),1e-14))
    f,g=pr.fun(p,shape,'q');out['gain']=float(abs(f-P5(3.5*d).fun(p,shape,'q')[0])/abs(f));a=np.r_[rng.uniform(1.8,2.2,50),.1,.2];b=prolong(a,(5,10),shape);out['prolongation_model']=float(np.max(abs(expand(a,(5,10))-expand(b,shape))));out['prolongation_data']=float(np.max(abs(predict5(a,(5,10),need=False)[0]-predict5(b,shape,need=False)[0])))
    json.dump(out,open('r05_checks.json','w'),indent=2);print('CHECK',out,flush=True);assert max(out.values())<1e-5

def run5(ids,chosen,split,shape=(20,30)):
    rows=[];models={};obsout={};hist=[];out=f'r05_{split}_{ids[0]}_{shape[0]}x{shape[1]}'
    p=np.r_[np.full(np.prod(shape),2.),0.,0.];d=predict5(p,shape,need=False)[0];pr=P5(d)
    for k in sorted(set([METHODS[m][0] for m in chosen]+['n'])):pr.fun(p,shape,k)
    for i in ids:
        m,obs,dh,freq,delay=get_new(i);models[f'truth_{i}']=m;obsout[f'train_{i}']=obs;obsout[f'hold_{i}']=dh
        for j,init in enumerate([1.7,2.3]):
            order=chosen[(i+j)%len(chosen):]+chosen[:(i+j)%len(chosen)]
            for name in order:
                pp,c,sec,coarse,hh=fit5(P5(obs),init,METHODS[name],shape);rec=expand(pp,shape);yh=predict5(pp,shape,HOLD,False)[0];rmse=1000*np.sqrt(np.mean((rec[ROI]-m[ROI])**2));held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0];row=dict(case=i,init=init,method=name,nparams=np.prod(shape),rmse_ms=rmse,held=held,calls=c,coarse_calls=coarse,seconds=sec,estimated_freq=25+3*pp[-2],estimated_delay=.004*pp[-1],true_freq=freq,true_delay=delay);rows.append(row);models[f'{i}_{init}_{name}']=rec;hist.extend([dict(case=i,init=init,method=name,**h) for h in hh]);print(row,flush=True)
                pd.DataFrame(rows).to_csv(out+'.csv',index=False);pd.DataFrame(hist).to_csv(out+'_history.csv',index=False);np.savez_compressed(out+'_models.npz',**models);np.savez_compressed(out+'_observations.npz',**obsout)
if __name__=='__main__':
    if os.getenv('CHECK','1')=='1':check()
    run5(list(map(int,os.environ['IDS'].split(','))),os.environ['METHODS'].split(','),os.getenv('SPLIT','screen'),tuple(map(int,os.getenv('SHAPE','20,30').split(','))))
