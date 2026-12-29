"""R07: orthogonal gradient-energy scale selector, no extra PDE calls.
All methods use matched data and fixed 24-call budget. Candidate threshold frozen after screen.
"""
from r06 import *
from r05 import StopStage, prolong
from scipy.optimize import minimize
LEVELS=((5,10),(10,20),FULL)

def restrict_sum(g,shape):
    nz,nx=shape
    return g.reshape(nz,NZ//nz,nx,NX//nx).sum((1,3))

def energy(g,shape):
    block=restrict_sum(g,shape);area=(NZ//shape[0])*(NX//shape[1]);return np.sum(block**2)/area/max(np.sum(g**2),1e-300)

def fit7(pr,init,kind,policy,threshold=.85,budget=24):
    start=time.perf_counter();total=0;history=[];ratios=[];cache=None
    if policy=='auto':
        pfull=np.r_[np.full(NZ*NX,init),0.,0.];val,g=pr.fun(pfull,FULL,kind);total+=1
        ratios=[float(energy(g[:-2].reshape(FULL),sh)) for sh in LEVELS];sh=next(sh for sh,r in zip(LEVELS,ratios) if r>=threshold or sh==FULL)
        # Equal physical model; exact chain rule for block parameters. Reuse evaluation.
        cache=(val,np.r_[restrict_sum(g[:-2].reshape(FULL),sh).ravel(),g[-2:]],float(pr.chord))
    else:sh={'50':LEVELS[0],'200':LEVELS[1],'1200':FULL,'50mid':LEVELS[0]}[policy]
    p=np.r_[np.full(np.prod(sh),init),0.,0.]
    def stage(p,shape,k,cap,free,gate=None,cache=None):
        nonlocal total
        calls=0;best=[np.inf,p.copy()];scale=None
        def fun(x):
            nonlocal calls,total,scale,cache
            if calls>=cap:raise StopStage
            if cache is not None:
                if not np.array_equal(x,p):raise RuntimeError('initial evaluation mismatch')
                val,g,chord=cache;cache=None
            else:
                val,g=pr.fun(x,shape,k);chord=float(pr.chord);total+=1
            calls+=1
            if scale is None:scale=max(val,1e-14)
            better=val<best[0]
            if better:best[:]=[val,x.copy()]
            history.append(dict(call=total,stage=k,stage_call=calls,dim=int(np.prod(shape)),obj=float(val),chord=chord,best=bool(better)))
            if gate is not None and calls>=2 and better and chord<=gate:raise StopStage
            return val/scale,g/scale
        bounds=[(1.5,2.6)]*(len(p)-2)+([(-1.,1.)]*2 if free else [(v,v) for v in p[-2:]])
        try:minimize(fun,p,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxfun':cap,'maxiter':cap,'ftol':1e-12,'gtol':1e-9})
        except StopStage:pass
        return best[1],calls
    p,n0=stage(p,sh,kind,8,False,.12,cache)
    if policy=='50mid':
        p=prolong(p,sh,LEVELS[1]);p,nmid=stage(p,LEVELS[1],'n',4,True);p=prolong(p,LEVELS[1],FULL);p,n1=stage(p,FULL,'n',budget-n0-nmid,True)
    else:
        p=prolong(p,sh,FULL);p,n1=stage(p,FULL,'n',budget-n0,True)
    return p,total,time.perf_counter()-start,n0,history,int(np.prod(sh)),ratios

METHODS7={f'{k}_{s}':(k,s,.85) for k in ['q','env','gs25'] for s in ['50','200','1200','auto']}
METHODS7.update({'q_50mid':('q','50mid',.85),'env_50mid':('env','50mid',.85),'gs25_50mid':('gs25','50mid',.85)})
METHODS7['q_auto95']=('q','auto',.95);METHODS7['env_auto95']=('env','auto',.95)

def check7():
    rng=np.random.default_rng(621);d=predict6(np.r_[np.full(1200,2.05),.1,-.2],FULL,need=False)[0];p=np.r_[np.full(1200,1.9),0.,0.];pr=P6(d);f,g=pr.fun(p,FULL,'q');out={}
    for sh in LEVELS:
        pp=np.r_[np.full(np.prod(sh),1.9),0.,0.];ff,gg=pr.fun(pp,sh,'q');gp=np.r_[restrict_sum(g[:-2].reshape(FULL),sh).ravel(),g[-2:]];out[str(sh)]={'value':float(abs(ff-f)/max(abs(f),1e-15)),'grad':float(np.linalg.norm(gg-gp)/max(np.linalg.norm(gg),1e-15)),'energy':float(energy(g[:-2].reshape(FULL),sh))}
    assert max(max(x['value'],x['grad']) for x in out.values())<1e-10
    json.dump(out,open('r07_checks.json','w'),indent=2);print(out,flush=True)

def main7(ids,names,split):
    out=f'r07_{split}_{ids[0]}';rows=[];hist=[];models={};obs={}
    for i in ids:
        m,d,dh,freq,delay,gain,noise,shots,hold,rec=generate6(i);models[f'truth_{i}']=m;obs[f'train_{i}']=d;obs[f'hold_{i}']=dh
        for k in sorted({METHODS7[n][0] for n in names}|{'n'}):P6(d,shots,rec).fun(np.r_[np.full(NZ*NX,2.),0.,0.],FULL,k)
        for j,init in enumerate([1.7,2.3]):
            order=names[(i+j)%len(names):]+names[:(i+j)%len(names)]
            for name in order:
                p,c,sec,n0,hh,dim,ratios=fit7(P6(d,shots,rec),init,*METHODS7[name]);recon=expand6(p,FULL);yh=predict6(p,FULL,hold,False)[0][:,rec,:];row=dict(case=i,geometry='sparse' if i%2 else 'normal',init=init,method=name,rmse_ms=1000*np.sqrt(np.mean((recon-m)**2)),held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0],seconds=sec,calls=c,coarse_calls=n0,coarse_dim=dim,energy50=ratios[0] if ratios else np.nan,energy200=ratios[1] if ratios else np.nan,estimated_freq=25+3*p[-2],estimated_delay=.004*p[-1],true_freq=freq,true_delay=delay,gain=gain,noise=noise);assert c==len(hh) and c<=24;rows.append(row);hist.extend(dict(case=i,init=init,method=name,**h) for h in hh);models[f'{i}_{init}_{name}']=recon;print(row,flush=True)
                pd.DataFrame(rows).to_csv(out+'.csv',index=False);pd.DataFrame(hist).to_csv(out+'_history.csv',index=False);np.savez_compressed(out+'_models.npz',**models);np.savez_compressed(out+'_observations.npz',**obs)
if __name__=='__main__':
    if os.getenv('CHECK','0')=='1':check7()
    main7(list(map(int,os.environ['IDS'].split(','))),os.environ['METHODS'].split(','),os.environ['SPLIT'])
