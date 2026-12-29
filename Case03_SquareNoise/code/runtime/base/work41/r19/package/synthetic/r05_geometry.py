"""Frozen methods, new synthetic models, sparser independent acquisition geometry."""
from r05 import *
from r04 import newmodel
TRAIN=[7,22]; TEST=[11,17,26]; REC=np.array([0,2,4,5,7,9]); SHAPE=(20,30)

def generate(i):
    z,x=np.mgrid[:NZ,:NX];zz,xx=np.mgrid[:(NZ-1)*2+1,:(NX-1)*2+1]/2;m=newmodel(z,x,i);mf=newmodel(zz,xx,i)
    rng=np.random.default_rng(84291+i);freq=rng.uniform(22.2,27.8);delay=rng.uniform(-.0038,.0038);gain=np.exp(rng.uniform(np.log(.25),np.log(4)));noise=rng.uniform(.01,.035)
    d=vectorized(mf,2,TRAIN,freq,delay)[:,REC,:];dh=vectorized(mf,2,TEST,freq,delay)[:,REC,:];obs=gain*d+rng.normal(size=d.shape)*noise*gain*np.linalg.norm(d)/np.sqrt(d.size)
    return m,obs,dh,freq,delay

def rungeo(ids):
    chosen=['Q_direct4','Q_gate8','env_gate8','env_direct4'];rows=[];models={};obsout={};hist=[];out=f'r05_geometry_{ids[0]}'
    pp=np.r_[np.full(600,2.),0.,0.];d=predict5(pp,SHAPE,TRAIN,False)[0][:,REC,:];pr=P5(d,TRAIN,REC)
    for k in ['q','n','env']:pr.fun(pp,SHAPE,k)
    # Sparse data adjoint gradient check.
    rng=np.random.default_rng(2312);p=pp.copy();p[:-2]=1.9;p[-2:]=[.1,-.2];h=rng.normal(size=p.size);h/=np.linalg.norm(h);checks={}
    for k in ['q','n','env']:
        f,g=pr.fun(p,SHAPE,k);fd=(pr.fun(p+1e-5*h,SHAPE,k)[0]-pr.fun(p-1e-5*h,SHAPE,k)[0])/2e-5;checks[k]=float(abs(fd-g@h)/max(abs(fd),abs(g@h),1e-15))
    assert max(checks.values())<1e-5;json.dump(checks,open(out+'_checks.json','w'),indent=2)
    for i in ids:
        m,obs,dh,freq,delay=generate(i);models[f'truth_{i}']=m;obsout[f'train_{i}']=obs;obsout[f'hold_{i}']=dh
        for j,init in enumerate([1.7,2.3]):
            order=chosen[(i+j)%len(chosen):]+chosen[:(i+j)%len(chosen)]
            for name in order:
                pp,c,sec,coarse,hh=fit5(P5(obs,TRAIN,REC),init,METHODS[name],SHAPE);rec=expand(pp,SHAPE);yh=predict5(pp,SHAPE,TEST,False)[0][:,REC,:];rmse=1000*np.sqrt(np.mean((rec[ROI]-m[ROI])**2));held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0];row=dict(case=i,init=init,method=name,nparams=600,rmse_ms=rmse,held=held,calls=c,coarse_calls=coarse,seconds=sec,estimated_freq=25+3*pp[-2],estimated_delay=.004*pp[-1],true_freq=freq,true_delay=delay);rows.append(row);models[f'{i}_{init}_{name}']=rec;hist.extend([dict(case=i,init=init,method=name,**h) for h in hh]);print(row,flush=True)
                pd.DataFrame(rows).to_csv(out+'.csv',index=False);pd.DataFrame(hist).to_csv(out+'_history.csv',index=False);np.savez_compressed(out+'_models.npz',**models);np.savez_compressed(out+'_observations.npz',**obsout)
if __name__=='__main__':rungeo(list(map(int,os.environ['IDS'].split(','))))
