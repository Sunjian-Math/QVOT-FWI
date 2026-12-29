"""Matched continuation ablation on already-used R05 test and sparse observations.
Diagnostic reuse, not independent confirmation. Gate threshold unchanged.
"""
from r05_geometry import *
from pathlib import Path
METHODS.update({'Q_gate_direct8':('q',8,False,.12),'env_gate_direct8':('env',8,False,.12)})
def run_ablation(batch):
    sparse=batch.startswith('geometry');ids=list(map(int,os.environ['IDS'].split(',')));out=f'r05_ablation_{batch}_{ids[0]}';shots=TRAIN if sparse else SZ;hold=TEST if sparse else HOLD;rec=REC if sparse else np.arange(len(RZ));chosen=['Q_spatial4','Q_gate_direct8','env_gate_direct8']+(['env_spatial4'] if sparse else []);rows=[];models={};hist=[]
    p=np.r_[np.full(600,2.),0.,0.];d=predict5(p,SHAPE,shots,False)[0][:,rec,:];pr=P5(d,shots,rec)
    for k in ['q','env','n']:pr.fun(p,SHAPE,k)
    for i in ids:
        prefix=f'r05_geometry_{i-i%2}' if sparse else f'r05_test_{i-i%2}_20x30';obsnp=np.load(prefix+'_observations.npz');mnp=np.load(prefix+'_models.npz');m=mnp[f'truth_{i}'];obs=obsnp[f'train_{i}'];dh=obsnp[f'hold_{i}'];prior=pd.read_csv(prefix+'.csv');freq=float(prior.true_freq[prior.case==i].iloc[0]);delay=float(prior.true_delay[prior.case==i].iloc[0]);models[f'truth_{i}']=m
        for j,init in enumerate([1.7,2.3]):
            for name in chosen[(i+j)%len(chosen):]+chosen[:(i+j)%len(chosen)]:
                pp,c,sec,coarse,hh=fit5(P5(obs,shots,rec),init,METHODS[name],SHAPE);recon=expand(pp,SHAPE);yh=predict5(pp,SHAPE,hold,False)[0][:,rec,:];rmse=1000*np.sqrt(np.mean((recon[ROI]-m[ROI])**2));held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0];row=dict(case=i,init=init,method=name,nparams=600,rmse_ms=rmse,held=held,calls=c,coarse_calls=coarse,seconds=sec,estimated_freq=25+3*pp[-2],estimated_delay=.004*pp[-1],true_freq=freq,true_delay=delay);rows.append(row);models[f'{i}_{init}_{name}']=recon;hist.extend([dict(case=i,init=init,method=name,**h) for h in hh]);print(row,flush=True);pd.DataFrame(rows).to_csv(out+'.csv',index=False);pd.DataFrame(hist).to_csv(out+'_history.csv',index=False);np.savez_compressed(out+'_models.npz',**models)
if __name__=='__main__':run_ablation(os.environ['BATCH'])
