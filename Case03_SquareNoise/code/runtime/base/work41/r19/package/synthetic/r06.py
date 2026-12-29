"""R06: unknown full domain, complex layered/faulted models, GSOT comparison.
GSOT uses common RMS normalization and exact discrete linear assignment per trace.
"""
from r05_factorial import *
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter
import r05 as base
from pathlib import Path

# Extend R05 to the entire physical domain, including source/receiver locations.
# Edge padding derivatives are folded back onto the physical boundary.
FULL=(NZ,NX)
ROI=(slice(None),slice(None))

def expand6(p,shape):
    nz,nx=shape
    return np.repeat(np.repeat(p[:-2].reshape(shape),NZ//nz,axis=0),NX//nx,axis=1)

def predict6(p,shape,shots=SZ,need=True):
    v=np.pad(expand6(p,shape)*1000,A,mode='edge');w,dw=wave(p[-2:]);ds=[];ss=[]
    for z in shots:
        d,s=fwd(v,w,z,need);ds.append(d[T].T);ss.append(s)
    return np.asarray(ds),v,ss,dw

# r05 fit's prolongation is valid for full domain too (5x10 -> 30x40).

def gsot(y,d,period):
    """1/(2N) sum min permutation squared distances; normalized common RMS.
    period is time scale in seconds; derivative valid away from assignment ties.
    y and d are already smoothed/strided signed data.
    """
    sy=np.sqrt(np.mean(y*y));sd=np.sqrt(np.mean(d*d));u=y/sy;v=d/sd
    nt=y.shape[-1];tt=np.arange(nt)*6*DT/period;tc=(tt[:,None]-tt[None,:])**2
    uu=u.reshape(-1,nt);vv=v.reshape(-1,nt);g=np.zeros_like(uu);f=0.
    for i in range(len(uu)):
        delta=uu[i,:,None]-vv[i,None,:];cost=tc+delta**2;r,c=linear_sum_assignment(cost)
        f+=cost[r,c].sum();g[i,r]=delta[r,c]
    g=g.reshape(y.shape);g=(g-u*np.mean(u*g))/(y.size*sy)
    return .5*f/y.size,g

class P6:
    def __init__(self,d,shots=SZ,rec=None):
        self.d=d;self.dc=smooth(d)[...,::2];self.q=None;self.shots=shots;self.rec=np.arange(len(RZ)) if rec is None else np.asarray(rec,dtype=int)
    def fun(self,p,shape,k):
        y,v,ss,dw=predict6(p,shape,self.shots);y=y[:,self.rec,:];self.chord=normalized_l2_objective_grad(y.ravel(),self.d.ravel())[0]
        if k in ('q','nc','gs25','gs50','gs100'):
            yc=smooth(y)[...,::2];x=yc.ravel();d=self.dc.ravel()
            if k=='q':
                if self.q is None:self.q=fast_setup(d,self.dc.shape)
                f,g=frozen_objective_grad(x,self.q)
            elif k.startswith('gs'):f,g=gsot(yc,self.dc,float(k[2:])/1000)
            else:f,g=normalized_l2_objective_grad(x,d)
            full=np.zeros_like(y);full[...,::2]=g.reshape(yc.shape);g=smooth(full)
        elif k=='env':
            hy=hilbert(y,axis=-1);hd=hilbert(self.d,axis=-1);aa=np.abs(hy);bb=np.abs(hd);f,g=normalized_l2_objective_grad(aa.ravel(),bb.ravel());g=g.reshape(y.shape)/np.maximum(aa,1e-30);g=g*hy.real-hilbert(g*hy.imag,axis=-1).imag
        else:f,g=normalized_l2_objective_grad(y.ravel(),self.d.ravel());g=g.reshape(y.shape)
        gg=np.zeros_like(v);gw=np.zeros(NT)
        for z,s,a in zip(self.shots,ss,g):
            rr=np.zeros((NT,len(RZ)));rr[T[:,None],self.rec]=a.T;g1,g2=adjjoint(v,s,rr,z);gg+=g1;gw+=g2
        zz=np.clip(np.arange(v.shape[0])-A,0,NZ-1);xx=np.clip(np.arange(v.shape[1])-A,0,NX-1);fold=np.zeros(FULL);np.add.at(fold,(zz[:,None],xx[None,:]),gg)
        nz,nx=shape;gp=1000*fold.reshape(nz,NZ//nz,nx,NX//nx).sum((1,3)).ravel()
        return f,np.r_[gp,gw@dw]

# Geologies specified before testing, all full-domain including outside old ROI.
def geology(z,x,i):
    rng=np.random.default_rng(461928+i)
    # tilted, undulating layers and fault offset, two irregular smooth inclusions
    tilt=rng.uniform(-.24,.24);shift=rng.uniform(-4.,4.);depth=z-tilt*(x-20)-shift*np.tanh((x-rng.uniform(15,25))/1.1)-1.5*np.sin(x/6+rng.uniform(0,6))
    m=2.+rng.uniform(-.12,.12)+rng.uniform(.10,.22)*np.tanh((depth-10)/1.4)-rng.uniform(.12,.28)*np.tanh((depth-20)/1.7)
    for j in range(2):
        cz=rng.uniform(7,23);cx=rng.uniform(8,32);az=rng.uniform(3,6);ax=rng.uniform(4,9);q=np.sqrt(((z-cz)/az)**2+((x-cx)/ax)**2);theta=np.arctan2((z-cz)/az,(x-cx)/ax);rad=1+.22*np.sin(3*theta+rng.uniform(0,6));m+=rng.choice([-1,1])*rng.uniform(.12,.30)*np.exp(-(q/rad)**4)
    return np.clip(m,1.53,2.55)

def generate6(i):
    rng=np.random.default_rng(938219+i);z,x=np.mgrid[:NZ,:NX];zz,xx=np.mgrid[:(NZ-1)*2+1,:(NX-1)*2+1]/2
    m=geology(z,x,i);mf=geology(zz,xx,i);freq=rng.uniform(22.3,27.7);delay=rng.uniform(-.0037,.0037);gain=np.exp(rng.uniform(np.log(.25),np.log(4)));noise=rng.uniform(.012,.035)
    sparse=i%2==1;shots=TRAIN if sparse else SZ;hold=TEST if sparse else HOLD;rec=REC if sparse else np.arange(len(RZ));d=vectorized(mf,2,shots,freq,delay)[:,rec,:];dh=vectorized(mf,2,hold,freq,delay)[:,rec,:];obs=gain*d+rng.normal(size=d.shape)*noise*gain*np.linalg.norm(d)/np.sqrt(d.size)
    return m,obs,dh,freq,delay,gain,noise,shots,hold,rec

M6={'Q_fixed4':('q',4,False,None),'Q_gate8':('q',8,False,.12),'env_gate8':('env',8,True,.12),'norm_joint':('n',0,False,None),'GS25_gate8':('gs25',8,False,.12),'GS50_gate8':('gs50',8,False,.12),'GS100_gate8':('gs100',8,False,.12),'GS50_fixed4':('gs50',4,False,None),'GS50_spatial8':('gs50',8,True,.12)}

M6.update({"Q_spatial8":("q",8,True,.12),"env_direct8":("env",8,False,.12),"GS25_spatial8":("gs25",8,True,.12)})

def check6():
    rng=np.random.default_rng(61);p=np.r_[rng.uniform(1.8,2.2,NZ*NX),.15,-.15];d=predict6(np.r_[np.full(NZ*NX,2.1),-.1,.2],FULL,need=False)[0];pr=P6(d);checks={};h=rng.normal(size=p.size);h/=np.linalg.norm(h)
    for k in ['q','n','env','gs25','gs50','gs100']:
        f,g=pr.fun(p,FULL,k);e=1e-6;fd=(pr.fun(p+e*h,FULL,k)[0]-pr.fun(p-e*h,FULL,k)[0])/(2*e);checks[k+'_fd']=float(abs(fd-g@h)/max(abs(fd),abs(g@h),1e-15));f2,g2=P6(3.1*d).fun(p,FULL,k);checks[k+'_gain']=float(abs(f2-f)/max(abs(f),1e-15))
    print('CHECKS',checks,flush=True);json.dump(checks,open('r06_checks.json','w'),indent=2);assert max(checks.values())<1e-4

def main(ids,chosen,split):
    out=f'r06_{split}_{ids[0]}';rows=[];hist=[];models={};obsout={}
    for i in ids:
        m,d,dh,freq,delay,gain,noise,shots,hold,rec=generate6(i);models[f'truth_{i}']=m;obsout[f'train_{i}']=d;obsout[f'hold_{i}']=dh
        for k in set([M6[n][0] for n in chosen]+['n']):P6(d,shots,rec).fun(np.r_[np.full(NZ*NX,2.),0.,0.],FULL,k)
        for j,init in enumerate([1.7,2.3]):
            for name in chosen[(i+j)%len(chosen):]+chosen[:(i+j)%len(chosen)]:
                p,c,sec,coarse,hh=fit5(P6(d,shots,rec),init,M6[name],FULL);recon=expand6(p,FULL);yh=predict6(p,FULL,hold,False)[0][:,rec,:];rmse=1000*np.sqrt(np.mean((recon-m)**2));held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0];row=dict(case=i,geometry='sparse' if i%2 else 'normal',init=init,method=name,nparams=NZ*NX,rmse_ms=rmse,roi_rmse_ms=1000*np.sqrt(np.mean((recon[5:25,5:35]-m[5:25,5:35])**2)),held=held,calls=c,coarse_calls=coarse,seconds=sec,estimated_freq=25+3*p[-2],estimated_delay=.004*p[-1],true_freq=freq,true_delay=delay,gain=gain,noise=noise);rows.append(row);models[f'{i}_{init}_{name}']=recon;hist.extend([dict(case=i,init=init,method=name,**h) for h in hh]);print(row,flush=True);pd.DataFrame(rows).to_csv(out+'.csv',index=False);pd.DataFrame(hist).to_csv(out+'_history.csv',index=False);np.savez_compressed(out+'_models.npz',**models);np.savez_compressed(out+'_observations.npz',**obsout)
if __name__=='__main__':
    if os.getenv('CHECK','0')=='1':check6()
    main(list(map(int,os.environ['IDS'].split(','))),os.environ['METHODS'].split(','),os.environ['SPLIT'])
