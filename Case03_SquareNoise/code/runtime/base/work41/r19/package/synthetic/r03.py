"""Low-rank nuisance attenuation and blended objectives. Frozen graph and lift unchanged."""
import os, csv, json
import numpy as np
from r02 import *
from qvvw2.core import lift,jt_eta,frozen_setup,frozen_objective_grad

def jvp(y,h,eps=.15):
    y=y.ravel();h=h.ravel();rho,(rr,Z,s2,w)=lift(y,eps)
    dr=(y*h+eps**2*np.mean(y*h))/rr
    return np.r_[.5*(dr+h),.5*(dr-h)]/Z-rho*dr.sum()/Z

def applyQ(x,s):
    b=x-x.mean();eta=np.r_[s['solver'](b[:-1]),0.];return eta-eta.mean()

def basis(V,TV):
    C=(V.T@TV+TV.T@V)*.5;lam,U=np.linalg.eigh(C);keep=lam>max(lam[-1]*1e-10,1e-30);return TV@(U[:,keep]/np.sqrt(lam[keep]))

class New(P):
    def __init__(self,d):super().__init__(d);self.extra={}
    def setup(self,k,d):
        if k in self.extra:return self.extra[k]
        x=d.ravel();h=[gaussian_filter1d(d,1.,axis=-1,order=j,mode='reflect') for j in (1,2)]
        if k=='qp':
            s=frozen_setup(x,data_shape=d.shape);V=np.column_stack([jvp(x,a) for a in h]);TV=np.column_stack([applyQ(a,s) for a in V.T]);out=(s,basis(V,TV))
        else:
            u=x/np.linalg.norm(x);V=np.column_stack([(a.ravel()-u*(u@a.ravel()))/np.linalg.norm(x) for a in h]);out=(u,basis(V,V))
        self.extra[k]=out;return out
    def fun(self,p,k):
        if k not in ('qp','np','mix','mixp'):return super().fun(p,k)
        y,v,ss=predict(p,need=True);y=smooth(y);d=smooth(self.d);x=y.ravel()
        if k in ('qp','mixp'):
            s,TW=self.setup('qp',d);res=lift(x)[0]-s['rho_d'];eta=applyQ(res,s);eta-=.8*(TW@(TW.T@res));fq=.5*float(res@eta);gq=jt_eta(x,eta)
        elif k=='mix':
            if 'mix' not in self.q:self.q['mix']=frozen_setup(d.ravel(),data_shape=d.shape)
            fq,gq=frozen_objective_grad(x,self.q['mix'])
        if k in ('np','mix','mixp'):
            if k=='np':
                u,W=self.setup('np',d);uy=x/np.linalg.norm(x);res=uy-u;eta=res-.8*(W@(W.T@res));fn=.5*float(res@eta);gn=(eta-uy*(uy@eta))/np.linalg.norm(x)
            else:fn,gn=normalized_l2_objective_grad(x,d.ravel())
        if k=='qp':f,g=fq,gq
        elif k=='np':f,g=fn,gn
        else:
            if k not in self.extra:self.extra[k]=max(fq,1e-15)/max(fn,1e-15)
            c=self.extra[k];f,g=.5*(fq+c*fn),.5*(gq+c*gn)
        return f,grad(v,ss,smooth(g.reshape(y.shape)))

methods={'envelope_then_L2':[('env',8),('n',16)],'Q_then_L2':[('qc',8),('n',16)],'attenuated_Q_then_L2':[('qp',8),('n',16)],'attenuated_N_then_L2':[('np',8),('n',16)],'mixed_Q_then_L2':[('mix',8),('n',16)],'mixed_attenuated_Q_then_L2':[('mixp',8),('n',16)]}
def check():
    rng=np.random.default_rng(1928);p=np.full(PZ*PX,1.89);d=predict(np.full(PZ*PX,2.1))[0];pr=New(d);h=rng.normal(size=p.size);h/=np.linalg.norm(h);out={}
    for k in ('qp','np','mix','mixp'):
        f,g=pr.fun(p,k);fd=(pr.fun(p+1e-5*h,k)[0]-pr.fun(p-1e-5*h,k)[0])/2e-5;out[k]=float(abs(fd-g@h)/max(abs(fd),abs(g@h),1e-15));out[k+'_gain']=float(abs(f-New(d*3.7).fun(p,k)[0])/max(f,1e-15))
    print('CHECKS',out,flush=True);json.dump(out,open('r03_checks.json','w'),indent=2);assert max(out.values())<1e-4

def newtruth(z,x,i):
    if i==0:return 2+.38*np.exp(-((z-12)/4.2)**2-((x-18)/6)**2)
    if i==1:return 2-.38*np.exp(-((z-19)/4.1)**2-((x-22)/7)**2)
    if i==2:return 2+.27*np.exp(-((z-10)/3)**2-((x-26)/4)**2)-.33*np.exp(-((z-20)/4)**2-((x-13)/4)**2)
    if i==3:return 2+.42*np.exp(-((z-14-.22*(x-20))/3.5)**2-((x-20)/8)**4)
    if i==4:return 2-.30*np.exp(-((z-13)/5)**4-((x-16)/5)**4)+.24*np.exp(-((z-19)/3)**4-((x-27)/3)**4)
    return 2+.28*np.exp(-((z-18)/4.5)**2-((x-15)/4.5)**2)+.33*np.exp(-((z-11)/3)**2-((x-25)/5)**2)

def runset(split,chosen,start,stop):
    z,x=np.mgrid[:NZ,:NX];zz,xx=np.mgrid[:(NZ-1)*2+1,:(NX-1)*2+1]/2
    rng=np.random.default_rng(52691);oldobs=np.load('r02_observations.npz');oldmod=np.load('r02_models.npz');out=f'r03_{split}_{start}.csv';rows=[];models={};obsout={}
    for i in range(stop):
        if split=='screen':m=oldmod[f'truth_{i}'];obs=oldobs[f'train_{i}'];dh=oldobs[f'holdout_{i}'];freq=[25,25,23.5,26.5][i];delay=[0,0,.0015,-.0015][i];gain=[.35,2.6,1.8,.65][i];noise=[.01,.02,.015,.02][i]
        else:
            m=newtruth(z,x,i);mf=newtruth(zz,xx,i);gain=[.28,3.2,.6,1.7,.42,2.1][i];freq=[25,25,23,27,24,26][i];delay=[0,0,.002,-.002,.003,-.003][i];noise=[.01,.025,.015,.02,.03,.02][i];d=vectorized(mf,2,SZ,freq,delay);dh=vectorized(mf,2,HOLD,freq,delay);obs=gain*d+rng.normal(size=d.shape)*noise*gain*np.linalg.norm(d)/np.sqrt(d.size)
        if i<start:continue
        models[f'truth_{i}']=m;obsout[f'train_{i}']=obs;obsout[f'hold_{i}']=dh
        for init in [1.75,2.25]:
            for name in chosen:
                pp,c,sec=fit(New(obs),np.full(PZ*PX,init),methods[name]);rec=mod(pp);yh=predict(pp,HOLD)[0];rmse=1000*np.sqrt(np.mean((rec[5:25,5:35]-m[5:25,5:35])**2));held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0];row=dict(case=i,init=init,method=name,rmse_ms=rmse,held=held,calls=c,seconds=sec,gain=gain,freq=freq,delay=delay,noise=noise);rows.append(row);models[f'{i}_{init}_{name}']=rec;print(row,flush=True)
                with open(out,'w') as o:wr=csv.DictWriter(o,fieldnames=list(row));wr.writeheader();wr.writerows(rows)
        np.savez_compressed(f'r03_{split}_{start}_models.npz',**models);np.savez_compressed(f'r03_{split}_{start}_observations.npz',**obsout)
if __name__=='__main__':
    check();split=os.environ.get('SPLIT','screen');chosen=os.environ.get('METHODS',','.join(methods)).split(',');runset(split,chosen,int(os.environ.get('START','0')),int(os.environ.get('STOP','4' if split=='screen' else '6')))
