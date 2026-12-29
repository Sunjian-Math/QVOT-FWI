"""Different-grid crosshole benchmark. R01 kernels and Q core unchanged."""
import run as r
from run import *
from scipy.signal import hilbert
from qvvw2.core import lift,jt_eta
PZ,PX=5,10
# Change only Python parameter mapping, not compiled numerical constants.
r.PZ,r.PX=PZ,PX
def mod(p):
    m=np.full((NZ,NX),2.);m[5:25,5:35]=np.repeat(np.repeat(p.reshape(PZ,PX),4,0),3,1);return m
r.model=mod
def grad(v,ss,gs):
    g=np.zeros((NZ,NX))
    for s,y in zip(ss,gs):
        rr=np.zeros((NT,len(RZ)));rr[T]=y.T;g+=adj(v,s,rr)[A:-A,A:-A]
    return 1000*g[5:25,5:35].reshape(PZ,4,PX,3).sum((1,3)).ravel()
r.gradient=grad

def truth(z,x,i):
    specs=[[(.42,15,19,5,7)],[(-.40,15,22,5.2,7)],[(.32,11,16,3.6,5),(-.31,19,25,3.5,5)],[(.45,17,23,4,5),(.19,10,13,3,3)]]
    m=np.zeros_like(z,dtype=float)
    for amp,cz,cx,az,ax in specs[i]:m+=amp*np.exp(-((z-cz)/az)**4-((x-cx)/ax)**4)
    return 2.+m

def vectorized(m,fac,shots,freq=25.,delay=0.):
    a=A*fac;h=H/fac;dt=DT/fac;nt=(NT-1)*fac+1
    nz,nx=m.shape;v=np.pad(m*1000,a,mode='edge');zz,xx=np.indices(v.shape)
    sig=(-3*2600*np.log(1e-6)/(2*A*H))*((np.maximum(0,np.maximum(a-xx,xx-(nx+a-1)))/a)**2+(np.maximum(0,np.maximum(a-zz,zz-(nz+a-1)))/a)**2)
    tau=np.pi*freq*(np.arange(nt)*dt-.04-delay);w=(1-2*tau*tau)*np.exp(-tau*tau)
    den=1+sig*dt;b=1-sig*dt;s=v*v*dt*dt;ss=[]
    for z in shots:
        p=np.zeros_like(v);u=np.zeros_like(v);n=np.zeros_like(v);d=np.zeros((nt,len(RZ)))
        for it in range(nt-1):
            c=u[2:-2,2:-2];lap=(C[0]*(u[1:-3,2:-2]+u[3:-1,2:-2]+u[2:-2,1:-3]+u[2:-2,3:-1]-4*c)+C[1]*(u[:-4,2:-2]+u[4:,2:-2]+u[2:-2,:-4]+u[2:-2,4:]-4*c))/h**2
            n[2:-2,2:-2]=(2*c-b[2:-2,2:-2]*p[2:-2,2:-2]+s[2:-2,2:-2]*lap)/den[2:-2,2:-2]
            zi=z*fac+a;xi=SX*fac+a;n[zi,xi]+=s[zi,xi]*w[it]*fac**2
            d[it+1]=n[RZ*fac+a,RX*fac+a];p,u,n=u,n,p
        ss.append(d[T*fac].T)
    return np.array(ss)

class P(r.Problem):
    def fun(self,p,k):
        if k not in ['env','lift']:return super().fun(p,k)
        y,v,ss=predict(p,need=True);d=self.d
        if k=='lift':
            e=lift(y.ravel())[0]-lift(d.ravel())[0];f=.5*(e@e);g=jt_eta(y.ravel(),e).reshape(y.shape)
        else:
            hy=hilbert(y,axis=-1);hd=hilbert(d,axis=-1);a=np.abs(hy);b=np.abs(hd)
            f,g=normalized_l2_objective_grad(a.ravel(),b.ravel());g=g.reshape(a.shape)/np.maximum(a,1e-30);g=g*hy.real-hilbert(g*hy.imag,axis=-1).imag
        return f,grad(v,ss,g)

methods={'normalized_L2':[('n',24)],'profiled_gain_L2':[('profile',24)],'multiscale_L2':[('nc',8),('n',16)],'envelope_then_L2':[('env',8),('n',16)],'lift_Euclidean':[('lift',24)],'Q':[('q',24)],'Q_then_L2':[('qc',8),('n',16)]}
if __name__=='__main__':
    rng=np.random.default_rng(20261210);z,x=np.mgrid[:NZ,:NX];p=np.full(PZ*PX,2.);p[20:25]=2.2
    coarse=predict(p,shots=[14])[0];vec=vectorized(mod(p),1,[14]);checks={'same_grid_implementation_rel':float(np.linalg.norm(coarse-vec)/np.linalg.norm(coarse))}
    ds=[]
    for fac in [1,2,4]:
        zz,xx=np.mgrid[:(NZ-1)*fac+1,:(NX-1)*fac+1]/fac;ds.append(vectorized(truth(zz,xx,0),fac,[14]))
    for j in range(2):
        a,b=ds[j].ravel(),ds[j+1].ravel();scale=(a@b)/(a@a);checks[f'grid_{2**j}_to_{2**(j+1)}_scaled_rel']=float(np.linalg.norm(scale*a-b)/np.linalg.norm(b))
    pr=P(predict(p+0.02)[0]);h=rng.normal(size=p.shape);h/=np.linalg.norm(h)
    for k in ['n','q','qc','nc','env','lift','profile']:
        f,g=pr.fun(p,k);fd=(pr.fun(p+1e-5*h,k)[0]-pr.fun(p-1e-5*h,k)[0])/2e-5;checks['gradient_'+k]=float(abs(fd-g@h)/max(abs(fd),abs(g@h),1e-15))
    print('CHECKS',checks,flush=True);open('r02_checks.json','w').write(json.dumps(checks,indent=2));assert checks['same_grid_implementation_rel']<1e-10 and max(v for k,v in checks.items() if k.startswith('gradient_'))<1e-4
    import os
    start=int(os.environ.get('START_CASE','0'));stop=int(os.environ.get('STOP_CASE','4'))
    rows=[];models={};observations={}
    if start:
        import pandas as pd
        rows=pd.read_csv('r02_results.csv').query('case < @start').to_dict('records')
        models=dict(np.load('r02_models.npz'));observations=dict(np.load('r02_observations.npz'))
    zz,xx=np.mgrid[:(NZ-1)*2+1,:(NX-1)*2+1]/2
    for i in range(stop):
        m=truth(z,x,i);mf=truth(zz,xx,i);gain=[.35,2.6,1.8,.65][i];freq=[25,25,23.5,26.5][i];delay=[0,0,.0015,-.0015][i];noise=[.01,.02,.015,.02][i]
        d=vectorized(mf,2,SZ,freq,delay);dh=vectorized(mf,2,HOLD,freq,delay);obs=gain*d+rng.normal(size=d.shape)*noise*gain*np.linalg.norm(d)/np.sqrt(d.size);models[f'truth_{i}']=m;observations[f'train_{i}']=obs;observations[f'holdout_{i}']=dh
        if i < start: continue
        for init in [1.75,2.25]:
            for name,st in methods.items():
                pp,c,sec=fit(P(obs),np.full(PZ*PX,init),st);rec=mod(pp);yh=predict(pp,HOLD)[0];rmse=1000*np.sqrt(np.mean((rec[5:25,5:35]-m[5:25,5:35])**2));held=normalized_l2_objective_grad(yh.ravel(),dh.ravel())[0]
                row=dict(case=i,init=init,gain=gain,freq=freq,delay_s=delay,noise_rms=noise,method=name,rmse_ms=rmse,held=held,calls=c,seconds=sec);rows.append(row);models[f'{i}_{init}_{name}']=rec;print(row,flush=True)
                with open('r02_results.csv','w') as o:wr=csv.DictWriter(o,fieldnames=list(row));wr.writeheader();wr.writerows(rows)
        np.savez_compressed('r02_models.npz',**models);np.savez_compressed('r02_observations.npz',**observations)
