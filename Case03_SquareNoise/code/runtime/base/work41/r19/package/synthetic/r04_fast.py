"""Coarse data graph with exact same lift; vectorized graph assembly.
Temporal restriction is linear and its transpose is applied before the filter adjoint.
"""
import r04 as base
from r04 import *
from scipy import sparse
from scipy.sparse.linalg import factorized
from qvvw2.core import lift,frozen_objective_grad

def fast_setup(d,shape):
    rho,_=lift(d); n=d.size; ix=np.arange(n).reshape(shape); ia=[];ja=[];wa=[]
    for ax in range(len(shape)):
        a=[slice(None)]*len(shape);b=a.copy();a[ax]=slice(None,-1);b[ax]=slice(1,None);i=ix[tuple(a)].ravel();j=ix[tuple(b)].ravel();w=np.full(i.size,.2 if ax==0 else 1.);ia.extend([i,i+n]);ja.extend([j,j+n]);wa.extend([w,w])
    ia.append(np.arange(n));ja.append(np.arange(n,2*n));wa.append(np.full(n,.25));i=np.concatenate(ia);j=np.concatenate(ja);w=np.concatenate(wa)*.5*(rho[i]+rho[j]);diag=np.bincount(np.r_[i,j],weights=np.r_[w,w],minlength=2*n);k=np.arange(2*n);B=sparse.coo_matrix((np.r_[-w,-w,diag],(np.r_[i,j,k],np.r_[j,i,k])),shape=(2*n,2*n)).tocsr()
    return {'d':d,'rho_d':rho,'B':B,'eps':.15,'shape':shape,'solver':factorized(B[:-1,:-1].tocsc())}

class Fast(Joint):
    def fun(self,p,k):
        if k not in ('qfast','qstride'):return super().fun(p,k)
        y,v,ss,dw=jp(p);step=1 if k=='qfast' else 2;yc=smooth(y)[...,::step];dc=smooth(self.d)[...,::step]
        if k not in self.q:self.q[k]=fast_setup(dc.ravel(),dc.shape)
        f,g=frozen_objective_grad(yc.ravel(),self.q[k]);full=np.zeros_like(y);full[...,::step]=g.reshape(yc.shape);full=smooth(full)
        gg=np.zeros_like(v);gw=np.zeros(NT)
        for z,s,a in zip(SZ,ss,full):
            rr=np.zeros((NT,len(RZ)));rr[T]=a.T;g1,g2=adjjoint(v,s,rr,z);gg+=g1;gw+=g2
        gp=1000*gg[A:-A,A:-A][5:25,5:35].reshape(PZ,4,PX,3).sum((1,3)).ravel()
        return f,np.r_[gp,gw@dw]

def check():
    p=np.r_[np.full(PZ*PX,1.89),.1,.15];d=jp(np.r_[np.full(PZ*PX,2.1),-.1,.2],need=False)[0];pr=Fast(d);rng=np.random.default_rng(891);checks={}
    a,ga=pr.fun(p,'qc');b,gb=pr.fun(p,'qfast');checks['fast_value_relative']=abs(a-b)/abs(a);checks['fast_gradient_relative']=np.linalg.norm(ga-gb)/np.linalg.norm(ga)
    for k in ['qfast','qstride']:
        f,g=pr.fun(p,k);h=rng.normal(size=p.size);h/=np.linalg.norm(h);fd=(pr.fun(p+1e-5*h,k)[0]-pr.fun(p-1e-5*h,k)[0])/2e-5;checks[k+'_gradient']=abs(fd-g@h)/max(abs(fd),abs(g@h),1e-15);checks[k+'_gain']=abs(f-Fast(3.7*d).fun(p,k)[0])/abs(f)
    print(checks,flush=True);json.dump(checks,open('r04_fast_checks.json','w'),indent=2);assert max(checks.values())<1e-6
if __name__=='__main__':
    check();base.Joint=Fast;base.methods.update({'fast4':stages('qfast',4),'stride4':stages('qstride',4),'stride8':stages('qstride',8)})
    split=os.environ.get('SPLIT','screen');ids=list(map(int,os.environ.get('IDS','0,3').split(',')));chosen=os.environ.get('METHODS','fast4,stride4,stride8').split(',');base.run4(split,ids,chosen,[1.75,2.25] if split=='screen' else [1.7,2.3])
