"""Verbatim R08 Grid and CPU stencil definitions; unrelated experiments omitted."""
import numpy as np
from numba import njit

@njit(inline='always')
def lap(u,z,x,ih2):
    return ((4/3)*(u[z-1,x]+u[z+1,x]+u[z,x-1]+u[z,x+1]-4*u[z,x])-(1/12)*(u[z-2,x]+u[z+2,x]+u[z,x-2]+u[z,x+2]-4*u[z,x]))*ih2

@njit(fastmath=True,cache=True)
def forward(v,w,sz,sx,rz,rx,dt,h,sig,fac,need):
    nz,nx=v.shape;nt=len(w);prev=np.zeros_like(v);cur=np.zeros_like(v);nxt=np.zeros_like(v);s=np.zeros((nt-1 if need else 0,nz,nx));d=np.zeros((nt,len(rz)));den=1+sig*dt;b=1-sig*dt;scale=v*v*dt*dt;ih2=1/(h*h)
    for it in range(nt-1):
        for z in range(2,nz-2):
            for x in range(2,nx-2):
                L=lap(cur,z,x,ih2);nxt[z,x]=(2*cur[z,x]-b[z,x]*prev[z,x]+scale[z,x]*L)/den[z,x]
                if need:s[it,z,x]=2*v[z,x]*dt*dt*L/den[z,x]
        nxt[sz,sx]+=scale[sz,sx]*w[it]*fac*fac
        if need:s[it,sz,sx]+=2*v[sz,sx]*dt*dt*w[it]*fac*fac
        for j in range(len(rz)):d[it+1,j]=nxt[rz[j],rx]
        prev,cur,nxt=cur,nxt,prev
    return d,s

@njit(fastmath=True,cache=True)
def adjoint(v,s,r,sz,sx,rz,rx,dt,h,sig,fac):
    nz,nx=v.shape;nt=len(r);den=1+sig*dt;scale=v*v*dt*dt/den;b=-(1-sig*dt)/den;q=np.zeros_like(v);future=np.zeros_like(v);previous=np.zeros_like(v);weighted=np.zeros_like(v);g=np.zeros_like(v);gw=np.zeros(nt);ih2=1/(h*h)
    for it in range(nt-2,-1,-1):
        for j in range(len(rz)):q[rz[j],rx]+=r[it+1,j]
        gw[it]=q[sz,sx]*v[sz,sx]**2*dt**2*fac**2
        for z in range(2,nz-2):
            for x in range(2,nx-2):g[z,x]+=q[z,x]*s[it,z,x];weighted[z,x]=scale[z,x]*q[z,x]
        for z in range(2,nz-2):
            for x in range(2,nx-2):previous[z,x]=2*q[z,x]/den[z,x]+lap(weighted,z,x,ih2)+b[z,x]*future[z,x]
        future,q,previous=q,previous,future
    return g,gw

class Grid:
    def __init__(self,fac,shots=(5,14,24),receivers=None):
        self.fac=fac;self.nz=29*fac+1;self.nx=39*fac+1;self.N=self.nz*self.nx;self.a=10*fac;self.h=10/fac;self.dt=.0015/fac;self.nt=209*fac+1;self.ts=np.arange(12,210,3)*fac;self.shots=shots
        self.rz=(np.linspace(3,26,10).astype(int) if receivers is None else np.array(receivers))*fac+self.a;self.sx=3*fac+self.a;self.rx=36*fac+self.a
        z,x=np.indices((self.nz+2*self.a,self.nx+2*self.a));a=self.a
        self.sig=(-3*2600*np.log(1e-6)/200)*((np.maximum(0,np.maximum(a-x,x-(self.nx+a-1)))/a)**2+(np.maximum(0,np.maximum(a-z,z-(self.nz+a-1)))/a)**2)
        self.block=(np.arange(self.nz)*5//self.nz)[:,None]*10+(np.arange(self.nx)*10//self.nx)[None,:]
        self.fold=(np.clip(np.arange(self.nz+2*a)-a,0,self.nz-1)[:,None]*self.nx+np.clip(np.arange(self.nx+2*a)-a,0,self.nx-1)[None,:]).ravel()
    def wave(self,ab):
        f=25+3*ab[0];tau0=.004*ab[1];tt=np.arange(self.nt)*self.dt-.04-tau0;t=np.pi*f*tt;e=np.exp(-t*t);w=(1-2*t*t)*e;der=(4*t**3-6*t)*e
        return w,np.column_stack((der*np.pi*3*tt,der*(-np.pi*f*.004)))
    def expand(self,p):return p[:-2][self.block] if len(p)==52 else p[:-2].reshape(self.nz,self.nx)
    def predict(self,p,shots=None,need=False):
        m=self.expand(p);v=np.pad(m*1000,self.a,mode='edge');w,dw=self.wave(p[-2:]);ds=[];ss=[]
        for z in self.shots if shots is None else shots:
            d,s=forward(v,w,z*self.fac+self.a,self.sx,self.rz,self.rx,self.dt,self.h,self.sig,self.fac,need);ds.append(d[self.ts].T);ss.append(s)
        return np.array(ds),v,ss,dw
    def grad(self,p,v,ss,dw,g):
        gg=np.zeros_like(v);gw=np.zeros(self.nt)
        for z,s,a in zip(self.shots,ss,g):
            r=np.zeros((self.nt,len(self.rz)));r[self.ts]=a.T;g1,g2=adjoint(v,s,r,z*self.fac+self.a,self.sx,self.rz,self.rx,self.dt,self.h,self.sig,self.fac);gg+=g1;gw+=g2
        fold=1000*np.bincount(self.fold,weights=gg.ravel(),minlength=self.N)
        if len(p)==52:fold=np.bincount(self.block.ravel(),weights=fold,minlength=50)
        return np.r_[fold,gw@dw]
