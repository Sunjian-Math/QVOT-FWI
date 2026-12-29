import numpy as np
# Exact CPU reference function bodies extracted from the frozen R311 stencil; no GPU code run.

def lap(u,h):
    a=u[...,2:-2,2:-2]
    return ((4/3)*(u[...,1:-3,2:-2]+u[...,3:-1,2:-2]+u[...,2:-2,1:-3]+u[...,2:-2,3:-1]-4*a)-(1/12)*(u[...,:-4,2:-2]+u[...,4:,2:-2]+u[...,2:-2,:-4]+u[...,2:-2,4:]-4*a))/(h*h)

def geometry(fac=3):
    nz,nx=29*fac+1,39*fac+1;a=10*fac;dt=.0015/fac;h=10/fac;nt=209*fac+1
    z,x=np.indices((nz+2*a,nx+2*a));sig=(-3*2600*np.log(1e-6)/200)*((np.maximum(0,np.maximum(a-x,x-(nx+a-1)))/a)**2+(np.maximum(0,np.maximum(a-z,z-(nz+a-1)))/a)**2)
    return nz,nx,a,dt,h,nt,sig,np.array([4,9,14,19,24])*fac+a,3*fac+a,np.arange(2,29,2)*fac+a,36*fac+a,np.arange(12,210,3)*fac

def wave(ab):
    f=25+3*ab[0];tau=.004*ab[1];tt=np.arange(nt)*dt-.04-tau;t=np.pi*f*tt;e=np.exp(-t*t);w=(1-2*t*t)*e;der=(4*t**3-6*t)*e
    return w,np.column_stack((der*np.pi*3*tt,der*(-np.pi*f*.004)))

def cpu_forward(v,w,shot,need=True):
    prev=np.zeros_like(v);cur=prev.copy();nxt=prev.copy();s=np.zeros((nt-1,*v.shape)) if need else None;d=np.zeros((nt,len(rz)));den=1+sig*dt;b=1-sig*dt;scale=v*v*dt*dt;I=np.s_[2:-2,2:-2]
    for it in range(nt-1):
        L=lap(cur,h);nxt[I]=(2*cur[I]-b[I]*prev[I]+scale[I]*L)/den[I]
        nxt[shot,sx]+=scale[shot,sx]*w[it]*fac**2
        if need:
            s[it][I]=2*v[I]*dt*dt*L/den[I]
            s[it,shot,sx]+=2*v[shot,sx]*dt*dt*w[it]*fac**2
        d[it+1]=nxt[rz,rx];prev,cur,nxt=cur,nxt,prev
    return d,s
