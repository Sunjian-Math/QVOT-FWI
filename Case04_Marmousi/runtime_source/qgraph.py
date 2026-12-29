"""R317: joint two-species, shot-coupled Q-vvW2.
Array order [source in physical order,receiver,time]. All graph arithmetic is FP64.
NumPy backend for direct tests; Torch CUDA for the registered inversion.
"""
import numpy as np, math, time

class JointGraph:
    def __init__(self,d,eps=2.4,q=(.25,.2,1.,8.)):
        self.shape=tuple(d.shape)
        assert len(d.shape)==3 and min(d.shape)>=2
        self.n=math.prod(self.shape)
        self.m=2*self.n
        self.s=(2,)+self.shape
        self.eps=float(eps);self.q=tuple(q)
        assert self.eps>0 and min(q)>0 and len(q)==4
        self.cuda=not isinstance(d,np.ndarray)
        if self.cuda:
            import torch
            self.xp=torch
            assert d.dtype==torch.float64 and d.is_cuda and not d.requires_grad
        else:
            self.xp=np
            assert d.dtype==np.float64 and np.isfinite(d).all()
        xp=self.xp
        self.device=d.device if self.cuda else None
        self.rho=self.lift(d)[0]
        self.edges=[];self.D={}
        self.lam=self.const(np.zeros((1,1,1,1),dtype=np.float64))
        diag=xp.zeros_like(self.rho)
        for ax,(n,qax) in enumerate(zip(self.s,self.q)):
            u=[slice(None)]*4;v=u.copy()
            u[ax]=slice(None,-1);v[ax]=slice(1,None)
            u,v=tuple(u),tuple(v)
            w=(self.rho[u]+self.rho[v])*(.5*qax*self.m)
            assert float(w.min())>0
            self.edges.append((u,v,w))
            diag[u]+=w;diag[v]+=w
            a=np.arange(n,dtype=np.float64)*np.pi/(2*n)
            shape=[1]*4;shape[ax]=n
            self.lam=self.lam+self.const((4*qax*np.sin(a)**2).reshape(shape))
            order=np.r_[np.arange(0,n,2),np.arange(1,n,2)[::-1]]
            # DCT-II via even/odd-permuted FFT and its exact inverse.
            self.D[ax]=(self.const(order),self.const(np.argsort(order)),self.const(np.exp(-1j*a)))
        self.lam[0,0,0,0]=np.inf;self.lam=1./self.lam
        self.J=.75/diag

    def const(self,z):
        return self.xp.as_tensor(z,device=self.device) if self.cuda else z

    def lift(self,y):
        xp=self.xp
        k=(y*y).mean()*self.eps**2
        assert float(k)>0 and math.isfinite(float(k))
        r=xp.sqrt(y*y+k);Z=r.sum()
        a=r+xp.abs(y);b=k/a
        rho=xp.stack((xp.where(y>=0,a,b),xp.where(y>=0,b,a)))/(2*Z)
        return rho,r,Z

    def jt(self,y,rho,r,Z,eta):
        cp=(rho*eta).sum()
        w=(eta[0]+eta[1]-2*cp)/(2*Z)
        return (eta[0]-eta[1])/(2*Z)+w*y/r+(self.eps**2/self.n)*y*(w/r).sum()

    def apply(self,z):
        out=self.xp.zeros_like(z)
        for u,v,w in self.edges:
            flux=w*(z[u]-z[v])
            out[u]+=flux
            out[v]-=flux
        return out

    def transform(self,x,axis,inv=False):
        xp=self.xp
        order,undo,p=self.D[axis]
        if axis==0:
            z=xp.stack((x[0]+x[1],x[0]-x[1]))
            return z*.5 if inv else z
        x=x.swapaxes(axis,-1)
        if inv:
            z=xp.empty_like(x)
            z[...,0]=0
            z[...,1:]=xp.flip(x[...,1:],(-1,))
            a=xp.fft.ifft((x-1j*z)*p.conj()).real
            v=a[...,undo]
        else:v=(xp.fft.fft(x[...,order])*p).real
        return v.swapaxes(axis,-1)

    def spectral(self,x):
        for ax in (3,2,1,0):x=self.transform(x,ax)
        x=x*self.lam
        for ax in (0,1,2,3):x=self.transform(x,ax,True)
        return x

    def pre(self,x):
        # Symmetric weighted Jacobi pre/post; DCT is a preconditioner only.
        z=self.J*x
        z+=.3*self.spectral(x-self.apply(z))
        z+=self.J*(x-self.apply(z))
        return z-z.mean()

    def difference(self,yp,ym,tol=1e-9,limit=600):
        # Exact polarization of the frozen quadratic after both nonlinear lifts.
        assert tuple(yp.shape)==tuple(ym.shape)==self.shape
        rp=self.lift(yp)[0];rm=self.lift(ym)[0]
        b=.5*(rp+rm)-self.rho
        b-=b.mean();b*=self.m
        if float((b*b).sum())==0:return 0.,dict(iterations=0,residual=0.)
        eta,it,res=self.inverse(b,tol,limit)
        return float(((rp-rm)*eta).sum()),dict(iterations=it,residual=res)

    def solve(self,y,tol=1e-9,limit=600):
        assert tuple(y.shape)==self.shape and y.dtype==self.xp.float64
        xp=self.xp
        rho,r,Z=self.lift(y)
        b=rho-self.rho;b-=b.mean();b*=self.m
        if float((b*b).sum())==0:return 0.,xp.zeros_like(y),dict(iterations=0,residual=0.,scale=0.)
        eta,it,achieved=self.inverse(b,tol,limit)
        obj=float((b*eta).sum())/(2*self.m)
        g=self.jt(y,rho,r,Z,eta)
        scale=abs(float((g*y).sum()))/max(abs(obj),1e-30)
        assert obj>0 and math.isfinite(obj) and scale<=1e-6
        return obj,g,dict(iterations=it,residual=achieved,scale=scale)
    def inverse(self,b,tol,limit):
        xp=self.xp
        b2=(b*b).sum()
        eta=xp.zeros_like(b)
        rem=b.clone() if self.cuda else b.copy()
        z=self.pre(rem)
        p=z;delta=(rem*z).sum()
        converged=False
        for it in range(1,limit+1):
            a=self.apply(p)
            den=(p*a).sum()
            alpha=delta/den
            eta+=alpha*p;rem-=alpha*a
            if it%4==0 or it==limit:
                rel=math.sqrt(float((rem*rem).sum()/b2))
                if not math.isfinite(rel) or float(den)<=0:
                    raise ArithmeticError(("PCG nonpositive or nonfinite",rel,it))
                if rel<=tol:
                    eta-=eta.mean()
                    actual=self.apply(eta)-b
                    achieved=math.sqrt(float((actual*actual).sum()/b2))
                    if achieved<=tol:
                        converged=True;break
                    rem=-actual;rem-=rem.mean()
                    p=self.pre(rem);delta=(rem*p).sum()
                    continue
            z=self.pre(rem)
            delta1=(rem*z).sum()
            p=z+(delta1/delta)*p
            delta=delta1
        if not converged:raise ArithmeticError(("PCG failed to reach true residual",it,rel))
        eta-=eta.mean()
        return eta,it,achieved
