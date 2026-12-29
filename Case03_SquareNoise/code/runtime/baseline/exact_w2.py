"""R39 exact solver and probability map, unchanged."""
import numpy as np
try:
 from numba import njit
except ImportError:
 # Author environment lacks Numba. Same exact arithmetic, pure Python fallback.
 def njit(**kwargs):
  return lambda f:f
@njit(cache=True)
def exact(a,b,t):
 n,m=a.shape;f=0.;grad=np.zeros_like(a)
 for k in range(n):
  A=np.cumsum(a[k]);B=np.cumsum(b[k]);A[-1]=1.;B[-1]=1.;i=0;j=0;lo=0.
  while i<m and j<m:
   hi=min(A[i],B[j]);f+=(hi-lo)*(t[i]-t[j])**2;lo=hi
   if A[i]<=B[j]:i+=1
   else:j+=1
  j=0
  for i in range(m-1):
   while j<m-1 and B[j]<A[i]:j+=1
   grad[k,i]=(t[i]-t[j])**2-(t[i+1]-t[j])**2
  for i in range(m-2,-1,-1):grad[k,i]+=grad[k,i+1]
 return f/n,grad/n
class OT:
 max_res=0.;max_iter=0
 def __init__(self,d,k,dt):
  self.k=k;self.nt=d.shape[-1];self.beta=1.5/np.max(np.abs(d));self.floor=(.05*np.sqrt(np.mean(d*d)))**2;self.t=np.linspace(0,1,self.nt);self.d=self.map(d)[0];self.eps=None
  if k.startswith(('rawot','sink')):
   self.eps=float(k.split('_')[-1]);self.C=(self.t[:,None]-self.t[None,:])**2;self.K=np.exp(-self.C/self.eps)
   if k.startswith('sink'):self.dd=self.solve(self.d,self.d)[0]
 def map(self,y):
  y=y.reshape(-1,self.nt)
  if self.k=='w2_square' or '_square_' in self.k:h=y*y+self.floor;dh=2*y
  else:
   x=self.beta*y;h=np.exp(x-x.max(axis=1,keepdims=True));dh=self.beta*h
  z=h.sum(axis=1,keepdims=True);return h/z,dh/z
 def solve(self,a,c):
  K=self.K;e=self.eps;v=np.ones_like(c)
  for it in range(4000):
   u=a/(v@K.T);v=c/(u@K)
   if it%10==0:
    res=np.max(np.sum(np.abs(u*(v@K.T)-a),axis=1))
    if res<2e-10:break
  if res>=2e-10:raise RuntimeError((self.k,it,res))
  OT.max_res=max(OT.max_res,res);OT.max_iter=max(OT.max_iter,it+1)
  fa=e*(np.log(u)-np.log(a));ga=e*(np.log(v)-np.log(c));val=np.sum(fa*a+ga*c,axis=1).mean()
  return val,fa/len(a),ga/len(a)
 def __call__(self,y):
  a,dh=self.map(y)
  if self.eps is None:f,g=exact(a,self.d,self.t)
  else:
   f,g,_=self.solve(a,self.d)
   if self.k.startswith('sink'):
    aa,ga,gb=self.solve(a,a);f-=.5*(aa+self.dd);g-=.5*(ga+gb)
  return f,((g-(g*a).sum(axis=1,keepdims=True))*dh).reshape(y.shape)
