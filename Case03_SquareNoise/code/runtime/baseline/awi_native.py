"""Reverse AWI, Warner & Guasch (2016), Eq. 4 & Appendix A/C.
Finite zero-padded convolution; 10% stabilization interpreted as .1 times zero-lag autocorrelation.
"""
import numpy as np
class ReverseAWI:
 def __init__(self,d,noise=.1):
  self.nt=n=d.shape[-1];self.lags=np.arange(-n+1,n);idx=np.arange(n)[:,None]-self.lags
  D=d.reshape(-1,n)[:,np.clip(idx,0,n-1)]*((idx>=0)&(idx<n));self.D=D
  lam=noise*np.sum(d.reshape(-1,n)**2,axis=1);assert np.all(lam>0);self.lam=lam
  A=D@D.transpose(0,2,1)+lam[:,None,None]*np.eye(n)
  self.B=np.linalg.solve(A,D).transpose(0,2,1);self.T2=np.exp(-(self.lags/(.05*n))**2);self.calls=0
 def __call__(self,y):
  self.calls+=1;v=y.reshape(-1,self.nt);w=(self.B@v[...,None])[...,0];den=np.sum(w*w,axis=1);assert np.all(den>0)
  f=.5*np.sum(self.T2*w*w,axis=1)/den;gw=(2*f[:,None]-self.T2)*w/den[:,None]
  a=(self.B.transpose(0,2,1)@gw[...,None])[...,0]/len(w)
  return .5-f.mean(),a.reshape(y.shape)
 def stationarity(self,y):
  v=y.reshape(-1,self.nt);w=(self.B@v[...,None])[...,0];Dt=self.D.transpose(0,2,1)
  res=(Dt@((self.D@w[...,None])[...,0]-v)[...,None])[...,0]+self.lam[:,None]*w
  return float(np.linalg.norm(res)/np.linalg.norm((Dt@v[...,None])[...,0]))
