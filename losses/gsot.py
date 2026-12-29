"""Graph-space optimal transport (Métivier et al., 2019).

CPU data fidelity of the three smaller frozen cases. Constructor arguments
reify the acquisition globals in the original GraphLoss. Marmousi production
uses the original certified accelerated full-assignment implementation, not
this reference interface. Outer objective scaling and regularization belong
to the original replay drivers.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from ._common import inputs, source_files as _sources

NAME = "GSOT"

def source_files(case_root, *, verify=True):
    return _sources(case_root, NAME, verify=verify)


class GraphLoss:
    def __init__(self,cfg,d,y0,dt):
        RMS=float(np.sqrt(np.mean(d*d)))
        self.mode=cfg['norm'];self.tau=cfg['tau'];self.floor=1e-8*max(RMS,1e-30)
        self.target=self.normalize(d)[0].reshape(-1,d.shape[-1])
        init=self.normalize(y0)[0].reshape(self.target.shape)
        self.nt=d.shape[-1];t=np.arange(self.nt)*dt
        self.tc=(t[:,None]-t[None,:])**2
        A0=np.max(np.abs(init-self.target),axis=1)
        A0=np.maximum(A0,1e-12*max(float(np.max(np.abs(self.target))),1e-30))
        self.eta=(A0/self.tau)**2
    def normalize(self,y):
        if self.mode=='none':return y,None,None
        axis=None if self.mode=='global' else -1
        scale=np.sqrt(np.mean(y*y,axis=axis,keepdims=True)+self.floor**2)
        return y/scale,scale,axis
    def __call__(self,y):
        v,scale,axis=self.normalize(y)
        vv=v.reshape(self.target.shape);g=np.zeros_like(vv);f=0.
        for k in range(len(vv)):
            delta=vv[k,:,None]-self.target[k,None,:]
            cost=self.eta[k]*self.tc+delta**2
            ii,jj=linear_sum_assignment(cost)
            f+=cost[ii,jj].sum();g[k,ii]=delta[ii,jj]
        g=g.reshape(y.shape)/y.size
        if scale is not None:
            # Derivative of independent predicted RMS normalization, with floor.
            g=(g-v*np.mean(g*v,axis=axis,keepdims=True))/scale
        return .5*f/y.size,g


def create(observed, initial, dt, *, tau):
    """Build the raw tracewise exact-assignment objective for global RMS data."""
    d, y0 = inputs(observed, initial)
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(tau) or tau <= 0:
        raise ValueError("Positive finite dt and tau required")
    return GraphLoss(dict(norm="global", tau=float(tau)), d, y0, float(dt))
