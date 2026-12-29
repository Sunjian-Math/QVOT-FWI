"""Proposed quotient graph data fidelity.

Frozen observed graph with independent shot, receiver, time and sign-channel
conductances. Pure CPU implementation from the sealed smaller-case source.
The large Marmousi production path retains its native matrix-free FP64 solve.
Rho lift and pullback are the first-paper frozen core, not a nonlinear
geodesic Wasserstein solver.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from ._common import finite_array, positive_weights, inputs, source_files as _sources

NAME = "QVOT"

def source_files(case_root, *, verify=True):
    return _sources(case_root, NAME, verify=verify)


def lift(y, eps=0.15, omega=None):
    y=finite_array(y,name='signal').ravel(); n=y.size
    if not np.any(y!=0): raise ValueError('scale-invariant lift requires a nonzero signal.')
    if not np.isfinite(eps) or eps<=0: raise ValueError('eps must be finite and positive.')
    omega=positive_weights(omega,n); Mw=omega.sum()
    s2=(omega*y*y).sum()/Mw
    r=np.sqrt(y*y + eps*eps*s2)
    Z=(omega*r).sum()
    # Rationalization avoids cancellation in the smaller species when eps is small.
    large=r+np.abs(y)
    small=(eps*eps*s2)/large
    qp=0.5*omega*np.where(y>=0,large,small)
    qm=0.5*omega*np.where(y>=0,small,large)
    rho=np.r_[qp,qm]/Z
    return rho, (r,Z,s2,omega)


def jt_eta(y, eta, eps=0.15, omega=None):
    y=finite_array(y,name='signal').ravel(); n=y.size
    eta=finite_array(eta,name='eta').ravel()
    if eta.size != 2*n: raise ValueError('eta must have exactly twice the signal length.')
    rho,(r,Z,s2,omega)=lift(y,eps,omega)
    ep=eta[:n]; em=eta[n:]
    cp=ep@rho[:n] + em@rho[n:]
    wt=omega*(ep+em-2*cp)/(2*Z)
    beta=eps*eps/omega.sum()
    term1=omega*(ep-em)/(2*Z)
    term2=wt*(y/r)
    term3=beta*(omega*y)*((1/r)@wt)
    return term1+term2+term3


def frozen_objective_grad(y, setup):
    y=finite_array(y,name='predicted').ravel()
    if y.size != np.asarray(setup['d']).size: raise ValueError('prediction size must match the fitted observation.')
    rho,_=lift(y,setup['eps'])
    dr=rho-setup['rho_d']; b=dr-dr.mean(); xr=setup['solver'](b[:-1]); eta=np.r_[xr,0.0]; eta-=eta.mean()
    val=0.5*float(dr@eta)
    gy=jt_eta(y,eta,setup['eps'])
    return val,gy


def setup(observed, *, eps, graph_weights, cross_weight):
    """Prepare the actual anisotropically weighted observation-frozen graph.

    Do not substitute qvvw2.core.frozen_setup defaults: the time/receiver
    weights of the archived experiments are different.
    """
    d = inputs(observed)
    w = np.asarray(graph_weights, dtype=float)
    if w.shape != (3,) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Three positive finite shot/receiver/time weights required")
    if not np.isfinite(eps) or eps <= 0 or not np.isfinite(cross_weight) or cross_weight <= 0:
        raise ValueError("Positive finite epsilon and cross-channel weight required")
    cfg = dict(eps=float(eps), graph_weights=w, cross_weight=float(cross_weight))
    N=d.size;ix=np.arange(N).reshape(d.shape);rho,_=lift(d.ravel(),eps=cfg["eps"])
    ia=[];ja=[];wa=[]
    for axis,weight in enumerate(cfg["graph_weights"]):
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        ii=ix[tuple(left)].ravel();jj=ix[tuple(right)].ravel()
        ia.extend([ii,ii+N]);ja.extend([jj,jj+N]);wa.extend([np.full(ii.size,weight),np.full(ii.size,weight)])
    ia.append(np.arange(N));ja.append(np.arange(N,2*N));wa.append(np.full(N,cfg["cross_weight"]))
    ii=np.concatenate(ia);jj=np.concatenate(ja);ww=np.concatenate(wa)*.5*(rho[ii]+rho[jj])
    diag=np.bincount(np.r_[ii,jj],weights=np.r_[ww,ww],minlength=2*N);kk=np.arange(2*N)
    B=sparse.coo_matrix((np.r_[-ww,-ww,diag],(np.r_[ii,jj,kk],np.r_[jj,ii,kk])),shape=(2*N,2*N)).tocsr()
    assert np.all(ww>0) and np.max(np.abs(np.asarray(B.sum(axis=1))))<1e-12
    solve=factorized(B[:-1,:-1].tocsc())
    ref=dict(d=d.ravel(),rho_d=rho,B=B,eps=cfg["eps"],shape=d.shape,solver=solve)
    return ref


def evaluate(predicted, prepared):
    """Return raw graph energy and waveform derivative shaped like predicted."""
    a = np.asarray(predicted)
    f, grad = frozen_objective_grad(a.ravel(), prepared)
    return float(f), np.asarray(grad).reshape(a.shape)


def create(observed, *, eps, graph_weights, cross_weight):
    ref = setup(observed, eps=eps, graph_weights=graph_weights, cross_weight=cross_weight)
    return lambda predicted: evaluate(predicted, ref)
