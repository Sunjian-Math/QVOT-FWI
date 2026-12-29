"""R72 original driver: only replace PDE prediction/adjoint/tangent; no change to R72 optimization.
GPU gate is the previously frozen R132 CUDA implementation; host-side transport and PCG unchanged.
"""
import os,sys,json,time,importlib.util,inspect
from pathlib import Path
import numpy as np
import torch
ROOT=Path(os.environ['R137_ROOT']).resolve()
BASE=ROOT/'base'
HIST=ROOT/'historical'
ORIG=HIST/'R72_circle_gn/run.py'
OUT=Path(os.environ['R136_OUT']).resolve();OUT.mkdir(parents=True,exist_ok=True)
assert torch.cuda.is_available(), 'CUDA required, no CPU fallback'
sys.path[:0]=[str(BASE/'work41/r19/package'),str(BASE/'work41/r19/package/synthetic'),str(HIST/'R68_circle')]
# r08 dependencies import the historical synthetic/run.py by name; preserve that module identity.
import r08
spec=importlib.util.spec_from_file_location('r132_cuda_gate',os.environ['R132_GATE'])
gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
cpu_predict=r08.Grid.predict;cpu_grad=r08.Grid.grad
class Cache(list):
    pass

def activate(g,shots):
    shots=tuple(shots)
    gate.fac=g.fac;gate.nz=g.nz;gate.nx=g.nx;gate.a=g.a;gate.dt=g.dt;gate.h=g.h;gate.nt=g.nt;gate.sig=g.sig
    gate.sz=np.asarray(shots)*g.fac+g.a;gate.sx=g.sx;gate.rz=g.rz;gate.rx=g.rx;gate.ts=g.ts
    if not hasattr(g,'_cuda_instances'):g._cuda_instances={}
    if shots not in g._cuda_instances:g._cuda_instances[shots]=gate.GPU()
    return g._cuda_instances[shots]

def _predict(g,p,shots=None,need=False):
    shots=g.shots if shots is None else shots
    gpu=activate(g,shots)
    v=np.pad(g.expand(p)*1000,g.a,mode='edge');w,dw=g.wave(p[-2:]);V=gpu.to(v)
    dd,S=gpu.forward(V,gpu.to(w),need)
    # Historical R72 computes illumination as a sum of NumPy einsums on the host.
    # Preserve this calculation and its order; cache the device sensitivity separately.
    cache=Cache()
    if need:
        host_s=gate.host(S)
        cache.extend(np.ascontiguousarray(host_s[:,k]) for k in range(len(shots)))
        cache.device_S=S;cache.V=V;cache.shots=tuple(shots)
    return gate.sample(gate.host(dd)),v,cache,dw

def _grad(g,p,v,ss,dw,a):
    assert ss.shots==tuple(g.shots)
    gpu=activate(g,ss.shots);rr=np.zeros((g.nt,len(ss.shots),len(g.rz)))
    rr[g.ts]=a.transpose(2,0,1)
    gg,gw=gpu.adjoint(ss.V,ss.device_S,gpu.to(rr))
    fold=1000*np.bincount(g.fold,weights=gate.host(gg).ravel(),minlength=g.N)
    if len(p)==52:fold=np.bincount(g.block.ravel(),weights=fold,minlength=50)
    return np.r_[fold,gate.host(gw)@dw]

# Count actual shot propagations, including calibrations, rejected trial evaluations, reporting.
import atexit, collections
COUNTS=collections.Counter(); START=time.monotonic(); PHASE=os.getenv('R137_PHASE','setup')
def record(kind,g,shots):
    COUNTS[f'{PHASE}|grid{g.fac}|{kind}|batch']+=1
    COUNTS[f'{PHASE}|grid{g.fac}|{kind}|shots']+=len(shots)
def predict(g,p,shots=None,need=False):
    record('forward',g,g.shots if shots is None else shots)
    return _predict(g,p,shots,need)
def grad(g,p,v,ss,dw,a):
    record('adjoint',g,ss.shots)
    return _grad(g,p,v,ss,dw,a)
def report():
    name=os.environ['R137_LEDGER_NAME']
    (OUT/f'{name}_pde_counts.json').write_text(json.dumps(dict(counts=dict(COUNTS),elapsed_wall_seconds=time.monotonic()-START),indent=2))
atexit.register(report)
r08.Grid.predict=predict;r08.Grid.grad=grad
