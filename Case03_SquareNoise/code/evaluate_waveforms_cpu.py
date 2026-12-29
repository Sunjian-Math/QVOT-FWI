#!/usr/bin/env python3
"""Read-only CPU forward of the exact archived model with the original R08/R68 and R132 stencils. No optimization or GPU."""
import ast,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'code/runtime'
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def hf(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def select(text,names,env,typ=ast.FunctionDef,cache=False):
    nodes=[a for a in ast.parse(text).body if isinstance(a,typ) and a.name in names]
    assert len(nodes)==len(names)
    for n in nodes:
        for d in getattr(n,'decorator_list',[]):
            if isinstance(d,ast.Call):
                for k in d.keywords:
                    if k.arg=='cache': k.value=ast.Constant(value=cache)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'<archived CPU recurrence>','exec'),env)
    return env

class CPUForward:
    def __init__(self):
        r08=SRC/'base/work41/r19/package/synthetic/r08.py'
        r68=SRC/'historical/R68_circle/param_refined.py'
        gate=SRC/'payload/gpu_stencil_gate.py'
        self.source_hashes={str(p.relative_to(SRC)):hf(p) for p in (r08,r68,gate)}
        assert list(self.source_hashes.values())==['a62819073bb47a209ab26f2119631cf0fec198f709507e7b3b77e75f380d3c90','7640453cc4461d75175c82315946ef464219df00daaf7feb43a65f5d839cea45','4a80918f4d165a5c40972c7a6495fbd3a3908a312c0eec1a488a50fd7c65bdd1']
        txt=r08.read_text();self.gate=gate.read_text()
        Grid=select(txt,{'Grid'},dict(np=np),ast.ClassDef)['Grid']
        self.grids={'training':Grid(3,(4,9,14,19,24),tuple(range(2,29,2))),
                    'held':Grid(3,(7,21),tuple(range(2,29))),
                    'test':Grid(3,(12,26),tuple(range(2,29)))}
        fine=self.grids['training'];par=Grid(2)
        assert fine.dt==.0005 and fine.nt==628 and len(fine.ts)==66 and par.N==4661
        code=r68.read_text().split('# Bilinear parameter-to-PDE map, with exact transpose pullback.')[1].split('def reg(')[0]
        env=dict(np=np,sparse=sparse,fine=fine,par=par);exec(compile(code,'<original linear projection>','exec'),env)
        self.exp=env['exp'];self.fast=None
        try:
            from numba import njit
            self.fast=select(txt,{'lap','forward'},dict(np=np,njit=njit))['forward']
        except Exception:
            pass
        self.backend='original_r08_cpu_numba' if self.fast is not None else 'original_r132_cpu_numpy'
    def waves(self,p,split):
        g=self.grids[split]
        z=self.exp(p);v=np.pad(g.expand(z)*1000,g.a,mode='edge');w,dw=g.wave(z[-2:])
        loc=select(self.gate,{'lap','cpu_forward'},dict(np=np,**{k:getattr(g,k) for k in ('fac','nt','dt','h','sig','sx','rz','rx')}))
        if self.fast is not None:
            try:
                out=np.stack([self.fast(v,w,int(s*g.fac+g.a),g.sx,g.rz,g.rx,g.dt,g.h,g.sig,g.fac,False)[0][g.ts].T for s in g.shots])
                assert np.isfinite(out).all()
                return out
            except Exception:
                self.fast=None;self.backend='original_r132_cpu_numpy'
        return np.stack([loc['cpu_forward'](v,w,int(s*g.fac+g.a),False)[0][g.ts].T for s in g.shots])
    def validate_archive(self,p,obs,arch):
        """Proof of parity against native GPU blind report on the *original* exact terminal parameters."""
        vals={}
        for sp,key in (('training','sparse'),('held','held'),('test','test')):
            expected=arch[sp+'_prediction'];np.testing.assert_array_equal(arch[sp+'_observation'],obs[key])
            a=self.waves(p,sp);err=float(np.linalg.norm(a-expected)/max(np.linalg.norm(expected),1e-30))
            if err>1e-10 and self.fast is not None:
                self.fast=None;self.backend='original_r132_cpu_numpy';a=self.waves(p,sp);err=float(np.linalg.norm(a-expected)/max(np.linalg.norm(expected),1e-30))
            assert err<=1e-10,(sp,err,self.backend)
            vals[sp]=err
        return vals
    def evaluate(self,p,obs):
        arrays={};scores={}
        for sp,key in (('training','sparse'),('held','held'),('test','test')):
            y=self.waves(p,sp);d=obs[key]
            assert y.shape==d.shape and np.isfinite(y).all()
            a,b=np.linalg.norm(y),np.linalg.norm(d);assert min(a,b)>0
            arrays[sp+'_prediction']=y
            scores[sp]=dict(raw_relative_l2=float(np.linalg.norm(y-d)/b),unit_normalized_relative=float(np.linalg.norm(y/a-d/b)),prediction_sha256=ah(y),observation_sha256=ah(d))
        return arrays,scores

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--method',required=True,choices=['NL2','GSOT','VUOT','QVOT']);p.add_argument('--case',required=True);args=p.parse_args()
    d=ROOT/'results'/args.method/args.case
    with np.load(d/'final_model.npz',allow_pickle=False) as f: params=f['p'].copy();step=int(f['step'])
    with np.load(ROOT/'data'/args.case/'controlled_observations.npz',allow_pickle=False) as o:obs={k:o[k].copy() for k in o.files}
    backend=CPUForward();pred,score=backend.evaluate(params,obs)
    receipt=json.loads((d/'waveform_cpu_receipt.json').read_text())
    assert step==receipt['step'] and ah(params[:4661])==receipt['model_sha256_native_km_s']
    with np.load(d/'waveforms_first_hit.npz',allow_pickle=False) as saved:
        for k,a in pred.items():
            b=saved[k];assert np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)<=1e-10,k
    print(json.dumps(dict(method=args.method,case=args.case,step=step,backend=backend.backend,metrics=score),indent=2))
if __name__=='__main__':main()
