"""CPU check only. Uses the same independent CPU recurrence saved in gpu_stencil_gate.py, not a fresh inversion."""
import ast,sys,os
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]
p=D/'code/gpu_stencil_gate.py'
all_src=p.read_text();tree=ast.parse(all_src);ns={'np':np}
for name in ('lap','geometry','wave','cpu_forward'):
 node=next(n for n in tree.body if getattr(n,'name','')==name)
 exec(ast.get_source_segment(all_src,node),ns)
fac=6;nz,nx,a,dt,h,nt,sig,_,__,___,____,ts=ns['geometry'](fac)
ns.update(nz=nz,nx=nx,a=a,dt=dt,h=h,nt=nt,sig=sig,sz=np.array([a+fac]),sx=np.array([19*fac+a]),rz=np.full(15,a+fac),rx=np.array(tuple(range(5,34,2)))*fac+a,ts=ts,fac=fac)
w,_=ns['wave'](np.array([0.,0.]))
files=np.load(D/'data/grid_diagnostic.npz')
for typ in ('truth','initial'):
 q=files[typ+'_parameters'];z=np.arange(29*fac+1)*10./fac;v=2.+.5*q[2]*(1+np.tanh((z-q[0])/5))+.5*q[3]*(1+np.tanh((z-q[1])/5));v=np.broadcast_to(v[:,None],(29*fac+1,39*fac+1)).copy()
 dd,_=ns['cpu_forward'](np.pad(v*1000,a,mode='edge'),w,a+fac,need=False)
 y=dd[ts].T[None,:,:];ref=files[typ+'_6'];e=float(np.linalg.norm(y-ref)/np.linalg.norm(ref)); print(typ, 'CPU-vs-original CUDA relative L2',e,'absolute max',np.max(abs(y-ref))); assert e<1e-12

