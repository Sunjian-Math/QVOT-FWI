"""R200 opt-in exact FP64 execution variants. Never modify archived source.
Graph captures the existing PyTorch recurrence, not a different PDE.
"""
import weakref
import numpy as np
import torch
import cuda_common as cu

class LazyCache(cu.Cache):
    def __init__(self,S,V,shots):
        super().__init__()
        self.device_S=S; self.V=V; self.shots=tuple(shots); self.loaded=False
    def _load(self):
        if not self.loaded:
            a=cu.gate.host(self.device_S)
            list.extend(self,(np.ascontiguousarray(a[:,k]) for k in range(len(self.shots))))
            self.loaded=True
    def __len__(self):return len(self.shots)
    def __iter__(self):self._load();return list.__iter__(self)
    def __getitem__(self,i):self._load();return list.__getitem__(self,i)
    def __reversed__(self):self._load();return list.__reversed__(self)
    def copy(self):self._load();return list.copy(self)

class Graph:
    def __init__(self,fn,args,borrow_index=None):
        self.borrow_index=borrow_index
        self.x=[a if i==borrow_index else torch.empty_like(a) for i,a in enumerate(args)]
        for i,(x,a) in enumerate(zip(self.x,args)):
            if i!=borrow_index:x.copy_(a)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):tmp=fn(*self.x);del tmp
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g,stream=stream):
            self.y=fn(*self.x)
        torch.cuda.synchronize()
    def replay(self,args,clone=True):
        for i,(x,a) in enumerate(zip(self.x,args)):
            if i==self.borrow_index:
                assert x.data_ptr()==a.data_ptr()
            else:
                x.copy_(a)
        self.g.replay()
        if clone:return tuple(z.clone() if z is not None else None for z in self.y)
        return self.y

def install(mode):
    assert mode in ("baseline","lazy","graph","lazy_graph","lazy_graph_borrow")
    if mode=="baseline":return lambda:None
    old_predict=cu._predict;old_activate=cu.activate
    wrapped={}
    if "lazy" in mode:
        def predict(g,p,shots=None,need=False):
            shots=g.shots if shots is None else shots
            gpu=cu.activate(g,shots)
            v=np.pad(g.expand(p)*1000,g.a,mode="edge");w,dw=g.wave(p[-2:]);V=gpu.to(v)
            dd,S=gpu.forward(V,gpu.to(w),need)
            cache=LazyCache(S,V,shots) if need else cu.Cache()
            return cu.gate.sample(cu.gate.host(dd)),v,cache,dw
        cu._predict=predict
    if "graph" in mode:
        borrow=mode=="lazy_graph_borrow"
        def activate(g,shots):
            gpu=old_activate(g,shots)
            if id(gpu) in wrapped:return gpu
            fwd,adj=gpu.forward,gpu.adjoint;graphs={};active_view=[None]
            def forward(v,w,need=True):
                # If an earlier caller still holds a view of the static sensitivity,
                # do not overwrite it. Fall back to the original recurrence.
                if borrow and need and active_view[0] is not None and active_view[0]() is not None:
                    return fwd(v,w,need)
                key=("forward",bool(need),tuple(v.shape),tuple(w.shape))
                if key not in graphs:graphs[key]=Graph(lambda a,b:fwd(a,b,need),(v,w))
                if not borrow or not need:return graphs[key].replay((v,w))
                dd,S=graphs[key].replay((v,w),clone=False)
                view=S.view_as(S)
                active_view[0]=weakref.ref(view)
                return dd.clone(),view
            def adjoint(v,S,r):
                # For a borrowed forward sensitivity, capture adjoint reading that
                # exact persistent buffer. Other caches use original adjoint.
                if borrow:
                    keyf=("forward",True,tuple(v.shape),(r.shape[0],))
                    fg=graphs.get(keyf)
                    if fg is None or fg.y[1].data_ptr()!=S.data_ptr():return adj(v,S,r)
                    key=("adjoint_borrow",tuple(v.shape),tuple(S.shape),tuple(r.shape),S.data_ptr())
                    if key not in graphs:graphs[key]=Graph(adj,(v,fg.y[1],r),borrow_index=1)
                    return graphs[key].replay((v,S,r))
                key=("adjoint",tuple(v.shape),tuple(S.shape),tuple(r.shape))
                if key not in graphs:graphs[key]=Graph(adj,(v,S,r))
                return graphs[key].replay((v,S,r))
            gpu.forward=forward;gpu.adjoint=adjoint
            wrapped[id(gpu)]=(gpu,fwd,adj,graphs)
            return gpu
        cu.activate=activate
    def restore():
        cu._predict=old_predict;cu.activate=old_activate
        torch.cuda.synchronize()
        for gpu,fwd,adj,graphs in wrapped.values():
            gpu.forward=fwd;gpu.adjoint=adj;graphs.clear()
        wrapped.clear()
    return restore
