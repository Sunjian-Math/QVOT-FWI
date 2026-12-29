"""Candidate GPU launcher for the shared FP64 native-grid acoustic cell backend.
The CUDA path must earn its own runtime/gradient gates; no native FP32 fallback.
"""
import ctypes as ct
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import pad

NZ,NX,NT,NR=249,789,2000,200
PHYS=(141,681)
CHUNK=128
PML_PAD=54
MAX_BATCH=8
STATES=9

def workspace_persistent_bytes(shots,rhs,chunk=CHUNK):
    assert 1<=shots<=MAX_BATCH and 1<=rhs<=2 and 1<=chunk<=NT
    cells=NZ*NX
    n=cells*shots
    ck=(NT+chunk-1)//chunk
    # Exactly the allocated checkpoint, replay, wave state, dual/aux and
    # gradient tensors. Context, data arrays, FFT, PyTorch allocator overhead
    # and the independent reference operator are deliberately not included.
    parts={"checkpoint":ck*STATES*n*8,"replay":chunk*n*8,"state":STATES*n*8,
           "dual_and_aux":12*rhs*n*8,"gradient":rhs*n*8}
    return parts,sum(parts.values())

class ExactFP64Acoustic:
    def __init__(self,path,cpx,source,src,receivers,torch_device="cuda",chunk=CHUNK):
        self.path=Path(path)
        self.device=torch.device(torch_device)
        assert self.device.type=="cuda" and torch.cuda.is_available()
        self.chunk=int(chunk)
        assert self.chunk==CHUNK
        s=np.asarray(src);r=np.asarray(receivers)
        assert r.shape==(len(s),NR,2) and s.shape[1]==2
        assert np.array_equal(r,np.repeat(r[:1],len(r),axis=0))
        assert (s[:,1]+PML_PAD==56).all() and (r[:,:,1]+PML_PAD==58).all()
        ix=r[0,:,0]+PML_PAD
        assert len(set(ix.tolist()))==NR and ((ix>=4)&(ix<NX-4)).all()
        assert ((s[:,0]+PML_PAD>=4)&(s[:,0]+PML_PAD<NX-4)).all()
        rxmap=np.full(NX,-1,dtype='i');rxmap[ix]=np.arange(NR,dtype='i')
        self.s=torch.as_tensor(s[:,0]+PML_PAD,dtype=torch.int32,device=self.device).contiguous()
        self.rx=torch.as_tensor(rxmap,dtype=torch.int32,device=self.device)
        self.src=torch.as_tensor(source,dtype=torch.float64,device=self.device).reshape(-1).contiguous()
        self.cp=torch.as_tensor(cpx,dtype=torch.float64,device=self.device).reshape(-1).contiguous()
        assert self.src.shape==(NT,) and self.cp.shape==(3*NZ+3*NX,)
        assert torch.isfinite(self.src).all() and torch.isfinite(self.cp).all()
        self.lib=self.module=self.kernels=None
        self.compile()

    def compile(self):
        from ctypes import c_void_p as P,byref as ref
        assert self.kernels is None
        # Force the PyTorch device context to exist before loading PTX.
        torch.cuda.current_stream(self.device)
        cp=Path(torch.__file__).resolve().parents[1]/"nvidia"/"cuda_nvrtc"/"lib"/"libnvrtc.so.12"
        rtc=ct.CDLL(str(cp) if cp.exists() else "libnvrtc.so.12")
        d=ct.CDLL("libcuda.so.1")
        self.lib=d
        prog=P()
        assert rtc.nvrtcCreateProgram(ref(prog),self.path.read_bytes(),b"same_grid_fp64.cu",0,None,None)==0
        major,minor=torch.cuda.get_device_capability(self.device)
        flags=(ct.c_char_p*3)(f"--gpu-architecture=compute_{min(major*10+minor,90)}".encode(),
                              b"--std=c++17",b"--fmad=false")
        code=rtc.nvrtcCompileProgram(prog,len(flags),flags)
        n=ct.c_size_t()
        assert rtc.nvrtcGetProgramLogSize(prog,ref(n))==0
        log=ct.create_string_buffer(n.value)
        assert rtc.nvrtcGetProgramLog(prog,log)==0
        if code!=0:
            rtc.nvrtcDestroyProgram(ref(prog))
            raise ArithmeticError(log.value.decode(errors="replace"))
        assert rtc.nvrtcGetPTXSize(prog,ref(n))==0
        ptx=ct.create_string_buffer(n.value)
        assert rtc.nvrtcGetPTX(prog,ptx)==0 and rtc.nvrtcDestroyProgram(ref(prog))==0
        self.module=P()
        assert d.cuModuleLoadData(ref(self.module),ptx)==0
        self.kernels={}
        for key in ("primal","reverse_prepare","reverse_step","gradient_finish"):
            h=P()
            assert d.cuModuleGetFunction(ref(h),self.module,key.encode())==0
            self.kernels[key]=h

    def close(self):
        if self.module is not None:
            torch.cuda.synchronize(self.device)
            assert self.lib.cuModuleUnload(self.module)==0
            self.module=self.kernels=None

    def __enter__(self):return self
    def __exit__(self,*_):self.close()

    def _args(self,items):
        out=[]
        for x in items:
            if x is None:out.append(ct.c_void_p())
            elif isinstance(x,torch.Tensor):
                assert x.is_cuda and x.is_contiguous()
                out.append(ct.c_void_p(x.data_ptr()))
            elif isinstance(x,ct.c_int):out.append(x)
            else:out.append(ct.c_int(x))
        return out,(ct.c_void_p*len(out))(*(ct.addressof(z) for z in out))

    def _launch(self,k,n,m,stream):
        code=self.lib.cuLaunchKernel(self.kernels[k],(n+255)//256,1,1,256,1,1,0,stream,m,None)
        if code!=0:raise ArithmeticError((k,code))

    def _safe(self,x):
        assert x.shape==PHYS and x.dtype==torch.float64 and x.is_cuda and torch.isfinite(x).all()
        assert float(x.min())>0 and float(x.max())*.002/25.<.5
        return pad(x[None,None],(PML_PAD,)*4,mode="replicate").flatten().contiguous()
    
    def _guard(self):
        free,_=torch.cuda.mem_get_info(self.device)
        assert free>=12*(1<<30) and torch.cuda.max_memory_reserved(self.device)<=10*(1<<30),"FP64 workspace threshold; no fallback"

    def _group(self,v,ids,cot):
        B=len(ids);assert 1<=B<=MAX_BATCH
        self._guard()
        sx=self.s[ids].contiguous()
        n=B*NZ*NX
        state=torch.zeros((STATES,n),dtype=torch.float64,device=self.device)
        yu=torch.full((B,NT,NR,1),float("nan"),dtype=torch.float64,device=self.device)
        wd=torch.cuda.current_stream(self.device);stream=ct.c_void_p(wd.cuda_stream)
        t=ct.c_int()
        if cot is None:
            _,K=self._args((state,v,self.cp,self.src,sx,self.rx,yu,None,0,t,n))
            for i in range(NT):
                t.value=i;self._launch("primal",n,K,stream)
            assert torch.isfinite(yu).all()
            self._guard()
            return yu
        assert cot.shape[1:]==(B,NT,NR,1) and cot.dtype==torch.float64 and torch.isfinite(cot).all()
        nrhs=len(cot);shape,nbytes=workspace_persistent_bytes(B,nrhs,self.chunk);m=nrhs*n
        free,_=torch.cuda.mem_get_info(self.device)
        assert free>=nbytes+round(12*(1<<30)),"insufficient verified VRAM headroom"
        groups=(NT+self.chunk-1)//self.chunk
        ck=torch.empty((groups,STATES,n),dtype=torch.float64,device=self.device)
        lifetime,K=self._args((state,v,self.cp,self.src,sx,self.rx,yu,None,0,t,n))
        for i in range(NT):
            if i%self.chunk==0:ck[i//self.chunk].copy_(state)
            t.value=i;self._launch("primal",n,K,stream)
        assert torch.isfinite(yu).all()
        W=torch.empty((self.chunk,n),dtype=torch.float64,device=self.device)
        adj=torch.zeros((6,m),dtype=torch.float64,device=self.device)
        work=torch.zeros_like(adj)
        g=torch.zeros(m,dtype=torch.float64,device=self.device)
        span=ct.c_int()
        life2,k2=self._args((state,v,self.cp,self.src,sx,self.rx,None,W,span,t,n))
        form,ka=self._args((adj,work,self.cp,t,n,nrhs))
        for j in reversed(range(groups)):
            lower=j*self.chunk
            end=min(NT,lower+self.chunk)
            state.copy_(ck[j])
            span.value=lower
            for i in range(lower,end):
                t.value=i;self._launch("primal",n,k2,stream)
            for i in range(end-1,lower-1,-1):
                t.value=i
                row=W[i-lower]
                local,kp=self._args((adj,work,g,v,self.cp,cot,row,self.rx,t,n,nrhs))
                self._launch("reverse_prepare",m,kp,stream)
                self._launch("reverse_step",m,ka,stream)
        life3,k3=self._args((g,v,m))
        self._launch("gradient_finish",m,k3,stream)
        h=g.reshape(nrhs,B,NZ,NX).sum(dim=1,dtype=torch.float64)
        h[:,54,:]+=h[:,:54,:].sum(dim=1)
        h[:,-55,:]+=h[:,-54:,:].sum(dim=1)
        h[:,:,54]+=h[:,:,:54].sum(dim=2)
        h[:,:,-55]+=h[:,:,-54:].sum(dim=2)
        yp=h[:,54:-54,54:-54].contiguous()
        assert yp.shape==(nrhs,)+PHYS and yp.dtype==torch.float64 and torch.isfinite(yp).all()
        self._guard()
        return yu,yp

    def predict(self,x,ids):
        v=self._safe(x)
        ids=np.asarray(ids,dtype=np.int64)
        assert len(ids)>0 and len(set(ids.tolist()))==len(ids)
        return torch.cat([self._group(v,ids[i:i+MAX_BATCH],None) for i in range(0,len(ids),MAX_BATCH)],dim=0)

    def value_receiver_pullback(self,x,ids,cot):
        """Cotangents are computed on the common *unscaled* joint data by the caller."""
        v=self._safe(x)
        ids=np.asarray(ids,dtype=np.int64)
        assert len(ids)>0 and len(set(ids.tolist()))==len(ids)
        assert cot.shape[1:]==(len(ids),NT,NR,1) and cot.is_cuda and cot.dtype==torch.float64
        q=[];grad=[]
        for i in range(0,len(ids),MAX_BATCH):
            y,g=self._group(v,ids[i:i+MAX_BATCH],cot[:,i:i+MAX_BATCH].contiguous())
            q.append(y);grad.append(g)
        return torch.cat(q,dim=0),torch.stack(grad).sum(dim=0,dtype=torch.float64)
