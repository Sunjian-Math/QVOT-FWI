// Exact FP64 prototype of the documented SWEEP-v0.3.7 acoustic2d stencil.
// CUDA production entry points use one thread per active cell. The same cell
// functions compile as a standalone CPU reference for a checkpoint audit.
#if defined(__CUDACC__)
#define HD __device__ __forceinline__
#else
#define HD inline
#endif
using T=double;
static constexpr int Z=249,X=789,S=Z*X,NT=2000,NR=200;
static constexpr double dt=double(.002f);
static constexpr float c1=8.f/5.f, c2=-1.f/5.f, c3=8.f/315.f;
static constexpr float c4=((.5f*(205.f/72.f)-c1)-c2)-c3;
HD T tap(const T* u,int d){return (u[-d]-*u)+(u[d]-*u);}
template<int D> HD T lap(const T* u){return (c1*tap(u,D)+c2*tap(u,2*D)+c3*tap(u,3*D)+c4*tap(u,4*D))/625.;}
HD T stg(T q,T r,T s,T t){return ((4.f/5.f)*q+(-1.f/5.f)*r+(4.f/105.f)*s+(-1.f/280.f)*t)/25.;}
template<int D> HD T d1(const T* u){return stg(u[D]-u[-D],u[2*D]-u[-2*D],u[3*D]-u[-3*D],u[4*D]-u[-4*D]);}
HD bool cell(int x,int z){return x>=4&&x<X-4&&z>=4&&z<Z-4;}
template<int D,int L> HD T primal_axis(const T* u,const T* coeff,const T* psi,T* nxt,T* ze,int i){
    T l=lap<D>(u);
    if(i>=58&&i<L-58)return l;
    const T* a=coeff+i;
    T b=a[L],db=a[2*L],du=d1<D>(u);
    T dp=stg(a[1]*psi[D]-a[-1]*psi[-D],a[2]*psi[2*D]-a[-2]*psi[-2*D],
             a[3]*psi[3*D]-a[-3]*psi[-3*D],a[4]*psi[4*D]-a[-4]*psi[-4*D]);
    T tmp=((1.+b)*l+db*du)+dp;
    T w=(1.+b)*tmp+(*a)*(*ze);
    *nxt=b*du+(*a)*(*psi);
    *ze=b*tmp+(*a)*(*ze);
    return w;
}
HD void forward_cell(T* s,const T* v,const T* cp,const T* w,const int* sx,const int* rx,
                     T* observations,T* capture,int span,int t,int n,int j){
    if(j>=n)return;
    int b=j/S,k=j-b*S,z=k/X,x=k-z*X;
    if(!cell(x,z))return;
    T* addr=s+j;
    int p=t%2,o=t%3,i=(t+1)%3,jj=(t+2)%3;
    T* u=addr+i*n;
    T wx=primal_axis<1,X>(u,cp+3*Z,addr+(3+p)*n,addr+(4-p)*n,addr+7*n,x);
    T wz=primal_axis<X,Z>(u,cp,addr+(5+p)*n,addr+(6-p)*n,addr+8*n,z);
    T W=wx+wz,q=v[k],c=(q*q)*dt*dt;
    T qn=2.*(*u)-addr[o*n]+c*W;
    if(z==56&&x==sx[b])qn+=w[t];
    addr[jj*n]=qn;
    if(z==58&&rx[x]>=0&&observations)observations[(b*NT+t)*NR+rx[x]]=qn;
    if(capture)capture[(t-span)*n+j]=W;
}
template<int L>
HD void make_aux(T ev,const T* c,T* psi,T* ze,T* h,T* j,T* sm,int k){
    if(k>=58&&k<L-58){*sm=ev;*j=*h=0.;return;}
    const T* a=c+k;
    T b=a[L],db=a[2*L],ht=(1.+b)*ev+b*(*ze);
    *h=ht;*sm=(1.+b)*ht;*j=db*ht+b*(*psi);
    *ze=(*a)*(ev+*ze);
}
HD void reverse_prepare_cell(T* adj,T* tmp,T* grad,const T* v,const T* cp,const T* bar,const T* W,
                           const int* rx,int t,int n,int nrhs,int j){
    int m=n*nrhs;
    if(j>=m)return;
    int k=j%S,z=k/X,x=k-z*X;
    if(!cell(x,z))return;
    int active=1-((NT-1-t)%2), leading=1-active, src=j/n, b=(j%n)/S;
    T* adjj=adj+j;
    T lam=adjj[active*m];
    if(z==58&&rx[x]>=0)lam+=bar[((src*(n/S)+b)*NT+t)*NR+rx[x]];
    T vi=v[k],C=(vi*vi)*dt*dt,ev=C*lam;
    grad[j]+=W[j%n]*lam;
    adjj[leading*m]+=2.*lam;
    adjj[active*m]=-lam;
    T* a=tmp+j;
    make_aux<X>(ev,cp+3*Z,adjj+2*m,adjj+4*m,a,a+m,a+2*m,x);
    make_aux<Z>(ev,cp,adjj+3*m,adjj+5*m,a+3*m,a+4*m,a+5*m,z);
}
template<int D,int L>
HD T apply_transpose(const T* cp,const T* h,const T* j,const T* sm,T* psi,int i){
    T val=lap<D>(sm);
    if(i<62||i>=L-62){
        val-=d1<D>(j);
        if(i<58||i>=L-58)*psi=cp[i]*(*psi-d1<D>(h));
    }
    return val;
}
HD void reverse_step_cell(T* adj,const T* tmp,const T* cp,int t,int n,int nrhs,int j){
    int m=n*nrhs;
    if(j>=m)return;
    int k=j%S,z=k/X,x=k-z*X;
    if(!cell(x,z))return;
    int io=(NT-1-t)%2;
    const T* a=tmp+j;
    T* d=adj+j;
    T wx=apply_transpose<1,X>(cp+3*Z,a,a+m,a+2*m,d+2*m,x);
    T wz=apply_transpose<X,Z>(cp,a+3*m,a+4*m,a+5*m,d+3*m,z);
    d[io*m]+=wx;
    d[io*m]+=wz;
}
HD void grad_final_cell(T* grad,const T* v,int m,int j){
    if(j<m)grad[j]*=2.*dt*dt*v[j%S];
}
#if defined(__CUDACC__)
extern "C" __global__ void primal(T* s,const T* v,const T* cp,const T* w,const int* sx,const int* rx,T* y,T* W,int span,int t,int n){
    forward_cell(s,v,cp,w,sx,rx,y,W,span,t,n,blockIdx.x*blockDim.x+threadIdx.x);
}
extern "C" __global__ void reverse_prepare(T* adj,T* tmp,T* g,const T* v,const T* cp,const T* bar,const T* W,const int* rx,int t,int n,int nrhs){
    reverse_prepare_cell(adj,tmp,g,v,cp,bar,W,rx,t,n,nrhs,blockIdx.x*blockDim.x+threadIdx.x);
}
extern "C" __global__ void reverse_step(T* adj,const T* tmp,const T* cp,int t,int n,int nrhs){
    reverse_step_cell(adj,tmp,cp,t,n,nrhs,blockIdx.x*blockDim.x+threadIdx.x);
}
extern "C" __global__ void gradient_finish(T* g,const T* v,int m){
    grad_final_cell(g,v,m,blockIdx.x*blockDim.x+threadIdx.x);
}
#else
#include <vector>
#include <algorithm>
extern "C" int operate(const T* v,const T* cp,const T* w,int sx,const int* rr,int nbar,const T* bars,T* g,T* y,int chunk){
    if(chunk<1||chunk>2000||nbar<0||nbar>2)return 2;
    int nrx[X];std::fill_n(nrx,X,-1);for(int r=0;r<NR;++r)nrx[rr[r]]=r;
    int n=S,m=n*nbar,groups=(NT+chunk-1)/chunk;
    std::vector<T> st(n*9);
    std::vector<std::vector<T>> saved(nbar>0?groups:0);
    for(int t=0;t<NT;++t){
        if(nbar&&t%chunk==0)saved[t/chunk]=st;
        for(int i=0;i<n;++i)forward_cell(st.data(),v,cp,w,&sx,nrx,y,nullptr,0,t,n,i);
    }
    if(!nbar)return 0;
    std::vector<T> adj(m*6),tmp(m*6),W(chunk*n);
    std::fill_n(g,m,0.);
    for(int k=groups-1;k>=0;--k){
        int start=k*chunk,last=std::min(NT,start+chunk)-1;
        st=saved[k];
        for(int t=start;t<=last;++t) for(int i=0;i<n;++i)forward_cell(st.data(),v,cp,w,&sx,nrx,nullptr,W.data(),start,t,n,i);
        for(int t=last;t>=start;--t){
            for(int i=0;i<m;++i)reverse_prepare_cell(adj.data(),tmp.data(),g,v,cp,bars,W.data()+(t-start)*n,nrx,t,n,nbar,i);
            for(int i=0;i<m;++i)reverse_step_cell(adj.data(),tmp.data(),cp,t,n,nbar,i);
        }
    }
    for(int i=0;i<m;++i)grad_final_cell(g,v,m,i);
    return 0;
}
#endif
