/* Single-threaded double precision implementation of the R311 direct280
   AuditedVUOT.solve_shot iteration. FFTW REDFT10/REDFT01 cancel their scale
   with the factor 4*nr*nt. The spectral resolvent is diagonal. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct fftw_plan_s *fftw_plan;
typedef int fftw_r2r_kind;
extern fftw_plan fftw_plan_many_r2r(int, const int *, int, double *, const int *, int, int,
                                     double *, const int *, int, int, const fftw_r2r_kind *, unsigned);
extern void fftw_execute(const fftw_plan);
extern void fftw_destroy_plan(fftw_plan);

enum { NR=14, NT=145, N=NR*NT, K=2*N, L=2*K };
typedef struct {
    double phi[K], px[L], y[K], z[K], w[L], v[L], flux[L], shift[L], rhs[K], inverse[N];
} Workspace;

/* Source indexing is (receiver, time, channel, derivative). */
static void divergence(const double *a, double *out) {
    memset(out, 0, K*sizeof(*out));
    for (int i=0; i<NR; ++i) {
        for (int j=0; j<NT; ++j) {
            for (int c=0; c<2; ++c) {
                int k=2*(i*NT+j)+c;
                if (i+1<NR) {
                    double t=a[2*k]; out[k]-=t; out[k+2*NT]+=t;
                }
                if (j+1<NT) {
                    double t=a[2*k+1]/(13./144.); out[k]-=t; out[k+2]+=t;
                }
            }
        }
    }
}

int sdmm(const double *r, double *potential, double *s, double tol, double tau, double mass) {
    const double lambda=.05*13.*mass;
    Workspace *a=calloc(1,sizeof(*a));
    if (!a) return -1;
    const int shape[]={NR,NT}, dct2[]={5,5}, dct3[]={4,4};
    fftw_plan f=fftw_plan_many_r2r(2,shape,2,a->phi,NULL,2,1,a->phi,NULL,2,1,dct2,64);
    fftw_plan b=fftw_plan_many_r2r(2,shape,2,a->phi,NULL,2,1,a->phi,NULL,2,1,dct3,64);
    if (!f || !b) { if(f) fftw_destroy_plan(f); if(b) fftw_destroy_plan(b); free(a); return -2; }
    for (int i=0;i<NR;i++) for(int j=0;j<NT;j++) {
        double sx=sin(M_PI*i/(2*NR)), st=sin(M_PI*j/(2*NT));
        a->inverse[i*NT+j]=1./(4*N*(1.+4*sx*sx+4*st*st/((13./144.)*(13./144.))));
    }
    int result=0;
    for (int it=1;it<=30000;it++) {
        for(int k=0;k<L;k++) a->shift[k]=a->w[k]-a->v[k];
        divergence(a->shift,a->phi);
        for(int k=0;k<K;k++) a->phi[k]+=a->y[k]-a->z[k];
        fftw_execute(f);
        for(int k=0;k<K;k++) a->phi[k]*=a->inverse[k/2];
        fftw_execute(b);
        for(int i=0;i<NR;i++) for(int j=0;j<NT;j++) for(int c=0;c<2;c++) {
            int k=2*(i*NT+j)+c;
            a->px[2*k]=i<NR-1?a->phi[k+2*NT]-a->phi[k]:0.;
            a->px[2*k+1]=j<NT-1?(a->phi[k+2]-a->phi[k])/(13./144.):0.;
        }
        double phi2=0., y2=0., dy2=0., pdotr=0., dx2=0., px2=0., w2=0., maxblock2=0., flux1=0.;
        for(int k=0;k<K;k++) {
            double phi=a->phi[k], y=a->y[k];
            phi2+=phi*phi; y2+=y*y; dy2+=(phi-y)*(phi-y); pdotr+=phi*r[k];
        }
        for(int j=0;j<N;j++) {
            double g2=0., fl2=0.;
            for(int c=0;c<4;c++) {
                int k=4*j+c;
                double g=a->px[k],w=a->w[k],sig=a->v[k]/tau;
                a->flux[k]=sig; fl2+=sig*sig; g2+=g*g; dx2+=(g-w)*(g-w); w2+=w*w;
            }
            flux1+=sqrt(fl2); maxblock2=fmax(maxblock2,g2); px2+=g2;
        }
        divergence(a->flux,a->rhs);
        double delta2=0.;
        for(int k=0;k<K;k++){ double d=r[k]-a->rhs[k]; delta2+=d*d; }
        double primal=flux1+.5*lambda*delta2;
        double norm=sqrt(maxblock2), scale=fmax(1.,norm);
        double dual=pdotr/scale-.5*phi2/(scale*scale*lambda);
        double gap=(primal-dual)/fmax(1e-30,fmax(fabs(primal),fabs(dual)));
        double res=(sqrt(dy2)+sqrt(dx2))/fmax(1e-30,fmax(sqrt(phi2)+sqrt(px2),sqrt(y2)+sqrt(w2)));
        s[0]=it; s[1]=gap; s[2]=res; s[3]=norm/scale; s[4]=primal; s[5]=dual;
        if (gap < -1e-8) { result=-3; break; }
        if (gap<=tol && res<=tol) {
            for(int k=0;k<K;k++) potential[k]=a->phi[k]/scale;
            s[0]=it; s[1]=gap; s[2]=res; s[3]=norm/scale; s[4]=primal; s[5]=dual;
            result=it; break;
        }
        for(int k=0;k<K;k++){
            a->y[k]=(a->phi[k]+a->z[k]+tau*r[k])/(1.+tau/lambda);
            a->z[k]+=a->phi[k]-a->y[k];
        }
        for(int j=0;j<N;j++){
            double block2=0.;
            for(int c=0;c<4;c++){ int k=4*j+c; a->shift[k]=a->px[k]+a->v[k]; block2+=a->shift[k]*a->shift[k]; }
            double norm=fmax(1.,sqrt(block2));
            for(int c=0;c<4;c++){ int k=4*j+c; a->w[k]=a->shift[k]/norm; a->v[k]+=a->px[k]-a->w[k]; }
        }
    }
    fftw_destroy_plan(f); fftw_destroy_plan(b); free(a);
    return result;
}
