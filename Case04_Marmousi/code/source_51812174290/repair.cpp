#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
extern "C" int repair(int n,const double *a,const double *b,const double *t,double eta,const double* previous,int *assignment,double* dual,double* certificate,int warm){
 std::vector<double> u(n+1,0),v(n+1,0),mn(n+1);
 std::vector<int> p(n+1,0),way(n+1,0),matched(n+1,0);
 std::vector<unsigned char> used(n+1,0);
 auto cost=[&](int i,int j){double dt=t[i-1]-t[j-1],d=a[i-1]-b[j-1];return d*d+eta*(dt*dt);};
 if(warm) for(int j=1;j<=n;j++) v[j]=previous[j-1];
 // Feasible dual, tight greedy partial matching. Cost is implicit and all edges remain available.
 for(int i=1;i<=n;i++){
  double best=std::numeric_limits<double>::infinity(); int jbest=0;
  for(int j=1;j<=n;j++){double c=cost(i,j)-v[j];if(c<best){best=c;jbest=j;}}
  u[i]=best;
  if(!p[jbest]){p[jbest]=i;matched[i]=1;}
 }
 int scans=0;
 for(int i=1;i<=n;i++)if(!matched[i]){
  p[0]=i;int j0=0;
  std::fill(mn.begin(),mn.end(),std::numeric_limits<double>::infinity());std::fill(used.begin(),used.end(),0);
  do{
   if(++scans>30*n)return 3;
   used[j0]=1;int i0=p[j0],j1=0;double delta=std::numeric_limits<double>::infinity();
   for(int j=1;j<=n;j++)if(!used[j]){
    double cur=cost(i0,j)-u[i0]-v[j];
    if(cur<mn[j]){mn[j]=cur;way[j]=j0;}
    if(mn[j]<delta){delta=mn[j];j1=j;}
   }
   if(!j1||!std::isfinite(delta))return 1;
   for(int j=0;j<=n;j++)if(used[j]){u[p[j]]+=delta;v[j]-=delta;}else mn[j]-=delta;
   j0=j1;
  }while(p[j0]!=0);
  do{int j1=way[j0];p[j0]=p[j1];j0=j1;}while(j0);
 }
 double primal=0,ds=0,violation=0;
 for(int j=1;j<=n;j++){if(!p[j])return 2;assignment[p[j]-1]=j-1;dual[j-1]=v[j];primal+=cost(p[j],j);}
 for(int i=1;i<=n;i++)ds+=u[i]+v[i];
 for(int i=1;i<=n;i++)for(int j=1;j<=n;j++)violation=std::max(violation,u[i]+v[j]-cost(i,j));
 certificate[0]=primal;certificate[1]=ds;certificate[2]=violation;return 0;
}
