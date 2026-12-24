// single-thread inference cost of the compact private network and of private boosted trees, on real test rows
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec*1e-3;}
static uint32_t s=1; static uint32_t rnd(){s^=s<<13;s^=s>>17;s^=s<<5;return s;} static float u(){return (rnd()>>8)/16777216.f;}
int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(int c,char**v){
  int n=atoi(v[2]),d=atoi(v[3]),k=atoi(v[4]),T=atoi(v[5]),D=atoi(v[6]); float*X=malloc(4L*n*d); FILE*f=fopen(v[1],"rb"); if(fread(X,4,(size_t)n*d,f)!=(size_t)n*d)return 1;
  // network: 63 grid positions (uint16) per feature, then d-64-32-k
  uint16_t*E=malloc(2L*63*d); for(int j=0;j<d;j++){for(int i=0;i<63;i++)E[j*63+i]=rnd()&65535; for(int a=1;a<63;a++){uint16_t t=E[j*63+a];int b=a;while(b&&E[j*63+b-1]>t){E[j*63+b]=E[j*63+b-1];b--;}E[j*63+b]=t;}}
  float*W1=malloc(4L*64*d),B1[64],W2[32*64],B2[32],*W3=malloc(4L*k*32),B3[64]; for(int i=0;i<64*d;i++)W1[i]=u()-.5f; for(int i=0;i<2048;i++)W2[i]=u()-.5f; for(int i=0;i<k*32;i++)W3[i]=u()-.5f; for(int i=0;i<64;i++)B1[i]=B3[i]=u(); for(int i=0;i<32;i++)B2[i]=u();
  // trees: complete binary trees, one random feature and threshold per node, k leaf values
  int I=(1<<D)-1,L=1<<D; uint8_t*F=malloc((size_t)T*I); float*H=malloc(4L*T*I),*V=malloc(4L*T*L*k); for(long i=0;i<(long)T*I;i++){F[i]=rnd()%d;H[i]=2*u()-1;} for(long i=0;i<(long)T*L*k;i++)V[i]=u()-.5f;
  int R=15; double tn[15],tt[15]; long chk=0; const float inv=1000.f, sc=65536.f/92.f, A=1/21.5f;
  for(int r=0;r<R;r++){ double t0=now();
    for(int i=0;i<n;i++){ float z[256],h[64],g[32],o[64]; float*x=X+(long)i*d;
      for(int j=0;j<d;j++){ float a=fabsf(x[j])*inv; a=logf(a+sqrtf(a*a+1.f)); if(x[j]<0)a=-a; int b=(int)((a+46.f)*sc); if(b<0)b=0; if(b>65535)b=65535; uint16_t*e=E+j*63; int lo=0,hi=0; for(int w=32;w;w>>=1){ if(e[lo+w-1]<b)lo+=w; if(e[hi+w-1]<=b)hi+=w; } z[j]=(lo+hi)/64.f-1.f; }
      memcpy(h,B1,256); for(int j=0;j<d;j++){float q=z[j],*w=W1+j*64; for(int m=0;m<64;m++)h[m]+=q*w[m];} for(int m=0;m<64;m++)h[m]=h[m]>0?h[m]:0;
      memcpy(g,B2,128); for(int j=0;j<64;j++){float q=h[j],*w=W2+j*32; for(int m=0;m<32;m++)g[m]+=q*w[m];} for(int m=0;m<32;m++)g[m]=g[m]>0?g[m]:0;
      memcpy(o,B3,4*k); for(int j=0;j<32;j++){float q=g[j],*w=W3+j*k; for(int m=0;m<k;m++)o[m]+=q*w[m];} int b=0; for(int m=1;m<k;m++)if(o[m]>o[b])b=m; chk+=b; }
    tn[r]=(now()-t0)/n; t0=now();
    for(int i=0;i<n;i++){ float z[256],o[64]={0}; float*x=X+(long)i*d; for(int j=0;j<d;j++){float a=fabsf(x[j])*inv; a=logf(a+sqrtf(a*a+1.f))*A; z[j]=x[j]<0?-a:a;}
      for(int t=0;t<T;t++){ uint8_t*ff=F+(long)t*I; float*hh=H+(long)t*I; int q=0; for(int l=0;l<D;l++) q=2*q+1+(z[ff[q]]>hh[q]); float*w=V+((long)t*L+q-I)*k; for(int m=0;m<k;m++)o[m]+=w[m]; } int b=0; for(int m=1;m<k;m++)if(o[m]>o[b])b=m; chk+=b; }
    tt[r]=(now()-t0)/n; }
  qsort(tn,R,8,cmp); qsort(tt,R,8,cmp); printf("%.4f %.4f %.4f %.4f %.4f %.4f %ld\n",tn[7],tn[0],tn[14],tt[7],tt[0],tt[14],chk); }
