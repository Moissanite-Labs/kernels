// Native A8 teacher forcing. Keep the the unrotated baseline scalar operations in order.
// Reuse the pinned single-token RMS, rotary attention and SwiGLU convention.
#include "../e8-unrotated-baseline/decode.c"
#include <stdint.h>

void normalize(int n,float *out,const float *x,const float *w) {
    #pragma omp parallel for schedule(static)
    for(int t=0;t<n;t++) rms(out+t*D,x+t*D,w);
}
void attend(int n,float *out,float *q,float *k,const float *v,const float *trig) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i+=T)
        for(int j=0;j<T;j++)
            attention(out+(i+j)*D,q+(i+j)*D,k+i*KV,v+i*KV,j,trig+j*HD);
}
void silu(int size,float *gate,const float *up) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<size;i++) {
        double a=gate[i];
        gate[i]=(float)(a/(1+exp(-a)))*up[i];
    }
}

static void rotate(int n,int block,const float *src,float *out,const float *s,int inverse) {
    if(!block) {memcpy(out,src,n*sizeof(float));return;}
    for(int off=0;off<n;off+=block) {
        int b=n-off<block?64:block;
        float *z=out+off;
        for(int j=0;j<b;j++) z[j]=inverse ? src[off+j]:src[off+j]*s[off+j];
        for(int d=1;d<b;d*=2)
            for(int i=0;i<b;i+=2*d)
                for(int j=i;j<i+d;j++) {
                    float x=z[j],y=z[j+d];
                    z[j]=x+y; z[j+d]=x-y;
                }
        float norm=b==64?0.125f:0.08838834764831845f;
        for(int j=0;j<b;j++) z[j]*=inverse?norm*s[off+j]:norm;
    }
}
int activate(int n,int k,int b,const float *x,const float *s,int8_t *ticks,int *bias,double *step) {
    int ok=1;
    #pragma omp parallel for schedule(static) reduction(&:ok)
    for(int i=0;i<n;i++) {
        float z[M],peak=0;
        rotate(k,b,x+i*k,z,s,0);
        for(int j=0;j<k;j++) {
            if(!isfinite(z[j])) ok=0;
            if(fabsf(z[j])>peak) peak=fabsf(z[j]);
        }
        double a=peak>0?peak/127.0:1.;
        step[i]=a;
        int sum=0;
        for(int j=0;j<k;j++) {
            int t=(int)nearbyint(z[j]/a);
            ticks[i*k+j]=(int8_t)t;
            sum+=8*t;
        }
        bias[i]=-sum;
    }
    return ok;
}

// Each zmm covers sixteen output rows. Each weight vector serves 8 tokens.
void multiply(int n,int k,int m,int b,const int8_t *ticks,const int *bias,
              const double *step,const uint8_t *wt,const float *scale,int nz,
              const e8_coo *coo,const float *sign,float *output,int groups) {
    #pragma omp parallel for schedule(static)
    for(int t=0;t<n;t+=8) {
        _Alignas(64) double buf[8][M];
        for(int i=0;i<m;i+=16) {
          for(int g=0;g<groups;g++) {
            int lo=g*(k/groups), hi=lo+k/groups;
            __m512i acc[8];
            for(int u=0;u<8;u++) {
                int fix=bias[t+u];
                if(groups==2) {
                    fix=0;
                    for(int j=lo;j<hi;j++) fix-=8*ticks[(t+u)*k+j];
                }
                acc[u]=_mm512_set1_epi32(fix);
            }
            for(int j=lo;j<hi;j+=4) {
                __m512i a=_mm512_loadu_si512(wt+i*k+j*16);
                for(int u=0;u<8;u++) {
                    int v; memcpy(&v,ticks+(t+u)*k+j,4);
                    acc[u]=_mm512_dpbusd_epi32(acc[u],a,_mm512_set1_epi32(v));
                }
            }
            for(int u=0;u<8;u++) {
                int32_t dot[16];
                _mm512_storeu_si512(dot,acc[u]);
                for(int h=0;h<16;h++) {
                    double raw=(double)dot[h]*(scale[(i+h)*groups+g]*0x1p-5);
                    buf[u][i+h]=g ? buf[u][i+h]+raw:raw;
                }
            }
            }
        }
        for(int h=0;h<nz;h++) {
            int i=coo[h].pos/k,j=coo[h].pos%k;
            int w=wt[(i/16)*16*k+(j/4)*64+(i%16)*4+j%4]-8;
            double delta=(double)coo[h].value - w*(double)scale[i];
            for(int u=0;u<8;u++) buf[u][i]+=delta*ticks[(t+u)*k+j]*0x1p-5;
        }
        for(int u=0;u<8;u++) {
            float z[M];
            for(int i=0;i<m;i++) z[i]=(float)(buf[u][i]*step[t+u]);
            rotate(m,b,z,output+(t+u)*m,sign,1);
        }
    }
}

// the baseline's 16-lane reduction for the FP32 tied head, tiled over 16 tokens.
void vocab(const float *table,const float *x,float *logits) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<V;i++) {
        for(int t=0;t<T;t+=16) {
            __m512 acc[16];
            for(int u=0;u<16;u++) acc[u]=_mm512_setzero_ps();
            for(int j=0;j<D;j+=16) {
                __m512 w=_mm512_loadu_ps(table+i*D+j);
                for(int u=0;u<16;u++)
                    acc[u]=_mm512_add_ps(acc[u],_mm512_mul_ps(w,_mm512_loadu_ps(x+(t+u)*D+j)));
            }
            for(int u=0;u<16;u++) logits[(t+u)*V+i]=_mm512_reduce_add_ps(acc[u]);
        }
    }
}

void transform(int n,int k,int b,const float *x,const float *s,int inverse,float *out) {
    #pragma omp parallel for schedule(static)
    for(int t=0;t<n;t++)
        rotate(k,b,x+t*k,out+t*k,s,inverse);
}
