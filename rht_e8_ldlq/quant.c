// Finite nearest search by signed orbits (the E8 codebook lattice.c, continuous targets).
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "e8.h"
extern E8Book book;

static const int8_t pattern[][8] = {
    {0},{2,2},{1,1,1,1,1,1,1,1},{4},{2,2,2,2},{3,1,1,1,1,1,1,1},
    {4,2,2},{6,2},{8},{2,2,2,2,2,2},{3,3,1,1,1,1,1,1},{4,4},
    {4,2,2,2,2},{2,2,2,2,2,2,2,2},{5,1,1,1,1,1,1,1},{3,3,3,1,1,1,1,1},{6,2,2,2}
};
static const int norm2[]={0,8,8,16,16,16,24,40,64,24,24,32,32,32,32,32,48};

static int nearest(const float x[8],int bits,float scale,int8_t *y) {
    if(bits<=3) {
        for(int j=0;j<8;j++) {
            int a=(bits==3) ? (fabsf(x[j])>0.5f*scale) :
                  (bits==2 && fabsf(x[j])>2*scale ? 3 : 1);
            y[j]=x[j]<0 ? -a:a;
        }
        return 0;
    }
    float a[8]; int idx[8], parity=0;
    for(int j=0;j<8;j++) {
        int p=j;
        float v=fabsf(x[j]);
        parity^=x[j]<0;
        while(p && a[p-1]<v) {a[p]=a[p-1]; idx[p]=idx[p-1]; p--;}
        a[p]=v; idx[p]=j;
    }
    int best=0;
    double cost=0;
    for(int p=1;p<(bits==12 ? 9 : 17);p++) {
        const int8_t *v=pattern[p];
        double dot=0;
        for(int j=0;j<8;j++) dot+=(double)v[j]*a[j];
        // Parity must cancel the unsigned coordinate sum modulo four.
        if((parity ^ (p==5 || p==15)) && v[7]==1) dot-=2.0*a[7];
        double loss=norm2[p]*(double)scale - 2*dot;
        if(loss<cost) {best=p; cost=loss;}
    }
    for(int j=0;j<8;j++) {
        int i=idx[j];
        int t=pattern[best][j];
        y[i]=x[i]<0 ? -t:t;
    }
    if((parity ^ (best==5 || best==15)) && pattern[best][7]==1) y[idx[7]]=-y[idx[7]];
    return e8_index(&book,y);
}

// Input w is m by k. F = chol(H) blockdiag(chol(H)_jj^-1).
// Accumulate E_{>j} F_{>j,j} in 16-row tiles for the eight target lanes.
int encode(int m,int k,const float *w,const float *scale,const float *f,
           const uint8_t *bits,int8_t *y,uint16_t *ids) {
    if(m%16 || k%8 || k>1536) return 0;
    int ok=1;
    #pragma omp parallel for schedule(static) reduction(&:ok)
    for(int r=0;r<m;r+=16) {
        _Alignas(64) float error[1536][16];
        for(int j=k-8;j>=0;j-=8) {
            _Alignas(64) float shift[8][16]={0};
            if(f) {
                __m512 acc[8];
                for(int h=0;h<8;h++) acc[h]=_mm512_setzero_ps();
                for(int i=j+8;i<k;i++) {
                    __m512 residual=_mm512_load_ps(error[i]);
                    for(int h=0;h<8;h++)
                        acc[h]=_mm512_fmadd_ps(residual,_mm512_set1_ps(f[(j/8*k+i)*8+h]),acc[h]);
                }
                for(int h=0;h<8;h++) _mm512_store_ps(shift[h],acc[h]);
            }
            for(int u=0;u<16;u++) {
                int row=r+u, pos=row*k+j;
                float x[8];
                for(int h=0;h<8;h++) x[h]=w[pos+h]+shift[h][u];
                int id=nearest(x,bits[row],scale[row],y+pos);
                ok &= id>=0 && id<(bits[row]==12 ? E8_SMALL:E8_LARGE);
                ids[pos/8]=(uint16_t)id;
                if(f) for(int h=0;h<8;h++) error[j+h][u]=w[pos+h]-scale[row]*y[pos+h];
            }
        }
    }
    return ok;
}
