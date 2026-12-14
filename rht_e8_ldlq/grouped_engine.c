// Reuse the exact engine.c team, transform, baselines and transformer.
// Replace just its E8 tile kernel for two packed FP16 scales per row.
#define _POSIX_C_SOURCE 200809L
#include "e8_gemv.h"
static bool grouped_tile(const e8_book *,const e8_matrix *,const int8_t *,double *,e8_isa,int);
#define e8_gemv grouped_tile
#include "engine.c"
#undef e8_gemv

// Two overlapping qword loads as in the packed kernel cpu/e8/simd.h (Apache-2.0).
static inline __attribute__((always_inline)) __m512i packet(
        const e8_book *lut,const uint8_t *p,unsigned b) {
    uint64_t lo,hi;
    memcpy(&lo,p,8);
    memcpy(&hi,p+b-8,8);
    hi>>=64-4*b;
    long long lanes[8];
    for (int i=0;i<4;i++) {
        unsigned mask=(1u<<b)-1;
        memcpy(lanes+i,lut->biased[(lo>>(i*b))&mask],8);
        memcpy(lanes+4+i,lut->biased[(hi>>(i*b))&mask],8);
    }
    return _mm512_loadu_si512(lanes);
}

static inline __attribute__((always_inline)) double row_dot(
        const e8_book *lut,const uint8_t *p,const int8_t *x,
        unsigned k,unsigned b,int left_bias,int right_bias,const float *scale) {
    __m512i left=_mm512_setzero_si512(),right=left;
    unsigned n=k/128;
    for (unsigned i=0;i<n;++i) {
        unsigned j=i+k/64-n;
        left=_mm512_dpbusd_epi32(left,packet(lut,p+i*b,b),_mm512_loadu_si512(x+64*i));
        right=_mm512_dpbusd_epi32(right,packet(lut,p+j*b,b),_mm512_loadu_si512(x+64*j));
    }
    // Width 576 splits at 288 inside packet five. Eight of sixteen dwords
    // belong to each scale. Width 1536 splits on the packet boundary.
    if (k%128) {
        __m512i mid=_mm512_dpbusd_epi32(_mm512_setzero_si512(),
                    packet(lut,p+n*b,b),_mm512_loadu_si512(x+64*n));
        left=_mm512_mask_add_epi32(left,0x00ff,left,mid);
        right=_mm512_mask_add_epi32(right,0xff00,right,mid);
    }
    uint16_t pair[2];
    memcpy(pair,scale,4);
    return (_mm512_reduce_add_epi32(left)-left_bias)*(_cvtsh_ss(pair[0])*0x1p-5)
          +(_mm512_reduce_add_epi32(right)-right_bias)*(_cvtsh_ss(pair[1])*0x1p-5);
}

static bool grouped_tile(const e8_book *lut,const e8_matrix *w,const int8_t *q,
                         double *out,e8_isa isa,int nt) {
    unsigned k=w->cols;
    if (isa!=E8_VNNI || nt!=1 || (k!=576 && k!=1536) || w->count) return false;
    int a=0,b=0;
    for (unsigned j=0;j<k/2;++j) {a+=8*q[j]; b+=8*q[k/2+j];}
    for (size_t r=0;r<w->rows;r++) {
        const uint8_t *p=w->data+(r*k/64)*w->bits;
        out[r]=w->bits==12 ? row_dot(lut,p,q,k,12,a,b,w->scale+r)
                           : row_dot(lut,p,q,k,15,a,b,w->scale+r);
    }
    return true;
}
