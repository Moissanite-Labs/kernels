#include "poseidon.h"
#include <immintrin.h>
#include <string.h>
#define INLINE __attribute__((always_inline)) static inline
/* Specialize the scalar oracle for division by compile-time constants. */
INLINE uint32_t power(uint64_t x,unsigned p,unsigned alpha) {
    uint64_t x2=x*x%p, x3=x2*x%p;
    if (alpha==3) return x3;
    uint64_t x4=x2*x2%p;
    return x4*(alpha==5 ? x : x3)%p;
}
INLINE void linear(uint32_t *s,unsigned p,unsigned t) {
    uint64_t col[4]={0};
    for (unsigned i=0;i<t;i+=4) {
        uint64_t a=s[i], b=s[i+1], c=s[i+2], d=s[i+3], sum=a+b+c+d;
        s[i]   = (sum+a+b+b)%p; s[i+1] = (sum+b+c+c)%p;
        s[i+2] = (sum+c+d+d)%p; s[i+3] = (sum+d+a+a)%p;
        for (unsigned j=0;j<4;j++) col[j]+=s[i+j];
    }
    for (unsigned i=0;i<t;i++) s[i]=(s[i]+col[i%4])%p;
}
INLINE void scalar_impl(uint32_t *out,const uint32_t *in,unsigned p,unsigned t,
        unsigned alpha,unsigned rp,const uint32_t *rc,const uint32_t *diag) {
    uint32_t s[24]; memcpy(s,in,t*sizeof(*s));
    linear(s,p,t);
    for (int r=0;r<8;r++) {
        if (r==4) for (unsigned k=0;k<rp;k++) {
            s[0]=power((s[0]+*rc++)%p,p,alpha);
            uint64_t sum=0;
            for (unsigned i=0;i<t;i++) sum+=s[i];
            for (unsigned i=0;i<t;i++) s[i]=(sum+(uint64_t)diag[i]*s[i])%p;
        }
        for (unsigned i=0;i<t;i++) s[i]=power((s[i]+*rc++)%p,p,alpha);
        linear(s,p,t);
    }
    memcpy(out,s,t*sizeof(*s));
}
#include "pose_generated.inc"

static permutation select_vector(unsigned index,unsigned variant) {
    return variant==1 ? profiles[index].eager : profiles[index].delayed;
}
void pose_single(unsigned index,unsigned variant,uint32_t *out,const uint32_t *in) {
    const pose_profile *cfg=profiles+index;
    if (variant==0) { cfg->scalar(out,in); return; }
    __m512i s[24];
    for (unsigned j=0;j<cfg->t;j++) s[j]=_mm512_set1_epi32((int)in[j]);
    select_vector(index,variant)((uint32_t *)s,(const uint32_t *)s);
    for (unsigned j=0;j<cfg->t;j++) out[j]=(uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(s[j]));
}

void pose_batch(unsigned index,unsigned variant,uint32_t *out,const uint32_t *in,size_t n) {
    const pose_profile *cfg=profiles+index;
    unsigned t=cfg->t;
    if (variant==0) {
        for (size_t i=0;i<n;i+=16) for (unsigned j=0;j<16;j++) {
            uint32_t a[24];
            for (unsigned k=0;k<t;k++) a[k]=in[i*t+16*k+j];
            cfg->scalar(a,a);
            for (unsigned k=0;k<t;k++) out[i*t+16*k+j]=a[k];
        }
        return;
    }
    permutation f=select_vector(index,variant);
    for (size_t i=0;i<n;i+=16) f(out+i*t,in+i*t);
}
void pose_layer(unsigned index,unsigned variant,uint32_t *out,const uint32_t *in,size_t n) {
    const pose_profile *cfg=profiles+index;
    if (variant==0) {
        for (size_t i=0;i<n;i++) {
            uint32_t a[24]={0};
            memcpy(a,in+i*16,16*sizeof(*in));
            cfg->scalar(a,a);
            memcpy(out+i*8,a,8*sizeof(*out));
        }
        return;
    }
    permutation f=select_vector(index,variant);
    const __m512i ix=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    for (size_t i=0;i<n;i+=16) {
        __m512i a[24];
        for (unsigned j=0;j<16;j++)
            a[j]=_mm512_i32gather_epi32(_mm512_slli_epi32(ix,4),in+i*16+j,4);
        for (unsigned j=16;j<cfg->t;j++) a[j]=_mm512_setzero_si512();
        f((uint32_t *)a,(const uint32_t *)a);
        for (unsigned j=0;j<8;j++)
            _mm512_i32scatter_epi32(out+i*8+j,_mm512_slli_epi32(ix,3),a[j],4);
    }
}
