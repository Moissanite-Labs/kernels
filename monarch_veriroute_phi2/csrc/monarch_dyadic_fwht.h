// SPDX-License-Identifier: Apache-2.0
#ifndef MONARCH_DYADIC_FWHT_H
#define MONARCH_DYADIC_FWHT_H

#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

enum mv_rotation { MV_MONARCH, MV_SHIFT, MV_DISJOINT, MV_PADDED };

static inline int mv_shape(unsigned d, unsigned l) {
    return (l == 32 || l == 64 || l == 128) && d && d <= l*l && d%l == 0;
}

static inline unsigned mv_width(unsigned d, enum mv_rotation kind) {
    if (kind != MV_PADDED) return d;
    unsigned n = 1;
    while (n < d && n < 16384) n *= 2;
    return n;
}

/* Immutable Rademacher parameters. D2 reads D1 backwards, as in the shift arm. */
static inline void mv_signs(float *s, unsigned d, uint32_t state) {
    for (unsigned i = 0; i < d; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        s[i] = (state >> 31) ? -1.0f : 1.0f;
    }
}

#ifdef __AVX2__
static inline __m256 mv_walsh8(__m256 v) {
#ifdef __FMA__
    /* Multiplication by +/-1 is exact. */
    const __m256 a = _mm256_setr_ps(1,-1,1,-1,1,-1,1,-1);
    const __m256 b = _mm256_setr_ps(1,1,-1,-1,1,1,-1,-1);
    const __m256 c = _mm256_setr_ps(1,1,1,1,-1,-1,-1,-1);
    v = _mm256_fmadd_ps(v,a,_mm256_permute_ps(v,0xb1));
    v = _mm256_fmadd_ps(v,b,_mm256_permute_ps(v,0x4e));
    return _mm256_fmadd_ps(v,c,_mm256_permute2f128_ps(v,v,1));
#else
    const __m256 a = _mm256_setr_ps(0,-0.f,0,-0.f,0,-0.f,0,-0.f);
    const __m256 b = _mm256_setr_ps(0,0,-0.f,-0.f,0,0,-0.f,-0.f);
    const __m256 c = _mm256_setr_ps(0,0,0,0,-0.f,-0.f,-0.f,-0.f);
    v = _mm256_add_ps(_mm256_permute_ps(v,0xb1), _mm256_xor_ps(v,a));
    v = _mm256_add_ps(_mm256_permute_ps(v,0x4e), _mm256_xor_ps(v,b));
    return _mm256_add_ps(_mm256_permute2f128_ps(v,v,1), _mm256_xor_ps(v,c));
#endif
}

static inline void mv_pair(__m256 *a, __m256 *b) {
    __m256 x = *a;
    *a = _mm256_add_ps(x,*b);
    *b = _mm256_sub_ps(x,*b);
}

/* Retain an entire 64-point tile in eight registers across all six stages. */
static inline void mv_walsh64(float *x) {
    __m256 a[8];
    for (unsigned i = 0; i < 8; ++i) a[i] = mv_walsh8(_mm256_loadu_ps(x+8*i));
    for (unsigned i = 0; i < 8; i += 2) mv_pair(&a[i],&a[i+1]);
    for (unsigned i = 0; i < 8; i += 4) {
        mv_pair(&a[i],&a[i+2]);
        mv_pair(&a[i+1],&a[i+3]);
    }
    for (unsigned i = 0; i < 4; ++i) mv_pair(&a[i],&a[i+4]);
    for (unsigned i = 0; i < 8; ++i) _mm256_storeu_ps(x+8*i,a[i]);
}
#endif

/* Walsh characters in natural binary order. No normalization inside a pass. */
static inline void mv_walsh(float *x, unsigned n) {
    unsigned h = 1;
#ifdef __AVX2__
    if (n >= 64) {
        for (unsigned i = 0; i < n; i += 64) mv_walsh64(x+i);
        h = 64;
    } else {
        for (unsigned i = 0; i < n; i += 8)
            _mm256_storeu_ps(x+i, mv_walsh8(_mm256_loadu_ps(x+i)));
        h = 8;
    }
#endif
    for (; h < n; h *= 2) {
        for (unsigned i = 0; i < n; i += 2*h) {
#ifdef __AVX2__
            for (unsigned j = i; j < i+h; j += 8) {
                __m256 u = _mm256_loadu_ps(x+j), v = _mm256_loadu_ps(x+j+h);
                _mm256_storeu_ps(x+j, _mm256_add_ps(u,v));
                _mm256_storeu_ps(x+j+h, _mm256_sub_ps(u,v));
            }
#else
            for (unsigned j = i; j < i+h; ++j) {
                float u = x[j], v = x[j+h];
                x[j] = u+v;
                x[j+h] = u-v;
            }
#endif
        }
    }
}

/* Per-lane rotation of B blocks. The 9x64 split sends seven lanes to
 * each shift 0..7 and the eight remaining lanes to shift 8. */
static inline unsigned mv_stride(unsigned i, unsigned blocks, unsigned l) {
    if (blocks == 9 && l == 64) return i%8 == 7 ? 8 : i/8;
    return i%blocks;
}

static inline unsigned mv_gcd(unsigned x, unsigned y) {
    while (y) {
        unsigned z = x % y;
        x = y;
        y = z;
    }
    return x;
}

/* Cycle leaders need one temporary element, including for composite B. */
#define MV_CYCLE_FUNCTION(name, type)                                          \
static inline void name(type *x, unsigned blocks, unsigned l, int transpose) {  \
    for (unsigned i = 0; i < l; ++i) {                                         \
        unsigned r = mv_stride(i, blocks, l);                                   \
        if (!r) continue;                                                      \
        if (transpose) r = blocks-r;                                           \
        unsigned cycles = mv_gcd(blocks, r);                                   \
        for (unsigned j = 0; j < cycles; ++j) {                                \
            type carry = x[j*l+i];                                             \
            unsigned k = j;                                                    \
            do {                                                               \
                k += r;                                                        \
                if (k >= blocks) k -= blocks;                                  \
                type next = x[k*l+i];                                          \
                x[k*l+i] = carry;                                              \
                carry = next;                                                  \
            } while (k != j);                                                  \
        }                                                                      \
    }                                                                          \
}
MV_CYCLE_FUNCTION(mv_permute_f32, float)
MV_CYCLE_FUNCTION(mv_permute_i32, int32_t)
#undef MV_CYCLE_FUNCTION

#ifdef __AVX2__
/* Fixed source offsets keep the nine octets in registers. */
static inline void mv_group9(float *x, unsigned r, unsigned t) {
    __m256 v[9];
    for (unsigned b = 0; b < 9; ++b)
        v[b] = _mm256_loadu_ps(x+64*b);
    for (unsigned b = 0; b < 9; ++b)
        _mm256_storeu_ps(x+64*b,
            _mm256_blend_ps(v[(b+r)%9], v[(b+t)%9], 0x80));
}

static inline void mv_permute9(float *x, int transpose) {
    if (transpose) {
        mv_group9(x,0,8);    mv_group9(x+8,1,8);
        mv_group9(x+16,2,8); mv_group9(x+24,3,8);
        mv_group9(x+32,4,8); mv_group9(x+40,5,8);
        mv_group9(x+48,6,8); mv_group9(x+56,7,8);
    } else {
        mv_group9(x,0,1);    mv_group9(x+8,8,1);
        mv_group9(x+16,7,1); mv_group9(x+24,6,1);
        mv_group9(x+32,5,1); mv_group9(x+40,4,1);
        mv_group9(x+48,3,1); mv_group9(x+56,2,1);
    }
}

/* For lane i in an octet, decompose its shift as (i & ~7) + 4b2 + 2b1 + b0.
 * The carry holds one original octet. Only the selected lanes move. */
static inline void mv_cycle8(float *x, unsigned blocks, unsigned l, unsigned count,
                             unsigned r, int transpose, __m256 mask) {
    r %= blocks;
    if (!r) return;
    if (transpose) r = blocks-r;
    unsigned cycles = mv_gcd(blocks,r);
    for (unsigned j = 0; j < cycles; ++j) {
        for (unsigned i = 0; i < count; i += 8) {
            __m256 carry = _mm256_loadu_ps(x+j*l+i);
            unsigned k = j;
            do {
                k += r;
                if (k >= blocks) k -= blocks;
                __m256 next = _mm256_loadu_ps(x+k*l+i);
                _mm256_storeu_ps(x+k*l+i,_mm256_blendv_ps(next,carry,mask));
                carry = next;
            } while (k != j);
        }
    }
}
#endif

static inline void mv_permute(float *x, unsigned blocks, unsigned l, int transpose) {
#ifdef __AVX2__
    if (blocks == 3) {
        /* Within each vector the lane offsets repeat 0,1,2. */
        for (unsigned i = 0; i < l; i += 8) {
            __m256 v[3];
            for (unsigned b = 0; b < 3; ++b)
                v[b] = _mm256_loadu_ps(x+b*l+i);
            unsigned r = transpose ? 1 : 2;
            unsigned t = transpose ? 3-i%3 : i%3;
            for (unsigned b = 0; b < 3; ++b) {
                __m256 a = _mm256_blend_ps(v[b], v[(b+r)%3], 0x92);
                __m256 u = _mm256_blend_ps(a, v[(b+3-r)%3], 0x24);
                _mm256_storeu_ps(x+((b+t)%3)*l+i,u);
            }
        }
        return;
    }
    if (blocks == 9 && l == 64) {
        mv_permute9(x,transpose);
        return;
    }
    for (unsigned i = 8; i < l; i += 8)
        mv_cycle8(x+i,blocks,l,8,i,transpose,_mm256_set1_ps(-1));
    mv_cycle8(x,blocks,l,l,4,transpose,_mm256_setr_ps(0,0,0,0,-1,-1,-1,-1));
    mv_cycle8(x,blocks,l,l,2,transpose,_mm256_setr_ps(0,0,-1,-1,0,0,-1,-1));
    mv_cycle8(x,blocks,l,l,1,transpose,_mm256_setr_ps(0,-1,0,-1,0,-1,0,-1));
#else
    mv_permute_f32(x, blocks, l, transpose);
#endif
}

static inline void mv_sign_pass(float *x, const float *s, unsigned n, int reverse) {
#ifdef __AVX2__
    const __m256i index = _mm256_set_epi32(0,1,2,3,4,5,6,7);
    for (unsigned i = 0; i < n; i += 8) {
        __m256 v = reverse ? _mm256_permutevar8x32_ps(_mm256_loadu_ps(s+n-i-8), index)
                           : _mm256_loadu_ps(s+i);
        _mm256_storeu_ps(x+i, _mm256_mul_ps(_mm256_loadu_ps(x+i),v));
    }
#else
    for (unsigned i = 0; i < n; ++i) x[i] *= s[reverse ? n-1-i : i];
#endif
}

static inline void mv_pass(float *x, unsigned d, unsigned l) {
    for (unsigned i = 0; i < d; i += l) mv_walsh(x+i, l);
}

static inline void mv_scale(float *x, unsigned d, float scale) {
    for (unsigned i = 0; i < d; ++i) x[i] *= scale;
}

/* In place, no length-dependent scratch. s has d entries in {-1,+1}.
 * For padded forward, reserve mv_width(d,kind) floats. On inverse keep
 * only the first d. Inputs must be finite with headroom for both passes. */
static inline int mv_rotate(float *x, const float *s, unsigned d, unsigned l,
                            enum mv_rotation kind, int transpose) {
    if (!x || !s || !mv_shape(d,l) || (unsigned)kind > MV_PADDED) return -1;
    unsigned n = mv_width(d,kind);
    if (!transpose) {
        mv_sign_pass(x,s,d,0);
        for (unsigned i = d; i < n; ++i) x[i] = 0;
    }
    if (kind == MV_DISJOINT || kind == MV_PADDED) {
        unsigned size = kind == MV_PADDED ? n : l;
        mv_pass(x,n,size);
        mv_scale(x,n,1.0f/sqrtf((float)size));
    } else {
        mv_pass(x,d,l);
        if (kind == MV_SHIFT) mv_scale(x,d,1.0f/sqrtf((float)l));
        if (transpose) mv_sign_pass(x,s,d,1);
        if (kind == MV_MONARCH) {
            mv_permute(x,d/l,l,transpose);
        } else {
            float tmp[64];
            unsigned h = l/2;
            memcpy(tmp,x+(transpose ? d-h : 0),h*sizeof(float));
            memmove(x+(transpose ? h : 0),x+(transpose ? 0 : h),(d-h)*sizeof(float));
            memcpy(x+(transpose ? 0 : d-h),tmp,h*sizeof(float));
        }
        if (!transpose) mv_sign_pass(x,s,d,1);
        mv_pass(x,d,l);
        if (kind == MV_MONARCH) {
            int k = l == 32 ? 5 : l == 64 ? 6 : 7;
            mv_scale(x,d,ldexpf(1.0f,-k));
        } else mv_scale(x,d,1.0f/sqrtf((float)l));
    }
    if (transpose) mv_sign_pass(x,s,d,0);
    return 0;
}

/* Returns the exact numerator of R x or R^T x with denominator l.
 * Bound both unnormalized transforms before modifying any coordinate. */
static inline int mv_numerator(int32_t *x, const float *s, unsigned d,
                               unsigned l, int transpose) {
    if (!x || !s || !mv_shape(d,l)) return -1;
    int32_t limit = INT32_MAX/(int32_t)(l*l);
    for (unsigned i = 0; i < d; ++i)
        if (x[i] < -limit || x[i] > limit || fabsf(s[i]) != 1) return -1;
    for (int pass = 0; pass < 2; ++pass) {
        if (!transpose) {
            if (pass) mv_permute_i32(x,d/l,l,0);
            for (unsigned i = 0; i < d; ++i)
                if (s[pass ? d-1-i : i] < 0) x[i] = -x[i];
        }
        for (unsigned h = 1; h < l; h *= 2) {
            for (unsigned i = 0; i < d; i += 2*h) {
                unsigned j = i;
#ifdef __AVX2__
                for (; j+8 <= i+h; j += 8) {
                    __m256i a = _mm256_loadu_si256((const __m256i *)(x+j));
                    __m256i b = _mm256_loadu_si256((const __m256i *)(x+j+h));
                    _mm256_storeu_si256((__m256i *)(x+j),_mm256_add_epi32(a,b));
                    _mm256_storeu_si256((__m256i *)(x+j+h),_mm256_sub_epi32(a,b));
                }
#endif
                for (; j < i+h; ++j) {
                    int32_t a = x[j], b = x[j+h];
                    x[j] = a+b;
                    x[j+h] = a-b;
                }
            }
        }
        if (transpose) {
            for (unsigned i = 0; i < d; ++i)
                if (s[pass ? i : d-1-i] < 0) x[i] = -x[i];
            if (!pass) mv_permute_i32(x,d/l,l,1);
        }
    }
    return 0;
}
#endif
