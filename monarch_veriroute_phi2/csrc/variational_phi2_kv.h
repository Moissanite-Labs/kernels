// SPDX-License-Identifier: Apache-2.0
#ifndef VARIATIONAL_PHI2_KV_H
#define VARIATIONAL_PHI2_KV_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum mv_filter { MV_PHI2, MV_MED3, MV_EMA };

static inline double mv_cut(double h, enum mv_filter mode) {
    if (mode == MV_EMA) return h;
    if (mode == MV_MED3) return h*h*(3-2*h);
    return h <= 0.5 ? 2*h*h : 1-2*(1-h)*(1-h);
}

/* A is a backward step with an absorbing first token. The survival
 * function h at each cut updates as (1-p) h + p [x_i > cut].
 * Store integrals of 1,h,h^2,h^3 on intervals between sorted values.
 * Lazy affine updates and the single h=1/2 crossing each cost O(log n). */
typedef struct {
    double length, first, second, third, lo, hi, mul, add;
} mv_interval;

typedef struct { double x; size_t time; } mv_sample;

static inline int mv_compare_sample(const void *lhs, const void *rhs) {
    double a = ((const mv_sample *)lhs)->x, b = ((const mv_sample *)rhs)->x;
    return (a > b) - (a < b);
}

static inline void mv_affine(mv_interval *u, double a, double b) {
    u->third = a*a*a*u->third + 3*a*a*b*u->second + 3*a*b*b*u->first + b*b*b*u->length;
    u->second = a*a*u->second + 2*a*b*u->first + b*b*u->length;
    u->first = a*u->first + b*u->length;
    u->lo = a*u->lo + b;
    u->hi = a*u->hi + b;
    u->mul *= a;
    u->add = a*u->add + b;
}

static inline void mv_push(mv_interval *tree, size_t i) {
    mv_interval *u = tree+i;
    mv_affine(tree+2*i, u->mul, u->add);
    mv_affine(tree+2*i+1, u->mul, u->add);
    u->mul = 1;
    u->add = 0;
}

static inline void mv_update(mv_interval *tree, size_t i, size_t l, size_t r,
                             size_t rank, double p) {
    mv_interval *u = tree+i;
    if (r <= rank || rank <= l) {
        mv_affine(u,1-p,r <= rank ? p : 0);
        return;
    }
    mv_push(tree,i);
    size_t mid = l+(r-l)/2;
    mv_update(tree,2*i,l,mid,rank,p);
    mv_update(tree,2*i+1,mid,r,rank,p);
    mv_interval *a = tree+2*i, *b = a+1;
    u->first = a->first + b->first;
    u->second = a->second + b->second;
    u->third = a->third + b->third;
    u->hi = a->hi;
    u->lo = b->lo;
}

static inline double mv_integral(mv_interval *tree, size_t i, enum mv_filter mode) {
    mv_interval *u = tree+i;
    if (mode == MV_EMA) return u->first;
    if (mode == MV_MED3) return 3*u->second - 2*u->third;
    if (u->hi <= 0.5) return 2*u->second;
    if (u->lo >= 0.5) return 4*u->first - 2*u->second - u->length;
    mv_push(tree,i);
    return mv_integral(tree,2*i,mode) + mv_integral(tree,2*i+1,mode);
}

/* Exclude the constant tail to the left of the prefix minimum. A large
 * future minimum must not cancel the current output in final addition. */
static inline double mv_suffix(mv_interval *tree, size_t base,
                               size_t first, enum mv_filter mode) {
    double sum = 0;
    size_t i = 1;
    while (first) {
        mv_push(tree,i);
        base /= 2;
        i *= 2;
        if (first < base) sum += mv_integral(tree,i+1,mode);
        else {
            first -= base;
            ++i;
        }
    }
    return sum + mv_integral(tree,i,mode);
}

/* x and y are disjoint. Caller supplies n samples, n ranks and 2*base
 * intervals, base = next power of two >= n. Short blocks skip the tree. */
static inline void mv_choquet(const double *x, double *y, size_t n, double p,
                              enum mv_filter mode, mv_sample *s, size_t *rank,
                              mv_interval *tree, size_t base) {
    if (n <= 16) {
        double weight[16];
        for (size_t i = 0; i < n; ++i) {
            weight[i] = i ? p : 1;
            for (size_t j = 0; j < i; ++j) weight[j] *= 1-p;
            size_t j = i;
            while (j && s[j-1].x > x[i]) {
                s[j] = s[j-1];
                --j;
            }
            s[j] = (mv_sample){x[i],i};
            double h = 0, v = s[0].x;
            for (j = i; j; --j) {
                h += weight[s[j].time];
                v += (s[j].x-s[j-1].x)*mv_cut(h,mode);
            }
            y[i] = v;
        }
        return;
    }
    for (size_t i = 0; i < n; ++i) s[i] = (mv_sample){x[i],i};
    qsort(s,n,sizeof(*s),mv_compare_sample);
    memset(tree,0,2*base*sizeof(*tree));
    for (size_t i = 0; i < n; ++i) {
        rank[s[i].time] = i;
        if (i) tree[base+i-1].length = s[i].x-s[i-1].x;
    }
    for (size_t j = base-1; j; --j)
        tree[j].length = tree[2*j].length + tree[2*j+1].length;
    size_t first = n;
    for (size_t i = 0; i < n; ++i) {
        if (rank[i] < first) first = rank[i];
        mv_update(tree,1,0,base,rank[i],i ? p : 1);
        y[i] = s[first].x + mv_suffix(tree,base,first,mode);
    }
}

/* Row-major finite input and separate output. For M=4,8 the caller
 * specifies the offset of the imaginary coordinate inside each 2*pair
 * head (1 for adjacent pairs, 32 for split-half Llama RoPE). */
static inline int mv_smooth(const float *x, float *out, size_t n, size_t d,
                            double t, enum mv_filter mode, unsigned m, size_t pair) {
    if (!x || !out || x == out || !n || !d || n > SIZE_MAX/d ||
        n > SIZE_MAX/(4*sizeof(mv_interval)) || !isfinite(t) || t < 0 ||
        (unsigned)mode > MV_EMA || (m && ((m != 4 && m != 8) ||
        !pair || pair > d/2 || d%(2*pair)))) return -1;
    const double p = mode == MV_MED3 ? 1/(1+t) : 2/(2+t);
    size_t base = 1;
    while (base < n) base *= 2;
    mv_sample *s = malloc(n*sizeof(*s));
    size_t *rank = malloc(n*sizeof(*rank));
    mv_interval *tree = n <= 16 ? NULL : malloc(2*base*sizeof(*tree));
    double *a = malloc(4*n*sizeof(*a));
    if (!s || !rank || (!tree && n > 16) || !a) {
        free(s); free(rank); free(tree); free(a);
        return -1;
    }
    double *y = a+n, *re = y+n, *im = re+n;
    static const double cs[] = {1,0.9238795325112867,0.7071067811865476,
        0.3826834323650898,0,-0.3826834323650898,-0.7071067811865476,
        -0.9238795325112867,-1};
    for (size_t c = 0; c < d; ++c) {
        if (m && (c/pair)%2) continue;
        if (!m) {
            for (size_t i = 0; i < n; ++i) a[i] = x[i*d+c];
            mv_choquet(a,y,n,p,mode,s,rank,tree,base);
            for (size_t i = 0; i < n; ++i) out[i*d+c] = (float)y[i];
            continue;
        }
        memset(re,0,2*n*sizeof(*re));
        for (unsigned r = 0; r < m; ++r) {
            unsigned k = r*8/m;
            double u = cs[k], v = cs[k <= 4 ? 4-k : k-4];
            for (size_t i = 0; i < n; ++i) a[i] = u*x[i*d+c] + v*x[i*d+c+pair];
            mv_choquet(a,y,n,p,mode,s,rank,tree,base);
            for (size_t i = 0; i < n; ++i) {
                re[i] += u*y[i];
                im[i] += v*y[i];
            }
        }
        for (size_t i = 0; i < n; ++i) {
            out[i*d+c] = (float)(2*re[i]/m);
            out[i*d+c+pair] = (float)(2*im[i]/m);
        }
    }
    free(a); free(tree); free(rank); free(s);
    return 0;
}

/* Branchless [2/2] core. Nearest half-turn reduction is optional. */
static inline void mv_pade(double phi, double *c, double *s) {
    /* Homogeneous coordinates avoid overflowing phi^4 at large angles. */
    double b = 1/fmax(1,fabs(phi)), a = phi*b;
    double u = a*a, v = b*b;
    double inv = 1/(u*u + 12*u*v + 144*v*v);
    *c = (u*u - 60*u*v + 144*v*v)*inv;
    *s = 12*a*b*(12*v-u)*inv;
}

static inline void mv_half_turn(double phi, double *c, double *s) {
    int q;
    double r = remquo(phi,3.14159265358979323846,&q);
    double sign = 1-2*(q&1);
    mv_pade(r,c,s);
    *c *= sign;
    *s *= sign;
}

/* Group-16 least-squares correction. The zero code has canonical scale 0. */
static inline double mv_eden(const float *y, const float *q) {
    double dot = 0, norm = 0;
    for (unsigned j = 0; j < 16; ++j) {
        dot += (double)y[j]*q[j];
        norm += (double)q[j]*q[j];
    }
    return norm ? dot/norm : 0;
}

static inline float mv_level(unsigned code, unsigned bits) {
    static const float fp4[] = {0,0.5f,1,1.5f,2,3,4,6};
    if (bits == 4) return code & 8 ? -fp4[code&7] : fp4[code];
    if (bits == 8) return (float)code-128;
    return (float)(2*code+1)-(float)(1u<<bits);
}

static inline unsigned mv_nearest(float a, unsigned bits) {
    if (bits == 4) {
        float b = fabsf(a);
        return (a < 0 ? 8u : 0u) + (b>0.25f) + (b>=0.75f) + (b>1.25f)
             + (b>=1.75f) + (b>2.5f) + (b>=3.5f) + (b>5);
    }
    if (bits == 8) return (unsigned)(nearbyintf(a)+128);
    unsigned q = (unsigned)((int)floor((double)a*0.5)+(int)(1u<<(bits-1)));
    return q < (1u<<bits) ? q : (1u<<bits)-1;
}

/* Nonnegative E4M3FN, nearest even. Used with one FP32 divisor per row. */
static inline uint8_t mv_e4m3(float a) {
    if (a >= 448) return 126;
    if (a < 0x1p-6f) return (uint8_t)nearbyintf(a*512);
    int e;
    float m = frexpf(a,&e);
    return (uint8_t)((e+5)*8+(int)nearbyintf(m*16));
}

static inline float mv_unscale(unsigned code) {
    unsigned e = code>>3;
    return ldexpf((float)((code&7)+(e ? 8 : 0)),e ? (int)e-10 : -9);
}

/* Packed payload for d/16 groups: one E4M3 byte then 2*bits code bytes
 * per group. Input magnitudes are finite FP32 activations in model range.
 * scratch[d/16] holds unrounded LS scales. Store global beside payload. */
static inline int mv_pack(const float *y, size_t d, unsigned bits,
                          uint8_t *payload, float *scratch, float *global) {
    if (!y || !payload || !scratch || !global || !d || d%16 ||
        !(bits == 2 || bits == 3 || bits == 4 || bits == 8)) return -1;
    float max_scale = 0;
    for (size_t i = 0; i < d; i += 16) {
        float peak = 0, q[16];
        for (unsigned j = 0; j < 16; ++j) {
            if (!isfinite(y[i+j])) return -1;
            if (fabsf(y[i+j]) > peak) peak = fabsf(y[i+j]);
        }
        float top = bits == 8 ? 127 : bits == 4 ? 6 : (float)((1u<<bits)-1);
        uint8_t *g = payload + (i/16)*(1+2*bits);
        memset(g,0,1+2*bits);
        for (unsigned j = 0; j < 16; ++j) {
            unsigned code = mv_nearest(peak ? (y[i+j]/peak)*top : 0,bits);
            q[j] = mv_level(code,bits);
            unsigned bit = j*bits, shift = bit%8;
            g[1+bit/8] |= (uint8_t)(code << shift);
            if (shift+bits > 8) g[2+bit/8] |= (uint8_t)(code >> (8-shift));
        }
        float scale = (float)mv_eden(y+i,q);
        scratch[i/16] = scale;
        if (scale > max_scale) max_scale = scale;
    }
    *global = max_scale/448;
    for (size_t i = 0; i < d/16; ++i)
        payload[i*(1+2*bits)] = mv_e4m3(*global ? scratch[i]/ *global : 0);
    return 0;
}

static inline int mv_unpack(const uint8_t *payload, size_t d, unsigned bits,
                            float global, float *out) {
    if (!payload || !out || !d || d%16 || !isfinite(global) || global < 0 ||
        !(bits == 2 || bits == 3 || bits == 4 || bits == 8)) return -1;
    for (size_t i = 0; i < d; i += 16) {
        const uint8_t *g = payload + (i/16)*(1+2*bits);
        if (*g > 126) return -1;
        float scale = global*mv_unscale(*g);
        for (unsigned j = 0; j < 16; ++j) {
            unsigned bit = j*bits, shift = bit%8;
            unsigned code = g[1+bit/8] >> shift;
            if (shift+bits > 8) code |= (unsigned)g[2+bit/8] << (8-shift);
            out[i+j] = scale*mv_level(code & ((1u<<bits)-1),bits);
        }
    }
    return 0;
}
#endif
