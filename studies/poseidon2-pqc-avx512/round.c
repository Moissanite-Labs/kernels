/* FIPS 204, section 7.4. All vectors have 16 signed dword lanes. */
#include "round.h"
#include <immintrin.h>
#include <string.h>

enum { Q = 8380417, N = 256 };
typedef __m512i V;
typedef struct { V high, low; } Split;
#define INLINE static inline __attribute__((always_inline))
#define SCALAR __attribute__((optimize("no-tree-vectorize"), noinline))
#define UNROLL _Pragma("GCC unroll 16")

INLINE V splat(int32_t x) { return _mm512_set1_epi32(x); }
INLINE V add(V a, V b) { return _mm512_add_epi32(a, b); }
INLINE V sub(V a, V b) { return _mm512_sub_epi32(a, b); }
INLINE V mul(V a, V b) { return _mm512_mullo_epi32(a, b); }
INLINE int gamma2(int m) { return (Q-1)/(2*m); }

INLINE Split power2(V r) {
    V high = _mm512_srli_epi32(add(r, splat(4095)), 13);
    return (Split){high, sub(r, _mm512_slli_epi32(high, 13))};
}

/* floor((r+gamma2-1)/(2*gamma2)). The two odd divisors are
 * 93 and 1023. See round_check.py for exact reciprocal certificates. */
INLINE V quotient(V r, int m) {
    V x = add(r, splat(gamma2(m)-1));
    if (m == 44)
        return _mm512_srli_epi32(mul(_mm512_srli_epi32(x, 11), splat(2819)), 18);
    return _mm512_srli_epi32(mul(_mm512_srli_epi32(x, 9), splat(16401)), 24);
}

INLINE V wrap(V raw, int m) {
    if (m == 16)
        return _mm512_and_si512(raw, splat(15));
    return _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(raw, splat(m)), raw);
}

INLINE Split decompose(V r, int m) {
    V raw = quotient(r, m);
    V low = sub(r, mul(raw, splat(2*gamma2(m))));
    __mmask16 last = _mm512_cmpeq_epi32_mask(raw, splat(m));
    return (Split){wrap(raw, m), _mm512_mask_sub_epi32(low, last, low, splat(1))};
}

INLINE V eager_hint(V r, V z, V high, int m) {
    V sum = add(r, z);
    V v = _mm512_min_epu32(sum, sub(sum, splat(Q)));
    V shifted = wrap(quotient(v, m), m);
    return _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(high, shifted), splat(1));
}

/* With H = high, the original bin is H*alpha + [a,gamma2] mod q,
 * a = -gamma2 + (H != 0). low+z is above the first lower endpoint
 * and below the second upper endpoint, even for H = 0. Only the gap
 * between these two copies changes the high bits. */
INLINE V gap_hint(Split d, V z, int m) {
    V shifted = add(d.low, z);
    __mmask16 zero = _mm512_cmpeq_epi32_mask(d.high, splat(0));
    V upper = splat(Q-gamma2(m));
    upper = _mm512_mask_sub_epi32(upper, zero, upper, splat(1));
    __mmask16 gap = _mm512_cmpgt_epi32_mask(shifted, splat(gamma2(m)))
                  & _mm512_cmple_epi32_mask(shifted, upper);
    return _mm512_maskz_mov_epi32(gap, splat(1));
}

INLINE V use_hint(Split d, V h, int m) {
    V step = _mm512_mask_sub_epi32(h, _mm512_cmple_epi32_mask(d.low, splat(0)),
                                   splat(0), h);
    V x = add(d.high, step);
    if (m == 44)
        x = _mm512_mask_add_epi32(x, _mm512_cmplt_epi32_mask(x, splat(0)), x, splat(m));
    return wrap(x, m);
}

INLINE V magnitude(V r) {
    return _mm512_min_epi32(r, sub(splat(Q), r));
}
INLINE uint32_t norm_flag(V max_abs, uint32_t bound) {
    return _mm512_cmpge_epi32_mask(max_abs, splat((int32_t)bound)) != 0;
}

void round_power2(int32_t *out, const int32_t *r) {
    UNROLL
    for (int i = 0; i < N; i += 16) {
        Split d = power2(_mm512_loadu_si512(r+i));
        _mm512_storeu_si512(out+i, d.high);
        _mm512_storeu_si512(out+N+i, d.low);
    }
}

uint32_t round_norm(const int32_t *r, uint32_t bound) {
    V largest = splat(0);
    UNROLL
    for (int i = 0; i < N; i += 16)
        largest = _mm512_max_epi32(largest, magnitude(_mm512_loadu_si512(r+i)));
    return norm_flag(largest, bound);
}

INLINE void vector_decompose(int32_t *out, const int32_t *r, int m) {
    UNROLL
    for (int i = 0; i < N; i += 16) {
        Split d = decompose(_mm512_loadu_si512(r+i), m);
        _mm512_storeu_si512(out+i, d.high);
        _mm512_storeu_si512(out+N+i, d.low);
    }
}

INLINE void vector_hint(int32_t *out, const int32_t *r, const int32_t *aux,
                        int m, int use) {
    UNROLL
    for (int i = 0; i < N; i += 16) {
        Split d = decompose(_mm512_loadu_si512(r+i), m);
        V y = _mm512_loadu_si512(aux+i);
        V result = use ? use_hint(d, y, m) : gap_hint(d, y, m);
        _mm512_storeu_si512(out+i, result);
    }
}

INLINE uint32_t pipeline(int32_t *out, const int32_t *r, const int32_t *z,
                         uint32_t bound, int m, int delayed) {
    V largest = splat(0);
    UNROLL
    for (int i = 0; i < N; i += 16) {
        V x = _mm512_loadu_si512(r+i);
        V y = _mm512_loadu_si512(z+i);
        Split p = power2(x);
        Split d = decompose(x, m);
        V h = delayed ? gap_hint(d, y, m) : eager_hint(x, y, d.high, m);
        largest = _mm512_max_epi32(largest, magnitude(x));
        _mm512_storeu_si512(out+i, p.high);
        _mm512_storeu_si512(out+N+i, p.low);
        _mm512_storeu_si512(out+2*N+i, d.high);
        _mm512_storeu_si512(out+3*N+i, d.low);
        _mm512_storeu_si512(out+4*N+i, h);
        _mm512_storeu_si512(out+5*N+i, use_hint(d, h, m));
    }
    return norm_flag(largest, bound);
}

/* Scalar specification and native differential harness, outside the CT API. */
INLINE int32_t centered(int32_t x, int32_t mod) {
    int32_t t = x % mod;
    return t > mod/2 ? t-mod : t;
}

INLINE int32_t scalar_split(int32_t x, int32_t *low, int m) {
    int32_t alpha = (Q-1)/m;
    *low = centered(x, alpha);
    if (x - *low == Q-1) {
        *low -= 1;
        return 0;
    }
    return (x - *low)/alpha;
}

INLINE int32_t scalar_hint(int32_t x, int32_t z, int32_t high, int m) {
    int32_t low;
    return scalar_split((x+z)%Q, &low, m) != high;
}

INLINE int32_t scalar_use(int32_t high, int32_t low, int h, int m) {
    return h ? (high + (low > 0 ? 1 : m-1)) % m : high;
}

INLINE uint32_t reference(int32_t *out, const int32_t *r, const int32_t *z,
                          uint32_t bound, int m) {
    uint32_t fail = 0;
    for (int i = 0; i < N; ++i) {
        int32_t x = r[i], low;
        out[N+i] = centered(x, 8192);
        out[i] = (x - out[N+i])/8192;
        int32_t high = scalar_split(x, &low, m);
        out[2*N+i] = high;
        out[3*N+i] = low;
        int32_t h = scalar_hint(x, z[i], high, m);
        out[4*N+i] = h;
        out[5*N+i] = scalar_use(high, low, h, m);
        int32_t c = centered(x, Q);
        fail |= (uint32_t)(c < 0 ? -c : c) >= bound;
    }
    return fail;
}

SCALAR void round_power2_scalar(int32_t *out, const int32_t *r) {
    for (int i=0; i<N; ++i) {
        out[N+i] = centered(r[i], 8192);
        out[i] = (r[i]-out[N+i])/8192;
    }
}

SCALAR uint32_t round_norm_scalar(const int32_t *r, uint32_t bound) {
    uint32_t fail = 0;
    for (int i=0; i<N; ++i) {
        int32_t x = centered(r[i], Q);
        fail |= (uint32_t)(x < 0 ? -x : x) >= bound;
    }
    return fail;
}

#define PRIMITIVES(m)                                                           \
SCALAR void round##m##_decompose_scalar(int32_t *out, const int32_t *r) {      \
    for (int i=0; i<N; ++i) out[i] = scalar_split(r[i], out+N+i, m);           \
}                                                                              \
SCALAR void round##m##_makehint_scalar(int32_t *out, const int32_t *r,         \
                                        const int32_t *z) {                    \
    for (int i=0; i<N; ++i) {                                                  \
        int32_t low, high = scalar_split(r[i], &low, m);                       \
        out[i] = scalar_hint(r[i], z[i], high, m);                             \
    }                                                                          \
}                                                                              \
SCALAR void round##m##_usehint_scalar(int32_t *out, const int32_t *r,          \
                                       const int32_t *h) {                     \
    for (int i=0; i<N; ++i) {                                                  \
        int32_t low, high = scalar_split(r[i], &low, m);                       \
        out[i] = scalar_use(high, low, h[i], m);                               \
    }                                                                          \
}                                                                              \
void round##m##_makehint_eager(int32_t *out, const int32_t *r,                 \
                                const int32_t *z) {                            \
    UNROLL                                                                     \
    for (int i=0; i<N; i+=16) {                                                \
        V x = _mm512_loadu_si512(r+i), y = _mm512_loadu_si512(z+i);            \
        V bit = eager_hint(x, y, wrap(quotient(x, m), m), m);                  \
        _mm512_storeu_si512(out+i, bit);                                        \
    }                                                                          \
}
PRIMITIVES(44)
PRIMITIVES(16)

#define DEFINE_ROUND(m)                                                        \
void round##m##_decompose(int32_t *out, const int32_t *r) {                     \
    vector_decompose(out, r, m);                                               \
}                                                                              \
void round##m##_makehint(int32_t *out, const int32_t *r, const int32_t *z) {    \
    vector_hint(out, r, z, m, 0);                                              \
}                                                                              \
void round##m##_usehint(int32_t *out, const int32_t *r, const int32_t *h) {     \
    vector_hint(out, r, h, m, 1);                                              \
}                                                                              \
SCALAR uint32_t round##m##_scalar(int32_t *out, const int32_t *r,              \
                                  const int32_t *z, uint32_t bound) {          \
    return reference(out, r, z, bound, m);                                     \
}                                                                              \
uint32_t round##m##_eager(int32_t *out, const int32_t *r,                      \
                          const int32_t *z, uint32_t bound) {                   \
    return pipeline(out, r, z, bound, m, 0);                                   \
}                                                                              \
uint32_t round##m##_fast(int32_t *out, const int32_t *r,                       \
                         const int32_t *z, uint32_t bound) {                    \
    return pipeline(out, r, z, bound, m, 1);                                   \
}

DEFINE_ROUND(44)
DEFINE_ROUND(16)

typedef uint32_t (*PipeFn)(int32_t *, const int32_t *, const int32_t *, uint32_t);
typedef void (*SplitFn)(int32_t *, const int32_t *);
typedef void (*HintFn)(int32_t *, const int32_t *, const int32_t *);

/* Every r and z occurs once via the affine permutation. Also test both
 * sides of each transition for each r and several common fixed offsets.
 * The final tile pads with zero. A failure returns the first bad tile and
 * a check number, both in decimal (tile_start * 100 + check). */
static int64_t sweep(int m, PipeFn scalar, PipeFn eager, PipeFn fast,
                     SplitFn split, HintFn make, HintFn second, HintFn use) {
    int32_t r[N], z[N], h[N], want[6*N], got[6*N];
    int g = gamma2(m);
    for (int base = 0; base < Q; base += N) {
        int64_t tag = 100LL*base;
        int peak = 0;
        for (int i = 0; i < N; ++i) {
            int x = base+i < Q ? base+i : 0;
            r[i] = x;
            z[i] = (int32_t)((65537LL*x + 12345) % Q);
            int mag = x > Q/2 ? Q-x : x;
            if (mag > peak) peak = mag;
        }
        uint32_t bound = (uint32_t)peak + ((base/N)&1);
        uint32_t flag = scalar(want, r, z, bound);
        if (flag != ((uint32_t)peak >= bound)) return tag+1;
        if (eager(got, r, z, bound) != flag || memcmp(want, got, sizeof want))
            return tag+2;
        if (fast(got, r, z, bound) != flag || memcmp(want, got, sizeof want))
            return tag+3;
        round_power2(got, r);
        split(got+2*N, r);
        make(got+4*N, r, z);
        use(got+5*N, r, got+4*N);
        if (memcmp(want, got, sizeof want)) return tag+4;
        if (!round_norm(r, (uint32_t)peak) || round_norm(r, (uint32_t)peak+1))
            return tag+5;
        for (int bit = 0; bit <= 1; ++bit) {
            for (int i = 0; i < N; ++i)
                h[i] = bit;
            use(got, r, h);
            for (int i = 0; i < N; ++i)
                if (got[i] != scalar_use(want[2*N+i], want[3*N+i], bit, m))
                    return tag+6+bit;
        }
        for (int test = 0; test < 8; ++test) {
            for (int i = 0; i < N; ++i) {
                int32_t low = want[3*N+i], high = want[2*N+i];
                int32_t left = g - low;
                int32_t right = Q-g-(high == 0)-low;
                switch (test) {
                    case 0: z[i] = 0; break;
                    case 1: z[i] = Q-1; break;
                    case 2: z[i] = g; break;
                    case 3: z[i] = Q-g; break;
                    case 4: z[i] = left; break;
                    case 5: z[i] = left+1; break;
                    case 6: z[i] = right; break;
                    default: z[i] = (right+1)%Q; break;
                }
            }
            make(got, r, z);
            for (int i = 0; i < N; ++i)
                if (got[i] != scalar_hint(r[i], z[i], want[2*N+i], m))
                    return tag+8+test;
            second(got+N, r, z);
            if (memcmp(got, got+N, N*sizeof(int32_t))) return tag+16+test;
        }
    }
    return 0;
}

int64_t round_verify(void) {
    int64_t check = sweep(44, round44_scalar, round44_eager, round44_fast,
                         round44_decompose, round44_makehint, round44_makehint_eager, round44_usehint);
    if (check) return -check;
    return sweep(16, round16_scalar, round16_eager, round16_fast,
                 round16_decompose, round16_makehint, round16_makehint_eager, round16_usehint);
}
