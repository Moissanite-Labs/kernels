/* FIPS 203 (Algorithms 10 to 12), FIPS 204 (Algorithms 42, 45 and 48).
 * Both vector paths include all packing, input-dependent weighting, matrix
 * products, inverse transforms and canonical stores. No external twiddle data.
 */
#include "poly.h"
#include <immintrin.h>
#include <stddef.h>
#include <stdatomic.h>

enum { K = 3329, D = 8380417, KI = -3327, DI = 58728449 };
#define INL static inline __attribute__((always_inline))
typedef __m512i V;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int16_t i16;
typedef int32_t i32;

static u32 scalar_k[8][128], scalar_d[8][128], gamma_k[128];
_Alignas(64) static i16 k_z[8][128], k_g[256], k_perm[4][4][32];
_Alignas(64) static i32 d_z[8][128], d_perm[4][4][16];
_Alignas(64) static i16 k_join[2][32];

static unsigned reverse_bits(unsigned x, unsigned n)
{
    unsigned r = 0;
    for (unsigned i = 0; i < n; ++i) {
        r = r * 2 + (x & 1);
        x >>= 1;
    }
    return r;
}

static u32 power(u64 x, unsigned n, u32 q)
{
    u64 a = 1;
    while (n) {
        if (n & 1) a = a * x % q;
        x = x * x % q;
        n >>= 1;
    }
    return (u32)a;
}

static i32 mont_const(u32 v, u32 q, unsigned bits)
{
    i32 m = (i32)(((u64)v << bits) % q);
    return m > (i32)(q / 2) ? m - (i32)q : m;
}

/* In a short stage gather lower and upper halves of all butterflies from
 * two adjacent vectors. The other two permutations restore coefficient order. */
static int lane(unsigned lane_count, unsigned len, unsigned i, unsigned p)
{
    unsigned offset = i % len;
    if (p < 2) return (int)(2 * (i - offset) + offset + p * len);
    return (int)((i / (2 * len)) * len + offset +
                 (i / len % 2) * lane_count + (p - 2) * lane_count / 2);
}

void poly_init(void)
{
    for (unsigned i = 0; i < 128; ++i) {
        u32 g = power(17, 2 * reverse_bits(i, 7) + 1, K);
        gamma_k[i] = g;
        k_g[2*i] = k_g[2*i+1] = (i16)mont_const(g, K, 16);
        for (unsigned s = 0; s < 8; ++s) {
            unsigned m = (256u >> s) - 1 - (i >> s);
            u32 z = power(1753, reverse_bits(m, 8), D);
            scalar_d[s][i] = z;
            d_z[s][i] = mont_const(z, D, 32);
            if (s) {
                z = power(17, reverse_bits(m, 7), K);
                scalar_k[s][i] = z;
                k_z[s][i] = (i16)mont_const(z, K, 16);
            }
        }
    }
    for (unsigned i = 0; i < 32; ++i) {
        k_join[0][i] = (i16)((i & ~1u) + (i & 1) * 32);
        k_join[1][i] = k_join[0][i] + 1;
        for (unsigned s = 0; s < 4; ++s) {
            for (unsigned p = 0; p < 4; ++p) {
                k_perm[s][p][i] = (i16)lane(32, 2u << s, i, p);
                if (i < 16) d_perm[s][p][i] = lane(16, 1u << s, i, p);
            }
        }
    }
}

INL void scalar_product(u32 *out, const u32 *a, const u32 *b,
                        unsigned rows, unsigned cols, u32 q)
{
    for (unsigned r = 0; r < rows; ++r) {
        u32 *x = out + r * 256;
        for (unsigned i = 0; i < 256; ++i) x[i] = 0;
        for (unsigned j = 0; j < cols; ++j) {
            const u32 *ar = a + (r * cols + j) * 256;
            const u32 *bj = b + j * 256;
            if (q == K) {
                for (unsigned i = 0; i < 256; i += 2) {
                    u64 u = ar[i], v = ar[i+1];
                    x[i] = (u32)((x[i] + u * bj[i] + v * bj[i+1] * gamma_k[i/2]) % K);
                    x[i+1] = (u32)((x[i+1] + u * bj[i+1] + v * bj[i]) % K);
                }
            } else {
                for (unsigned i = 0; i < 256; ++i)
                    x[i] = (u32)((x[i] + (u64)ar[i] * bj[i]) % D);
            }
        }
        for (unsigned s = q == K; s < 8; ++s) {
            unsigned len = 1u << s;
            for (unsigned i = 0; i < 256; i += 2 * len) {
                u64 z = q == K ? scalar_k[s][i/2] : scalar_d[s][i/2];
                for (unsigned j = i; j < i + len; ++j) {
                    u32 u = x[j], v = x[j + len];
                    x[j] = (u + v) % q;
                    x[j + len] = (u32)((v + q - u) * z % q);
                }
            }
        }
        u64 inv = q == K ? 3303u : 8347681u;
        for (unsigned i = 0; i < 256; ++i) x[i] = (u32)(x[i] * inv % q);
    }
}

#define DEF_SCALAR(name, k, l, mod) \
    __attribute__((optimize("no-tree-vectorize"))) \
    void poly_##name##_scalar(u32 *restrict o, const u32 *restrict a, \
                              const u32 *restrict b) \
    { scalar_product(o, a, b, k, l, mod); }
DEF_SCALAR(kem3, 3, 3, K)
DEF_SCALAR(kem4, 4, 4, K)
DEF_SCALAR(dsa65, 6, 5, D)
DEF_SCALAR(dsa87, 8, 7, D)

/* Signed Montgomery reduction. m and the product have identical low
 * words, so subtracting the signed high halves is exact. */
INL V k_redc(V lo, V hi)
{
    V m = _mm512_mullo_epi16(lo, _mm512_set1_epi16(KI));
    return _mm512_sub_epi16(hi, _mm512_mulhi_epi16(m, _mm512_set1_epi16(K)));
}

INL V k_mul(V x, V z)
{
    return k_redc(_mm512_mullo_epi16(x, z), _mm512_mulhi_epi16(x, z));
}

INL V k_canon(V x)
{
    return _mm512_mask_add_epi16(x, _mm512_movepi16_mask(x), x, _mm512_set1_epi16(K));
}

INL V k_add(V x, V y)
{
    V t = _mm512_add_epi16(x, y), q = _mm512_set1_epi16(K);
    return _mm512_mask_sub_epi16(t, _mm512_cmpge_epi16_mask(t, q), t, q);
}

INL V k_barrett(V x)
{
    V hi = _mm512_mulhi_epi16(x, _mm512_set1_epi16(20159));
    V quot = _mm512_mulhrs_epi16(hi, _mm512_set1_epi16(32));
    return _mm512_sub_epi16(x, _mm512_mullo_epi16(quot, _mm512_set1_epi16(K)));
}

INL V k_pack(const u32 *x)
{
    __m256i left = _mm512_cvtepi32_epi16(_mm512_loadu_si512(x));
    __m256i right = _mm512_cvtepi32_epi16(_mm512_loadu_si512(x+16));
    return _mm512_inserti64x4(_mm512_castsi256_si512(left), right, 1);
}

INL void k_store(u32 *out, V x)
{
    _mm512_storeu_si512(out, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(x)));
    _mm512_storeu_si512(out+16, _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(x, 1)));
}

INL V k_reduce_pair(V even, V odd)
{
    V lo = _mm512_permutex2var_epi16(even, _mm512_load_si512(k_join[0]), odd);
    V hi = _mm512_permutex2var_epi16(even, _mm512_load_si512(k_join[1]), odd);
    return k_redc(lo, hi);
}

typedef struct { V even, odd; } dual_k;

INL dual_k k_weight(const u32 *bj, unsigned i)
{
    V x = k_pack(bj);
    V gx = k_canon(k_mul(x, _mm512_load_si512(k_g + i)));
    dual_k weights = { _mm512_mask_blend_epi16(0xaaaaaaaau, x, gx),
                       _mm512_rol_epi32(x, 16) };
    return weights;
}

/* For a pair a0,a1, use a dot against (b0,gamma*b1) and (b1,b0).
 * The eager path canonicalizes each base product before adding columns. */
INL V k_dot(const u32 *a, const dual_k *weights, unsigned cols, int lazy)
{
    V even = _mm512_setzero_si512(), odd = even, sum = even;
    for (unsigned j = 0; j < cols; ++j) {
        V u = k_pack(a + 256*j);
        even = _mm512_dpwssd_epi32(even, u, weights[j].even);
        odd = _mm512_dpwssd_epi32(odd, u, weights[j].odd);
        if (!lazy) {
            V v = k_canon(k_reduce_pair(even, odd));
            sum = j ? k_add(sum, v) : v;
            even = odd = _mm512_setzero_si512();
        }
    }
    return lazy ? k_reduce_pair(even, odd) : sum;
}

INL void k_stage(V x[8], unsigned s, int lazy)
{
    unsigned len = 1u << s;
    for (unsigned j = 0; j < 128; j += 32) {
        unsigned i = len < 32 ? j / 16 : (j + j / len * len) / 32;
        unsigned h = i + (len < 32 ? 1 : len / 32);
        V u = x[i], v = x[h];
        if (len < 32) {
            u = _mm512_permutex2var_epi16(x[i], _mm512_load_si512(k_perm[s-1][0]), x[h]);
            v = _mm512_permutex2var_epi16(x[i], _mm512_load_si512(k_perm[s-1][1]), x[h]);
        }
        V sum = lazy ? _mm512_add_epi16(u, v) : k_add(u, v);
        V diff = _mm512_sub_epi16(v, u);
        if (!lazy) diff = k_canon(diff);
        V t = k_mul(diff, _mm512_load_si512(k_z[s] + j));
        if (!lazy) t = k_canon(t);
        if (lazy && s == 3) {
            sum = k_barrett(sum);
            t = k_barrett(t);
        }
        if (len < 32) {
            x[i] = _mm512_permutex2var_epi16(sum, _mm512_load_si512(k_perm[s-1][2]), t);
            x[h] = _mm512_permutex2var_epi16(sum, _mm512_load_si512(k_perm[s-1][3]), t);
        } else {
            x[i] = sum;
            x[h] = t;
        }
    }
}

INL void kem(u32 *restrict out, const u32 *restrict a,
             const u32 *restrict b, unsigned k, int lazy)
{
    dual_k weights[8][4];
    for (unsigned i = 0; i < 8; ++i)
        for (unsigned j = 0; j < k; ++j)
            weights[i][j] = k_weight(b + 256*j + i*32, i*32);

    for (unsigned r = 0; r < k; ++r) {
        /* Keep loads of twiddles inside this row to limit register pressure. */
        atomic_signal_fence(memory_order_seq_cst);
        V x[8];
        for (unsigned i = 0; i < 8; ++i)
            x[i] = k_dot(a + 256*r*k + i*32, weights[i], k, lazy);
        k_stage(x, 1, lazy);
        k_stage(x, 2, lazy);
        k_stage(x, 3, lazy);
        k_stage(x, 4, lazy);
        k_stage(x, 5, lazy);
        k_stage(x, 6, lazy);
        k_stage(x, 7, lazy);
        /* (2^16)^2 / 128 cancels both Montgomery factors. */
        for (unsigned i = 0; i < 8; ++i)
            k_store(out + 256*r + 32*i, k_canon(k_mul(x[i], _mm512_set1_epi16(1441))));
    }
}

INL V d_add(V x, V y)
{
    V t = _mm512_add_epi32(x, y), q = _mm512_set1_epi32(D);
    return _mm512_mask_sub_epi32(t, _mm512_cmpge_epi32_mask(t, q), t, q);
}

INL V d_canon(V x)
{
    return _mm512_mask_add_epi32(x, _mm512_movepi32_mask(x), x, _mm512_set1_epi32(D));
}

INL V d_numer(V x)
{
    V m = _mm512_mul_epi32(x, _mm512_set1_epi32(DI));
    return _mm512_sub_epi64(x, _mm512_mul_epi32(m, _mm512_set1_epi32(D)));
}

INL V d_reduce_blocks(V lo, V hi)
{
    const V idx = _mm512_setr_epi32(1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31);
    return _mm512_permutex2var_epi32(d_numer(lo), idx, d_numer(hi));
}

/* After the first inverse stage, both lanes of a pair share a twiddle. */
INL V d_mul(V x, V y, int paired)
{
    V a = _mm512_mul_epi32(x, y);
    V b = _mm512_mul_epi32(_mm512_srli_epi64(x, 32), paired ? y : _mm512_srli_epi64(y, 32));
    return _mm512_mask_blend_epi32(0xaaaa, _mm512_srli_epi64(d_numer(a), 32), d_numer(b));
}

INL V d_load(const u32 *x)
{
    return _mm512_cvtepu32_epi64(_mm256_loadu_si256((const __m256i *)x));
}

INL V d_dot(const u32 *a, const u32 *b, unsigned cols, int lazy)
{
    V lo = _mm512_setzero_si512(), hi = lo, sum = lo;
    for (unsigned j = 0; j < cols; ++j) {
        const u32 *ar = a + j * 256, *bj = b + j * 256;
        lo = _mm512_madd52lo_epu64(lo, d_load(ar), d_load(bj));
        hi = _mm512_madd52lo_epu64(hi, d_load(ar+8), d_load(bj+8));
        if (!lazy) {
            V v = d_canon(d_reduce_blocks(lo, hi));
            sum = j ? d_add(sum, v) : v;
            lo = hi = _mm512_setzero_si512();
        }
    }
    return lazy ? d_reduce_blocks(lo, hi) : sum;
}

INL void d_stage(V x[16], unsigned s, int lazy)
{
    unsigned len = 1u << s;
    for (unsigned j = 0; j < 128; j += 16) {
        unsigned i = len < 16 ? j / 8 : (j + j / len * len) / 16;
        unsigned h = i + (len < 16 ? 1 : len / 16);
        V u = x[i], v = x[h];
        if (len < 16) {
            u = _mm512_permutex2var_epi32(x[i], _mm512_load_si512(d_perm[s][0]), x[h]);
            v = _mm512_permutex2var_epi32(x[i], _mm512_load_si512(d_perm[s][1]), x[h]);
        }
        V sum = lazy ? _mm512_add_epi32(u, v) : d_add(u, v);
        V diff = _mm512_sub_epi32(v, u);
        if (!lazy) diff = d_canon(diff);
        V t = d_mul(diff, _mm512_load_si512(d_z[s] + j), s > 0);
        if (!lazy) t = d_canon(t);
        if (len < 16) {
            x[i] = _mm512_permutex2var_epi32(sum, _mm512_load_si512(d_perm[s][2]), t);
            x[h] = _mm512_permutex2var_epi32(sum, _mm512_load_si512(d_perm[s][3]), t);
        } else {
            x[i] = sum;
            x[h] = t;
        }
    }
}

INL void dsa(u32 *restrict out, const u32 *restrict a,
             const u32 *restrict b, unsigned k, unsigned l, int lazy)
{
    for (unsigned r = 0; r < k; ++r) {
        /* Keep loads of twiddles inside this row to limit register pressure. */
        atomic_signal_fence(memory_order_seq_cst);
        V x[16];
        for (unsigned i = 0; i < 16; ++i)
            x[i] = d_dot(a + r*l*256 + 16*i, b + 16*i, l, lazy);
        d_stage(x, 0, lazy);
        d_stage(x, 1, lazy);
        d_stage(x, 2, lazy);
        d_stage(x, 3, lazy);
        d_stage(x, 4, lazy);
        d_stage(x, 5, lazy);
        d_stage(x, 6, lazy);
        d_stage(x, 7, lazy);
        /* (2^32)^2 / 256 cancels both Montgomery factors. */
        for (unsigned i = 0; i < 16; ++i)
            _mm512_storeu_si512(out + 256*r + 16*i,
                d_canon(d_mul(x[i], _mm512_set1_epi32(41978), 1)));
    }
}

#define DEFINE_VECTOR(name, variant, fn, ...) \
    void poly_##name##_##variant(u32 *restrict o, const u32 *restrict a, \
                                  const u32 *restrict b) \
    { fn(o, a, b, __VA_ARGS__); }
DEFINE_VECTOR(kem3, eager, kem, 3, 0)
DEFINE_VECTOR(kem3, delayed, kem, 3, 1)
DEFINE_VECTOR(kem4, eager, kem, 4, 0)
DEFINE_VECTOR(kem4, delayed, kem, 4, 1)
DEFINE_VECTOR(dsa65, eager, dsa, 6, 5, 0)
DEFINE_VECTOR(dsa65, delayed, dsa, 6, 5, 1)
DEFINE_VECTOR(dsa87, eager, dsa, 8, 7, 0)
DEFINE_VECTOR(dsa87, delayed, dsa, 8, 7, 1)

/* Verifier-only interfaces. Each test operates on full SIMD blocks. */
void poly_test_k_base(u32 *out, const u32 *a, const u32 *b)
{
    for (unsigned i = 0; i < 256; i += 32) {
        dual_k w = k_weight(b+i, i);
        k_store(out+i, k_canon(k_dot(a+i, &w, 1, 1)));
    }
}

void poly_test_k_red(i16 *barrett, i16 *mont, const i16 *x, const i16 *y, size_t n)
{
    for (size_t i = 0; i < n; i += 32) {
        V v = _mm512_loadu_si512(x+i);
        _mm512_storeu_si512(barrett+i, k_barrett(v));
        _mm512_storeu_si512(mont+i, k_mul(v, _mm512_loadu_si512(y+i)));
    }
}
