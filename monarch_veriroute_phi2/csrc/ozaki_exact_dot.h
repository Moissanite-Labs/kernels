/* SPDX-License-Identifier: Apache-2.0
 *
 * Independent C11 implementation of centered Ozaki-II CRT for signed bytes
 * and a separate, unscaled binary64 dot oracle. Moduli and guard witness
 * follow h1neolzr7f/veric-systems, vs_ozaki_crt.h. See README for sources.
 */
#ifndef SILIKERNELS_OZAKI_EXACT_DOT_H
#define SILIKERNELS_OZAKI_EXACT_DOT_H

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

enum ozaki_status { OZAKI_OK, OZAKI_RANGE, OZAKI_INVALID };
static const uint8_t ozaki_moduli[] = {127, 125, 121, 119, 113, 109, 107, 103};

static inline uint64_t ozaki_kmax(unsigned count, unsigned a, unsigned b)
{
    uint64_t m;
    if (count == 3) m = UINT64_C(1920875);
    else if (count == 8) m = UINT64_C(31029302227895125);
    else return 0;
    return a && b ? m / 2 / a / b : UINT64_MAX;
}

/* The following unchecked CRT helpers operate on the first 3 or 8 moduli
 * above. Use ozaki_crt_dot for guarded reconstruction. Garner accepts
 * nonnegative residues below each modulus. inv[i] is the inverse of
 * product(moduli[0:i]) modulo moduli[i]. Each prefix product fits int64_t. */
static inline int64_t ozaki_garner(const uint8_t *residues, unsigned count)
{
    static const uint8_t inv[] = {1, 63, 116, 31, 102, 74, 56, 60};
    int64_t z = 0, prefix = 1;
    for (unsigned i = 0; i < count; ++i) {
        int m = ozaki_moduli[i];
        int diff = residues[i] + m - (int)(z % m);
        z += prefix * (diff * inv[i] % m);
        prefix *= m;
    }
    return z > prefix / 2 ? z - prefix : z;
}

#if defined(__AVX2__)
/* For m in [103,127], one addition or subtraction of m suffices even
 * for -128. The first subtraction and last addition are lane-wise. */
static inline __m256i ozaki_center_bytes(const int8_t *a, int m)
{
    __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)a);
    __m256i hi = _mm256_cmpgt_epi8(x, _mm256_set1_epi8((char)(m / 2)));
    __m256i lo = _mm256_cmpgt_epi8(_mm256_set1_epi8((char)(-m / 2)), x);
    __m256i mod = _mm256_set1_epi8((char)m);
    return _mm256_add_epi8(_mm256_sub_epi8(x, _mm256_and_si256(hi, mod)),
                           _mm256_and_si256(lo, mod));
}
#endif

static inline uint8_t ozaki_residue(const int8_t *a, const int8_t *b, size_t n, int m)
{
    int32_t sum = 0;
    while (n) {
        /* Even the scalar path is bounded by 65536 * 128^2 + 126. */
        size_t len = n < 65536 ? n : 65536;
        size_t i = 0;
#if defined(__AVX2__)
        __m256i acc = _mm256_setzero_si256();
        for (; i + 32 <= len; i += 32) {
            __m256i x = ozaki_center_bytes(a + i, m);
            __m256i y = ozaki_center_bytes(b + i, m);
            /* Each pair fits int16_t since 2 * 63^2 = 7938. */
            __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(y, x));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
        int32_t lanes[8];
        memcpy(lanes, &acc, sizeof lanes);
        for (size_t j = 0; j < 8; ++j) sum += lanes[j];
#endif
        for (; i < len; ++i) sum += (a[i] % m) * (b[i] % m);
        sum %= m;
        a += len;
        b += len;
        n -= len;
    }
    return (uint8_t)(sum < 0 ? sum + m : sum);
}

/* Use measured maxima so callers cannot accidentally understate the bound.
 * On a range error *out is untouched, even when cancellation might save it. */
static inline enum ozaki_status ozaki_crt_dot(const int8_t *a, const int8_t *b,
                                               size_t n, unsigned count, int64_t *out)
{
    if (!out || (n && (!a || !b)) || (count != 3 && count != 8)) return OZAKI_INVALID;
    unsigned xmax = 0, ymax = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned x = (unsigned)(a[i] < 0 ? -a[i] : a[i]);
        unsigned y = (unsigned)(b[i] < 0 ? -b[i] : b[i]);
        if (x > xmax) xmax = x;
        if (y > ymax) ymax = y;
    }
    if (n > ozaki_kmax(count, xmax, ymax)) return OZAKI_RANGE;
    uint8_t residues[8];
    for (unsigned j = 0; j < count; ++j)
        residues[j] = ozaki_residue(a, b, n, ozaki_moduli[j]);
    *out = ozaki_garner(residues, count);
    return OZAKI_OK;
}

/* Exact floating-point dot product, with no intermediate FP multiply.
 * Assumes IEEE interchange layouts with the host's integer byte order.
 * Positive and negative products have separate unsigned 4608-bit banks.
 * A finite binary64 product has magnitude < 2^2048 and is a multiple of
 * 2^-2148. Even SIZE_MAX products occupy at most 2048 + 2148 + 64 bits.
 * Binary32 needs only 256 + 298 + 64 bits for the same binary64 result.
 */
_Static_assert(sizeof(size_t) <= 8 && FLT_RADIX == 2 &&
               sizeof(double) == 8 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 &&
               sizeof(float) == 4 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "IEEE binary64 and binary32 required");

static inline void ozaki_add_word(uint64_t *p, uint64_t x)
{
    *p += x;
    if (*p < x) {
        do { ++p; } while (++*p == 0);
    }
}

/* frac and limit describe the input format. The compiler specializes
 * the 24 x 24 case to a single 64-bit product. specials encodes the set
 * of infinite signs seen, with both signs also representing NaN. */
static inline void ozaki_product(uint64_t *pos, uint64_t *neg, uint64_t a, uint64_t b,
                                 unsigned frac, unsigned limit, unsigned *specials)
{
    unsigned ea = (unsigned)(a >> frac) & limit;
    unsigned eb = (unsigned)(b >> frac) & limit;
    unsigned sign = (unsigned)((a ^ b) >> frac) > limit;
    uint64_t hidden = UINT64_C(1) << frac;
    uint64_t x = (a & (hidden - 1)) | (ea ? hidden : 0);
    uint64_t y = (b & (hidden - 1)) | (eb ? hidden : 0);
    if (ea == limit || eb == limit) {
        if (!x || !y || (ea == limit && x != hidden) || (eb == limit && y != hidden))
            *specials = 3;
        else
            *specials |= 1u << sign;
        return;
    }
    if (!x || !y) return;
    /* Normal exponent E contributes E-1 bits above the subnormal unit. */
    unsigned offset = (ea ? ea - 1 : 0) + (eb ? eb - 1 : 0);
    uint64_t *w = (sign ? neg : pos) + offset / 64;
    unsigned s = offset % 64;
    uint64_t lo = x * y, hi = 0;
    if (frac > 31) {
        uint64_t base = (uint64_t)(uint32_t)x * (uint32_t)y;
        uint64_t cross = (x >> 32) * (uint32_t)y + (y >> 32) * (uint32_t)x;
        hi = (x >> 32) * (y >> 32) + (cross >> 32) + (lo < base);
    }
    ozaki_add_word(w, lo << s);
    ozaki_add_word(w + 1, (hi << s) | (s ? lo >> (64 - s) : 0));
    if (s && hi) ozaki_add_word(w + 2, hi >> (64 - s));
}

static inline double ozaki_finish(uint64_t *pos, uint64_t *neg, unsigned words,
                                   int origin, unsigned specials)
{
    if (specials) return specials == 3 ? NAN : (specials == 2 ? -INFINITY : INFINITY);
    while (words && pos[words - 1] == neg[words - 1]) --words;
    if (!words) return 0.0;
    int sign = pos[words - 1] < neg[words - 1];
    uint64_t *mag = sign ? neg : pos;
    uint64_t *sub = sign ? pos : neg;
    uint64_t borrow = 0;
    for (unsigned i = 0; i < words; ++i) {
        uint64_t next = (mag[i] < sub[i]) || (mag[i] == sub[i] && borrow);
        mag[i] -= sub[i] + borrow;
        borrow = next;
    }
    while (!mag[words - 1]) --words;
    int top = (int)(words - 1) * 64;
    uint64_t msw = mag[words - 1];
    for (int step = 32; step; step /= 2) {
        if (msw >> step) {
            msw >>= step;
            top += step;
        }
    }
    int exponent = top - origin;
    if (exponent > 1023) return sign ? -INFINITY : INFINITY;
    if (exponent < -1022) exponent = -1022;
    int drop = exponent - 52 + origin;
    uint64_t bits;
    if (drop <= 0) {
        bits = mag[0] << -drop;
    } else {
        /* Extract the retained significand, guard and sticky bits. The
         * guard may lie above the most significant nonzero word. */
        unsigned w = (unsigned)(drop - 1) / 64;
        unsigned s = (unsigned)(drop - 1) % 64;
        uint64_t guard_word = w < words ? mag[w] : 0;
        uint64_t sticky = guard_word & ((UINT64_C(1) << s) - 1);
        for (unsigned i = 0; i < w && i < words; ++i) sticky |= mag[i];
        bits = s == 63 ? 0 : guard_word >> (s + 1);
        if (w + 1 < words) bits |= mag[w + 1] << (63 - s);
        if (((guard_word >> s) & 1) && (sticky || (bits & 1))) ++bits;
    }
    /* The implicit one adds the last exponent unit. A carry from rounding
     * also handles transitions into normal range and out to infinity. */
    bits += (uint64_t)(exponent + 1022) << 52;
    bits |= (uint64_t)sign << 63;
    double result;
    memcpy(&result, &bits, sizeof result);
    return result;
}

static inline double ozaki_exact_dot(const double *a, const double *b, size_t n)
{
    if (n && (!a || !b)) return NAN;
    uint64_t pos[72] = {0}, neg[72] = {0};
    unsigned specials = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t x, y;
        memcpy(&x, a + i, sizeof x);
        memcpy(&y, b + i, sizeof y);
        ozaki_product(pos, neg, x, y, 52, 2047, &specials);
    }
    return ozaki_finish(pos, neg, 72, 2148, specials);
}

static inline double ozaki_exact_dot_f32(const float *a, const float *b, size_t n)
{
    if (n && (!a || !b)) return NAN;
    uint64_t pos[10] = {0}, neg[10] = {0};
    unsigned specials = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x, y;
        memcpy(&x, a + i, sizeof x);
        memcpy(&y, b + i, sizeof y);
        ozaki_product(pos, neg, x, y, 23, 255, &specials);
    }
    return ozaki_finish(pos, neg, 10, 298, specials);
}
#endif
