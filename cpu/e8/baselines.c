// SPDX-License-Identifier: Apache-2.0 AND MIT
// CPU benchmark comparators for little-endian x86. These are local fused
// kernels with Q5 inputs, not timings of llama.cpp or of a Q8_K pipeline.
#include "baselines.h"
#include <immintrin.h>
#include <string.h>

/*
 * The following 256 compressed magnitude codes are kgrid_2bit_256 from
 * ggml-org/llama.cpp, ggml/src/ggml-quants.c at
 * 882b189482d5af48c62cda25280992001f4b3720. The author's notice follows.
 *
 * MIT License
 *
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
static const uint16_t kgrid_2bit_256[256] = {
        0,     2,     5,     8,    10,    17,    20,    32,    34,    40,    42,    65,    68,    80,    88,    97,
      100,   128,   130,   138,   162,   257,   260,   272,   277,   320,   388,   408,   512,   514,   546,   642,
     1025,  1028,  1040,  1057,  1060,  1088,  1090,  1096,  1120,  1153,  1156,  1168,  1188,  1280,  1282,  1288,
     1312,  1350,  1385,  1408,  1425,  1545,  1552,  1600,  1668,  1700,  2048,  2053,  2056,  2068,  2088,  2113,
     2116,  2128,  2130,  2184,  2308,  2368,  2562,  2580,  4097,  4100,  4112,  4129,  4160,  4192,  4228,  4240,
     4245,  4352,  4360,  4384,  4432,  4442,  4480,  4644,  4677,  5120,  5128,  5152,  5157,  5193,  5248,  5400,
     5474,  5632,  5654,  6145,  6148,  6160,  6208,  6273,  6400,  6405,  6560,  6737,  8192,  8194,  8202,  8260,
     8289,  8320,  8322,  8489,  8520,  8704,  8706,  9217,  9220,  9232,  9280,  9302,  9472,  9537,  9572,  9872,
    10248, 10272, 10388, 10820, 16385, 16388, 16400, 16408, 16417, 16420, 16448, 16456, 16470, 16480, 16513, 16516,
    16528, 16640, 16672, 16737, 16768, 16773, 16897, 16912, 16968, 16982, 17000, 17408, 17416, 17440, 17536, 17561,
    17682, 17700, 17920, 18433, 18436, 18448, 18496, 18501, 18688, 18776, 18785, 18818, 19013, 19088, 20480, 20488,
    20497, 20505, 20512, 20608, 20616, 20740, 20802, 20900, 21137, 21648, 21650, 21770, 22017, 22100, 22528, 22545,
    22553, 22628, 22848, 23048, 24580, 24592, 24640, 24680, 24832, 24917, 25112, 25184, 25600, 25605, 25872, 25874,
    25988, 26690, 32768, 32770, 32778, 32833, 32898, 33028, 33048, 33088, 33297, 33793, 33796, 33808, 33813, 33856,
    33888, 34048, 34118, 34196, 34313, 34368, 34400, 34818, 35076, 35345, 36868, 36880, 36900, 36928, 37025, 37142,
    37248, 37445, 37888, 37922, 37956, 38225, 39041, 39200, 40962, 41040, 41093, 41225, 41472, 42008, 43088, 43268,
};

static const uint8_t levels[3] = {8, 25, 43};
static long long grid[256];

bool base_init(void) {
    // Check the expanded bytes against the upstream iq2xxs_grid (FNV-1a).
    uint64_t h = UINT64_C(14695981039346656037);
    for (unsigned i = 0; i < 256; ++i) {
        uint64_t q = 0;
        for (unsigned j = 0; j < 8; ++j) {
            unsigned index = (kgrid_2bit_256[i] >> (2*j)) & 3;
            if (index >= 3) return false;
            q |= (uint64_t)levels[index] << (8*j);
            h = (h ^ levels[index]) * UINT64_C(1099511628211);
        }
        grid[i] = (long long)q;
    }
    return h == UINT64_C(0xbb4ee025b5ac6e8e);
}

size_t base_stride(int fmt, size_t k) {
    if (fmt == BASE_INT2) return k/4 + sizeof(float);
    return ((k + 255)/256) * (fmt == BASE_Q2_K ? 84 : 66);
}

static uint64_t random_word(uint64_t *seed) {
    uint64_t z = (*seed += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

void base_fill(int fmt, size_t k, size_t rows, uint8_t *data, uint64_t seed) {
    // Every bit pattern is legal for the code, local scale and sign fields.
    // Global scales vary independently in {1,...,32}/256.
    size_t n = base_stride(fmt, k);
    for (size_t r = 0; r < rows; ++r, data += n) {
        for (size_t j = 0; j < n; j += 8) {
            uint64_t z = random_word(&seed);
            memcpy(data+j, &z, n-j < 8 ? n-j : 8);
        }
        if (fmt == BASE_INT2) {
            float s = (1 + (data[k/4] & 31)) / 256.f;
            memcpy(data+k/4, &s, sizeof s);
        } else {
            size_t block = fmt == BASE_Q2_K ? 84 : 66;
            size_t start = fmt == BASE_Q2_K ? 80 : 0;
            size_t end = fmt == BASE_Q2_K ? 84 : 2;
            for (size_t j = 0; j < n; j += block) {
                for (size_t a = start; a < end; a += 2) {
                    uint16_t s = _cvtss_sh((1 + (data[j+a] & 31))/256.f, 0);
                    memcpy(data+j+a, &s, sizeof s);
                }
            }
        }
    }
}

static double half(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return _cvtsh_ss(v);
}

static uint32_t word(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

// Each 16-bit word holds eight consecutive 2-bit fields.
static inline __m512i int2_dot(__m512i sum, const uint8_t *p, const int8_t *x) {
    __m512i packed = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i *)p));
    __m512i lanes = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0e0c0a0806040200), packed);
    return _mm512_dpbusd_epi32(sum, _mm512_and_si512(lanes, _mm512_set1_epi8(3)),
                               _mm512_loadu_si512(x));
}

static double int2(const uint8_t *p, const int8_t *x, size_t k, int bias) {
    __m512i sums[4] = {0};
    size_t j = 0;
    for (; j+256 <= k; j += 256) {
        for (int a = 0; a < 4; ++a) {
            sums[a] = int2_dot(sums[a], p+j/4+a*16, x+j+a*64);
        }
    }
    for (; j < k; j += 64) sums[0] = int2_dot(sums[0], p+j/4, x+j);
    __m512i sum = _mm512_add_epi32(_mm512_add_epi32(sums[0], sums[1]),
                                   _mm512_add_epi32(sums[2], sums[3]));
    float d;
    memcpy(&d, p+k/4, sizeof d);
    return (2*_mm512_reduce_add_epi32(sum) - bias) * ((double)d/32);
}

// Fold two groups of eight partial sums, then widen to preserve exact scaling.
static __m512d fold(__m512i v) {
    return _mm512_cvtepi32_pd(_mm256_add_epi32(_mm512_castsi512_si256(v),
                                               _mm512_extracti64x4_epi64(v, 1)));
}

static double q2_k(const uint8_t *p, const int8_t *x, size_t nb, const __m256i *sums) {
    const __m512i shifts = _mm512_set_epi64(0x200000002, 0x200000002, 0x200000002,
                                           0x200000002, 0, 0, 0, 0);
    const __m512i idx = _mm512_setr_epi32(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
    __m512d y = _mm512_setzero_pd();
    for (size_t b = 0; b < nb; ++b, p += 84, x += 256) {
        __m128i scales = _mm_loadu_si128((const __m128i *)p);
        __m512i sc = _mm512_cvtepu8_epi32(_mm_and_si128(scales, _mm_set1_epi8(15)));
        __m256i mn = _mm256_srli_epi16(_mm256_cvtepu8_epi16(scales), 4);
        __m512i packed = _mm512_loadu_si512(p+16);
        __m512i sum = _mm512_setzero_si512();
        // Each 32-byte stripe contains four 2-bit planes of 32 weights.
        for (int h = 0; h < 2; ++h) {
            __m512i stripe = h ? _mm512_shuffle_i32x4(packed, packed, 0xee)
                               : _mm512_shuffle_i32x4(packed, packed, 0x44);
            __m512i pair = _mm512_srlv_epi32(stripe, shifts);
            for (int a = 0; a < 2; ++a) {
                int j = 2*h + a;
                __m512i q = _mm512_and_si512(_mm512_srli_epi32(pair, 4*a), _mm512_set1_epi8(3));
                __m512i local = _mm512_permutexvar_epi32(_mm512_add_epi32(idx, _mm512_set1_epi32(4*j)), sc);
                __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q,
                                                  _mm512_loadu_si512(x+j*64));
                // |dot| <= 1536. Its low i16 is signed, high i16 pairs with zero.
                sum = _mm512_dpwssd_epi32(sum, dot, local);
            }
        }
        __m512d correction = _mm512_cvtepi32_pd(_mm256_madd_epi16(mn, sums[b]));
        y = _mm512_fmadd_pd(fold(sum), _mm512_set1_pd(half(p+80)), y);
        y = _mm512_fnmadd_pd(correction, _mm512_set1_pd(half(p+82)), y);
    }
    return _mm512_reduce_add_pd(y) / 32;
}

static double iq2_xxs(const uint8_t *p, const int8_t *x, size_t nb) {
    __m512d y = _mm512_setzero_pd();
    for (size_t b = 0; b < nb; ++b, p += 66, x += 256) {
        __m512i sum = _mm512_setzero_si512();
        // Extract the four 7-bit fields in each group at offsets 32,
        // 39, 46, 53. Restore even parity in bit 7 of each sign mask.
        __m512i raw = _mm512_loadu_si512(p+2);
        __m512i fields = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x352e2720352e2720), raw);
        __m256i low = _mm256_and_si256(_mm512_cvtepi64_epi32(fields), _mm256_set1_epi8(0x7f));
        __m256i parity = _mm256_slli_epi16(_mm256_and_si256(_mm256_popcnt_epi8(low), _mm256_set1_epi8(1)), 7);
        uint64_t signs[4];
        _mm256_storeu_si256((__m256i *)signs, _mm256_or_si256(low, parity));
        __m512i scales = _mm512_add_epi32(_mm512_set1_epi32(1),
                                            _mm512_slli_epi32(_mm512_srli_epi32(raw, 28), 1));
        for (int j = 0; j < 4; ++j) {
            __mmask64 neg = (__mmask64)signs[j];
            const uint8_t *a = p + 2 + 16*j;
            __m512i g = _mm512_setr_epi64(grid[a[0]], grid[a[1]], grid[a[2]], grid[a[3]],
                                          grid[a[8]], grid[a[9]], grid[a[10]], grid[a[11]]);
            __m512i v = _mm512_loadu_si512(x + 64*j);
            // Fold signs into the grid, preserving abs(-128) as unsigned 128.
            neg ^= _mm512_movepi8_mask(v);
            g = _mm512_mask_sub_epi8(g, neg, _mm512_setzero_si512(), g);
            __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(v), g);
            __m512i idx = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(1+4*j), _mm512_set1_epi32(3+4*j));
            __m512i sc = _mm512_permutexvar_epi32(idx, scales);
            // |dot| <= 4*128*43 = 22016. Scale is zero in the high word.
            sum = _mm512_dpwssd_epi32(sum, dot, sc);
        }
        y = _mm512_fmadd_pd(fold(sum), _mm512_set1_pd(half(p)), y);
    }
    return _mm512_reduce_add_pd(y) / (8*32);
}

void base_gemv(int fmt, size_t k, size_t rows, const uint8_t *data,
               const int8_t *x, double *out) {
    size_t stride = base_stride(fmt, k), nb = (k+255)/256;
    if (fmt == BASE_INT2) {
        int bias = 0;
        for (size_t j = 0; j < k; ++j) bias += 3*x[j];
        for (size_t r = 0; r < rows; ++r)
            out[r] = int2(data+r*stride, x, k, bias);
    } else if (fmt == BASE_Q2_K) {
        __m256i sums[65536/256];
        for (size_t b = 0; b < nb; ++b) {
            int16_t part[16] = {0};
            for (int j = 0; j < 256; ++j) part[j/16] += x[b*256+j];
            sums[b] = _mm256_loadu_si256((const __m256i *)part);
        }
        for (size_t r = 0; r < rows; ++r)
            out[r] = q2_k(data+r*stride, x, nb, sums);
    } else {
        for (size_t r = 0; r < rows; ++r)
            out[r] = iq2_xxs(data+r*stride, x, nb);
    }
}

// Scalar oracle for base_fill's dyadic weights. Skip padding entirely.
bool base_check(int fmt, size_t k, size_t rows, const uint8_t *data,
                const int8_t *x, const double *out) {
    for (size_t r = 0; r < rows; ++r, data += base_stride(fmt, k)) {
        double y = 0;
        for (size_t j = 0; j < k; ++j) {
            size_t i = j % 256;
            double v;
            if (fmt == BASE_INT2) {
                float d;
                memcpy(&d, data+k/4, sizeof d);
                int q = (data[j/4] >> (2*(j%4))) & 3;
                v = (2*q - 3) * (double)d;
            } else if (fmt == BASE_Q2_K) {
                const uint8_t *p = data + 84*(j/256);
                unsigned scale = p[i/16];
                unsigned stripe = p[16 + (i/128)*32 + i%32];
                unsigned q = (stripe >> (2*((i/32)%4))) & 3;
                v = q*(scale & 15)*half(p+80) - (scale >> 4)*half(p+82);
            } else {
                const uint8_t *p = data + 66*(j/256);
                const uint8_t *g = p + 2 + 8*(i/32);
                unsigned slot = i/8 % 4;
                unsigned signs = (word(g+4) >> (7*slot)) & 127;
                signs |= (unsigned)__builtin_parity(signs) << 7;
                unsigned q = (kgrid_2bit_256[g[slot]] >> (2*(i%8))) & 3;
                int magnitude = levels[q];
                int signed_q = (signs >> (i%8)) & 1 ? -magnitude : magnitude;
                v = half(p) * (0.5 + (g[7] >> 4)) * signed_q / 4;
            }
            y += v*x[j]/32;
        }
        if (memcmp(&y, out+r, sizeof y)) return false;
    }
    return true;
}
