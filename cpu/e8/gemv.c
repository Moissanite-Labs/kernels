// SPDX-License-Identifier: Apache-2.0
#include "e8_gemv.h"
#include <float.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

_Static_assert(sizeof(float) == 4 && sizeof(double) == 8 && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53, "binary32 and binary64 required");
_Static_assert(sizeof(e8_coo) == 8 && offsetof(e8_coo, value) == 4, "COO layout");

// Depth-first in lexicographic order within each shell or peak subfamily.
// Freeze the +8 bias in the shared dictionary, never in the wire format.
static bool visit(e8_book *book, unsigned *n, uint8_t v[8], int j,
                  int norm, int sum, int peak, int filter) {
    if (j == 8) {
        if (norm || sum % 4 || (filter > 0 && peak != filter) ||
            (filter < 0 && peak == -filter)) return true;
        if (*n == E8_LARGE) return false;
        memcpy(book->biased[(*n)++], v, 8);
        return true;
    }
    for (int a = -8; a <= 8; ++a) {
        if (a*a > norm || (j && (a - v[0]) % 2)) continue;
        v[j] = (uint8_t)(a + 8);
        int mag = a < 0 ? -a : a;
        if (!visit(book, n, v, j+1, norm-a*a, sum+a, mag > peak ? mag : peak, filter))
            return false;
    }
    return true;
}

bool e8_init(e8_book *book) {
    static const int group[][2] = {
        {0,0}, {8,0}, {16,0}, {24,4}, {40,6}, {64,8}, {24,-4}, {32,0}, {48,6}
    };
    if (!book) return false;
    unsigned n = 0;
    uint8_t v[8];
    for (size_t i = 0; i < sizeof group / sizeof group[0]; ++i) {
        if (!visit(book, &n, v, 0, group[i][0], 0, 0, group[i][1])) return false;
        if (i == 5 && n != E8_SMALL) return false;
    }
    return n == E8_LARGE;
}

size_t e8_stride(unsigned bits, size_t cols) {
    if ((bits != 12 && bits != 15) || !cols || cols > 65536 || cols % 8) return 0;
    return (bits*(cols/8) + 7)/8;
}

bool e8_pack(unsigned bits, size_t cols, const uint16_t *ids, uint8_t *row) {
    if (!ids || !row || !e8_stride(bits, cols)) return false;
    unsigned have = 0;
    uint32_t buf = 0;
    for (size_t i = 0; i < cols/8; ++i) {
        if (ids[i] >= (bits == 12 ? E8_SMALL : E8_LARGE)) return false;
        buf |= (uint32_t)ids[i] << have;
        have += bits;
        while (have >= 8) {
            *row++ = (uint8_t)buf;
            buf >>= 8;
            have -= 8;
        }
    }
    if (have) *row = (uint8_t)buf;
    return true;
}

static unsigned rank_at(const uint8_t *row, unsigned bits, size_t i) {
    size_t start = i*bits;
    const uint8_t *p = row + start/8;
    unsigned shift = start % 8;
    uint32_t word = p[0] | (uint32_t)p[1] << 8;
    if (shift + bits > 16) word |= (uint32_t)p[2] << 16;
    return (word >> shift) & ((1u << bits) - 1);
}

static bool tick(float f, int lo, int hi) {
    double t = (double)f * 256;
    return t >= lo && t <= hi && t == (int)t;
}

bool e8_validate(const e8_matrix *w, size_t data_bytes, size_t scales, size_t escapes) {
    if (!w || !w->data || !w->scale || (w->count && !w->coo)) return false;
    size_t m = w->rows, k = w->cols, stride = e8_stride(w->bits, k);
    if (!stride || !m || m > UINT32_MAX/k || m > data_bytes/stride || m > scales ||
        w->count > m*k || w->count > escapes || w->count > SIZE_MAX/sizeof(e8_coo) ||
        m > SIZE_MAX/sizeof(double)) return false;
    for (size_t z = 0; z < w->count; ++z) {
        e8_coo e = w->coo[z];
        if (e.pos >= m*k || (z && w->coo[z-1].pos >= e.pos) ||
            !tick(e.value, -1048576, 1048576)) return false;
    }
    for (size_t i = 0; i < m; ++i) {
        if (!tick(w->scale[i], 1, 20000)) return false;
        const uint8_t *row = w->data + i*stride;
        unsigned tail = (k/8*w->bits) % 8;
        if (tail && (row[stride-1] >> tail)) return false;
        for (size_t j = 0; j < k/8; ++j)
            if (rank_at(row, w->bits, j) >= (w->bits == 12 ? E8_SMALL : E8_LARGE))
                return false;
    }
    return true;
}

// A row function returns the unscaled signed dot in Q5 ticks. The int16_t
// variant is used for activations outside the signed byte range.
typedef int64_t row_fn(const e8_book *, const uint8_t *, size_t, unsigned,
                       const int8_t *, const int16_t *, int);

static int64_t scalar(const e8_book *book, const uint8_t *row, size_t k, unsigned bits,
                      const int8_t *x, const int16_t *wide, int bias) {
    (void)bias;
    unsigned have = 0;
    uint32_t buf = 0;
    int64_t sum = 0;
    for (size_t j = 0; j < k; j += 8) {
        while (have < bits) {
            buf |= (uint32_t)*row++ << have;
            have += 8;
        }
        const uint8_t *v = book->biased[buf & ((1u << bits) - 1)];
        buf >>= bits;
        have -= bits;
        for (int a = 0; a < 8; ++a)
            sum += (v[a] - 8) * (wide ? wide[j+a] : x[j+a]);
    }
    return sum;
}

#if !defined(E8_PORTABLE) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include "simd.h"
#endif

static row_fn *select_row(e8_isa isa, bool wide) {
#ifdef E8_SIMD
    bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    bool zmm = avx2 && __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
    if ((isa == E8_AUTO || isa == E8_VNNI) && zmm && __builtin_cpu_supports("avx512vnni"))
        return wide ? dot16 : dot_vnni;
    if ((isa == E8_AUTO || isa == E8_AVX512) && zmm)
        return wide ? dot16 : dot512;
    if ((isa == E8_AUTO || isa == E8_AVX2) && avx2)
        return wide ? dot16 : dot256;
#else
    (void)wide;
#endif
    return isa == E8_AUTO || isa == E8_SCALAR ? scalar : NULL;
}

bool e8_available(e8_isa isa) { return select_row(isa, false) != NULL; }

static size_t first_escape(const e8_matrix *w, size_t pos) {
    size_t lo = 0, hi = w->count;
    while (lo < hi) {
        size_t mid = lo + (hi-lo)/2;
        if (w->coo[mid].pos < pos) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void rows(const e8_book *book, const e8_matrix *w, const int8_t *x,
                 const int16_t *wide, double *out, row_fn *dot, int bias,
                 size_t begin, size_t end) {
    size_t k = w->cols, stride = e8_stride(w->bits, k);
    for (size_t i = begin; i < end; ++i) {
#ifdef E8_SIMD
        // Stage the next few packed rows while the two qword lookups are in flight.
        if (dot != scalar && end-i > 3)
            for (size_t d = 0; d < stride; d += 64)
                __builtin_prefetch(w->data + (i+3)*stride + d, 0, 2);
#endif
        int64_t v = dot(book, w->data + i*stride, k, w->bits, x, wide, bias);
        out[i] = (double)v * (w->scale[i] * 0x1p-5);
    }
    // The sorted COO side stream is partitioned by the same row boundaries.
    for (size_t z = first_escape(w, begin*k); z < w->count && w->coo[z].pos < end*k; ++z) {
        size_t pos = w->coo[z].pos, i = pos/k, j = pos%k;
        unsigned id = rank_at(w->data + i*stride, w->bits, j/8);
        int y = book->biased[id][j%8] - 8;
        double delta = (double)w->coo[z].value - y*(double)w->scale[i];
        out[i] += delta * (wide ? wide[j] : x[j]) * 0x1p-5;
    }
}

static bool gemv(const e8_book *book, const e8_matrix *w, const int8_t *x,
                 const int16_t *wide, double *out, e8_isa isa, int threads) {
    row_fn *dot = select_row(isa, wide != NULL);
    if (!book || !w || (!x && !wide) || !out || !dot || threads < 1) return false;
    int bias = 0;
    if (!wide && dot != scalar)
        for (size_t j = 0; j < w->cols; ++j) bias += 8*x[j];
    if (threads == 1) {
        rows(book, w, x, wide, out, dot, bias, 0, w->rows);
        return true;
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(threads)
    {
        size_t t = omp_get_thread_num(), n = omp_get_num_threads();
        rows(book, w, x, wide, out, dot, bias, (uint64_t)w->rows*t/n,
             (uint64_t)w->rows*(t+1)/n);
    }
    return true;
#else
    return false;
#endif
}

bool e8_gemv(const e8_book *book, const e8_matrix *w, const int8_t *x,
             double *out, e8_isa isa, int threads) {
    return gemv(book, w, x, NULL, out, isa, threads);
}

bool e8_gemv16(const e8_book *book, const e8_matrix *w, const int16_t *x,
               double *out, e8_isa isa, int threads) {
    return gemv(book, w, NULL, x, out, isa, threads);
}
