// SPDX-License-Identifier: Apache-2.0
// Internal to gemv.c. Keep the translation unit at the baseline ISA.
#include <immintrin.h>
#define E8_SIMD 1
#define YMM "avx2,fma"
#define ZMM YMM ",avx512f,avx512bw,avx512vl"
#define TARGET(isa) __attribute__((target(isa)))
#define INLINE(isa) TARGET(isa) static inline __attribute__((always_inline))

// One 128-bit packet broadcast into two lanes. The final packet is copied
// exactly, including when the row ends immediately before an unmapped page.
INLINE(YMM) __m256i unpack8(const uint8_t *p, unsigned b, bool last) {
    __m128i packet;
    if (!last) packet = _mm_loadu_si128((const __m128i *)p);
    else {
        packet = _mm_setzero_si128();
        if (b == 12) memcpy(&packet, p, 12);
        else memcpy(&packet, p, 15);
    }
    __m256i shuf = b == 12 ? _mm256_setr_epi8(
         0, 1,-1,-1,  1, 2,-1,-1,  3, 4,-1,-1,  4, 5,-1,-1,
         6, 7,-1,-1,  7, 8,-1,-1,  9,10,-1,-1, 10,11,-1,-1)
        : _mm256_setr_epi8(
         0, 1,-1,-1,  1, 2, 3,-1,  3, 4, 5,-1,  5, 6, 7,-1,
         7, 8, 9,-1,  9,10,11,-1, 11,12,13,-1, 13,14,-1,-1);
    __m256i shifts = b == 12 ? _mm256_setr_epi32(0,4,0,4,0,4,0,4)
                             : _mm256_setr_epi32(0,7,6,5,4,3,2,1);
    __m256i words = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(packet), shuf);
    return _mm256_and_si256(_mm256_srlv_epi32(words, shifts),
                            _mm256_set1_epi32((1u << b)-1));
}

INLINE(YMM) __m256i gather4(const e8_book *book, __m128i ids) {
    return _mm256_i32gather_epi64((const long long *)book->biased, ids, 8);
}

// On Tiger Lake with GDS mitigation these independent qword loads beat
// vpgatherdq. Two overlapping loads cover the packet without padding.
INLINE(YMM) __m256i lookup4(const e8_book *book, uint64_t u, unsigned b) {
    unsigned mask = (1u << b)-1;
    long long a, c, d, e;
    memcpy(&a, book->biased[u & mask], 8);
    memcpy(&c, book->biased[(u >> b) & mask], 8);
    memcpy(&d, book->biased[(u >> (2*b)) & mask], 8);
    memcpy(&e, book->biased[(u >> (3*b)) & mask], 8);
    return _mm256_setr_epi64x(a,c,d,e);
}

INLINE(YMM) int64_t reduce256(__m256i a) {
    // Extend before summing, including on the full-range int16 path.
    __m256i v = _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(a)),
                                 _mm256_cvtepi32_epi64(_mm256_extracti128_si256(a, 1)));
    __m128i w = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return _mm_cvtsi128_si64(_mm_add_epi64(w, _mm_srli_si128(w, 8)));
}

INLINE(YMM) __m256i dot_words(__m128i bytes, const int16_t *x) {
    __m256i v = _mm256_sub_epi16(_mm256_cvtepu8_epi16(bytes), _mm256_set1_epi16(8));
    return _mm256_madd_epi16(v, _mm256_loadu_si256((const __m256i *)x));
}

TARGET(YMM) static int64_t dot16(const e8_book *book, const uint8_t *p, size_t k,
                                 unsigned b, const int8_t *x, const int16_t *w, int bias) {
    (void)x;
    (void)bias;
    int64_t sum = 0;
    // At most 4096 products per lane and reduction, each <= 2^18.
    while (k >= 64) {
        size_t end = k < 32768 ? k/64 : 512;
        __m256i acc = _mm256_setzero_si256();
        for (size_t n = 0; n < end; ++n, k -= 64, p += b, w += 64) {
            __m256i ids = unpack8(p, b, k < 128);
            __m256i a = gather4(book, _mm256_castsi256_si128(ids));
            __m256i c = gather4(book, _mm256_extracti128_si256(ids, 1));
            acc = _mm256_add_epi32(acc, dot_words(_mm256_castsi256_si128(a), w));
            acc = _mm256_add_epi32(acc, dot_words(_mm256_extracti128_si256(a, 1), w+16));
            acc = _mm256_add_epi32(acc, dot_words(_mm256_castsi256_si128(c), w+32));
            acc = _mm256_add_epi32(acc, dot_words(_mm256_extracti128_si256(c, 1), w+48));
        }
        sum += reduce256(acc);
    }
    return sum + (k ? scalar(book, p, k, b, NULL, w, 0) : 0);
}

INLINE(YMM) __m256i madd256(__m256i v, const int8_t *x) {
    __m256i pairs = _mm256_maddubs_epi16(v, _mm256_loadu_si256((const __m256i *)x));
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

INLINE(YMM) int64_t tail(const e8_book *book, const uint8_t *row, size_t k,
                         unsigned b, const int8_t *x) {
    int sum = 0;
    for (size_t i = 0; i < k; i += 8) {
        const uint8_t *v = book->biased[rank_at(row, b, i/8)];
        for (int j = 0; j < 8; ++j) sum += v[j]*x[i+j];
    }
    return sum;
}

INLINE(YMM) int64_t row256(const e8_book *book, const uint8_t *p, size_t k, unsigned b,
                           const int8_t *x, int bias) {
    __m256i acc = _mm256_setzero_si256();
    for (; k >= 64; k -= 64, p += b, x += 64) {
        uint64_t lo, hi;
        memcpy(&lo, p, 8);
        memcpy(&hi, p+b-8, 8);
        __m256i a = lookup4(book, lo, b);
        __m256i c = lookup4(book, hi >> (64-4*b), b);
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(madd256(a, x), madd256(c, x+32)));
    }
    return reduce256(acc) - bias + (k ? tail(book, p, k, b, x) : 0);
}

#define WRAP(name, isa, core) \
    TARGET(isa) static int64_t name(const e8_book *book, const uint8_t *p, size_t k, \
            unsigned b, const int8_t *x, const int16_t *w, int bias) { \
        (void)w; \
        return b == 12 ? core(book, p, k, 12, x, bias) : core(book, p, k, 15, x, bias); \
    }
WRAP(dot256, YMM, row256)

INLINE(ZMM) __m512i madd512(__m512i acc, __m512i v, __m512i x) {
    __m512i pairs = _mm512_maddubs_epi16(v, x);
    return _mm512_add_epi32(acc, _mm512_madd_epi16(pairs, _mm512_set1_epi16(1)));
}

INLINE(ZMM) __m512i lookup8(const e8_book *book, const uint8_t *p, unsigned b) {
    uint64_t lo, hi;
    memcpy(&lo, p, 8);
    memcpy(&hi, p+b-8, 8);
    __m256i a = lookup4(book, lo, b);
    __m256i c = lookup4(book, hi >> (64-4*b), b);
    return _mm512_inserti64x4(_mm512_castsi256_si512(a), c, 1);
}

#define DEFINE_ZMM(core, isa, step) \
    INLINE(isa) int64_t core(const e8_book *book, const uint8_t *p, size_t k, unsigned b, \
                             const int8_t *x, int bias) { \
        __m512i acc = _mm512_setzero_si512(); \
        __m512i acc2 = _mm512_setzero_si512(); \
        for (; k >= 128; k -= 128, p += 2*b, x += 128) { \
            acc = step(acc, lookup8(book,p,b), _mm512_loadu_si512(x)); \
            acc2 = step(acc2, lookup8(book,p+b,b), _mm512_loadu_si512(x+64)); \
        } \
        acc = _mm512_add_epi32(acc, acc2); \
        for (; k >= 64; k -= 64, p += b, x += 64) { \
            __m512i v = lookup8(book, p, b); \
            acc = step(acc, v, _mm512_loadu_si512(x)); \
        } \
        return _mm512_reduce_add_epi32(acc) - bias + (k ? tail(book, p, k, b, x) : 0); \
    }
DEFINE_ZMM(row512, ZMM, madd512)
WRAP(dot512, ZMM, row512)
DEFINE_ZMM(row_vnni, ZMM ",avx512vnni", _mm512_dpbusd_epi32)
WRAP(dot_vnni, ZMM ",avx512vnni", row_vnni)
