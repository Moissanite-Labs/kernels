/* SPDX-License-Identifier: Apache-2.0 */
/* Inkling native packed experts. Input rows are low-nibble-first NVFP4
 * (E2M1/E4M3FN, block 16) or MXFP8 (E4M3FN/E8M0, block 32).
 * Gate/up rows are interleaved as in the checkpoint. One token per call.
 * Build with gcc -std=c11 -O3 -march=native -fopenmp -shared -fPIC ... -lm.
 */
#if defined(__AVX2__) && defined(__FMA__) && !defined(INK_SCALAR)
#define INK_SIMD
#include <immintrin.h>
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum { HIDDEN = 2304, INNER = 1152, MAX_ROUTES = 8 };

struct projection {
    const uint8_t *weight;
    const uint8_t *scale;
    float outer;
};

struct expert {
    struct projection gate_up;
    struct projection down;
};

static float load_float_le(const uint8_t *p)
{
    const uint32_t bits = (uint32_t)p[0] | (uint32_t)p[1] << 8 |
                          (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

/* Bind the two projections directly to a resident blob.
 * NVFP4 projection order is weight, scale, FP32 amax, FP32 denominator.
 * MXFP8 stores weight followed by E8M0 scales. Keep the blob alive while
 * the descriptor is in use. The blob stores floats in little-endian order.
 */
int ink_bind_expert(int bits, const uint8_t *blob, size_t bytes, struct expert *out)
{
    if (!blob || !out || (bits != 4 && bits != 8))
        return -1;
    const size_t groups = bits == 4 ? 16 : 32;
    const size_t outer_bytes = bits == 4 ? 2 * sizeof(float) : 0;
    const size_t cols[] = {HIDDEN, INNER};
    struct expert bound;
    struct projection *descriptors[] = {&bound.gate_up, &bound.down};
    size_t offset = 0;
    for (size_t i = 0; i < 2; ++i) {
        const size_t weights = HIDDEN * cols[i] * bits / 8;
        const size_t scales = HIDDEN * cols[i] / groups;
        if (bytes - offset < weights + scales + outer_bytes)
            return -1;
        struct projection *p = descriptors[i];
        p->weight = blob + offset;
        p->scale = p->weight + weights;
        p->outer = 1.f;
        if (bits == 4) {
            const float amax = load_float_le(p->scale + scales);
            const float denominator = load_float_le(p->scale + scales + sizeof(float));
            if (!isfinite(amax) || !isfinite(denominator) || denominator == 0.f)
                return -1;
            p->outer = amax / denominator;
            if (!isfinite(p->outer))
                return -1;
        }
        offset += weights + scales + outer_bytes;
    }
    if (offset != bytes)
        return -1;
    *out = bound;
    return 0;
}

static float e4m3(unsigned code)
{
    unsigned exp = (code >> 3) & 15;
    unsigned mantissa = code & 7;
    float value = exp ? ldexpf((float)(8 + mantissa), (int)exp - 10)
                      : ldexpf((float)mantissa, -9);
    if (exp == 15 && mantissa == 7)
        value = NAN;
    return (code & 128) ? -value : value;
}

static float bf16_round(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static void decode_table(float table[512])
{
    for (unsigned i = 0; i < 256; ++i) {
        table[i] = e4m3(i);
        table[256 + i] = i == 255 ? NAN : ldexpf(1.f, (int)i - 127);
    }
}

static float decode_weight(int bits, uint8_t code, uint8_t scale, float outer,
                           const float *table)
{
    static const float e2m1[] = {
        0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    if (bits == 4)
        return bf16_round((e2m1[code] * table[scale]) * outer);
    return bf16_round(table[code] * table[256 + scale]);
}

static inline uint8_t unpack4(const uint8_t *packed, size_t i)
{
    return (packed[i / 2] >> (4 * (i & 1))) & 15;
}

#ifdef INK_SIMD
static inline __m256 bf16_round8(__m256 value)
{
    __m256i bits = _mm256_castps_si256(value);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    bits = _mm256_add_epi32(bits, _mm256_add_epi32(lsb, _mm256_set1_epi32(0x7fff)));
    return _mm256_castsi256_ps(_mm256_and_si256(bits, _mm256_set1_epi32(-65536)));
}

static inline __m128i nibbles16(const uint8_t *packed)
{
    const __m128i bytes = _mm_loadl_epi64((const __m128i *)packed);
    const __m128i mask = _mm_set1_epi8(15);
    return _mm_unpacklo_epi8(_mm_and_si128(bytes, mask),
                            _mm_and_si128(_mm_srli_epi16(bytes, 4), mask));
}
#endif

/* Return unsigned native codes. These are the exact unpacked integers. */
void ink_unpack_codes(int bits, const uint8_t *packed, size_t count, uint8_t *out)
{
    if (bits == 8) {
        memcpy(out, packed, count);
        return;
    }
    size_t i = 0;
#ifdef INK_SIMD
    for (; i + 16 <= count; i += 16)
        _mm_storeu_si128((__m128i *)(out + i), nibbles16(packed + i / 2));
#endif
    for (; i < count; ++i)
        out[i] = unpack4(packed, i);
}

/* Formats use complete scale blocks. Buffers are contiguous and disjoint. */
int ink_decode_row(int bits, const uint8_t *weight, const uint8_t *scale,
                   float outer, size_t cols, float *out)
{
    const size_t block = bits == 4 ? 16 : 32;
    if ((bits != 4 && bits != 8) || !cols || cols % block)
        return -1;
    float table[512];
    decode_table(table);
    for (size_t i = 0; i < cols; ++i)
        out[i] = decode_weight(bits, bits == 4 ? unpack4(weight, i) : weight[i],
                               scale[i / block], outer, table);
    return 0;
}

#ifdef INK_SIMD
static inline __m256 e2m1_8(__m128i codes)
{
    const __m256i indices = _mm256_cvtepu8_epi32(codes);
    const __m256 magnitudes = _mm256_setr_ps(0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f);
    const __m256i signs = _mm256_slli_epi32(_mm256_and_si256(indices, _mm256_set1_epi32(8)), 28);
    return _mm256_xor_ps(_mm256_permutevar8x32_ps(magnitudes, indices),
                         _mm256_castsi256_ps(signs));
}

static inline float sum8(__m256 x)
{
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(_mm_hadd_ps(sum, sum));
}

static float dot4(const uint8_t *weight, const uint8_t *scale, float outer,
                  const float *table, const float *x, size_t cols)
{
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0;
    const __m256 factor = _mm256_set1_ps(outer);
    for (size_t i = 0; i < cols; i += 16) {
        const __m128i codes = nibbles16(weight + i / 2);
        const __m256 s = _mm256_set1_ps(table[scale[i / 16]]);
        const __m256 low = bf16_round8(_mm256_mul_ps(_mm256_mul_ps(e2m1_8(codes), s), factor));
        const __m256 high = bf16_round8(_mm256_mul_ps(
            _mm256_mul_ps(e2m1_8(_mm_srli_si128(codes, 8)), s), factor));
        sum0 = _mm256_fmadd_ps(low, _mm256_loadu_ps(x + i), sum0);
        sum1 = _mm256_fmadd_ps(high, _mm256_loadu_ps(x + i + 8), sum1);
    }
    return sum8(_mm256_add_ps(sum0, sum1));
}

static inline int mx_requires_bf16_round(uint8_t scale)
{
    /* Normal E4M3 products are exact in BF16 for this common scale range. */
    return scale < 10 || scale > 246;
}

#ifdef __AVX512F__
static inline __m512 bf16_round16(__m512 value)
{
    __m512i bits = _mm512_castps_si512(value);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    bits = _mm512_add_epi32(bits, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
    return _mm512_castsi512_ps(_mm512_and_si512(bits, _mm512_set1_epi32(-65536)));
}
#endif

static float dot8(const uint8_t *weight, const uint8_t *scale, float outer,
                  const float *table, const float *x, size_t cols)
{
    (void)outer;
#ifdef __AVX512F__
    __m512 sum0 = _mm512_setzero_ps(), sum1 = sum0;
    for (size_t i = 0; i < cols; i += 32) {
        const __m512 s = _mm512_set1_ps(table[256 + scale[i / 32]]);
        const __m512i code0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(weight + i)));
        const __m512i code1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(weight + i + 16)));
        __m512 w0 = _mm512_mul_ps(_mm512_i32gather_ps(code0, table, 4), s);
        __m512 w1 = _mm512_mul_ps(_mm512_i32gather_ps(code1, table, 4), s);
        if (mx_requires_bf16_round(scale[i / 32])) {
            w0 = bf16_round16(w0);
            w1 = bf16_round16(w1);
        }
        sum0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + i), sum0);
        sum1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + i + 16), sum1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(sum0, sum1));
#else
    __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0;
    for (size_t i = 0; i < cols; i += 32) {
        const __m256 s = _mm256_set1_ps(table[256 + scale[i / 32]]);
        for (size_t j = 0; j < 32; j += 16) {
            const __m128i codes = _mm_loadu_si128((const __m128i *)(weight + i + j));
            const __m256i code0 = _mm256_cvtepu8_epi32(codes);
            const __m256i code1 = _mm256_cvtepu8_epi32(_mm_srli_si128(codes, 8));
            __m256 w0 = _mm256_mul_ps(_mm256_i32gather_ps(table, code0, 4), s);
            __m256 w1 = _mm256_mul_ps(_mm256_i32gather_ps(table, code1, 4), s);
            if (mx_requires_bf16_round(scale[i / 32])) {
                w0 = bf16_round8(w0);
                w1 = bf16_round8(w1);
            }
            sum0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i + j), sum0);
            sum1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + j + 8), sum1);
        }
    }
    return sum8(_mm256_add_ps(sum0, sum1));
#endif
}
#else
static float dot4(const uint8_t *weight, const uint8_t *scale, float outer,
                  const float *table, const float *x, size_t cols)
{
    float sum = 0.f;
    for (size_t i = 0; i < cols; ++i)
        sum += decode_weight(4, unpack4(weight, i), scale[i / 16], outer, table) * x[i];
    return sum;
}

static float dot8(const uint8_t *weight, const uint8_t *scale, float outer,
                  const float *table, const float *x, size_t cols)
{
    float sum = 0.f;
    for (size_t i = 0; i < cols; ++i)
        sum += decode_weight(8, weight[i], scale[i / 32], outer, table) * x[i];
    return sum;
}
#endif

const char *ink_backend(void)
{
#if defined(INK_SIMD) && defined(__AVX512F__)
    return "avx2+avx512f";
#elif defined(INK_SIMD)
    return "avx2";
#else
    return "scalar";
#endif
}

typedef float (*dot_fn)(const uint8_t *, const uint8_t *, float, const float *,
                        const float *, size_t);

static inline float project(dot_fn dot, const struct projection *p,
                            const float *table, const float *x, size_t cols,
                            size_t row, int bits)
{
    return dot(p->weight + row * (cols / (8 / bits)),
               p->scale + row * (cols / (bits == 4 ? 16 : 32)), p->outer, table, x, cols);
}

/* The same row kernels used by ink_slice. Each row starts a new scale block. */
int ink_matvec(int bits, const uint8_t *weight, const uint8_t *scale, float outer,
               size_t rows, size_t cols, const float *x, float *out)
{
    if ((bits != 4 && bits != 8) || !cols || cols % (bits == 4 ? 16 : 32))
        return -1;
    float table[512];
    decode_table(table);
    const struct projection p = {weight, scale, outer};
    const dot_fn dot = bits == 4 ? dot4 : dot8;
    for (size_t i = 0; i < rows; ++i)
        out[i] = project(dot, &p, table, x, cols, i, bits);
    return 0;
}

static void apply_expert(const struct expert *expert, const float *table, const float *x,
                         float gain, int bits, int bf16, float gate_cap, float up_cap,
                         float *out)
{
    const dot_fn dot = bits == 4 ? dot4 : dot8;
    float activation[INNER];
    for (size_t i = 0; i < INNER; ++i) {
        float gate = project(dot, &expert->gate_up, table, x, HIDDEN, 2 * i, bits);
        float up = project(dot, &expert->gate_up, table, x, HIDDEN, 2 * i + 1, bits);
        if (bf16) {
            gate = bf16_round(gate);
            up = bf16_round(up);
        }
        const float sigmoid = 1.f / (1.f + expf(-gate));
        const float capped_gate = gate_cap ? tanhf(gate / gate_cap) * gate_cap : gate;
        const float capped_up = up_cap ? tanhf(up / up_cap) * up_cap : up;
        const float value = capped_gate * sigmoid * capped_up;
        activation[i] = bf16 ? bf16_round(value) : value;
    }
    for (size_t i = 0; i < HIDDEN; ++i) {
        const float value = project(dot, &expert->down, table, activation, INNER, i, bits);
        out[i] = (bf16 ? bf16_round(value) : value) * gain;
    }
}

/* Missing IDs are dropped (including experts pruned from the slice).
 * The caller supplies unique top-k IDs and precomputed router gains.
 * In BF16 mode x holds float32 representations of BF16 activations.
 * Router gains and the expert sum use FP32 in both modes.
 * Packed inputs must encode finite values and valid scale bytes.
 */
int ink_slice(const struct expert *experts, int slots, const int *ids, const float *gains,
              int routes, const float *x, int bits, int bf16, float gate_cap,
              float up_cap, int threads, float *out)
{
    if (slots < 0 || slots > 128 || routes < 0 || routes > MAX_ROUTES ||
        (bits != 4 && bits != 8) || threads < 1)
        return -1;

    int order[MAX_ROUTES];
    for (int i = 0; i < routes; ++i) {
        int j = i;
        while (j > 0 && ids[order[j - 1]] > ids[i]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = i;
    }

    float table[512], partial[MAX_ROUTES][HIDDEN];
    decode_table(table);
#ifdef _OPENMP
    #pragma omp parallel for if(threads > 1) num_threads(threads) schedule(static)
#endif
    for (int j = 0; j < routes; ++j) {
        const int i = order[j], id = ids[i];
        if (id >= 0 && id < slots && experts[id].gate_up.weight)
            apply_expert(&experts[id], table, x, gains[i], bits, bf16, gate_cap, up_cap, partial[j]);
    }
    memset(out, 0, HIDDEN * sizeof(float));
    for (int j = 0; j < routes; ++j) {
        const int id = ids[order[j]];
        if (id >= 0 && id < slots && experts[id].gate_up.weight)
            for (size_t i = 0; i < HIDDEN; ++i)
                out[i] += partial[j][i];
    }
    if (bf16)
        for (size_t i = 0; i < HIDDEN; ++i)
            out[i] = bf16_round(out[i]);
    return 0;
}
