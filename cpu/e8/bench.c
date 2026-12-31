// SPDX-License-Identifier: Apache-2.0
#define _POSIX_C_SOURCE 200809L
#include "e8_gemv.h"
#include "baselines.h"
#include <immintrin.h>
#include <inttypes.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

enum { RUNS = 15, MIB = 1 << 20, WORK = 64*MIB };
static e8_book book;
static bool smoke;
static const char *isa_name[] = {"native", "scalar", "avx2", "avx512", "vnni"};
static const char *format(int f) {
    switch (f) {
    case 12: return "e12";
    case 15: return "e15";
    case BASE_INT2: return "int2";
    case BASE_IQ2_XXS: return "iq2_xxs";
    default: return "q2_k";
    }
}

static void check(bool ok, const char *msg) {
    if (!ok) { fprintf(stderr, "failed %s\n", msg); exit(1); }
}

static void *storage(size_t n) {
    void *p = aligned_alloc(64, (n+63)/64*64);
    check(p != NULL, "allocation");
    return p;
}

static uint64_t now(void) {
    struct timespec t;
    check(!clock_gettime(CLOCK_MONOTONIC_RAW, &t), "clock");
    return (uint64_t)t.tv_sec*1000000000 + t.tv_nsec;
}

// Make the entire weight stream cold before starting the timer. The shared
// dictionary, activations and reused destination are intentionally not flushed.
static void evict(uint8_t *p, size_t bytes) {
    _mm_mfence();
    for (size_t i = 0; i < bytes; i += 64) _mm_clflushopt(p+i);
    _mm_mfence();
}

static void report(const char *name, size_t m, size_t k, const char *fmt, int isa,
                   int nt, bool cold, size_t bytes, size_t count, size_t copies,
                   const uint64_t *times) {
    printf("%s,%zu,%zu,%s,%s,%d,%s,%zu,%zu,%zu", name, m, k, fmt, isa_name[isa],
           nt, cold ? "cold" : "warm", bytes, count, copies);
    for (int i = 0; i < (smoke ? 1 : RUNS); ++i) {
        check(times[i] > 0, "timer");
        printf(",%" PRIu64, times[i]);
    }
    putchar('\n');
    fflush(stdout);
}

static uint64_t draw(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30))*UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27))*UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

typedef struct {
    int f;
    size_t m, k, stride, bytes, count;
    uint8_t *data;
    int8_t *x;
    double *out, *ref;
} tile;

static e8_matrix view(const tile *a, uint8_t *data) {
    float *s = (float *)(data + a->stride*a->m);
    return (e8_matrix){a->m, a->k, a->count, a->f, data, s, (e8_coo *)(s+a->m)};
}

// Pre-pack oracle: dot the generated signed coordinates with absolute COO
// replacements before serialization. Use one integer denominator throughout.
static void fill(tile *a) {
    size_t m = a->m, k = a->k;
    uint64_t seed = 20261211 + k;
    a->x = storage(k+256);
    memset(a->x, 0, k+256);
    for (size_t j = 0; j < k; ++j) a->x[j] = (int)(draw(&seed) % 256)-128;
    a->out = storage(m*sizeof(double));
    a->ref = storage(m*sizeof(double));
    if (a->f < 12) {
        base_fill(a->f, k, m, a->data, seed);
        base_gemv(a->f, k, m, a->data, a->x, a->ref);
        check(base_check(a->f, k, m, a->data, a->x, a->ref), "baseline oracle");
        return;
    }
    uint16_t ids[4096/8];
    float *scale = (float *)(a->data + a->stride*m);
    e8_coo *coo = (e8_coo *)(scale+m);
    for (size_t z = 0; z < a->count; ++z) {
        size_t lo = z*m*k/a->count, hi = (z+1)*m*k/a->count;
        coo[z].pos = (uint32_t)(lo + draw(&seed)%(hi-lo));
        coo[z].value = ((int)(draw(&seed)%16385)-8192)/256.f;
    }
    size_t z = 0;
    for (size_t i = 0; i < m; ++i) {
        int s = 1 + draw(&seed)%256;
        scale[i] = s/256.f;
        int64_t dot = 0;
        for (size_t j = 0; j < k; j += 8) {
            unsigned id = draw(&seed) % (a->f == 12 ? E8_SMALL : E8_LARGE);
            ids[j/8] = id;
            for (size_t t = 0; t < 8; ++t) {
                int q = s*(book.biased[id][t]-8);
                if (z < a->count && coo[z].pos == i*k+j+t) q = (int)(256*coo[z++].value);
                dot += q*a->x[j+t];
            }
        }
        a->ref[i] = dot*0x1p-13;
        check(e8_pack(a->f, k, ids, a->data+i*a->stride), "pack");
    }
    e8_matrix w = view(a, a->data);
    check(z == a->count && e8_validate(&w, a->stride*m, m, z), "packed matrix");
}

static void apply(tile *a, uint8_t *p, int isa, int nt) {
    if (a->f >= 12) {
        e8_matrix w = view(a, p);
        check(e8_gemv(&book, &w, a->x, a->out, isa, nt), "dispatch");
    } else if (nt == 1) {
        base_gemv(a->f, a->k, a->m, p, a->x, a->out);
    } else {
        #pragma omp parallel num_threads(nt)
        {
            size_t i = omp_get_thread_num(), n = omp_get_num_threads();
            size_t lo = a->m*i/n, hi = a->m*(i+1)/n;
            base_gemv(a->f, a->k, hi-lo, p+lo*a->stride, a->x, a->out+lo);
        }
    }
}

// Multiple warm calls amortize the clock and keep short samples comparable.
// Only the warm loop reuses addresses. The cold loop walks disjoint copies.
static void measure(tile *tiles, size_t count, const char *name, int isa, int nt) {
    uint64_t samples[4][RUNS];
    size_t bytes = tiles->bytes;
    for (int cold = 0; cold <= 1; ++cold) {
        size_t target = cold ? WORK : 8*MIB;
        size_t passes = smoke ? 2 : (target+bytes-1)/bytes;
        for (int i = 0; i < (smoke ? 1 : RUNS); ++i) {
            // Rotate the equal-byte competitors to distribute host noise.
            for (size_t t = 0; t < count; ++t) {
                size_t index = (i+t)%count;
                tile *a = tiles+index;
                int path = a->f >= 12 ? isa : 0;
                check(bytes == a->bytes, "sample size");
                apply(a, a->data, path, nt);
                memset(a->out, 0xff, a->m*sizeof(double));
                if (cold) evict(a->data, bytes*passes);
                uint64_t start = now();
                size_t step = cold ? bytes : 0;
                for (size_t j = 0; j < passes; ++j)
                    apply(a, a->data+j*step, path, nt);
                samples[index][i] = now()-start;
                check(!memcmp(a->ref, a->out, a->m*sizeof(double)), "GEMV bits");
            }
        }
        for (size_t t = 0; t < count; ++t) {
            tile *a = tiles+t;
            report(name, a->m, a->k, format(a->f), a->f >= 12 ? isa : 0, nt, cold,
                   a->bytes, a->count, passes, samples[t]);
        }
    }
}

static tile create(size_t m, size_t k, int f, size_t budget) {
    tile a = {.m=m, .k=k, .f=f};
    if (f >= 12) {
        a.stride = e8_stride(f, k);
        size_t base = m*(a.stride+4);
        a.count = base*86/800000;
        if (budget) {
            check(budget >= base && (budget-base)/8 <= a.count, "COO cap");
            a.count = (budget-base)/8;
        }
        a.bytes = base + 8*a.count;
    } else {
        a.stride = base_stride(f, k);
        a.bytes = m*a.stride;
    }
    check(!budget || budget == a.bytes, "matched payload");
    size_t copies = smoke ? 2 : (WORK+a.bytes-1)/a.bytes;
    a.data = storage(a.bytes*copies);
    fill(&a);
    for (size_t i = 1; i < copies; ++i) memcpy(a.data+i*a.bytes, a.data, a.bytes);
    return a;
}

static void destroy(tile a) {
    free(a.data);
    free(a.out);
    free(a.ref);
    free(a.x);
}

static void run(const char *name, size_t m, size_t k, int f) {
    tile a = create(m, k, f, 0);
    for (int nt = 1; nt <= 8; nt *= 8) {
        if (f < 12) measure(&a, 1, name, 0, nt);
        else for (int isa = E8_SCALAR; isa <= E8_VNNI; ++isa)
            measure(&a, 1, name, isa, nt);
    }
    omp_pause_resource_all(omp_pause_soft);
    destroy(a);
}

static void bandwidth(int nt, bool cold, bool copy) {
    size_t bytes = (smoke ? 1 : cold ? 96 : 4)*MIB;
    uint64_t *src = storage(bytes), *dst = storage(bytes), samples[RUNS];
    size_t n = bytes/sizeof(*src);
    for (size_t j = 0; j < n; ++j) src[j] = j;
    memset(dst, 0, bytes);
    for (int i = -2; i < (smoke ? 1 : RUNS); ++i) {
        if (cold) {
            evict((uint8_t *)src, bytes);
            if (copy) evict((uint8_t *)dst, bytes);
        }
        uint64_t sum = 0, t = now();
        #pragma omp parallel num_threads(nt) if(nt > 1) reduction(+:sum)
        {
            size_t tid = omp_get_thread_num(), team = omp_get_num_threads();
            size_t lo = n*tid/team, hi = n*(tid+1)/team;
            if (copy) memcpy(dst+lo, src+lo, (hi-lo)*sizeof(*src));
            else {
                #pragma omp simd reduction(+:sum)
                for (size_t j = lo; j < hi; ++j) sum += src[j];
            }
        }
        uint64_t elapsed = now()-t;
        check(copy ? !memcmp(src, dst, bytes) : sum == n*(n-1)/2, "memory stream");
        if (i >= 0) samples[i] = elapsed;
    }
    report("stream", 0, 0, copy ? "memcpy" : "read", 0, nt, cold, bytes, 0, 1, samples);
    free(src);
    free(dst);
}

int main(int argc, char **argv) {
    smoke = argc == 2 && !strcmp(argv[1], "--smoke");
    check(argc == 1 || smoke, "usage: bench [--smoke]");
    check(e8_init(&book) && base_init(), "LUTs");
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(8)
    {
        #pragma omp single
        check(omp_get_num_threads() == 8, "eight workers");
    }
    omp_pause_resource_all(omp_pause_soft);
    printf("shape,m,k,format,isa,threads,cache,bytes,escapes,copies");
    for (int i = 0; i < (smoke ? 1 : RUNS); ++i) printf(",ns%d", i+1);
    putchar('\n');
    for (int nt = 1; nt <= 8; nt *= 8)
        for (int cold = 0; cold <= 1; ++cold)
            for (int copy = 0; copy <= 1; ++copy) bandwidth(nt, cold, copy);
    omp_pause_resource_all(omp_pause_soft);
    // Exact equal-byte panels keep K and serialized bytes fixed, varying M.
    static const struct {
        const char *name;
        size_t m, k, budget, rows12, rows15;
    } shapes[] = {
        {"hone",2496,1024,2095632,10684,8582},
        {"qwen",4864,896,2095632,12174,9788},
        {"gemma",6912,1152,2097480,9526,7652},
        {"square",4096,4096,2084544,2698,2162}
    };
    const int formats[] = {12, 15, BASE_INT2, BASE_IQ2_XXS, BASE_Q2_K};
    for (size_t i = 0; i < sizeof shapes/sizeof shapes[0]; ++i) {
        size_t k = shapes[i].k, b = shapes[i].budget;
        for (size_t j = 0; j < 5; ++j)
            run(shapes[i].name, smoke ? 64 : shapes[i].m, k, formats[j]);
        if (smoke) continue;
        tile panel[] = {
            create(shapes[i].rows12, k, 12, b), create(shapes[i].rows15, k, 15, b),
            create(b/base_stride(BASE_IQ2_XXS,k), k, BASE_IQ2_XXS, b),
            create(b/base_stride(BASE_Q2_K,k), k, BASE_Q2_K, b)
        };
        for (int nt = 1; nt <= 8; nt *= 8) measure(panel, 4, "equal", E8_VNNI, nt);
        omp_pause_resource_all(omp_pause_soft);
        for (size_t t = 0; t < 4; ++t) destroy(panel[t]);
    }
    struct rusage usage;
    check(!getrusage(RUSAGE_SELF, &usage), "rusage");
    fprintf(stderr, "peak_rss_kib=%ld\n", usage.ru_maxrss);
    check(usage.ru_maxrss < 500*1024, "RSS limit");
    return ferror(stdout);
}
