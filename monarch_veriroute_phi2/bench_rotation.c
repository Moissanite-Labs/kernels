// SPDX-License-Identifier: Apache-2.0
/* Exhaustive unit impulses and single-thread forward throughput. */
#include "csrc/monarch_dyadic_fwht.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { CAP = 4096, INPUTS = 4, TRIALS = 7, ARMS = 4 };
static const char *const names[ARMS] = {"monarch", "shift", "disjoint", "padded"};
static float input[INPUTS][CAP], signs[CAP], work[CAP];

/* Force a real dispatch on each timed iteration, also with LTO. */
static int (*volatile forward)(float *, const float *, unsigned, unsigned,
                               enum mv_rotation, int) = mv_rotate;
static volatile float sink;

static void require(int ok, const char *reason) {
    if (!ok) {
        fprintf(stderr, "rotation benchmark failed at %s\n", reason);
        exit(EXIT_FAILURE);
    }
}

static void diagnose(unsigned d, unsigned l, enum mv_rotation arm) {
    unsigned n = mv_width(d, arm), max_nonzero = 0, min_blocks = n/l;
    double worst_crest = 0;
    for (unsigned i = 0; i < d; ++i) {
        memset(work, 0, d * sizeof(*work));
        work[i] = 1;
        require(mv_rotate(work, signs, d, l, arm, 0) == 0, "unit impulse");
        double norm2 = 0, peak = 0;
        unsigned blocks = 0, nonzero = 0;
        for (unsigned b = 0; b < n; b += l) {
            unsigned before = nonzero;
            for (unsigned j = b; j < b+l; ++j) {
                double x = fabs(work[j]);
                nonzero += x != 0;
                norm2 += x*x;
                if (x > peak) peak = x;
            }
            blocks += nonzero != before;
        }
        require(fabs(norm2 - 1) < 1e-5, "impulse norm");
        unsigned expected = arm == MV_DISJOINT ? 1 : arm == MV_SHIFT ? 2 : n/l;
        require(blocks == expected, "block support");
        if (blocks < min_blocks) min_blocks = blocks;
        if (nonzero > max_nonzero) max_nonzero = nonzero;
        double crest = peak * sqrt(n/norm2);
        if (crest > worst_crest) worst_crest = crest;
    }
    printf("\"width\":%u,\"min_blocks\":%u,\"max_nonzero\":%u,\"worst_crest\":%.9g",
           n, min_blocks, max_nonzero, worst_crest);
}

/* CPU time in this single-thread process. Every arm pays the same d-float
 * input copy and reads its own output. Padding is charged to the padded arm. */
static double batch(unsigned d, unsigned l, enum mv_rotation arm, unsigned reps) {
    float sum = 0;
    clock_t begin = clock();
    for (unsigned i = 0; i < reps; ++i) {
        memcpy(work, input[i % INPUTS], d * sizeof(*work));
        require(forward(work, signs, d, l, arm, 0) == 0, "forward");
        sum += work[i % d];
    }
    clock_t end = clock();
    sink = sum;
    require(begin != (clock_t)-1 && end != (clock_t)-1 && end >= begin, "CPU clock");
    return (double)(end-begin) / CLOCKS_PER_SEC;
}

static void compare(double *row, unsigned i) {
    while (i && row[i] < row[i-1]) {
        double t = row[i];
        row[i] = row[i-1];
        row[--i] = t;
    }
}

static void benchmark(unsigned d, unsigned l) {
    double rates[ARMS][TRIALS];
    unsigned reps[ARMS];
    require(mv_shape(d,l) && mv_width(d,MV_PADDED) <= CAP, "shape");
    mv_signs(signs, d, 42u);
    for (unsigned arm = 0; arm < ARMS; ++arm) {
        reps[arm] = 64;
        while (batch(d, l, arm, reps[arm]) < 0.005) {
            require(reps[arm] < 1u << 24, "timer granularity");
            reps[arm] *= 2;
        }
    }
    for (unsigned t = 0; t < TRIALS; ++t) {
        for (unsigned j = 0; j < ARMS; ++j) {
            unsigned arm = (j+t) % ARMS;
            double seconds = batch(d, l, arm, reps[arm]);
            require(seconds > 0, "timer resolution");
            rates[arm][t] = reps[arm] * 1e-6 / seconds;
            compare(rates[arm], t);
        }
    }
    printf("\"%u\":{", d);
    for (unsigned arm = 0; arm < ARMS; ++arm) {
        printf("%s\"%s\":{", arm ? "," : "", names[arm]);
        diagnose(d, l, arm);
        printf(",\"mvec_s\":%.9g}", rates[arm][TRIALS/2]);
    }
    printf("}");
}

int main(void) {
    const unsigned dims[] = {192, 576, 768, 896, 1152, 1536, 3072, 3840};
    uint32_t state = 17;
    for (unsigned i = 0; i < INPUTS; ++i) {
        for (unsigned j = 0; j < CAP; ++j) {
            state = 1664525u*state + 1013904223u;
            input[i][j] = (float)(state >> 8) * 0x1p-23f - 1.0f;
        }
    }
    printf("{");
    for (unsigned i = 0; i < sizeof(dims)/sizeof(*dims); ++i) {
        if (i) printf(",");
        benchmark(dims[i], dims[i] <= 576 ? 64 : 128);
    }
    puts("}");
    return 0;
}
