// SPDX-License-Identifier: Apache-2.0
#include "csrc/monarch_dyadic_fwht.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d failed %s\n", __FILE__, __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

enum { MAX_L = 128, CAP = MAX_L*MAX_L };
static float signs[CAP], storage[CAP+2];
static int32_t original[CAP], numerator[CAP], staged[CAP];
static int8_t walsh[MAX_L][MAX_L];

/* Construct Walsh characters directly, independently of butterfly order. */
static void characters(void) {
    for (unsigned i = 0; i < MAX_L; ++i) {
        for (unsigned j = 0; j < MAX_L; ++j) {
            int sign = 1;
            for (unsigned v = i & j; v; v &= v-1) sign = -sign;
            walsh[i][j] = (int8_t)sign;
        }
    }
}

/* Explicit matrix-vector products and out-of-place scatter. */
static void direct_check(unsigned d, unsigned l) {
    unsigned blocks = d/l;
    for (unsigned b = 0; b < blocks; ++b) {
        for (unsigned i = 0; i < l; ++i) {
            int32_t sum = 0;
            for (unsigned j = 0; j < l; ++j) {
                unsigned at = b*l+j;
                sum += walsh[i][j] * original[at] * (int32_t)signs[at];
            }
            unsigned group = i;
            if (l == 64 && blocks == 9) group = (i+1)%8 ? i/8 : 8;
            unsigned dst = ((b+group) % blocks)*l + i;
            staged[dst] = sum * (int32_t)signs[d-1-dst];
        }
    }
    for (unsigned b = 0; b < blocks; ++b) {
        for (unsigned i = 0; i < l; ++i) {
            int32_t sum = 0;
            for (unsigned j = 0; j < l; ++j) sum += walsh[i][j] * staged[b*l+j];
            CHECK(sum == numerator[b*l+i]);
        }
    }
}

static void round_trip(unsigned d, unsigned l) {
    mv_signs(signs, d, 42u);
    uint32_t state = d + 17;
    for (unsigned i = 0; i < d; ++i) {
        state = state * 1664525u + 1013904223u;
        numerator[i] = original[i] = (int32_t)(state % 7) - 3;
    }
    CHECK(mv_numerator(numerator, signs, d, l, 0) == 0);
    direct_check(d, l);
    for (unsigned arm = MV_MONARCH; arm <= MV_PADDED; ++arm) {
        unsigned n = mv_width(d, arm);
        CHECK(n >= d && n <= CAP);
        CHECK(arm == MV_PADDED ? ((n & (n-1)) == 0 && n/2 < d) : n == d);
        float *x = storage + 1; /* Exercise unaligned loads and tail guards. */
        x[-1] = x[n] = -12345;
        for (unsigned i = 0; i < d; ++i) x[i] = (float)original[i];
        for (unsigned i = d; i < n; ++i) x[i] = NAN;
        CHECK(mv_rotate(x, signs, d, l, arm, 0) == 0);
        CHECK(x[-1] == -12345 && x[n] == -12345);
        double input_norm2 = 0, output_norm2 = 0;
        for (unsigned i = 0; i < d; ++i) {
            input_norm2 += original[i] * original[i];
            if (arm == MV_MONARCH) CHECK(x[i]*l == numerator[i]);
        }
        for (unsigned i = 0; i < n; ++i) output_norm2 += (double)x[i]*x[i];
        CHECK(fabs(output_norm2 - input_norm2) <= 1e-5 * input_norm2);
        CHECK(mv_rotate(x, signs, d, l, arm, 1) == 0);
        CHECK(x[-1] == -12345 && x[n] == -12345);
        for (unsigned i = 0; i < d; ++i) {
            if (arm == MV_MONARCH) CHECK(x[i] == original[i]);
            else CHECK(fabsf(x[i] - original[i]) < 1e-5f);
        }
    }
    CHECK(mv_numerator(numerator, signs, d, l, 1) == 0);
    for (unsigned i = 0; i < d; ++i)
        CHECK(numerator[i] == original[i]*(int32_t)(l*l));
}

static void invalid_inputs(void) {
    CHECK(!mv_shape(0, 32) && !mv_shape(32, 0));
    CHECK(!mv_shape(33, 32) && !mv_shape(16, 16) && !mv_shape(256, 256));
    CHECK(!mv_shape(33*32, 32) && !mv_shape(129*128, 128));
    CHECK(mv_rotate(NULL, signs, 32, 32, MV_MONARCH, 0) != 0);
    CHECK(mv_rotate(storage, NULL, 32, 32, MV_MONARCH, 0) != 0);
    CHECK(mv_rotate(storage, signs, 0, 32, MV_MONARCH, 0) != 0);
    CHECK(mv_rotate(storage, signs, 32, 32, (enum mv_rotation)99, 0) != 0);
    CHECK(mv_numerator(NULL, signs, 32, 32, 0) != 0);
    CHECK(mv_numerator(numerator, NULL, 32, 32, 0) != 0);
    for (unsigned l = 32; l <= MAX_L; l *= 2) {
        mv_signs(signs, l, 42u);
        int32_t limit = INT32_MAX / (int32_t)(l*l);
        for (unsigned i = 0; i < l; ++i)
            original[i] = (int32_t)signs[i] * limit;
        memcpy(numerator, original, l*sizeof(*original));
        CHECK(mv_numerator(numerator, signs, l, l, 0) == 0);
        for (int pass = 0; pass < 2; ++pass) {
            original[l-1] = pass ? INT32_MIN : limit+1;
            memcpy(numerator, original, l*sizeof(*original));
            CHECK(mv_numerator(numerator, signs, l, l, pass) != 0);
            CHECK(!memcmp(numerator, original, l*sizeof(*original)));
        }
        numerator[l-1] = 1;
        signs[l-1] = NAN;
        CHECK(mv_numerator(numerator, signs, l, l, 0) != 0);
    }
}

int main(void) {
    invalid_inputs();
    characters();
    for (unsigned l = 32; l <= MAX_L; l *= 2)
        for (unsigned b = 1; b <= l; ++b)
            round_trip(b*l, l);
    puts("PASS rotation, 224 shapes, integer matrix and four forward/inverse pairs");
    return 0;
}
