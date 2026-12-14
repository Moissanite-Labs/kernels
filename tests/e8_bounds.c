// SPDX-License-Identifier: Apache-2.0
// Minimal allocations ending exactly at each logical buffer boundary, for ASan.
#include "e8_gemv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static e8_book book;
static void check(bool ok) {
    if (!ok) { fputs("bounds smoke failure\n", stderr); exit(1); }
}

static void exercise(unsigned b, size_t k) {
    const size_t m = 5, stride = e8_stride(b,k);
    uint16_t *ids = malloc(k/8*sizeof(*ids));
    uint8_t *buf = malloc(m*stride+1);
    int8_t *x = malloc(k);
    int16_t *wide = malloc(k*sizeof(*wide));
    float s[] = {1, 0.5f, 20000/256.f, 1/256.f, 3};
    e8_coo coo[] = {{0, 4096}, {1, -4096}, {k-1, 0}, {k, -2}, {m*k-1, 1}};
    check(ids && buf && x && wide);
    e8_matrix w = {m, k, 5, b, buf+1, s, coo};
    for (size_t i = 0; i < k; ++i) {
        x[i] = i%2 ? 127 : -128;
        wide[i] = i%2 ? 32767 : -32768;
    }
    for (size_t r = 0; r < m; ++r) {
        for (size_t j = 0; j < k/8; ++j)
            ids[j] = (j*23+r*997)%(b == 12 ? E8_SMALL : E8_LARGE);
        check(e8_pack(b, k, ids, buf+1+r*stride));
    }
    check(e8_validate(&w, m*stride, m, 5));
    double expected[5], out[5];
    for (int mode = 0; mode < 2; ++mode) {
        check(mode ? e8_gemv16(&book, &w, wide, expected, E8_SCALAR, 1)
                   : e8_gemv(&book, &w, x, expected, E8_SCALAR, 1));
        for (int isa = E8_AUTO; isa <= E8_VNNI; ++isa) {
            memset(out, 255, sizeof out);
            check(mode ? e8_gemv16(&book, &w, wide, out, isa, 3)
                       : e8_gemv(&book, &w, x, out, isa, 3));
            check(!memcmp(expected, out, sizeof out));
        }
    }
    free(ids);
    free(buf);
    free(x);
    free(wide);
}

int main(void) {
    check(e8_init(&book));
    for (unsigned b = 12; b <= 15; b += 3) {
        for (size_t k = 8; k <= 256; k += 8) exercise(b, k);
        exercise(b, 65528);
        exercise(b, 65536);
    }
    puts("ASan + UBSan bounds smoke passed");
}
