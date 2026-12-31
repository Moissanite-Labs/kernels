// SPDX-License-Identifier: Apache-2.0
// Optional direct interoperability check. Link Wave 1's unmodified C11 sources.
// Rename only the symbols declared by both interfaces in the current header.
#include "e8.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define E8_SMALL PORT_SMALL
#define E8_LARGE PORT_LARGE
#define e8_init port_init
#define e8_pack port_pack
#include "e8_gemv.h"
#undef e8_pack
#undef e8_init
#undef E8_LARGE
#undef E8_SMALL

enum { M = 512, K = 256 };
static E8Book source;
static e8_book port;
static int weights[M*K];
static Metric gram[K/16];

static void require(bool ok) {
    if (!ok) { fputs("E8 interoperability failure\n", stderr); exit(1); }
}

int main(void) {
    require(e8_init(&source) && port_init(&port));
    for (int i = 0; i < E8_LARGE; ++i)
        for (int j = 0; j < 8; ++j) require(source.y[i][j] + 8 == port.biased[i][j]);
    int design[8*16];
    for (int i = 0; i < 8*16; ++i) design[i] = (i*i+13*i+9)%19 - 9;
    for (int i = 0; i < K/16; ++i) require(metric_init(gram+i, design, 8, 32));
    uint32_t state = 17;
    for (int i = 0; i < M*K; ++i) {
        state = 1664525u*state + 1013904223u;
        weights[i] = ((int)(state>>22) - 512)*(i%307 == 0 ? 16 : 1);
    }
    int8_t small[K];
    int16_t wide[K];
    double x[K], ref[M], got[M];
    for (int i = 0; i < K; ++i) {
        small[i] = (173*i)%256-128;
        wide[i] = (733*i)%65536-32768;
    }
    size_t checked = 0;
    for (int b = 12; b <= 15; b += 3) {
        Packed p;
        require(quantize(&p, &source, weights, M, K, b, BY_BITS, gram));
        require(packed_valid(&p) && p.count > 0 && p.stride == e8_stride(b, K));
        e8_coo *esc = malloc(sizeof(*esc)*p.count);
        require(esc != NULL);
        for (size_t z = 0; z < p.count; ++z)
            esc[z] = (e8_coo){p.coo[z].pos, p.coo[z].value};
        require(!memcmp(esc, p.coo, sizeof(*esc)*p.count));
        e8_matrix w = {M, K, p.count, b, p.data, p.scale, esc};
        require(e8_validate(&w, M*p.stride, M, p.count));
        for (int i = 0; i < M; ++i) {
            uint16_t ids[K/8];
            uint8_t row[15*K/64];
            for (int j = 0; j < K/8; ++j) ids[j] = e8_read(b, p.data+i*p.stride, j);
            require(port_pack(b, K, ids, row) && !memcmp(row, p.data+i*p.stride, p.stride));
        }
        for (int mode = 0; mode < 2; ++mode) {
            for (int i = 0; i < K; ++i) x[i] = (mode ? wide[i] : small[i])/32.;
            matvec(&source, &p, x, ref);
            for (int isa = E8_AUTO; isa <= E8_VNNI; ++isa) {
                require(mode ? e8_gemv16(&port, &w, wide, got, isa, 3)
                             : e8_gemv(&port, &w, small, got, isa, 3));
                require(!memcmp(ref, got, sizeof got));
                checked += M;
            }
        }
        printf("E%d rows=%d stride=%zu escapes=%zu\n", b, M, p.stride, p.count);
        free(esc);
        packed_destroy(&p);
    }
    printf("Wave 1 output checks=%zu bit_mismatches=0 max_ulp=0\n", checked);
}
