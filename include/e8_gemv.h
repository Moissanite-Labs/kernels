// SPDX-License-Identifier: Apache-2.0
#ifndef SILIKERNELS_E8_GEMV_H
#define SILIKERNELS_E8_GEMV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { E8_SMALL = 3985, E8_LARGE = 31361 };
typedef struct { _Alignas(8) uint8_t biased[E8_LARGE][8]; } e8_book;
typedef struct { uint32_t pos; float value; } e8_coo;
typedef struct {
    size_t rows, cols, count;
    unsigned bits;
    const uint8_t *data;
    const float *scale;
    const e8_coo *coo;
} e8_matrix;
typedef enum { E8_AUTO, E8_SCALAR, E8_AVX2, E8_AVX512, E8_VNNI } e8_isa;

bool e8_init(e8_book *book);
size_t e8_stride(unsigned bits, size_t cols);
bool e8_pack(unsigned bits, size_t cols, const uint16_t *ids, uint8_t *row);
bool e8_validate(const e8_matrix *w, size_t data_bytes, size_t scales, size_t escapes);
bool e8_available(e8_isa isa);

// Trusted fast path. Initialize the book, validate the immutable matrix once,
// then pass K signed Q5 ticks, M disjoint binary64 outputs and threads >= 1.
// Returns false for missing arguments, unavailable ISA or invalid thread count.
bool e8_gemv(const e8_book *book, const e8_matrix *w, const int8_t *x,
             double *out, e8_isa isa, int threads);
bool e8_gemv16(const e8_book *book, const e8_matrix *w, const int16_t *x,
               double *out, e8_isa isa, int threads);

#endif
