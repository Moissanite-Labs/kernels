// SPDX-License-Identifier: Apache-2.0
// Keep this TU at the the packed kernel baseline ISA. Reuse the exact VNNI row
// function, including both prefetching and the binary search for COO.
#include "gemv.c"

void profile_rows(const e8_book *book, const e8_matrix *w, const int8_t *x,
                  double *raw, int bias, size_t begin, size_t end) {
    rows(book, w, x, NULL, raw, select_row(E8_VNNI, false), bias, begin, end);
}
