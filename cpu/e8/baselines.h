// SPDX-License-Identifier: Apache-2.0
#ifndef SILIKERNELS_E8_BASELINES_H
#define SILIKERNELS_E8_BASELINES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Trusted benchmark inputs. k is a multiple of 64 in [64, 65536].
// Initialize the IQ2 grid once before starting any workers. x is in Q5
// ticks and must be zero-extended to 256 columns for the two K formats.
enum { BASE_INT2 = 2, BASE_Q2_K = 3, BASE_IQ2_XXS = 4 };

size_t base_stride(int fmt, size_t k);
bool base_init(void);
void base_fill(int fmt, size_t k, size_t rows, uint8_t *data, uint64_t seed);
void base_gemv(int fmt, size_t k, size_t rows, const uint8_t *data,
               const int8_t *x, double *out);
bool base_check(int fmt, size_t k, size_t rows, const uint8_t *data,
                const int8_t *x, const double *out);

#endif
