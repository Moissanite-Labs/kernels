#ifndef POSEIDON2_PQC_POLY_H
#define POSEIDON2_PQC_POLY_H

#include <stdint.h>

/* Call once before starting any worker threads. All input and output arrays
 * are disjoint, row-major uint32_t, canonical standard residues.
 * A[k][l][256], b[l][256] use the FIPS transform order, out[k][256] is in
 * coefficient order. Dimensions are 3x3, 4x4, 6x5 and 8x7 respectively. */
void poly_init(void);
#define DECL_POLY(name) \
    void poly_##name##_scalar(uint32_t *, const uint32_t *, const uint32_t *); \
    void poly_##name##_eager(uint32_t *, const uint32_t *, const uint32_t *); \
    void poly_##name##_delayed(uint32_t *, const uint32_t *, const uint32_t *)
DECL_POLY(kem3);
DECL_POLY(kem4);
DECL_POLY(dsa65);
DECL_POLY(dsa87);
#undef DECL_POLY

#endif
