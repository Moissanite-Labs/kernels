#ifndef POSEIDON2_PQC_ROUND_H
#define POSEIDON2_PQC_ROUND_H

#include <stdint.h>

/*
 * All input and output arrays are disjoint. r, z are 256 canonical residues,
 * h is 256 bits represented by int32_t values 0 or 1. The public bound is in
 * [0, 8380417]. A return value of 1 means some centered |r[i]| >= bound.
 * "44" and "16" denote m = (q-1)/(2*gamma2).
 *
 * Power2Round and Decompose write the high polynomial followed by the low.
 * Each Hint operation writes a single polynomial. The combined benchmark
 * writes six in order, Power2Round high/low, Decompose high/low,
 * MakeHint(z,r), UseHint(MakeHint(z,r),r), and returns the same flag as norm.
 */
void round_power2_scalar(int32_t *out, const int32_t *r);
uint32_t round_norm_scalar(const int32_t *r, uint32_t bound);
void round_power2(int32_t *out, const int32_t *r);
uint32_t round_norm(const int32_t *r, uint32_t bound);

#define DECLARE_ROUND(m)                                                       \
void round##m##_decompose_scalar(int32_t *, const int32_t *);                    \
void round##m##_makehint_scalar(int32_t *, const int32_t *, const int32_t *);   \
void round##m##_makehint_eager(int32_t *, const int32_t *, const int32_t *);    \
void round##m##_usehint_scalar(int32_t *, const int32_t *, const int32_t *);    \
void round##m##_decompose(int32_t *out, const int32_t *r);                      \
void round##m##_makehint(int32_t *out, const int32_t *r, const int32_t *z);     \
void round##m##_usehint(int32_t *out, const int32_t *r, const int32_t *h);      \
uint32_t round##m##_scalar(int32_t *out, const int32_t *r, const int32_t *z,   \
                           uint32_t bound);                                    \
uint32_t round##m##_eager(int32_t *out, const int32_t *r, const int32_t *z,    \
                          uint32_t bound);                                     \
uint32_t round##m##_fast(int32_t *out, const int32_t *r, const int32_t *z,     \
                         uint32_t bound)

DECLARE_ROUND(44);
DECLARE_ROUND(16);
#undef DECLARE_ROUND

/* Native differential test. Zero on success. */
int64_t round_verify(void);

#endif
