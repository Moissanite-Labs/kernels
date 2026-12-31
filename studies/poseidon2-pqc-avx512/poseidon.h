#ifndef POSEIDON2_PQC_POSEIDON_H
#define POSEIDON2_PQC_POSEIDON_H
#include <stdint.h>
#include <stddef.h>
/* Canonical input and output. Variants 0,1,2 are scalar, eager and delayed.
 * Batch is [n/16][coordinate][lane]. Layer is leaves[2*n][8] to parents[n][8].
 * Both require n divisible by 16. Use disjoint arrays for a layer. */
typedef void (*permutation)(uint32_t *out, const uint32_t *in);
typedef struct {
    const char *name;
    uint32_t p, t;
    permutation scalar, eager, delayed;
} pose_profile;
extern const pose_profile profiles[];
extern const size_t nprofiles;
void pose_batch(unsigned, unsigned, uint32_t *, const uint32_t *, size_t n);
void pose_layer(unsigned, unsigned, uint32_t *, const uint32_t *, size_t n);
void pose_single(unsigned, unsigned, uint32_t *, const uint32_t *);
#endif
