// SPDX-License-Identifier: Apache-2.0
/* Foreign-function entry point for the age-based eviction experiment. */
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include "merit_monarch_sq8_router.h"

/* SQ8 inputs: (capacity * 3/2, dim) keys and (nq, dim) queries, sharing
 * a scale. Outputs: (nq, k) token indices and squared distances, (nq,)
 * search times in ns, and counts of evictions, reuses, visits, exits.
 * Optional non-overlapping payload and storage matrices have one byte
 * row per input key and physical slot, respectively (slot = token % capacity). */
int mv_route(uint32_t capacity, uint32_t dim, uint32_t nq, uint32_t k,
             const uint8_t *keys, const uint8_t *queries, uint32_t *ids,
             int32_t *d2, uint64_t *ns, uint64_t *stats, uint32_t payload_bytes,
             const uint8_t *payload, uint8_t *storage) {
    if (!capacity || capacity % 2 || !nq || !k || k > MERIT_BEAM || k > capacity ||
        !keys || !queries || !ids || !d2 || !ns || !stats || !dim ||
        nq > SIZE_MAX / dim || nq > SIZE_MAX / k / sizeof(*ids) ||
        (payload_bytes && (!payload || capacity > SIZE_MAX / payload_bytes / 3 * 2)) ||
        capacity > SIZE_MAX / dim / 3 * 2) return -1;
    merit_graph *g = merit_create(capacity, dim, payload_bytes, storage);
    merit_ctx *ctx = merit_workspace(g);
    int status = -1;
    if (!ctx) goto done;
    memset(stats, 0, 4 * sizeof(*stats));
    for (uint32_t i = 0; i < capacity; ++i) {
        const uint8_t *row = payload_bytes ? payload + (size_t)i * payload_bytes : NULL;
        if (!merit_insert(g, ctx, i, i, keys + (size_t)i * dim, row)) goto done;
    }
    for (uint32_t i = 0; i < capacity / 2; ++i) {
        merit_id old = g->oldest;
        if ((uint32_t)old != i || !merit_delete(g, old)) goto done;
        ++stats[0];
        uint32_t token = capacity + i;
        const uint8_t *row = payload_bytes ? payload + (size_t)token * payload_bytes : NULL;
        merit_id fresh = merit_insert(g, ctx, i, token, keys + (size_t)token * dim, row);
        if (!fresh || merit_valid(g, old) || merit_payload(g, old) || merit_delete(g, old))
            goto done;
        ++stats[1];
    }
    for (uint32_t i = 0; i < nq; ++i) {
        struct timespec start, end;
        if (clock_gettime(CLOCK_MONOTONIC, &start)) goto done;
        unsigned n = merit_search(g, ctx, queries + (size_t)i * dim, MERIT_BEAM, true);
        if (clock_gettime(CLOCK_MONOTONIC, &end) || n < k) goto done;
        ns[i] = (uint64_t)((int64_t)(end.tv_sec - start.tv_sec) * 1000000000
                           + end.tv_nsec - start.tv_nsec);
        stats[2] += ctx->visited;
        stats[3] += ctx->exits;
        for (uint32_t j = 0; j < k; ++j) {
            merit_hit hit = ctx->beam[j];
            if (!merit_valid(g, hit.id)) goto done;
            uint32_t slot = (uint32_t)hit.id;
            uint64_t token = g->nodes[slot].token;
            if (token < capacity / 2 ||
                token >= capacity + capacity / 2 || token % capacity != slot) goto done;
            ids[(size_t)i * k + j] = (uint32_t)token;
            d2[(size_t)i * k + j] = hit.d2;
        }
    }
    status = 0;
done:
    free(ctx);
    merit_destroy(g);
    return status;
}
