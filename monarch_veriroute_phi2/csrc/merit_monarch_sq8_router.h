// SPDX-License-Identifier: Apache-2.0
/* Dynamic MERIT neighborhoods over externally rotated, common-scale SQ8 rows.
 * Mutations require exclusive access. Concurrent readers share only the
 * quiescent graph and supply independent workspaces. See README for sources. */
#ifndef MERIT_MONARCH_SQ8_ROUTER_H
#define MERIT_MONARCH_SQ8_ROUTER_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

enum { MERIT_DEGREE = 12, MERIT_LINKS = MERIT_DEGREE + 1, MERIT_SCOPE = 24,
       MERIT_BEAM = 64, MERIT_MAX_DIM = 32768 };
_Static_assert(255 * 255 * MERIT_MAX_DIM <= INT32_MAX, "SQ8 squared L2 bound");

/* Each lane is one candidate. INT32_MAX denotes a rejected prefix, strictly
 * above the cutoff: equal distances still participate in slot tie-breaking. */
static inline bool merit_dist4(const uint8_t *q, const uint8_t *const *rows,
                               unsigned count, uint32_t dim, int32_t cutoff,
                               int32_t *d2) {
    if (!q || !rows || !d2 || !count || count > 4 || !dim ||
        dim % 32 || dim > MERIT_MAX_DIM) return false;
    for (unsigned j = 0; j < count; ++j) {
        if (!rows[j]) return false;
        d2[j] = 0;
    }
    unsigned active = count;
    for (uint32_t i = 0; i < dim && active; i += 32) {
#ifdef __AVX2__
        __m256i a = _mm256_loadu_si256((const __m256i *)(q + i));
        __m256i z = _mm256_setzero_si256();
        __m256i lo = _mm256_unpacklo_epi8(a, z), hi = _mm256_unpackhi_epi8(a, z);
#endif
        for (unsigned j = 0; j < count; ++j) {
            if (d2[j] == INT32_MAX) continue;
#ifdef __AVX2__
            __m256i b = _mm256_loadu_si256((const __m256i *)(rows[j] + i));
            __m256i x = _mm256_sub_epi16(lo, _mm256_unpacklo_epi8(b, z));
            __m256i y = _mm256_sub_epi16(hi, _mm256_unpackhi_epi8(b, z));
            __m256i v = _mm256_add_epi32(_mm256_madd_epi16(x, x), _mm256_madd_epi16(y, y));
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
            d2[j] += _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
#else
            for (unsigned k = i; k < i + 32; ++k) {
                int x = q[k] - rows[j][k];
                d2[j] += x * x;
            }
#endif
            if (i + 32 < dim && d2[j] > cutoff) {
                d2[j] = INT32_MAX;
                --active;
            }
        }
    }
    return true;
}

typedef uint64_t merit_id;
typedef struct {
    merit_id to;
    uint32_t prev, next;  /* Intrusive reverse list of edge indices, writer-only. */
} merit_edge;

typedef struct {
    uint32_t version, incoming, degree;
    bool live;
    merit_id older, newer;
    uint64_t token;
    merit_edge edges[MERIT_LINKS];
} merit_node;

typedef struct {
    uint32_t capacity, dim, payload_bytes;
    merit_node *nodes;
    uint8_t *codes;
    uint8_t *storage; /* Optional caller-owned compact KV rows. */
    merit_id oldest, newest;
} merit_graph;

typedef struct {
    merit_id id;
    int32_t d2;
    bool expanded;
} merit_hit;

typedef struct {
    merit_hit beam[MERIT_BEAM];
    uint32_t capacity, visited, exits;
    uint8_t seen[];
} merit_ctx;

/* dim includes any tail already padded identically by the caller.
 * Optional storage has capacity * payload_bytes bytes and outlives g. */
static inline merit_graph *merit_create(uint32_t capacity, uint32_t dim,
                                        uint32_t payload_bytes, uint8_t *storage) {
    if (payload_bytes && (!storage || capacity > SIZE_MAX / payload_bytes)) return NULL;
    if (!capacity || capacity > UINT32_MAX / MERIT_LINKS || !dim ||
        dim > MERIT_MAX_DIM || dim % 32 || capacity > SIZE_MAX / dim) return NULL;
    merit_graph *g = calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->capacity = capacity;
    g->dim = dim;
    g->payload_bytes = payload_bytes;
    g->storage = storage;
    g->codes = malloc((size_t)capacity * dim);
    g->nodes = calloc(capacity, sizeof(*g->nodes));
    if (!g->codes || !g->nodes) {
        free(g->codes);
        free(g->nodes);
        free(g);
        return NULL;
    }
    return g;
}

static inline void merit_destroy(merit_graph *g) {
    if (!g) return;
    free(g->codes);
    free(g->nodes);
    free(g);
}

static inline merit_ctx *merit_workspace(const merit_graph *g) {
    if (!g) return NULL;
    merit_ctx *ctx = malloc(sizeof(*ctx) + (g->capacity + 7) / 8);
    if (ctx) ctx->capacity = g->capacity;
    return ctx;
}

static inline merit_id merit_handle(const merit_graph *g, uint32_t slot) {
    return ((uint64_t)g->nodes[slot].version << 32) | slot;
}

static inline bool merit_valid(const merit_graph *g, merit_id id) {
    uint32_t slot = (uint32_t)id;
    return g && slot < g->capacity && g->nodes[slot].live && id == merit_handle(g, slot);
}

/* The returned row is borrowed for the duration of the read phase. */
static inline const uint8_t *merit_payload(const merit_graph *g, merit_id id) {
    if (!merit_valid(g, id) || !g->payload_bytes) return NULL;
    return g->storage + (size_t)(uint32_t)id * g->payload_bytes;
}

static inline const uint8_t *merit_row(const merit_graph *g, uint32_t slot) {
    return g->codes + (size_t)slot * g->dim;
}

static inline int32_t merit_metric(const merit_graph *g, uint32_t a, uint32_t b) {
    const uint8_t *x = merit_row(g, a), *y = merit_row(g, b);
    int32_t sum = 0;
    for (uint32_t i = 0; i < g->dim; ++i) {
        int delta = x[i] - y[i];
        sum += delta * delta;
    }
    return sum;
}

/* Sorted, bounded insertion, also used by RobustPrune. */
static inline unsigned merit_offer(merit_hit *a, unsigned n, unsigned limit, merit_hit x) {
    unsigned lo = 0, hi = n;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (a[mid].d2 < x.d2 || (a[mid].d2 == x.d2 && (uint32_t)a[mid].id < (uint32_t)x.id))
            lo = mid + 1;
        else hi = mid;
    }
    if (lo >= limit || (lo < n && a[lo].id == x.id)) return n;
    if (n < limit) ++n;
    memmove(a + lo + 1, a + lo, (n - lo - 1) * sizeof(*a));
    a[lo] = x;
    return n;
}

/* A costlier query can disable prefix rejection for differential tests.
 * The extra chronological chain keeps every live node reachable even when
 * pruning disconnects the geometric neighborhood. */
static inline unsigned merit_search(const merit_graph *g, merit_ctx *ctx, const uint8_t *q,
                                    unsigned width, bool bounded) {
    if (!g || !ctx || !q || ctx->capacity < g->capacity || !width || width > MERIT_BEAM)
        return 0;
    memset(ctx->seen, 0, (g->capacity + 7) / 8);
    ctx->visited = ctx->exits = 0;
    unsigned n = 0, count = 2;
    merit_id neighbors[MERIT_LINKS + 2] = {g->oldest, g->newest};
    for (;;) {
        const uint8_t *rows[4];
        merit_id ids[4];
        unsigned batch = 0;
        for (unsigned i = 0; i <= count; ++i) {
            if (i < count && merit_valid(g, neighbors[i])) {
                uint32_t s = (uint32_t)neighbors[i];
                uint8_t mask = (uint8_t)(1u << (s % 8));
                if (!(ctx->seen[s / 8] & mask)) {
                    ctx->seen[s / 8] |= mask;
                    ids[batch] = neighbors[i];
                    rows[batch++] = merit_row(g, s);
                }
            }
            if (batch && (batch == 4 || i == count)) {
                int32_t d2[4];
                int32_t bound = bounded && n == width ? ctx->beam[n - 1].d2 : INT32_MAX;
                if (!merit_dist4(q, rows, batch, g->dim, bound, d2)) return 0;
                ctx->visited += batch;
                for (unsigned j = 0; j < batch; ++j) {
                    if (d2[j] == INT32_MAX) ++ctx->exits;
                    else n = merit_offer(ctx->beam, n, width, (merit_hit){ids[j], d2[j], false});
                }
                batch = 0;
            }
        }
        unsigned next = 0;
        while (next < n && ctx->beam[next].expanded) ++next;
        if (next == n) return n;
        ctx->beam[next].expanded = true;
        const merit_node *u = &g->nodes[(uint32_t)ctx->beam[next].id];
        neighbors[0] = u->older;
        neighbors[1] = u->newer;
        count = u->degree + 2;
        for (unsigned i = 0; i < u->degree; ++i) neighbors[i + 2] = u->edges[i].to;
    }
}

/* Strictly local deletion: a reverse list gives all affected rows without
 * scanning the cache. Edge positions move only under exclusive mutation. */
static inline merit_edge *merit_at(merit_graph *g, uint32_t i) {
    return &g->nodes[i / MERIT_LINKS].edges[i % MERIT_LINKS];
}

static inline void merit_link(merit_graph *g, uint32_t src, merit_id dst) {
    uint32_t i = src * MERIT_LINKS + g->nodes[src].degree++;
    uint32_t *head = &g->nodes[(uint32_t)dst].incoming;
    *merit_at(g, i) = (merit_edge){dst, UINT32_MAX, *head};
    if (*head != UINT32_MAX) merit_at(g, *head)->prev = i;
    *head = i;
}

static inline void merit_unlink(merit_graph *g, uint32_t i) {
    merit_edge e = *merit_at(g, i);
    if (e.prev == UINT32_MAX) g->nodes[(uint32_t)e.to].incoming = e.next;
    else merit_at(g, e.prev)->next = e.next;
    if (e.next != UINT32_MAX) merit_at(g, e.next)->prev = e.prev;
    uint32_t src = i / MERIT_LINKS;
    uint32_t last = src * MERIT_LINKS + --g->nodes[src].degree;
    if (i != last) {
        merit_edge moved = *merit_at(g, last);
        *merit_at(g, i) = moved;
        if (moved.prev == UINT32_MAX) g->nodes[(uint32_t)moved.to].incoming = i;
        else merit_at(g, moved.prev)->next = i;
        if (moved.next != UINT32_MAX) merit_at(g, moved.next)->prev = i;
    }
}

static inline void merit_clear_links(merit_graph *g, uint32_t slot) {
    while (g->nodes[slot].degree)
        merit_unlink(g, slot * MERIT_LINKS + g->nodes[slot].degree - 1);
}

/* Exact alpha = 6/5 on integer distances. Inputs may arrive unsorted.
 * Restricting candidates to scope also restricts all occluding vertices. */
static inline unsigned merit_prune(const merit_graph *g, uint32_t center,
                                   const uint32_t *pool, unsigned len, uint32_t *out) {
    merit_hit ordered[MERIT_BEAM];
    unsigned n = 0, kept = 0;
    for (unsigned i = 0; i < len; ++i) {
        uint32_t u = pool[i];
        if (u == center) continue;
        merit_hit hit = {merit_handle(g, u), merit_metric(g, center, u), false};
        n = merit_offer(ordered, n, MERIT_BEAM, hit);
    }
    for (unsigned i = 0; i < n && kept < MERIT_DEGREE; ++i) {
        unsigned j = 0;
        while (j < kept && 36LL * merit_metric(g, out[j], (uint32_t)ordered[i].id) >
                           25LL * ordered[i].d2) ++j;
        if (j == kept) out[kept++] = (uint32_t)ordered[i].id;
    }
    return kept;
}

static inline void merit_merge(merit_graph *g, uint32_t center, const uint32_t *extra,
                               unsigned count, merit_id parent) {
    uint32_t pool[MERIT_LINKS + MERIT_DEGREE], out[MERIT_DEGREE];
    memcpy(pool, extra, count * sizeof(*pool));
    merit_node *node = &g->nodes[center];
    for (unsigned i = 0; i < node->degree; ++i) pool[count++] = (uint32_t)node->edges[i].to;
    unsigned kept = merit_prune(g, center, pool, count, out);
    merit_clear_links(g, center);
    for (unsigned i = 0; i < kept; ++i) {
        merit_id id = merit_handle(g, out[i]);
        merit_link(g, center, id);
        if (id == parent) parent = 0;
    }
    /* One extra directed link preserves the scoped spanning tree even if
     * an ambient neighbor would otherwise occlude the parent. */
    if (parent) merit_link(g, center, parent);
}

/* The caller owns slot selection. Zero indicates failure. A saturated
 * generation permanently retires its slot instead of wrapping. */
static inline merit_id merit_insert(merit_graph *g, merit_ctx *ctx, uint32_t slot,
                                    uint64_t token, const uint8_t *code, const uint8_t *payload) {
    if (!g || !ctx || !code || ctx->capacity < g->capacity || slot >= g->capacity ||
        (g->payload_bytes && !payload)) return 0;
    merit_node *v = &g->nodes[slot];
    if (v->live || v->version == UINT32_MAX) return 0;
    unsigned n = merit_search(g, ctx, code, MERIT_BEAM / 2, true);
    memmove(g->codes + (size_t)slot * g->dim, code, g->dim);
    if (payload && g->payload_bytes)
        memmove(g->storage + (size_t)slot * g->payload_bytes, payload, g->payload_bytes);
    *v = (merit_node){.version = v->version + 1, .incoming = UINT32_MAX, .live = true,
                      .older = g->newest, .token = token};
    merit_id id = merit_handle(g, slot);
    if (g->newest) g->nodes[(uint32_t)g->newest].newer = id;
    else g->oldest = id;
    g->newest = id;
    uint32_t pool[MERIT_BEAM], out[MERIT_DEGREE];
    for (unsigned i = 0; i < n; ++i) pool[i] = (uint32_t)ctx->beam[i].id;
    unsigned kept = merit_prune(g, slot, pool, n, out);
    for (unsigned i = 0; i < kept; ++i) {
        merit_link(g, slot, merit_handle(g, out[i]));
        merit_merge(g, out[i], &slot, 1, 0);
    }
    return id;
}

static inline void merit_repair(merit_graph *g, const uint32_t *scope, unsigned n) {
    if (n < 2) return;
    int32_t nearest[MERIT_SCOPE];
    bool added[MERIT_SCOPE] = {false};
    merit_id parent[MERIT_SCOPE] = {0};
    for (unsigned i = 0; i < n; ++i) nearest[i] = INT32_MAX;
    nearest[0] = 0;
    /* Dense Prim on incident vertices only. */
    for (unsigned step = 0; step < n; ++step) {
        unsigned u = 0;
        for (unsigned j = 0; j < n; ++j)
            if (!added[j] && (added[u] || nearest[j] < nearest[u])) u = j;
        added[u] = true;
        for (unsigned j = 0; j < n; ++j) {
            if (added[j]) continue;
            int32_t d2 = merit_metric(g, scope[u], scope[j]);
            if (d2 < nearest[j]) {
                nearest[j] = d2;
                parent[j] = merit_handle(g, scope[u]);
            }
        }
    }
    for (unsigned i = 0; i < n; ++i) {
        uint32_t local[MERIT_DEGREE];
        unsigned count = merit_prune(g, scope[i], scope, n, local);
        merit_merge(g, scope[i], local, count, parent[i]);
    }
}

static inline bool merit_delete(merit_graph *g, merit_id id) {
    if (!merit_valid(g, id)) return false;
    uint32_t slot = (uint32_t)id;
    merit_node *v = &g->nodes[slot];
    if (v->older) g->nodes[(uint32_t)v->older].newer = v->newer;
    else g->oldest = v->newer;
    if (v->newer) g->nodes[(uint32_t)v->newer].older = v->older;
    else g->newest = v->older;
    v->live = false;
    uint32_t scope[MERIT_SCOPE];
    unsigned n = 0;
    for (unsigned i = 0; i < v->degree; ++i) scope[n++] = (uint32_t)v->edges[i].to;
    merit_clear_links(g, slot);
    while (v->incoming != UINT32_MAX) {
        uint32_t src = v->incoming / MERIT_LINKS;
        merit_unlink(g, v->incoming);
        if (n < MERIT_SCOPE) {
            unsigned j = 0;
            while (j < n && scope[j] != src) ++j;
            if (j == n) scope[n++] = src;
        }
    }
    merit_repair(g, scope, n);
    return true;
}

/* Optional benchmark entry point implemented in router_bridge.c. */
int mv_route(uint32_t capacity, uint32_t dim, uint32_t nq, uint32_t k,
             const uint8_t *keys, const uint8_t *queries, uint32_t *ids,
             int32_t *d2, uint64_t *ns, uint64_t *stats, uint32_t payload_bytes,
             const uint8_t *payload, uint8_t *storage);

#endif
