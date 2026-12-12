// SPDX-License-Identifier: Apache-2.0
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include "csrc/merit_monarch_sq8_router.h"

#define CHECK(test) do { \
    if (!(test)) { \
        fprintf(stderr, "line %d failed: %s\n", __LINE__, #test); \
        exit(1); \
    } \
} while (0)

enum { DIM = 192, SLOTS = 96, READERS = 8, PAYLOAD = 13 };

static void test_metric(void) {
    CHECK(!merit_create(3, MERIT_MAX_DIM + 32, 0, NULL));
    CHECK(!merit_create(1, 33, 0, NULL));
    CHECK(!merit_create(0, DIM, 0, NULL));
    CHECK(!merit_create(UINT32_MAX, DIM, 0, NULL));
    uint8_t zero[MERIT_MAX_DIM] = {0}, hi[MERIT_MAX_DIM], tie[MERIT_MAX_DIM] = {0};
    memset(hi, 255, sizeof hi);
    tie[3] = 5;
    const uint8_t *rows[] = {hi, zero, tie, hi};
    int32_t d2[4];
    CHECK(!merit_dist4(zero, rows, 4, MERIT_MAX_DIM + 32, INT32_MAX, d2));
    CHECK(!merit_dist4(zero, rows, 5, MERIT_MAX_DIM, INT32_MAX, d2));
    CHECK(merit_dist4(zero, rows, 4, MERIT_MAX_DIM, INT32_MAX, d2));
    CHECK(d2[0] == 2130739200 && d2[1] == 0 && d2[2] == 25 && d2[3] == d2[0]);
    CHECK(merit_dist4(zero, rows, 4, MERIT_MAX_DIM, 25, d2));
    CHECK(d2[0] == INT32_MAX && d2[1] == 0 && d2[2] == 25 && d2[3] == d2[0]);
}

static void test_guard(void) {
    uint8_t row[DIM] = {0};
    merit_graph *g = merit_create(1, DIM, 0, NULL);
    merit_ctx *ctx = merit_workspace(g);
    CHECK(ctx);
    merit_id first = merit_insert(g, ctx, 0, 0, row, NULL);
    CHECK(first && !merit_insert(g, ctx, 0, 1, row, NULL));
    merit_id id = first;
    for (uint32_t i = 1; i <= 65536; ++i) {
        CHECK(merit_delete(g, id) && !merit_valid(g, id));
        id = merit_insert(g, ctx, 0, i, row, NULL);
        CHECK(id && !merit_delete(g, first));
    }
    CHECK((id >> 32) == 65537 && merit_delete(g, id));
    g->nodes[0].version = UINT32_MAX - 1;
    id = merit_insert(g, ctx, 0, 1, row, NULL);
    CHECK((id >> 32) == UINT32_MAX && merit_delete(g, id));
    CHECK(!merit_insert(g, ctx, 0, 2, row, NULL) && !g->oldest && !g->newest);
    free(ctx);
    merit_destroy(g);
}

static bool linked(const merit_graph *g, uint32_t a, uint32_t b) {
    for (unsigned i = 0; i < g->nodes[a].degree; ++i)
        if (g->nodes[a].edges[i].to == merit_handle(g, b)) return true;
    return false;
}

static void test_prune(void) {
    merit_graph *g = merit_create(4, DIM, 0, NULL);
    merit_ctx *ctx = merit_workspace(g);
    CHECK(ctx);
    /* The external point at 9 occludes 12 -> 6 in an ambient prune. */
    uint8_t row[DIM] = {0}, x[] = {0, 6, 12, 9};
    for (unsigned i = 0; i < 4; ++i) {
        row[0] = x[i];
        CHECK(merit_insert(g, ctx, i, i, row, NULL));
    }
    uint32_t pool[] = {3, 1, 1}, out[MERIT_DEGREE];
    CHECK(merit_prune(g, 0, pool, 3, out) == 1 && out[0] == 1);
    merit_merge(g, 2, pool, 1, 0);
    CHECK(linked(g, 2, 3) && !linked(g, 2, 1));
    uint32_t scope[] = {0, 2, 1};
    merit_repair(g, scope, 3);
    CHECK(linked(g, 2, 1) && linked(g, 1, 0));
    free(ctx);
    merit_destroy(g);
}

static void check_links(merit_graph *g, unsigned expected) {
    merit_id last = 0;
    unsigned count = 0, forward = 0, reverse = 0;
    for (merit_id id = g->oldest; id; id = g->nodes[(uint32_t)id].newer) {
        CHECK(merit_valid(g, id) && ++count <= expected);
        const merit_node *v = &g->nodes[(uint32_t)id];
        CHECK(v->older == last && v->degree <= MERIT_LINKS);
        last = id;
        forward += v->degree;
        for (unsigned j = 0; j < v->degree; ++j) {
            CHECK(merit_valid(g, v->edges[j].to) && v->edges[j].to != id);
            for (unsigned k = 0; k < j; ++k) CHECK(v->edges[j].to != v->edges[k].to);
        }
        uint32_t prev = UINT32_MAX;
        for (uint32_t j = v->incoming; j != UINT32_MAX; j = merit_at(g, j)->next) {
            CHECK(++reverse <= expected * MERIT_LINKS && j / MERIT_LINKS < g->capacity);
            CHECK(g->nodes[j / MERIT_LINKS].live);
            CHECK(j % MERIT_LINKS < g->nodes[j / MERIT_LINKS].degree);
            CHECK(merit_at(g, j)->to == id && merit_at(g, j)->prev == prev);
            prev = j;
        }
    }
    CHECK(count == expected && last == g->newest && reverse == forward);
}

static atomic_uint ready;

static void *reader(void *graph) {
    const merit_graph *g = graph;
    merit_ctx *a = merit_workspace(g), *b = merit_workspace(g);
    CHECK(a && b);
    atomic_fetch_add(&ready, 1);
    while (atomic_load(&ready) < READERS) {}
    uint32_t exits = 0;
    for (unsigned i = 0; i < g->capacity; ++i) {
        const uint8_t *q = merit_row(g, i);
        CHECK(merit_search(g, a, q, 16, true) == 16);
        CHECK(merit_search(g, b, q, 16, false) == 16);
        CHECK(!b->exits && a->visited == b->visited);
        exits += a->exits;
        for (unsigned j = 0; j < 16; ++j) {
            merit_hit h = a->beam[j];
            CHECK(merit_valid(g, h.id) && h.id == b->beam[j].id);
            CHECK(h.d2 == b->beam[j].d2 && h.d2 == merit_metric(g, i, (uint32_t)h.id));
            uint64_t token = g->nodes[(uint32_t)h.id].token;
            CHECK(token >= SLOTS / 2);
            const uint8_t *payload = merit_payload(g, h.id);
            CHECK(payload && payload[0] == token && payload[PAYLOAD - 1] == token);
            CHECK(!j || a->beam[j - 1].d2 <= h.d2);
        }
    }
    CHECK(exits > 0);
    free(a);
    free(b);
    return NULL;
}

static void test_eviction(void) {
    uint8_t rows[3 * SLOTS / 2][DIM];
    uint32_t state = 19;
    for (size_t i = 0; i < sizeof rows; ++i) {
        state = 1664525u * state + 1013904223u;
        ((uint8_t *)rows)[i] = (uint8_t)(state >> 24);
    }
    uint8_t payload[3 * SLOTS / 2][PAYLOAD], storage[SLOTS * PAYLOAD];
    for (unsigned i = 0; i < 3 * SLOTS / 2; ++i) memset(payload[i], (int)i, PAYLOAD);
    merit_graph *g = merit_create(SLOTS, DIM, PAYLOAD, storage);
    merit_ctx *ctx = merit_workspace(g);
    merit_id ids[SLOTS];
    CHECK(ctx && !merit_search(g, ctx, rows[0], 1, true));
    CHECK(!merit_insert(g, ctx, 0, 0, rows[0], NULL));
    for (unsigned i = 0; i < SLOTS; ++i) {
        ids[i] = merit_insert(g, ctx, i, i, rows[i], payload[i]);
        CHECK(ids[i]);
    }
    check_links(g, SLOTS);
    for (unsigned i = 0; i < SLOTS / 2; ++i) {
        CHECK(merit_delete(g, ids[i]));
        check_links(g, SLOTS - i - 1);
    }
    /* Full beam traverses every survivor, allowing an exact reference. */
    CHECK(merit_search(g, ctx, rows[0], MERIT_BEAM, true) == SLOTS / 2);
    CHECK(ctx->visited == SLOTS / 2);
    for (unsigned i = 0; i < SLOTS / 2; ++i) {
        merit_id id = merit_insert(g, ctx, i, SLOTS + i, rows[SLOTS + i], payload[SLOTS + i]);
        CHECK(id && !merit_valid(g, ids[i]) && !merit_payload(g, ids[i]) && !merit_delete(g, ids[i]));
        check_links(g, SLOTS / 2 + i + 1);
    }
    pthread_t threads[READERS];
    for (unsigned i = 0; i < READERS; ++i)
        CHECK(!pthread_create(&threads[i], NULL, reader, g));
    for (unsigned i = 0; i < READERS; ++i) CHECK(!pthread_join(threads[i], NULL));
    for (unsigned i = 0; i < SLOTS; ++i) {
        CHECK(merit_delete(g, merit_handle(g, (i * 17) % SLOTS)));
        check_links(g, SLOTS - i - 1);
    }
    free(ctx);
    merit_destroy(g);
}

static void test_bridge(void) {
    enum { CAP = 32, KEYS = 3 * CAP / 2, NQ = 4, TOP = 16 };
    uint8_t keys[KEYS * DIM], payload[KEYS * PAYLOAD], storage[CAP * PAYLOAD];
    for (unsigned i = 0; i < KEYS; ++i) {
        memset(keys + i * DIM, (int)i, DIM);
        for (unsigned j = 0; j < PAYLOAD; ++j) payload[i * PAYLOAD + j] = (uint8_t)(i + j);
    }
    uint32_t ids[NQ * TOP];
    int32_t d2[NQ * TOP];
    uint64_t ns[NQ], stats[4];
    CHECK(!mv_route(CAP, DIM, NQ, TOP, keys, keys, ids, d2, ns, stats, PAYLOAD, payload, storage));
    CHECK(stats[0] == CAP / 2 && stats[1] == CAP / 2 && stats[2] == CAP * NQ);
    for (unsigned i = CAP / 2; i < KEYS; ++i)
        CHECK(!memcmp(storage + (i % CAP) * PAYLOAD, payload + i * PAYLOAD, PAYLOAD));
    for (int i = 0; i < NQ; ++i) {
        for (int j = 0; j < TOP; ++j) {
            int delta = CAP / 2 + j - i;
            CHECK(ids[i * TOP + j] == (unsigned)(CAP / 2 + j));
            CHECK(d2[i * TOP + j] == DIM * delta * delta);
        }
    }
}

/* Consume only the fixed-size live trace on stdin. All eight readers
 * compare every candidate to the separately timed native search. */
enum { CAPACITY = 2048, STREAM = 3072, WIDTH = 224, QUERIES = 128 };
static uint8_t probes[QUERIES][WIDTH], packed[STREAM][WIDTH];
static uint32_t found[QUERIES][MERIT_BEAM];

static void *replay(void *arg) {
    const merit_graph *g = arg;
    merit_ctx *ctx = merit_workspace(g);
    CHECK(ctx);
    atomic_fetch_add(&ready, 1);
    while (atomic_load(&ready) < READERS) {}
    for (unsigned i = 0; i < QUERIES; ++i) {
        CHECK(merit_search(g, ctx, probes[i], MERIT_BEAM, true) == MERIT_BEAM);
        for (unsigned j = 0; j < MERIT_BEAM; ++j) {
            merit_id id = ctx->beam[j].id;
            CHECK(merit_valid(g, id));
            uint64_t token = g->nodes[(uint32_t)id].token;
            CHECK(token == found[i][j] && token >= CAPACITY/2 && token < STREAM);
            CHECK(!memcmp(merit_payload(g, id), packed[token], WIDTH));
        }
    }
    free(ctx);
    return NULL;
}

static void trace(void) {
    static uint8_t codes[STREAM][WIDTH], slots[CAPACITY*WIDTH];
    CHECK(fread(codes, sizeof codes, 1, stdin) == 1);
    CHECK(fread(packed, sizeof packed, 1, stdin) == 1);
    CHECK(fread(probes, sizeof probes, 1, stdin) == 1);
    CHECK(fread(found, sizeof found, 1, stdin) == 1);
    CHECK(getchar() == EOF && !ferror(stdin));
    merit_graph *g = merit_create(CAPACITY, WIDTH, WIDTH, slots);
    merit_ctx *ctx = merit_workspace(g);
    CHECK(ctx);
    for (unsigned t = 0; t < STREAM; ++t) {
        if (t >= CAPACITY) CHECK(merit_delete(g, g->oldest));
        CHECK(merit_insert(g, ctx, t % CAPACITY, t, codes[t], packed[t]));
    }
    check_links(g, CAPACITY);
    pthread_t threads[READERS];
    for (unsigned i = 0; i < READERS; ++i)
        CHECK(!pthread_create(&threads[i], NULL, replay, g));
    for (unsigned i = 0; i < READERS; ++i) CHECK(!pthread_join(threads[i], NULL));
    free(ctx);
    merit_destroy(g);
    puts("Eight readers matched all live candidate IDs and packed rows.");
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--stream")) {
        trace();
        return 0;
    }
    CHECK(argc == 1);
    test_metric();
    test_guard();
    test_prune();
    test_eviction();
    test_bridge();
    puts("MERIT-SQ8 passed. 50% slot reuse, 8 quiescent readers.");
    return 0;
}
