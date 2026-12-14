// SPDX-License-Identifier: Apache-2.0
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void require(bool ok, const char *reason) {
    if (!ok) {
        fprintf(stderr, "failed %s\n", reason);
        exit(EXIT_FAILURE);
    }
}

_Static_assert(INT_MAX >= 2147483647, "32-bit int required");
#include "depth.h"
#include "doorbell.h"
#include "tiles.h"

static int64_t now_ns(void) {
    struct timespec t;
    require(timespec_get(&t, TIME_UTC) == TIME_UTC, "clock");
    return (int64_t)t.tv_sec * INT64_C(1000000000) + t.tv_nsec;
}

// Count a whole issue/publish/drain, a whole warp, one head and one blend.
// Vary the data, validate the results and retain the output checksum.
static void benchmark(void) {
    enum { rounds = 4000000 };
    Cache c = {.passes = 4, .layers = 4, .capacity = 4};
    unsigned ref[32] = {0};
    uint32_t digest = 0, r = 43;
    int64_t start = now_ns();
    for (unsigned i = 0; i < rounds; ++i) {
        r = r * UINT32_C(1664525) + UINT32_C(1013904223);
        unsigned k = r >> 27;
        Owner key = {k / 16, k / 4 % 4, k % 4};
        Ticket t = reserve(&c, key);
        require(complete(&c, t, DB_WAIT) == 0 && complete(&c, t, DB_READY) == (int)ref[k],
                "timed cache read");
        ref[k] = i + 1;

        unsigned stride = 36 + 4 * ((r >> 8) & 1);
        require(tile_check(stride, 64, i, r & 32, r & 31, TILE_OK, &digest), "timed warp");
        unsigned hk = 15 + (k & 1), vh = (r >> 12) % (2 * hk);
        unsigned qh = vh < hk ? vh : vh - hk;
        unsigned flip = (r >> 10) & 1;
        require(tile_head(hk, 2 * hk, vh, qh ^ flip) == !flip, "timed head");

        int bank[] = {(int)k, -(int)vh, (int)(r & 255), (int)(r >> 24)};
        int64_t value;
        require(depth_mix((int)qh, bank, depth_weights[i % 3], 4, (int)(k & 7), 8, &value),
                "timed blend");
        digest ^= (uint32_t)value;
    }
    int64_t elapsed = now_ns() - start;
    require(elapsed > 0, "elapsed time");
    printf("%u %" PRId64 " %" PRIu32 "\n", 4u * rounds, elapsed, digest);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--bench") == 0) {
        benchmark();
    } else {
        require(argc == 1, "arguments");
        printf("{\"depth\":");
        depth_report();
        printf(",\"doorbell\":");
        doorbell_report();
        printf(",\"tiles\":");
        tiles_report();
        puts("}");
    }
    return 0;
}
