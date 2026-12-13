// SPDX-License-Identifier: Apache-2.0
#include "bench.h"

static void require(int valid) {
    if (!valid) {
        fputs("sampling invariant failed\n", stderr);
        exit(EXIT_FAILURE);
    }
}

/* P and Q share a denominator. Coin k/n is independent of that scale. */
static int accept(uint32_t p, uint32_t q, uint32_t k, uint32_t n, int strict) {
    if (!p || !q || !n || (strict ? k >= n : !k || k > n)) return 0;
    uint64_t left = (uint64_t)k * q, right = (uint64_t)n * p;
    return strict ? left < right : left <= right;
}

/* The rounding controls only need normal binades with known spacing. */
static uint32_t nearest_even(uint64_t num, uint32_t den) {
    uint32_t whole = (uint32_t)(num / den);
    uint64_t twice = 2 * (num % den);
    return whole + (twice > den || (twice == den && whole % 2));
}

static uint32_t positive_part(uint32_t p, uint32_t q) {
    return p > q ? p - q : 0;
}

static void boundaries(const char *name, uint32_t scale) {
    uint32_t h = 64 * scale, n = 2 * h;
    int forced = 0, lost = 0, up = 0, down = 0, mismatches = 0;
    uint64_t digest = 0;
    for (uint32_t d = 1; d <= 64; ++d) {
        uint32_t cap = nearest_even((uint64_t)(h - d) * scale, h);
        uint32_t p0 = 64 * nearest_even(h - d, 64);
        uint32_t p1 = 64 * nearest_even(h / 2 + d, 64);
        require(p0 == 64 * cap && p0 + p1 == h + h / 2);
        require(positive_part(h / 2 + d, h / 2) == d);
        forced += cap == scale;
        lost += positive_part(p1, h / 2) == 0;
        for (uint32_t e = 1; e <= 128; ++e) {
            int exact = accept(h - d, h, n - e, n, 0);
            int approx = accept(cap, scale, n - e, n, 0);
            mismatches += exact != (e >= 2 * d);
            up += approx && !exact;
            down += exact && !approx;
            digest = digest * 257 + 2 * exact + approx;
        }
    }
    printf("sampling %s wide=64 forced=%d lost_z=%d draws=8192"
           " false_accept=%d false_reject=%d digest=%" PRIu64 "\n",
           name, forced, lost, up, down, digest);

    int over = 0, under = 0, equal = 0;
    digest = 0;
    for (uint32_t b = 2; b <= 64; ++b) {
        for (uint32_t a = (b + 1) / 2; a < b; ++a) {
            uint32_t u = nearest_even(a * scale, b);
            require(u < scale);
            int inclusive = accept(a, b, u, scale, 0);
            int strict = accept(a, b, u, scale, 1);
            // In these binades the rounded significand is the coin numerator.
            uint32_t floor_cap = a * scale / b;
            mismatches += inclusive != (u <= floor_cap);
            mismatches += strict != (u < floor_cap || (u == floor_cap && a*scale % b));
            digest = digest * 257 + 2 * inclusive + strict;
            over += !inclusive;
            under += strict;
            equal += inclusive && !strict;
        }
    }
    require(!mismatches);
    printf("sampling %s native=1024 forced=0 inclusive_false_accept=%d"
           " strict_false_reject=%d ties=%d digest=%" PRIu64 "\n",
           name, over, under, equal, digest);
    printf("sampling %s boundary_checks=10240 guard_errors=%d\n", name, mismatches);

    /* In units of 1/h, spacing doubles at 1. */
    uint32_t exact = h / 2, rounded = exact;
    for (int i = 0; i < 5; ++i) {
        exact += 33;
        rounded = 64 * nearest_even(rounded + 33, 64);
    }
    exact += h / 2 - 192;
    rounded = 128 * nearest_even(rounded + h / 2 - 192, 128);
    require(exact < h && rounded == h + 128);
    printf("sampling %s mask_scale=%u/%u rounded_scale=-1/%u\n",
           name, h - exact, h, h / (rounded - h));
}

enum { V = 4 };
static const int16_t target[V] = {0, 100, 500, 32168};
static const int16_t proposal[V] = {73, 3000, 0, 29695};

typedef struct {
    uint32_t end[V], keep[V], z;
    int other[V];
} Residual;

/* Four equal columns, each holding Z tickets. Refill each short column
   from a long one and retain the original CDF as a second sampler. */
static Residual build(const int16_t p[V], const int16_t q[V]) {
    Residual r = {0};
    uint32_t scaled[V], np = 0, nq = 0;
    for (int i = 0; i < V; ++i) {
        require(p[i] >= 0 && q[i] >= 0);
        np += p[i];
        nq += q[i];
        uint32_t w = positive_part(p[i], q[i]);
        scaled[i] = V * w;
        r.z += w;
        r.end[i] = r.z;
    }
    require(np && np == nq);
    for (int i = 0; i < V; ++i) {
        r.other[i] = i;
        r.keep[i] = r.z;
    }
    for (;;) {
        int lo = -1, hi = -1;
        for (int i = 0; i < V; ++i) {
            if (scaled[i] < r.z) lo = i;
            if (scaled[i] > r.z) hi = i;
        }
        if (lo < 0) return r;
        require(hi >= 0);
        r.keep[lo] = scaled[lo];
        r.other[lo] = hi;
        scaled[hi] -= r.z - scaled[lo];
        scaled[lo] = r.z;
    }
}

static int prefix(const Residual *r, uint32_t ticket) {
    if (ticket)
        for (int i = 0; i < V; ++i)
            if (ticket <= r->end[i]) return i;
    return -1;
}

static int alias(const Residual *r, int col, uint32_t ticket) {
    if (!ticket || ticket > r->z || col < 0 || col >= V) return -1;
    return ticket <= r->keep[col] ? col : r->other[col];
}

static void finite_law(const char *name, const int16_t p[V], const int16_t q[V]) {
    Residual r = build(p, q);
    int counts[V] = {0}, via_alias[V] = {0}, total = 0, accepted = 0;
    require(prefix(&r, 0) == -1 && prefix(&r, r.z + 1) == -1);
    require(alias(&r, 0, 0) == -1 && alias(&r, 0, r.z + 1) == -1);
    for (uint32_t k = 1; k <= r.z; ++k) {
        int x = prefix(&r, k);
        require(x >= 0 && x < V);
        ++counts[x];
        for (int col = 0; col < V; ++col) {
            x = alias(&r, col, k);
            require(x >= 0 && x < V);
            ++via_alias[x];
        }
    }
    for (int i = 0; i < V; ++i) {
        int hits = 0;
        total += q[i];
        for (int k = 1; k <= q[i]; ++k) {
            int keep = accept(p[i], q[i], k, q[i], 0);
            require(keep == accept(p[i], q[i], k - 1, q[i], 1));
            require(keep == (k <= p[i]));
            hits += keep;
        }
        require(via_alias[i] == V * counts[i] && hits + counts[i] == p[i]);
        accepted += hits;
    }
    printf("sampling %s tickets=%d accepted=%d z=%u residual=%d,%d,%d,%d"
           " alias_tickets=%u\n", name, total, accepted, r.z,
           counts[0], counts[1], counts[2], counts[3], V * r.z);
}

static int benchmark(void) {
    Residual r = build(target, proposal);
    int tickets = 0;
    for (int i = 0; i < V; ++i) tickets += proposal[i];
    require(tickets == 32768 && r.z > 0);
    /* Keep both cross-products live even when the compiler sees the table. */
    const volatile int16_t *p = target, *q = proposal;
    uint64_t checksum = 0;
    uint32_t outputs[V] = {0}, rejected = 0;
    const uint32_t epochs = 256, count = epochs * 32768;
    clock_t start = clock();
    for (uint32_t i = 0; i < count; ++i) {
        /* Odd stride visits every ticket once per epoch. */
        int k = 1 + ((i * 40503u) & 32767u);
        int x = 0;
        while (k > proposal[x]) k -= proposal[x++];
        uint32_t unit = 1 + (i >> 8);
        if (!accept(p[x], q[x], k * unit, proposal[x] * unit, 0)) {
            x = alias(&r, rejected / r.z % V, 1 + rejected % r.z);
            require(x >= 0 && x < V);
            ++rejected;
        }
        ++outputs[x];
        checksum = checksum * 257 + x;
    }
    for (int i = 0; i < V; ++i) require(outputs[i] == epochs * target[i]);
    return report_rate("sampling", start, count, checksum);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--bench") == 0) return benchmark();
    if (argc != 1) return EXIT_FAILURE;
    require(!accept(0, 1, 0, 1, 1) && !accept(1, 0, 1, 1, 0));
    require(!accept(1, 1, 0, 1, 0) && !accept(1, 1, 1, 1, 1));
    boundaries("float32", 1u << 24);
    boundaries("bfloat16", 1u << 8);
    finite_law("q15", target, proposal);

    const int16_t logits[V] = {-3, -1, -3, -2};
    int16_t weights[V], base[V], marked[V];
    int mass = 0;
    for (int i = 0; i < V; ++i) {
        weights[i] = 1 << (3 + logits[i]);
        if (i % 2 == 0) mass += weights[i];
    }
    for (int i = 0; i < V; ++i) {
        base[i] = 8 * weights[i];
        marked[i] = weights[i] * (8 * (1 + (i % 2 == 0)) - mass);
    }
    finite_law("marked", marked, base);
    finite_law("identity", marked, marked);
    return EXIT_SUCCESS;
}
