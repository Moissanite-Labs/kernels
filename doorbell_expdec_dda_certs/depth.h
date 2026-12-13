#ifndef DEPTH_H
#define DEPTH_H

#include <float.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

/* Output denominator scale^2. The remaining mass bounds every partial
   dot by 32767^2, so even the final numerator fits in 45 magnitude bits. */
static bool depth_mix(int current, const int *bank, const int *weights, int n,
                      int alpha, int scale, int64_t *out) {
    if (n < 1 || n > 32 || scale < 1 || scale > 32767 || alpha < 0 || alpha > scale ||
        current < -32767 || current > 32767)
        return false;
    int radius = abs(current), left = scale;
    int64_t dot = 0;
    for (int i = 0; i < n; ++i) {
        if (weights[i] < 0 || weights[i] > left || bank[i] < -32767 || bank[i] > 32767)
            return false;
        left -= weights[i];
        if (abs(bank[i]) > radius) radius = abs(bank[i]);
        dot += (int64_t)weights[i] * bank[i];
    }
    if (left != 0) return false;
    *out = (int64_t)(scale - alpha) * scale * current + alpha * dot;
    int64_t bound = (int64_t)radius * scale * scale;
    return -bound <= *out && *out <= bound;
}

enum { DEPTH_TRIALS = 256, DEPTH_LAYERS = 64, DEPTH_SCALE = 8,
       DEPTH_BASE = 4 * DEPTH_LAYERS, DEPTH_EXTRA = 4 + 3 + 1 + 2 + 1 };

static const int depth_weights[][4] = {{5, 1, 1, 1}, {2, 2, 2, 2}, {1, 1, 1, 5}};

static int depth_draw(uint32_t *state) {
    *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
    return (int)(*state >> 16);
}

/* Absolute trace <= 47 + 1024. Even before the narrower mix checks,
   |x| <= 320 * 1071 + 64 * 4 * 8. For accepted inputs, errors have
   magnitude <= (32767 + 320 * 47) * 64, so 256 squares fit in int64_t. */
static uint64_t depth_errors(bool stale, int64_t sse[4]) {
    uint64_t digest = UINT64_C(14695981039346656037);
    uint32_t state = 43;
    for (int i = 0; i < DEPTH_TRIALS; ++i) {
        int r = depth_draw(&state);
        int cue = (1 - 2 * (r & 1)) * (24 + (r >> 1) % 24);
        int trace = cue;
        for (int j = 0; j < (64 << (i % 5)); ++j) {
            int event = depth_draw(&state) & 15;
            trace += (event == 0) - (event == 1);
        }
        int x = (stale ? 160 : 320) * trace, bank[4];
        for (int l = 0; l < DEPTH_LAYERS; ++l) {
            if (l % 16 == 0) bank[l / 16] = x;
            int noise = depth_draw(&state) % 17 - 8;
            x += (stale ? 1 : -1) * (2 + l % 2) * trace + (2 + l % 3) * noise;
        }
        int64_t pred[4] = {x * DEPTH_SCALE * DEPTH_SCALE};
        for (int p = 0; p < 3; ++p)
            require(depth_mix(x, bank, depth_weights[p], 4, 4, DEPTH_SCALE, &pred[p + 1]),
                    "valid depth readout rejected");
        for (int p = 0; p < 4; ++p) {
            int64_t err = pred[p] - 320 * cue * DEPTH_SCALE * DEPTH_SCALE;
            sse[p] += err * err;
            digest = (digest ^ (uint64_t)pred[p]) * UINT64_C(1099511628211);
        }
    }
    return digest;
}

/* All gate operands here are nonnegative and at most 10^16. */
static bool depth_gate(int64_t base, int64_t trial, int extra, int cost) {
    return base > 0 && 100 * trial <= 98 * base && 20 * extra < cost;
}

typedef struct { int controls, killed, mutants; } DepthAudit;

static void depth_probe(DepthAudit *a, const char *name, bool good, bool bad) {
    a->controls += good;
    a->killed += !bad;
    ++a->mutants;
    require(good && !bad, name);
}

static DepthAudit depth_mutations(void) {
    DepthAudit audit = {0};
    const int edge[32] = {[31] = 32767};
    int64_t result, peak = INT64_C(32767) * 32767 * 32767;
    require(depth_mix(-32767, edge, edge, 32, 0, 32767, &result) && result == -peak &&
            depth_mix(-32767, edge, edge, 32, 32767, 32767, &result) && result == peak,
            "blend endpoint");

    const int x = -11, a = 3, s = DEPTH_SCALE, bank[] = {19, 2, -13, 7};
    const int *w = depth_weights[0];
    const struct {
        const char *name;
        const int *taps, *weights;
        int n, alpha, scale;
    } invalid[] = {
        {"alpha underflow", bank, w, 4, -1, s},
        {"alpha overflow", bank, w, 4, s + 1, s},
        {"mass short", bank, (int[]){4, 1, 1, 1}, 4, a, s},
        {"mass excess", bank, (int[]){6, 1, 1, 1}, 4, a, s},
        {"zero divisor", bank, (int[]){0, 0, 0, 0}, 4, 0, 0},
        {"oversize bank", (int[33]){19, 2, -13, 7}, (int[33]){5, 1, 1, 1}, 33, a, s},
        {"tap overflow", (int[]){32768, 2, -13, 7}, w, 4, a, s},
    };
    int64_t correct = 0, trial = 0;
    bool ok = depth_mix(x, bank, w, 4, a, s, &correct);
    for (size_t i = 0; i < sizeof invalid / sizeof *invalid; ++i)
        depth_probe(&audit, invalid[i].name, ok,
                    depth_mix(x, invalid[i].taps, invalid[i].weights, invalid[i].n,
                              invalid[i].alpha, invalid[i].scale, &trial));

    const int taps[] = {11, 11, -11, 11}, bad[] = {7, 1, -1, 1};
    int raw = 0;
    for (int i = 0; i < 4; ++i) raw += taps[i] * bad[i];
    require(raw > 11 * s, "missing expansion witness");
    int64_t witness;
    depth_probe(&audit, "signed mass", depth_mix(x, taps, w, 4, s, s, &witness),
                depth_mix(x, taps, bad, 4, s, s, &trial));

    int dot = 0, rotated = 0, byte_dot = 0;
    for (int i = 0; i < 4; ++i) {
        dot += bank[i] * w[i];
        rotated += bank[(i + 1) % 4] * w[i];
        byte_dot += (uint8_t)bank[i] * w[i];
    }
    int keep = (s - a) * s * x, full = keep + a * dot, truncated = a / s;
    const struct { const char *name; int numerator; } wrong[] = {
        {"tap rotation", keep + a * rotated},
        {"read current", full + a * (x - bank[3])},
        {"lost tail", full - a * bank[3]},
        {"repeat tap", full + a * (bank[2] - bank[3])},
        {"unsigned byte", keep + a * byte_dot},
        {"lost sign", -keep + a * dot},
        {"round mean", keep + a * (dot / s) * s},
        {"truncate alpha", (1 - truncated) * x * s * s + truncated * s * dot},
        {"omit complement", x * s * s + a * dot},
        {"swap paths", a * s * x + (s - a) * dot},
        {"divide by tap count", keep + a * dot * s / 4},
        {"byte wrap", (uint8_t)full},
    };
    for (size_t i = 0; i < sizeof wrong / sizeof *wrong; ++i) {
        for (size_t j = 0; j < i; ++j)
            require(wrong[i].numerator != wrong[j].numerator, "duplicate arithmetic witness");
        depth_probe(&audit, wrong[i].name, full == correct, wrong[i].numerator == correct);
    }

    _Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
                   "requires binary64");
    const struct { const char *name; int64_t base, trial; int extra; bool expected; } edges[] = {
        {"binary64 tie", INT64_C(10000000000000000), INT64_C(9800000000000001), 4, false},
        {"reject exact lift", 100, 98, 4, true},
        {"include cost cap", 100, 97, 5, false},
        {"truncate error ratio", 1000, 981, 4, false},
    };
    for (size_t i = 0; i < sizeof edges / sizeof *edges; ++i) {
        int64_t b = edges[i].base, t = edges[i].trial;
        int e = edges[i].extra;
        bool mutant;
        switch (i) {
        case 0: mutant = 100.0 * (double)t <= 98.0 * (double)b && e < 5; break;
        case 1: mutant = 100 * t < 98 * b && e < 5; break;
        case 2: mutant = 100 * t <= 98 * b && e <= 5; break;
        default: mutant = 100 * t / b <= 98 && e < 5; break;
        }
        depth_probe(&audit, edges[i].name, depth_gate(b, t, e, 100) == edges[i].expected,
                    mutant == edges[i].expected);
    }
    return audit;
}

static void depth_print_errors(const char *name, bool stale) {
    int64_t err[4] = {0};
    uint64_t digest = depth_errors(stale, err);
    printf("\"%s_base\":%" PRId64 ",\"%s_digest\":%" PRIu64 ","
           "\"%s_early\":%" PRId64 ",\"%s_pass\":%d,"
           "\"%s_shuffle\":%" PRId64 ",\"%s_uniform\":%" PRId64 ",",
           name, err[0], name, digest, name, err[1],
           name, depth_gate(err[0], err[1], DEPTH_EXTRA, DEPTH_BASE),
           name, err[3], name, err[2]);
}

static void depth_report(void) {
    DepthAudit audit = depth_mutations();
    printf("{\"base_ops\":%d,\"controls\":%d,", DEPTH_BASE, audit.controls);
    depth_print_errors("decay", false);
    printf("\"extra_ops\":%d,\"killed\":%d,\"mse_den\":%d,\"mutants\":%d,",
           DEPTH_EXTRA, audit.killed, DEPTH_TRIALS * DEPTH_SCALE * DEPTH_SCALE *
           DEPTH_SCALE * DEPTH_SCALE, audit.mutants);
    depth_print_errors("stale", true);
    printf("\"trials\":%d}", DEPTH_TRIALS);
}

#endif
