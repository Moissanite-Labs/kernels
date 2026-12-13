#ifndef TILES_H
#define TILES_H

#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>

_Static_assert(UINT_MAX >= UINT32_MAX, "tile addresses require 32-bit unsigned");

enum tile_fault {
    TILE_OK, TILE_PLAIN, TILE_LOW_BIT, TILE_ROTATE, TILE_ADD, TILE_PLANE_ZERO,
    TILE_SHORT_PLANE, TILE_BLOCK_WRAP, TILE_ROW_WRAP, TILE_PADDING, TILE_NO_SKEW,
    TILE_REVERSE, TILE_OVERRUN, TILE_CONTIGUOUS, TILE_MASK, TILE_ROUND,
    TILE_BROADCAST, TILE_NO_WRAP, TILE_GROUP_ROTATION, TILE_DIVISOR
};

static unsigned tile_word(unsigned stride, unsigned rows, unsigned stage, unsigned row,
                          unsigned col, unsigned lane, enum tile_fault fault) {
    unsigned plane = stage & 1, span = rows * stride, off = (row + lane) * stride;
    unsigned block = col & ~31u, mask = col & 31, bank = lane ^ mask;
    switch (fault) {
        case TILE_PLAIN: return plane * span + off + col;
        case TILE_LOW_BIT: bank = (lane & 30) ^ mask; break;
        case TILE_ROTATE: bank = lane ^ (((mask << 1) | (mask >> 4)) & 31); break;
        case TILE_ADD: bank = (lane + mask) & 31; break;
        case TILE_PLANE_ZERO: plane = 0; break;
        case TILE_SHORT_PLANE: --span; break;
        case TILE_BLOCK_WRAP: block = 0; break;
        case TILE_ROW_WRAP: off = lane * stride; break;
        case TILE_PADDING: off = (row + lane) * (stride & ~31u); break;
        default: break;
    }
    unsigned skew = off & 31;
    if (fault == TILE_NO_SKEW) skew = 0;
    if (fault == TILE_REVERSE) skew = 32 - skew;
    return plane * span + off + block + ((bank + 32 - skew) & 31)
         + (fault == TILE_OVERRUN && lane == 31);
}

/* The row block must be inside its own plane. Its 32 words contain exactly
   one match for the requested bank, so this also checks the logical column. */
static bool tile_check(unsigned stride, unsigned rows, unsigned stage, unsigned row,
                       unsigned col, enum tile_fault fault, uint32_t *digest) {
    if (rows > 1024 || stride > 1024 || rows % 32 || row % 32 ||
        row >= rows || col >= (stride & ~31u)) return false;
    unsigned base = (stage & 1) * rows * stride;
    uint32_t seen = 0;
    for (unsigned lane = 0; lane < 32; ++lane) {
        unsigned word = tile_word(stride, rows, stage, row, col, lane, fault);
        unsigned first = base + (row + lane) * stride + (col & ~31u);
        unsigned bank = word & 31;
        if (word < first || word >= first + 32 || (bank ^ lane) != (col & 31))
            return false;
        seen |= UINT32_C(1) << bank;
        if (digest) *digest = *digest * UINT32_C(257) + word;
    }
    return seen == UINT32_MAX;
}

static bool tile_warp(unsigned stride, unsigned rows, unsigned stage, unsigned row,
                      unsigned col) {
    return tile_check(stride, rows, stage, row, col, TILE_OK, NULL);
}

static unsigned tile_conflict(unsigned stride, enum tile_fault fault) {
    unsigned banks[32] = {0}, worst = 0;
    for (unsigned lane = 0; lane < 32; ++lane) {
        /* These witnesses all access different rows, hence different words. */
        unsigned bank = tile_word(stride, 32, 0, 0, 0, lane, fault) & 31;
        if (++banks[bank] > worst) worst = banks[bank];
    }
    return worst;
}

enum tile_op { TILE_START, TILE_PUBLISH, TILE_ACQUIRE, TILE_DRAIN };
struct tile_event { enum tile_op op; unsigned stage; };
struct tile_change {
    const char *name;
    struct tile_event before, after;
    unsigned plane;
};

static bool tile_stages(const struct tile_change *change) {
    struct tile_event plan[4 * 33];
    unsigned n = 0;
    for (unsigned s = 0; s < 33; ++s) {
        plan[n++] = (struct tile_event){TILE_START, s};
        if (s && !(s & 1)) plan[n++] = (struct tile_event){TILE_DRAIN, s - 1};
        plan[n++] = (struct tile_event){TILE_PUBLISH, s};
        if (s & 1) plan[n++] = (struct tile_event){TILE_DRAIN, s - 1};
        plan[n++] = (struct tile_event){TILE_ACQUIRE, s};
    }
    plan[n++] = (struct tile_event){TILE_DRAIN, 32};
    /* Each plane advances from drain(s) to start(s+2). */
    unsigned expected[2] = {0, 4};
    for (unsigned i = 0; i < n; ++i) {
        struct tile_event e = plan[i];
        unsigned p = e.stage & 1;
        if (change && e.op == change->before.op && e.stage == change->before.stage) {
            e = change->after;
            p = change->plane;
        }
        if (expected[p] != 4 * e.stage + e.op) return false;
        expected[p] += e.op == TILE_DRAIN ? 5 : 1;
    }
    return expected[0] == 4 * 34 && expected[1] == 4 * 33;
}

static bool tile_head(unsigned hk, unsigned hv, unsigned vh, unsigned qh) {
    return hk && hv % hk == 0 && vh < hv && qh == vh % hk;
}

/* Visit the inverse image of every query. All hv/hk group numbers must
   round-trip, which checks both the bijection and each query's load. */
static bool tile_dispatch(unsigned hk, unsigned hv, enum tile_fault fault) {
    if (!hk || !hv || hv % hk || (fault == TILE_DIVISOR && hk == 1)) return false;
    for (unsigned q = 0; q < hk; ++q)
        for (unsigned g = 0; g < hv / hk; ++g) {
            unsigned vh = g * hk + q;
            unsigned group = vh / hk, qh = vh - group * hk;
            switch (fault) {
                case TILE_CONTIGUOUS: qh = vh / (hv / hk); break;
                case TILE_MASK: qh = vh & (hk - 1); break;
                case TILE_ROUND: group = (vh + hk / 2) / hk; break;
                case TILE_BROADCAST: group = 0; break;
                case TILE_NO_WRAP: qh = vh; break;
                case TILE_GROUP_ROTATION: qh = (qh + group) % hk; break;
                case TILE_DIVISOR: qh = vh % (hk - 1); break;
                default: break;
            }
            if (!tile_head(hk, hv, vh, qh) || group != g || qh != q) return false;
        }
    return true;
}

static void tiles_report(void) {
    const unsigned strides[] = {32, 36, 40, 64, 68, 72};
    unsigned warps = 0, dispatches = 0, lanes = 0, rejected = 0;
    uint32_t digest = 0;
    for (unsigned rows = 32; rows <= 64; rows += 32) {
        for (unsigned i = 0; i < sizeof strides / sizeof *strides; ++i) {
            unsigned stride = strides[i];
            for (unsigned s = 0; s < 2; ++s)
                for (unsigned r = 0; r < rows; r += 32)
                    for (unsigned c = 0; c < stride / 32 * 32; ++c) {
                        require(tile_check(stride, rows, s, r, c, TILE_OK, &digest), "warp");
                        ++warps;
                    }
        }
    }
    unsigned four = tile_conflict(36, TILE_PLAIN), eight = tile_conflict(40, TILE_PLAIN);
    unsigned two = tile_conflict(36, TILE_LOW_BIT);
    require(four == 4 && eight == 8 && two == 2, "bank witnesses");
    require(!tile_warp(36, 32, 0, 0, 32) && !tile_warp(40, 31, 1, 0, 1) &&
            !tile_warp(64, 32, 1, 32, 0), "padding or partial warp accepted");

    for (unsigned hk = 1; hk <= 32; ++hk)
        for (unsigned ratio = 1; ratio <= 8; ++ratio) {
            require(tile_dispatch(hk, hk * ratio, TILE_OK), "modulo dispatch");
            ++dispatches;
            lanes += hk * ratio;
        }
    require(!tile_head(0, 32, 0, 0) && !tile_head(16, 31, 0, 0) &&
            !tile_head(16, 32, 32, 0), "invalid dispatch accepted");
    for (unsigned i = 0; i < 32; ++i) {
        bool correct = tile_head(16, 32, i, i / 2);
        require(correct == (i == 0 || i == 31), "contiguous lane");
        rejected += !correct;
    }

    unsigned controls = 0, killed = 0;
    for (enum tile_fault f = TILE_PLAIN; f <= TILE_OVERRUN; ++f) {
        unsigned stride = f == TILE_OVERRUN ? 64 : 68;
        unsigned stage = f == TILE_OVERRUN ? 0 : 1;
        unsigned col = f == TILE_OVERRUN ? 32 : 45;
        controls += tile_warp(stride, 64, stage, 32, col);
        killed += !tile_check(stride, 64, stage, 32, col, f, NULL);
    }
    require(tile_word(64, 64, 0, 32, 32, 31, TILE_OVERRUN) == 4096, "overrun witness");
    const struct tile_change changes[] = {
        {"same plane", {TILE_START, 1}, {TILE_START, 1}, 0},
        {"stale publication", {TILE_PUBLISH, 2}, {TILE_PUBLISH, 0}, 0},
        {"early read", {TILE_PUBLISH, 3}, {TILE_ACQUIRE, 3}, 1},
        {"reuse before drain", {TILE_DRAIN, 1}, {TILE_START, 3}, 1},
        {"skip acquire", {TILE_ACQUIRE, 3}, {TILE_DRAIN, 3}, 1},
        {"epoch wrap", {TILE_START, 4}, {TILE_START, 0}, 0},
        {"double drain", {TILE_START, 5}, {TILE_DRAIN, 3}, 1}
    };
    unsigned events = sizeof changes / sizeof *changes;
    for (unsigned i = 0; i < events; ++i) {
        controls += tile_stages(NULL);
        bool hit = !tile_stages(&changes[i]);
        require(hit, changes[i].name);
        killed += hit;
    }
    for (enum tile_fault f = TILE_CONTIGUOUS; f <= TILE_DIVISOR; ++f) {
        unsigned hk = f == TILE_MASK ? 15 : 16;
        controls += tile_dispatch(hk, 2 * hk, TILE_OK);
        killed += !tile_dispatch(hk, 2 * hk, f);
    }
    unsigned mutants = TILE_DIVISOR + events;
    require(controls == mutants && killed == mutants, "tile controls or mutants");
    printf("{\"controls\":%u,\"dispatches\":%u,\"head_lanes\":%u,\"killed\":%u,"
           "\"mispaired\":%u,\"mutants\":%u,\"plain36\":%u,\"plain40\":%u,"
           "\"stages\":33,\"typo\":%u,\"warps\":%u,\"word_digest\":%" PRIu32 "}",
           controls, dispatches, lanes, killed, rejected, mutants, four, eight, two,
           warps, digest);
}

#endif
