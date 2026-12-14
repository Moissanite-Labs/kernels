#ifndef DOORBELL_H
#define DOORBELL_H

// Bounded mirror of the cache. An epoch of zero denotes an empty slot.
enum { DB_IDLE, DB_WAIT, DB_READY };
enum {
    DB_SLOTS = 4, DB_SEQUENCES = 3, DB_PASSES = 8, DB_LAYERS = 12,
    DB_STATES = DB_SEQUENCES * DB_PASSES * DB_LAYERS
};
typedef struct { unsigned seq, pass, layer; } Owner;
typedef struct { Owner key; unsigned epoch, slot; } Ticket;
typedef enum {
    DB_EXACT, DB_SHARED, DB_NO_SEQ, DB_NO_LAYER, DB_PITCH, DB_SEQ_PITCH,
    DB_OR, DB_BYTE, DB_LAYER_MASK, DB_PASS_MASK, DB_SEQ_MASK
} Address;

typedef struct {
    unsigned passes, layers, capacity;
    Address address;
    unsigned hand, epoch;
    Ticket tags[DB_SLOTS];
    unsigned phase[DB_SLOTS], values[DB_SLOTS], backing[DB_STATES];
} Cache;

static unsigned address_of(const Cache *c, Owner key) {
    unsigned s = key.seq, p = key.pass, l = key.layer, t = c->passes, n = c->layers;
    unsigned base = (s * t + p) * n;
    switch (c->address) {
    case DB_SHARED:     return s * n + l;
    case DB_NO_SEQ:     return p * n + l;
    case DB_NO_LAYER:   return base;
    case DB_PITCH:      return (s * t + p) * (n - 1) + l;
    case DB_SEQ_PITCH:  return (s * (t - 1) + p) * n + l;
    case DB_OR:         return base | l;
    case DB_BYTE:       return (base + l) & 255;
    case DB_LAYER_MASK: return base + (l & 7);
    case DB_PASS_MASK:  return (s * t + (p & 3)) * n + l;
    case DB_SEQ_MASK:   return ((s & 1) * t + p) * n + l;
    default:            return base + l;
    }
}

static unsigned spill_key(const Cache *c, Owner key) {
    unsigned address = address_of(c, key);
    require(address < DB_STATES, "spill address");
    return address;
}

static bool same_owner(Owner a, Owner b) {
    return a.seq == b.seq && a.pass == b.pass && a.layer == b.layer;
}

static Ticket reserve(Cache *c, Owner key) {
    require(c->capacity && c->capacity <= DB_SLOTS && c->hand < c->capacity &&
            key.seq < DB_SEQUENCES && key.pass < c->passes && c->passes <= DB_PASSES &&
            key.layer < c->layers && c->layers <= DB_LAYERS, "cache geometry");
    const Ticket blocked = {0};
    unsigned i;
    for (i = 0; i < c->capacity; ++i) {
        if (c->tags[i].epoch && same_owner(c->tags[i].key, key)) {
            if (c->phase[i] != DB_IDLE) return blocked;
            break;
        }
    }
    if (i == c->capacity) {
        unsigned skipped = 0;
        i = c->hand;
        while (c->phase[i] != DB_IDLE) {
            if (++skipped == c->capacity) return blocked;
            i = (i + 1) % c->capacity;
        }
        if (c->tags[i].epoch)
            c->backing[spill_key(c, c->tags[i].key)] = c->values[i];
        c->values[i] = c->backing[spill_key(c, key)];
        c->hand = (i + 1) % c->capacity;
    }
    require(c->epoch < INT_MAX, "epoch wrap");
    c->phase[i] = DB_WAIT;
    c->tags[i] = (Ticket){key, ++c->epoch, i};
    return c->tags[i];
}

// Optional comparator masks are used only for fault injection.
static bool accepts(const Cache *c, Ticket t, unsigned step, const unsigned *mask) {
    if ((step != DB_WAIT && step != DB_READY) || t.slot >= c->capacity) return false;
    Ticket live = c->tags[t.slot];
    if (!live.epoch) return false;
    static const unsigned exact[] = {~0u, ~0u, ~0u, ~0u, ~0u};
    if (!mask) mask = exact;
    unsigned diff[] = {live.key.seq ^ t.key.seq, live.key.pass ^ t.key.pass,
                       live.key.layer ^ t.key.layer, live.epoch ^ t.epoch, c->phase[t.slot] ^ step};
    for (unsigned i = 0; i < 5; ++i)
        if (diff[i] & mask[i]) return false;
    return true;
}

// Zero is a cold read. A rejected event never consumes or writes a value.
static int complete(Cache *c, Ticket t, unsigned step) {
    if (!accepts(c, t, step, NULL)) return -1;
    if (step == DB_WAIT) {
        c->phase[t.slot] = DB_READY;
        return 0;
    }
    unsigned old = c->values[t.slot];
    c->values[t.slot] = t.epoch;
    c->phase[t.slot] = DB_IDLE;
    return (int)old;
}

typedef struct {
    Cache guarded, shared;
    unsigned reference[DB_SEQUENCES][DB_PASSES][DB_LAYERS], reads, errors;
    uint32_t digest;
} Trace;

typedef struct {
    unsigned serial, interleavings, single_pass, reads, long_reads, errors;
    uint32_t digest;
} Counts;

static Trace start_trace(unsigned passes, unsigned layers, unsigned slots) {
    Trace t = {.guarded = {.passes = passes, .layers = layers, .capacity = slots}};
    t.shared = t.guarded;
    t.shared.address = DB_SHARED;
    return t;
}

static Ticket issue(Trace *t, Owner k) {
    Ticket a = reserve(&t->guarded, k), b = reserve(&t->shared, k);
    require(a.epoch && a.slot == b.slot && a.epoch == b.epoch && same_owner(a.key, b.key), "issue");
    return a;
}

static void publish(Trace *t, Ticket ticket) {
    require(complete(&t->guarded, ticket, DB_WAIT) == 0 &&
            complete(&t->shared, ticket, DB_WAIT) == 0, "publish");
}

static unsigned drain(Trace *t, Ticket ticket) {
    Owner k = ticket.key;
    unsigned *ref = &t->reference[k.seq][k.pass][k.layer];
    int clean = complete(&t->guarded, ticket, DB_READY);
    int stale = complete(&t->shared, ticket, DB_READY);
    require(clean >= 0 && (unsigned)clean == *ref && stale >= 0, "drain");
    t->errors += stale != clean;
    t->reads++;
    t->digest = t->digest * 65599u + (unsigned)clean * 257u + (unsigned)stale;
    *ref = ticket.epoch;
    return (unsigned)stale;
}

static unsigned serial(Trace *t, Owner k) {
    Ticket ticket = issue(t, k);
    publish(t, ticket);
    return drain(t, ticket);
}

static void record_trace(const Trace *t, Counts *counts) {
    if (t->guarded.passes == 1) {
        require(!t->errors, "single pass");
        counts->single_pass++;
    }
    counts->reads += t->reads;
    counts->errors += t->errors;
    counts->digest = counts->digest * 33u + t->digest;
}

// Independently enumerate all order-preserving issues and legal completions.
static void schedules(unsigned passes, Counts *counts, const Owner keys[4],
                      unsigned step[4], unsigned order[12], unsigned pos) {
    if (pos == 12) {
        Trace t = start_trace(passes, 2, 2);
        Ticket events[4] = {0};
        unsigned next[4] = {0};
        for (unsigned i = 0; i < pos; ++i) {
            unsigned k = order[i];
            switch (next[k]++) {
            case 0: events[k] = issue(&t, keys[k]); break;
            case 1: publish(&t, events[k]); break;
            case 2: drain(&t, events[k]); break;
            }
        }
        counts->interleavings++;
        record_trace(&t, counts);
        return;
    }
    for (unsigned i = 0; i < 4; ++i) {
        if (step[i] == 3) continue;
        if (step[i] == 0) {
            unsigned busy = 0;
            bool locked = false;
            for (unsigned j = 0; j < i; ++j) {
                if (!step[j]) return;
                if (step[j] < 3) {
                    busy++;
                    locked |= same_owner(keys[i], keys[j]);
                }
            }
            if (busy == 2 || locked) return;
        }
        order[pos] = i;
        step[i]++;
        schedules(passes, counts, keys, step, order, pos + 1);
        step[i]--;
    }
}

static void explore(unsigned passes, Counts *counts) {
    unsigned n = passes == 1 ? 4 : 8;
    for (unsigned code = 0; code < n*n*n*n; ++code) {
        Trace t = start_trace(passes, 2, 2);
        unsigned divisor = n*n*n;
        for (unsigned i = 0; i < 4; ++i, divisor /= n) {
            unsigned a = code / divisor % n;
            Owner k = {a / (n / 2), (a / 2 % 2) * (passes - 1), a % 2};
            serial(&t, k);
            if (i == 1) require(!t.errors, "short trace");
        }
        counts->serial++;
        record_trace(&t, counts);
    }
    Owner keys[] = {{0,0,0}, {0,0,1}, {passes == 1, passes - 1, 0}, {0,0,0}};
    unsigned step[4] = {0}, order[12];
    schedules(passes, counts, keys, step, order, 0);
}

static void churn(unsigned passes, Counts *counts) {
    Trace t = start_trace(passes, 4, 4);
    Ticket previous[4] = {0}, tickets[4], first = {0};
    Cache *c = &t.guarded;
    unsigned batches = passes == 8 ? 16385 : 2049;
    for (unsigned b = 0; b < batches; ++b) {
        unsigned seq = b / passes % 2;
        for (unsigned l = 0; l < 4; ++l)
            tickets[l] = issue(&t, (Owner){seq, b % passes, l});
        if (b == 0) first = tickets[0];
        if (b == 16384) {
            require(first.slot == tickets[0].slot && same_owner(first.key, tickets[0].key) &&
                    first.epoch + 65536 == tickets[0].epoch, "wrap setup");
            require(complete(c, first, DB_WAIT) < 0, "16-bit publish replay");
        }
        require(!reserve(c, (Owner){1 - seq, 0, 0}).epoch, "busy victim");
        require(complete(c, tickets[0], DB_READY) < 0, "early drain");
        if (b) require(complete(c, previous[0], DB_WAIT) < 0, "late publish");
        for (unsigned l = 4; l > 0; --l) publish(&t, tickets[l - 1]);
        if (b == 16384) require(complete(c, first, DB_READY) < 0, "16-bit drain replay");
        if (b) require(complete(c, previous[1], DB_READY) < 0, "late drain");
        for (unsigned l = 0; l < 4; ++l) drain(&t, tickets[(l + b) % 4]);
        require(complete(c, tickets[0], DB_READY) < 0, "double drain");
        memcpy(previous, tickets, sizeof tickets);
    }
    require((t.errors > 0) == (passes > 1), "missing loop failure");
    counts->long_reads += t.reads;
    record_trace(&t, counts);
}

static unsigned spill_mutants(unsigned *controls) {
    unsigned signatures[DB_SEQ_MASK][DB_STATES];
    unsigned killed = 0;
    for (Address fault = DB_SHARED; fault <= DB_SEQ_MASK; ++fault) {
        Cache good = {.passes = DB_PASSES, .layers = DB_LAYERS, .capacity = 1}, bad = good;
        bad.address = fault;
        bool detected = false;
        for (unsigned i = 0; i < DB_STATES; ++i) {
            Owner k = {i / DB_LAYERS / DB_PASSES, i / DB_LAYERS % DB_PASSES, i % DB_LAYERS};
            Ticket a = reserve(&good, k), b = reserve(&bad, k);
            require(complete(&good, a, DB_WAIT) == 0 && complete(&bad, b, DB_WAIT) == 0,
                    "spill publish");
            int v = complete(&bad, b, DB_READY);
            require(complete(&good, a, DB_READY) == 0 && v >= 0, "cold read");
            signatures[killed][i] = (unsigned)v;
            detected |= v != 0;
        }
        ++*controls;
        require(detected, "undetected address fault");
        for (unsigned j = 0; j < killed; ++j)
            require(memcmp(signatures[killed], signatures[j], sizeof signatures[0]) != 0,
                    "duplicate address fault");
        ++killed;
    }
    return killed;
}

static unsigned comparator_mutants(unsigned *controls) {
    const unsigned current[] = {2, 6, 10, 65538, DB_READY};
    const unsigned probes[][2] = {
        {0,0}, {0,1}, {0,3}, {1,2}, {1,5}, {1,7}, {2,2}, {2,9}, {2,11},
        {3,2}, {3,65282}, {3,65537}, {3,65539}, {4,DB_WAIT}
    };
    const unsigned faults[][2] = {
        {0,0}, {1,0}, {2,0}, {3,0}, {4,0},           // omitted fields
        {0,1}, {1,3}, {2,7}, {3,255},                // narrow fields
        {0,~1u}, {1,~1u}, {2,~1u}, {3,~1u}, {3,65535}
    };
    unsigned signatures[sizeof faults / sizeof *faults];
    unsigned killed = 0;
    for (unsigned f = 0; f < sizeof faults / sizeof *faults; ++f) {
        unsigned mask[] = {~0u, ~0u, ~0u, ~0u, ~0u};
        mask[faults[f][0]] = faults[f][1];
        Cache c = {.passes = 8, .layers = 12, .capacity = 1, .epoch = current[3]-1};
        Ticket t = reserve(&c, (Owner){current[0], current[1], current[2]});
        require(complete(&c, t, DB_WAIT) == 0, "control publish");
        unsigned signature = 0;
        for (unsigned i = 0; i < sizeof probes / sizeof *probes; ++i) {
            unsigned v[5];
            memcpy(v, current, sizeof v);
            v[probes[i][0]] = probes[i][1];
            Ticket probe = {{v[0], v[1], v[2]}, v[3], 0};
            require(complete(&c, probe, v[4]) < 0, "invalid event accepted");
            if (accepts(&c, probe, v[4], mask)) signature |= 1u << i;
        }
        require(accepts(&c, t, DB_READY, mask) && complete(&c, t, DB_READY) == 0,
                "control drain");
        ++*controls;
        require(signature != 0, "undetected comparator fault");
        for (unsigned i = 0; i < killed; ++i)
            require(signature != signatures[i], "duplicate comparator fault");
        signatures[killed++] = signature;
    }
    Cache c = {.passes = 2, .layers = 2, .capacity = 2};
    Owner key = {0,0,0};
    Ticket first = reserve(&c, key);
    require(!reserve(&c, key).epoch, "duplicate pending");
    require(complete(&c, first, DB_WAIT) == 0 && !reserve(&c, key).epoch, "duplicate ready");
    Ticket correct = reserve(&c, (Owner){0,1,0}), wrong = correct;
    wrong.slot = (wrong.slot + 1) % c.capacity;
    require(complete(&c, wrong, DB_WAIT) < 0 && complete(&c, correct, DB_WAIT) == 0,
            "slot off by one");
    ++*controls;
    return killed + 1;
}

static void doorbell_report(void) {
    Counts counts = {0};
    for (unsigned p = 1; p <= 8; ++p) {
        explore(p, &counts);
        churn(p, &counts);
    }
    Trace t = start_trace(2, 2, 2);
    for (unsigned i = 0; i < 4; ++i)
        serial(&t, (Owner){0, i / 2, i % 2});
    unsigned expected = t.reference[0][0][0];
    unsigned observed = serial(&t, (Owner){0,0,0});
    require(expected == 1 && observed == 3, "loop zero witness");
    unsigned controls = 0;
    unsigned killed = spill_mutants(&controls);
    killed += comparator_mutants(&controls);
    require(killed == 25 && controls == killed, "doorbell mutants");
    printf("{\"controls\":%u,\"digest\":%" PRIu32 ",\"expected\":%u,\"interleavings\":%u,"
           "\"killed\":%u,\"long_reads\":%u,\"mutants\":25,\"observed\":%u,\"reads\":%u,"
           "\"serial\":%u,\"shared_errors\":%u,\"single_pass\":%u}",
           controls, counts.digest, expected, counts.interleavings, killed, counts.long_reads,
           observed, counts.reads, counts.serial, counts.errors, counts.single_pass);
}

#endif
