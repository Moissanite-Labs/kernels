#define _GNU_SOURCE
#include "poseidon.h"
#include "poly.h"
#include "round.h"
#include <immintrin.h>
#include <inttypes.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int selected_cpu = 7;
enum { TRIALS = 13, MAX_GROUP = 8, TARGET_NS = 2000000, N = 256 };
typedef uint64_t U64;

static void fail(const char *message) {
    fprintf(stderr, "Benchmark error: %s\n", message);
    exit(EXIT_FAILURE);
}

static U64 wall_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts)) fail("clock_gettime");
    return (U64)ts.tv_sec * UINT64_C(1000000000) + (U64)ts.tv_nsec;
}

static U64 ticks(void) {
    _mm_lfence();
    U64 t = __rdtsc();
    _mm_lfence();
    return t;
}

/* Per-thread, user-mode only. Never scale counts for multiplexing. */
static int events[2] = {-1, -1};
typedef struct { U64 count, enabled, running, cycles, instructions; } Reading;

static void start_counters(void) {
    for (int i = 0; i < 2; i++) {
        struct perf_event_attr attr = {
            .size = sizeof(attr), .type = PERF_TYPE_HARDWARE,
            .config = i ? PERF_COUNT_HW_INSTRUCTIONS : PERF_COUNT_HW_CPU_CYCLES,
            .exclude_kernel = 1, .exclude_hv = 1, .pinned = i == 0,
            .read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED
                         | PERF_FORMAT_TOTAL_TIME_RUNNING
        };
        events[i] = (int)syscall(SYS_perf_event_open, &attr, 0, -1, events[0], 0);
        if (events[i] < 0) {
            perror("perf_event_open");
            fail("user PMU unavailable");
        }
    }
}

static Reading read_counters(void) {
    Reading r;
    if (read(events[0], &r, sizeof r) != sizeof r || r.count != 2)
        fail("PMU group read");
    return r;
}

static uint32_t data_seed = 0x520052, order_seed = 0xd0052;

static uint32_t sample_below(uint32_t *state, uint32_t n) {
    /* xorshift32 visits the nonzero words. Reject the incomplete last bin. */
    uint32_t limit = (UINT32_MAX/n)*n, x;
    do {
        x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
    } while (x > limit);
    return (x-1) % n;
}

typedef void (*MatVec)(uint32_t *, const uint32_t *, const uint32_t *);
typedef struct {
    const char *name;
    unsigned k, l, q;
    MatVec variant[3];
} Poly;

#define POLY(id, k, l, q) \
    {#id, k, l, q, {poly_##id##_scalar, poly_##id##_eager, poly_##id##_delayed}}
static const Poly poly[] = {
    POLY(kem3, 3, 3, 3329), POLY(kem4, 4, 4, 3329),
    POLY(dsa65, 6, 5, 8380417), POLY(dsa87, 8, 7, 8380417)
};
#undef POLY

typedef uint32_t (*Pipeline)(int32_t *, const int32_t *, const int32_t *, uint32_t);
typedef void (*Split)(int32_t *, const int32_t *);
typedef void (*Hint)(int32_t *, const int32_t *, const int32_t *);
typedef struct {
    const char *name;
    unsigned bound;
    Pipeline variant[3];
    Split decompose[2];
    Hint make[3], use[2];
} Rounding;

#define ROUND(m) \
    {"round" #m, 8380416/(2*m), {round##m##_scalar, round##m##_eager, round##m##_fast}, \
        {round##m##_decompose_scalar,round##m##_decompose},                      \
        {round##m##_makehint_scalar,round##m##_makehint_eager,round##m##_makehint},\
        {round##m##_usehint_scalar,round##m##_usehint}}
static const Rounding rounding[] = { ROUND(44), ROUND(16) };
#undef ROUND

typedef enum {
    SINGLE, BATCH, LAYER, POLYVEC, PIPELINE,
    POWER2, NORM, DECOMPOSE, MAKEHINT, USEHINT
} Workload;
typedef struct {
    const char *name, *workload, *variant;
    Workload mode;
    unsigned id, v;
    size_t ops, reps;
} Job;

/* Disjoint, reusable buffers. One full layer fits in input and output. */
_Alignas(64) static uint32_t input[65536*8], b[7*N], output[32768*8];
_Alignas(64) static uint32_t expected[32768*8], ping[24];
_Alignas(64) static int32_t r[N], z[N], result[6*N], reference[2][6*N];
static uint32_t flag, ref_flag[2];
static volatile uint32_t sink;

/* Dispatch once per timed sample. Each repetition calls the public entry
 * point. The compiler fence keeps repeated loads and stores observable. */
#define REPEAT(call) do { \
    for (size_t j = 0; j < reps; ++j) { \
        call; \
        atomic_signal_fence(memory_order_seq_cst); \
    } \
} while (0)

static void run(const Job *job, size_t reps) {
    const unsigned id = job->id, v = job->v;
    const size_t n = job->ops;
    switch (job->mode) {
    case SINGLE: {
        const uint32_t *src = input;
        for (size_t left = reps; left; --left) {
            /* Feed the entire previous result into the next call, and
             * terminate in output regardless of repetition parity. */
            uint32_t *dst = (left & 1) ? output : ping;
            pose_single(id, v, dst, src);
            atomic_signal_fence(memory_order_seq_cst);
            src = dst;
        }
        break;
    }
    case BATCH:     REPEAT(pose_batch(id, v, output, input, n)); break;
    case LAYER:     REPEAT(pose_layer(id, v, output, input, n)); break;
    case POLYVEC:   REPEAT(poly[id].variant[v](output, input, b)); break;
    case PIPELINE:  REPEAT(flag = rounding[id].variant[v](result, r, z, rounding[id].bound)); break;
    case POWER2:    REPEAT((v ? round_power2 : round_power2_scalar)(result, r)); break;
    case NORM:      REPEAT(flag = (v ? round_norm : round_norm_scalar)(r, rounding[id].bound)); break;
    case DECOMPOSE: REPEAT(rounding[id].decompose[v](result, r)); break;
    case MAKEHINT:  REPEAT(rounding[id].make[v](result, r, z)); break;
    case USEHINT:   REPEAT(rounding[id].use[v](result, r, reference[id] + 4*N)); break;
    }
}
#undef REPEAT

static void verify_job(const Job *job) {
    const unsigned id = job->id;
    size_t words = 0;
    const int32_t *want = NULL;
    switch (job->mode) {
    case SINGLE:    words = profiles[id].t; break;
    case BATCH:     words = profiles[id].t * job->ops; break;
    case LAYER:     words = 8 * job->ops; break;
    case POLYVEC:   words = N * poly[id].k; break;
    case PIPELINE:  words = 6*N; want = reference[id]; break;
    case POWER2:    words = 2*N; want = reference[id]; break;
    case NORM:      words = 0; want = reference[id]; break;
    case DECOMPOSE: words = 2*N; want = reference[id] + 2*N; break;
    case MAKEHINT:  words = N; want = reference[id] + 4*N; break;
    case USEHINT:   words = N; want = reference[id] + 5*N; break;
    }
    if (want) {
        flag = UINT32_MAX;
        memset(result, 0x55, words * sizeof(*result));
        run(job, 1);
        int check_flag = job->mode == PIPELINE || job->mode == NORM;
        if ((!check_flag || flag == ref_flag[id]) &&
            !memcmp(result, want, words * sizeof(*result))) return;
    } else {
        if (words > sizeof(output) / sizeof(*output)) fail("bad buffer size");
        memset(output, (int)job->v + 1, words * sizeof(*output));
        run(job, job->mode == SINGLE ? 3 : 1);
        if (job->v == 0) memcpy(expected, output, words * sizeof(*output));
        if (!memcmp(expected, output, words * sizeof(*output))) return;
    }
    fprintf(stderr, "%s %s %s\n", job->name, job->workload, job->variant);
    fail("scalar comparison failed");
}

static void calibrate(Job *job) {
    run(job, 2);
    size_t pilot = 1;
    for (;;) {
        U64 a = wall_ns();
        run(job, pilot);
        U64 elapsed = wall_ns() - a;
        if (elapsed >= 100000) {
            job->reps = (pilot * TARGET_NS + elapsed/2) / elapsed;
            if (!job->reps) job->reps = 1;
            break;
        }
        if (pilot >= (1U << 20)) fail("implausible calibration");
        pilot *= 2;
    }
    run(job, job->reps);
}

static void measure(const Job *job, unsigned trial, unsigned order) {
    Reading before = read_counters();
    U64 start = wall_ns();
    U64 begin = ticks();
    run(job, job->reps);
    U64 tsc = ticks() - begin;
    U64 elapsed = wall_ns() - start;
    Reading after = read_counters();
    U64 enabled = after.enabled - before.enabled;
    U64 running = after.running - before.running;
    U64 cycles = after.cycles - before.cycles;
    U64 instructions = after.instructions - before.instructions;
    if (enabled != running || !running || !cycles || !instructions)
        fail("multiplexed or unavailable CPU events");
    if (sched_getcpu() != selected_cpu) fail("CPU migration");
    if (job->mode == NORM) sink ^= flag;
    else if (job->mode >= PIPELINE) sink ^= (uint32_t)result[0];
    else sink ^= output[0];
    printf("%s,%s,%s,%u,%u,%zu,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64
           ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%d\n",
           job->name, job->workload, job->variant, trial, order,
           job->reps, job->ops * job->reps, elapsed, tsc, cycles, instructions,
           enabled, running, selected_cpu);
}

static void group(Job *jobs, unsigned count) {
    unsigned order[MAX_GROUP];
    if (count > MAX_GROUP) fail("group exceeds shuffle buffer");
    for (unsigned i = 0; i < count; ++i) verify_job(&jobs[i]);
    for (unsigned i = 0; i < count; ++i) {
        calibrate(&jobs[i]);
        order[i] = i;
    }
    for (unsigned trial = 0; trial < TRIALS; ++trial) {
        for (unsigned i = count; i > 1; --i) {
            unsigned j = sample_below(&order_seed, i);
            unsigned t = order[j];
            order[j] = order[i-1];
            order[i-1] = t;
        }
        for (unsigned i = 0; i < count; ++i) measure(&jobs[order[i]], trial, i);
    }
    if (fflush(stdout) || ferror(stdout)) fail("CSV output failed");
}

static void compare(const char *name, const char *workload, Workload mode, unsigned id, size_t n) {
    Job jobs[] = {
        {name, workload, "scalar", mode, id, 0, n, 0},
        {name, workload, "eager", mode, id, 1, n, 0},
        {name, workload, mode == PIPELINE ? "fast" : "delayed", mode, id, 2, n, 0}
    };
    group(jobs, 3);
}

static void suite(void) {
    poly_init();
    puts("case,workload,variant,trial,order,reps,ops,ns,tsc,cycles,instructions,enabled_ns,running_ns,cpu");
    for (unsigned id = 0; id < nprofiles; ++id) {
        const pose_profile *p = &profiles[id];
        if (p->t != 16 && p->t != 24) fail("unexpected width");
        for (size_t i = 0; i < sizeof(input) / sizeof(*input); ++i)
            input[i] = sample_below(&data_seed, p->p);
        compare(p->name, "single", SINGLE, id, 1);
        compare(p->name, "batch4096", BATCH, id, 4096);
        compare(p->name, "layer4096", LAYER, id, 2048);
        compare(p->name, "layer65536", LAYER, id, 32768);
    }
    for (unsigned id = 0; id < sizeof(poly) / sizeof(*poly); ++id) {
        for (unsigned i = 0; i < poly[id].k * poly[id].l * N; ++i)
            input[i] = sample_below(&data_seed, poly[id].q);
        for (unsigned i = 0; i < poly[id].l * N; ++i)
            b[i] = sample_below(&data_seed, poly[id].q);
        compare(poly[id].name, "polyvec", POLYVEC, id, 1);
    }
    for (unsigned i = 0; i < N; ++i) {
        r[i] = (int32_t)sample_below(&data_seed, 8380417);
        z[i] = (int32_t)sample_below(&data_seed, 8380417);
    }
    for (unsigned id = 0; id < 2; ++id) {
        ref_flag[id] = rounding[id].variant[0](reference[id], r, z, rounding[id].bound);
        compare(rounding[id].name, "pipeline", PIPELINE, id, 1);
    }
    for (Workload mode = POWER2; mode <= USEHINT; ++mode) {
        const char *names[] = {"power2", "norm", "decompose", "makehint", "usehint"};
        const char *workload = names[mode-POWER2];
        for (unsigned id = 0; id < (mode <= NORM ? 1u : 2u); id++) {
            const char *name = mode <= NORM ? "round" : rounding[id].name;
            if (mode == MAKEHINT) {
                compare(name, workload, mode, id, 1);
            } else {
                /* Power2Round, norm, Decompose and UseHint share one SIMD
                 * implementation between both pipelines. Time it once. */
                Job pair[] = {{name, workload, "scalar", mode, id, 0, 1, 0},
                              {name, workload, "avx512", mode, id, 1, 1, 0}};
                group(pair, 2);
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc == 2) {
        char *end;
        long id = strtol(argv[1], &end, 10);
        if (!*argv[1] || *end || id < 0 || id >= CPU_SETSIZE) fail("bad CPU");
        selected_cpu = (int)id;
    } else if (argc != 1) {
        fail("usage: poseidon2_pqc_bench [logical_cpu]");
    }
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(selected_cpu, &mask);
    if (sched_setaffinity(0, sizeof mask, &mask) || sched_getcpu() != selected_cpu)
        fail("cannot pin to requested CPU");
    fprintf(stderr, "cpu=%d trials=%d compiler=%s\n", selected_cpu, TRIALS, __VERSION__);
    start_counters();
    suite();
    close(events[1]);
    close(events[0]);
    fprintf(stderr, "completed cpu=%d sink=%" PRIu32 "\n", sched_getcpu(), sink);
    return 0;
}
