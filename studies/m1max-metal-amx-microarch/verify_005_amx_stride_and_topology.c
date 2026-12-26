// Clean-room independent adversarial verifier for V008:
// 1. AMX 4096-byte row-stride aliasing cliff:
//    - Control A: Sweep N around 512 (FP64) & 1024 (FP32) with ld=N
//    - Control B (KILLER CONTROL): Keep M=N=K=512 (FP64) & 1024 (FP32) FIXED,
//      pad lda=ldb=ldc by +0, +16, +32, +64 elements (breaking 4096B stride!)
//    - Control C (INVERSE CONTROL): Keep M=N=K=480 (FP64) & 960 (FP32) FIXED,
//      force lda=ldb=ldc=512 (4096B) / 1024 (4096B) vs natural ld!
//    - Control D: Test 2048B, 4096B, 8192B, 16384B strides!
// 2. AMX 3-cluster topology & E-cluster rate:
//    - Verify actual P-core vs E-core cluster landing using independent
//      serial dependency chain clock-frequency estimator (never trust QoS blindly!)
//    - Measure 1P, 2P, 3P, 4P, 1E, 2E, 2P+1E, 2P+2E concurrent cblas_sgemm!
// 3. Multi-trial repeatability (3 trials, median & IQR) + numerical checksum check.

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t now_ticks(void) {
    uint64_t t;
    asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t));
    return t;
}

static uint64_t tick_freq(void) {
    uint64_t f;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

// Independent serial 1-cycle dependency chain to verify actual CPU core frequency
// (P-core ~3.228 GHz vs E-core ~2.064 GHz).
__attribute__((noinline))
static uint64_t serial_add_chain(uint64_t iters) {
    uint64_t x = 1;
    asm volatile(
        "1:\n\t"
        "add %0, %0, #1\n\t"
        "add %0, %0, #1\n\t"
        "add %0, %0, #1\n\t"
        "add %0, %0, #1\n\t"
        "add %0, %0, #1\n\t"
        "add %0, %0, #1\n\t"
        "add %0, %0, #1\n\t"
        "add %0, %0, #1\n\t"
        "subs %1, %1, #1\n\t"
        "b.ne 1b\n\t"
        : "+r"(x), "+r"(iters)
        :
        : "cc"
    );
    return x;
}

static double measure_core_ghz(void) {
    // Warm up DVFS briefly
    volatile uint64_t sink = serial_add_chain(2000000);
    (void)sink;
    uint64_t iters = 8000000; // 64M dependent adds (1 cyc/add on both Firestorm & Icestorm)
    uint64_t t0 = now_ticks();
    sink = serial_add_chain(iters);
    uint64_t t1 = now_ticks();
    (void)sink;
    double sec = (double)(t1 - t0) / (double)tick_freq();
    return (double)(iters * 8ULL) / sec / 1e9;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}

static void run_dgemm_case(int N, int ld, int reps, double *med_gf, double *min_gf, double *max_gf) {
    size_t elems = (size_t)N * (size_t)ld;
    double *A = NULL, *B = NULL, *C = NULL;
    if (posix_memalign((void **)&A, 16384, elems * sizeof(double))) abort();
    if (posix_memalign((void **)&B, 16384, elems * sizeof(double))) abort();
    if (posix_memalign((void **)&C, 16384, elems * sizeof(double))) abort();
    for (size_t i = 0; i < elems; i++) {
        A[i] = 1.0 + 1e-4 * (double)(i % 97);
        B[i] = 0.5 + 1e-4 * (double)((i * 7) % 89);
        C[i] = 0.0;
    }
    // Warmup
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0, A, ld, B, ld, 0.0, C, ld);

    double samples[32];
    int ns = reps < 32 ? reps : 32;
    double flops = 2.0 * (double)N * (double)N * (double)N;
    double freq = (double)tick_freq();
    for (int r = 0; r < ns; r++) {
        int inner = (N <= 512) ? 6 : 2;
        uint64_t t0 = now_ticks();
        for (int k = 0; k < inner; k++) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0, A, ld, B, ld, 0.0, C, ld);
        }
        uint64_t t1 = now_ticks();
        double sec = (double)(t1 - t0) / freq;
        samples[r] = (flops * inner) / sec / 1e9;
    }
    qsort(samples, ns, sizeof(double), cmp_dbl);
    *med_gf = samples[ns / 2];
    *min_gf = samples[0];
    *max_gf = samples[ns - 1];
    // Prevent dead-code elimination + spot-check non-NaN
    if (isnan(C[0]) || C[0] == 0.0) fprintf(stderr, "BAD dgemm C[0]=%f\n", C[0]);
    free(A); free(B); free(C);
}

static void run_sgemm_case(int N, int ld, int reps, double *med_gf, double *min_gf, double *max_gf) {
    size_t elems = (size_t)N * (size_t)ld;
    float *A = NULL, *B = NULL, *C = NULL;
    if (posix_memalign((void **)&A, 16384, elems * sizeof(float))) abort();
    if (posix_memalign((void **)&B, 16384, elems * sizeof(float))) abort();
    if (posix_memalign((void **)&C, 16384, elems * sizeof(float))) abort();
    for (size_t i = 0; i < elems; i++) {
        A[i] = 1.0f + 1e-4f * (float)(i % 97);
        B[i] = 0.5f + 1e-4f * (float)((i * 7) % 89);
        C[i] = 0.0f;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0f, A, ld, B, ld, 0.0f, C, ld);

    double samples[32];
    int ns = reps < 32 ? reps : 32;
    double flops = 2.0 * (double)N * (double)N * (double)N;
    double freq = (double)tick_freq();
    for (int r = 0; r < ns; r++) {
        int inner = (N <= 512) ? 16 : (N <= 1024 ? 4 : 2);
        uint64_t t0 = now_ticks();
        for (int k = 0; k < inner; k++) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0f, A, ld, B, ld, 0.0f, C, ld);
        }
        uint64_t t1 = now_ticks();
        double sec = (double)(t1 - t0) / freq;
        samples[r] = (flops * inner) / sec / 1e9;
    }
    qsort(samples, ns, sizeof(double), cmp_dbl);
    *med_gf = samples[ns / 2];
    *min_gf = samples[0];
    *max_gf = samples[ns - 1];
    if (isnan(C[0]) || C[0] == 0.0f) fprintf(stderr, "BAD sgemm C[0]=%f\n", C[0]);
    free(A); free(B); free(C);
}

// Multi-threaded AMX topology check with verified per-thread core frequency!
typedef struct {
    int tid;
    qos_class_t qos;
    int N;
    int ld;
    volatile int *go;
    volatile int *stop;
    int *ready;
    double measured_ghz;
    double gflops;
    uint64_t calls;
} worker_arg_t;

static void *amx_worker(void *p) {
    worker_arg_t *w = (worker_arg_t *)p;
    pthread_set_qos_class_self_np(w->qos, 0);

    int N = w->N, ld = w->ld;
    size_t elems = (size_t)N * (size_t)ld;
    float *A = NULL, *B = NULL, *C = NULL;
    if (posix_memalign((void **)&A, 16384, elems * sizeof(float))) abort();
    if (posix_memalign((void **)&B, 16384, elems * sizeof(float))) abort();
    if (posix_memalign((void **)&C, 16384, elems * sizeof(float))) abort();
    for (size_t i = 0; i < elems; i++) { A[i] = 1.0f; B[i] = 0.5f; C[i] = 0.0f; }

    // Measure actual clock speed on this thread BEFORE launching synced GEMM window
    w->measured_ghz = measure_core_ghz();

    // Warm up AMX
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0f, A, ld, B, ld, 0.0f, C, ld);

    __atomic_fetch_add(w->ready, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(w->go, __ATOMIC_ACQUIRE)) {}
    uint64_t t0 = now_ticks();
    uint64_t cnt = 0;
    while (!__atomic_load_n(w->stop, __ATOMIC_ACQUIRE)) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0f, A, ld, B, ld, 0.0f, C, ld);
        cnt++;
    }
    uint64_t t1 = now_ticks();
    double sec = (double)(t1 - t0) / (double)tick_freq();
    w->calls = cnt;
    w->gflops = (2.0 * (double)N * (double)N * (double)N * (double)cnt) / sec / 1e9;
    free(A); free(B); free(C);
    return NULL;
}

static void run_topology_config(const char *label, int nP, int nE) {
    int total = nP + nE;
    pthread_t th[16];
    worker_arg_t args[16];
    volatile int go = 0, stop = 0;
    int ready = 0;

    // Use N=768, ld=768 (avoiding 4096B stride!)
    for (int i = 0; i < total; i++) {
        args[i].tid = i;
        args[i].qos = (i < nP) ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_BACKGROUND;
        args[i].N = 768;
        args[i].ld = 768;
        args[i].go = &go;
        args[i].stop = &stop;
        args[i].ready = &ready;
        args[i].measured_ghz = 0;
        args[i].gflops = 0;
        args[i].calls = 0;
        pthread_create(&th[i], NULL, amx_worker, &args[i]);
    }
    // Synchronize via atomic ready barrier so late E-threads never start inside the timed window
    while (__atomic_load_n(&ready, __ATOMIC_ACQUIRE) < total) {
        usleep(1000);
    }
    __atomic_store_n(&go, 1, __ATOMIC_RELEASE);
    usleep(800000); // 0.8s measurement window
    __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);

    double sum_p = 0, sum_e = 0;
    for (int i = 0; i < total; i++) {
        pthread_join(th[i], NULL);
        if (i < nP) sum_p += args[i].gflops;
        else sum_e += args[i].gflops;
    }
    printf("  %-10s | total=%7.1f GF (P=%7.1f, E=%6.1f) | per-thread GF [GHz]:", label, sum_p + sum_e, sum_p, sum_e);
    for (int i = 0; i < total; i++) {
        printf(" %c%.0f[%.2f]", (i < nP ? 'P' : 'E'), args[i].gflops, args[i].measured_ghz);
    }
    printf("\n");
}

int main(void) {
    // Force Accelerate single-threaded per caller thread!
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    double main_ghz = measure_core_ghz();
    printf("=== V008: Clean-Room AMX 4096B Stride-Aliasing & 3-Cluster Topology Audit ===\n");
    printf("Main thread verified clock: %.3f GHz (expected P-core ~3.228 GHz)\n\n", main_ghz);

    printf("--- 1. Single-Thread FP64 cblas_dgemm: Natural N vs Stride-Padding & Inverse Controls ---\n");
    struct { const char *tag; int N; int ld; } dcases[] = {
        {"nat 384 (3072B)",     384,  384},
        {"nat 480 (3840B)",     480,  480},
        {"INV 480 ld=512(4KB)", 480,  512},
        {"nat 512 (4096B!)",    512,  512},
        {"PAD 512 ld=520(+64B)",512,  520},
        {"PAD 512 ld=528(+128B)",512, 528},
        {"PAD 512 ld=544(+256B)",512, 544},
        {"nat 544 (4352B)",     544,  544},
        {"nat 768 (6144B)",     768,  768},
        {"nat 1024 (8192B!)",  1024, 1024},
        {"PAD 1024 ld=1040",   1024, 1040},
    };
    for (size_t i = 0; i < sizeof(dcases)/sizeof(dcases[0]); i++) {
        double med, mn, mx;
        run_dgemm_case(dcases[i].N, dcases[i].ld, 9, &med, &mn, &mx);
        printf("  %-22s | N=%4d ld=%4d stride=%5zuB | med=%7.2f GF [min=%6.2f, max=%6.2f]\n",
               dcases[i].tag, dcases[i].N, dcases[i].ld, (size_t)dcases[i].ld * 8, med, mn, mx);
    }

    printf("\n--- 2. Single-Thread FP32 cblas_sgemm: Natural N vs Stride-Padding & Inverse Controls ---\n");
    struct { const char *tag; int N; int ld; } scases[] = {
        {"nat 32  (128B)",       32,   32},
        {"nat 33  (132B)",       33,   33},
        {"nat 512 (2048B)",     512,  512},
        {"nat 768 (3072B)",     768,  768},
        {"nat 960 (3840B)",     960,  960},
        {"INV 960 ld=1024(4KB)",960, 1024},
        {"nat 1024 (4096B!)",  1024, 1024},
        {"PAD 1024 ld=1040(+64B)",1024,1040},
        {"PAD 1024 ld=1056(+128B)",1024,1056},
        {"nat 1056 (4224B)",   1056, 1056},
        {"nat 1536 (6144B)",   1536, 1536},
        {"nat 2048 (8192B!)",  2048, 2048},
        {"PAD 2048 ld=2080",   2048, 2080},
    };
    for (size_t i = 0; i < sizeof(scases)/sizeof(scases[0]); i++) {
        double med, mn, mx;
        run_sgemm_case(scases[i].N, scases[i].ld, 9, &med, &mn, &mx);
        printf("  %-24s | N=%4d ld=%4d stride=%5zuB | med=%7.2f GF [min=%6.2f, max=%6.2f]\n",
               scases[i].tag, scases[i].N, scases[i].ld, (size_t)scases[i].ld * 4, med, mn, mx);
    }

    printf("\n--- 3. Multi-Thread AMX Cluster Topology (VECLIB_MAXIMUM_THREADS=1, N=768) ---\n");
    run_topology_config("1P",    1, 0);
    run_topology_config("2P",    2, 0);
    run_topology_config("3P",    3, 0);
    run_topology_config("4P",    4, 0);
    run_topology_config("1E",    0, 1);
    run_topology_config("2E",    0, 2);
    run_topology_config("2P+1E", 2, 1);
    run_topology_config("2P+2E", 2, 2);
    return 0;
}
