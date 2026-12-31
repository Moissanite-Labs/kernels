/*
 * householder_delta_wy.mm
 *
 * Wave-5 Priority 3: HouseholderDelta (C = 32 FP32 WY) Cross-Silicon Parity Prototype
 *   - Exact FP64 and FP32 fmaf() token-by-token & chunk-C=32 WY references
 *   - Stage 1: +128 B-padded 2P-AMX (Accelerate cblas_sgemm + L1 exact fmaf() WY solve)
 *   - Stage 2: Pipelined 32-core Metal simdgroup_float8x8 (GPUPH P6 1296 MHz locked)
 *   - Cross-engine bit-diff / ULP parity + deterministic IEEE-754 hex sm_86 test vectors
 *   - Mandatory Metal FP32 DAZ/FTZ near-zero decay-gate sweep across g in [-120 .. 0]
 *   - Integrated unprivileged V020 telemetry via m1max_sense_helper
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <string>
#include <algorithm>
#include <atomic>
#include <CommonCrypto/CommonDigest.h>

#ifndef HAVE_M1MAX_SENSE
#define HAVE_M1MAX_SENSE 1
#endif

#if HAVE_M1MAX_SENSE
#include "m1max_sense.h"
#else
typedef struct m1max_sense_ctx m1max_sense_ctx_t;
typedef struct { int unused; } m1max_ior_snapshot_t;
typedef struct {
    int64_t gfx_dcs_rd_bytes;
    int64_t gfx_dcs_wr_bytes;
    int64_t cpu_dcs_rd_bytes;
    int64_t cpu_dcs_wr_bytes;
    int64_t total_dcs_rd_bytes;
    int64_t total_dcs_wr_bytes;
    double group13_slc_hit_rate;
    double gpu_avg_watts;
    int64_t gpu_energy_nj;
    double gpu_tok_per_joule;
    double gpuph_weighted_mhz;
    double gpuph_active_duty;
    double gpuph_p6_active_fraction;
    int gpuph_p6_locked;
} m1max_ior_delta_t;

static inline m1max_sense_ctx_t *m1max_sense_create(void) { return nullptr; }
static inline void m1max_sense_destroy(m1max_sense_ctx_t *ctx) { (void)ctx; }
static inline int m1max_ior_snapshot(m1max_sense_ctx_t *ctx, m1max_ior_snapshot_t *out) {
    (void)ctx;
    if (out) memset(out, 0, sizeof(*out));
    return -1;
}
static inline int m1max_ior_compute_delta(const m1max_ior_snapshot_t *before,
                                          const m1max_ior_snapshot_t *after,
                                          int64_t tokens,
                                          m1max_ior_delta_t *out) {
    (void)before; (void)after; (void)tokens;
    if (out) memset(out, 0, sizeof(*out));
    return -1;
}
static inline uint64_t m1max_read_cntfrq(void) {
    uint64_t f = 0;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(f));
    return f ? f : 24000000ULL;
}
#endif

static constexpr int CHUNK_C = 32;

/* ---------- Deterministic SplitMix64 PRNG & IEEE-754 Bit Helpers ---------- */

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rng_uniform01(uint64_t *state) {
    return (double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline float rng_normal_f32(uint64_t *state) {
    double u1 = rng_uniform01(state);
    double u2 = rng_uniform01(state);
    if (u1 < 1e-12) u1 = 1e-12;
    double r = sqrt(-2.0 * log(u1));
    double th = 6.28318530717958647692 * u2;
    return (float)(r * cos(th));
}

static inline uint32_t f32_to_u32(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline uint64_t f32_ulp_dist(float a, float b) {
    uint32_t ua = f32_to_u32(a);
    uint32_t ub = f32_to_u32(b);
    if (isnan(a) || isnan(b)) return 0xFFFFFFFFULL;
    if (ua == ub) return 0;
    /* Treat +0.0 and -0.0 as 0 ULP apart (bit_diffs still tracks sign bit separately!) */
    if (((ua | ub) & 0x7FFFFFFFu) == 0u) return 0;
    int64_t ia = (ua & 0x80000000u) ? -(int64_t)(ua & 0x7FFFFFFFu) : (int64_t)ua;
    int64_t ib = (ub & 0x80000000u) ? -(int64_t)(ub & 0x7FFFFFFFu) : (int64_t)ub;
    int64_t d = ia - ib;
    return (uint64_t)(d < 0 ? -d : d);
}

static std::string sha256_bytes_hex(const void *data, size_t nbytes) {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data, (CC_LONG)nbytes, digest);
    char buf[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        snprintf(buf + i * 2, 3, "%02x", digest[i]);
    }
    buf[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
    return std::string(buf);
}

static inline uint64_t read_cntvct_ser(void) {
    uint64_t v = 0;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0\n\tisb" : "=r"(v) :: "memory");
    return v;
}

/* V008 safe leading dimension: >= cols, multiple of 32 floats (128 B), never 0 mod 1024 (4096 B). */
static inline int amx_safe_ld(int cols) {
    int ld = ((cols + 31) / 32) * 32;
    if ((ld % 1024) == 0) ld += 32; /* +128 B minimum pad against V008 4096 B cliff */
    /* Always add +32 floats (+128 B) when cols itself is a power-of-2 multiple >= 128?
     * Even simpler: ensure ld >= cols and (ld * 4) % 4096 != 0 AND ld % 32 == 0.
     * Note for cols=32,64,128: cols+32 gives 64,96,160 (all 128 B aligned, non-4096B!). */
    if (ld == cols && (cols == 64 || cols == 128 || cols == 32)) {
        ld += 32; /* Explicit +128 B pad for clean V008 compliance across all row strides */
    }
    return ld;
}

static void pack_padded(const float *src, float *dst, int rows, int cols, int ld_dst) {
    memset(dst, 0, (size_t)rows * (size_t)ld_dst * sizeof(float));
    for (int r = 0; r < rows; r++) {
        memcpy(dst + (size_t)r * ld_dst, src + (size_t)r * cols, (size_t)cols * sizeof(float));
    }
}

static void unpack_padded(const float *src, float *dst, int rows, int cols, int ld_src) {
    for (int r = 0; r < rows; r++) {
        memcpy(dst + (size_t)r * cols, src + (size_t)r * ld_src, (size_t)cols * sizeof(float));
    }
}

/* ---------- Exact Reference Implementations (FP64 & FP32 fmaf) ---------- */

struct ChunkInputs {
    std::string name;
    uint64_t seed;
    int Dk;
    int Dv;
    std::vector<float> Q;    /* [C, Dk] */
    std::vector<float> K;    /* [C, Dk] */
    std::vector<float> V;    /* [C, Dv] */
    std::vector<float> S0;   /* [Dk, Dv] */
    std::vector<float> g;    /* [C], <= 0 */
    std::vector<float> beta; /* [C] */
};

struct ChunkOutputs {
    std::vector<float> T;     /* [C, C] lower triangular */
    std::vector<float> Wc;    /* [C, Dk] */
    std::vector<float> Uc;    /* [C, Dv] */
    std::vector<float> Unew;  /* [C, Dv] */
    std::vector<float> Snext; /* [Dk, Dv] */
    std::vector<float> Oc;    /* [C, Dv] */
};

struct ChunkOutputsF64 {
    std::vector<double> Snext; /* [Dk, Dv] */
    std::vector<double> Oc;    /* [C, Dv] */
};

static ChunkInputs generate_regime(const std::string &name, uint64_t seed, int Dk, int Dv, int regime_kind) {
    /*
     * regime_kind:
     *   0 = standard GDP beta in (0.05, 0.95], g in [-0.35, -0.01]
     *   1 = full Householder reflection beta in (0.5, 2.0], g in [-0.30, -0.01]
     *   2 = double-Householder Lipschitz 0.75: beta = 1.5, g = ln(0.75)/2 = -0.143841036
     *   3 = rank-deficient keys (rank 4 out of 32 tokens, repeated/collinear keys!), beta in (0.2, 1.8]
     */
    ChunkInputs inp;
    inp.name = name;
    inp.seed = seed;
    inp.Dk = Dk;
    inp.Dv = Dv;
    inp.Q.resize((size_t)CHUNK_C * Dk);
    inp.K.resize((size_t)CHUNK_C * Dk);
    inp.V.resize((size_t)CHUNK_C * Dv);
    inp.S0.resize((size_t)Dk * Dv);
    inp.g.resize(CHUNK_C);
    inp.beta.resize(CHUNK_C);

    uint64_t st = seed;
    std::vector<float> basis_k;
    if (regime_kind == 3) {
        basis_k.resize(4 * (size_t)Dk);
        for (size_t i = 0; i < basis_k.size(); i++) basis_k[i] = rng_normal_f32(&st);
    }

    const float inv_sqrt_dk = 1.0f / sqrtf((float)Dk);
    for (int t = 0; t < CHUNK_C; t++) {
        double qn2 = 0.0, kn2 = 0.0;
        for (int d = 0; d < Dk; d++) {
            float qv = rng_normal_f32(&st);
            float kv = 0.0f;
            if (regime_kind == 3) {
                /* Linear combination of 4 basis vectors (with exact duplicates on t=1,2) */
                if (t < 4) {
                    kv = basis_k[(size_t)(t % 2) * Dk + d];
                } else {
                    float c0 = (float)((t % 3) - 1) * 0.75f + 0.5f;
                    float c1 = (float)(((t / 3) % 3) - 1) * 0.6f;
                    float c2 = (float)(((t / 9) % 3) - 1) * 0.4f;
                    float c3 = 0.25f;
                    kv = c0 * basis_k[0 * Dk + d] + c1 * basis_k[1 * Dk + d]
                       + c2 * basis_k[2 * Dk + d] + c3 * basis_k[3 * Dk + d];
                }
            } else {
                kv = rng_normal_f32(&st);
            }
            inp.Q[(size_t)t * Dk + d] = qv;
            inp.K[(size_t)t * Dk + d] = kv;
            qn2 += (double)qv * (double)qv;
            kn2 += (double)kv * (double)kv;
        }
        float qscale = (float)(1.0 / sqrt(qn2 + 1e-6)) * inv_sqrt_dk;
        float kscale = (float)(1.0 / sqrt(kn2 + 1e-6));
        for (int d = 0; d < Dk; d++) {
            inp.Q[(size_t)t * Dk + d] *= qscale;
            inp.K[(size_t)t * Dk + d] *= kscale;
        }
        for (int d = 0; d < Dv; d++) {
            inp.V[(size_t)t * Dv + d] = rng_normal_f32(&st) * 0.5f;
        }
        if (regime_kind == 0) {
            inp.g[t] = (float)(-0.01 - 0.34 * rng_uniform01(&st));
            inp.beta[t] = (float)(0.05 + 0.90 * rng_uniform01(&st));
        } else if (regime_kind == 1) {
            inp.g[t] = (float)(-0.01 - 0.29 * rng_uniform01(&st));
            inp.beta[t] = (float)(0.50 + 1.50 * rng_uniform01(&st));
        } else if (regime_kind == 2) {
            inp.g[t] = (float)(0.5 * log(0.75)); /* double-Householder Lipschitz 0.75 */
            inp.beta[t] = 1.5f;
        } else {
            inp.g[t] = (float)(-0.02 - 0.20 * rng_uniform01(&st));
            inp.beta[t] = (float)(0.20 + 1.60 * rng_uniform01(&st));
        }
    }
    for (int i = 0; i < Dk * Dv; i++) {
        inp.S0[i] = rng_normal_f32(&st) * 0.5f;
    }
    return inp;
}

/* Exact FP64 token-by-token ground truth */
static ChunkOutputsF64 run_seq_fp64(const ChunkInputs &inp) {
    const int Dk = inp.Dk, Dv = inp.Dv;
    std::vector<double> S((size_t)Dk * Dv);
    for (int i = 0; i < Dk * Dv; i++) S[i] = (double)inp.S0[i];

    ChunkOutputsF64 out;
    out.Oc.assign((size_t)CHUNK_C * Dv, 0.0);

    std::vector<double> e(Dv, 0.0);
    for (int t = 0; t < CHUNK_C; t++) {
        double alpha = exp((double)inp.g[t]);
        double b = (double)inp.beta[t];
        /* A = alpha * S */
        for (int i = 0; i < Dk * Dv; i++) S[i] *= alpha;
        /* e_j = b * (v_t[j] - sum_r k_t[r] * A[r, j]) */
        for (int j = 0; j < Dv; j++) {
            double dot = 0.0;
            for (int r = 0; r < Dk; r++) {
                dot = fma((double)inp.K[(size_t)t * Dk + r], S[(size_t)r * Dv + j], dot);
            }
            e[j] = b * ((double)inp.V[(size_t)t * Dv + j] - dot);
        }
        /* S <- A + k_t * e^T */
        for (int r = 0; r < Dk; r++) {
            double kr = (double)inp.K[(size_t)t * Dk + r];
            for (int j = 0; j < Dv; j++) {
                S[(size_t)r * Dv + j] = fma(kr, e[j], S[(size_t)r * Dv + j]);
            }
        }
        /* o_t[j] = sum_r q_t[r] * S[r, j] */
        for (int j = 0; j < Dv; j++) {
            double acc = 0.0;
            for (int r = 0; r < Dk; r++) {
                acc = fma((double)inp.Q[(size_t)t * Dk + r], S[(size_t)r * Dv + j], acc);
            }
            out.Oc[(size_t)t * Dv + j] = acc;
        }
    }
    out.Snext = S;
    return out;
}

/* Exact FP32 scalar fmaf() GEMM: C[M,N] = A[M,K] @ B[K,N] (strict sequential k=0..K-1) */
static void sgemm_fmaf_exact(const float *A, const float *B, float *C, int M, int N, int K, bool transA, bool transB) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                float a = transA ? A[(size_t)k * M + i] : A[(size_t)i * K + k];
                float b = transB ? B[(size_t)j * K + k] : B[(size_t)k * N + j];
                acc = fmaf(a, b, acc);
            }
            C[(size_t)i * N + j] = acc;
        }
    }
}

/* Compute cumulative log-decay G[i], expG[i], Gamma[i,j], exp_Glast_minus_G[j] in FP32 */
struct DecayTables {
    float G[CHUNK_C];
    float expG[CHUNK_C];
    float exp_Glast_minus_G[CHUNK_C];
    float Gamma[CHUNK_C * CHUNK_C];
};

static DecayTables build_decay_tables(const std::vector<float> &g) {
    DecayTables dt;
    float sum = 0.0f;
    for (int i = 0; i < CHUNK_C; i++) {
        sum += g[i];
        dt.G[i] = sum;
        dt.expG[i] = expf(sum);
    }
    float Glast = dt.G[CHUNK_C - 1];
    for (int i = 0; i < CHUNK_C; i++) {
        dt.exp_Glast_minus_G[i] = expf(Glast - dt.G[i]);
        for (int j = 0; j < CHUNK_C; j++) {
            dt.Gamma[i * CHUNK_C + j] = (i >= j) ? expf(dt.G[i] - dt.G[j]) : 0.0f;
        }
    }
    return dt;
}

/* Stage 1 exact scalar fmaf() WY solve (32x32 Gram + forward substitution + Wc, Uc) */
static void stage1_wy_fmaf(const ChunkInputs &inp, const DecayTables &dt, ChunkOutputs &out) {
    const int Dk = inp.Dk, Dv = inp.Dv;
    float GK[CHUNK_C * CHUNK_C];
    sgemm_fmaf_exact(inp.K.data(), inp.K.data(), GK, CHUNK_C, CHUNK_C, Dk, false, true);

    float L[CHUNK_C * CHUNK_C];
    memset(L, 0, sizeof(L));
    for (int i = 1; i < CHUNK_C; i++) {
        float bi = inp.beta[i];
        for (int j = 0; j < i; j++) {
            L[i * CHUNK_C + j] = bi * dt.Gamma[i * CHUNK_C + j] * GK[i * CHUNK_C + j];
        }
    }

    /* Solve (I + L) T = diag(beta) via exact forward substitution */
    out.T.assign(CHUNK_C * CHUNK_C, 0.0f);
    for (int j = 0; j < CHUNK_C; j++) {
        out.T[j * CHUNK_C + j] = inp.beta[j];
        for (int i = j + 1; i < CHUNK_C; i++) {
            float acc = 0.0f;
            for (int p = j; p < i; p++) {
                acc = fmaf(L[i * CHUNK_C + p], out.T[p * CHUNK_C + j], acc);
            }
            out.T[i * CHUNK_C + j] = -acc;
        }
    }

    /* K_scaled[i, d] = exp(G[i]) * K[i, d] */
    std::vector<float> K_scaled((size_t)CHUNK_C * Dk);
    for (int i = 0; i < CHUNK_C; i++) {
        float eg = dt.expG[i];
        for (int d = 0; d < Dk; d++) {
            K_scaled[(size_t)i * Dk + d] = eg * inp.K[(size_t)i * Dk + d];
        }
    }
    out.Wc.resize((size_t)CHUNK_C * Dk);
    out.Uc.resize((size_t)CHUNK_C * Dv);
    sgemm_fmaf_exact(out.T.data(), K_scaled.data(), out.Wc.data(), CHUNK_C, Dk, CHUNK_C, false, false);
    sgemm_fmaf_exact(out.T.data(), inp.V.data(), out.Uc.data(), CHUNK_C, Dv, CHUNK_C, false, false);
}

/* Stage 2 exact scalar fmaf() (matches V017 AMX & Metal simdgroup_float8x8 sequential k-order!) */
static void stage2_wy_fmaf(const ChunkInputs &inp, const DecayTables &dt, ChunkOutputs &out) {
    const int Dk = inp.Dk, Dv = inp.Dv;

    /* 1. Unew = Uc - Wc @ S0 */
    std::vector<float> WcS0((size_t)CHUNK_C * Dv);
    sgemm_fmaf_exact(out.Wc.data(), inp.S0.data(), WcS0.data(), CHUNK_C, Dv, Dk, false, false);
    out.Unew.resize((size_t)CHUNK_C * Dv);
    for (int i = 0; i < CHUNK_C * Dv; i++) {
        out.Unew[i] = out.Uc[i] - WcS0[i];
    }

    /* 2. K_dec[t, d] = exp(G[31] - G[t]) * K[t, d], Snext = exp(G[31]) * S0 + K_dec^T @ Unew */
    std::vector<float> K_dec((size_t)CHUNK_C * Dk);
    for (int t = 0; t < CHUNK_C; t++) {
        float w = dt.exp_Glast_minus_G[t];
        for (int d = 0; d < Dk; d++) {
            K_dec[(size_t)t * Dk + d] = w * inp.K[(size_t)t * Dk + d];
        }
    }
    std::vector<float> dS((size_t)Dk * Dv);
    sgemm_fmaf_exact(K_dec.data(), out.Unew.data(), dS.data(), Dk, Dv, CHUNK_C, true, false);
    out.Snext.resize((size_t)Dk * Dv);
    float eg_last = dt.expG[CHUNK_C - 1];
    for (int i = 0; i < Dk * Dv; i++) {
        out.Snext[i] = fmaf(eg_last, inp.S0[i], dS[i]);
    }

    /* 3. Oc = (diag(expG) Q) @ S0 + tril((Q @ K^T) * Gamma) @ Unew */
    std::vector<float> Q_dec((size_t)CHUNK_C * Dk);
    for (int t = 0; t < CHUNK_C; t++) {
        float eg = dt.expG[t];
        for (int d = 0; d < Dk; d++) {
            Q_dec[(size_t)t * Dk + d] = eg * inp.Q[(size_t)t * Dk + d];
        }
    }
    std::vector<float> Q_S0((size_t)CHUNK_C * Dv);
    sgemm_fmaf_exact(Q_dec.data(), inp.S0.data(), Q_S0.data(), CHUNK_C, Dv, Dk, false, false);

    float QKt[CHUNK_C * CHUNK_C];
    sgemm_fmaf_exact(inp.Q.data(), inp.K.data(), QKt, CHUNK_C, CHUNK_C, Dk, false, true);
    float Mcausal[CHUNK_C * CHUNK_C];
    for (int i = 0; i < CHUNK_C; i++) {
        for (int j = 0; j < CHUNK_C; j++) {
            Mcausal[i * CHUNK_C + j] = (i >= j) ? (QKt[i * CHUNK_C + j] * dt.Gamma[i * CHUNK_C + j]) : 0.0f;
        }
    }
    std::vector<float> local_O((size_t)CHUNK_C * Dv);
    sgemm_fmaf_exact(Mcausal, out.Unew.data(), local_O.data(), CHUNK_C, Dv, CHUNK_C, false, false);
    out.Oc.resize((size_t)CHUNK_C * Dv);
    for (int i = 0; i < CHUNK_C * Dv; i++) {
        out.Oc[i] = Q_S0[i] + local_O[i];
    }
}

/* Stage 1 + Stage 2 on +128 B-padded P-AMX (Accelerate cblas_sgemm)
 * Note: Passing separate K_pad_b (A != B) avoids Accelerate's internal SSYRK alias path
 * above K = 64, preserving 0-ULP sequential fmaf() parity at Dk = 128 and beyond! */
static void stage1_wy_amx(const ChunkInputs &inp, const DecayTables &dt, ChunkOutputs &out, bool force_ssyrk_alias = false) {
    const int Dk = inp.Dk, Dv = inp.Dv;
    const int ldC = amx_safe_ld(CHUNK_C); /* 64 floats (256 B) */
    const int ldK = amx_safe_ld(Dk);      /* 96 or 160 floats */
    const int ldV = amx_safe_ld(Dv);      /* 64 or 160 floats */

    std::vector<float> K_pad((size_t)CHUNK_C * ldK);
    std::vector<float> K_pad_b((size_t)CHUNK_C * ldK);
    std::vector<float> GK_pad((size_t)CHUNK_C * ldC, 0.0f);
    pack_padded(inp.K.data(), K_pad.data(), CHUNK_C, Dk, ldK);
    memcpy(K_pad_b.data(), K_pad.data(), K_pad.size() * sizeof(float));

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                CHUNK_C, CHUNK_C, Dk,
                1.0f, K_pad.data(), ldK, force_ssyrk_alias ? K_pad.data() : K_pad_b.data(), ldK,
                0.0f, GK_pad.data(), ldC);
#pragma clang diagnostic pop

    float L[CHUNK_C * CHUNK_C];
    memset(L, 0, sizeof(L));
    for (int i = 1; i < CHUNK_C; i++) {
        float bi = inp.beta[i];
        for (int j = 0; j < i; j++) {
            L[i * CHUNK_C + j] = bi * dt.Gamma[i * CHUNK_C + j] * GK_pad[i * ldC + j];
        }
    }

    out.T.assign(CHUNK_C * CHUNK_C, 0.0f);
    for (int j = 0; j < CHUNK_C; j++) {
        out.T[j * CHUNK_C + j] = inp.beta[j];
        for (int i = j + 1; i < CHUNK_C; i++) {
            float acc = 0.0f;
            for (int p = j; p < i; p++) {
                acc = fmaf(L[i * CHUNK_C + p], out.T[p * CHUNK_C + j], acc);
            }
            out.T[i * CHUNK_C + j] = -acc;
        }
    }

    std::vector<float> T_pad((size_t)CHUNK_C * ldC);
    std::vector<float> Ks_pad((size_t)CHUNK_C * ldK, 0.0f);
    std::vector<float> V_pad((size_t)CHUNK_C * ldV);
    std::vector<float> Wc_pad((size_t)CHUNK_C * ldK, 0.0f);
    std::vector<float> Uc_pad((size_t)CHUNK_C * ldV, 0.0f);
    pack_padded(out.T.data(), T_pad.data(), CHUNK_C, CHUNK_C, ldC);
    for (int i = 0; i < CHUNK_C; i++) {
        float eg = dt.expG[i];
        for (int d = 0; d < Dk; d++) {
            Ks_pad[(size_t)i * ldK + d] = eg * inp.K[(size_t)i * Dk + d];
        }
    }
    pack_padded(inp.V.data(), V_pad.data(), CHUNK_C, Dv, ldV);

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                CHUNK_C, Dk, CHUNK_C,
                1.0f, T_pad.data(), ldC, Ks_pad.data(), ldK,
                0.0f, Wc_pad.data(), ldK);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                CHUNK_C, Dv, CHUNK_C,
                1.0f, T_pad.data(), ldC, V_pad.data(), ldV,
                0.0f, Uc_pad.data(), ldV);
#pragma clang diagnostic pop

    out.Wc.resize((size_t)CHUNK_C * Dk);
    out.Uc.resize((size_t)CHUNK_C * Dv);
    unpack_padded(Wc_pad.data(), out.Wc.data(), CHUNK_C, Dk, ldK);
    unpack_padded(Uc_pad.data(), out.Uc.data(), CHUNK_C, Dv, ldV);
}

static void stage2_wy_amx(const ChunkInputs &inp, const DecayTables &dt, ChunkOutputs &out) {
    const int Dk = inp.Dk, Dv = inp.Dv;
    const int ldC = amx_safe_ld(CHUNK_C);
    const int ldK = amx_safe_ld(Dk);
    const int ldV = amx_safe_ld(Dv);

    std::vector<float> Wc_pad((size_t)CHUNK_C * ldK), S0_pad((size_t)Dk * ldV);
    std::vector<float> WcS0_pad((size_t)CHUNK_C * ldV, 0.0f);
    pack_padded(out.Wc.data(), Wc_pad.data(), CHUNK_C, Dk, ldK);
    pack_padded(inp.S0.data(), S0_pad.data(), Dk, Dv, ldV);

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                CHUNK_C, Dv, Dk,
                1.0f, Wc_pad.data(), ldK, S0_pad.data(), ldV,
                0.0f, WcS0_pad.data(), ldV);
#pragma clang diagnostic pop

    out.Unew.resize((size_t)CHUNK_C * Dv);
    std::vector<float> Unew_pad((size_t)CHUNK_C * ldV, 0.0f);
    for (int i = 0; i < CHUNK_C; i++) {
        for (int j = 0; j < Dv; j++) {
            float u = out.Uc[(size_t)i * Dv + j] - WcS0_pad[(size_t)i * ldV + j];
            out.Unew[(size_t)i * Dv + j] = u;
            Unew_pad[(size_t)i * ldV + j] = u;
        }
    }

    std::vector<float> Kdec_pad((size_t)CHUNK_C * ldK, 0.0f);
    for (int t = 0; t < CHUNK_C; t++) {
        float w = dt.exp_Glast_minus_G[t];
        for (int d = 0; d < Dk; d++) {
            Kdec_pad[(size_t)t * ldK + d] = w * inp.K[(size_t)t * Dk + d];
        }
    }
    std::vector<float> dS_pad((size_t)Dk * ldV, 0.0f);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                Dk, Dv, CHUNK_C,
                1.0f, Kdec_pad.data(), ldK, Unew_pad.data(), ldV,
                0.0f, dS_pad.data(), ldV);
#pragma clang diagnostic pop

    out.Snext.resize((size_t)Dk * Dv);
    float eg_last = dt.expG[CHUNK_C - 1];
    for (int i = 0; i < Dk; i++) {
        for (int j = 0; j < Dv; j++) {
            out.Snext[(size_t)i * Dv + j] = fmaf(eg_last, inp.S0[(size_t)i * Dv + j], dS_pad[(size_t)i * ldV + j]);
        }
    }

    std::vector<float> Q_pad((size_t)CHUNK_C * ldK), Qdec_pad((size_t)CHUNK_C * ldK, 0.0f);
    std::vector<float> K_pad((size_t)CHUNK_C * ldK);
    pack_padded(inp.Q.data(), Q_pad.data(), CHUNK_C, Dk, ldK);
    pack_padded(inp.K.data(), K_pad.data(), CHUNK_C, Dk, ldK);
    for (int t = 0; t < CHUNK_C; t++) {
        float eg = dt.expG[t];
        for (int d = 0; d < Dk; d++) Qdec_pad[(size_t)t * ldK + d] = eg * inp.Q[(size_t)t * Dk + d];
    }

    std::vector<float> QS0_pad((size_t)CHUNK_C * ldV, 0.0f);
    std::vector<float> QKt_pad((size_t)CHUNK_C * ldC, 0.0f);
    std::vector<float> Mc_pad((size_t)CHUNK_C * ldC, 0.0f);
    std::vector<float> locO_pad((size_t)CHUNK_C * ldV, 0.0f);

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                CHUNK_C, Dv, Dk,
                1.0f, Qdec_pad.data(), ldK, S0_pad.data(), ldV,
                0.0f, QS0_pad.data(), ldV);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                CHUNK_C, CHUNK_C, Dk,
                1.0f, Q_pad.data(), ldK, K_pad.data(), ldK,
                0.0f, QKt_pad.data(), ldC);
#pragma clang diagnostic pop

    for (int i = 0; i < CHUNK_C; i++) {
        for (int j = 0; j <= i; j++) {
            Mc_pad[(size_t)i * ldC + j] = QKt_pad[(size_t)i * ldC + j] * dt.Gamma[i * CHUNK_C + j];
        }
    }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                CHUNK_C, Dv, CHUNK_C,
                1.0f, Mc_pad.data(), ldC, Unew_pad.data(), ldV,
                0.0f, locO_pad.data(), ldV);
#pragma clang diagnostic pop

    out.Oc.resize((size_t)CHUNK_C * Dv);
    for (int i = 0; i < CHUNK_C; i++) {
        for (int j = 0; j < Dv; j++) {
            out.Oc[(size_t)i * Dv + j] = QS0_pad[(size_t)i * ldV + j] + locO_pad[(size_t)i * ldV + j];
        }
    }
}

/* ---------- Metal Shader Source: Batched simdgroup_float8x8 Stage 2 ---------- */

static NSString *const kMetalSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct Stage2Params {
    uint Dk;
    uint Dv;
    uint n_batches;
    uint use_inshader_exp;
};

/*
 * Batched Stage 2 Kernel A: Computes Unew = Uc - Wc @ S0 and Snext = expG31 * S0 + Kdec^T @ Unew
 * Grid: threadgroups = (n_batches, 1, 1); threadsPerThreadgroup = (32 * 4, 1, 1) = 4 simdgroups (128 threads)
 * Uses exact sequential k=0,8,16,... simdgroup_float8x8 accumulation matching V017!
 */
kernel void stage2_unew_and_state(
    device const float *Wc      [[buffer(0)]], /* [B, 32, Dk] */
    device const float *Uc      [[buffer(1)]], /* [B, 32, Dv] */
    device const float *S0      [[buffer(2)]], /* [B, Dk, Dv] */
    device const float *K       [[buffer(3)]], /* [B, 32, Dk] */
    device const float *expG    [[buffer(4)]], /* [B, 32] */
    device const float *expG31m [[buffer(5)]], /* [B, 32] exp(G31 - G_t) */
    device const float *G_raw   [[buffer(6)]], /* [B, 32] raw cumulative G_t for in-shader exp mode */
    device float *Unew          [[buffer(7)]], /* [B, 32, Dv] */
    device float *Snext         [[buffer(8)]], /* [B, Dk, Dv] */
    constant Stage2Params &P    [[buffer(9)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]]
) {
    if (tg_id >= P.n_batches) return;
    const uint Dk = P.Dk;
    const uint Dv = P.Dv;
    const uint b = tg_id;

    device const float *Wc_b = Wc + b * 32 * Dk;
    device const float *Uc_b = Uc + b * 32 * Dv;
    device const float *S0_b = S0 + b * Dk * Dv;
    device const float *K_b  = K  + b * 32 * Dk;
    device const float *eG_b = expG + b * 32;
    device const float *eGm_b = expG31m + b * 32;
    device const float *Gr_b = G_raw + b * 32;
    device float *Unew_b = Unew + b * 32 * Dv;
    device float *Sn_b   = Snext + b * Dk * Dv;

    threadgroup float tmp_tile[4][64]; /* 1 x 8x8 tile per simdgroup */

    /* Phase 1: Unew[32, Dv] = Uc[32, Dv] - Wc[32, Dk] @ S0[Dk, Dv] */
    uint row_tile = sg_id * 8; /* 4 simdgroups cover rows 0..31 */
    for (uint col_tile = 0; col_tile < Dv; col_tile += 8) {
        simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
        for (uint k = 0; k < Dk; k += 8) {
            simdgroup_float8x8 a_mat, b_mat;
            simdgroup_load(a_mat, Wc_b + row_tile * Dk + k, Dk);
            simdgroup_load(b_mat, S0_b + k * Dv + col_tile, Dv);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }
        simdgroup_store(acc, tmp_tile[sg_id], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid & 31u;
        /* Each of 32 lanes writes 2 elements of the 8x8 tile */
        for (uint e = 0; e < 2; e++) {
            uint idx = lane + e * 32u;
            uint r = row_tile + (idx >> 3);
            uint c = col_tile + (idx & 7u);
            Unew_b[r * Dv + c] = Uc_b[r * Dv + c] - tmp_tile[sg_id][idx];
        }
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    /* Phase 2: Build Kdec[32, Dk] in threadgroup (32 * 128 * 4 = 16 KB max!) */
    threadgroup float Kdec_tg[32 * 128];
    float g31 = Gr_b[31];
    for (uint idx = tid; idx < 32u * Dk; idx += 128u) {
        uint t = idx / Dk;
        float w = P.use_inshader_exp ? precise::exp(g31 - Gr_b[t]) : eGm_b[t];
        Kdec_tg[idx] = w * K_b[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Phase 3: Snext[Dk, Dv] = exp(G31) * S0 + Kdec^T[Dk, 32] @ Unew[32, Dv] */
    float eg31 = P.use_inshader_exp ? precise::exp(g31) : eG_b[31];
    uint n_dk_tiles = Dk / 8;
    for (uint dt = sg_id; dt < n_dk_tiles; dt += 4) {
        uint r0 = dt * 8;
        for (uint c0 = 0; c0 < Dv; c0 += 8) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            for (uint k = 0; k < 32; k += 8) {
                simdgroup_float8x8 a_mat, b_mat;
                /* Load Kdec[k..k+7, r0..r0+7] transposed -> a_mat is Kdec^T[r0..r0+7, k..k+7] */
                simdgroup_load(a_mat, Kdec_tg + k * Dk + r0, Dk, ulong2(0, 0), true);
                simdgroup_load(b_mat, Unew_b + k * Dv + c0, Dv);
                simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
            }
            simdgroup_store(acc, tmp_tile[sg_id], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint lane = tid & 31u;
            for (uint e = 0; e < 2; e++) {
                uint idx = lane + e * 32u;
                uint r = r0 + (idx >> 3);
                uint c = c0 + (idx & 7u);
                Sn_b[r * Dv + c] = fma(eg31, S0_b[r * Dv + c], tmp_tile[sg_id][idx]);
            }
        }
    }
}

/*
 * Batched Stage 2 Kernel B: Computes Oc[32, Dv] = (diag(expG) Q) @ S0 + tril((Q @ K^T) * Gamma) @ Unew
 */
kernel void stage2_readout(
    device const float *Q       [[buffer(0)]], /* [B, 32, Dk] */
    device const float *K       [[buffer(1)]], /* [B, 32, Dk] */
    device const float *S0      [[buffer(2)]], /* [B, Dk, Dv] */
    device const float *Unew    [[buffer(3)]], /* [B, 32, Dv] */
    device const float *expG    [[buffer(4)]], /* [B, 32] */
    device const float *Gamma   [[buffer(5)]], /* [B, 32, 32] */
    device const float *G_raw   [[buffer(6)]], /* [B, 32] */
    device float *Oc            [[buffer(7)]], /* [B, 32, Dv] */
    constant Stage2Params &P    [[buffer(8)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]]
) {
    if (tg_id >= P.n_batches) return;
    const uint Dk = P.Dk;
    const uint Dv = P.Dv;
    const uint b = tg_id;

    device const float *Q_b   = Q + b * 32 * Dk;
    device const float *K_b   = K + b * 32 * Dk;
    device const float *S0_b  = S0 + b * Dk * Dv;
    device const float *Un_b  = Unew + b * 32 * Dv;
    device const float *eG_b  = expG + b * 32;
    device const float *Gam_b = Gamma + b * 32 * 32;
    device const float *Gr_b  = G_raw + b * 32;
    device float *Oc_b = Oc + b * 32 * Dv;

    threadgroup float Qdec_tg[32 * 128];
    threadgroup float Mc_tg[32 * 32];
    threadgroup float tmp_tile[4][64];

    for (uint idx = tid; idx < 32u * Dk; idx += 128u) {
        uint t = idx / Dk;
        float eg = P.use_inshader_exp ? precise::exp(Gr_b[t]) : eG_b[t];
        Qdec_tg[idx] = eg * Q_b[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Compute Mc_tg[32, 32] = tril((Q @ K^T) * Gamma) */
    uint row_tile = sg_id * 8;
    for (uint col_tile = 0; col_tile < 32; col_tile += 8) {
        simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
        for (uint k = 0; k < Dk; k += 8) {
            simdgroup_float8x8 a_mat, b_mat;
            simdgroup_load(a_mat, Q_b + row_tile * Dk + k, Dk);
            simdgroup_load(b_mat, K_b + col_tile * Dk + k, Dk, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }
        simdgroup_store(acc, tmp_tile[sg_id], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint lane = tid & 31u;
        for (uint e = 0; e < 2; e++) {
            uint idx = lane + e * 32u;
            uint r = row_tile + (idx >> 3);
            uint c = col_tile + (idx & 7u);
            float gam = 0.0f;
            if (r >= c) {
                gam = P.use_inshader_exp ? precise::exp(Gr_b[r] - Gr_b[c]) : Gam_b[r * 32 + c];
            }
            Mc_tg[r * 32 + c] = (r >= c) ? (tmp_tile[sg_id][idx] * gam) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Compute Oc = Qdec @ S0 + Mc_tg @ Unew */
    for (uint col_tile = 0; col_tile < Dv; col_tile += 8) {
        simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);
        for (uint k = 0; k < Dk; k += 8) {
            simdgroup_float8x8 a_mat, b_mat;
            simdgroup_load(a_mat, Qdec_tg + row_tile * Dk + k, Dk);
            simdgroup_load(b_mat, S0_b + k * Dv + col_tile, Dv);
            simdgroup_multiply_accumulate(acc1, a_mat, b_mat, acc1);
        }
        simdgroup_store(acc1, tmp_tile[sg_id], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float qs_val0, qs_val1;
        uint lane = tid & 31u;
        qs_val0 = tmp_tile[sg_id][lane];
        qs_val1 = tmp_tile[sg_id][lane + 32u];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc2 = simdgroup_float8x8(0.0f);
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 a_mat, b_mat;
            simdgroup_load(a_mat, Mc_tg + row_tile * 32 + k, 32);
            simdgroup_load(b_mat, Un_b + k * Dv + col_tile, Dv);
            simdgroup_multiply_accumulate(acc2, a_mat, b_mat, acc2);
        }
        simdgroup_store(acc2, tmp_tile[sg_id], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint idx0 = lane;
        uint idx1 = lane + 32u;
        Oc_b[(row_tile + (idx0 >> 3)) * Dv + col_tile + (idx0 & 7u)] = qs_val0 + tmp_tile[sg_id][idx0];
        Oc_b[(row_tile + (idx1 >> 3)) * Dv + col_tile + (idx1 & 7u)] = qs_val1 + tmp_tile[sg_id][idx1];
    }
}

/* Pure GPU ALU warmup kernel to lock GPUPH P6 (1296 MHz) cleanly */
kernel void p6_warmup_kernel(
    device float *out [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    float a = float(gid & 255u) * 0.001f + 1.0f;
    float b = 1.00001f;
    float c = 0.99999f;
    for (uint i = 0; i < 4096u; i++) {
        a = fma(a, b, c);
        c = fma(c, a, b);
    }
    out[gid] = a + c;
}
)";

struct Stage2ParamsHost {
    uint32_t Dk;
    uint32_t Dv;
    uint32_t n_batches;
    uint32_t use_inshader_exp;
};

struct ParityStats {
    int count;
    int bit_diffs;
    uint64_t max_ulp;
    double max_abs;
    double max_rel;
    int zero_flush_diffs; /* ref != 0 && test == 0 */
};

static ParityStats compare_f32(const std::vector<float> &ref, const std::vector<float> &test) {
    ParityStats st = { (int)ref.size(), 0, 0, 0.0, 0.0, 0 };
    for (size_t i = 0; i < ref.size(); i++) {
        float a = ref[i], b = test[i];
        if (f32_to_u32(a) != f32_to_u32(b)) st.bit_diffs++;
        uint64_t u = f32_ulp_dist(a, b);
        if (u > st.max_ulp) st.max_ulp = u;
        double da = fabs((double)a - (double)b);
        if (da > st.max_abs) st.max_abs = da;
        double denom = fabs((double)a);
        if (denom > 0.0) {
            double rel = da / denom;
            if (rel > st.max_rel) st.max_rel = rel;
        }
        if (a != 0.0f && b == 0.0f) st.zero_flush_diffs++;
    }
    return st;
}

static void compare_vs_fp64(const std::vector<double> &ref64, const std::vector<float> &test32,
                            double *max_abs_out, double *max_rel_out) {
    double ma = 0.0, mr = 0.0;
    for (size_t i = 0; i < ref64.size(); i++) {
        double da = fabs(ref64[i] - (double)test32[i]);
        if (da > ma) ma = da;
        double denom = fabs(ref64[i]) > 1e-12 ? fabs(ref64[i]) : 1.0;
        double dr = da / denom;
        if (dr > mr) mr = dr;
    }
    *max_abs_out = ma;
    *max_rel_out = mr;
}

/* Helper to run single-chunk Stage 2 on Metal */
static void run_metal_stage2_single(
    id<MTLDevice> dev, id<MTLCommandQueue> q,
    id<MTLComputePipelineState> psoA, id<MTLComputePipelineState> psoB,
    const ChunkInputs &inp, const DecayTables &dt,
    const ChunkOutputs &st1, ChunkOutputs &out, uint32_t use_inshader_exp)
{
    const int Dk = inp.Dk, Dv = inp.Dv;
    const size_t sz_Wc = (size_t)CHUNK_C * Dk * sizeof(float);
    const size_t sz_Uc = (size_t)CHUNK_C * Dv * sizeof(float);
    const size_t sz_S  = (size_t)Dk * Dv * sizeof(float);
    const size_t sz_32 = CHUNK_C * sizeof(float);
    const size_t sz_G  = CHUNK_C * CHUNK_C * sizeof(float);

    id<MTLBuffer> bWc   = [dev newBufferWithBytes:st1.Wc.data() length:sz_Wc options:MTLResourceStorageModeShared];
    id<MTLBuffer> bUc   = [dev newBufferWithBytes:st1.Uc.data() length:sz_Uc options:MTLResourceStorageModeShared];
    id<MTLBuffer> bS0   = [dev newBufferWithBytes:inp.S0.data() length:sz_S  options:MTLResourceStorageModeShared];
    id<MTLBuffer> bK    = [dev newBufferWithBytes:inp.K.data()  length:sz_Wc options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQ    = [dev newBufferWithBytes:inp.Q.data()  length:sz_Wc options:MTLResourceStorageModeShared];
    id<MTLBuffer> beG   = [dev newBufferWithBytes:dt.expG       length:sz_32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> beGm  = [dev newBufferWithBytes:dt.exp_Glast_minus_G length:sz_32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bGraw = [dev newBufferWithBytes:dt.G          length:sz_32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bGam  = [dev newBufferWithBytes:dt.Gamma      length:sz_G  options:MTLResourceStorageModeShared];
    id<MTLBuffer> bUnew = [dev newBufferWithLength:sz_Uc options:MTLResourceStorageModeShared];
    id<MTLBuffer> bSn   = [dev newBufferWithLength:sz_S  options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOc   = [dev newBufferWithLength:sz_Uc options:MTLResourceStorageModeShared];

    Stage2ParamsHost P = { (uint32_t)Dk, (uint32_t)Dv, 1u, use_inshader_exp };
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:psoA];
    [enc setBuffer:bWc offset:0 atIndex:0];
    [enc setBuffer:bUc offset:0 atIndex:1];
    [enc setBuffer:bS0 offset:0 atIndex:2];
    [enc setBuffer:bK offset:0 atIndex:3];
    [enc setBuffer:beG offset:0 atIndex:4];
    [enc setBuffer:beGm offset:0 atIndex:5];
    [enc setBuffer:bGraw offset:0 atIndex:6];
    [enc setBuffer:bUnew offset:0 atIndex:7];
    [enc setBuffer:bSn offset:0 atIndex:8];
    [enc setBytes:&P length:sizeof(P) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:psoB];
    [enc setBuffer:bQ offset:0 atIndex:0];
    [enc setBuffer:bK offset:0 atIndex:1];
    [enc setBuffer:bS0 offset:0 atIndex:2];
    [enc setBuffer:bUnew offset:0 atIndex:3];
    [enc setBuffer:beG offset:0 atIndex:4];
    [enc setBuffer:bGam offset:0 atIndex:5];
    [enc setBuffer:bGraw offset:0 atIndex:6];
    [enc setBuffer:bOc offset:0 atIndex:7];
    [enc setBytes:&P length:sizeof(P) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    out.T = st1.T;
    out.Wc = st1.Wc;
    out.Uc = st1.Uc;
    out.Unew.assign((const float *)bUnew.contents, (const float *)bUnew.contents + CHUNK_C * Dv);
    out.Snext.assign((const float *)bSn.contents, (const float *)bSn.contents + Dk * Dv);
    out.Oc.assign((const float *)bOc.contents, (const float *)bOc.contents + CHUNK_C * Dv);
}

/* ---------- Reusable N-Thread P-AMX Batched Stage 1 Pool (Atomic Generation Barrier, Zero usleep!) ---------- */

struct Stage1Slot {
    float *Wc_all;
    float *Uc_all;
    float *expG_all;
    float *expG31m_all;
    float *Gamma_all;
    float *Graw_all;
};

struct AmxPool {
    int n_threads;
    int B;
    int Dk;
    int Dv;
    const float *K_all;
    const float *V_all;
    const float *g_all;
    const float *beta_all;
    Stage1Slot *cur_slot;
    int cur_reps;
    std::atomic<int> ready;
    std::atomic<int> wave_gen;
    std::atomic<int> done_cnt;
    std::atomic<int> stop;
    std::vector<pthread_t> threads;
    struct WorkerArg { AmxPool *pool; int tid; };
    std::vector<WorkerArg> args;
};

static void run_amx_stage1_chunk_range(
    int start_b, int end_b, int Dk, int Dv,
    const float *K_all, const float *V_all, const float *g_all, const float *beta_all,
    const Stage1Slot &slot,
    std::vector<float> &K_pad, std::vector<float> &K_pad_b,
    std::vector<float> &Ks_pad, std::vector<float> &V_pad,
    std::vector<float> &GK_pad, std::vector<float> &T_pad,
    std::vector<float> &Wc_pad, std::vector<float> &Uc_pad
) {
    const int ldC = amx_safe_ld(CHUNK_C);
    const int ldK = amx_safe_ld(Dk);
    const int ldV = amx_safe_ld(Dv);
    float L[CHUNK_C * CHUNK_C];

    for (int b = start_b; b < end_b; b++) {
        const float *Kb = K_all + (size_t)b * CHUNK_C * Dk;
        const float *Vb = V_all + (size_t)b * CHUNK_C * Dv;
        const float *gb = g_all + (size_t)b * CHUNK_C;
        const float *bb = beta_all + (size_t)b * CHUNK_C;

        float *eGb = slot.expG_all + (size_t)b * CHUNK_C;
        float *eGmb = slot.expG31m_all + (size_t)b * CHUNK_C;
        float *Grb = slot.Graw_all + (size_t)b * CHUNK_C;
        float *Gamb = slot.Gamma_all + (size_t)b * CHUNK_C * CHUNK_C;

        float gsum = 0.0f;
        for (int i = 0; i < CHUNK_C; i++) {
            gsum += gb[i];
            Grb[i] = gsum;
            eGb[i] = expf(gsum);
        }
        float g31 = Grb[CHUNK_C - 1];
        memset(Gamb, 0, CHUNK_C * CHUNK_C * sizeof(float));
        for (int i = 0; i < CHUNK_C; i++) {
            eGmb[i] = expf(g31 - Grb[i]);
            Gamb[i * CHUNK_C + i] = 1.0f;
            for (int j = 0; j < i; j++) {
                Gamb[i * CHUNK_C + j] = expf(Grb[i] - Grb[j]);
            }
        }

        pack_padded(Kb, K_pad.data(), CHUNK_C, Dk, ldK);
        memcpy(K_pad_b.data(), K_pad.data(), K_pad.size() * sizeof(float));
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    CHUNK_C, CHUNK_C, Dk,
                    1.0f, K_pad.data(), ldK, K_pad_b.data(), ldK,
                    0.0f, GK_pad.data(), ldC);
#pragma clang diagnostic pop

        memset(L, 0, sizeof(L));
        for (int i = 1; i < CHUNK_C; i++) {
            float bi = bb[i];
            for (int j = 0; j < i; j++) {
                L[i * CHUNK_C + j] = bi * Gamb[i * CHUNK_C + j] * GK_pad[i * ldC + j];
            }
        }
        memset(T_pad.data(), 0, T_pad.size() * sizeof(float));
        for (int j = 0; j < CHUNK_C; j++) {
            T_pad[j * ldC + j] = bb[j];
            for (int i = j + 1; i < CHUNK_C; i++) {
                float acc = 0.0f;
                for (int p = j; p < i; p++) {
                    acc = fmaf(L[i * CHUNK_C + p], T_pad[p * ldC + j], acc);
                }
                T_pad[i * ldC + j] = -acc;
            }
        }

        memset(Ks_pad.data(), 0, Ks_pad.size() * sizeof(float));
        for (int i = 0; i < CHUNK_C; i++) {
            float eg = eGb[i];
            for (int d = 0; d < Dk; d++) Ks_pad[(size_t)i * ldK + d] = eg * Kb[(size_t)i * Dk + d];
        }
        pack_padded(Vb, V_pad.data(), CHUNK_C, Dv, ldV);

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    CHUNK_C, Dk, CHUNK_C,
                    1.0f, T_pad.data(), ldC, Ks_pad.data(), ldK,
                    0.0f, Wc_pad.data(), ldK);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    CHUNK_C, Dv, CHUNK_C,
                    1.0f, T_pad.data(), ldC, V_pad.data(), ldV,
                    0.0f, Uc_pad.data(), ldV);
#pragma clang diagnostic pop

        unpack_padded(Wc_pad.data(), slot.Wc_all + (size_t)b * CHUNK_C * Dk, CHUNK_C, Dk, ldK);
        unpack_padded(Uc_pad.data(), slot.Uc_all + (size_t)b * CHUNK_C * Dv, CHUNK_C, Dv, ldV);
    }
}

static void *amx_pool_worker_fn(void *arg) {
    AmxPool::WorkerArg *wa = (AmxPool::WorkerArg *)arg;
    AmxPool *p = wa->pool;
    const int tid = wa->tid;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    const int ldC = amx_safe_ld(CHUNK_C);
    const int ldK = amx_safe_ld(p->Dk);
    const int ldV = amx_safe_ld(p->Dv);
    std::vector<float> K_pad((size_t)CHUNK_C * ldK);
    std::vector<float> K_pad_b((size_t)CHUNK_C * ldK);
    std::vector<float> Ks_pad((size_t)CHUNK_C * ldK);
    std::vector<float> V_pad((size_t)CHUNK_C * ldV);
    std::vector<float> GK_pad((size_t)CHUNK_C * ldC);
    std::vector<float> T_pad((size_t)CHUNK_C * ldC);
    std::vector<float> Wc_pad((size_t)CHUNK_C * ldK);
    std::vector<float> Uc_pad((size_t)CHUNK_C * ldV);

    const int start_b = (tid * p->B) / p->n_threads;
    const int end_b   = ((tid + 1) * p->B) / p->n_threads;

    p->ready.fetch_add(1, std::memory_order_release);
    int my_gen = 0;
    while (true) {
        while (p->wave_gen.load(std::memory_order_acquire) == my_gen) {
            if (p->stop.load(std::memory_order_acquire)) return nullptr;
            __asm__ __volatile__("yield");
        }
        if (p->stop.load(std::memory_order_acquire)) return nullptr;
        my_gen = p->wave_gen.load(std::memory_order_acquire);
        const Stage1Slot slot = *p->cur_slot;
        const int reps = p->cur_reps;
        for (int r = 0; r < reps; r++) {
            run_amx_stage1_chunk_range(start_b, end_b, p->Dk, p->Dv,
                                       p->K_all, p->V_all, p->g_all, p->beta_all, slot,
                                       K_pad, K_pad_b, Ks_pad, V_pad, GK_pad, T_pad, Wc_pad, Uc_pad);
        }
        p->done_cnt.fetch_add(1, std::memory_order_release);
    }
    return nullptr;
}

static void amx_pool_init(AmxPool &p, int n_threads, int B, int Dk, int Dv,
                          const float *K_all, const float *V_all, const float *g_all, const float *beta_all) {
    p.n_threads = n_threads;
    p.B = B; p.Dk = Dk; p.Dv = Dv;
    p.K_all = K_all; p.V_all = V_all; p.g_all = g_all; p.beta_all = beta_all;
    p.cur_slot = nullptr;
    p.cur_reps = 1;
    p.ready.store(0, std::memory_order_relaxed);
    p.wave_gen.store(0, std::memory_order_relaxed);
    p.done_cnt.store(0, std::memory_order_relaxed);
    p.stop.store(0, std::memory_order_relaxed);
    p.threads.resize((size_t)n_threads);
    p.args.resize((size_t)n_threads);
    for (int t = 0; t < n_threads; t++) {
        p.args[(size_t)t] = { &p, t };
        pthread_create(&p.threads[(size_t)t], nullptr, amx_pool_worker_fn, &p.args[(size_t)t]);
    }
    while (p.ready.load(std::memory_order_acquire) < n_threads) {
        __asm__ __volatile__("yield");
    }
}

static void amx_pool_launch(AmxPool &p, Stage1Slot *slot, int reps) {
    p.cur_slot = slot;
    p.cur_reps = reps;
    p.done_cnt.store(0, std::memory_order_release);
    p.wave_gen.fetch_add(1, std::memory_order_release);
}

static void amx_pool_wait(AmxPool &p) {
    while (p.done_cnt.load(std::memory_order_acquire) < p.n_threads) {
        __asm__ __volatile__("yield");
    }
}

static void amx_pool_destroy(AmxPool &p) {
    p.stop.store(1, std::memory_order_release);
    p.wave_gen.fetch_add(1, std::memory_order_release);
    for (int t = 0; t < p.n_threads; t++) {
        pthread_join(p.threads[(size_t)t], nullptr);
    }
}

static void write_hex_array(FILE *fp, const char *key, const std::vector<float> &v, bool comma) {
    fprintf(fp, "      \"%s\": [", key);
    for (size_t i = 0; i < v.size(); i++) {
        if (i > 0) fprintf(fp, ",");
        fprintf(fp, "\"0x%08x\"", f32_to_u32(v[i]));
    }
    fprintf(fp, "]%s\n", comma ? "," : "");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string out_dir = "data";
        if (argc > 1) out_dir = argv[1];

        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "ERROR: No Metal device found.\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe; /* Strictly preserve IEEE-754 FMA semantics */
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalSource options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "ERROR: Metal compile failed: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLComputePipelineState> psoA = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stage2_unew_and_state"] error:&err];
        id<MTLComputePipelineState> psoB = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stage2_readout"] error:&err];
        id<MTLComputePipelineState> psoWarm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"p6_warmup_kernel"] error:&err];
        if (!psoA || !psoB || !psoWarm) {
            fprintf(stderr, "ERROR: Pipeline creation failed.\n");
            return 1;
        }

        m1max_sense_ctx_t *sense = m1max_sense_create();
        uint64_t cntfrq = m1max_read_cntfrq();

        /* =====================================================================
         * EXPERIMENT 1: 6-Regime Cross-Engine Parity + Deterministic JSON Vectors
         * ===================================================================== */
        struct RegimeSpec { const char *name; uint64_t seed; int Dk; int Dv; int kind; bool full_hex; };
        RegimeSpec regimes[] = {
            {"dory_beta01",        0xD0410001ULL,  64,  32, 0, true},
            {"householder_beta02", 0xD0410002ULL,  64,  32, 1, false},
            {"double_hh_lip075",   0xD0410003ULL,  64,  32, 2, true},
            {"rank_deficient_k",   0xD0410004ULL,  64,  32, 3, false},
            {"gen128_beta01",      0xD0410005ULL, 128, 128, 0, false},
            {"gen128_beta02",      0xD0410006ULL, 128, 128, 1, false},
        };

        std::string parity_csv_path = out_dir + "/householder_wy_parity.csv";
        std::string vec_json_path   = out_dir + "/householder_wy_sm86_vectors.json";
        FILE *fp_par = fopen(parity_csv_path.c_str(), "w");
        FILE *fp_vec = fopen(vec_json_path.c_str(), "w");
        if (!fp_par || !fp_vec) {
            fprintf(stderr, "ERROR: Failed to open output files in %s\n", out_dir.c_str());
            return 1;
        }

        fprintf(fp_par, "regime,Dk,Dv,stage_cmp,tensor,count,bit_diffs,max_ulp,max_abs_diff,max_abs_vs_fp64,max_rel_vs_fp64\n");
        fprintf(fp_vec, "{\n");
        fprintf(fp_vec, "  \"schema\": \"householder_delta_c32_fp32_wy_v1\",\n");
        fprintf(fp_vec, "  \"hardware\": \"Apple M1 Max (MacBookPro18,2, 8P+2E, 32c Metal GPU, 2P-AMX)\",\n");
        fprintf(fp_vec, "  \"chunk_size\": 32,\n");
        fprintf(fp_vec, "  \"vectors\": [\n");

        const int n_reg = (int)(sizeof(regimes) / sizeof(regimes[0]));
        for (int ri = 0; ri < n_reg; ri++) {
            ChunkInputs inp = generate_regime(regimes[ri].name, regimes[ri].seed, regimes[ri].Dk, regimes[ri].Dv, regimes[ri].kind);
            DecayTables dt = build_decay_tables(inp.g);

            ChunkOutputsF64 ref64 = run_seq_fp64(inp);
            ChunkOutputs out_fma, out_amx, out_mtl_from_fma, out_mtl_shared_exp, out_mtl_inshader_exp;

            stage1_wy_fmaf(inp, dt, out_fma);
            stage2_wy_fmaf(inp, dt, out_fma);

            stage1_wy_amx(inp, dt, out_amx);
            stage2_wy_amx(inp, dt, out_amx);

            /* Pure Stage-2 Metal vs scalar fmaf() parity (fed exact Stage-1 fmaf inputs) */
            run_metal_stage2_single(dev, queue, psoA, psoB, inp, dt, out_fma, out_mtl_from_fma, 0u);
            /* Heterogeneous: AMX Stage 1 -> Metal Stage 2 (shared expf table vs in-shader precise::exp) */
            run_metal_stage2_single(dev, queue, psoA, psoB, inp, dt, out_amx, out_mtl_shared_exp, 0u);
            run_metal_stage2_single(dev, queue, psoA, psoB, inp, dt, out_amx, out_mtl_inshader_exp, 1u);

            double ma_s64 = 0, mr_s64 = 0, ma_o64 = 0, mr_o64 = 0;
            compare_vs_fp64(ref64.Snext, out_fma.Snext, &ma_s64, &mr_s64);
            compare_vs_fp64(ref64.Oc, out_fma.Oc, &ma_o64, &mr_o64);

            auto log_cmp = [&](const char *cmp_name, const char *tname,
                               const std::vector<float> &a, const std::vector<float> &b,
                               double m64_a, double m64_r) {
                ParityStats ps = compare_f32(a, b);
                fprintf(fp_par, "%s,%d,%d,%s,%s,%d,%d,%llu,%.9e,%.9e,%.9e\n",
                        regimes[ri].name, inp.Dk, inp.Dv, cmp_name, tname,
                        ps.count, ps.bit_diffs, (unsigned long long)ps.max_ulp,
                        ps.max_abs, m64_a, m64_r);
            };

            log_cmp("amx_vs_fmaf", "T",     out_fma.T,     out_amx.T,     0.0, 0.0);
            log_cmp("amx_vs_fmaf", "Wc",    out_fma.Wc,    out_amx.Wc,    0.0, 0.0);
            log_cmp("amx_vs_fmaf", "Uc",    out_fma.Uc,    out_amx.Uc,    0.0, 0.0);
            log_cmp("amx_vs_fmaf", "Unew",  out_fma.Unew,  out_amx.Unew,  0.0, 0.0);
            log_cmp("amx_vs_fmaf", "Snext", out_fma.Snext, out_amx.Snext, ma_s64, mr_s64);
            log_cmp("amx_vs_fmaf", "Oc",    out_fma.Oc,    out_amx.Oc,    ma_o64, mr_o64);

            /* Record Accelerate SSYRK alias trap (A == B) explicitly for Dk = 128 */
            if (inp.Dk == 128) {
                ChunkOutputs out_alias;
                stage1_wy_amx(inp, dt, out_alias, true);
                stage2_wy_amx(inp, dt, out_alias);
                log_cmp("amx_ssyrk_alias_trap_vs_fmaf", "T",     out_fma.T,     out_alias.T,     0.0, 0.0);
                log_cmp("amx_ssyrk_alias_trap_vs_fmaf", "Snext", out_fma.Snext, out_alias.Snext, ma_s64, mr_s64);
                log_cmp("amx_ssyrk_alias_trap_vs_fmaf", "Oc",    out_fma.Oc,    out_alias.Oc,    ma_o64, mr_o64);
            }

            double mf_ma_s = 0, mf_mr_s = 0, mf_ma_o = 0, mf_mr_o = 0;
            compare_vs_fp64(ref64.Snext, out_mtl_from_fma.Snext, &mf_ma_s, &mf_mr_s);
            compare_vs_fp64(ref64.Oc, out_mtl_from_fma.Oc, &mf_ma_o, &mf_mr_o);
            log_cmp("metal_stage2_from_fmaf_vs_fmaf", "Unew",  out_fma.Unew,  out_mtl_from_fma.Unew,  0.0, 0.0);
            log_cmp("metal_stage2_from_fmaf_vs_fmaf", "Snext", out_fma.Snext, out_mtl_from_fma.Snext, mf_ma_s, mf_mr_s);
            log_cmp("metal_stage2_from_fmaf_vs_fmaf", "Oc",    out_fma.Oc,    out_mtl_from_fma.Oc,    mf_ma_o, mf_mr_o);

            double mtl_ma_s = 0, mtl_mr_s = 0, mtl_ma_o = 0, mtl_mr_o = 0;
            compare_vs_fp64(ref64.Snext, out_mtl_shared_exp.Snext, &mtl_ma_s, &mtl_mr_s);
            compare_vs_fp64(ref64.Oc, out_mtl_shared_exp.Oc, &mtl_ma_o, &mtl_mr_o);
            log_cmp("hetero_metal_sharedexp_vs_fmaf", "Unew",  out_fma.Unew,  out_mtl_shared_exp.Unew,  0.0, 0.0);
            log_cmp("hetero_metal_sharedexp_vs_fmaf", "Snext", out_fma.Snext, out_mtl_shared_exp.Snext, mtl_ma_s, mtl_mr_s);
            log_cmp("hetero_metal_sharedexp_vs_fmaf", "Oc",    out_fma.Oc,    out_mtl_shared_exp.Oc,    mtl_ma_o, mtl_mr_o);

            ParityStats p_mf_s = compare_f32(out_fma.Snext, out_mtl_from_fma.Snext);
            ParityStats p_mf_o = compare_f32(out_fma.Oc,    out_mtl_from_fma.Oc);
            printf("  -> Pure Metal Stage2 (from fmaf S1) vs fmaf: S=%d/%lluU, O=%d/%lluU\n",
                   p_mf_s.bit_diffs, (unsigned long long)p_mf_s.max_ulp,
                   p_mf_o.bit_diffs, (unsigned long long)p_mf_o.max_ulp);

            double mtl2_ma_s = 0, mtl2_mr_s = 0, mtl2_ma_o = 0, mtl2_mr_o = 0;
            compare_vs_fp64(ref64.Snext, out_mtl_inshader_exp.Snext, &mtl2_ma_s, &mtl2_mr_s);
            compare_vs_fp64(ref64.Oc, out_mtl_inshader_exp.Oc, &mtl2_ma_o, &mtl2_mr_o);
            log_cmp("hetero_metal_inshaderexp_vs_fmaf", "Unew",  out_fma.Unew,  out_mtl_inshader_exp.Unew,  0.0, 0.0);
            log_cmp("hetero_metal_inshaderexp_vs_fmaf", "Snext", out_fma.Snext, out_mtl_inshader_exp.Snext, mtl2_ma_s, mtl2_mr_s);
            log_cmp("hetero_metal_inshaderexp_vs_fmaf", "Oc",    out_fma.Oc,    out_mtl_inshader_exp.Oc,    mtl2_ma_o, mtl2_mr_o);

            ParityStats p_amx_s = compare_f32(out_fma.Snext, out_amx.Snext);
            ParityStats p_amx_o = compare_f32(out_fma.Oc, out_amx.Oc);
            ParityStats p_mtl_s = compare_f32(out_fma.Snext, out_mtl_shared_exp.Snext);
            ParityStats p_mtl_o = compare_f32(out_fma.Oc, out_mtl_shared_exp.Oc);
            ParityStats p_mtl2_o = compare_f32(out_fma.Oc, out_mtl_inshader_exp.Oc);
            printf("[Parity %-18s %3dx%-3d] wy_vs_fp64(S=%.2e,O=%.2e) | AMX_vs_fmaf(S:%d/%lluU, O:%d/%lluU) | MtlShared(S:%d/%lluU, O:%d/%lluU) | MtlExp(O:%d/%lluU)\n",
                   regimes[ri].name, inp.Dk, inp.Dv, ma_s64, ma_o64,
                   p_amx_s.bit_diffs, (unsigned long long)p_amx_s.max_ulp,
                   p_amx_o.bit_diffs, (unsigned long long)p_amx_o.max_ulp,
                   p_mtl_s.bit_diffs, (unsigned long long)p_mtl_s.max_ulp,
                   p_mtl_o.bit_diffs, (unsigned long long)p_mtl_o.max_ulp,
                   p_mtl2_o.bit_diffs, (unsigned long long)p_mtl2_o.max_ulp);

            /* Write deterministic JSON test vector */
            fprintf(fp_vec, "    {\n");
            fprintf(fp_vec, "      \"regime\": \"%s\",\n", regimes[ri].name);
            fprintf(fp_vec, "      \"seed\": \"0x%016llx\",\n", (unsigned long long)regimes[ri].seed);
            fprintf(fp_vec, "      \"Dk\": %d, \"Dv\": %d, \"C\": 32,\n", inp.Dk, inp.Dv);
            fprintf(fp_vec, "      \"has_full_hex\": %s,\n", regimes[ri].full_hex ? "true" : "false");
            fprintf(fp_vec, "      \"fp64_max_abs_err_Snext\": %.12e,\n", ma_s64);
            fprintf(fp_vec, "      \"fp64_max_abs_err_Oc\": %.12e,\n", ma_o64);
            fprintf(fp_vec, "      \"amx_vs_fmaf_Snext_bit_diffs\": %d, \"amx_vs_fmaf_Snext_max_ulp\": %llu,\n",
                    p_amx_s.bit_diffs, (unsigned long long)p_amx_s.max_ulp);
            fprintf(fp_vec, "      \"amx_vs_fmaf_Oc_bit_diffs\": %d, \"amx_vs_fmaf_Oc_max_ulp\": %llu,\n",
                    p_amx_o.bit_diffs, (unsigned long long)p_amx_o.max_ulp);
            fprintf(fp_vec, "      \"metal_sharedexp_vs_fmaf_Snext_bit_diffs\": %d, \"metal_sharedexp_vs_fmaf_Snext_max_ulp\": %llu,\n",
                    p_mtl_s.bit_diffs, (unsigned long long)p_mtl_s.max_ulp);
            fprintf(fp_vec, "      \"metal_sharedexp_vs_fmaf_Oc_bit_diffs\": %d, \"metal_sharedexp_vs_fmaf_Oc_max_ulp\": %llu,\n",
                    p_mtl_o.bit_diffs, (unsigned long long)p_mtl_o.max_ulp);
            fprintf(fp_vec, "      \"sha256_f32le\": {\n");
            fprintf(fp_vec, "        \"T\": \"%s\",\n", sha256_bytes_hex(out_fma.T.data(), out_fma.T.size()*4).c_str());
            fprintf(fp_vec, "        \"Wc\": \"%s\",\n", sha256_bytes_hex(out_fma.Wc.data(), out_fma.Wc.size()*4).c_str());
            fprintf(fp_vec, "        \"Uc\": \"%s\",\n", sha256_bytes_hex(out_fma.Uc.data(), out_fma.Uc.size()*4).c_str());
            fprintf(fp_vec, "        \"Unew\": \"%s\",\n", sha256_bytes_hex(out_fma.Unew.data(), out_fma.Unew.size()*4).c_str());
            fprintf(fp_vec, "        \"Snext_fmaf\": \"%s\",\n", sha256_bytes_hex(out_fma.Snext.data(), out_fma.Snext.size()*4).c_str());
            fprintf(fp_vec, "        \"Snext_amx\": \"%s\",\n", sha256_bytes_hex(out_amx.Snext.data(), out_amx.Snext.size()*4).c_str());
            fprintf(fp_vec, "        \"Snext_metal\": \"%s\",\n", sha256_bytes_hex(out_mtl_shared_exp.Snext.data(), out_mtl_shared_exp.Snext.size()*4).c_str());
            fprintf(fp_vec, "        \"Oc_fmaf\": \"%s\",\n", sha256_bytes_hex(out_fma.Oc.data(), out_fma.Oc.size()*4).c_str());
            fprintf(fp_vec, "        \"Oc_amx\": \"%s\",\n", sha256_bytes_hex(out_amx.Oc.data(), out_amx.Oc.size()*4).c_str());
            fprintf(fp_vec, "        \"Oc_metal\": \"%s\"\n", sha256_bytes_hex(out_mtl_shared_exp.Oc.data(), out_mtl_shared_exp.Oc.size()*4).c_str());
            fprintf(fp_vec, "      }%s\n", regimes[ri].full_hex ? "," : "");
            if (regimes[ri].full_hex) {
                write_hex_array(fp_vec, "Q_hex", inp.Q, true);
                write_hex_array(fp_vec, "K_hex", inp.K, true);
                write_hex_array(fp_vec, "V_hex", inp.V, true);
                write_hex_array(fp_vec, "S0_hex", inp.S0, true);
                write_hex_array(fp_vec, "g_hex", inp.g, true);
                write_hex_array(fp_vec, "beta_hex", inp.beta, true);
                write_hex_array(fp_vec, "T_hex", out_fma.T, true);
                write_hex_array(fp_vec, "Wc_hex", out_fma.Wc, true);
                write_hex_array(fp_vec, "Uc_hex", out_fma.Uc, true);
                write_hex_array(fp_vec, "Unew_hex", out_fma.Unew, true);
                write_hex_array(fp_vec, "Snext_hex", out_fma.Snext, true);
                write_hex_array(fp_vec, "Oc_hex", out_fma.Oc, false);
            }
            fprintf(fp_vec, "    }%s\n", (ri + 1 < n_reg) ? "," : "");
        }
        fprintf(fp_vec, "  ]\n}\n");
        fclose(fp_par);
        fclose(fp_vec);

        /* =====================================================================
         * EXPERIMENT 2: Mandatory Metal FP32 DAZ/FTZ Near-Zero Decay-Gate Audit
         * ===================================================================== */
        std::string daz_csv_path = out_dir + "/householder_daz_ftz_audit.csv";
        FILE *fp_daz = fopen(daz_csv_path.c_str(), "w");
        if (!fp_daz) return 1;
        fprintf(fp_daz, "sweep_mode,g_param,G31,exp_G31_hex,state_scale,v_scale,amx_vs_fmaf_bit_diffs,amx_vs_fmaf_max_ulp,metal_sharedexp_S_bit_diffs,metal_sharedexp_S_max_ulp,metal_sharedexp_S_zero_flushes,metal_sharedexp_S_max_rel,metal_sharedexp_O_bit_diffs,metal_sharedexp_O_max_ulp,metal_inshader_S_bit_diffs,metal_inshader_S_max_ulp,metal_inshader_O_bit_diffs,metal_inshader_O_max_ulp\n");

        /* Sweep both the exact #77 required g_t values AND fine boundary values around -87.3365 and -87.3365/32 */
        static const double g_sweep_full[] = {
            0.0, -1e-6, -1.0, -2.0, -2.5, -2.729, -2.75, -3.0, -20.0,
            -40.0, -50.0, -55.0, -60.0, -65.0, -70.0, -75.0, -80.0, -85.0,
            -87.0, -87.33, -87.3365, -87.34, -88.0, -95.0, -103.28, -120.0
        };
        const int n_gs = (int)(sizeof(g_sweep_full) / sizeof(g_sweep_full[0]));

        struct SweepCfg { const char *mode; bool uniform_g; float state_scale; float v_scale; };
        SweepCfg scfgs[] = {
            {"uniform_per_token_g",        true,  1.0f,  1.0f},
            {"chunk_G_unit_state_v1",      false, 1.0f,  1.0f},
            {"chunk_G_unit_state_v0",      false, 1.0f,  0.0f},
            {"chunk_G_large_1e6_daz_trap", false, 1e6f,  0.0f},
            {"chunk_G_small_1e-4_ftz_trap",false, 1e-4f, 0.0f},
        };

        ChunkInputs base_daz = generate_regime("daz_base", 0xDA2F7200ULL, 64, 32, 0);
        for (size_t si = 0; si < sizeof(scfgs) / sizeof(scfgs[0]); si++) {
            for (int gi = 0; gi < n_gs; gi++) {
                double gp = g_sweep_full[gi];
                /* Only run the 2.x per-token fine points on uniform_per_token_g */
                if (!scfgs[si].uniform_g && (gp == -2.0 || gp == -2.5 || gp == -2.729 || gp == -2.75 || gp == -3.0)) {
                    continue;
                }
                ChunkInputs inp = base_daz;
                for (int t = 0; t < CHUNK_C; t++) {
                    if (scfgs[si].uniform_g) {
                        inp.g[t] = (float)gp;
                    } else {
                        inp.g[t] = (t == 0) ? (float)gp : 0.0f;
                    }
                }
                for (size_t i = 0; i < inp.S0.size(); i++) inp.S0[i] *= scfgs[si].state_scale;
                for (size_t i = 0; i < inp.V.size(); i++) inp.V[i] *= scfgs[si].v_scale;

                DecayTables dt = build_decay_tables(inp.g);
                ChunkOutputs o_fma, o_amx, o_mtl_sh, o_mtl_in;
                stage1_wy_fmaf(inp, dt, o_fma);
                stage2_wy_fmaf(inp, dt, o_fma);
                stage1_wy_amx(inp, dt, o_amx);
                stage2_wy_amx(inp, dt, o_amx);
                run_metal_stage2_single(dev, queue, psoA, psoB, inp, dt, o_amx, o_mtl_sh, 0u);
                run_metal_stage2_single(dev, queue, psoA, psoB, inp, dt, o_amx, o_mtl_in, 1u);

                ParityStats pa_s = compare_f32(o_fma.Snext, o_amx.Snext);
                ParityStats pm_s = compare_f32(o_fma.Snext, o_mtl_sh.Snext);
                ParityStats pm_o = compare_f32(o_fma.Oc,    o_mtl_sh.Oc);
                ParityStats pi_s = compare_f32(o_fma.Snext, o_mtl_in.Snext);
                ParityStats pi_o = compare_f32(o_fma.Oc,    o_mtl_in.Oc);

                fprintf(fp_daz, "%s,%.6g,%.6g,0x%08x,%.3g,%.3g,%d,%llu,%d,%llu,%d,%.6e,%d,%llu,%d,%llu,%d,%llu\n",
                        scfgs[si].mode, gp, (double)dt.G[CHUNK_C - 1], f32_to_u32(dt.expG[CHUNK_C - 1]),
                        (double)scfgs[si].state_scale, (double)scfgs[si].v_scale,
                        pa_s.bit_diffs, (unsigned long long)pa_s.max_ulp,
                        pm_s.bit_diffs, (unsigned long long)pm_s.max_ulp, pm_s.zero_flush_diffs, pm_s.max_rel,
                        pm_o.bit_diffs, (unsigned long long)pm_o.max_ulp,
                        pi_s.bit_diffs, (unsigned long long)pi_s.max_ulp,
                        pi_o.bit_diffs, (unsigned long long)pi_o.max_ulp);

                if (pm_s.bit_diffs > 0 || gp == -80.0 || gp == -87.3365 || gp == -88.0 || gp == -103.28) {
                    printf("[DAZ/FTZ %-26s g=%-8.4g G31=%-8.4g] AMX_bd=%d | MtlSh_S: bd=%d ulp=%llu zflush=%d rel=%.2e | MtlSh_O: bd=%d ulp=%llu\n",
                           scfgs[si].mode, gp, (double)dt.G[CHUNK_C - 1], pa_s.bit_diffs,
                           pm_s.bit_diffs, (unsigned long long)pm_s.max_ulp, pm_s.zero_flush_diffs, pm_s.max_rel,
                           pm_o.bit_diffs, (unsigned long long)pm_o.max_ulp);
                }
            }
        }
        fclose(fp_daz);

        /* =====================================================================
         * EXPERIMENT 3: Pipelined Heterogeneous Performance + V020 Telemetry
         *   Config A: Dory-2.0-4B GDP (Hv=96, Dk=64, Dv=32, T=4096 -> 12,288 chunks)
         *   Config B: General Chunked (Hv=32, Dk=128, Dv=128, T=4096 -> 4,096 chunks)
         *   Note (SimplifiedModelScope): Stage 2 benchmarks B parallel batched chunks
         *   (not a 128-step sequential state chain per head).
         *   Five clean modes per config:
         *     1) stage1_2p_amx_solo               (2 P-threads, 3 waves)
         *     2) stage1_8p_amx_solo               (8 P-threads, 12 waves)
         *     3) stage2_metal_p6_solo             (32c Metal pipelined, locked GPUPH P6)
         *     4) braided_1to1_8pamx_metal         (TRUE 1:1 causal double-buffered pipeline:
         *                                          12 waves 8P-AMX S1 <-> 12 waves 32c Metal S2)
         *     5) concurrent_hw_noninterference_p6 (2P-AMX 3 waves concurrent under locked-P6 Metal)
         * ===================================================================== */
        std::string perf_csv_path = out_dir + "/householder_wy_perf_v020.csv";
        FILE *fp_perf = fopen(perf_csv_path.c_str(), "w");
        if (!fp_perf) return 1;
        fprintf(fp_perf, "config,mode,Dk,Dv,n_chunks,stage1_chunks,stage2_chunks,total_tokens,iters,wall_ms,us_per_chunk,tok_per_s,eff_tflops,eff_dram_gb_s,ior_gfx_dcs_rd_mb,ior_gfx_dcs_wr_mb,ior_cpu_dcs_rd_mb,ior_cpu_dcs_wr_mb,ior_tot_dcs_mb,ior_group13_slc_hit,ior_gpu_avg_w,ior_gpu_mj_per_chunk,ior_gpu_tok_per_j,ior_gpuph_weighted_mhz,ior_gpuph_duty,ior_gpuph_p6_frac,ior_gpuph_p6_locked\n");

        struct PerfCfg { const char *name; int Dk; int Dv; int n_chunks; int n_cbs; int n_braid_waves; };
        PerfCfg pcfgs[] = {
            {"dory_64x32_hv96_T4096",   64,  32, 12288, 22, 12},
            {"gen_128x128_hv32_T4096", 128, 128,  4096, 12, 12},
        };

        id<MTLBuffer> warmBuf = [dev newBufferWithLength:262144 * sizeof(float) options:MTLResourceStorageModePrivate];

        auto warm_gpu_p6 = [&](int n_warm) {
            NSMutableArray<id<MTLCommandBuffer>> *warm_cbs = [NSMutableArray array];
            for (int w = 0; w < n_warm; w++) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoWarm];
                [enc setBuffer:warmBuf offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [warm_cbs addObject:cb];
            }
            [[warm_cbs lastObject] waitUntilCompleted];
        };

        for (size_t ci = 0; ci < sizeof(pcfgs) / sizeof(pcfgs[0]); ci++) {
            const int Dk = pcfgs[ci].Dk;
            const int Dv = pcfgs[ci].Dv;
            const int B  = pcfgs[ci].n_chunks;
            const int NCB = pcfgs[ci].n_cbs;
            const int N_BRAID = pcfgs[ci].n_braid_waves;

            /* FLOPs per chunk (C=32):
             * Stage 1: K@K^T (2*32*32*Dk) + solve (~32^3/3) + T@Ks (2*32*32*Dk) + T@V (2*32*32*Dv)
             * Stage 2: Wc@S0 (2*32*Dk*Dv) + Kdec^T@Unew (2*32*Dk*Dv) + Qdec@S0 (2*32*Dk*Dv) + Q@K^T (2*32*32*Dk) + Mc@Unew (2*32*32*Dv)
             */
            const double flops_s1 = 4.0 * 32.0 * 32.0 * Dk + 2.0 * 32.0 * 32.0 * Dv + (32.0 * 32.0 * 32.0 / 3.0);
            const double flops_s2 = 6.0 * 32.0 * Dk * Dv + 2.0 * 32.0 * 32.0 * Dk + 2.0 * 32.0 * 32.0 * Dv;
            const double flops_tot = flops_s1 + flops_s2;

            /* Allocate shared UMA buffers + ping-pong slot 0 & slot 1 staging buffers */
            const size_t sz_K = (size_t)B * CHUNK_C * Dk * sizeof(float);
            const size_t sz_V = (size_t)B * CHUNK_C * Dv * sizeof(float);
            const size_t sz_S = (size_t)B * Dk * Dv * sizeof(float);
            const size_t sz_g = (size_t)B * CHUNK_C * sizeof(float);
            const size_t sz_Gam = (size_t)B * CHUNK_C * CHUNK_C * sizeof(float);

            id<MTLBuffer> bQ    = [dev newBufferWithLength:sz_K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bK    = [dev newBufferWithLength:sz_K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bV    = [dev newBufferWithLength:sz_V options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS0   = [dev newBufferWithLength:sz_S options:MTLResourceStorageModeShared];
            id<MTLBuffer> bUnew = [dev newBufferWithLength:sz_V options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSn   = [dev newBufferWithLength:sz_S options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOc   = [dev newBufferWithLength:sz_V options:MTLResourceStorageModeShared];

            id<MTLBuffer> bWc[2], bUc[2], beG[2], beGm[2], bGraw[2], bGam[2];
            Stage1Slot slots[2];
            for (int s = 0; s < 2; s++) {
                bWc[s]   = [dev newBufferWithLength:sz_K   options:MTLResourceStorageModeShared];
                bUc[s]   = [dev newBufferWithLength:sz_V   options:MTLResourceStorageModeShared];
                beG[s]   = [dev newBufferWithLength:sz_g   options:MTLResourceStorageModeShared];
                beGm[s]  = [dev newBufferWithLength:sz_g   options:MTLResourceStorageModeShared];
                bGraw[s] = [dev newBufferWithLength:sz_g   options:MTLResourceStorageModeShared];
                bGam[s]  = [dev newBufferWithLength:sz_Gam options:MTLResourceStorageModeShared];
                slots[s] = {
                    (float *)bWc[s].contents, (float *)bUc[s].contents,
                    (float *)beG[s].contents, (float *)beGm[s].contents,
                    (float *)bGam[s].contents, (float *)bGraw[s].contents
                };
            }

            std::vector<float> g_all((size_t)B * CHUNK_C, -0.05f);
            std::vector<float> beta_all((size_t)B * CHUNK_C, 0.75f);

            ChunkInputs seed_c = generate_regime("perf_seed", 0xBEEF0000ULL + ci, Dk, Dv, 0);
            float *pQ = (float *)bQ.contents, *pK = (float *)bK.contents;
            float *pV = (float *)bV.contents, *pS0 = (float *)bS0.contents;
            for (int b = 0; b < B; b++) {
                memcpy(pQ + (size_t)b * CHUNK_C * Dk, seed_c.Q.data(), (size_t)CHUNK_C * Dk * sizeof(float));
                memcpy(pK + (size_t)b * CHUNK_C * Dk, seed_c.K.data(), (size_t)CHUNK_C * Dk * sizeof(float));
                memcpy(pV + (size_t)b * CHUNK_C * Dv, seed_c.V.data(), (size_t)CHUNK_C * Dv * sizeof(float));
                memcpy(pS0 + (size_t)b * Dk * Dv,     seed_c.S0.data(), (size_t)Dk * Dv * sizeof(float));
                memcpy(g_all.data() + (size_t)b * CHUNK_C, seed_c.g.data(), CHUNK_C * sizeof(float));
                memcpy(beta_all.data() + (size_t)b * CHUNK_C, seed_c.beta.data(), CHUNK_C * sizeof(float));
            }

            Stage2ParamsHost P = { (uint32_t)Dk, (uint32_t)Dv, (uint32_t)B, 0u };
            auto commit_stage2_cb = [&](int slot_idx) -> id<MTLCommandBuffer> {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoA];
                [enc setBuffer:bWc[slot_idx]   offset:0 atIndex:0];
                [enc setBuffer:bUc[slot_idx]   offset:0 atIndex:1];
                [enc setBuffer:bS0             offset:0 atIndex:2];
                [enc setBuffer:bK              offset:0 atIndex:3];
                [enc setBuffer:beG[slot_idx]   offset:0 atIndex:4];
                [enc setBuffer:beGm[slot_idx]  offset:0 atIndex:5];
                [enc setBuffer:bGraw[slot_idx] offset:0 atIndex:6];
                [enc setBuffer:bUnew           offset:0 atIndex:7];
                [enc setBuffer:bSn             offset:0 atIndex:8];
                [enc setBytes:&P length:sizeof(P) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:psoB];
                [enc setBuffer:bQ              offset:0 atIndex:0];
                [enc setBuffer:bK              offset:0 atIndex:1];
                [enc setBuffer:bS0             offset:0 atIndex:2];
                [enc setBuffer:bUnew           offset:0 atIndex:3];
                [enc setBuffer:beG[slot_idx]   offset:0 atIndex:4];
                [enc setBuffer:bGam[slot_idx]  offset:0 atIndex:5];
                [enc setBuffer:bGraw[slot_idx] offset:0 atIndex:6];
                [enc setBuffer:bOc             offset:0 atIndex:7];
                [enc setBytes:&P length:sizeof(P) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                return cb;
            };

            auto emit_perf_row = [&](const char *mode, int64_t s1_chunks, int64_t s2_chunks,
                                     int64_t eff_chunks_for_rate, int iters, double wall_s,
                                     double tf, double dram_gb, const m1max_ior_delta_t &dlt) {
                int64_t tok = eff_chunks_for_rate * CHUNK_C;
                double tot_dcs_mb = (double)(dlt.total_dcs_rd_bytes + dlt.total_dcs_wr_bytes) / 1e6;
                fprintf(fp_perf, "%s,%s,%d,%d,%d,%lld,%lld,%lld,%d,%.3f,%.3f,%.1f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.4f,%.3f,%.4f,%.1f,%.1f,%.4f,%.4f,%d\n",
                        pcfgs[ci].name, mode, Dk, Dv, B,
                        (long long)s1_chunks, (long long)s2_chunks, (long long)tok, iters,
                        wall_s * 1e3, (wall_s * 1e6) / (double)eff_chunks_for_rate, (double)tok / wall_s,
                        tf, dram_gb,
                        (double)dlt.gfx_dcs_rd_bytes / 1e6, (double)dlt.gfx_dcs_wr_bytes / 1e6,
                        (double)dlt.cpu_dcs_rd_bytes / 1e6, (double)dlt.cpu_dcs_wr_bytes / 1e6,
                        tot_dcs_mb,
                        isnan(dlt.group13_slc_hit_rate) ? -1.0 : dlt.group13_slc_hit_rate,
                        dlt.gpu_avg_watts, (double)dlt.gpu_energy_nj / 1e6 / (double)eff_chunks_for_rate,
                        isnan(dlt.gpu_tok_per_joule) ? 0.0 : dlt.gpu_tok_per_joule,
                        dlt.gpuph_weighted_mhz, dlt.gpuph_active_duty, dlt.gpuph_p6_active_fraction, dlt.gpuph_p6_locked);
            };

            /* --- Mode 1: Solo 2P-AMX Stage 1 --- */
            {
                const int amx_reps = 3;
                AmxPool pool2;
                amx_pool_init(pool2, 2, B, Dk, Dv, pK, pV, g_all.data(), beta_all.data());
                amx_pool_launch(pool2, &slots[0], 1);
                amx_pool_wait(pool2);

                m1max_ior_snapshot_t s0, s1;
                m1max_ior_delta_t dlt;
                memset(&s0, 0, sizeof(s0)); memset(&s1, 0, sizeof(s1)); memset(&dlt, 0, sizeof(dlt));

                if (sense) m1max_ior_snapshot(sense, &s0);
                uint64_t tv0 = read_cntvct_ser();
                amx_pool_launch(pool2, &slots[0], amx_reps);
                amx_pool_wait(pool2);
                uint64_t tv1 = read_cntvct_ser();
                if (sense) {
                    m1max_ior_snapshot(sense, &s1);
                    m1max_ior_compute_delta(&s0, &s1, (int64_t)B * CHUNK_C * amx_reps, &dlt);
                }
                amx_pool_destroy(pool2);

                double wall_s = (double)(tv1 - tv0) / (double)cntfrq;
                int64_t s1_chk = (int64_t)B * amx_reps;
                double tf = ((double)s1_chk * flops_s1) / (wall_s * 1e12);
                double dram_gb = (double)(dlt.cpu_dcs_rd_bytes + dlt.cpu_dcs_wr_bytes) / (wall_s * 1e9);
                emit_perf_row("stage1_2p_amx_solo", s1_chk, 0, s1_chk, amx_reps, wall_s, tf, dram_gb, dlt);
                printf("[Perf %-22s stage1_2p_amx  ] wall=%6.2f ms | %.2f us/chk | %.2f TF | CPU_DCS=%.1f GB/s\n",
                       pcfgs[ci].name, wall_s * 1e3, (wall_s * 1e6) / (double)s1_chk, tf, dram_gb);
            }

            /* --- Mode 2: Solo 8P-AMX Stage 1 (All 8 Firestorm P-cores sharing 2 P-AMX units) --- */
            {
                const int amx_reps = N_BRAID;
                AmxPool pool8;
                amx_pool_init(pool8, 8, B, Dk, Dv, pK, pV, g_all.data(), beta_all.data());
                amx_pool_launch(pool8, &slots[0], 1);
                amx_pool_wait(pool8);

                m1max_ior_snapshot_t s0, s1;
                m1max_ior_delta_t dlt;
                memset(&s0, 0, sizeof(s0)); memset(&s1, 0, sizeof(s1)); memset(&dlt, 0, sizeof(dlt));

                if (sense) m1max_ior_snapshot(sense, &s0);
                uint64_t tv0 = read_cntvct_ser();
                amx_pool_launch(pool8, &slots[0], amx_reps);
                amx_pool_wait(pool8);
                uint64_t tv1 = read_cntvct_ser();
                if (sense) {
                    m1max_ior_snapshot(sense, &s1);
                    m1max_ior_compute_delta(&s0, &s1, (int64_t)B * CHUNK_C * amx_reps, &dlt);
                }
                amx_pool_destroy(pool8);

                double wall_s = (double)(tv1 - tv0) / (double)cntfrq;
                int64_t s1_chk = (int64_t)B * amx_reps;
                double tf = ((double)s1_chk * flops_s1) / (wall_s * 1e12);
                double dram_gb = (double)(dlt.cpu_dcs_rd_bytes + dlt.cpu_dcs_wr_bytes) / (wall_s * 1e9);
                emit_perf_row("stage1_8p_amx_solo", s1_chk, 0, s1_chk, amx_reps, wall_s, tf, dram_gb, dlt);
                printf("[Perf %-22s stage1_8p_amx  ] wall=%6.2f ms | %.2f us/chk | %.2f TF | CPU_DCS=%.1f GB/s\n",
                       pcfgs[ci].name, wall_s * 1e3, (wall_s * 1e6) / (double)s1_chk, tf, dram_gb);
            }

            /* --- Mode 3: Solo Pipelined 32c Metal Stage 2 (Locked GPUPH P6 1296 MHz!) --- */
            {
                warm_gpu_p6(12);
                NSMutableArray<id<MTLCommandBuffer>> *lead = [NSMutableArray arrayWithCapacity:4];
                for (int k = 0; k < 4; k++) [lead addObject:commit_stage2_cb(0)];
                [[lead lastObject] waitUntilCompleted];

                m1max_ior_snapshot_t s0, s1;
                m1max_ior_delta_t dlt;
                memset(&s0, 0, sizeof(s0)); memset(&s1, 0, sizeof(s1)); memset(&dlt, 0, sizeof(dlt));

                int64_t s2_chk = (int64_t)B * NCB;
                if (sense) m1max_ior_snapshot(sense, &s0);
                uint64_t tv0 = read_cntvct_ser();
                NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:(NSUInteger)NCB];
                for (int k = 0; k < NCB; k++) [cbs addObject:commit_stage2_cb(0)];
                [[cbs lastObject] waitUntilCompleted];
                uint64_t tv1 = read_cntvct_ser();
                if (sense) {
                    m1max_ior_snapshot(sense, &s1);
                    m1max_ior_compute_delta(&s0, &s1, s2_chk * CHUNK_C, &dlt);
                }

                double wall_s = (double)(tv1 - tv0) / (double)cntfrq;
                double tf = ((double)s2_chk * flops_s2) / (wall_s * 1e12);
                double dram_gb = (double)(dlt.gfx_dcs_rd_bytes + dlt.gfx_dcs_wr_bytes) / (wall_s * 1e9);
                emit_perf_row("stage2_metal_p6_solo", 0, s2_chk, s2_chk, NCB, wall_s, tf, dram_gb, dlt);
                printf("[Perf %-22s stage2_metal   ] wall=%6.2f ms | %.2f us/chk | %.2f TF | GFX_DCS=%.1f GB/s | P6=%.1f MHz (lock=%d) | %.1f tok/J\n",
                       pcfgs[ci].name, wall_s * 1e3, (wall_s * 1e6) / (double)s2_chk, tf, dram_gb,
                       dlt.gpuph_weighted_mhz, dlt.gpuph_p6_locked, dlt.gpu_tok_per_joule);
            }

            /* --- Mode 4: TRUE 1:1 Causal Double-Buffered Braiding (8P-AMX S1 <-> 32c Metal S2) --- */
            {
                AmxPool pool8;
                amx_pool_init(pool8, 8, B, Dk, Dv, pK, pV, g_all.data(), beta_all.data());
                amx_pool_launch(pool8, &slots[0], 1);
                amx_pool_wait(pool8);
                amx_pool_launch(pool8, &slots[1], 1);
                amx_pool_wait(pool8);
                warm_gpu_p6(12);

                m1max_ior_snapshot_t s0, s1;
                m1max_ior_delta_t dlt;
                memset(&s0, 0, sizeof(s0)); memset(&s1, 0, sizeof(s1)); memset(&dlt, 0, sizeof(dlt));

                int64_t matched_chk = (int64_t)B * N_BRAID;
                NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:(NSUInteger)N_BRAID];

                if (sense) m1max_ior_snapshot(sense, &s0);
                uint64_t tv0 = read_cntvct_ser();
                for (int w = 0; w < N_BRAID; w++) {
                    int sidx = w & 1;
                    /* Causal buffer reuse barrier: wait until Metal finished reading slot[sidx] two waves ago */
                    if (w >= 2) {
                        [cbs[(NSUInteger)(w - 2)] waitUntilCompleted];
                    }
                    /* 8P-AMX computes Stage 1 for wave w into slot[sidx] while Metal executes wave w-1 from slot[sidx^1] */
                    amx_pool_launch(pool8, &slots[sidx], 1);
                    amx_pool_wait(pool8);
                    /* Immediately commit Metal Stage 2 for wave w reading fresh slot[sidx] */
                    [cbs addObject:commit_stage2_cb(sidx)];
                }
                [[cbs lastObject] waitUntilCompleted];
                uint64_t tv1 = read_cntvct_ser();

                if (sense) {
                    m1max_ior_snapshot(sense, &s1);
                    m1max_ior_compute_delta(&s0, &s1, matched_chk * CHUNK_C, &dlt);
                }
                amx_pool_destroy(pool8);

                double wall_s = (double)(tv1 - tv0) / (double)cntfrq;
                double tf = ((double)matched_chk * flops_tot) / (wall_s * 1e12);
                double dram_gb = (double)(dlt.total_dcs_rd_bytes + dlt.total_dcs_wr_bytes) / (wall_s * 1e9);
                emit_perf_row("braided_1to1_8pamx_metal", matched_chk, matched_chk, matched_chk, N_BRAID, wall_s, tf, dram_gb, dlt);
                printf("[Perf %-22s braided_1to1_8p] wall=%6.2f ms | %.2f us/chk | %.2f TF | TOT_DCS=%.1f GB/s | P6=%.1f MHz (duty=%.2f lock=%d) | %.1f tok/J\n",
                       pcfgs[ci].name, wall_s * 1e3, (wall_s * 1e6) / (double)matched_chk, tf, dram_gb,
                       dlt.gpuph_weighted_mhz, dlt.gpuph_active_duty, dlt.gpuph_p6_locked, dlt.gpu_tok_per_joule);
            }

            /* --- Mode 5: Hardware Non-Interference Test (2P-AMX 3 waves under Locked-P6 Metal) --- */
            {
                const int amx_waves = 3;
                const int gpu_cbs = NCB;
                AmxPool pool2;
                amx_pool_init(pool2, 2, B, Dk, Dv, pK, pV, g_all.data(), beta_all.data());
                warm_gpu_p6(10);

                m1max_ior_snapshot_t s0, s1;
                m1max_ior_delta_t dlt;
                memset(&s0, 0, sizeof(s0)); memset(&s1, 0, sizeof(s1)); memset(&dlt, 0, sizeof(dlt));

                int64_t s1_chk = (int64_t)B * amx_waves;
                int64_t s2_chk = (int64_t)B * gpu_cbs;

                if (sense) m1max_ior_snapshot(sense, &s0);
                uint64_t tv0 = read_cntvct_ser();
                amx_pool_launch(pool2, &slots[1], amx_waves);
                NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:(NSUInteger)gpu_cbs];
                for (int k = 0; k < gpu_cbs; k++) [cbs addObject:commit_stage2_cb(0)];
                amx_pool_wait(pool2);
                [[cbs lastObject] waitUntilCompleted];
                uint64_t tv1 = read_cntvct_ser();

                if (sense) {
                    m1max_ior_snapshot(sense, &s1);
                    m1max_ior_compute_delta(&s0, &s1, s2_chk * CHUNK_C, &dlt);
                }
                amx_pool_destroy(pool2);

                double wall_s = (double)(tv1 - tv0) / (double)cntfrq;
                double combined_flops = (double)s1_chk * flops_s1 + (double)s2_chk * flops_s2;
                double tf = combined_flops / (wall_s * 1e12);
                double dram_gb = (double)(dlt.total_dcs_rd_bytes + dlt.total_dcs_wr_bytes) / (wall_s * 1e9);
                emit_perf_row("concurrent_hw_noninterference_p6", s1_chk, s2_chk, s2_chk, gpu_cbs, wall_s, tf, dram_gb, dlt);
                printf("[Perf %-22s noninterf_p6   ] wall=%6.2f ms | %.2f TF | TOT_DCS=%.1f GB/s | P6=%.1f MHz (lock=%d) | %.1f tok/J\n",
                       pcfgs[ci].name, wall_s * 1e3, tf, dram_gb,
                       dlt.gpuph_weighted_mhz, dlt.gpuph_p6_locked, dlt.gpu_tok_per_joule);
            }
        }

        fclose(fp_perf);
        if (sense) m1max_sense_destroy(sense);
        printf("householder_delta_wy complete.\n");
        return 0;
    }
}
