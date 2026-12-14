// Blackwell sm_120a Equivariant Dekker Two-Tier 2x2 Determinant Kernel Suite
//
// Evaluates FP32 and FP64 GPU 2x2 determinant kernels across 1,000,000 adversarial
// near-singular, rank-1 exact-zero, SL(2,Z) unimodular, and natural matrices (in both
// forward [u; v] and row-swapped [v; u] orientations), verified against an exact
// host __int128 integer oracle:
//   (a) k_det2x2_fma_default_{f32,f64}    : a*d - b*c under -O3 -fmad=true (FMUL+FFMA / DMUL+DFMA)
//   (b) k_det2x2_strict_nofma_{f32,f64}   : explicit mul_rn + sub_rn (antisymmetric, cancels in tube)
//   (c) k_det2x2_kahan_fma_{f32,f64}      : Kahan 2-FMA compensated det (sign-exact, breaks row-swap
//                                           value antisymmetry det(u,v) == -det(v,u) on general pairs)
//   (d) k_det2x2_dekker_twotier_{f32,f64} : Equivariant Wilkinson-tube guard + warp __any_sync skip +
//                                           symmetric Dekker TwoProdFMA + dual Knuth TwoSum cascade
//                                           (0 sign flips AND 0 row-swap antisymmetry violations)
//   (e) k_det2x2_dekker_always_{f32,f64}  : Un-guarded Tier-2 ablation quantifying two-tier speedup

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                    cudaGetErrorString(_e));                                                 \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    inline uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline int64_t uniform_range(int64_t lo, int64_t hi) {
        uint64_t span = (uint64_t)(hi - lo) + 1ULL;
        return lo + (int64_t)(next_u64() % span);
    }
};

static inline int sgn_i128(__int128 x) { return (x > 0) ? 1 : ((x < 0) ? -1 : 0); }
static inline int sgn_f32(float x) { return (x > 0.0f) ? 1 : ((x < 0.0f) ? -1 : 0); }
static inline int sgn_f64(double x) { return (x > 0.0) ? 1 : ((x < 0.0) ? -1 : 0); }

static std::string f32_hex(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, 4);
    char buf[16];
    snprintf(buf, sizeof(buf), "%08x", u);
    return std::string(buf);
}

static std::string f64_hex(double v) {
    uint64_t u = 0ULL;
    memcpy(&u, &v, 8);
    char buf[24];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)u);
    return std::string(buf);
}

static void write_phase(const std::string& path, const std::string& tag) {
    if (path.empty()) return;
    std::ofstream pf(path);
    pf << tag << "\n";
    pf.flush();
}

// ============================================================================
// Exact Power-of-Two Wilkinson-Tube Guard Constants (gamma = 8u)
//   FP32: u = 2^-24 -> 8u = 2^-21 = 4.76837158203125e-7f
//   FP64: u = 2^-53 -> 8u = 2^-50 = 8.8817841970012523233890533447265625e-16
// ============================================================================
static constexpr float GAMMA_F32 = 4.76837158203125e-7f;
static constexpr double GAMMA_F64 = 8.8817841970012523233890533447265625e-16;

// ============================================================================
// Device Primitives: Equivariant TwoProdFMA + Dual Knuth TwoSum Cascade
// ============================================================================
__device__ __forceinline__ float dev_dekker_tier2_f32(float a, float b, float c, float d,
                                                      float p1, float p2, float d_fast) {
    float e1 = __fmaf_rn(a, d, -p1);
    float e2 = __fmaf_rn(b, c, -p2);
    float ne2 = -e2;

    // Knuth TwoSum(e1, -e2) -> (s_lo, t_lo), exact in R and strictly odd under (e1, e2) -> (e2, e1)
    float s_lo = __fadd_rn(e1, ne2);
    float v_lo = __fsub_rn(s_lo, e1);
    float t_lo = __fadd_rn(__fsub_rn(e1, __fsub_rn(s_lo, v_lo)), __fsub_rn(ne2, v_lo));

    // Knuth TwoSum(d_fast, s_lo) -> (r_hi, r_lo)
    float r_hi = __fadd_rn(d_fast, s_lo);
    float v_hi = __fsub_rn(r_hi, d_fast);
    float r_lo = __fadd_rn(__fsub_rn(d_fast, __fsub_rn(r_hi, v_hi)), __fsub_rn(s_lo, v_hi));

    return __fadd_rn(r_hi, __fadd_rn(r_lo, t_lo));
}

__device__ __forceinline__ double dev_dekker_tier2_f64(double a, double b, double c, double d,
                                                       double p1, double p2, double d_fast) {
    double e1 = __fma_rn(a, d, -p1);
    double e2 = __fma_rn(b, c, -p2);
    double ne2 = -e2;

    double s_lo = __dadd_rn(e1, ne2);
    double v_lo = __dsub_rn(s_lo, e1);
    double t_lo = __dadd_rn(__dsub_rn(e1, __dsub_rn(s_lo, v_lo)), __dsub_rn(ne2, v_lo));

    double r_hi = __dadd_rn(d_fast, s_lo);
    double v_hi = __dsub_rn(r_hi, d_fast);
    double r_lo = __dadd_rn(__dsub_rn(d_fast, __dsub_rn(r_hi, v_hi)), __dsub_rn(s_lo, v_hi));

    return __dadd_rn(r_hi, __dadd_rn(r_lo, t_lo));
}

// ============================================================================
// FP32 Kernels (5 variants)
// ============================================================================
__global__ void k_det2x2_fma_default_f32(const float4* __restrict__ M,
                                         float* __restrict__ out,
                                         int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 m = M[i];
    out[i] = m.x * m.w - m.y * m.z;
}

__global__ void k_det2x2_strict_nofma_f32(const float4* __restrict__ M,
                                          float* __restrict__ out,
                                          int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 m = M[i];
    float p1 = __fmul_rn(m.x, m.w);
    float p2 = __fmul_rn(m.y, m.z);
    out[i] = __fsub_rn(p1, p2);
}

__global__ void k_det2x2_kahan_fma_f32(const float4* __restrict__ M,
                                       float* __restrict__ out,
                                       int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 m = M[i];
    float w = __fmul_rn(m.y, m.z);
    float e = __fmaf_rn(-m.y, m.z, w);
    float f = __fmaf_rn(m.x, m.w, -w);
    out[i] = __fadd_rn(f, e);
}

__global__ void k_det2x2_dekker_twotier_f32(const float4* __restrict__ M,
                                            float* __restrict__ out,
                                            int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (i < n);
    float4 m = valid ? M[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float p1 = __fmul_rn(m.x, m.w);
    float p2 = __fmul_rn(m.y, m.z);
    float d_fast = __fsub_rn(p1, p2);
    float bound = __fmul_rn(GAMMA_F32, __fadd_rn(fabsf(p1), fabsf(p2)));
    bool in_tube = valid && !(fabsf(d_fast) > bound);

    if (!__any_sync(0xffffffffu, in_tube)) {
        if (valid) out[i] = d_fast;
        return;
    }
    float res = d_fast;
    if (in_tube) {
        res = dev_dekker_tier2_f32(m.x, m.y, m.z, m.w, p1, p2, d_fast);
    }
    if (valid) out[i] = res;
}

__global__ void k_det2x2_dekker_always_f32(const float4* __restrict__ M,
                                           float* __restrict__ out,
                                           int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 m = M[i];
    float p1 = __fmul_rn(m.x, m.w);
    float p2 = __fmul_rn(m.y, m.z);
    float d_fast = __fsub_rn(p1, p2);
    out[i] = dev_dekker_tier2_f32(m.x, m.y, m.z, m.w, p1, p2, d_fast);
}

// ============================================================================
// FP64 Kernels (5 variants) — 32-byte aligned Mat2f64 avoids CUDA 13.2 deprecation
// ============================================================================
struct alignas(32) Mat2f64 {
    double x, y, z, w;
};

__host__ __device__ __forceinline__ Mat2f64 make_mat2f64(double a, double b, double c, double d) {
    Mat2f64 r{a, b, c, d};
    return r;
}
__global__ void k_det2x2_fma_default_f64(const Mat2f64* __restrict__ M,
                                         double* __restrict__ out,
                                         int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Mat2f64 m = M[i];
    out[i] = m.x * m.w - m.y * m.z;
}

__global__ void k_det2x2_strict_nofma_f64(const Mat2f64* __restrict__ M,
                                          double* __restrict__ out,
                                          int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Mat2f64 m = M[i];
    double p1 = __dmul_rn(m.x, m.w);
    double p2 = __dmul_rn(m.y, m.z);
    out[i] = __dsub_rn(p1, p2);
}

__global__ void k_det2x2_kahan_fma_f64(const Mat2f64* __restrict__ M,
                                       double* __restrict__ out,
                                       int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Mat2f64 m = M[i];
    double w = __dmul_rn(m.y, m.z);
    double e = __fma_rn(-m.y, m.z, w);
    double f = __fma_rn(m.x, m.w, -w);
    out[i] = __dadd_rn(f, e);
}

__global__ void k_det2x2_dekker_twotier_f64(const Mat2f64* __restrict__ M,
                                            double* __restrict__ out,
                                            int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (i < n);
    Mat2f64 m = valid ? M[i] : make_mat2f64(0.0, 0.0, 0.0, 0.0);
    double p1 = __dmul_rn(m.x, m.w);
    double p2 = __dmul_rn(m.y, m.z);
    double d_fast = __dsub_rn(p1, p2);
    double bound = __dmul_rn(GAMMA_F64, __dadd_rn(fabs(p1), fabs(p2)));
    bool in_tube = valid && !(fabs(d_fast) > bound);

    if (!__any_sync(0xffffffffu, in_tube)) {
        if (valid) out[i] = d_fast;
        return;
    }
    double res = d_fast;
    if (in_tube) {
        res = dev_dekker_tier2_f64(m.x, m.y, m.z, m.w, p1, p2, d_fast);
    }
    if (valid) out[i] = res;
}

__global__ void k_det2x2_dekker_always_f64(const Mat2f64* __restrict__ M,
                                           double* __restrict__ out,
                                           int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Mat2f64 m = M[i];
    double p1 = __dmul_rn(m.x, m.w);
    double p2 = __dmul_rn(m.y, m.z);
    double d_fast = __dsub_rn(p1, p2);
    out[i] = dev_dekker_tier2_f64(m.x, m.y, m.z, m.w, p1, p2, d_fast);
}

// ============================================================================
// 1,000,000-Pair Multi-Stratum Generators (Exact Integer Inputs -> __int128 Oracle)
//   Stratum 0 (250,000): near_singular_schur  (det in {+/-1, +/-2, +/-3})
//   Stratum 1 (100,000): exact_zero_rank1     (det == 0, non-trivial factors)
//   Stratum 2 (150,000): sl2z_unimodular      (det in {+1, -1}, high-bit shears)
//   Stratum 3 (500,000): natural_general      (random exact integer matrices)
// ============================================================================
static const int N_STRAT_A = 250000;
static const int N_STRAT_B = 100000;
static const int N_STRAT_C = 150000;
static const int N_STRAT_D = 500000;
static const int N_VERIFY_TOTAL = N_STRAT_A + N_STRAT_B + N_STRAT_C + N_STRAT_D;

static const char* STRATUM_NAMES[4] = {
    "near_singular_schur",
    "exact_zero_rank1",
    "sl2z_unimodular",
    "natural_general"
};

struct IntMat2x2 {
    int64_t a, b, c, d;
    int8_t exact_sgn;
    uint8_t stratum;
};

static void generate_sl2z_mat(SplitMix64& rng, bool neg, int64_t max_abs,
                              int64_t& a, int64_t& b, int64_t& c, int64_t& d) {
    if (!neg) { a = 1; b = 0; c = 0; d = 1; }
    else { a = 0; b = 1; c = 1; d = 0; }
    int n_steps = (max_abs > (1LL << 30)) ? 26 : 12;
    for (int s = 0; s < n_steps; ++s) {
        int64_t k = rng.uniform_range(1, 5);
        if (rng.next_u64() & 1ULL) k = -k;
        int op = s & 3;
        __int128 na = a, nb = b, nc = c, nd = d;
        if (op == 0) { na = (__int128)a + (__int128)k * c; nb = (__int128)b + (__int128)k * d; }
        else if (op == 1) { nc = (__int128)c + (__int128)k * a; nd = (__int128)d + (__int128)k * b; }
        else if (op == 2) { na = (__int128)a + (__int128)k * b; nc = (__int128)c + (__int128)k * d; }
        else { nb = (__int128)b + (__int128)k * a; nd = (__int128)d + (__int128)k * c; }
        auto abs128 = [](__int128 v) { return v < 0 ? -v : v; };
        if (abs128(na) <= max_abs && abs128(nb) <= max_abs &&
            abs128(nc) <= max_abs && abs128(nd) <= max_abs) {
            a = (int64_t)na; b = (int64_t)nb; c = (int64_t)nc; d = (int64_t)nd;
        }
    }
    // Ensure non-trivial cancellation regime when small
    if (std::llabs(a) < 4096 || std::llabs(d) < 4096) {
        int64_t q = (max_abs > (1LL << 30)) ? ((1LL << 29) + rng.uniform_range(1, 1000000))
                                            : (32768 + rng.uniform_range(1, 65535));
        if (!neg) { a = q; d = q; b = q - 1; c = q + 1; }
        else { a = q - 1; d = q + 1; b = q; c = q; }
    }
}

static void build_dataset_f32(std::vector<IntMat2x2>& mats) {
    mats.resize(N_VERIFY_TOTAL);
    SplitMix64 rng(0xDE44E2320001ULL);
    int idx = 0;

    // Stratum 0: near_singular_schur (first 1,800 match canonical Schur cliff family)
    for (int i = 0; i < N_STRAT_A; ++i, ++idx) {
        int64_t q = 16384 + (int64_t)(i * 3 + 1);
        int64_t delta = (int64_t)(i % 3);
        int64_t a, b, c, d;
        if ((i & 1) == 0) {
            a = q; d = q + delta; b = q - 1; c = q + delta + 1;
        } else {
            a = q - 1; d = q + delta + 1; b = q; c = q + delta;
        }
        __int128 det = (__int128)a * d - (__int128)b * c;
        mats[idx] = {a, b, c, d, (int8_t)sgn_i128(det), 0};
    }

    // Stratum 1: exact_zero_rank1
    for (int i = 0; i < N_STRAT_B; ++i, ++idx) {
        int64_t r = 4096 + (int64_t)i * 5 + 1;
        int64_t a = 2 * r, d = 3 * r + 3, b = 3 * r, c = 2 * r + 2;
        mats[idx] = {a, b, c, d, 0, 1};
    }

    // Stratum 2: sl2z_unimodular (exact 23-bit integer entries -> 44-bit products)
    for (int i = 0; i < N_STRAT_C; ++i, ++idx) {
        int64_t a, b, c, d;
        generate_sl2z_mat(rng, (i & 1) != 0, (1LL << 22), a, b, c, d);
        __int128 det = (__int128)a * d - (__int128)b * c;
        mats[idx] = {a, b, c, d, (int8_t)sgn_i128(det), 2};
    }

    // Stratum 3: natural_general (exact 21-bit signed integers in [-2^20, 2^20])
    for (int i = 0; i < N_STRAT_D; ++i, ++idx) {
        int64_t a = rng.uniform_range(-(1LL << 20), (1LL << 20));
        int64_t b = rng.uniform_range(-(1LL << 20), (1LL << 20));
        int64_t c = rng.uniform_range(-(1LL << 20), (1LL << 20));
        int64_t d = rng.uniform_range(-(1LL << 20), (1LL << 20));
        __int128 det = (__int128)a * d - (__int128)b * c;
        mats[idx] = {a, b, c, d, (int8_t)sgn_i128(det), 3};
    }
}

static void build_dataset_f64(std::vector<IntMat2x2>& mats) {
    mats.resize(N_VERIFY_TOTAL);
    SplitMix64 rng(0xDE44E2640001ULL);
    int idx = 0;

    // Stratum 0: near_singular_schur (29-bit integers -> q^2 > 2^56)
    for (int i = 0; i < N_STRAT_A; ++i, ++idx) {
        int64_t q = (1LL << 28) + (int64_t)i * 7 + 1;
        int64_t delta = (int64_t)(i % 3);
        int64_t a, b, c, d;
        if ((i & 1) == 0) {
            a = q; d = q + delta; b = q - 1; c = q + delta + 1;
        } else {
            a = q - 1; d = q + delta + 1; b = q; c = q + delta;
        }
        __int128 det = (__int128)a * d - (__int128)b * c;
        mats[idx] = {a, b, c, d, (int8_t)sgn_i128(det), 0};
    }

    // Stratum 1: exact_zero_rank1
    for (int i = 0; i < N_STRAT_B; ++i, ++idx) {
        int64_t r = (1LL << 27) + (int64_t)i * 11 + 3;
        int64_t a = 2 * r, d = 3 * r + 3, b = 3 * r, c = 2 * r + 2;
        mats[idx] = {a, b, c, d, 0, 1};
    }

    // Stratum 2: sl2z_unimodular (exact <= 50-bit integer entries -> 100-bit products)
    for (int i = 0; i < N_STRAT_C; ++i, ++idx) {
        int64_t a, b, c, d;
        generate_sl2z_mat(rng, (i & 1) != 0, (1LL << 50), a, b, c, d);
        __int128 det = (__int128)a * d - (__int128)b * c;
        mats[idx] = {a, b, c, d, (int8_t)sgn_i128(det), 2};
    }

    // Stratum 3: natural_general (exact 49-bit signed integers in [-2^48, 2^48])
    for (int i = 0; i < N_STRAT_D; ++i, ++idx) {
        int64_t a = rng.uniform_range(-(1LL << 48), (1LL << 48));
        int64_t b = rng.uniform_range(-(1LL << 48), (1LL << 48));
        int64_t c = rng.uniform_range(-(1LL << 48), (1LL << 48));
        int64_t d = rng.uniform_range(-(1LL << 48), (1LL << 48));
        __int128 det = (__int128)a * d - (__int128)b * c;
        mats[idx] = {a, b, c, d, (int8_t)sgn_i128(det), 3};
    }
}

struct DetStats {
    std::string kernel;
    int total_n = 0;
    int sign_flips_fwd = 0;
    int sign_flips_swp = 0;
    int sign_flips_either = 0;
    int antisym_sign_violations = 0;
    int antisym_value_violations = 0;
    int strat_n[4] = {0, 0, 0, 0};
    int strat_sign_flips_fwd[4] = {0, 0, 0, 0};
    int strat_antisym_val[4] = {0, 0, 0, 0};
    int strat_antisym_sgn[4] = {0, 0, 0, 0};
    int canonical_2k_sign_flips = 0;
    int canonical_2k_antisym_val = 0;
};

template <typename T>
static DetStats evaluate_outputs(const std::string& kname,
                                 const std::vector<IntMat2x2>& mats,
                                 const std::vector<T>& out_fwd,
                                 const std::vector<T>& out_swp) {
    DetStats st;
    st.kernel = kname;
    st.total_n = (int)mats.size();
    for (int i = 0; i < st.total_n; ++i) {
        int ex = (int)mats[i].exact_sgn;
        int sf = (sizeof(T) == 4) ? sgn_f32((float)out_fwd[i]) : sgn_f64((double)out_fwd[i]);
        int ss = (sizeof(T) == 4) ? sgn_f32((float)out_swp[i]) : sgn_f64((double)out_swp[i]);
        bool flip_f = (sf != ex);
        bool flip_s = (ss != -ex);
        bool asym_sgn = (sf != -ss);
        bool asym_val = !(out_fwd[i] == -out_swp[i]);
        int s = (int)mats[i].stratum;
        st.strat_n[s]++;
        if (flip_f) { st.sign_flips_fwd++; st.strat_sign_flips_fwd[s]++; }
        if (flip_s) st.sign_flips_swp++;
        if (flip_f || flip_s) st.sign_flips_either++;
        if (asym_sgn) { st.antisym_sign_violations++; st.strat_antisym_sgn[s]++; }
        if (asym_val) { st.antisym_value_violations++; st.strat_antisym_val[s]++; }
    }
    // Canonical 2,000-case subset (first 1,800 near-singular + first 200 exact-zero)
    for (int i = 0; i < 1800; ++i) {
        int sf = (sizeof(T) == 4) ? sgn_f32((float)out_fwd[i]) : sgn_f64((double)out_fwd[i]);
        if (sf != (int)mats[i].exact_sgn) st.canonical_2k_sign_flips++;
        if (!(out_fwd[i] == -out_swp[i])) st.canonical_2k_antisym_val++;
    }
    for (int i = N_STRAT_A; i < N_STRAT_A + 200; ++i) {
        int sf = (sizeof(T) == 4) ? sgn_f32((float)out_fwd[i]) : sgn_f64((double)out_fwd[i]);
        if (sf != (int)mats[i].exact_sgn) st.canonical_2k_sign_flips++;
        if (!(out_fwd[i] == -out_swp[i])) st.canonical_2k_antisym_val++;
    }
    return st;
}

static void emit_stats_json(std::ostringstream& oss, const DetStats& st, bool comma) {
    oss << "    {\n";
    oss << "      \"kernel\": \"" << st.kernel << "\",\n";
    oss << "      \"total_pairs\": " << st.total_n << ",\n";
    oss << "      \"sign_flips_fwd\": " << st.sign_flips_fwd << ",\n";
    oss << "      \"sign_flips_swp\": " << st.sign_flips_swp << ",\n";
    oss << "      \"sign_flips_either\": " << st.sign_flips_either << ",\n";
    oss << "      \"antisym_sign_violations\": " << st.antisym_sign_violations << ",\n";
    oss << "      \"antisym_value_violations\": " << st.antisym_value_violations << ",\n";
    oss << "      \"antisym_value_violation_pct\": "
        << (100.0 * (double)st.antisym_value_violations / (double)st.total_n) << ",\n";
    oss << "      \"canonical_2k_sign_flips\": " << st.canonical_2k_sign_flips << ",\n";
    oss << "      \"canonical_2k_antisym_value_violations\": " << st.canonical_2k_antisym_val << ",\n";
    oss << "      \"canonical_2k_antisym_value_pct\": "
        << (100.0 * (double)st.canonical_2k_antisym_val / 2000.0) << ",\n";
    oss << "      \"by_stratum\": {\n";
    for (int s = 0; s < 4; ++s) {
        oss << "        \"" << STRATUM_NAMES[s] << "\": {"
            << "\"n\": " << st.strat_n[s]
            << ", \"sign_flips_fwd\": " << st.strat_sign_flips_fwd[s]
            << ", \"antisym_sign_violations\": " << st.strat_antisym_sgn[s]
            << ", \"antisym_value_violations\": " << st.strat_antisym_val[s]
            << ", \"antisym_value_pct\": "
            << (100.0 * (double)st.strat_antisym_val[s] / std::max(1, st.strat_n[s]))
            << "}" << (s < 3 ? ",\n" : "\n");
    }
    oss << "      }\n";
    oss << "    }" << (comma ? ",\n" : "\n");
}

// ============================================================================
// Verification Mode: 1,000,000 FP32 + 1,000,000 FP64 Pairs + Offline Witnesses
// ============================================================================
static int run_verify_mode(const std::string& out_path,
                           const std::string& phase_file,
                           const cudaDeviceProp& prop) {
    write_phase(phase_file, "dekker_verify_1m");

    std::vector<IntMat2x2> mats32, mats64;
    build_dataset_f32(mats32);
    build_dataset_f64(mats64);

    // ----- FP32 1,000,000 pairs -----
    std::vector<float4> h_f32_fwd(N_VERIFY_TOTAL), h_f32_swp(N_VERIFY_TOTAL);
    int tube_hits_f32_strat[4] = {0, 0, 0, 0};
    for (int i = 0; i < N_VERIFY_TOTAL; ++i) {
        float a = (float)mats32[i].a, b = (float)mats32[i].b;
        float c = (float)mats32[i].c, d = (float)mats32[i].d;
        h_f32_fwd[i] = make_float4(a, b, c, d);
        h_f32_swp[i] = make_float4(c, d, a, b);
        float p1 = a * d, p2 = b * c;
        float df = p1 - p2;
        if (!(std::fabs(df) > GAMMA_F32 * (std::fabs(p1) + std::fabs(p2)))) {
            tube_hits_f32_strat[mats32[i].stratum]++;
        }
    }

    float4 *d_f32_fwd = nullptr, *d_f32_swp = nullptr;
    float *d_out32_fwd = nullptr, *d_out32_swp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f32_fwd, (size_t)N_VERIFY_TOTAL * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_f32_swp, (size_t)N_VERIFY_TOTAL * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_out32_fwd, (size_t)N_VERIFY_TOTAL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out32_swp, (size_t)N_VERIFY_TOTAL * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_f32_fwd, h_f32_fwd.data(), (size_t)N_VERIFY_TOTAL * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f32_swp, h_f32_swp.data(), (size_t)N_VERIFY_TOTAL * sizeof(float4), cudaMemcpyHostToDevice));

    int grid = (N_VERIFY_TOTAL + 255) / 256;
    std::vector<float> h_o32_f(N_VERIFY_TOTAL), h_o32_s(N_VERIFY_TOTAL);
    std::vector<float> h_fma32_f(N_VERIFY_TOTAL), h_fma32_s(N_VERIFY_TOTAL);
    std::vector<float> h_kah32_f(N_VERIFY_TOTAL), h_kah32_s(N_VERIFY_TOTAL);
    std::vector<float> h_dek32_f(N_VERIFY_TOTAL), h_dek32_s(N_VERIFY_TOTAL);

    std::vector<DetStats> stats32;
    auto run_f32_k = [&](const std::string& name, auto launch_fn, bool save_fma, bool save_kah, bool save_dek) {
        launch_fn(d_f32_fwd, d_out32_fwd);
        launch_fn(d_f32_swp, d_out32_swp);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_o32_f.data(), d_out32_fwd, (size_t)N_VERIFY_TOTAL * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_o32_s.data(), d_out32_swp, (size_t)N_VERIFY_TOTAL * sizeof(float), cudaMemcpyDeviceToHost));
        if (save_fma) { h_fma32_f = h_o32_f; h_fma32_s = h_o32_s; }
        if (save_kah) { h_kah32_f = h_o32_f; h_kah32_s = h_o32_s; }
        if (save_dek) { h_dek32_f = h_o32_f; h_dek32_s = h_o32_s; }
        stats32.push_back(evaluate_outputs(name, mats32, h_o32_f, h_o32_s));
    };

    run_f32_k("k_det2x2_fma_default_f32", [&](const float4* in, float* out) {
        k_det2x2_fma_default_f32<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, true, false, false);
    run_f32_k("k_det2x2_strict_nofma_f32", [&](const float4* in, float* out) {
        k_det2x2_strict_nofma_f32<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, false, false, false);
    run_f32_k("k_det2x2_kahan_fma_f32", [&](const float4* in, float* out) {
        k_det2x2_kahan_fma_f32<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, false, true, false);
    run_f32_k("k_det2x2_dekker_twotier_f32", [&](const float4* in, float* out) {
        k_det2x2_dekker_twotier_f32<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, false, false, true);
    run_f32_k("k_det2x2_dekker_always_f32", [&](const float4* in, float* out) {
        k_det2x2_dekker_always_f32<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, false, false, false);

    cudaFree(d_f32_fwd); cudaFree(d_f32_swp); cudaFree(d_out32_fwd); cudaFree(d_out32_swp);

    // ----- FP64 1,000,000 pairs -----
    std::vector<Mat2f64> h_f64_fwd(N_VERIFY_TOTAL), h_f64_swp(N_VERIFY_TOTAL);
    int tube_hits_f64_strat[4] = {0, 0, 0, 0};
    for (int i = 0; i < N_VERIFY_TOTAL; ++i) {
        double a = (double)mats64[i].a, b = (double)mats64[i].b;
        double c = (double)mats64[i].c, d = (double)mats64[i].d;
        h_f64_fwd[i] = make_mat2f64(a, b, c, d);
        h_f64_swp[i] = make_mat2f64(c, d, a, b);
        double p1 = a * d, p2 = b * c;
        double df = p1 - p2;
        if (!(std::fabs(df) > GAMMA_F64 * (std::fabs(p1) + std::fabs(p2)))) {
            tube_hits_f64_strat[mats64[i].stratum]++;
        }
    }

    Mat2f64 *d_f64_fwd = nullptr, *d_f64_swp = nullptr;
    double *d_out64_fwd = nullptr, *d_out64_swp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f64_fwd, (size_t)N_VERIFY_TOTAL * sizeof(Mat2f64)));
    CUDA_CHECK(cudaMalloc(&d_f64_swp, (size_t)N_VERIFY_TOTAL * sizeof(Mat2f64)));
    CUDA_CHECK(cudaMalloc(&d_out64_fwd, (size_t)N_VERIFY_TOTAL * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_out64_swp, (size_t)N_VERIFY_TOTAL * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_f64_fwd, h_f64_fwd.data(), (size_t)N_VERIFY_TOTAL * sizeof(Mat2f64), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f64_swp, h_f64_swp.data(), (size_t)N_VERIFY_TOTAL * sizeof(Mat2f64), cudaMemcpyHostToDevice));

    std::vector<double> h_o64_f(N_VERIFY_TOTAL), h_o64_s(N_VERIFY_TOTAL);
    std::vector<double> h_fma64_f(N_VERIFY_TOTAL), h_fma64_s(N_VERIFY_TOTAL);
    std::vector<double> h_kah64_f(N_VERIFY_TOTAL), h_kah64_s(N_VERIFY_TOTAL);
    std::vector<double> h_dek64_f(N_VERIFY_TOTAL), h_dek64_s(N_VERIFY_TOTAL);

    std::vector<DetStats> stats64;
    auto run_f64_k = [&](const std::string& name, auto launch_fn, bool save_fma, bool save_kah, bool save_dek) {
        launch_fn(d_f64_fwd, d_out64_fwd);
        launch_fn(d_f64_swp, d_out64_swp);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_o64_f.data(), d_out64_fwd, (size_t)N_VERIFY_TOTAL * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_o64_s.data(), d_out64_swp, (size_t)N_VERIFY_TOTAL * sizeof(double), cudaMemcpyDeviceToHost));
        if (save_fma) { h_fma64_f = h_o64_f; h_fma64_s = h_o64_s; }
        if (save_kah) { h_kah64_f = h_o64_f; h_kah64_s = h_o64_s; }
        if (save_dek) { h_dek64_f = h_o64_f; h_dek64_s = h_o64_s; }
        stats64.push_back(evaluate_outputs(name, mats64, h_o64_f, h_o64_s));
    };

    run_f64_k("k_det2x2_fma_default_f64", [&](const Mat2f64* in, double* out) {
        k_det2x2_fma_default_f64<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, true, false, false);
    run_f64_k("k_det2x2_strict_nofma_f64", [&](const Mat2f64* in, double* out) {
        k_det2x2_strict_nofma_f64<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, false, false, false);
    run_f64_k("k_det2x2_kahan_fma_f64", [&](const Mat2f64* in, double* out) {
        k_det2x2_kahan_fma_f64<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, false, true, false);
    run_f64_k("k_det2x2_dekker_twotier_f64", [&](const Mat2f64* in, double* out) {
        k_det2x2_dekker_twotier_f64<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, false, false, true);
    run_f64_k("k_det2x2_dekker_always_f64", [&](const Mat2f64* in, double* out) {
        k_det2x2_dekker_always_f64<<<grid, 256>>>(in, out, N_VERIFY_TOTAL);
    }, false, false, false);

    cudaFree(d_f64_fwd); cudaFree(d_f64_swp); cudaFree(d_out64_fwd); cudaFree(d_out64_swp);

    // Verification verdict: Dekker Two-Tier & Dekker Always have 0 sign flips AND 0 antisym violations
    // in BOTH FP32 and FP64 across all 1,000,000 pairs!
    bool dekker_f32_zero = (stats32[3].sign_flips_either == 0) &&
                           (stats32[3].antisym_sign_violations == 0) &&
                           (stats32[3].antisym_value_violations == 0) &&
                           (stats32[4].sign_flips_either == 0) &&
                           (stats32[4].antisym_value_violations == 0);
    bool dekker_f64_zero = (stats64[3].sign_flips_either == 0) &&
                           (stats64[3].antisym_sign_violations == 0) &&
                           (stats64[3].antisym_value_violations == 0) &&
                           (stats64[4].sign_flips_either == 0) &&
                           (stats64[4].antisym_value_violations == 0);
    bool fma_breaks_confirmed = (stats32[0].antisym_value_violations > 100000) &&
                                (stats64[0].antisym_value_violations > 100000);
    bool verify_pass = dekker_f32_zero && dekker_f64_zero && fma_breaks_confirmed;

    // Export 64 FP32 + 64 FP64 GPU witnesses (16 per stratum) for offline pure-Python int oracle
    int wit_idx[64];
    for (int j = 0; j < 16; ++j) {
        wit_idx[j] = j;
        wit_idx[16 + j] = N_STRAT_A + j;
        wit_idx[32 + j] = N_STRAT_A + N_STRAT_B + j;
        wit_idx[48 + j] = N_STRAT_A + N_STRAT_B + N_STRAT_C + j;
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\n";
    oss << "  \"device_name\": \"" << prop.name << "\",\n";
    oss << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
    oss << "  \"total_pairs_per_dtype\": " << N_VERIFY_TOTAL << ",\n";
    oss << "  \"gamma_f32\": \"2^-21\",\n";
    oss << "  \"gamma_f64\": \"2^-50\",\n";
    oss << "  \"tube_fallback_rates\": {\n";
    oss << "    \"fp32\": {";
    for (int s = 0; s < 4; ++s) {
        int denom = (s == 0) ? N_STRAT_A : (s == 1 ? N_STRAT_B : (s == 2 ? N_STRAT_C : N_STRAT_D));
        oss << (s ? ", " : "") << "\"" << STRATUM_NAMES[s] << "\": "
            << ((double)tube_hits_f32_strat[s] / (double)denom);
    }
    oss << "},\n    \"fp64\": {";
    for (int s = 0; s < 4; ++s) {
        int denom = (s == 0) ? N_STRAT_A : (s == 1 ? N_STRAT_B : (s == 2 ? N_STRAT_C : N_STRAT_D));
        oss << (s ? ", " : "") << "\"" << STRATUM_NAMES[s] << "\": "
            << ((double)tube_hits_f64_strat[s] / (double)denom);
    }
    oss << "}\n  },\n";
    oss << "  \"fp32_results\": [\n";
    for (size_t i = 0; i < stats32.size(); ++i) emit_stats_json(oss, stats32[i], i + 1 < stats32.size());
    oss << "  ],\n";
    oss << "  \"fp64_results\": [\n";
    for (size_t i = 0; i < stats64.size(); ++i) emit_stats_json(oss, stats64[i], i + 1 < stats64.size());
    oss << "  ],\n";
    oss << "  \"gpu_witnesses_f32\": [\n";
    for (int j = 0; j < 64; ++j) {
        int k = wit_idx[j];
        oss << "    {\"idx\": " << k << ", \"stratum\": \"" << STRATUM_NAMES[mats32[k].stratum]
            << "\", \"abcd\": [" << mats32[k].a << "," << mats32[k].b << "," << mats32[k].c << "," << mats32[k].d << "]"
            << ", \"fma_fwd_hex\": \"" << f32_hex(h_fma32_f[k]) << "\""
            << ", \"fma_swp_hex\": \"" << f32_hex(h_fma32_s[k]) << "\""
            << ", \"kahan_fwd_hex\": \"" << f32_hex(h_kah32_f[k]) << "\""
            << ", \"kahan_swp_hex\": \"" << f32_hex(h_kah32_s[k]) << "\""
            << ", \"dekker_fwd_hex\": \"" << f32_hex(h_dek32_f[k]) << "\""
            << ", \"dekker_swp_hex\": \"" << f32_hex(h_dek32_s[k]) << "\"}"
            << (j + 1 < 64 ? ",\n" : "\n");
    }
    oss << "  ],\n";
    oss << "  \"gpu_witnesses_f64\": [\n";
    for (int j = 0; j < 64; ++j) {
        int k = wit_idx[j];
        oss << "    {\"idx\": " << k << ", \"stratum\": \"" << STRATUM_NAMES[mats64[k].stratum]
            << "\", \"abcd\": [" << mats64[k].a << "," << mats64[k].b << "," << mats64[k].c << "," << mats64[k].d << "]"
            << ", \"fma_fwd_hex\": \"" << f64_hex(h_fma64_f[k]) << "\""
            << ", \"fma_swp_hex\": \"" << f64_hex(h_fma64_s[k]) << "\""
            << ", \"kahan_fwd_hex\": \"" << f64_hex(h_kah64_f[k]) << "\""
            << ", \"kahan_swp_hex\": \"" << f64_hex(h_kah64_s[k]) << "\""
            << ", \"dekker_fwd_hex\": \"" << f64_hex(h_dek64_f[k]) << "\""
            << ", \"dekker_swp_hex\": \"" << f64_hex(h_dek64_s[k]) << "\"}"
            << (j + 1 < 64 ? ",\n" : "\n");
    }
    oss << "  ],\n";
    oss << "  \"verify_pass\": " << (verify_pass ? "true" : "false") << "\n";
    oss << "}\n";

    std::string js = oss.str();
    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << js;
    }
    std::cout << "{\"verify_pass\": " << (verify_pass ? "true" : "false")
              << ", \"f32_fma_flips\": " << stats32[0].sign_flips_fwd
              << ", \"f32_fma_asym\": " << stats32[0].antisym_value_violations
              << ", \"f32_kahan_asym\": " << stats32[2].antisym_value_violations
              << ", \"f32_dekker_flips\": " << stats32[3].sign_flips_either
              << ", \"f32_dekker_asym\": " << stats32[3].antisym_value_violations
              << ", \"f64_fma_flips\": " << stats64[0].sign_flips_fwd
              << ", \"f64_fma_asym\": " << stats64[0].antisym_value_violations
              << ", \"f64_kahan_asym\": " << stats64[2].antisym_value_violations
              << ", \"f64_dekker_flips\": " << stats64[3].sign_flips_either
              << ", \"f64_dekker_asym\": " << stats64[3].antisym_value_violations
              << "}\n";
    return verify_pass ? 0 : 2;
}

// ============================================================================
// Sustained Latency, Bandwidth & 10 Hz NVML Benchmark (8,388,608 Pairs)
// ============================================================================
struct DetBenchRow {
    std::string phase;
    std::string dtype;
    std::string workload;
    std::string kernel;
    int n_pairs;
    int iters;
    double total_ms;
    double ms_per_call;
    double ns_per_det;
    double bytes_moved;
    double eff_gbps;
    double overhead_vs_fma_pct;
};

static int run_bench_mode(const std::string& out_path,
                          const std::string& phase_file,
                          const cudaDeviceProp& prop) {
    const int N = 8388608;  // 8M pairs: 160 MB (FP32) / 320 MB (FP64) > L2
    const int grid = (N + 255) / 256;

    std::vector<float4> h_f32_nat(N), h_f32_adv(N);
    std::vector<Mat2f64> h_f64_nat(N), h_f64_adv(N);
    SplitMix64 rng(0xB34C112026ULL);
    for (int i = 0; i < N; ++i) {
        h_f32_nat[i] = make_float4(
            (float)rng.uniform_range(-(1LL << 20), (1LL << 20)),
            (float)rng.uniform_range(-(1LL << 20), (1LL << 20)),
            (float)rng.uniform_range(-(1LL << 20), (1LL << 20)),
            (float)rng.uniform_range(-(1LL << 20), (1LL << 20)));
        int64_t q32 = 16384 + (int64_t)((i % 250000) * 3 + 1);
        int64_t d32 = i % 3;
        h_f32_adv[i] = make_float4((float)q32, (float)(q32 - 1), (float)(q32 + d32 + 1), (float)(q32 + d32));

        h_f64_nat[i] = make_mat2f64(
            (double)rng.uniform_range(-(1LL << 48), (1LL << 48)),
            (double)rng.uniform_range(-(1LL << 48), (1LL << 48)),
            (double)rng.uniform_range(-(1LL << 48), (1LL << 48)),
            (double)rng.uniform_range(-(1LL << 48), (1LL << 48)));
        int64_t q64 = (1LL << 28) + (int64_t)((i % 250000) * 7 + 1);
        int64_t d64 = i % 3;
        h_f64_adv[i] = make_mat2f64((double)q64, (double)(q64 - 1), (double)(q64 + d64 + 1), (double)(q64 + d64));
    }

    float4 *d_f32 = nullptr;
    float *d_o32 = nullptr;
    Mat2f64 *d_f64 = nullptr;
    double *d_o64 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f32, (size_t)N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_o32, (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f64, (size_t)N * sizeof(Mat2f64)));
    CUDA_CHECK(cudaMalloc(&d_o64, (size_t)N * sizeof(double)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    std::vector<DetBenchRow> rows;
    auto run_sust = [&](const std::string& phase, const std::string& dtype,
                        const std::string& workload, const std::string& kname,
                        double bytes_moved, double& base_ms, bool is_base, auto fn) {
        for (int w = 0; w < 20; ++w) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < 30; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float probe_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&probe_ms, ev0, ev1));
        double one_ms = std::max((double)probe_ms / 30.0, 0.02);
        int iters = std::max(250, std::min(15000, (int)(2000.0 / one_ms)));

        write_phase(phase_file, phase);
        for (int w = 0; w < 20; ++w) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
        double ms_call = (double)total_ms / (double)iters;
        if (is_base) base_ms = ms_call;

        DetBenchRow r;
        r.phase = phase;
        r.dtype = dtype;
        r.workload = workload;
        r.kernel = kname;
        r.n_pairs = N;
        r.iters = iters;
        r.total_ms = (double)total_ms;
        r.ms_per_call = ms_call;
        r.ns_per_det = (ms_call * 1e6) / (double)N;
        r.bytes_moved = bytes_moved;
        r.eff_gbps = (bytes_moved / 1e9) / (ms_call * 1e-3);
        r.overhead_vs_fma_pct = (base_ms > 0.0) ? (((ms_call / base_ms) - 1.0) * 100.0) : 0.0;
        rows.push_back(r);
    };

    double bytes32 = (double)N * 20.0;  // 16B float4 read + 4B float write
    double bytes64 = (double)N * 40.0;  // 32B Mat2f64 read + 8B double write

    // FP32 Natural (~0% Wilkinson tube)
    double b32_nat = 0.0;
    CUDA_CHECK(cudaMemcpy(d_f32, h_f32_nat.data(), (size_t)N * sizeof(float4), cudaMemcpyHostToDevice));
    run_sust("det_f32_nat_fma", "fp32", "natural", "k_det2x2_fma_default_f32", bytes32, b32_nat, true, [&]() {
        k_det2x2_fma_default_f32<<<grid, 256>>>(d_f32, d_o32, N);
    });
    run_sust("det_f32_nat_nofma", "fp32", "natural", "k_det2x2_strict_nofma_f32", bytes32, b32_nat, false, [&]() {
        k_det2x2_strict_nofma_f32<<<grid, 256>>>(d_f32, d_o32, N);
    });
    run_sust("det_f32_nat_kahan", "fp32", "natural", "k_det2x2_kahan_fma_f32", bytes32, b32_nat, false, [&]() {
        k_det2x2_kahan_fma_f32<<<grid, 256>>>(d_f32, d_o32, N);
    });
    run_sust("det_f32_nat_dekker2t", "fp32", "natural", "k_det2x2_dekker_twotier_f32", bytes32, b32_nat, false, [&]() {
        k_det2x2_dekker_twotier_f32<<<grid, 256>>>(d_f32, d_o32, N);
    });
    run_sust("det_f32_nat_dekkeralw", "fp32", "natural", "k_det2x2_dekker_always_f32", bytes32, b32_nat, false, [&]() {
        k_det2x2_dekker_always_f32<<<grid, 256>>>(d_f32, d_o32, N);
    });

    // FP32 Adversarial (100% Wilkinson tube)
    CUDA_CHECK(cudaMemcpy(d_f32, h_f32_adv.data(), (size_t)N * sizeof(float4), cudaMemcpyHostToDevice));
    run_sust("det_f32_adv_dekker2t", "fp32", "adversarial_tube100", "k_det2x2_dekker_twotier_f32", bytes32, b32_nat, false, [&]() {
        k_det2x2_dekker_twotier_f32<<<grid, 256>>>(d_f32, d_o32, N);
    });

    // FP64 Natural (~0% Wilkinson tube)
    double b64_nat = 0.0;
    CUDA_CHECK(cudaMemcpy(d_f64, h_f64_nat.data(), (size_t)N * sizeof(Mat2f64), cudaMemcpyHostToDevice));
    run_sust("det_f64_nat_fma", "fp64", "natural", "k_det2x2_fma_default_f64", bytes64, b64_nat, true, [&]() {
        k_det2x2_fma_default_f64<<<grid, 256>>>(d_f64, d_o64, N);
    });
    run_sust("det_f64_nat_nofma", "fp64", "natural", "k_det2x2_strict_nofma_f64", bytes64, b64_nat, false, [&]() {
        k_det2x2_strict_nofma_f64<<<grid, 256>>>(d_f64, d_o64, N);
    });
    run_sust("det_f64_nat_kahan", "fp64", "natural", "k_det2x2_kahan_fma_f64", bytes64, b64_nat, false, [&]() {
        k_det2x2_kahan_fma_f64<<<grid, 256>>>(d_f64, d_o64, N);
    });
    run_sust("det_f64_nat_dekker2t", "fp64", "natural", "k_det2x2_dekker_twotier_f64", bytes64, b64_nat, false, [&]() {
        k_det2x2_dekker_twotier_f64<<<grid, 256>>>(d_f64, d_o64, N);
    });
    run_sust("det_f64_nat_dekkeralw", "fp64", "natural", "k_det2x2_dekker_always_f64", bytes64, b64_nat, false, [&]() {
        k_det2x2_dekker_always_f64<<<grid, 256>>>(d_f64, d_o64, N);
    });

    // FP64 Adversarial (100% Wilkinson tube)
    CUDA_CHECK(cudaMemcpy(d_f64, h_f64_adv.data(), (size_t)N * sizeof(Mat2f64), cudaMemcpyHostToDevice));
    run_sust("det_f64_adv_dekker2t", "fp64", "adversarial_tube100", "k_det2x2_dekker_twotier_f64", bytes64, b64_nat, false, [&]() {
        k_det2x2_dekker_twotier_f64<<<grid, 256>>>(d_f64, d_o64, N);
    });

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(5);
    oss << "{\n";
    oss << "  \"device_name\": \"" << prop.name << "\",\n";
    oss << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
    oss << "  \"n_pairs\": " << N << ",\n";
    oss << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        oss << "    {\"phase\": \"" << r.phase << "\", \"dtype\": \"" << r.dtype
            << "\", \"workload\": \"" << r.workload << "\", \"kernel\": \"" << r.kernel
            << "\", \"n_pairs\": " << r.n_pairs << ", \"iters\": " << r.iters
            << ", \"total_ms\": " << r.total_ms << ", \"ms_per_call\": " << r.ms_per_call
            << ", \"ns_per_det\": " << r.ns_per_det
            << ", \"bytes_moved\": " << (uint64_t)r.bytes_moved
            << ", \"eff_gbps\": " << r.eff_gbps
            << ", \"overhead_vs_fma_pct\": " << r.overhead_vs_fma_pct << "}";
        oss << (i + 1 < rows.size() ? ",\n" : "\n");
    }
    oss << "  ]\n";
    oss << "}\n";

    std::string js = oss.str();
    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << js;
    }
    std::cout << js;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_f32); cudaFree(d_o32); cudaFree(d_f64); cudaFree(d_o64);
    return 0;
}

static void run_ncu_mode() {
    const int N = 8388608;
    const int grid = (N + 255) / 256;
    std::vector<float4> h_f32_nat(N), h_f32_adv(N);
    std::vector<Mat2f64> h_f64_nat(N), h_f64_adv(N);
    SplitMix64 rng(0xB34C112026ULL);
    for (int i = 0; i < N; ++i) {
        h_f32_nat[i] = make_float4(
            (float)rng.uniform_range(-(1LL << 20), (1LL << 20)),
            (float)rng.uniform_range(-(1LL << 20), (1LL << 20)),
            (float)rng.uniform_range(-(1LL << 20), (1LL << 20)),
            (float)rng.uniform_range(-(1LL << 20), (1LL << 20)));
        int64_t q32 = 16384 + (int64_t)((i % 250000) * 3 + 1);
        int64_t d32 = i % 3;
        h_f32_adv[i] = make_float4((float)q32, (float)(q32 - 1), (float)(q32 + d32 + 1), (float)(q32 + d32));

        h_f64_nat[i] = make_mat2f64(
            (double)rng.uniform_range(-(1LL << 48), (1LL << 48)),
            (double)rng.uniform_range(-(1LL << 48), (1LL << 48)),
            (double)rng.uniform_range(-(1LL << 48), (1LL << 48)),
            (double)rng.uniform_range(-(1LL << 48), (1LL << 48)));
        int64_t q64 = (1LL << 28) + (int64_t)((i % 250000) * 7 + 1);
        int64_t d64 = i % 3;
        h_f64_adv[i] = make_mat2f64((double)q64, (double)(q64 - 1), (double)(q64 + d64 + 1), (double)(q64 + d64));
    }

    float4 *d_f32_n = nullptr, *d_f32_a = nullptr;
    float *d_o32 = nullptr;
    Mat2f64 *d_f64_n = nullptr, *d_f64_a = nullptr;
    double *d_o64 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f32_n, (size_t)N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_f32_a, (size_t)N * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_o32, (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f64_n, (size_t)N * sizeof(Mat2f64)));
    CUDA_CHECK(cudaMalloc(&d_f64_a, (size_t)N * sizeof(Mat2f64)));
    CUDA_CHECK(cudaMalloc(&d_o64, (size_t)N * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_f32_n, h_f32_nat.data(), (size_t)N * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f32_a, h_f32_adv.data(), (size_t)N * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f64_n, h_f64_nat.data(), (size_t)N * sizeof(Mat2f64), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f64_a, h_f64_adv.data(), (size_t)N * sizeof(Mat2f64), cudaMemcpyHostToDevice));

    k_det2x2_fma_default_f32<<<grid, 256>>>(d_f32_n, d_o32, N);
    k_det2x2_strict_nofma_f32<<<grid, 256>>>(d_f32_n, d_o32, N);
    k_det2x2_kahan_fma_f32<<<grid, 256>>>(d_f32_n, d_o32, N);
    k_det2x2_dekker_twotier_f32<<<grid, 256>>>(d_f32_n, d_o32, N);
    k_det2x2_dekker_always_f32<<<grid, 256>>>(d_f32_n, d_o32, N);
    k_det2x2_dekker_twotier_f32<<<grid, 256>>>(d_f32_a, d_o32, N);

    k_det2x2_fma_default_f64<<<grid, 256>>>(d_f64_n, d_o64, N);
    k_det2x2_strict_nofma_f64<<<grid, 256>>>(d_f64_n, d_o64, N);
    k_det2x2_kahan_fma_f64<<<grid, 256>>>(d_f64_n, d_o64, N);
    k_det2x2_dekker_twotier_f64<<<grid, 256>>>(d_f64_n, d_o64, N);
    k_det2x2_dekker_always_f64<<<grid, 256>>>(d_f64_n, d_o64, N);
    k_det2x2_dekker_twotier_f64<<<grid, 256>>>(d_f64_a, d_o64, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_f32_n); cudaFree(d_f32_a); cudaFree(d_o32);
    cudaFree(d_f64_n); cudaFree(d_f64_a); cudaFree(d_o64);
}

int main(int argc, char** argv) {
    std::string mode = "verify";
    std::string out_path;
    std::string phase_file;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--phase-file" && i + 1 < argc) phase_file = argv[++i];
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    if (mode == "verify") return run_verify_mode(out_path, phase_file, prop);
    if (mode == "bench") return run_bench_mode(out_path, phase_file, prop);
    if (mode == "ncu") {
        run_ncu_mode();
        return 0;
    }
    fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
