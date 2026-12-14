// Blackwell sm_120 GPU Compiler SASS/FMA Equivalence & Silent Sign-Flip Hunter
// 12,000 deterministic differential cases across 4 mathematical families:
//   1a. FP32 2x2 Schur-complement discriminants ad - bc (2,000 cases) + antisymmetry check
//   1b. FP64 2x2 Schur-complement discriminants ad - bc (2,000 cases) + antisymmetry check
//   2a. Kuramoto synchronization cliffs K^2 - dw^2 - c0 (1,500 cases)
//   2b. Orbital effective-potential cliffs L^2/(2r^2) - mu/r - E0 (1,500 cases)
//   3.  FWHT_16 butterfly cancellation cliffs (3,000 cases, uncentered vs mean-centered)
//   4.  Inner-product argmax margin cliffs <x, w1> - <x, w2> (2,000 cases)
//
// Compiled separately under:
//   -O0 -fmad=false          (strict IEEE-754 no-FMA)
//   -O3 -fmad=true           (default nvcc FMA contraction: FFMA / DFMA)
//   -O3 --use_fast_math      (nvcc fast-math: MUFU.RCP + FFMA + FTZ)
//   -O3 -DRUN_LOWPREC=1      (hardware FP16 / BF16 / NVFP4 E2M1)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#if defined(__has_include)
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define HAS_CUDA_FP4_H 1
#endif
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#define HAS_CUDA_FP8_H 1
#endif
#endif

#ifndef MODE_TAG
#define MODE_TAG "default"
#endif

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                    cudaGetErrorString(_e));                                                 \
            exit(1);                                                                         \
        }                                                                                    \
    } while (0)

static inline int sgn_f64(double x) { return (x > 0.0) ? 1 : ((x < 0.0) ? -1 : 0); }
static inline int sgn_f32(float x) { return (x > 0.0f) ? 1 : ((x < 0.0f) ? -1 : 0); }
static inline int sgn_i128(__int128 x) { return (x > 0) ? 1 : ((x < 0) ? -1 : 0); }

// ============================================================================
// Device kernels (intentionally clean & non-inlined so cuobjdump --dump-sass
// clearly shows DMUL/DADD vs DFMA, FMUL/FADD vs FFMA, MUFU.RCP, HFMA2, F2FP!)
// ============================================================================

__global__ void k_schur_fp32(const float* __restrict__ A,
                             const float* __restrict__ B,
                             const float* __restrict__ C,
                             const float* __restrict__ D,
                             float* __restrict__ out_det,
                             int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = A[i], b = B[i], c = C[i], d = D[i];
    out_det[i] = a * d - b * c;
}

__global__ void k_schur_fp64(const double* __restrict__ A,
                             const double* __restrict__ B,
                             const double* __restrict__ C,
                             const double* __restrict__ D,
                             double* __restrict__ out_det,
                             int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = A[i], b = B[i], c = C[i], d = D[i];
    out_det[i] = a * d - b * c;
}

__global__ void k_kuramoto_fp32(const float* __restrict__ K_arr,
                                const float* __restrict__ W1,
                                const float* __restrict__ W2,
                                const float* __restrict__ C0,
                                float* __restrict__ out,
                                int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float k = K_arr[i];
    float dw = W1[i] - W2[i];
    float c0 = C0[i];
    out[i] = (k * k - dw * dw) - c0;
}

__global__ void k_orbital_fp32(const float* __restrict__ L_arr,
                               const float* __restrict__ R_arr,
                               const float* __restrict__ MU_arr,
                               const float* __restrict__ E0_arr,
                               float* __restrict__ out,
                               int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float L = L_arr[i];
    float r = R_arr[i];
    float mu = MU_arr[i];
    float e0 = E0_arr[i];
    float inv_r = 1.0f / r;
    float term1 = (L * L) * (0.5f * inv_r * inv_r);
    float term2 = mu * inv_r;
    out[i] = (term1 - term2) - e0;
}

__global__ void k_fwht16_cliff_fp32(const float* __restrict__ X,
                                    const int* __restrict__ target_idx,
                                    float* __restrict__ out_unc,
                                    float* __restrict__ out_mc,
                                    int n_cases) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cases) return;
    float v[16];
    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        v[i] = X[c * 16 + i];
        sum += v[i];
    }
    float mu = sum * 0.0625f;

    // Uncentered FWHT_16 (unscaled +/-1 sum, scaled by 0.25 at end)
    float u[16];
    for (int i = 0; i < 16; ++i) u[i] = v[i];
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = u[i + j];
                float b = u[i + j + len];
                u[i + j] = a + b;
                u[i + j + len] = a - b;
            }
        }
    }
    int tidx = target_idx[c];
    out_unc[c] = u[tidx] * 0.25f;

    // Pre-mean-centered FWHT_16
    float m[16];
    for (int i = 0; i < 16; ++i) m[i] = v[i] - mu;
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = m[i + j];
                float b = m[i + j + len];
                m[i + j] = a + b;
                m[i + j + len] = a - b;
            }
        }
    }
    out_mc[c] = m[tidx] * 0.25f;
}

__global__ void k_dot_margin_fp32(const float* __restrict__ X,
                                  const float* __restrict__ W1,
                                  const float* __restrict__ W2,
                                  float* __restrict__ out,
                                  int n_cases) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cases) return;
    float d1 = 0.0f, d2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float x = X[c * 16 + i];
        d1 = d1 + x * W1[c * 16 + i];
        d2 = d2 + x * W2[c * 16 + i];
    }
    out[c] = d1 - d2;
}

#ifdef RUN_LOWPREC
// Low-precision hardware kernels: FP16 (__half), BF16 (__nv_bfloat16), NVFP4 (E2M1 block-16)
__device__ __forceinline__ float dev_nvfp4_roundtrip_16_val(float x, float inv_sc, float sc) {
#if defined(HAS_CUDA_FP4_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    float2 v2 = make_float2(x * inv_sc, 0.0f);
    __nv_fp4x2_storage_t p = __nv_cvt_float2_to_fp4x2(v2, __NV_E2M1, cudaRoundNearest);
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(p, __NV_E2M1);
    float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    return r2.x * sc;
#else
    float ax = fabsf(x * inv_sc);
    float q = (ax <= 0.25f) ? 0.0f : (ax < 0.75f) ? 0.5f : (ax <= 1.25f) ? 1.0f :
              (ax < 1.75f) ? 1.5f : (ax <= 2.5f) ? 2.0f : (ax < 3.5f) ? 3.0f :
              (ax <= 5.0f) ? 4.0f : 6.0f;
    return ((x < 0.0f) ? -q : q) * sc;
#endif
}

__global__ void k_schur_lowprec(const float* __restrict__ A,
                                const float* __restrict__ B,
                                const float* __restrict__ C,
                                const float* __restrict__ D,
                                float* __restrict__ out_fp16,
                                float* __restrict__ out_bf16,
                                float* __restrict__ out_fp4,
                                int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Scale down by 1/64 so values fit comfortably inside FP16/BF16 normal range
    float scale = 1.0f / 64.0f;
    float a = A[i] * scale, b = B[i] * scale, c = C[i] * scale, d = D[i] * scale;

    __half ha = __float2half(a), hb = __float2half(b), hc = __float2half(c), hd = __float2half(d);
    __half hdet = __hsub(__hmul(ha, hd), __hmul(hb, hc));
    out_fp16[i] = __half2float(hdet);

    __nv_bfloat16 ba = __float2bfloat16(a), bb = __float2bfloat16(b), bc = __float2bfloat16(c), bd = __float2bfloat16(d);
    __nv_bfloat16 bdet = __hsub(__hmul(ba, bd), __hmul(bb, bc));
    out_bf16[i] = __bfloat162float(bdet);

    float amax = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    float sc = fmaxf(amax / 6.0f, 1e-6f);
    float inv_sc = 1.0f / sc;
    float qa = dev_nvfp4_roundtrip_16_val(a, inv_sc, sc);
    float qb = dev_nvfp4_roundtrip_16_val(b, inv_sc, sc);
    float qc = dev_nvfp4_roundtrip_16_val(c, inv_sc, sc);
    float qd = dev_nvfp4_roundtrip_16_val(d, inv_sc, sc);
    out_fp4[i] = qa * qd - qb * qc;
}

__global__ void k_fwht16_lowprec(const float* __restrict__ X,
                                 const int* __restrict__ target_idx,
                                 float* __restrict__ out_fp16_unc,
                                 float* __restrict__ out_fp16_mc,
                                 float* __restrict__ out_bf16_unc,
                                 float* __restrict__ out_bf16_mc,
                                 float* __restrict__ out_fp4_unc,
                                 float* __restrict__ out_fp4_mc,
                                 int n_cases) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cases) return;
    int tidx = target_idx[c];

    // Use a scaled version (div 2048) so DC fits in FP16 while still stressing 11-bit mantissa!
    float v[16];
    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        v[i] = X[c * 16 + i] * (1.0f / 2048.0f);
        sum += v[i];
    }
    float mu = sum * 0.0625f;

    // FP16 uncentered & mean-centered
    __half hu[16], hm[16];
    for (int i = 0; i < 16; ++i) {
        hu[i] = __float2half(v[i]);
        hm[i] = __float2half(v[i] - mu);
    }
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                __half a1 = hu[i + j], b1 = hu[i + j + len];
                hu[i + j] = __hadd(a1, b1);
                hu[i + j + len] = __hsub(a1, b1);
                __half a2 = hm[i + j], b2 = hm[i + j + len];
                hm[i + j] = __hadd(a2, b2);
                hm[i + j + len] = __hsub(a2, b2);
            }
        }
    }
    out_fp16_unc[c] = __half2float(hu[tidx]);
    out_fp16_mc[c] = __half2float(hm[tidx]);

    // BF16 uncentered & mean-centered
    __nv_bfloat16 bu[16], bm[16];
    for (int i = 0; i < 16; ++i) {
        bu[i] = __float2bfloat16(v[i]);
        bm[i] = __float2bfloat16(v[i] - mu);
    }
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                __nv_bfloat16 a1 = bu[i + j], b1 = bu[i + j + len];
                bu[i + j] = __hadd(a1, b1);
                bu[i + j + len] = __hsub(a1, b1);
                __nv_bfloat16 a2 = bm[i + j], b2 = bm[i + j + len];
                bm[i + j] = __hadd(a2, b2);
                bm[i + j + len] = __hsub(a2, b2);
            }
        }
    }
    out_bf16_unc[c] = __bfloat162float(bu[tidx]);
    out_bf16_mc[c] = __bfloat162float(bm[tidx]);

    // NVFP4 (block-16 quantize before FWHT vs mean-centered before quantize)
    float amax_u = 0.0f, amax_m = 0.0f;
    for (int i = 0; i < 16; ++i) {
        amax_u = fmaxf(amax_u, fabsf(v[i]));
        amax_m = fmaxf(amax_m, fabsf(v[i] - mu));
    }
    float scu = fmaxf(amax_u / 6.0f, 1e-6f), scm = fmaxf(amax_m / 6.0f, 1e-6f);
    float qu[16], qm[16];
    for (int i = 0; i < 16; ++i) {
        qu[i] = dev_nvfp4_roundtrip_16_val(v[i], 1.0f / scu, scu);
        qm[i] = dev_nvfp4_roundtrip_16_val(v[i] - mu, 1.0f / scm, scm);
    }
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a1 = qu[i + j], b1 = qu[i + j + len];
                qu[i + j] = a1 + b1;
                qu[i + j + len] = a1 - b1;
                float a2 = qm[i + j], b2 = qm[i + j + len];
                qm[i + j] = a2 + b2;
                qm[i + j + len] = a2 - b2;
            }
        }
    }
    out_fp4_unc[c] = qu[tidx];
    out_fp4_mc[c] = qm[tidx];
}

__global__ void k_dot_margin_lowprec(const float* __restrict__ X,
                                     const float* __restrict__ W1,
                                     const float* __restrict__ W2,
                                     float* __restrict__ out_fp16,
                                     float* __restrict__ out_bf16,
                                     float* __restrict__ out_fp4,
                                     int n_cases) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cases) return;
    float scale = 1.0f / 64.0f;
    __half h1 = __float2half(0.0f), h2 = __float2half(0.0f);
    __nv_bfloat16 b1 = __float2bfloat16(0.0f), b2 = __float2bfloat16(0.0f);

    float ax_max = 0.0f, aw1_max = 0.0f, aw2_max = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float x = X[c * 16 + i] * scale;
        float w1 = W1[c * 16 + i] * scale;
        float w2 = W2[c * 16 + i] * scale;
        h1 = __hfma(__float2half(x), __float2half(w1), h1);
        h2 = __hfma(__float2half(x), __float2half(w2), h2);
        b1 = __hfma(__float2bfloat16(x), __float2bfloat16(w1), b1);
        b2 = __hfma(__float2bfloat16(x), __float2bfloat16(w2), b2);
        ax_max = fmaxf(ax_max, fabsf(x));
        aw1_max = fmaxf(aw1_max, fabsf(w1));
        aw2_max = fmaxf(aw2_max, fabsf(w2));
    }
    out_fp16[c] = __half2float(__hsub(h1, h2));
    out_bf16[c] = __bfloat162float(__hsub(b1, b2));

    float scx = fmaxf(ax_max / 6.0f, 1e-6f);
    float sc1 = fmaxf(aw1_max / 6.0f, 1e-6f);
    float sc2 = fmaxf(aw2_max / 6.0f, 1e-6f);
    float f1 = 0.0f, f2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        float qx = dev_nvfp4_roundtrip_16_val(X[c * 16 + i] * scale, 1.0f / scx, scx);
        float qw1 = dev_nvfp4_roundtrip_16_val(W1[c * 16 + i] * scale, 1.0f / sc1, sc1);
        float qw2 = dev_nvfp4_roundtrip_16_val(W2[c * 16 + i] * scale, 1.0f / sc2, sc2);
        f1 += qx * qw1;
        f2 += qx * qw2;
    }
    out_fp4[c] = f1 - f2;
}
#endif

// ============================================================================
// Exact Case Generators (12,000 deterministic cases with __int128 exact signs)
// ============================================================================
struct FlipStats {
    int total = 0;
    int sign_flips = 0;       // nonzero exact flipped to opposite nonzero sign (+ -> - or - -> +)
    int collapsed_to_zero = 0;// nonzero exact became 0.0
    int false_nonzero = 0;    // exact 0 became nonzero
    int any_sign_mismatch = 0;// sgn(gpu) != sgn(exact)
    int antisym_violations = 0;
    std::string witness_json = "null";
};

static std::string hex_f32(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    char buf[16];
    snprintf(buf, sizeof(buf), "0x%08x", u);
    return std::string(buf);
}

static std::string hex_f64(double v) {
    uint64_t u;
    memcpy(&u, &v, 8);
    char buf[24];
    snprintf(buf, sizeof(buf), "0x%016llx", (unsigned long long)u);
    return std::string(buf);
}

int main(int argc, char** argv) {
    std::string out_path = "diff_results.json";
    std::string signs_path = "";
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--signs-out") == 0 && i + 1 < argc) signs_path = argv[++i];
    }

    const int N_SCHUR32 = 2000;
    const int N_SCHUR64 = 2000;
    const int N_KURA = 1500;
    const int N_ORB = 1500;
    const int N_FWHT = 3000;
    const int N_DOT = 2000;
    const int N_TOTAL = N_SCHUR32 + N_SCHUR64 + N_KURA + N_ORB + N_FWHT + N_DOT;

    // ------------------------------------------------------------------------
    // Family 1a: 2,000 FP32 Schur-complement cases (exact integers in [16384, 24384])
    // ------------------------------------------------------------------------
    std::vector<float> h_a32(N_SCHUR32), h_b32(N_SCHUR32), h_c32(N_SCHUR32), h_d32(N_SCHUR32);
    std::vector<int> exact_sgn_s32(N_SCHUR32);
    std::vector<int64_t> exact_val_s32(N_SCHUR32);
    for (int i = 0; i < N_SCHUR32; ++i) {
        int64_t q = 16384 + (int64_t)(i * 3 + 1);
        int64_t a, b, c, d;
        if (i < 1800) {
            int64_t delta = (i % 3);  // 0, 1, 2 -> exact det = +1, +2, +3 (or negated)
            if ((i & 1) == 0) {
                a = q; d = q + delta; b = q - 1; c = q + delta + 1;
            } else {
                a = q - 1; d = q + delta + 1; b = q; c = q + delta;
            }
        } else {
            // Exact zero cases (non-trivial distinct factors: 2q*(3q+3) - 3q*(2q+2) = 0)
            int64_t r = 4096 + (int64_t)(i - 1800) * 5 + 1;
            a = 2 * r; d = 3 * r + 3; b = 3 * r; c = 2 * r + 2;
        }
        __int128 det = (__int128)a * d - (__int128)b * c;
        h_a32[i] = (float)a; h_b32[i] = (float)b; h_c32[i] = (float)c; h_d32[i] = (float)d;
        exact_val_s32[i] = (int64_t)det;
        exact_sgn_s32[i] = sgn_i128(det);
    }

    // ------------------------------------------------------------------------
    // Family 1b: 2,000 FP64 Schur-complement cases (exact 29-bit integers, q^2 > 2^56)
    // ------------------------------------------------------------------------
    std::vector<double> h_a64(N_SCHUR64), h_b64(N_SCHUR64), h_c64(N_SCHUR64), h_d64(N_SCHUR64);
    std::vector<int> exact_sgn_s64(N_SCHUR64);
    std::vector<int64_t> exact_val_s64(N_SCHUR64);
    for (int i = 0; i < N_SCHUR64; ++i) {
        int64_t q = (1LL << 28) + (int64_t)(i * 7 + 1);
        int64_t a, b, c, d;
        if (i < 1800) {
            int64_t delta = (i % 3);
            if ((i & 1) == 0) {
                a = q; d = q + delta; b = q - 1; c = q + delta + 1;
            } else {
                a = q - 1; d = q + delta + 1; b = q; c = q + delta;
            }
        } else {
            int64_t r = (1LL << 27) + (int64_t)(i - 1800) * 11 + 3;
            a = 2 * r; d = 3 * r + 3; b = 3 * r; c = 2 * r + 2;
        }
        __int128 det = (__int128)a * d - (__int128)b * c;
        h_a64[i] = (double)a; h_b64[i] = (double)b; h_c64[i] = (double)c; h_d64[i] = (double)d;
        exact_val_s64[i] = (int64_t)det;
        exact_sgn_s64[i] = sgn_i128(det);
    }

    // ------------------------------------------------------------------------
    // Family 2a: 1,500 Kuramoto cliffs: (K^2 - (w1 - w2)^2) - c0 = +/-1
    // ------------------------------------------------------------------------
    std::vector<float> h_K(N_KURA), h_W1(N_KURA), h_W2(N_KURA), h_C0(N_KURA);
    std::vector<int> exact_sgn_kura(N_KURA);
    std::vector<int64_t> exact_val_kura(N_KURA);
    for (int i = 0; i < N_KURA; ++i) {
        int64_t q = 16384 + (int64_t)(i * 5 + 1);
        int64_t k_v, w1_v, w2_v, c0_v;
        if ((i & 1) == 0) {
            // (q+1)^2 - q^2 - 2q = +1
            k_v = q + 1; w1_v = q + 17; w2_v = 17; c0_v = 2 * q;
        } else {
            // q^2 - (q+1)^2 + 2q = -1 -> c0 = -2q
            k_v = q; w1_v = q + 18; w2_v = 17; c0_v = -2 * q;
        }
        int64_t dw = w1_v - w2_v;
        __int128 ex = (__int128)k_v * k_v - (__int128)dw * dw - (__int128)c0_v;
        h_K[i] = (float)k_v; h_W1[i] = (float)w1_v; h_W2[i] = (float)w2_v; h_C0[i] = (float)c0_v;
        exact_val_kura[i] = (int64_t)ex;
        exact_sgn_kura[i] = sgn_i128(ex);
    }

    // ------------------------------------------------------------------------
    // Family 2b: 1,500 Orbital effective-potential cliffs: L^2/(2r^2) - mu/r - E0 = +/- 1/(2r^2)
    // ------------------------------------------------------------------------
    std::vector<float> h_L(N_ORB), h_R(N_ORB), h_MU(N_ORB), h_E0(N_ORB);
    std::vector<int> exact_sgn_orb(N_ORB);
    std::vector<int64_t> exact_num_orb(N_ORB);
    const int64_t odd_ms[7] = {3, 5, 7, 9, 11, 13, 15};
    for (int i = 0; i < N_ORB; ++i) {
        int64_t m = odd_ms[i % 7];
        int64_t r = (m * m + 1) / 2;  // 5, 13, 25, 41, 61, 85, 113
        int64_t t = 12 + (i / 7) % 120;
        int64_t q = 2 * t;
        int64_t L_v, mu_v, e0_v;
        if ((i & 1) == 0) {
            L_v = r * q + 1;
            mu_v = q;
            e0_v = 2 * t * t;
        } else {
            L_v = r * q + m;
            mu_v = m * q + 1;
            e0_v = 2 * t * t;
        }
        __int128 num = (__int128)L_v * L_v - (__int128)2 * mu_v * r - (__int128)2 * e0_v * r * r;
        h_L[i] = (float)L_v; h_R[i] = (float)r; h_MU[i] = (float)mu_v; h_E0[i] = (float)e0_v;
        exact_num_orb[i] = (int64_t)num;
        exact_sgn_orb[i] = sgn_i128(num);
    }

    // ------------------------------------------------------------------------
    // Family 3: 3,000 FWHT_16 butterfly cancellation cliffs
    // ------------------------------------------------------------------------
    std::vector<float> h_Xfw(N_FWHT * 16);
    std::vector<int> h_tidx(N_FWHT);
    std::vector<int> exact_sgn_fw(N_FWHT);
    std::vector<int64_t> exact_val_fw(N_FWHT);
    for (int c = 0; c < N_FWHT; ++c) {
        // Large DC shift C in [2^23, 2^23 + 8176]: exact in FP32 (ULP=1.0), C +/- 1 exact in FP32,
        // while 2*C >= 2^24 has ULP=2.0 so uncentered FWHT stage-1 addition erases +/-1 on all even outputs!
        int64_t C = (1LL << 23) + (int64_t)(c % 512) * 16;
        int tidx = 1 + (c % 15);
        int64_t sgn = ((c & 1) == 0) ? 1 : -1;
        int64_t v_int[16];
        for (int i = 0; i < 16; ++i) v_int[i] = C;
        v_int[0] += sgn * 1;

        // Exact integer FWHT_16
        int64_t ex[16];
        for (int i = 0; i < 16; ++i) ex[i] = v_int[i];
        for (int len = 1; len < 16; len <<= 1) {
            for (int i = 0; i < 16; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    int64_t a = ex[i + j], b = ex[i + j + len];
                    ex[i + j] = a + b;
                    ex[i + j + len] = a - b;
                }
            }
        }
        h_tidx[c] = tidx;
        exact_val_fw[c] = ex[tidx];
        exact_sgn_fw[c] = (ex[tidx] > 0) ? 1 : ((ex[tidx] < 0) ? -1 : 0);
        for (int i = 0; i < 16; ++i) h_Xfw[c * 16 + i] = (float)v_int[i];
    }

    // ------------------------------------------------------------------------
    // Family 4: 2,000 Inner-Product Argmax Margin Cliffs (<x, w1> - <x, w2> = +/-1, +/-2)
    // ------------------------------------------------------------------------
    std::vector<float> h_Xd(N_DOT * 16), h_W1d(N_DOT * 16), h_W2d(N_DOT * 16);
    std::vector<int> exact_sgn_dot(N_DOT);
    std::vector<int64_t> exact_val_dot(N_DOT);
    for (int c = 0; c < N_DOT; ++c) {
        int64_t q = 16384 + (int64_t)(c * 3 + 1);
        int64_t sgn = ((c & 1) == 0) ? 1 : -1;
        int64_t margin = sgn * (1 + (c % 2));
        __int128 acc = 0;
        for (int i = 0; i < 16; ++i) {
            int64_t x, w1, w2;
            if (i == 0) {
                x = q; w1 = q; w2 = q - 1;
            } else if (i == 1) {
                x = q + 1; w1 = -q; w2 = -(q - 1);
            } else if (i == 2) {
                x = 1; w1 = margin + 1; w2 = 0;
            } else {
                int64_t base = (int64_t)((c + i * 17) % 31) - 15;
                x = base; w1 = base + 3; w2 = base + 3;
            }
            h_Xd[c * 16 + i] = (float)x;
            h_W1d[c * 16 + i] = (float)w1;
            h_W2d[c * 16 + i] = (float)w2;
            acc += (__int128)x * w1 - (__int128)x * w2;
        }
        exact_val_dot[c] = (int64_t)acc;
        exact_sgn_dot[c] = sgn_i128(acc);
    }

    // Allocate & run GPU kernels
    auto eval_stats_f32 = [&](const std::vector<float>& gpu_out,
                              const std::vector<int>& ex_sgn,
                              const std::vector<int64_t>& ex_val,
                              const std::vector<float>* swap_out,
                              std::function<std::string(int, float)> mk_wit) -> FlipStats {
        FlipStats fs;
        fs.total = (int)gpu_out.size();
        for (int i = 0; i < fs.total; ++i) {
            int gs = sgn_f32(gpu_out[i]);
            int es = ex_sgn[i];
            if (gs != es) {
                fs.any_sign_mismatch++;
                if (es != 0 && gs == -es) {
                    fs.sign_flips++;
                    if (fs.witness_json == "null") fs.witness_json = mk_wit(i, gpu_out[i]);
                } else if (es != 0 && gs == 0) {
                    fs.collapsed_to_zero++;
                    if (fs.witness_json == "null") fs.witness_json = mk_wit(i, gpu_out[i]);
                } else if (es == 0 && gs != 0) {
                    fs.false_nonzero++;
                    if (fs.witness_json == "null") fs.witness_json = mk_wit(i, gpu_out[i]);
                }
            }
            if (swap_out != nullptr) {
                int sws = sgn_f32((*swap_out)[i]);
                if (gs + sws != 0) fs.antisym_violations++;
            }
        }
        return fs;
    };

    // Device allocations for FP32/FP64 modes
    float *d_a32, *d_b32, *d_c32, *d_d32, *d_det32, *d_det32_sw;
    double *d_a64, *d_b64, *d_c64, *d_d64, *d_det64, *d_det64_sw;
    float *d_K, *d_W1, *d_W2, *d_C0, *d_kura;
    float *d_L, *d_R, *d_MU, *d_E0, *d_orb;
    float *d_Xfw, *d_fw_unc, *d_fw_mc;
    int *d_tidx;
    float *d_Xd, *d_W1d, *d_W2d, *d_dot;

    CUDA_CHECK(cudaMalloc(&d_a32, N_SCHUR32 * 4));
    CUDA_CHECK(cudaMalloc(&d_b32, N_SCHUR32 * 4));
    CUDA_CHECK(cudaMalloc(&d_c32, N_SCHUR32 * 4));
    CUDA_CHECK(cudaMalloc(&d_d32, N_SCHUR32 * 4));
    CUDA_CHECK(cudaMalloc(&d_det32, N_SCHUR32 * 4));
    CUDA_CHECK(cudaMalloc(&d_det32_sw, N_SCHUR32 * 4));

    CUDA_CHECK(cudaMalloc(&d_a64, N_SCHUR64 * 8));
    CUDA_CHECK(cudaMalloc(&d_b64, N_SCHUR64 * 8));
    CUDA_CHECK(cudaMalloc(&d_c64, N_SCHUR64 * 8));
    CUDA_CHECK(cudaMalloc(&d_d64, N_SCHUR64 * 8));
    CUDA_CHECK(cudaMalloc(&d_det64, N_SCHUR64 * 8));
    CUDA_CHECK(cudaMalloc(&d_det64_sw, N_SCHUR64 * 8));

    CUDA_CHECK(cudaMalloc(&d_K, N_KURA * 4));
    CUDA_CHECK(cudaMalloc(&d_W1, N_KURA * 4));
    CUDA_CHECK(cudaMalloc(&d_W2, N_KURA * 4));
    CUDA_CHECK(cudaMalloc(&d_C0, N_KURA * 4));
    CUDA_CHECK(cudaMalloc(&d_kura, N_KURA * 4));

    CUDA_CHECK(cudaMalloc(&d_L, N_ORB * 4));
    CUDA_CHECK(cudaMalloc(&d_R, N_ORB * 4));
    CUDA_CHECK(cudaMalloc(&d_MU, N_ORB * 4));
    CUDA_CHECK(cudaMalloc(&d_E0, N_ORB * 4));
    CUDA_CHECK(cudaMalloc(&d_orb, N_ORB * 4));

    CUDA_CHECK(cudaMalloc(&d_Xfw, N_FWHT * 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_tidx, N_FWHT * 4));
    CUDA_CHECK(cudaMalloc(&d_fw_unc, N_FWHT * 4));
    CUDA_CHECK(cudaMalloc(&d_fw_mc, N_FWHT * 4));

    CUDA_CHECK(cudaMalloc(&d_Xd, N_DOT * 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_W1d, N_DOT * 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_W2d, N_DOT * 16 * 4));
    CUDA_CHECK(cudaMalloc(&d_dot, N_DOT * 4));

    CUDA_CHECK(cudaMemcpy(d_a32, h_a32.data(), N_SCHUR32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b32, h_b32.data(), N_SCHUR32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c32, h_c32.data(), N_SCHUR32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d32, h_d32.data(), N_SCHUR32 * 4, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_a64, h_a64.data(), N_SCHUR64 * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b64, h_b64.data(), N_SCHUR64 * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c64, h_c64.data(), N_SCHUR64 * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_d64, h_d64.data(), N_SCHUR64 * 8, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), N_KURA * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W1, h_W1.data(), N_KURA * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W2, h_W2.data(), N_KURA * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_C0, h_C0.data(), N_KURA * 4, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_L, h_L.data(), N_ORB * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_R, h_R.data(), N_ORB * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_MU, h_MU.data(), N_ORB * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_E0, h_E0.data(), N_ORB * 4, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_Xfw, h_Xfw.data(), N_FWHT * 16 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tidx, h_tidx.data(), N_FWHT * 4, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_Xd, h_Xd.data(), N_DOT * 16 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W1d, h_W1d.data(), N_DOT * 16 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W2d, h_W2d.data(), N_DOT * 16 * 4, cudaMemcpyHostToDevice));

    // Separate kernel launches prevent -O3 CSE of (b*c - a*d) = -(a*d - b*c),
    // exposing genuine FFMA/DFMA antisymmetry violations!
    k_schur_fp32<<<(N_SCHUR32 + 255) / 256, 256>>>(d_a32, d_b32, d_c32, d_d32, d_det32, N_SCHUR32);
    k_schur_fp32<<<(N_SCHUR32 + 255) / 256, 256>>>(d_b32, d_a32, d_d32, d_c32, d_det32_sw, N_SCHUR32);
    k_schur_fp64<<<(N_SCHUR64 + 255) / 256, 256>>>(d_a64, d_b64, d_c64, d_d64, d_det64, N_SCHUR64);
    k_schur_fp64<<<(N_SCHUR64 + 255) / 256, 256>>>(d_b64, d_a64, d_d64, d_c64, d_det64_sw, N_SCHUR64);
    k_kuramoto_fp32<<<(N_KURA + 255) / 256, 256>>>(d_K, d_W1, d_W2, d_C0, d_kura, N_KURA);
    k_orbital_fp32<<<(N_ORB + 255) / 256, 256>>>(d_L, d_R, d_MU, d_E0, d_orb, N_ORB);
    k_fwht16_cliff_fp32<<<(N_FWHT + 255) / 256, 256>>>(d_Xfw, d_tidx, d_fw_unc, d_fw_mc, N_FWHT);
    k_dot_margin_fp32<<<(N_DOT + 255) / 256, 256>>>(d_Xd, d_W1d, d_W2d, d_dot, N_DOT);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> o_det32(N_SCHUR32), o_det32_sw(N_SCHUR32);
    std::vector<double> o_det64(N_SCHUR64), o_det64_sw(N_SCHUR64);
    std::vector<float> o_kura(N_KURA), o_orb(N_ORB), o_fw_unc(N_FWHT), o_fw_mc(N_FWHT), o_dot(N_DOT);

    CUDA_CHECK(cudaMemcpy(o_det32.data(), d_det32, N_SCHUR32 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_det32_sw.data(), d_det32_sw, N_SCHUR32 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_det64.data(), d_det64, N_SCHUR64 * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_det64_sw.data(), d_det64_sw, N_SCHUR64 * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_kura.data(), d_kura, N_KURA * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_orb.data(), d_orb, N_ORB * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_fw_unc.data(), d_fw_unc, N_FWHT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_fw_mc.data(), d_fw_mc, N_FWHT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_dot.data(), d_dot, N_DOT * 4, cudaMemcpyDeviceToHost));

    // Evaluate stats
    auto fs_s32 = eval_stats_f32(o_det32, exact_sgn_s32, exact_val_s32, &o_det32_sw, [&](int i, float got) {
        std::ostringstream s;
        s << "{\"case\":" << i << ",\"a\":" << (int64_t)h_a32[i] << ",\"b\":" << (int64_t)h_b32[i]
          << ",\"c\":" << (int64_t)h_c32[i] << ",\"d\":" << (int64_t)h_d32[i]
          << ",\"exact\":" << exact_val_s32[i] << ",\"gpu\":" << std::setprecision(9) << got
          << ",\"gpu_hex\":\"" << hex_f32(got) << "\",\"gpu_swap\":" << o_det32_sw[i] << "}";
        return s.str();
    });

    FlipStats fs_s64;
    fs_s64.total = N_SCHUR64;
    for (int i = 0; i < N_SCHUR64; ++i) {
        int gs = sgn_f64(o_det64[i]);
        int es = exact_sgn_s64[i];
        int sws = sgn_f64(o_det64_sw[i]);
        if (gs + sws != 0) fs_s64.antisym_violations++;
        if (gs != es) {
            fs_s64.any_sign_mismatch++;
            if (es != 0 && gs == -es) {
                fs_s64.sign_flips++;
                if (fs_s64.witness_json == "null") {
                    std::ostringstream s;
                    s << "{\"case\":" << i << ",\"a\":" << (int64_t)h_a64[i] << ",\"b\":" << (int64_t)h_b64[i]
                      << ",\"c\":" << (int64_t)h_c64[i] << ",\"d\":" << (int64_t)h_d64[i]
                      << ",\"exact\":" << exact_val_s64[i] << ",\"gpu\":" << std::setprecision(17) << o_det64[i]
                      << ",\"gpu_hex\":\"" << hex_f64(o_det64[i]) << "\",\"gpu_swap\":" << o_det64_sw[i] << "}";
                    fs_s64.witness_json = s.str();
                }
            } else if (es != 0 && gs == 0) {
                fs_s64.collapsed_to_zero++;
                if (fs_s64.witness_json == "null") {
                    std::ostringstream s;
                    s << "{\"case\":" << i << ",\"a\":" << (int64_t)h_a64[i] << ",\"b\":" << (int64_t)h_b64[i]
                      << ",\"c\":" << (int64_t)h_c64[i] << ",\"d\":" << (int64_t)h_d64[i]
                      << ",\"exact\":" << exact_val_s64[i] << ",\"gpu\":0.0,\"gpu_swap\":" << o_det64_sw[i] << "}";
                    fs_s64.witness_json = s.str();
                }
            } else if (es == 0 && gs != 0) {
                fs_s64.false_nonzero++;
            }
        }
    }

    auto fs_kura = eval_stats_f32(o_kura, exact_sgn_kura, exact_val_kura, nullptr, [&](int i, float got) {
        std::ostringstream s;
        s << "{\"case\":" << i << ",\"K\":" << (int64_t)h_K[i] << ",\"w1\":" << (int64_t)h_W1[i]
          << ",\"w2\":" << (int64_t)h_W2[i] << ",\"c0\":" << (int64_t)h_C0[i]
          << ",\"exact\":" << exact_val_kura[i] << ",\"gpu\":" << std::setprecision(9) << got << "}";
        return s.str();
    });

    auto fs_orb = eval_stats_f32(o_orb, exact_sgn_orb, exact_num_orb, nullptr, [&](int i, float got) {
        std::ostringstream s;
        s << "{\"case\":" << i << ",\"L\":" << (int64_t)h_L[i] << ",\"r\":" << (int64_t)h_R[i]
          << ",\"mu\":" << (int64_t)h_MU[i] << ",\"E0\":" << (int64_t)h_E0[i]
          << ",\"exact_num\":" << exact_num_orb[i] << ",\"gpu\":" << std::setprecision(9) << got
          << ",\"gpu_hex\":\"" << hex_f32(got) << "\"}";
        return s.str();
    });

    auto fs_fw_unc = eval_stats_f32(o_fw_unc, exact_sgn_fw, exact_val_fw, nullptr, [&](int i, float got) {
        std::ostringstream s;
        s << "{\"case\":" << i << ",\"target_idx\":" << h_tidx[i]
          << ",\"exact_unscaled\":" << exact_val_fw[i] << ",\"gpu\":" << std::setprecision(9) << got << "}";
        return s.str();
    });

    auto fs_fw_mc = eval_stats_f32(o_fw_mc, exact_sgn_fw, exact_val_fw, nullptr, [&](int i, float got) {
        std::ostringstream s;
        s << "{\"case\":" << i << ",\"target_idx\":" << h_tidx[i]
          << ",\"exact_unscaled\":" << exact_val_fw[i] << ",\"gpu\":" << std::setprecision(9) << got << "}";
        return s.str();
    });

    auto fs_dot = eval_stats_f32(o_dot, exact_sgn_dot, exact_val_dot, nullptr, [&](int i, float got) {
        std::ostringstream s;
        s << "{\"case\":" << i << ",\"exact\":" << exact_val_dot[i]
          << ",\"gpu\":" << std::setprecision(9) << got << ",\"gpu_hex\":\"" << hex_f32(got) << "\"}";
        return s.str();
    });

    auto json_fs = [](const FlipStats& f) {
        std::ostringstream s;
        s << "{\"total\":" << f.total << ",\"sign_flips\":" << f.sign_flips
          << ",\"collapsed_to_zero\":" << f.collapsed_to_zero
          << ",\"false_nonzero\":" << f.false_nonzero
          << ",\"any_sign_mismatch\":" << f.any_sign_mismatch
          << ",\"antisym_violations\":" << f.antisym_violations
          << ",\"witness\":" << f.witness_json << "}";
        return s.str();
    };

#ifdef RUN_LOWPREC
    // Run low-precision FP16 / BF16 / NVFP4 differential sweep on Schur, FWHT, and Dot families
    float *d_s_fp16, *d_s_bf16, *d_s_fp4;
    float *d_fw_fp16_u, *d_fw_fp16_m, *d_fw_bf16_u, *d_fw_bf16_m, *d_fw_fp4_u, *d_fw_fp4_m;
    float *d_dt_fp16, *d_dt_bf16, *d_dt_fp4;
    CUDA_CHECK(cudaMalloc(&d_s_fp16, N_SCHUR32 * 4));
    CUDA_CHECK(cudaMalloc(&d_s_bf16, N_SCHUR32 * 4));
    CUDA_CHECK(cudaMalloc(&d_s_fp4, N_SCHUR32 * 4));
    CUDA_CHECK(cudaMalloc(&d_fw_fp16_u, N_FWHT * 4));
    CUDA_CHECK(cudaMalloc(&d_fw_fp16_m, N_FWHT * 4));
    CUDA_CHECK(cudaMalloc(&d_fw_bf16_u, N_FWHT * 4));
    CUDA_CHECK(cudaMalloc(&d_fw_bf16_m, N_FWHT * 4));
    CUDA_CHECK(cudaMalloc(&d_fw_fp4_u, N_FWHT * 4));
    CUDA_CHECK(cudaMalloc(&d_fw_fp4_m, N_FWHT * 4));
    CUDA_CHECK(cudaMalloc(&d_dt_fp16, N_DOT * 4));
    CUDA_CHECK(cudaMalloc(&d_dt_bf16, N_DOT * 4));
    CUDA_CHECK(cudaMalloc(&d_dt_fp4, N_DOT * 4));

    k_schur_lowprec<<<(N_SCHUR32 + 255) / 256, 256>>>(d_a32, d_b32, d_c32, d_d32, d_s_fp16, d_s_bf16, d_s_fp4, N_SCHUR32);
    k_fwht16_lowprec<<<(N_FWHT + 255) / 256, 256>>>(d_Xfw, d_tidx, d_fw_fp16_u, d_fw_fp16_m, d_fw_bf16_u, d_fw_bf16_m, d_fw_fp4_u, d_fw_fp4_m, N_FWHT);
    k_dot_margin_lowprec<<<(N_DOT + 255) / 256, 256>>>(d_Xd, d_W1d, d_W2d, d_dt_fp16, d_dt_bf16, d_dt_fp4, N_DOT);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> s_fp16(N_SCHUR32), s_bf16(N_SCHUR32), s_fp4(N_SCHUR32);
    std::vector<float> fw_fp16_u(N_FWHT), fw_fp16_m(N_FWHT), fw_bf16_u(N_FWHT), fw_bf16_m(N_FWHT), fw_fp4_u(N_FWHT), fw_fp4_m(N_FWHT);
    std::vector<float> dt_fp16(N_DOT), dt_bf16(N_DOT), dt_fp4(N_DOT);
    CUDA_CHECK(cudaMemcpy(s_fp16.data(), d_s_fp16, N_SCHUR32 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_bf16.data(), d_s_bf16, N_SCHUR32 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s_fp4.data(), d_s_fp4, N_SCHUR32 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fw_fp16_u.data(), d_fw_fp16_u, N_FWHT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fw_fp16_m.data(), d_fw_fp16_m, N_FWHT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fw_bf16_u.data(), d_fw_bf16_u, N_FWHT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fw_bf16_m.data(), d_fw_bf16_m, N_FWHT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fw_fp4_u.data(), d_fw_fp4_u, N_FWHT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(fw_fp4_m.data(), d_fw_fp4_m, N_FWHT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dt_fp16.data(), d_dt_fp16, N_DOT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dt_bf16.data(), d_dt_bf16, N_DOT * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dt_fp4.data(), d_dt_fp4, N_DOT * 4, cudaMemcpyDeviceToHost));

    auto null_wit = [](int, float) { return std::string("null"); };
    auto lp_s_fp16 = eval_stats_f32(s_fp16, exact_sgn_s32, exact_val_s32, nullptr, null_wit);
    auto lp_s_bf16 = eval_stats_f32(s_bf16, exact_sgn_s32, exact_val_s32, nullptr, null_wit);
    auto lp_s_fp4 = eval_stats_f32(s_fp4, exact_sgn_s32, exact_val_s32, nullptr, null_wit);
    auto lp_fw_fp16_u = eval_stats_f32(fw_fp16_u, exact_sgn_fw, exact_val_fw, nullptr, null_wit);
    auto lp_fw_fp16_m = eval_stats_f32(fw_fp16_m, exact_sgn_fw, exact_val_fw, nullptr, null_wit);
    auto lp_fw_bf16_u = eval_stats_f32(fw_bf16_u, exact_sgn_fw, exact_val_fw, nullptr, null_wit);
    auto lp_fw_bf16_m = eval_stats_f32(fw_bf16_m, exact_sgn_fw, exact_val_fw, nullptr, null_wit);
    auto lp_fw_fp4_u = eval_stats_f32(fw_fp4_u, exact_sgn_fw, exact_val_fw, nullptr, null_wit);
    auto lp_fw_fp4_m = eval_stats_f32(fw_fp4_m, exact_sgn_fw, exact_val_fw, nullptr, null_wit);
    auto lp_dt_fp16 = eval_stats_f32(dt_fp16, exact_sgn_dot, exact_val_dot, nullptr, null_wit);
    auto lp_dt_bf16 = eval_stats_f32(dt_bf16, exact_sgn_dot, exact_val_dot, nullptr, null_wit);
    auto lp_dt_fp4 = eval_stats_f32(dt_fp4, exact_sgn_dot, exact_val_dot, nullptr, null_wit);
#endif

    std::ofstream jf(out_path);
    jf << "{\n";
    jf << "  \"mode\": \"" << MODE_TAG << "\",\n";
    jf << "  \"total_differential_cases\": " << N_TOTAL << ",\n";
    jf << "  \"families\": {\n";
    jf << "    \"schur_fp32\": " << json_fs(fs_s32) << ",\n";
    jf << "    \"schur_fp64\": " << json_fs(fs_s64) << ",\n";
    jf << "    \"kuramoto_fp32\": " << json_fs(fs_kura) << ",\n";
    jf << "    \"orbital_fp32\": " << json_fs(fs_orb) << ",\n";
    jf << "    \"fwht16_uncentered_fp32\": " << json_fs(fs_fw_unc) << ",\n";
    jf << "    \"fwht16_mc_fp32\": " << json_fs(fs_fw_mc) << ",\n";
    jf << "    \"dot_margin_fp32\": " << json_fs(fs_dot);
#ifdef RUN_LOWPREC
    jf << ",\n";
    jf << "    \"schur_fp16\": " << json_fs(lp_s_fp16) << ",\n";
    jf << "    \"schur_bf16\": " << json_fs(lp_s_bf16) << ",\n";
    jf << "    \"schur_nvfp4\": " << json_fs(lp_s_fp4) << ",\n";
    jf << "    \"fwht16_uncentered_fp16\": " << json_fs(lp_fw_fp16_u) << ",\n";
    jf << "    \"fwht16_mc_fp16\": " << json_fs(lp_fw_fp16_m) << ",\n";
    jf << "    \"fwht16_uncentered_bf16\": " << json_fs(lp_fw_bf16_u) << ",\n";
    jf << "    \"fwht16_mc_bf16\": " << json_fs(lp_fw_bf16_m) << ",\n";
    jf << "    \"fwht16_uncentered_nvfp4\": " << json_fs(lp_fw_fp4_u) << ",\n";
    jf << "    \"fwht16_mc_nvfp4\": " << json_fs(lp_fw_fp4_m) << ",\n";
    jf << "    \"dot_margin_fp16\": " << json_fs(lp_dt_fp16) << ",\n";
    jf << "    \"dot_margin_bf16\": " << json_fs(lp_dt_bf16) << ",\n";
    jf << "    \"dot_margin_nvfp4\": " << json_fs(lp_dt_fp4) << "\n";
#else
    jf << "\n";
#endif
    jf << "  }\n}\n";
    jf.close();

    if (!signs_path.empty()) {
        std::vector<int8_t> signs;
        signs.reserve(N_TOTAL);
        for (int i = 0; i < N_SCHUR32; ++i) signs.push_back((int8_t)sgn_f32(o_det32[i]));
        for (int i = 0; i < N_SCHUR64; ++i) signs.push_back((int8_t)sgn_f64(o_det64[i]));
        for (int i = 0; i < N_KURA; ++i) signs.push_back((int8_t)sgn_f32(o_kura[i]));
        for (int i = 0; i < N_ORB; ++i) signs.push_back((int8_t)sgn_f32(o_orb[i]));
        for (int i = 0; i < N_FWHT; ++i) signs.push_back((int8_t)sgn_f32(o_fw_unc[i]));
        for (int i = 0; i < N_DOT; ++i) signs.push_back((int8_t)sgn_f32(o_dot[i]));
        std::ofstream sf(signs_path, std::ios::binary);
        sf.write(reinterpret_cast<const char*>(signs.data()), signs.size());
        sf.close();
    }

    printf("[%s] cases=%d | schur32 flips=%d zero=%d antisym=%d | schur64 flips=%d zero=%d antisym=%d | kura flips=%d | orb flips=%d | fw_unc=%d fw_mc=%d | dot=%d\n",
           MODE_TAG, N_TOTAL,
           fs_s32.sign_flips, fs_s32.collapsed_to_zero, fs_s32.antisym_violations,
           fs_s64.sign_flips, fs_s64.collapsed_to_zero, fs_s64.antisym_violations,
           fs_kura.sign_flips, fs_orb.sign_flips,
           fs_fw_unc.any_sign_mismatch, fs_fw_mc.any_sign_mismatch,
           fs_dot.any_sign_mismatch);

    return 0;
}
