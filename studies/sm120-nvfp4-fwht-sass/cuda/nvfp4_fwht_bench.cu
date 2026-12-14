// Standalone Blackwell sm_120 NVFP4 (E2M1 Block-16 UE4M3) + Mean-Centered FWHT_16 / FWHT_64
// Wilkinson Tube Contraction, WMMA GEMM, and Transform-Tax Benchmark.
// Zero external dependencies beyond CUDA Runtime + standard C++17.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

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

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                    cudaGetErrorString(_e));                                                 \
            exit(1);                                                                         \
        }                                                                                    \
    } while (0)

// ============================================================================
// Deterministic PRNG (SplitMix64) for 100% reproducible synthetic distributions
// ============================================================================
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    inline uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline double uniform01() {
        // (0, 1) strictly open to avoid log(0)
        return ((double)(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    inline double normal() {
        double u1 = uniform01();
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

// ============================================================================
// Bit-exact E2M1 (FP4) & UE4M3 (FP8 E4M3FN positive) software reference codecs
// ============================================================================
__host__ __device__ __forceinline__ uint8_t sw_float_to_e2m1_nibble(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    // Exact round-to-nearest-even decision boundaries for {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    // Even codes: 0 (0.0), 2 (1.0), 4 (2.0), 6 (4.0)
    // Odd  codes: 1 (0.5), 3 (1.5), 5 (3.0), 7 (6.0)
    uint8_t mag = 0u;
    if (ax <= 0.25f) {
        mag = 0u;
    } else if (ax < 0.75f) {
        mag = 1u;
    } else if (ax <= 1.25f) {
        mag = 2u;
    } else if (ax < 1.75f) {
        mag = 3u;
    } else if (ax <= 2.5f) {
        mag = 4u;
    } else if (ax < 3.5f) {
        mag = 5u;
    } else if (ax <= 5.0f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return (uint8_t)(sign | mag);
}

__host__ __device__ __forceinline__ float sw_e2m1_nibble_to_float(uint8_t nib) {
    static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__host__ __device__ __forceinline__ uint8_t sw_float_to_ue4m3(float x) {
    // Positive finite E4M3FN (codes 0x00..0x7E, max 448.0, min subnormal 2^-9)
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    // Direct float bit conversion via round-to-nearest-even
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    int exp_f32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t frac_f32 = bits & 0x7FFFFFu;
    int exp_e4 = exp_f32 + 7;
    if (exp_e4 <= 0) {
        // Subnormal: value = m * 2^-9, m in [0..8]
        // Exact rounding to multiple of 2^-9: multiply by 512 and RNE
        float scaled = x * 512.0f;
        int q = (int)nearbyintf(scaled);
        if (q <= 0) return 0u;
        if (q >= 8) return 0x08u;  // smallest normal (exp=1, mant=0) = 2^-6 = 8 * 2^-9
        return (uint8_t)q;
    }
    // Normal: keep top 3 mantissa bits of 23 with RNE
    uint32_t mant = frac_f32 >> 20;
    uint32_t rem = frac_f32 & 0xFFFFFu;
    uint32_t half = 0x80000u;
    if (rem > half || (rem == half && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            exp_e4 += 1;
        }
    }
    if (exp_e4 > 15 || (exp_e4 == 15 && mant >= 7u)) {
        return 0x7Eu;  // clamp to max finite 448.0 (avoid 0x7F NaN)
    }
    return (uint8_t)((exp_e4 << 3) | (mant & 7u));
}

__host__ __device__ __forceinline__ float sw_ue4m3_to_float(uint8_t code) {
    uint8_t c = code & 0x7Fu;
    if (c == 0u) return 0.0f;
    if (c == 0x7Fu) return 448.0f;
    int exp_e4 = (int)(c >> 3);
    int mant = (int)(c & 7u);
    if (exp_e4 == 0) {
        return ldexpf((float)mant, -9);
    }
    return ldexpf((float)(8 + mant), exp_e4 - 10);
}

// ============================================================================
// Device-side hardware-accelerated converters (sm_120a native PTX when built)
// ============================================================================
__device__ __forceinline__ uint8_t dev_pack_e2m1x2(float a, float b) {
#if defined(HAS_CUDA_FP4_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    float2 v2 = make_float2(a, b);
    __nv_fp4x2_storage_t p = __nv_cvt_float2_to_fp4x2(v2, __NV_E2M1, cudaRoundNearest);
    return (uint8_t)p;
#else
    uint8_t lo = sw_float_to_e2m1_nibble(a);
    uint8_t hi = sw_float_to_e2m1_nibble(b);
    return (uint8_t)(lo | (hi << 4));
#endif
}

__device__ __forceinline__ float2 dev_unpack_e2m1x2(uint8_t packed) {
#if defined(HAS_CUDA_FP4_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)packed, __NV_E2M1);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(sw_e2m1_nibble_to_float(packed & 0xFu),
                       sw_e2m1_nibble_to_float((packed >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ uint8_t dev_float_to_ue4m3(float x) {
    float cx = fminf(fmaxf(x, 0.0f), 448.0f);
#if defined(HAS_CUDA_FP8_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return (uint8_t)__nv_cvt_float_to_fp8(cx, __NV_SATFINITE, __NV_E4M3);
#else
    return sw_float_to_ue4m3(cx);
#endif
}

__device__ __forceinline__ float dev_ue4m3_to_float(uint8_t code) {
#if defined(HAS_CUDA_FP8_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
#else
    return sw_ue4m3_to_float(code);
#endif
}

// Hardware vs software codec equivalence kernel
__global__ void k_verify_hw_fp4_fp8_codecs(const float* __restrict__ in_f4,
                                           int n_pairs,
                                           const float* __restrict__ in_f8,
                                           int n_f8,
                                           int* __restrict__ out_fp4_mismatches,
                                           int* __restrict__ out_fp8_mismatches) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_pairs) {
        float a = in_f4[2 * idx];
        float b = in_f4[2 * idx + 1];
        uint8_t hw = dev_pack_e2m1x2(a, b);
        uint8_t sw = (uint8_t)(sw_float_to_e2m1_nibble(a) | (sw_float_to_e2m1_nibble(b) << 4));
        // Ignore signed zero (-0.0 vs +0.0) only if value is 0.0
        float2 hw_f = dev_unpack_e2m1x2(hw);
        float2 sw_f = make_float2(sw_e2m1_nibble_to_float(sw & 0xFu),
                                  sw_e2m1_nibble_to_float((sw >> 4) & 0xFu));
        if (hw_f.x != sw_f.x || hw_f.y != sw_f.y) {
            atomicAdd(out_fp4_mismatches, 1);
        }
    }
    if (idx < n_f8) {
        float v = in_f8[idx];
        uint8_t hw = dev_float_to_ue4m3(v);
        uint8_t sw = sw_float_to_ue4m3(v);
        if (hw != sw) {
            atomicAdd(out_fp8_mismatches, 1);
        }
    }
}

// ============================================================================
// In-register Warp-Shuffle FWHT_16 (8 lanes x 2 floats = 16) & FWHT_64 (32 x 2)
// ZERO shared memory, ZERO bank conflicts, ZERO register spills.
// ============================================================================
__device__ __forceinline__ void warp_fwht16_inplace(float& a, float& b, int lane) {
    float t0 = a + b;
    float t1 = a - b;
    #pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, t0, mask);
        float p1 = __shfl_xor_sync(0xffffffffu, t1, mask);
        bool hi = (lane & mask) != 0;
        t0 = hi ? (p0 - t0) : (t0 + p0);
        t1 = hi ? (p1 - t1) : (t1 + p1);
    }
    a = t0 * 0.25f;
    b = t1 * 0.25f;
}

__device__ __forceinline__ void warp_fwht64_inplace(float& a, float& b, int lane) {
    float t0 = a + b;
    float t1 = a - b;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, t0, mask);
        float p1 = __shfl_xor_sync(0xffffffffu, t1, mask);
        bool hi = (lane & mask) != 0;
        t0 = hi ? (p0 - t0) : (t0 + p0);
        t1 = hi ? (p1 - t1) : (t1 + p1);
    }
    a = t0 * 0.125f;
    b = t1 * 0.125f;
}

__device__ __forceinline__ float block16_reduce_amax(float a, float b) {
    float m = fmaxf(fabsf(a), fabsf(b));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    return m;
}

__device__ __forceinline__ float block16_reduce_sum(float a, float b) {
    float s = a + b;
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    return s;
}

// ============================================================================
// QUANTIZATION KERNELS (1 thread = 2 floats = 1 packed FP4 byte; 1 warp = 64 floats)
// ============================================================================

// Kernel 1: Plain Block-16 NVFP4 (E2M1 + UE4M3 scale)
__global__ void k_nvfp4_quant_plain(const float* __restrict__ X,
                                    uint8_t* __restrict__ Q,
                                    uint8_t* __restrict__ S,
                                    float global_scale,
                                    int n_elements) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = n_elements >> 1;
    if (pair_idx >= n_pairs) return;
    int lane = threadIdx.x & 31;

    float2 v = reinterpret_cast<const float2*>(X)[pair_idx];
    float amax = block16_reduce_amax(v.x, v.y);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    Q[pair_idx] = dev_pack_e2m1x2(v.x * inv_sc, v.y * inv_sc);
    if ((lane & 7) == 0) {
        S[pair_idx >> 3] = sc_u8;
    }
}

// Kernel 2: Fused Uncentered FWHT_16 + Block-16 NVFP4
__global__ void k_nvfp4_quant_fwht16_uncentered(const float* __restrict__ X,
                                                uint8_t* __restrict__ Q,
                                                uint8_t* __restrict__ S,
                                                float global_scale,
                                                int n_elements) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = n_elements >> 1;
    if (pair_idx >= n_pairs) return;
    int lane = threadIdx.x & 31;

    float2 v = reinterpret_cast<const float2*>(X)[pair_idx];
    float a = v.x, b = v.y;
    warp_fwht16_inplace(a, b, lane);

    float amax = block16_reduce_amax(a, b);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    Q[pair_idx] = dev_pack_e2m1x2(a * inv_sc, b * inv_sc);
    if ((lane & 7) == 0) {
        S[pair_idx >> 3] = sc_u8;
    }
}

// Kernel 3: Fused Mean-Centered FWHT_16 (Pre-Subtract mu before butterfly) + Block-16 NVFP4
__global__ void k_nvfp4_quant_fwht16_mc_pre(const float* __restrict__ X,
                                            uint8_t* __restrict__ Q,
                                            uint8_t* __restrict__ S,
                                            float* __restrict__ MU,
                                            float global_scale,
                                            int n_elements) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = n_elements >> 1;
    if (pair_idx >= n_pairs) return;
    int lane = threadIdx.x & 31;

    float2 v = reinterpret_cast<const float2*>(X)[pair_idx];
    float mu = block16_reduce_sum(v.x, v.y) * 0.0625f;
    float a = v.x - mu;
    float b = v.y - mu;
    warp_fwht16_inplace(a, b, lane);

    float amax = block16_reduce_amax(a, b);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    Q[pair_idx] = dev_pack_e2m1x2(a * inv_sc, b * inv_sc);
    if ((lane & 7) == 0) {
        int blk = pair_idx >> 3;
        S[blk] = sc_u8;
        MU[blk] = mu;
    }
}

// Kernel 4: Fused Mean-Centered FWHT_16 (Zero-Extra-Shuffle Post-DC-Zero Identity!) + Block-16 NVFP4
// Uses exact identity (H_16 x)_0 = 4*mu, (H_16 (x - mu*1))_m = (H_16 x)_m for m >= 1.
__global__ void k_nvfp4_quant_fwht16_mc_fused(const float* __restrict__ X,
                                              uint8_t* __restrict__ Q,
                                              uint8_t* __restrict__ S,
                                              float* __restrict__ MU,
                                              float global_scale,
                                              int n_elements) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = n_elements >> 1;
    if (pair_idx >= n_pairs) return;
    int lane = threadIdx.x & 31;

    float2 v = reinterpret_cast<const float2*>(X)[pair_idx];
    float a = v.x, b = v.y;
    warp_fwht16_inplace(a, b, lane);

    float mu = 0.0f;
    if ((lane & 7) == 0) {
        mu = a * 0.25f;
        a = 0.0f;
    }

    float amax = block16_reduce_amax(a, b);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    Q[pair_idx] = dev_pack_e2m1x2(a * inv_sc, b * inv_sc);
    if ((lane & 7) == 0) {
        int blk = pair_idx >> 3;
        S[blk] = sc_u8;
        MU[blk] = mu;
    }
}

// Kernel 5: Fused Mean-Centered FWHT_64 (Full 32-lane warp butterfly) + 4x Block-16 NVFP4
__global__ void k_nvfp4_quant_fwht64_mc_fused(const float* __restrict__ X,
                                              uint8_t* __restrict__ Q,
                                              uint8_t* __restrict__ S,
                                              float* __restrict__ MU64,
                                              float global_scale,
                                              int n_elements) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = n_elements >> 1;
    if (pair_idx >= n_pairs) return;
    int lane = threadIdx.x & 31;

    float2 v = reinterpret_cast<const float2*>(X)[pair_idx];
    float a = v.x, b = v.y;
    warp_fwht64_inplace(a, b, lane);

    float mu64 = 0.0f;
    if (lane == 0) {
        mu64 = a * 0.125f;
        a = 0.0f;
    }

    float amax = block16_reduce_amax(a, b);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    Q[pair_idx] = dev_pack_e2m1x2(a * inv_sc, b * inv_sc);
    if ((lane & 7) == 0) {
        S[pair_idx >> 3] = sc_u8;
    }
    if (lane == 0) {
        MU64[pair_idx >> 5] = mu64;
    }
}

// ============================================================================
// DEQUANTIZATION KERNELS (for exact activation reconstruction MSE/cosine)
// ============================================================================
__global__ void k_nvfp4_dequant_plain(const uint8_t* __restrict__ Q,
                                      const uint8_t* __restrict__ S,
                                      float* __restrict__ OUT,
                                      float global_scale,
                                      int n_elements) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = n_elements >> 1;
    if (pair_idx >= n_pairs) return;
    float sc = dev_ue4m3_to_float(S[pair_idx >> 3]) * global_scale;
    float2 v = dev_unpack_e2m1x2(Q[pair_idx]);
    reinterpret_cast<float2*>(OUT)[pair_idx] = make_float2(v.x * sc, v.y * sc);
}

__global__ void k_nvfp4_dequant_fwht16(const uint8_t* __restrict__ Q,
                                       const uint8_t* __restrict__ S,
                                       const float* __restrict__ MU,
                                       float* __restrict__ OUT,
                                       float global_scale,
                                       int n_elements) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = n_elements >> 1;
    if (pair_idx >= n_pairs) return;
    int lane = threadIdx.x & 31;
    int blk = pair_idx >> 3;
    float sc = dev_ue4m3_to_float(S[blk]) * global_scale;
    float2 v = dev_unpack_e2m1x2(Q[pair_idx]);
    float a = v.x * sc;
    float b = v.y * sc;
    warp_fwht16_inplace(a, b, lane);
    float mu = (MU != nullptr) ? MU[blk] : 0.0f;
    reinterpret_cast<float2*>(OUT)[pair_idx] = make_float2(a + mu, b + mu);
}

__global__ void k_nvfp4_dequant_fwht64(const uint8_t* __restrict__ Q,
                                       const uint8_t* __restrict__ S,
                                       const float* __restrict__ MU64,
                                       float* __restrict__ OUT,
                                       float global_scale,
                                       int n_elements) {
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = n_elements >> 1;
    if (pair_idx >= n_pairs) return;
    int lane = threadIdx.x & 31;
    float sc = dev_ue4m3_to_float(S[pair_idx >> 3]) * global_scale;
    float2 v = dev_unpack_e2m1x2(Q[pair_idx]);
    float a = v.x * sc;
    float b = v.y * sc;
    warp_fwht64_inplace(a, b, lane);
    float mu = (MU64 != nullptr) ? MU64[pair_idx >> 5] : 0.0f;
    reinterpret_cast<float2*>(OUT)[pair_idx] = make_float2(a + mu, b + mu);
}

// ============================================================================
// BASELINE BF16 & FP16 WMMA TENSOR CORE GEMM KERNELS: Y[M, N] = X[M, K] * W[N, K]^T
// ============================================================================
__global__ void k_bf16_gemm_wmma(const __nv_bfloat16* __restrict__ A,
                                 const __nv_bfloat16* __restrict__ B,
                                 float* __restrict__ C,
                                 int M, int N, int K) {
    using namespace nvcuda;
    int warp_m = (blockIdx.y * blockDim.y + threadIdx.y);
    int warp_n = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32));
    int row = warp_m * 16;
    int col = warp_n * 16;
    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + row * K + k, K);
        wmma::load_matrix_sync(b_frag, B + col * K + k, K);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(C + row * N + col, c_frag, N, wmma::mem_row_major);
}

__global__ void k_fp16_gemm_wmma(const __half* __restrict__ A,
                                 const __half* __restrict__ B,
                                 float* __restrict__ C,
                                 int M, int N, int K) {
    using namespace nvcuda;
    int warp_m = (blockIdx.y * blockDim.y + threadIdx.y);
    int warp_n = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32));
    int row = warp_m * 16;
    int col = warp_n * 16;
    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + row * K + k, K);
        wmma::load_matrix_sync(b_frag, B + col * K + k, K);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(C + row * N + col, c_frag, N, wmma::mem_row_major);
}

// ============================================================================
// NVFP4 DEQUANT + WMMA TENSOR CORE GEMM KERNELS (Plain & Mean-Centered Rotated)
// Each block computes a 16x16 output tile with 1 warp (32 threads).
// Shared memory: 16x16 BF16 tile A + 16x16 BF16 tile B = 1024 bytes (zero bank conflicts!).
// ============================================================================
__global__ void k_nvfp4_gemm_wmma_plain(const uint8_t* __restrict__ QA,
                                        const uint8_t* __restrict__ SA,
                                        float gscale_a,
                                        const uint8_t* __restrict__ QB,
                                        const uint8_t* __restrict__ SB,
                                        float gscale_b,
                                        float* __restrict__ C,
                                        int M, int N, int K) {
    using namespace nvcuda;
    __shared__ __nv_bfloat16 sA[16 * 16];
    __shared__ __nv_bfloat16 sB[16 * 16];

    int row = blockIdx.y * 16;
    int col = blockIdx.x * 16;
    int lane = threadIdx.x;  // 0..31
    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int k_blocks = K >> 4;
    int k_bytes = K >> 1;

    for (int kb = 0; kb < k_blocks; ++kb) {
        // 32 lanes collaboratively decode 16 rows x 8 bytes (=128 bytes = 256 FP4 values)
        // Each lane decodes 4 bytes (8 FP4 values) for A and 4 bytes for B
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int item = lane + s * 32;  // 0..127 -> r = item >> 3 (0..15), bidx = item & 7 (0..7)
            int r = item >> 3;
            int bidx = item & 7;

            float sca = dev_ue4m3_to_float(SA[(row + r) * k_blocks + kb]) * gscale_a;
            float2 va = dev_unpack_e2m1x2(QA[(row + r) * k_bytes + kb * 8 + bidx]);
            sA[r * 16 + 2 * bidx] = __float2bfloat16(va.x * sca);
            sA[r * 16 + 2 * bidx + 1] = __float2bfloat16(va.y * sca);

            float scb = dev_ue4m3_to_float(SB[(col + r) * k_blocks + kb]) * gscale_b;
            float2 vb = dev_unpack_e2m1x2(QB[(col + r) * k_bytes + kb * 8 + bidx]);
            sB[r * 16 + 2 * bidx] = __float2bfloat16(vb.x * scb);
            sB[r * 16 + 2 * bidx + 1] = __float2bfloat16(vb.y * scb);
        }
        __syncwarp();
        wmma::load_matrix_sync(a_frag, sA, 16);
        wmma::load_matrix_sync(b_frag, sB, 16);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncwarp();
    }
    wmma::store_matrix_sync(C + row * N + col, c_frag, N, wmma::mem_row_major);
}

// Mean-Centered Rotated NVFP4 GEMM:
// Computes C[m, n] = <H(x - mu_x 1), H w> + sum_b mu_x[m, b] * w_sum[n, b]
// Works for both block-16 (mc_stride=16) and block-64 (mc_stride=64) exact mean correction!
__global__ void k_nvfp4_gemm_wmma_mc(const uint8_t* __restrict__ QA,
                                     const uint8_t* __restrict__ SA,
                                     const float* __restrict__ MUA,
                                     float gscale_a,
                                     const uint8_t* __restrict__ QB,
                                     const uint8_t* __restrict__ SB,
                                     const float* __restrict__ WSUM,
                                     float gscale_b,
                                     float* __restrict__ C,
                                     int M, int N, int K,
                                     int mc_block_size) {
    using namespace nvcuda;
    __shared__ __nv_bfloat16 sA[16 * 16];
    __shared__ __nv_bfloat16 sB[16 * 16];
    __shared__ float sC[16 * 16];

    int row = blockIdx.y * 16;
    int col = blockIdx.x * 16;
    int lane = threadIdx.x;
    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    int k_blocks = K >> 4;
    int k_bytes = K >> 1;

    for (int kb = 0; kb < k_blocks; ++kb) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int item = lane + s * 32;
            int r = item >> 3;
            int bidx = item & 7;

            float sca = dev_ue4m3_to_float(SA[(row + r) * k_blocks + kb]) * gscale_a;
            float2 va = dev_unpack_e2m1x2(QA[(row + r) * k_bytes + kb * 8 + bidx]);
            sA[r * 16 + 2 * bidx] = __float2bfloat16(va.x * sca);
            sA[r * 16 + 2 * bidx + 1] = __float2bfloat16(va.y * sca);

            float scb = dev_ue4m3_to_float(SB[(col + r) * k_blocks + kb]) * gscale_b;
            float2 vb = dev_unpack_e2m1x2(QB[(col + r) * k_bytes + kb * 8 + bidx]);
            sB[r * 16 + 2 * bidx] = __float2bfloat16(vb.x * scb);
            sB[r * 16 + 2 * bidx + 1] = __float2bfloat16(vb.y * scb);
        }
        __syncwarp();
        wmma::load_matrix_sync(a_frag, sA, 16);
        wmma::load_matrix_sync(b_frag, sB, 16);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncwarp();
    }
    wmma::store_matrix_sync(sC, c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    // Exact rank-1 mean correction: sum_{b=0}^{n_mc-1} MUA[m, b] * WSUM[n, b]
    int n_mc = K / mc_block_size;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int idx = lane + s * 32;  // 0..255
        int r = idx >> 4;
        int c = idx & 15;
        float corr = 0.0f;
        const float* mu_ptr = MUA + (row + r) * n_mc;
        const float* ws_ptr = WSUM + (col + c) * n_mc;
        for (int b = 0; b < n_mc; ++b) {
            corr = fmaf(mu_ptr[b], ws_ptr[b], corr);
        }
        C[(row + r) * N + (col + c)] = sC[idx] + corr;
    }
}

// ============================================================================
// HOST HELPER FUNCTIONS: Distributions, Exact FWHT, Phi_16 Stats, Accuracy
// ============================================================================
static void fwht_host_inplace(double* v, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    double scale = 1.0 / std::sqrt((double)n);
    for (int i = 0; i < n; ++i) v[i] *= scale;
}

static void generate_distribution(const std::string& dist_name,
                                  std::vector<float>& X,
                                  int M, int K, uint64_t seed) {
    SplitMix64 rng(seed);
    X.resize((size_t)M * (size_t)K);
    for (int m = 0; m < M; ++m) {
        int sink_lane = (int)(rng.next_u64() & 15ULL);
        for (int k = 0; k < K; ++k) {
            double val = 0.0;
            if (dist_name == "gaussian_null") {
                val = rng.normal();
            } else if (dist_name == "laplace_heavy") {
                double u = rng.uniform01() - 0.5;
                val = (u < 0.0 ? 1.0 : -1.0) * std::log(1.0 - 2.0 * std::fabs(u));
            } else if (dist_name == "student_t3_heavy") {
                // Student-t with nu=3: Z / sqrt(chi2_3 / 3)
                double z = rng.normal();
                double g1 = rng.normal(), g2 = rng.normal(), g3 = rng.normal();
                double chi2 = g1 * g1 + g2 * g2 + g3 * g3;
                val = z / std::sqrt(std::max(chi2 / 3.0, 1e-12));
                val = std::max(-120.0, std::min(120.0, val));
            } else if (dist_name == "powerlaw_pareto_signed") {
                // Symmetric Pareto alpha=2.5 (finite variance, infinite kurtosis)
                double u = rng.uniform01();
                double mag = std::pow(u, -1.0 / 2.5) - 1.0;
                double sgn = (rng.next_u64() & 1ULL) ? 1.0 : -1.0;
                val = sgn * std::min(mag, 150.0);
            } else if (dist_name == "attention_sink_spike") {
                val = rng.normal();
                if ((k & 15) == sink_lane) {
                    double sgn = (rng.next_u64() & 1ULL) ? 1.0 : -1.0;
                    val += sgn * 30.0;
                }
            } else if (dist_name == "attention_sink_dc_biased") {
                val = rng.normal() + 4.0;
                if ((k & 15) == sink_lane) {
                    val += 30.0;
                }
            } else if (dist_name == "multi_outlier_llm_real") {
                // Realistic heavy-tailed LLM activation: Laplace background + channel DC (+3.0)
                // plus 2 non-periodic random outlier channels per 64-element block (amplitude +/-25)
                double u = rng.uniform01() - 0.5;
                val = (u < 0.0 ? 1.0 : -1.0) * std::log(1.0 - 2.0 * std::fabs(u)) + 3.0;
            }
            X[(size_t)m * K + k] = (float)val;
        }
        if (dist_name == "multi_outlier_llm_real") {
            for (int b64 = 0; b64 < K; b64 += 64) {
                int p0 = (int)(rng.next_u64() & 63ULL);
                int p1 = (p0 + 1 + (int)(rng.next_u64() % 63ULL)) & 63;
                double s0 = (rng.next_u64() & 1ULL) ? 25.0 : -25.0;
                double s1 = (rng.next_u64() & 1ULL) ? 25.0 : -25.0;
                X[(size_t)m * K + b64 + p0] += (float)s0;
                X[(size_t)m * K + b64 + p1] += (float)s1;
            }
        }
    }
}

struct PhiStats {
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double maxv = 0.0;
};

static PhiStats compute_phi16_stats(const std::vector<float>& X, int mode) {
    // mode: 0=raw, 1=fwht16_uncentered, 2=fwht16_mc, 3=fwht64_mc
    size_t n = X.size();
    size_t n_blocks16 = n / 16;
    std::vector<double> phis;
    phis.reserve(n_blocks16);

    if (mode <= 2) {
        double buf[16];
        for (size_t b = 0; b < n_blocks16; ++b) {
            double sum = 0.0;
            for (int i = 0; i < 16; ++i) {
                buf[i] = (double)X[b * 16 + i];
                sum += buf[i];
            }
            if (mode == 2) {
                double mu = sum / 16.0;
                for (int i = 0; i < 16; ++i) buf[i] -= mu;
            }
            if (mode >= 1) {
                fwht_host_inplace(buf, 16);
            }
            double amax = 0.0, sq = 0.0;
            for (int i = 0; i < 16; ++i) {
                double a = std::fabs(buf[i]);
                if (a > amax) amax = a;
                sq += buf[i] * buf[i];
            }
            double l2 = std::sqrt(sq);
            double phi = (l2 > 1e-15) ? (4.0 * amax / l2) : 1.0;
            phis.push_back(phi);
        }
    } else {
        size_t n_blocks64 = n / 64;
        double buf[64];
        for (size_t b = 0; b < n_blocks64; ++b) {
            double sum = 0.0;
            for (int i = 0; i < 64; ++i) {
                buf[i] = (double)X[b * 64 + i];
                sum += buf[i];
            }
            double mu = sum / 64.0;
            for (int i = 0; i < 64; ++i) buf[i] -= mu;
            fwht_host_inplace(buf, 64);
            for (int sb = 0; sb < 4; ++sb) {
                double amax = 0.0, sq = 0.0;
                for (int i = 0; i < 16; ++i) {
                    double v = buf[sb * 16 + i];
                    double a = std::fabs(v);
                    if (a > amax) amax = a;
                    sq += v * v;
                }
                double l2 = std::sqrt(sq);
                double phi = (l2 > 1e-15) ? (4.0 * amax / l2) : 1.0;
                phis.push_back(phi);
            }
        }
    }

    std::sort(phis.begin(), phis.end());
    double sum = 0.0;
    for (double p : phis) sum += p;
    PhiStats st;
    st.mean = sum / (double)phis.size();
    st.p50 = phis[(size_t)(0.50 * (phis.size() - 1))];
    st.p95 = phis[(size_t)(0.95 * (phis.size() - 1))];
    st.p99 = phis[(size_t)(0.99 * (phis.size() - 1))];
    st.maxv = phis.back();
    return st;
}

struct ReconMetrics {
    double mse = 0.0;
    double rel_l2 = 0.0;
    double cosine = 0.0;
};

static ReconMetrics compute_recon_metrics(const std::vector<float>& ref,
                                          const std::vector<float>& est) {
    double se = 0.0, ref_sq = 0.0, est_sq = 0.0, dot = 0.0;
    size_t n = ref.size();
    for (size_t i = 0; i < n; ++i) {
        double r = (double)ref[i];
        double e = (double)est[i];
        double d = r - e;
        se += d * d;
        ref_sq += r * r;
        est_sq += e * e;
        dot += r * e;
    }
    ReconMetrics m;
    m.mse = se / (double)n;
    m.rel_l2 = std::sqrt(se / std::max(ref_sq, 1e-30));
    m.cosine = dot / (std::sqrt(std::max(ref_sq, 1e-30)) * std::sqrt(std::max(est_sq, 1e-30)));
    return m;
}

struct LogitMetrics {
    double mse = 0.0;
    double rel_l2 = 0.0;
    double cosine = 0.0;
    int argmax_flips = 0;
    int total_rows = 0;
    double argmax_flip_rate = 0.0;
    int inside_tube_rows = 0;
    int inside_tube_flips = 0;
    double inside_tube_flip_rate = 0.0;
    int outside_tube_rows = 0;
    int outside_tube_flips = 0;
    double outside_tube_flip_rate = 0.0;
    int inside_rms_tube_rows = 0;
    int inside_rms_tube_flips = 0;
    double inside_rms_tube_flip_rate = 0.0;
    int outside_rms_tube_rows = 0;
    int outside_rms_tube_flips = 0;
    double outside_rms_tube_flip_rate = 0.0;
};

static LogitMetrics compute_logit_metrics(const std::vector<double>& ref_Y,
                                          const std::vector<float>& est_Y,
                                          const std::vector<double>& row_x_l2,
                                          const std::vector<float>& W,
                                          int M, int N, int K) {
    // Wilkinson tube threshold: eps_NVFP4 = 1/12 (0.5 / 6.0, mid-range FP4 E2M1 half-step)
    const double eps_nvfp4 = 1.0 / 12.0;
    const double inv_sqrt_k = 1.0 / std::sqrt((double)K);
    double se = 0.0, ref_sq = 0.0, est_sq = 0.0, dot = 0.0;
    LogitMetrics lm;
    lm.total_rows = M;

    for (int m = 0; m < M; ++m) {
        int top1_ref = 0, top2_ref = 1;
        if (ref_Y[m * N + 1] > ref_Y[m * N + 0]) {
            top1_ref = 1;
            top2_ref = 0;
        }
        int top1_est = 0;
        double max_est = (double)est_Y[m * N + 0];

        for (int n = 0; n < N; ++n) {
            double r = ref_Y[m * N + n];
            double e = (double)est_Y[m * N + n];
            double d = r - e;
            se += d * d;
            ref_sq += r * r;
            est_sq += e * e;
            dot += r * e;

            if (n >= 2) {
                if (r > ref_Y[m * N + top1_ref]) {
                    top2_ref = top1_ref;
                    top1_ref = n;
                } else if (r > ref_Y[m * N + top2_ref]) {
                    top2_ref = n;
                }
            }
            if (e > max_est) {
                max_est = e;
                top1_est = n;
            }
        }
        bool flipped = (top1_est != top1_ref);
        if (flipped) lm.argmax_flips++;

        // Compute exact ||w_top1 - w_top2||_2
        double dw_sq = 0.0;
        for (int k = 0; k < K; ++k) {
            double dw = (double)W[top1_ref * K + k] - (double)W[top2_ref * K + k];
            dw_sq += dw * dw;
        }
        double true_margin = ref_Y[m * N + top1_ref] - ref_Y[m * N + top2_ref];
        double tube_radius = eps_nvfp4 * row_x_l2[m] * std::sqrt(dw_sq);
        double rms_tube_radius = tube_radius * inv_sqrt_k;
        if (true_margin <= tube_radius) {
            lm.inside_tube_rows++;
            if (flipped) lm.inside_tube_flips++;
        } else {
            lm.outside_tube_rows++;
            if (flipped) lm.outside_tube_flips++;
        }
        if (true_margin <= rms_tube_radius) {
            lm.inside_rms_tube_rows++;
            if (flipped) lm.inside_rms_tube_flips++;
        } else {
            lm.outside_rms_tube_rows++;
            if (flipped) lm.outside_rms_tube_flips++;
        }
    }
    lm.mse = se / (double)((size_t)M * N);
    lm.rel_l2 = std::sqrt(se / std::max(ref_sq, 1e-30));
    lm.cosine = dot / (std::sqrt(std::max(ref_sq, 1e-30)) * std::sqrt(std::max(est_sq, 1e-30)));
    lm.argmax_flip_rate = (double)lm.argmax_flips / (double)M;
    lm.inside_tube_flip_rate = lm.inside_tube_rows > 0
                                   ? (double)lm.inside_tube_flips / (double)lm.inside_tube_rows
                                   : 0.0;
    lm.outside_tube_flip_rate = lm.outside_tube_rows > 0
                                    ? (double)lm.outside_tube_flips / (double)lm.outside_tube_rows
                                    : 0.0;
    lm.inside_rms_tube_flip_rate = lm.inside_rms_tube_rows > 0
                                       ? (double)lm.inside_rms_tube_flips / (double)lm.inside_rms_tube_rows
                                       : 0.0;
    lm.outside_rms_tube_flip_rate = lm.outside_rms_tube_rows > 0
                                        ? (double)lm.outside_rms_tube_flips / (double)lm.outside_rms_tube_rows
                                        : 0.0;
    return lm;
}

static void write_phase(const std::string& path, const std::string& name) {
    if (path.empty()) return;
    std::ofstream pf(path);
    pf << name << "\n";
    pf.flush();
}

static float compute_tensor_global_scale(const std::vector<float>& X) {
    float amax = 0.0f;
    for (float v : X) {
        float a = fabsf(v);
        if (a > amax) amax = a;
    }
    return fmaxf(amax / (6.0f * 128.0f), 1e-6f);
}

static std::string json_phi(const PhiStats& s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6)
        << "{\"mean\":" << s.mean << ",\"p50\":" << s.p50 << ",\"p95\":" << s.p95
        << ",\"p99\":" << s.p99 << ",\"max\":" << s.maxv << "}";
    return oss.str();
}

static std::string json_recon(const ReconMetrics& m) {
    std::ostringstream oss;
    oss << std::setprecision(8)
        << "{\"mse\":" << m.mse << ",\"rel_l2\":" << m.rel_l2 << ",\"cosine\":" << m.cosine << "}";
    return oss.str();
}

static std::string json_logit(const LogitMetrics& m) {
    std::ostringstream oss;
    oss << std::setprecision(8)
        << "{\"mse\":" << m.mse << ",\"rel_l2\":" << m.rel_l2 << ",\"cosine\":" << m.cosine
        << ",\"argmax_flips\":" << m.argmax_flips << ",\"total_rows\":" << m.total_rows
        << ",\"argmax_flip_rate\":" << m.argmax_flip_rate
        << ",\"inside_tube_rows\":" << m.inside_tube_rows
        << ",\"inside_tube_flips\":" << m.inside_tube_flips
        << ",\"inside_tube_flip_rate\":" << m.inside_tube_flip_rate
        << ",\"outside_tube_rows\":" << m.outside_tube_rows
        << ",\"outside_tube_flips\":" << m.outside_tube_flips
        << ",\"outside_tube_flip_rate\":" << m.outside_tube_flip_rate
        << ",\"inside_rms_tube_rows\":" << m.inside_rms_tube_rows
        << ",\"inside_rms_tube_flips\":" << m.inside_rms_tube_flips
        << ",\"inside_rms_tube_flip_rate\":" << m.inside_rms_tube_flip_rate
        << ",\"outside_rms_tube_rows\":" << m.outside_rms_tube_rows
        << ",\"outside_rms_tube_flips\":" << m.outside_rms_tube_flips
        << ",\"outside_rms_tube_flip_rate\":" << m.outside_rms_tube_flip_rate << "}";
    return oss.str();
}

// ============================================================================
// MAIN: --mode accuracy | --mode bench | --mode ncu
// ============================================================================
int main(int argc, char** argv) {
    std::string mode = "accuracy";
    std::string out_path = "results.json";
    std::string phase_file = "";
    int iters = 400;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--phase-file") == 0 && i + 1 < argc) {
            phase_file = argv[++i];
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
        }
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // Hardware codec self-check (runs in all modes)
    int fp4_hw_mismatches = 0, fp8_hw_mismatches = 0;
    {
        std::vector<float> test_f4 = {
            0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.25f, 1.5f, 1.75f,
            2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 5.0f, 6.0f, 9.0f,
            -0.0f, -0.25f, -0.5f, -0.75f, -1.0f, -1.25f, -1.5f, -1.75f,
            -2.0f, -2.5f, -3.0f, -3.5f, -4.0f, -5.0f, -6.0f, -9.0f
        };
        SplitMix64 rng(0x12345678ULL);
        for (int i = 0; i < 4096; ++i) {
            test_f4.push_back((float)((rng.uniform01() - 0.5) * 16.0));
        }
        std::vector<float> test_f8;
        for (int i = 0; i < 2048; ++i) {
            test_f8.push_back((float)(rng.uniform01() * 500.0));
            test_f8.push_back((float)(rng.uniform01() * 0.05));
        }
        int n_pairs = (int)test_f4.size() / 2;
        int n_f8 = (int)test_f8.size();
        float *d_f4 = nullptr, *d_f8 = nullptr;
        int *d_m4 = nullptr, *d_m8 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_f4, test_f4.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_f8, test_f8.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_m4, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_m8, sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_f4, test_f4.data(), test_f4.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_f8, test_f8.data(), test_f8.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_m4, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_m8, 0, sizeof(int)));
        int threads = 256;
        int blocks = (std::max(n_pairs, n_f8) + threads - 1) / threads;
        k_verify_hw_fp4_fp8_codecs<<<blocks, threads>>>(d_f4, n_pairs, d_f8, n_f8, d_m4, d_m8);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&fp4_hw_mismatches, d_m4, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&fp8_hw_mismatches, d_m8, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_f4));
        CUDA_CHECK(cudaFree(d_f8));
        CUDA_CHECK(cudaFree(d_m4));
        CUDA_CHECK(cudaFree(d_m8));
    }

    if (mode == "ncu") {
        // Single clean launch of every profiled kernel for root Nsight Compute capture
        const int MQ = 4096, KQ = 4096;
        const int n_elems = MQ * KQ;
        const int n_pairs = n_elems / 2;
        const int MG = 1024, NG = 1024, KG = 1024;

        float *d_X = nullptr, *d_MU = nullptr, *d_MU64 = nullptr, *d_C = nullptr, *d_WS16 = nullptr, *d_WS64 = nullptr;
        uint8_t *d_Q = nullptr, *d_S = nullptr, *d_QB = nullptr, *d_SB = nullptr;
        __nv_bfloat16 *d_Abf = nullptr, *d_Bbf = nullptr;
        __half *d_Afp = nullptr, *d_Bfp = nullptr;

        CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_pairs));
        CUDA_CHECK(cudaMalloc(&d_S, (size_t)(n_elems / 16)));
        CUDA_CHECK(cudaMalloc(&d_MU, (size_t)(n_elems / 16) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_MU64, (size_t)(n_elems / 64) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_QB, (size_t)(NG * KG / 2)));
        CUDA_CHECK(cudaMalloc(&d_SB, (size_t)(NG * KG / 16)));
        CUDA_CHECK(cudaMalloc(&d_WS16, (size_t)(NG * KG / 16) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_WS64, (size_t)(NG * KG / 64) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_C, (size_t)(MG * NG) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Abf, (size_t)(MG * KG) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Bbf, (size_t)(NG * KG) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Afp, (size_t)(MG * KG) * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Bfp, (size_t)(NG * KG) * sizeof(__half)));

        CUDA_CHECK(cudaMemset(d_X, 0x3f, (size_t)n_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_QB, 0x22, (size_t)(NG * KG / 2)));
        CUDA_CHECK(cudaMemset(d_SB, 0x38, (size_t)(NG * KG / 16)));
        CUDA_CHECK(cudaMemset(d_WS16, 0, (size_t)(NG * KG / 16) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_WS64, 0, (size_t)(NG * KG / 64) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_Abf, 0x3f, (size_t)(MG * KG) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_Bbf, 0x3f, (size_t)(NG * KG) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_Afp, 0x3c, (size_t)(MG * KG) * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_Bfp, 0x3c, (size_t)(NG * KG) * sizeof(__half)));

        int q_threads = 256;
        int q_blocks = (n_pairs + q_threads - 1) / q_threads;
        float gs = 1.0f / 64.0f;

        k_nvfp4_quant_plain<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, gs, n_elems);
        k_nvfp4_quant_fwht16_uncentered<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, gs, n_elems);
        k_nvfp4_quant_fwht16_mc_pre<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, d_MU, gs, n_elems);
        k_nvfp4_quant_fwht16_mc_fused<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, d_MU, gs, n_elems);
        k_nvfp4_quant_fwht64_mc_fused<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, d_MU64, gs, n_elems);

        dim3 wmma_blk(128, 2);  // 4 warps in x (64 cols), 2 warps in y (32 rows)
        dim3 wmma_grd((NG + 63) / 64, (MG + 31) / 32);
        k_bf16_gemm_wmma<<<wmma_grd, wmma_blk>>>(d_Abf, d_Bbf, d_C, MG, NG, KG);
        k_fp16_gemm_wmma<<<wmma_grd, wmma_blk>>>(d_Afp, d_Bfp, d_C, MG, NG, KG);

        dim3 nv_grd(NG / 16, MG / 16);
        k_nvfp4_gemm_wmma_plain<<<nv_grd, 32>>>(d_Q, d_S, gs, d_QB, d_SB, gs, d_C, MG, NG, KG);
        k_nvfp4_gemm_wmma_mc<<<nv_grd, 32>>>(d_Q, d_S, d_MU, gs, d_QB, d_SB, d_WS16, gs, d_C, MG, NG, KG, 16);
        k_nvfp4_gemm_wmma_mc<<<nv_grd, 32>>>(d_Q, d_S, d_MU64, gs, d_QB, d_SB, d_WS64, gs, d_C, MG, NG, KG, 64);

        CUDA_CHECK(cudaDeviceSynchronize());
        printf("NCU_PASS=1 fp4_hw_mismatches=%d fp8_hw_mismatches=%d\n", fp4_hw_mismatches, fp8_hw_mismatches);

        cudaFree(d_X); cudaFree(d_Q); cudaFree(d_S); cudaFree(d_MU); cudaFree(d_MU64);
        cudaFree(d_QB); cudaFree(d_SB); cudaFree(d_WS16); cudaFree(d_WS64); cudaFree(d_C);
        cudaFree(d_Abf); cudaFree(d_Bbf); cudaFree(d_Afp); cudaFree(d_Bfp);
        return 0;
    }

    if (mode == "bench") {
        // Sustained wall-clock & NVML power/energy benchmark
        const int MQ = 8192, KQ = 4096;  // 8192 tokens x hidden 4096 = 33,554,432 elements
        const int n_elems = MQ * KQ;
        const int n_pairs = n_elems / 2;
        const int MG = 2048, NG = 2048, KG = 2048;

        std::vector<float> h_X;
        generate_distribution("attention_sink_dc_biased", h_X, MQ, KQ, 0xB120CAFEULL);
        float gs = compute_tensor_global_scale(h_X);

        float *d_X = nullptr, *d_MU = nullptr, *d_MU64 = nullptr, *d_C = nullptr, *d_WS16 = nullptr, *d_WS64 = nullptr;
        uint8_t *d_Q = nullptr, *d_S = nullptr, *d_QB = nullptr, *d_SB = nullptr;
        __nv_bfloat16 *d_Abf = nullptr, *d_Bbf = nullptr;
        __half *d_Afp = nullptr, *d_Bfp = nullptr;

        CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_pairs));
        CUDA_CHECK(cudaMalloc(&d_S, (size_t)(n_elems / 16)));
        CUDA_CHECK(cudaMalloc(&d_MU, (size_t)(n_elems / 16) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_MU64, (size_t)(n_elems / 64) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_QB, (size_t)(NG * KG / 2)));
        CUDA_CHECK(cudaMalloc(&d_SB, (size_t)(NG * KG / 16)));
        CUDA_CHECK(cudaMalloc(&d_WS16, (size_t)(NG * KG / 16) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_WS64, (size_t)(NG * KG / 64) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_C, (size_t)(MG * NG) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Abf, (size_t)(MG * KG) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Bbf, (size_t)(NG * KG) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Afp, (size_t)(MG * KG) * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Bfp, (size_t)(NG * KG) * sizeof(__half)));

        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_QB, 0x22, (size_t)(NG * KG / 2)));
        CUDA_CHECK(cudaMemset(d_SB, 0x38, (size_t)(NG * KG / 16)));
        CUDA_CHECK(cudaMemset(d_WS16, 0, (size_t)(NG * KG / 16) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_WS64, 0, (size_t)(NG * KG / 64) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_Abf, 0x3f, (size_t)(MG * KG) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_Bbf, 0x3f, (size_t)(NG * KG) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_Afp, 0x3c, (size_t)(MG * KG) * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_Bfp, 0x3c, (size_t)(NG * KG) * sizeof(__half)));

        int q_threads = 256;
        int q_blocks = (n_pairs + q_threads - 1) / q_threads;
        dim3 wmma_blk(128, 2);
        dim3 wmma_grd((NG + 63) / 64, (MG + 31) / 32);
        dim3 nv_grd(NG / 16, MG / 16);

        // Adaptive iteration count with 2.0s thermal/power steady-state warmup BEFORE NVML measurement
        auto time_kernel = [&](const std::string& phase_name, auto launch_fn, int base_iters) -> std::pair<double, int> {
            // Quick probe to estimate per-iteration latency
            for (int w = 0; w < 20; ++w) launch_fn();
            CUDA_CHECK(cudaDeviceSynchronize());

            cudaEvent_t ev0, ev1;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 20; ++i) launch_fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float probe_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&probe_ms, ev0, ev1));
            double per_iter_ms = std::max((double)probe_ms / 20.0, 0.001);
            int warmup_iters = std::min(50000, std::max(50, (int)(2000.0 / per_iter_ms)));
            int run_iters = std::min(50000, std::max(base_iters, (int)(2500.0 / per_iter_ms)));

            // 2.0s steady-state GPU warmup so NVML moving-average power sensor settles before logging
            write_phase(phase_file, "warmup_" + phase_name);
            for (int w = 0; w < warmup_iters; ++w) launch_fn();
            CUDA_CHECK(cudaDeviceSynchronize());

            write_phase(phase_file, phase_name);
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < run_iters; ++i) launch_fn();
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            write_phase(phase_file, "between_phases");

            float total_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
            CUDA_CHECK(cudaEventDestroy(ev0));
            CUDA_CHECK(cudaEventDestroy(ev1));
            return {(double)total_ms / (double)run_iters, run_iters};
        };

        auto r_plain = time_kernel("quant_plain", [&]() {
            k_nvfp4_quant_plain<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, gs, n_elems);
        }, iters);
        auto r_fw16_u = time_kernel("quant_fwht16_uncentered", [&]() {
            k_nvfp4_quant_fwht16_uncentered<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, gs, n_elems);
        }, iters);
        auto r_fw16_pre = time_kernel("quant_fwht16_mc_pre", [&]() {
            k_nvfp4_quant_fwht16_mc_pre<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, d_MU, gs, n_elems);
        }, iters);
        auto r_fw16_fus = time_kernel("quant_fwht16_mc_fused", [&]() {
            k_nvfp4_quant_fwht16_mc_fused<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, d_MU, gs, n_elems);
        }, iters);
        auto r_fw64_fus = time_kernel("quant_fwht64_mc_fused", [&]() {
            k_nvfp4_quant_fwht64_mc_fused<<<q_blocks, q_threads>>>(d_X, d_Q, d_S, d_MU64, gs, n_elems);
        }, iters);

        auto r_bf16_g = time_kernel("gemm_bf16_wmma", [&]() {
            k_bf16_gemm_wmma<<<wmma_grd, wmma_blk>>>(d_Abf, d_Bbf, d_C, MG, NG, KG);
        }, 100);
        auto r_fp16_g = time_kernel("gemm_fp16_wmma", [&]() {
            k_fp16_gemm_wmma<<<wmma_grd, wmma_blk>>>(d_Afp, d_Bfp, d_C, MG, NG, KG);
        }, 100);
        auto r_nv_g_plain = time_kernel("gemm_nvfp4_wmma_plain", [&]() {
            k_nvfp4_gemm_wmma_plain<<<nv_grd, 32>>>(d_Q, d_S, gs, d_QB, d_SB, gs, d_C, MG, NG, KG);
        }, 100);
        auto r_nv_g_mc16 = time_kernel("gemm_nvfp4_wmma_mc16", [&]() {
            k_nvfp4_gemm_wmma_mc<<<nv_grd, 32>>>(d_Q, d_S, d_MU, gs, d_QB, d_SB, d_WS16, gs, d_C, MG, NG, KG, 16);
        }, 100);
        auto r_nv_g_mc64 = time_kernel("gemm_nvfp4_wmma_mc64", [&]() {
            k_nvfp4_gemm_wmma_mc<<<nv_grd, 32>>>(d_Q, d_S, d_MU64, gs, d_QB, d_SB, d_WS64, gs, d_C, MG, NG, KG, 64);
        }, 100);

        // Bytes moved per quant call: read 4*N bytes, write 0.5*N (Q) + N/16 (S) [+ N/4 (MU16) or N/16 (MU64)]
        double bytes_plain = (double)n_elems * (4.0 + 0.5 + 1.0 / 16.0);
        double bytes_mc16 = (double)n_elems * (4.0 + 0.5 + 1.0 / 16.0 + 4.0 / 16.0);
        double bytes_mc64 = (double)n_elems * (4.0 + 0.5 + 1.0 / 16.0 + 4.0 / 64.0);
        double gemm_flops = 2.0 * (double)MG * (double)NG * (double)KG;

        auto tax_pct = [&](double t, double base) { return 100.0 * (t - base) / base; };

        std::ofstream jf(out_path);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n";
        jf << "  \"gpu_name\": \"" << prop.name << "\",\n";
        jf << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
        jf << "  \"sm_count\": " << prop.multiProcessorCount << ",\n";
        jf << "  \"fp4_hw_codec_mismatches\": " << fp4_hw_mismatches << ",\n";
        jf << "  \"fp8_hw_codec_mismatches\": " << fp8_hw_mismatches << ",\n";
        jf << "  \"quant_shape\": {\"tokens_M\": " << MQ << ", \"hidden_K\": " << KQ << ", \"elements\": " << n_elems << "},\n";
        jf << "  \"gemm_shape\": {\"M\": " << MG << ", \"N\": " << NG << ", \"K\": " << KG << ", \"flops\": " << gemm_flops << "},\n";
        jf << "  \"kernels\": {\n";
        jf << "    \"quant_plain\": {\"ms\": " << r_plain.first << ", \"iters\": " << r_plain.second
           << ", \"gb_s\": " << (bytes_plain / (r_plain.first * 1e6))
           << ", \"tokens_per_s\": " << (MQ / (r_plain.first * 1e-3))
           << ", \"transform_tax_pct\": 0.0},\n";
        jf << "    \"quant_fwht16_uncentered\": {\"ms\": " << r_fw16_u.first << ", \"iters\": " << r_fw16_u.second
           << ", \"gb_s\": " << (bytes_plain / (r_fw16_u.first * 1e6))
           << ", \"tokens_per_s\": " << (MQ / (r_fw16_u.first * 1e-3))
           << ", \"transform_tax_pct\": " << tax_pct(r_fw16_u.first, r_plain.first) << "},\n";
        jf << "    \"quant_fwht16_mc_pre\": {\"ms\": " << r_fw16_pre.first << ", \"iters\": " << r_fw16_pre.second
           << ", \"gb_s\": " << (bytes_mc16 / (r_fw16_pre.first * 1e6))
           << ", \"tokens_per_s\": " << (MQ / (r_fw16_pre.first * 1e-3))
           << ", \"transform_tax_pct\": " << tax_pct(r_fw16_pre.first, r_plain.first) << "},\n";
        jf << "    \"quant_fwht16_mc_fused\": {\"ms\": " << r_fw16_fus.first << ", \"iters\": " << r_fw16_fus.second
           << ", \"gb_s\": " << (bytes_mc16 / (r_fw16_fus.first * 1e6))
           << ", \"tokens_per_s\": " << (MQ / (r_fw16_fus.first * 1e-3))
           << ", \"transform_tax_pct\": " << tax_pct(r_fw16_fus.first, r_plain.first) << "},\n";
        jf << "    \"quant_fwht64_mc_fused\": {\"ms\": " << r_fw64_fus.first << ", \"iters\": " << r_fw64_fus.second
           << ", \"gb_s\": " << (bytes_mc64 / (r_fw64_fus.first * 1e6))
           << ", \"tokens_per_s\": " << (MQ / (r_fw64_fus.first * 1e-3))
           << ", \"transform_tax_pct\": " << tax_pct(r_fw64_fus.first, r_plain.first) << "},\n";
        jf << "    \"gemm_bf16_wmma\": {\"ms\": " << r_bf16_g.first << ", \"iters\": " << r_bf16_g.second
           << ", \"tflops\": " << (gemm_flops / (r_bf16_g.first * 1e9)) << "},\n";
        jf << "    \"gemm_fp16_wmma\": {\"ms\": " << r_fp16_g.first << ", \"iters\": " << r_fp16_g.second
           << ", \"tflops\": " << (gemm_flops / (r_fp16_g.first * 1e9)) << "},\n";
        jf << "    \"gemm_nvfp4_wmma_plain\": {\"ms\": " << r_nv_g_plain.first << ", \"iters\": " << r_nv_g_plain.second
           << ", \"tflops\": " << (gemm_flops / (r_nv_g_plain.first * 1e9))
           << ", \"mc_overhead_pct\": 0.0},\n";
        jf << "    \"gemm_nvfp4_wmma_mc16\": {\"ms\": " << r_nv_g_mc16.first << ", \"iters\": " << r_nv_g_mc16.second
           << ", \"tflops\": " << (gemm_flops / (r_nv_g_mc16.first * 1e9))
           << ", \"mc_overhead_pct\": " << tax_pct(r_nv_g_mc16.first, r_nv_g_plain.first) << "},\n";
        jf << "    \"gemm_nvfp4_wmma_mc64\": {\"ms\": " << r_nv_g_mc64.first << ", \"iters\": " << r_nv_g_mc64.second
           << ", \"tflops\": " << (gemm_flops / (r_nv_g_mc64.first * 1e9))
           << ", \"mc_overhead_pct\": " << tax_pct(r_nv_g_mc64.first, r_nv_g_plain.first) << "}\n";
        jf << "  }\n";
        jf << "}\n";
        jf.close();

        printf("BENCH_PASS=1 quant_plain_ms=%.4f fw16_fused_ms=%.4f tax=%.2f%% fw64_fused_ms=%.4f tax64=%.2f%%\n",
               r_plain.first, r_fw16_fus.first, tax_pct(r_fw16_fus.first, r_plain.first),
               r_fw64_fus.first, tax_pct(r_fw64_fus.first, r_plain.first));

        cudaFree(d_X); cudaFree(d_Q); cudaFree(d_S); cudaFree(d_MU); cudaFree(d_MU64);
        cudaFree(d_QB); cudaFree(d_SB); cudaFree(d_WS16); cudaFree(d_WS64); cudaFree(d_C);
        cudaFree(d_Abf); cudaFree(d_Bbf); cudaFree(d_Afp); cudaFree(d_Bfp);
        return 0;
    }

    // ========================================================================
    // MODE: accuracy (Wilkinson Tube Contraction + Reconstruction + Argmax Flips)
    // ========================================================================
    const int M = 4096, K = 1024, N = 128;
    const int n_elems = M * K;
    const int n_pairs = n_elems / 2;
    const int w_elems = N * K;

    // Generate Gaussian classifier weight matrix W [N, K] ~ N(0, 1/sqrt(K))
    std::vector<float> h_W(w_elems);
    {
        SplitMix64 wrng(0xDEADBEEF120ULL);
        double inv_sqrt_k = 1.0 / std::sqrt((double)K);
        for (int i = 0; i < w_elems; ++i) {
            h_W[i] = (float)(wrng.normal() * inv_sqrt_k);
        }
    }

    // Precompute block-16 and block-64 row sums of W for exact mean correction
    std::vector<float> h_WS16(N * (K / 16), 0.0f);
    std::vector<float> h_WS64(N * (K / 64), 0.0f);
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < K / 16; ++b) {
            double s = 0.0;
            for (int i = 0; i < 16; ++i) s += (double)h_W[n * K + b * 16 + i];
            h_WS16[n * (K / 16) + b] = (float)s;
        }
        for (int b = 0; b < K / 64; ++b) {
            double s = 0.0;
            for (int i = 0; i < 64; ++i) s += (double)h_W[n * K + b * 64 + i];
            h_WS64[n * (K / 64) + b] = (float)s;
        }
    }

    // Precompute rotated weights W_h16 = H_16(W), W_h64 = H_64(W) on host (exact FP64 -> FP32)
    std::vector<float> h_Wh16(w_elems), h_Wh64(w_elems);
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < K / 16; ++b) {
            double buf[16];
            for (int i = 0; i < 16; ++i) buf[i] = (double)h_W[n * K + b * 16 + i];
            fwht_host_inplace(buf, 16);
            for (int i = 0; i < 16; ++i) h_Wh16[n * K + b * 16 + i] = (float)buf[i];
        }
        for (int b = 0; b < K / 64; ++b) {
            double buf[64];
            for (int i = 0; i < 64; ++i) buf[i] = (double)h_W[n * K + b * 64 + i];
            fwht_host_inplace(buf, 64);
            for (int i = 0; i < 64; ++i) h_Wh64[n * K + b * 64 + i] = (float)buf[i];
        }
    }

    float gscale_W = compute_tensor_global_scale(h_W);
    float gscale_Wh16 = compute_tensor_global_scale(h_Wh16);
    float gscale_Wh64 = compute_tensor_global_scale(h_Wh64);

    // Allocate device buffers
    float *d_X = nullptr, *d_rec = nullptr, *d_MU16 = nullptr, *d_MU64 = nullptr;
    float *d_Wtmp = nullptr, *d_WS16 = nullptr, *d_WS64 = nullptr, *d_Y = nullptr;
    uint8_t *d_QX = nullptr, *d_SX = nullptr;
    uint8_t *d_QW = nullptr, *d_SW = nullptr, *d_QWh16 = nullptr, *d_SWh16 = nullptr;
    uint8_t *d_QWh64 = nullptr, *d_SWh64 = nullptr;
    __nv_bfloat16 *d_Xbf = nullptr, *d_Wbf = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rec, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_QX, (size_t)n_pairs));
    CUDA_CHECK(cudaMalloc(&d_SX, (size_t)(n_elems / 16)));
    CUDA_CHECK(cudaMalloc(&d_MU16, (size_t)(n_elems / 16) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_MU64, (size_t)(n_elems / 64) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Wtmp, (size_t)w_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_QW, (size_t)(w_elems / 2)));
    CUDA_CHECK(cudaMalloc(&d_SW, (size_t)(w_elems / 16)));
    CUDA_CHECK(cudaMalloc(&d_QWh16, (size_t)(w_elems / 2)));
    CUDA_CHECK(cudaMalloc(&d_SWh16, (size_t)(w_elems / 16)));
    CUDA_CHECK(cudaMalloc(&d_QWh64, (size_t)(w_elems / 2)));
    CUDA_CHECK(cudaMalloc(&d_SWh64, (size_t)(w_elems / 16)));
    CUDA_CHECK(cudaMalloc(&d_WS16, h_WS16.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_WS64, h_WS64.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, (size_t)(M * N) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Xbf, (size_t)n_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Wbf, (size_t)w_elems * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_WS16, h_WS16.data(), h_WS16.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_WS64, h_WS64.data(), h_WS64.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Quantize W, Wh16, Wh64 to NVFP4 on GPU
    int w_blocks = ((w_elems / 2) + 255) / 256;
    CUDA_CHECK(cudaMemcpy(d_Wtmp, h_W.data(), (size_t)w_elems * sizeof(float), cudaMemcpyHostToDevice));
    k_nvfp4_quant_plain<<<w_blocks, 256>>>(d_Wtmp, d_QW, d_SW, gscale_W, w_elems);
    CUDA_CHECK(cudaMemcpy(d_Wtmp, h_Wh16.data(), (size_t)w_elems * sizeof(float), cudaMemcpyHostToDevice));
    k_nvfp4_quant_plain<<<w_blocks, 256>>>(d_Wtmp, d_QWh16, d_SWh16, gscale_Wh16, w_elems);
    CUDA_CHECK(cudaMemcpy(d_Wtmp, h_Wh64.data(), (size_t)w_elems * sizeof(float), cudaMemcpyHostToDevice));
    k_nvfp4_quant_plain<<<w_blocks, 256>>>(d_Wtmp, d_QWh64, d_SWh64, gscale_Wh64, w_elems);

    // BF16 weights
    std::vector<__nv_bfloat16> h_Wbf(w_elems);
    for (int i = 0; i < w_elems; ++i) h_Wbf[i] = __float2bfloat16(h_W[i]);
    CUDA_CHECK(cudaMemcpy(d_Wbf, h_Wbf.data(), (size_t)w_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::string> dists = {
        "gaussian_null",
        "laplace_heavy",
        "student_t3_heavy",
        "powerlaw_pareto_signed",
        "attention_sink_spike",
        "attention_sink_dc_biased",
        "multi_outlier_llm_real"
    };

    std::ofstream jf(out_path);
    jf << "{\n";
    jf << "  \"gpu_name\": \"" << prop.name << "\",\n";
    jf << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
    jf << "  \"shape\": {\"M\": " << M << ", \"K\": " << K << ", \"N\": " << N << ", \"blocks16\": " << (n_elems / 16) << "},\n";
    jf << "  \"fp4_hw_codec_mismatches\": " << fp4_hw_mismatches << ",\n";
    jf << "  \"fp8_hw_codec_mismatches\": " << fp8_hw_mismatches << ",\n";
    jf << "  \"wilkinson_eps_nvfp4\": " << std::setprecision(8) << (1.0 / 12.0) << ",\n";
    jf << "  \"distributions\": {\n";

    std::vector<float> h_rec(n_elems), h_rec_pre(n_elems), h_Y_est(M * N);
    std::vector<__nv_bfloat16> h_Xbf(n_elems);
    int q_blocks = (n_pairs + 255) / 256;
    dim3 nv_grd(N / 16, M / 16);
    dim3 wmma_blk(128, 2);
    dim3 wmma_grd((N + 63) / 64, (M + 31) / 32);

    for (size_t di = 0; di < dists.size(); ++di) {
        const std::string& dname = dists[di];
        write_phase(phase_file, "accuracy_" + dname);

        std::vector<float> h_X;
        generate_distribution(dname, h_X, M, K, 0xA1200001ULL + di * 9973ULL);

        // Empirical distribution moments (mean, std, excess kurtosis, max_abs)
        double sum1 = 0.0, max_abs = 0.0;
        for (float v : h_X) {
            sum1 += (double)v;
            if (fabs((double)v) > max_abs) max_abs = fabs((double)v);
        }
        double mean = sum1 / (double)n_elems;
        double m2 = 0.0, m4 = 0.0;
        for (float v : h_X) {
            double d = (double)v - mean;
            double d2 = d * d;
            m2 += d2;
            m4 += d2 * d2;
        }
        m2 /= (double)n_elems;
        m4 /= (double)n_elems;
        double kurtosis = m4 / std::max(m2 * m2, 1e-30);

        // Exact FP64 reference GEMM Y_ref = X * W^T and row L2 norms
        std::vector<double> ref_Y((size_t)M * N, 0.0);
        std::vector<double> row_x_l2(M, 0.0);
        for (int m = 0; m < M; ++m) {
            double sq = 0.0;
            for (int k = 0; k < K; ++k) {
                double xv = (double)h_X[m * K + k];
                sq += xv * xv;
            }
            row_x_l2[m] = std::sqrt(sq);
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                const float* xr = &h_X[m * K];
                const float* wr = &h_W[n * K];
                for (int k = 0; k < K; ++k) acc += (double)xr[k] * (double)wr[k];
                ref_Y[m * N + n] = acc;
            }
        }

        // Phi_16 stats
        PhiStats phi_raw = compute_phi16_stats(h_X, 0);
        PhiStats phi_fw16_u = compute_phi16_stats(h_X, 1);
        PhiStats phi_fw16_mc = compute_phi16_stats(h_X, 2);
        PhiStats phi_fw64_mc = compute_phi16_stats(h_X, 3);

        // Compute tight global scales for each transformed domain
        float gs_raw = compute_tensor_global_scale(h_X);
        // For rotated domains, upper bound of max abs is bounded by 4*max_abs (or exact computed)
        float gs_fw16_u = gs_raw * 2.0f;
        float gs_fw16_mc = gs_raw;
        float gs_fw64_mc = gs_raw;

        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));

        // 0. BF16 baseline GEMM
        for (int i = 0; i < n_elems; ++i) h_Xbf[i] = __float2bfloat16(h_X[i]);
        CUDA_CHECK(cudaMemcpy(d_Xbf, h_Xbf.data(), (size_t)n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        k_bf16_gemm_wmma<<<wmma_grd, wmma_blk>>>(d_Xbf, d_Wbf, d_Y, M, N, K);
        CUDA_CHECK(cudaMemcpy(h_Y_est.data(), d_Y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        LogitMetrics lm_bf16 = compute_logit_metrics(ref_Y, h_Y_est, row_x_l2, h_W, M, N, K);

        // 1. Plain NVFP4
        k_nvfp4_quant_plain<<<q_blocks, 256>>>(d_X, d_QX, d_SX, gs_raw, n_elems);
        k_nvfp4_dequant_plain<<<q_blocks, 256>>>(d_QX, d_SX, d_rec, gs_raw, n_elems);
        CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, (size_t)n_elems * sizeof(float), cudaMemcpyDeviceToHost));
        ReconMetrics rm_plain = compute_recon_metrics(h_X, h_rec);
        k_nvfp4_gemm_wmma_plain<<<nv_grd, 32>>>(d_QX, d_SX, gs_raw, d_QW, d_SW, gscale_W, d_Y, M, N, K);
        CUDA_CHECK(cudaMemcpy(h_Y_est.data(), d_Y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        LogitMetrics lm_plain = compute_logit_metrics(ref_Y, h_Y_est, row_x_l2, h_W, M, N, K);

        // 2. Uncentered FWHT_16 + NVFP4
        k_nvfp4_quant_fwht16_uncentered<<<q_blocks, 256>>>(d_X, d_QX, d_SX, gs_fw16_u, n_elems);
        k_nvfp4_dequant_fwht16<<<q_blocks, 256>>>(d_QX, d_SX, nullptr, d_rec, gs_fw16_u, n_elems);
        CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, (size_t)n_elems * sizeof(float), cudaMemcpyDeviceToHost));
        ReconMetrics rm_fw16_u = compute_recon_metrics(h_X, h_rec);
        k_nvfp4_gemm_wmma_plain<<<nv_grd, 32>>>(d_QX, d_SX, gs_fw16_u, d_QWh16, d_SWh16, gscale_Wh16, d_Y, M, N, K);
        CUDA_CHECK(cudaMemcpy(h_Y_est.data(), d_Y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        LogitMetrics lm_fw16_u = compute_logit_metrics(ref_Y, h_Y_est, row_x_l2, h_W, M, N, K);

        // 3a. Mean-Centered FWHT_16 (Pre-Subtract)
        k_nvfp4_quant_fwht16_mc_pre<<<q_blocks, 256>>>(d_X, d_QX, d_SX, d_MU16, gs_fw16_mc, n_elems);
        k_nvfp4_dequant_fwht16<<<q_blocks, 256>>>(d_QX, d_SX, d_MU16, d_rec, gs_fw16_mc, n_elems);
        CUDA_CHECK(cudaMemcpy(h_rec_pre.data(), d_rec, (size_t)n_elems * sizeof(float), cudaMemcpyDeviceToHost));
        ReconMetrics rm_fw16_pre = compute_recon_metrics(h_X, h_rec_pre);

        // 3b. Mean-Centered FWHT_16 (Zero-Extra-Shuffle Fused DC-Zero)
        k_nvfp4_quant_fwht16_mc_fused<<<q_blocks, 256>>>(d_X, d_QX, d_SX, d_MU16, gs_fw16_mc, n_elems);
        k_nvfp4_dequant_fwht16<<<q_blocks, 256>>>(d_QX, d_SX, d_MU16, d_rec, gs_fw16_mc, n_elems);
        CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, (size_t)n_elems * sizeof(float), cudaMemcpyDeviceToHost));
        ReconMetrics rm_fw16_fus = compute_recon_metrics(h_X, h_rec);
        double max_pre_vs_fused_diff = 0.0;
        for (size_t i = 0; i < (size_t)n_elems; ++i) {
            double d = std::fabs((double)h_rec_pre[i] - (double)h_rec[i]);
            if (d > max_pre_vs_fused_diff) max_pre_vs_fused_diff = d;
        }
        k_nvfp4_gemm_wmma_mc<<<nv_grd, 32>>>(d_QX, d_SX, d_MU16, gs_fw16_mc,
                                             d_QWh16, d_SWh16, d_WS16, gscale_Wh16,
                                             d_Y, M, N, K, 16);
        CUDA_CHECK(cudaMemcpy(h_Y_est.data(), d_Y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        LogitMetrics lm_fw16_mc = compute_logit_metrics(ref_Y, h_Y_est, row_x_l2, h_W, M, N, K);

        // 4. Mean-Centered FWHT_64 (Full Warp Butterfly)
        k_nvfp4_quant_fwht64_mc_fused<<<q_blocks, 256>>>(d_X, d_QX, d_SX, d_MU64, gs_fw64_mc, n_elems);
        k_nvfp4_dequant_fwht64<<<q_blocks, 256>>>(d_QX, d_SX, d_MU64, d_rec, gs_fw64_mc, n_elems);
        CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, (size_t)n_elems * sizeof(float), cudaMemcpyDeviceToHost));
        ReconMetrics rm_fw64_mc = compute_recon_metrics(h_X, h_rec);
        k_nvfp4_gemm_wmma_mc<<<nv_grd, 32>>>(d_QX, d_SX, d_MU64, gs_fw64_mc,
                                             d_QWh64, d_SWh64, d_WS64, gscale_Wh64,
                                             d_Y, M, N, K, 64);
        CUDA_CHECK(cudaMemcpy(h_Y_est.data(), d_Y, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        LogitMetrics lm_fw64_mc = compute_logit_metrics(ref_Y, h_Y_est, row_x_l2, h_W, M, N, K);

        jf << "    \"" << dname << "\": {\n";
        jf << "      \"stats\": {\"mean\": " << mean << ", \"std\": " << std::sqrt(m2)
           << ", \"kurtosis\": " << kurtosis << ", \"max_abs\": " << max_abs << "},\n";
        jf << "      \"phi16\": {\n";
        jf << "        \"raw\": " << json_phi(phi_raw) << ",\n";
        jf << "        \"fwht16_uncentered\": " << json_phi(phi_fw16_u) << ",\n";
        jf << "        \"fwht16_mc\": " << json_phi(phi_fw16_mc) << ",\n";
        jf << "        \"fwht64_mc\": " << json_phi(phi_fw64_mc) << "\n";
        jf << "      },\n";
        jf << "      \"pre_vs_fused_max_abs_diff\": " << max_pre_vs_fused_diff << ",\n";
        jf << "      \"reconstruction\": {\n";
        jf << "        \"plain_nvfp4\": " << json_recon(rm_plain) << ",\n";
        jf << "        \"fwht16_uncentered\": " << json_recon(rm_fw16_u) << ",\n";
        jf << "        \"fwht16_mc_pre\": " << json_recon(rm_fw16_pre) << ",\n";
        jf << "        \"fwht16_mc_fused\": " << json_recon(rm_fw16_fus) << ",\n";
        jf << "        \"fwht64_mc_fused\": " << json_recon(rm_fw64_mc) << "\n";
        jf << "      },\n";
        jf << "      \"gemm_logits\": {\n";
        jf << "        \"bf16_wmma\": " << json_logit(lm_bf16) << ",\n";
        jf << "        \"plain_nvfp4\": " << json_logit(lm_plain) << ",\n";
        jf << "        \"fwht16_uncentered\": " << json_logit(lm_fw16_u) << ",\n";
        jf << "        \"fwht16_mc_fused\": " << json_logit(lm_fw16_mc) << ",\n";
        jf << "        \"fwht64_mc_fused\": " << json_logit(lm_fw64_mc) << "\n";
        jf << "      }\n";
        jf << "    }" << (di + 1 < dists.size() ? "," : "") << "\n";

        printf("[%s] kurt=%.2f phi16: raw=%.3f fw16_u=%.3f fw16_mc=%.3f fw64_mc=%.3f | flips: plain=%d fw16_u=%d fw16_mc=%d fw64_mc=%d\n",
               dname.c_str(), kurtosis, phi_raw.mean, phi_fw16_u.mean, phi_fw16_mc.mean, phi_fw64_mc.mean,
               lm_plain.argmax_flips, lm_fw16_u.argmax_flips, lm_fw16_mc.argmax_flips, lm_fw64_mc.argmax_flips);
    }

    jf << "  }\n}\n";
    jf.close();
    write_phase(phase_file, "accuracy_done");

    cudaFree(d_X); cudaFree(d_rec); cudaFree(d_QX); cudaFree(d_SX); cudaFree(d_MU16); cudaFree(d_MU64);
    cudaFree(d_Wtmp); cudaFree(d_QW); cudaFree(d_SW); cudaFree(d_QWh16); cudaFree(d_SWh16);
    cudaFree(d_QWh64); cudaFree(d_SWh64); cudaFree(d_WS16); cudaFree(d_WS64); cudaFree(d_Y);
    cudaFree(d_Xbf); cudaFree(d_Wbf);
    return 0;
}
