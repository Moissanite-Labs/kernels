// Blackwell sm_120a Adaptive 1-Bit Crest-Gated MC-FWHT_16 + NVFP4 Kernel Benchmark
// Solves the 1-sparse zero-DC attention-sink E2M1 obstruction using a register-local,
// division-free dual dyadic gate (C^2 > 8 && dc_ratio < 1/4 <=> 2*c_amax^2 > c_ss && 48*mu^2 < c_ss)
// packed into 1 bit per 16-element block (0.0625 bpw) via __ballot_sync with 0 B static SMEM,
// 0 register spills, 0 extra HBM loads, and native sm_120a F2FP.SATFINITE.E2M1 SASS.

#include <cuda_fp16.h>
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
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

// ============================================================================
// Deterministic SplitMix64 PRNG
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
        return ((double)(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    inline double normal() {
        double u1 = uniform01();
        double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

// ============================================================================
// Independent Bit-Exact E2M1 (FP4) & UE4M3 (FP8 E4M3FN positive) Reference
// ============================================================================
__host__ __device__ __forceinline__ uint8_t sw_float_to_e2m1_nibble(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag = 0u;
    if (ax <= 0.25f) mag = 0u;
    else if (ax < 0.75f) mag = 1u;
    else if (ax <= 1.25f) mag = 2u;
    else if (ax < 1.75f) mag = 3u;
    else if (ax <= 2.5f) mag = 4u;
    else if (ax < 3.5f) mag = 5u;
    else if (ax <= 5.0f) mag = 6u;
    else mag = 7u;
    return (uint8_t)(sign | mag);
}

__host__ __device__ __forceinline__ float sw_e2m1_nibble_to_float(uint8_t nib) {
    static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__host__ __device__ __forceinline__ uint8_t sw_float_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    int exp_f32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t frac_f32 = bits & 0x7FFFFFu;
    int exp_e4 = exp_f32 + 7;
    if (exp_e4 <= 0) {
        float scaled = x * 512.0f;
        int q = (int)nearbyintf(scaled);
        if (q <= 0) return 0u;
        if (q >= 8) return 0x08u;
        return (uint8_t)q;
    }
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
    if (exp_e4 > 15 || (exp_e4 == 15 && mant >= 7u)) return 0x7Eu;
    return (uint8_t)((exp_e4 << 3) | (mant & 7u));
}

__host__ __device__ __forceinline__ float sw_ue4m3_to_float(uint8_t code) {
    uint8_t c = code & 0x7Fu;
    if (c == 0u) return 0.0f;
    if (c == 0x7Fu) return 448.0f;
    int exp_e4 = (int)(c >> 3);
    int mant = (int)(c & 7u);
    if (exp_e4 == 0) return ldexpf((float)mant, -9);
    return ldexpf((float)(8 + mant), exp_e4 - 10);
}

// ============================================================================
// Native sm_120a Hardware FP4/FP8 Converters (F2FP.SATFINITE.E2M1)
// ============================================================================
__device__ __forceinline__ uint8_t dev_pack_e2m1x2(float a, float b) {
#if defined(HAS_CUDA_FP4_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    float2 v2 = make_float2(a, b);
    __nv_fp4x2_storage_t p = __nv_cvt_float2_to_fp4x2(v2, __NV_E2M1, cudaRoundNearest);
    return (uint8_t)p;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t packed16 = 0;
    asm volatile(
        "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2; mov.b16 %0, {tmp, tmp}; }"
        : "=h"(packed16)
        : "f"(b), "f"(a));
    return (uint8_t)(packed16 & 0xFFu);
#else
    return (uint8_t)(sw_float_to_e2m1_nibble(a) | (sw_float_to_e2m1_nibble(b) << 4));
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

// ============================================================================
// 4-Lane x 4-Float Register-Resident Block-16 Primitives (0 B SMEM, 0 Spills)
// 1 Warp (32 lanes) = 8 NVFP4 Blocks (128 floats) -> exact 1 byte bypass mask!
// ============================================================================
__device__ __forceinline__ void warp4_fwht16_inplace(float& a0, float& a1, float& a2, float& a3, int sub) {
    // Stage 1 (stride 1, bit 0, in-register)
    float u0 = a0 + a1;
    float u1 = a0 - a1;
    float u2 = a2 + a3;
    float u3 = a2 - a3;
    // Stage 2 (stride 2, bit 1, in-register)
    float t0 = u0 + u2;
    float t2 = u0 - u2;
    float t1 = u1 + u3;
    float t3 = u1 - u3;
    // Stage 3 (stride 4, bit 2 -> XOR 1)
    float p0 = __shfl_xor_sync(0xffffffffu, t0, 1);
    float p1 = __shfl_xor_sync(0xffffffffu, t1, 1);
    float p2 = __shfl_xor_sync(0xffffffffu, t2, 1);
    float p3 = __shfl_xor_sync(0xffffffffu, t3, 1);
    bool hi1 = (sub & 1) != 0;
    t0 = hi1 ? (p0 - t0) : (t0 + p0);
    t1 = hi1 ? (p1 - t1) : (t1 + p1);
    t2 = hi1 ? (p2 - t2) : (t2 + p2);
    t3 = hi1 ? (p3 - t3) : (t3 + p3);
    // Stage 4 (stride 8, bit 3 -> XOR 2)
    p0 = __shfl_xor_sync(0xffffffffu, t0, 2);
    p1 = __shfl_xor_sync(0xffffffffu, t1, 2);
    p2 = __shfl_xor_sync(0xffffffffu, t2, 2);
    p3 = __shfl_xor_sync(0xffffffffu, t3, 2);
    bool hi2 = (sub & 2) != 0;
    a0 = (hi2 ? (p0 - t0) : (t0 + p0)) * 0.25f;
    a1 = (hi2 ? (p1 - t1) : (t1 + p1)) * 0.25f;
    a2 = (hi2 ? (p2 - t2) : (t2 + p2)) * 0.25f;
    a3 = (hi2 ? (p3 - t3) : (t3 + p3)) * 0.25f;
}

__device__ __forceinline__ float block16_reduce_sum4(float a0, float a1, float a2, float a3) {
    float s = (a0 + a1) + (a2 + a3);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    return s;
}

__device__ __forceinline__ float block16_reduce_amax4(float a0, float a1, float a2, float a3) {
    float m = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    return m;
}

__device__ __forceinline__ uint8_t pack_warp8_bypass_byte(uint32_t bmask) {
    return (uint8_t)(((bmask >> 0) & 1u) |
                     (((bmask >> 4) & 1u) << 1) |
                     (((bmask >> 8) & 1u) << 2) |
                     (((bmask >> 12) & 1u) << 3) |
                     (((bmask >> 16) & 1u) << 4) |
                     (((bmask >> 20) & 1u) << 5) |
                     (((bmask >> 24) & 1u) << 6) |
                     (((bmask >> 28) & 1u) << 7));
}

// ============================================================================
// Codec Parity Verification Kernel (HW PTX vs Software Reference)
// ============================================================================
__global__ void k_verify_codecs(const float* __restrict__ in_f4,
                                int n_pairs,
                                const float* __restrict__ in_f8,
                                int n_f8,
                                int* __restrict__ fp4_mism,
                                int* __restrict__ fp8_mism) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_pairs) {
        float a = in_f4[2 * idx];
        float b = in_f4[2 * idx + 1];
        uint8_t hw = dev_pack_e2m1x2(a, b);
        uint8_t sw = (uint8_t)(sw_float_to_e2m1_nibble(a) | (sw_float_to_e2m1_nibble(b) << 4));
        float2 hf = dev_unpack_e2m1x2(hw);
        float2 sf = make_float2(sw_e2m1_nibble_to_float(sw & 0xFu),
                                sw_e2m1_nibble_to_float((sw >> 4) & 0xFu));
        if (hf.x != sf.x || hf.y != sf.y) atomicAdd(fp4_mism, 1);
    }
    if (idx < n_f8) {
        uint8_t hw = dev_float_to_ue4m3(in_f8[idx]);
        uint8_t sw = sw_float_to_ue4m3(in_f8[idx]);
        if (hw != sw) atomicAdd(fp8_mism, 1);
    }
}

// ============================================================================
// QUANTIZATION KERNELS (All 5 Arms on Identical 4-Lane x 4-Float Architecture)
// ============================================================================

// Arm 1: Plain Block-16 NVFP4
__global__ void k_nvfp4_plain_v4(const float* __restrict__ X,
                                 uint8_t* __restrict__ Q,
                                 uint8_t* __restrict__ S,
                                 float global_scale,
                                 int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float amax = block16_reduce_amax4(v.x, v.y, v.z, v.w);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    uint8_t b0 = dev_pack_e2m1x2(v.x * inv_sc, v.y * inv_sc);
    uint8_t b1 = dev_pack_e2m1x2(v.z * inv_sc, v.w * inv_sc);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = (uint16_t)b0 | ((uint16_t)b1 << 8);
        if (sub == 0) S[blk] = sc_u8;
    }
}

// Arm 2: Uncentred FWHT_16 + NVFP4
__global__ void k_nvfp4_fwht16_unc_v4(const float* __restrict__ X,
                                      uint8_t* __restrict__ Q,
                                      uint8_t* __restrict__ S,
                                      float global_scale,
                                      int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);

    float amax = block16_reduce_amax4(a0, a1, a2, a3);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    uint8_t b0 = dev_pack_e2m1x2(a0 * inv_sc, a1 * inv_sc);
    uint8_t b1 = dev_pack_e2m1x2(a2 * inv_sc, a3 * inv_sc);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = (uint16_t)b0 | ((uint16_t)b1 << 8);
        if (sub == 0) S[blk] = sc_u8;
    }
}

// Arm 3: Fused Mean-Centred FWHT_16 + NVFP4 (zero-extra-shuffle post-DC-zero identity)
__global__ void k_nvfp4_mcfwht16_v4(const float* __restrict__ X,
                                    uint8_t* __restrict__ Q,
                                    uint8_t* __restrict__ S,
                                    float* __restrict__ MU,
                                    float global_scale,
                                    int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);

    float mu = 0.0f;
    if (sub == 0) {
        mu = a0 * 0.25f;
        a0 = 0.0f;
    }

    float amax = block16_reduce_amax4(a0, a1, a2, a3);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    uint8_t b0 = dev_pack_e2m1x2(a0 * inv_sc, a1 * inv_sc);
    uint8_t b1 = dev_pack_e2m1x2(a2 * inv_sc, a3 * inv_sc);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = (uint16_t)b0 | ((uint16_t)b1 << 8);
        if (sub == 0) {
            S[blk] = sc_u8;
            MU[blk] = mu;
        }
    }
}

// Arm 4 (OURS): Adaptive 1-Bit Crest-Gated MC-FWHT_16 + NVFP4
// Register-local dual dyadic E2M1 gate:
//   C^2 > 8.0 && dc_ratio < 0.25  <=>  (2.0 * c_amax^2 > c_ss) && (48.0 * mu^2 < c_ss)
// Zero extra HBM loads, 0 B static SMEM, 0 spills, 1 bit/16-block (0.0625 bpw) metadata.
__global__ void k_adaptive_mcfwht_nvfp4(const float* __restrict__ X,
                                        uint8_t* __restrict__ Q,
                                        uint8_t* __restrict__ S,
                                        float* __restrict__ MU,
                                        uint8_t* __restrict__ BYPASS_BITS,
                                        float global_scale,
                                        int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
    int warp_global = tid >> 5;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float mu = block16_reduce_sum4(v.x, v.y, v.z, v.w) * 0.0625f;
    float c0 = v.x - mu;
    float c1 = v.y - mu;
    float c2 = v.z - mu;
    float c3 = v.w - mu;

    float c_amax = block16_reduce_amax4(c0, c1, c2, c3);
    float c_ss = block16_reduce_sum4(c0 * c0, c1 * c1, c2 * c2, c3 * c3);
    bool bypass = (2.0f * c_amax * c_amax > c_ss) && (48.0f * mu * mu < c_ss);

    // Uniform warp ballot: pack 8 blocks into 1 byte (0.0625 bpw) & check warp-uniform fast skip
    uint32_t bmask = __ballot_sync(0xffffffffu, bypass ? 1 : 0);

    float q0 = v.x, q1 = v.y, q2 = v.z, q3 = v.w;
    if (bmask != 0xffffffffu) {
        float h0 = c0, h1 = c1, h2 = c2, h3 = c3;
        warp4_fwht16_inplace(h0, h1, h2, h3, sub);
        if (sub == 0) h0 = 0.0f;
        if (!bypass) {
            q0 = h0;
            q1 = h1;
            q2 = h2;
            q3 = h3;
        }
    }

    float amax = block16_reduce_amax4(q0, q1, q2, q3);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    uint8_t b0 = dev_pack_e2m1x2(q0 * inv_sc, q1 * inv_sc);
    uint8_t b1 = dev_pack_e2m1x2(q2 * inv_sc, q3 * inv_sc);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = (uint16_t)b0 | ((uint16_t)b1 << 8);
        if (sub == 0) {
            S[blk] = sc_u8;
            MU[blk] = bypass ? 0.0f : mu;
        }
        if (lane == 0) {
            BYPASS_BITS[warp_global] = pack_warp8_bypass_byte(bmask);
        }
    }
}

// Arm 5 (Matched-Rate Null Control): Reads external 1-bit bypass bitmask (randomized at same rate)
__global__ void k_random_gate_null_nvfp4(const float* __restrict__ X,
                                         const uint8_t* __restrict__ NULL_BYPASS_BITS,
                                         uint8_t* __restrict__ Q,
                                         uint8_t* __restrict__ S,
                                         float* __restrict__ MU,
                                         float global_scale,
                                         int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    bool bypass = valid ? (((NULL_BYPASS_BITS[blk >> 3] >> (blk & 7)) & 1u) != 0u) : true;
    uint32_t bmask = __ballot_sync(0xffffffffu, bypass ? 1 : 0);

    float mu = 0.0f;
    float q0 = v.x, q1 = v.y, q2 = v.z, q3 = v.w;
    if (bmask != 0xffffffffu) {
        mu = block16_reduce_sum4(v.x, v.y, v.z, v.w) * 0.0625f;
        float h0 = v.x - mu, h1 = v.y - mu, h2 = v.z - mu, h3 = v.w - mu;
        warp4_fwht16_inplace(h0, h1, h2, h3, sub);
        if (sub == 0) h0 = 0.0f;
        if (!bypass) {
            q0 = h0;
            q1 = h1;
            q2 = h2;
            q3 = h3;
        }
    }

    float amax = block16_reduce_amax4(q0, q1, q2, q3);
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = dev_float_to_ue4m3(amax * inv_g6);
    float sc_val = dev_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;

    uint8_t b0 = dev_pack_e2m1x2(q0 * inv_sc, q1 * inv_sc);
    uint8_t b1 = dev_pack_e2m1x2(q2 * inv_sc, q3 * inv_sc);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = (uint16_t)b0 | ((uint16_t)b1 << 8);
        if (sub == 0) {
            S[blk] = sc_u8;
            MU[blk] = bypass ? 0.0f : mu;
        }
    }
}

// ============================================================================
// DEQUANTIZATION KERNELS
// ============================================================================
__global__ void k_nvfp4_dequant_plain_v4(const uint8_t* __restrict__ Q,
                                         const uint8_t* __restrict__ S,
                                         float* __restrict__ OUT,
                                         float global_scale,
                                         int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    if (blk >= n_blocks) return;
    float sc = dev_ue4m3_to_float(S[blk]) * global_scale;
    uint16_t packed2 = reinterpret_cast<const uint16_t*>(Q)[tid];
    float2 v01 = dev_unpack_e2m1x2((uint8_t)(packed2 & 0xFFu));
    float2 v23 = dev_unpack_e2m1x2((uint8_t)((packed2 >> 8) & 0xFFu));
    reinterpret_cast<float4*>(OUT)[tid] = make_float4(v01.x * sc, v01.y * sc, v23.x * sc, v23.y * sc);
}

__global__ void k_nvfp4_dequant_fwht16_unc_v4(const uint8_t* __restrict__ Q,
                                              const uint8_t* __restrict__ S,
                                              float* __restrict__ OUT,
                                              float global_scale,
                                              int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (valid) {
        float sc = dev_ue4m3_to_float(S[blk]) * global_scale;
        uint16_t packed2 = reinterpret_cast<const uint16_t*>(Q)[tid];
        float2 v01 = dev_unpack_e2m1x2((uint8_t)(packed2 & 0xFFu));
        float2 v23 = dev_unpack_e2m1x2((uint8_t)((packed2 >> 8) & 0xFFu));
        a0 = v01.x * sc;
        a1 = v01.y * sc;
        a2 = v23.x * sc;
        a3 = v23.y * sc;
    }
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);
    if (valid) {
        reinterpret_cast<float4*>(OUT)[tid] = make_float4(a0, a1, a2, a3);
    }
}

__global__ void k_nvfp4_dequant_mcfwht16_v4(const uint8_t* __restrict__ Q,
                                            const uint8_t* __restrict__ S,
                                            const float* __restrict__ MU,
                                            float* __restrict__ OUT,
                                            float global_scale,
                                            int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, mu = 0.f;
    if (valid) {
        float sc = dev_ue4m3_to_float(S[blk]) * global_scale;
        mu = MU[blk];
        uint16_t packed2 = reinterpret_cast<const uint16_t*>(Q)[tid];
        float2 v01 = dev_unpack_e2m1x2((uint8_t)(packed2 & 0xFFu));
        float2 v23 = dev_unpack_e2m1x2((uint8_t)((packed2 >> 8) & 0xFFu));
        a0 = v01.x * sc;
        a1 = v01.y * sc;
        a2 = v23.x * sc;
        a3 = v23.y * sc;
    }
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);
    if (valid) {
        reinterpret_cast<float4*>(OUT)[tid] = make_float4(a0 + mu, a1 + mu, a2 + mu, a3 + mu);
    }
}

__global__ void k_adaptive_mcfwht_dequant(const uint8_t* __restrict__ Q,
                                          const uint8_t* __restrict__ S,
                                          const float* __restrict__ MU,
                                          const uint8_t* __restrict__ BYPASS_BITS,
                                          float* __restrict__ OUT,
                                          float global_scale,
                                          int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);

    bool bypass = true;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, mu = 0.f;
    if (valid) {
        bypass = (((BYPASS_BITS[blk >> 3] >> (blk & 7)) & 1u) != 0u);
        float sc = dev_ue4m3_to_float(S[blk]) * global_scale;
        mu = bypass ? 0.0f : MU[blk];
        uint16_t packed2 = reinterpret_cast<const uint16_t*>(Q)[tid];
        float2 v01 = dev_unpack_e2m1x2((uint8_t)(packed2 & 0xFFu));
        float2 v23 = dev_unpack_e2m1x2((uint8_t)((packed2 >> 8) & 0xFFu));
        r0 = v01.x * sc;
        r1 = v01.y * sc;
        r2 = v23.x * sc;
        r3 = v23.y * sc;
    }
    uint32_t bmask = __ballot_sync(0xffffffffu, bypass ? 1 : 0);
    if (bmask != 0xffffffffu) {
        float h0 = r0, h1 = r1, h2 = r2, h3 = r3;
        warp4_fwht16_inplace(h0, h1, h2, h3, sub);
        if (!bypass) {
            r0 = h0 + mu;
            r1 = h1 + mu;
            r2 = h2 + mu;
            r3 = h3 + mu;
        }
    }
    if (valid) {
        reinterpret_cast<float4*>(OUT)[tid] = make_float4(r0, r1, r2, r3);
    }
}

// FP64-accumulated Linear Projection Kernel Y[M, N] = X[M, K] @ W[N, K]^T
__global__ void k_linear_proj_fp64acc(const float* __restrict__ X,
                                      const float* __restrict__ W,
                                      double* __restrict__ Y,
                                      int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    const float* xr = X + (size_t)row * (size_t)K;
    const float* wc = W + (size_t)col * (size_t)K;
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
        acc += (double)xr[k] * (double)wc[k];
    }
    Y[(size_t)row * (size_t)N + (size_t)col] = acc;
}

// ============================================================================
// Independent Host Reference for Adaptive Crest Gate + FWHT_16 + NVFP4
// ============================================================================
static void cpu_fwht16(float* v) {
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 16; ++i) v[i] *= 0.25f;
}

static void cpu_adaptive_quant_block(const float* x,
                                     float global_scale,
                                     uint8_t* out_q8,
                                     uint8_t& out_sc,
                                     float& out_mu,
                                     bool& out_bypass,
                                     float* out_dequant) {
    float s_lane[4];
    for (int l = 0; l < 4; ++l) {
        s_lane[l] = (x[4 * l + 0] + x[4 * l + 1]) + (x[4 * l + 2] + x[4 * l + 3]);
    }
    float mu = ((s_lane[0] + s_lane[1]) + (s_lane[2] + s_lane[3])) * 0.0625f;
    float c[16];
    float c_amax = 0.0f;
    float ss_lane[4];
    for (int l = 0; l < 4; ++l) {
        for (int k = 0; k < 4; ++k) {
            c[4 * l + k] = x[4 * l + k] - mu;
            float ac = std::fabs(c[4 * l + k]);
            if (ac > c_amax) c_amax = ac;
        }
        ss_lane[l] = (c[4 * l + 0] * c[4 * l + 0] + c[4 * l + 1] * c[4 * l + 1]) +
                     (c[4 * l + 2] * c[4 * l + 2] + c[4 * l + 3] * c[4 * l + 3]);
    }
    float c_ss = (ss_lane[0] + ss_lane[1]) + (ss_lane[2] + ss_lane[3]);
    bool bypass = (2.0f * c_amax * c_amax > c_ss) && (48.0f * mu * mu < c_ss);
    out_bypass = bypass;

    float qin[16];
    if (bypass) {
        for (int i = 0; i < 16; ++i) qin[i] = x[i];
        out_mu = 0.0f;
    } else {
        for (int i = 0; i < 16; ++i) qin[i] = c[i];
        cpu_fwht16(qin);
        qin[0] = 0.0f;
        out_mu = mu;
    }

    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(qin[i]));
    float inv_g6 = 1.0f / (6.0f * global_scale);
    uint8_t sc_u8 = sw_float_to_ue4m3(amax * inv_g6);
    float sc_val = sw_ue4m3_to_float(sc_u8) * global_scale;
    float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;
    out_sc = sc_u8;

    float dq[16];
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = sw_float_to_e2m1_nibble(qin[2 * i] * inv_sc);
        uint8_t hi = sw_float_to_e2m1_nibble(qin[2 * i + 1] * inv_sc);
        out_q8[i] = (uint8_t)(lo | (hi << 4));
        dq[2 * i] = sw_e2m1_nibble_to_float(lo) * sc_val;
        dq[2 * i + 1] = sw_e2m1_nibble_to_float(hi) * sc_val;
    }
    if (!bypass) {
        cpu_fwht16(dq);
        for (int i = 0; i < 16; ++i) dq[i] += mu;
    }
    for (int i = 0; i < 16; ++i) out_dequant[i] = dq[i];
}

// ============================================================================
// 5 Activation Regimes Generator
// ============================================================================
static void generate_regime(const std::string& regime,
                            std::vector<float>& X,
                            int M, int K, uint64_t seed) {
    SplitMix64 rng(seed);
    X.resize((size_t)M * (size_t)K);
    int n_blocks = (int)(((size_t)M * (size_t)K) >> 4);
    for (int b = 0; b < n_blocks; ++b) {
        float* blk = X.data() + (size_t)b * 16;
        if (regime == "realistic_llm_dc_shifted") {
            for (int i = 0; i < 16; ++i) {
                double u = rng.uniform01() - 0.5;
                double lap = (u < 0.0 ? 1.0 : -1.0) * std::log(1.0 - 2.0 * std::fabs(u));
                blk[i] = (float)(lap + 3.0);
            }
            if ((b & 3) == 0) {
                int p0 = (int)(rng.next_u64() & 15ULL);
                int p1 = (p0 + 1 + (int)(rng.next_u64() % 15ULL)) & 15;
                blk[p0] += (rng.next_u64() & 1ULL) ? 25.0f : -25.0f;
                blk[p1] += (rng.next_u64() & 1ULL) ? 25.0f : -25.0f;
            }
        } else if (regime == "heavy_tail_outliers") {
            for (int i = 0; i < 16; ++i) {
                double z = rng.normal();
                double g1 = rng.normal(), g2 = rng.normal(), g3 = rng.normal();
                double chi2 = g1 * g1 + g2 * g2 + g3 * g3;
                double v = z / std::sqrt(std::max(chi2 / 3.0, 1e-12));
                blk[i] = (float)std::max(-120.0, std::min(120.0, v));
            }
        } else if (regime == "attention_sink_1sparse") {
            int p = (int)(rng.next_u64() & 15ULL);
            float sgn = (rng.next_u64() & 1ULL) ? 30.0f : -30.0f;
            for (int i = 0; i < 16; ++i) blk[i] = (float)rng.normal();
            blk[p] += sgn;
        } else if (regime == "bimodal_dc_cliff") {
            float dc = ((b & 1) == 0) ? 12.0f : -12.0f;
            for (int i = 0; i < 16; ++i) blk[i] = dc + 0.25f * (float)rng.normal();
        } else if (regime == "mixed_transformer_layer_50_50") {
            if ((b & 1) == 0) {
                for (int i = 0; i < 16; ++i) {
                    double u = rng.uniform01() - 0.5;
                    double lap = (u < 0.0 ? 1.0 : -1.0) * std::log(1.0 - 2.0 * std::fabs(u));
                    blk[i] = (float)(lap + 3.0);
                }
                if (((b >> 1) & 3) == 0) {
                    int p0 = (int)(rng.next_u64() & 15ULL);
                    blk[p0] += (rng.next_u64() & 1ULL) ? 25.0f : -25.0f;
                }
            } else {
                int p = (int)(rng.next_u64() & 15ULL);
                float sgn = (rng.next_u64() & 1ULL) ? 30.0f : -30.0f;
                for (int i = 0; i < 16; ++i) blk[i] = (float)rng.normal();
                blk[p] += sgn;
            }
        }
    }
}

static void write_phase(const std::string& path, const std::string& tag) {
    if (path.empty()) return;
    std::ofstream pf(path);
    pf << tag << "\n";
    pf.flush();
}

static inline int grid_for_blocks(int n_blocks, int block_threads) {
    int total_threads = n_blocks * 4;
    // Round up to full warps
    total_threads = ((total_threads + 31) / 32) * 32;
    return (total_threads + block_threads - 1) / block_threads;
}

static float compute_global_scale(const std::vector<float>& X) {
    float am = 0.0f;
    for (float v : X) am = std::max(am, std::fabs(v));
    return std::max(1.0f, am / (6.0f * 448.0f));
}

// ============================================================================
// Verification Mode: Codec Parity + CPU-vs-GPU Adaptive Gate Parity
// ============================================================================
static int run_verify_mode(const std::string& out_path, const cudaDeviceProp& prop) {
    // 1. Codec equivalence over 65,536 FP4 pairs & 65,536 FP8 scales
    const int n_pairs = 65536;
    const int n_f8 = 65536;
    SplitMix64 rng(0x5a120aULL);
    std::vector<float> h_f4(2 * n_pairs), h_f8(n_f8);
    // Include exact E2M1 midpoints & extremes
    const float edge_f4[16] = {0.0f, -0.0f, 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f,
                               5.0f, 6.0f, 10.0f, -0.25f, -0.75f, -2.5f, -5.0f, -10.0f};
    for (int i = 0; i < 2 * n_pairs; ++i) {
        h_f4[i] = (i < 16) ? edge_f4[i] : (float)(rng.normal() * 3.0);
    }
    for (int i = 0; i < n_f8; ++i) {
        h_f8[i] = (i == 0) ? 0.0f : (i == 1 ? 448.0f : (float)(std::exp(rng.uniform01() * 14.0 - 8.0)));
    }
    float *d_f4 = nullptr, *d_f8 = nullptr;
    int *d_fp4_m = nullptr, *d_fp8_m = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f4, h_f4.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f8, h_f8.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fp4_m, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_fp8_m, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_fp4_m, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_fp8_m, 0, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_f4, h_f4.data(), h_f4.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f8, h_f8.data(), h_f8.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_verify_codecs<<<(n_pairs + 255) / 256, 256>>>(d_f4, n_pairs, d_f8, n_f8, d_fp4_m, d_fp8_m);
    CUDA_CHECK(cudaDeviceSynchronize());
    int fp4_mism = 0, fp8_mism = 0;
    CUDA_CHECK(cudaMemcpy(&fp4_mism, d_fp4_m, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&fp8_mism, d_fp8_m, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_f4); cudaFree(d_f8); cudaFree(d_fp4_m); cudaFree(d_fp8_m);

    // 2. End-to-end adaptive kernel CPU-vs-GPU parity over 2048 diverse blocks
    const int n_blocks = 2048;
    const int n_elems = n_blocks * 16;
    std::vector<float> h_X;
    generate_regime("mixed_transformer_layer_50_50", h_X, 32, 1024, 555ULL);
    // Inject explicit deterministic edge blocks in first 16 blocks
    for (int i = 0; i < 16; ++i) h_X[0 * 16 + i] = 0.0f;           // all-zero block
    for (int i = 0; i < 16; ++i) h_X[1 * 16 + i] = 7.5f;           // pure constant DC
    for (int i = 0; i < 16; ++i) h_X[2 * 16 + i] = (i == 3) ? 24.0f : 0.0f;  // exact 1-sparse spike
    for (int i = 0; i < 16; ++i) h_X[3 * 16 + i] = (i == 9) ? -18.0f : 0.0f; // negative 1-sparse spike
    for (int i = 0; i < 16; ++i) h_X[4 * 16 + i] = 12.0f + ((i == 0) ? 1.5f : 0.0f); // DC-dominated spike (must NOT bypass!)

    float gscale = compute_global_scale(h_X);

    float *d_X = nullptr, *d_MU = nullptr, *d_OUT = nullptr;
    uint8_t *d_Q = nullptr, *d_S = nullptr, *d_B = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_blocks * 8));
    CUDA_CHECK(cudaMalloc(&d_S, (size_t)n_blocks));
    CUDA_CHECK(cudaMalloc(&d_MU, (size_t)n_blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)(n_blocks / 8)));
    CUDA_CHECK(cudaMalloc(&d_OUT, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));

    int grid = grid_for_blocks(n_blocks, 256);
    k_adaptive_mcfwht_nvfp4<<<grid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, gscale, n_blocks);
    k_adaptive_mcfwht_dequant<<<grid, 256>>>(d_Q, d_S, d_MU, d_B, d_OUT, gscale, n_blocks);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_Q((size_t)n_blocks * 8), h_S(n_blocks), h_B(n_blocks / 8);
    std::vector<float> h_MU(n_blocks), h_OUT(n_elems);
    CUDA_CHECK(cudaMemcpy(h_Q.data(), d_Q, h_Q.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S.data(), d_S, h_S.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_MU.data(), d_MU, h_MU.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_B.data(), d_B, h_B.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_OUT.data(), d_OUT, h_OUT.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int bypass_mism = 0, scale_mism = 0, q_byte_mism = 0, bypass_count = 0;
    double max_deq_err = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t ref_q[8];
        uint8_t ref_s = 0;
        float ref_mu = 0.0f;
        bool ref_byp = false;
        float ref_dq[16];
        cpu_adaptive_quant_block(h_X.data() + b * 16, gscale, ref_q, ref_s, ref_mu, ref_byp, ref_dq);
        bool gpu_byp = (((h_B[b >> 3] >> (b & 7)) & 1u) != 0u);
        if (gpu_byp) bypass_count += 1;
        if (gpu_byp != ref_byp) bypass_mism += 1;
        if (h_S[b] != ref_s) scale_mism += 1;
        for (int i = 0; i < 8; ++i) {
            if (h_Q[b * 8 + i] != ref_q[i]) {
                // Allow signed zero nibble (-0 vs +0) only if decoded values equal
                float g0 = sw_e2m1_nibble_to_float(h_Q[b * 8 + i] & 0xFu);
                float g1 = sw_e2m1_nibble_to_float((h_Q[b * 8 + i] >> 4) & 0xFu);
                float r0 = sw_e2m1_nibble_to_float(ref_q[i] & 0xFu);
                float r1 = sw_e2m1_nibble_to_float((ref_q[i] >> 4) & 0xFu);
                if (g0 != r0 || g1 != r1) q_byte_mism += 1;
            }
        }
        for (int i = 0; i < 16; ++i) {
            max_deq_err = std::max(max_deq_err, std::fabs((double)h_OUT[b * 16 + i] - (double)ref_dq[i]));
        }
    }

    // Verify specific edge-block gate decisions explicitly
    bool b0_zero_bypass = ((h_B[0] >> 0) & 1u) != 0u;      // must be false
    bool b1_const_bypass = ((h_B[0] >> 1) & 1u) != 0u;     // must be false
    bool b2_spike_bypass = ((h_B[0] >> 2) & 1u) != 0u;     // must be true
    bool b3_negspike_bypass = ((h_B[0] >> 3) & 1u) != 0u;  // must be true
    bool b4_dcspike_bypass = ((h_B[0] >> 4) & 1u) != 0u;   // must be false (DC dominates!)
    bool edge_gates_ok = (!b0_zero_bypass) && (!b1_const_bypass) && b2_spike_bypass &&
                         b3_negspike_bypass && (!b4_dcspike_bypass);

    cudaFree(d_X); cudaFree(d_Q); cudaFree(d_S); cudaFree(d_MU); cudaFree(d_B); cudaFree(d_OUT);

    bool all_ok = (fp4_mism == 0) && (fp8_mism == 0) && (bypass_mism == 0) &&
                  (scale_mism == 0) && (q_byte_mism == 0) && (max_deq_err < 1e-4) && edge_gates_ok;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(8);
    oss << "{\n";
    oss << "  \"device_name\": \"" << prop.name << "\",\n";
    oss << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
    oss << "  \"fp4_codec_pairs_checked\": " << n_pairs << ",\n";
    oss << "  \"fp4_codec_mismatches\": " << fp4_mism << ",\n";
    oss << "  \"fp8_codec_values_checked\": " << n_f8 << ",\n";
    oss << "  \"fp8_codec_mismatches\": " << fp8_mism << ",\n";
    oss << "  \"adaptive_blocks_checked\": " << n_blocks << ",\n";
    oss << "  \"adaptive_bypass_count\": " << bypass_count << ",\n";
    oss << "  \"adaptive_bypass_mismatches\": " << bypass_mism << ",\n";
    oss << "  \"adaptive_scale_mismatches\": " << scale_mism << ",\n";
    oss << "  \"adaptive_q_value_mismatches\": " << q_byte_mism << ",\n";
    oss << "  \"adaptive_max_dequant_abs_err\": " << max_deq_err << ",\n";
    oss << "  \"edge_gates_ok\": " << (edge_gates_ok ? "true" : "false") << ",\n";
    oss << "  \"verify_pass\": " << (all_ok ? "true" : "false") << "\n";
    oss << "}\n";

    std::string js = oss.str();
    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << js;
    }
    std::cout << js;
    return all_ok ? 0 : 2;
}

// ============================================================================
// Accuracy Mode: All 5 Regimes x All 5 Arms (Reconstruction + Projection + Flips)
// ============================================================================
struct ArmMetrics {
    std::string arm;
    double bypass_rate;
    double rec_rel_l2;
    double proj_rel_l2;
    int argmax_flips;
    double argmax_flip_rate;
    double mean_abs_logit_err;
};

static int run_accuracy_mode(const std::string& out_path,
                             const std::string& phase_file,
                             const cudaDeviceProp& prop) {
    const int M = 4096, K = 1024, N = 128;
    const int n_elems = M * K;
    const int n_blocks = n_elems / 16;
    const int n_bbytes = n_blocks / 8;

    // Shared normalized projection weights W[N, K]
    SplitMix64 wrng(0x20261214ULL);
    std::vector<float> h_W((size_t)N * (size_t)K);
    double inv_sqrt_k = 1.0 / std::sqrt((double)K);
    for (size_t i = 0; i < h_W.size(); ++i) {
        h_W[i] = (float)(wrng.normal() * inv_sqrt_k);
    }

    float *d_X = nullptr, *d_W = nullptr, *d_Xhat = nullptr, *d_MU = nullptr;
    double *d_Yref = nullptr, *d_Yhat = nullptr;
    uint8_t *d_Q = nullptr, *d_S = nullptr, *d_B = nullptr, *d_Bnull = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Xhat, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_MU, (size_t)n_blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Yref, (size_t)M * (size_t)N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Yhat, (size_t)M * (size_t)N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_blocks * 8));
    CUDA_CHECK(cudaMalloc(&d_S, (size_t)n_blocks));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_Bnull, (size_t)n_bbytes));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_X(n_elems), h_Xhat(n_elems);
    std::vector<double> h_Yref((size_t)M * (size_t)N), h_Yhat((size_t)M * (size_t)N);
    std::vector<uint8_t> h_B(n_bbytes), h_Bnull(n_bbytes);
    std::vector<int> ref_argmax(M);

    const std::vector<std::string> regimes = {
        "realistic_llm_dc_shifted",
        "heavy_tail_outliers",
        "attention_sink_1sparse",
        "bimodal_dc_cliff",
        "mixed_transformer_layer_50_50"
    };

    dim3 proj_blk(16, 16);
    dim3 proj_grd((N + 15) / 16, (M + 15) / 16);
    int qgrid = grid_for_blocks(n_blocks, 256);

    auto eval_xhat = [&](const std::string& arm, double byp_rate, double x_norm2, double y_norm2) -> ArmMetrics {
        CUDA_CHECK(cudaMemcpy(h_Xhat.data(), d_Xhat, (size_t)n_elems * sizeof(float), cudaMemcpyDeviceToHost));
        k_linear_proj_fp64acc<<<proj_grd, proj_blk>>>(d_Xhat, d_W, d_Yhat, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_Yhat.data(), d_Yhat, h_Yhat.size() * sizeof(double), cudaMemcpyDeviceToHost));

        double dx2 = 0.0;
        for (int i = 0; i < n_elems; ++i) {
            double d = (double)h_Xhat[i] - (double)h_X[i];
            dx2 += d * d;
        }
        double dy2 = 0.0, abs_err = 0.0;
        int flips = 0;
        for (int m = 0; m < M; ++m) {
            int best_j = 0;
            double best_v = h_Yhat[(size_t)m * N];
            for (int n = 0; n < N; ++n) {
                double yh = h_Yhat[(size_t)m * N + n];
                double yr = h_Yref[(size_t)m * N + n];
                double d = yh - yr;
                dy2 += d * d;
                abs_err += std::fabs(d);
                if (yh > best_v) {
                    best_v = yh;
                    best_j = n;
                }
            }
            if (best_j != ref_argmax[m]) flips += 1;
        }
        ArmMetrics am;
        am.arm = arm;
        am.bypass_rate = byp_rate;
        am.rec_rel_l2 = std::sqrt(dx2 / std::max(x_norm2, 1e-30));
        am.proj_rel_l2 = std::sqrt(dy2 / std::max(y_norm2, 1e-30));
        am.argmax_flips = flips;
        am.argmax_flip_rate = (double)flips / (double)M;
        am.mean_abs_logit_err = abs_err / ((double)M * (double)N);
        return am;
    };

    write_phase(phase_file, "ad_accuracy_eval");
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{\n";
    oss << "  \"device_name\": \"" << prop.name << "\",\n";
    oss << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
    oss << "  \"shape\": {\"M\": " << M << ", \"K\": " << K << ", \"N\": " << N << "},\n";
    oss << "  \"preregistered_gate\": {\n";
    oss << "    \"tau_crest_sq\": 8.0,\n";
    oss << "    \"tau_dc_ratio\": 0.25,\n";
    oss << "    \"division_free_predicate\": \"(2.0 * c_amax^2 > c_ss) && (48.0 * mu^2 < c_ss)\",\n";
    oss << "    \"metadata_bpw\": 0.0625\n";
    oss << "  },\n";
    oss << "  \"regimes\": {\n";

    for (size_t ri = 0; ri < regimes.size(); ++ri) {
        const std::string& reg = regimes[ri];
        generate_regime(reg, h_X, M, K, 10001ULL + (uint64_t)ri * 97ULL);
        float gscale = compute_global_scale(h_X);

        double x_norm2 = 0.0;
        for (int i = 0; i < n_elems; ++i) x_norm2 += (double)h_X[i] * (double)h_X[i];

        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
        k_linear_proj_fp64acc<<<proj_grd, proj_blk>>>(d_X, d_W, d_Yref, M, N, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_Yref.data(), d_Yref, h_Yref.size() * sizeof(double), cudaMemcpyDeviceToHost));

        double y_norm2 = 0.0;
        for (int m = 0; m < M; ++m) {
            int best_j = 0;
            double best_v = h_Yref[(size_t)m * N];
            for (int n = 0; n < N; ++n) {
                double yr = h_Yref[(size_t)m * N + n];
                y_norm2 += yr * yr;
                if (yr > best_v) {
                    best_v = yr;
                    best_j = n;
                }
            }
            ref_argmax[m] = best_j;
        }

        std::vector<ArmMetrics> arms;

        // 1. plain_nvfp4
        k_nvfp4_plain_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, gscale, n_blocks);
        k_nvfp4_dequant_plain_v4<<<qgrid, 256>>>(d_Q, d_S, d_Xhat, gscale, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());
        arms.push_back(eval_xhat("plain_nvfp4", 1.0, x_norm2, y_norm2));

        // 2. uncentred_fwht16_nvfp4
        k_nvfp4_fwht16_unc_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, gscale, n_blocks);
        k_nvfp4_dequant_fwht16_unc_v4<<<qgrid, 256>>>(d_Q, d_S, d_Xhat, gscale, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());
        arms.push_back(eval_xhat("uncentred_fwht16_nvfp4", 0.0, x_norm2, y_norm2));

        // 3. mcfwht16_nvfp4
        k_nvfp4_mcfwht16_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, gscale, n_blocks);
        k_nvfp4_dequant_mcfwht16_v4<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_Xhat, gscale, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());
        arms.push_back(eval_xhat("mcfwht16_nvfp4", 0.0, x_norm2, y_norm2));

        // 4. adaptive_crest_mcfwht16_nvfp4
        k_adaptive_mcfwht_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, gscale, n_blocks);
        k_adaptive_mcfwht_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_B, d_Xhat, gscale, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_B.data(), d_B, h_B.size(), cudaMemcpyDeviceToHost));
        int byp_cnt = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if ((h_B[b >> 3] >> (b & 7)) & 1u) byp_cnt += 1;
        }
        double byp_rate = (double)byp_cnt / (double)n_blocks;
        arms.push_back(eval_xhat("adaptive_crest_mcfwht16_nvfp4", byp_rate, x_norm2, y_norm2));

        // 5. random_1bit_gate_null (3 independent matched-rate seeds averaged)
        double null_rec = 0.0, null_proj = 0.0, null_fr = 0.0, null_mae = 0.0, null_byp = 0.0;
        int null_flips_sum = 0;
        const int n_null_seeds = 3;
        for (int ns = 0; ns < n_null_seeds; ++ns) {
            SplitMix64 nrng(880001ULL + (uint64_t)ri * 31ULL + (uint64_t)ns * 7919ULL);
            std::fill(h_Bnull.begin(), h_Bnull.end(), (uint8_t)0u);
            int nb_cnt = 0;
            for (int b = 0; b < n_blocks; ++b) {
                if (nrng.uniform01() < byp_rate) {
                    h_Bnull[b >> 3] |= (uint8_t)(1u << (b & 7));
                    nb_cnt += 1;
                }
            }
            CUDA_CHECK(cudaMemcpy(d_Bnull, h_Bnull.data(), h_Bnull.size(), cudaMemcpyHostToDevice));
            k_random_gate_null_nvfp4<<<qgrid, 256>>>(d_X, d_Bnull, d_Q, d_S, d_MU, gscale, n_blocks);
            k_adaptive_mcfwht_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_Bnull, d_Xhat, gscale, n_blocks);
            CUDA_CHECK(cudaDeviceSynchronize());
            ArmMetrics nm = eval_xhat("random_1bit_gate_null", (double)nb_cnt / (double)n_blocks, x_norm2, y_norm2);
            null_byp += nm.bypass_rate;
            null_rec += nm.rec_rel_l2;
            null_proj += nm.proj_rel_l2;
            null_flips_sum += nm.argmax_flips;
            null_fr += nm.argmax_flip_rate;
            null_mae += nm.mean_abs_logit_err;
        }
        ArmMetrics null_avg;
        null_avg.arm = "random_1bit_gate_null";
        null_avg.bypass_rate = null_byp / n_null_seeds;
        null_avg.rec_rel_l2 = null_rec / n_null_seeds;
        null_avg.proj_rel_l2 = null_proj / n_null_seeds;
        null_avg.argmax_flips = (null_flips_sum + n_null_seeds / 2) / n_null_seeds;
        null_avg.argmax_flip_rate = null_fr / n_null_seeds;
        null_avg.mean_abs_logit_err = null_mae / n_null_seeds;
        arms.push_back(null_avg);

        oss << "    \"" << reg << "\": {\n";
        oss << "      \"global_scale\": " << gscale << ",\n";
        oss << "      \"arms\": [\n";
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const auto& a = arms[ai];
            oss << "        {\"arm\": \"" << a.arm
                << "\", \"bypass_rate\": " << a.bypass_rate
                << ", \"rec_rel_l2\": " << a.rec_rel_l2
                << ", \"proj_rel_l2\": " << a.proj_rel_l2
                << ", \"argmax_flips\": " << a.argmax_flips
                << ", \"argmax_flip_rate\": " << a.argmax_flip_rate
                << ", \"mean_abs_logit_err\": " << a.mean_abs_logit_err << "}";
            oss << (ai + 1 < arms.size() ? ",\n" : "\n");
        }
        oss << "      ]\n";
        oss << "    }" << (ri + 1 < regimes.size() ? ",\n" : "\n");
    }
    oss << "  }\n";
    oss << "}\n";

    std::string js = oss.str();
    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << js;
    }
    std::cout << js;

    cudaFree(d_X); cudaFree(d_W); cudaFree(d_Xhat); cudaFree(d_MU);
    cudaFree(d_Yref); cudaFree(d_Yhat); cudaFree(d_Q); cudaFree(d_S);
    cudaFree(d_B); cudaFree(d_Bnull);
    return 0;
}

// ============================================================================
// Sustained Throughput & 10 Hz NVML Energy Microbenchmark (8192 x 4096)
// ============================================================================
struct AdBenchRow {
    std::string phase;
    std::string kernel;
    std::string regime;
    int iters;
    double total_ms;
    double ms_per_call;
    double bytes_moved;
    double eff_gbps;
    double overhead_vs_plain_pct;
};

static int run_bench_mode(const std::string& out_path,
                          const std::string& phase_file,
                          const cudaDeviceProp& prop) {
    const int M = 8192, K = 4096;
    const int n_elems = M * K;      // 33,554,432 floats = 134.217728 MB read
    const int n_blocks = n_elems / 16;  // 2,097,152 blocks
    const int n_bbytes = n_blocks / 8;  // 262,144 bytes (0.0625 bpw)

    std::vector<float> h_X_mixed, h_X_llm, h_X_sink;
    generate_regime("mixed_transformer_layer_50_50", h_X_mixed, M, K, 4201ULL);
    generate_regime("realistic_llm_dc_shifted", h_X_llm, M, K, 4202ULL);
    generate_regime("attention_sink_1sparse", h_X_sink, M, K, 4203ULL);
    float gs_mixed = compute_global_scale(h_X_mixed);
    float gs_llm = compute_global_scale(h_X_llm);
    float gs_sink = compute_global_scale(h_X_sink);

    std::vector<uint8_t> h_Bnull(n_bbytes, 0xAAu);  // 50% matched null bitmask

    float *d_X = nullptr, *d_MU = nullptr, *d_OUT = nullptr;
    uint8_t *d_Q = nullptr, *d_S = nullptr, *d_B = nullptr, *d_Bnull = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_blocks * 8));
    CUDA_CHECK(cudaMalloc(&d_S, (size_t)n_blocks));
    CUDA_CHECK(cudaMalloc(&d_MU, (size_t)n_blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_Bnull, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_OUT, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_Bnull, h_Bnull.data(), h_Bnull.size(), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    int qgrid = grid_for_blocks(n_blocks, 256);
    std::vector<AdBenchRow> rows;
    double plain_ms = 0.0;

    auto run_sust = [&](const std::string& phase, const std::string& kname,
                        const std::string& reg, double bytes_moved, auto fn) {
        for (int w = 0; w < 25; ++w) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < 40; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float probe_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&probe_ms, ev0, ev1));
        double one_ms = std::max((double)probe_ms / 40.0, 0.02);
        int iters = std::max(400, std::min(20000, (int)(2200.0 / one_ms)));

        write_phase(phase_file, phase);
        for (int w = 0; w < 30; ++w) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
        double ms_call = (double)total_ms / (double)iters;
        if (plain_ms == 0.0) plain_ms = ms_call;

        AdBenchRow r;
        r.phase = phase;
        r.kernel = kname;
        r.regime = reg;
        r.iters = iters;
        r.total_ms = (double)total_ms;
        r.ms_per_call = ms_call;
        r.bytes_moved = bytes_moved;
        r.eff_gbps = (bytes_moved / 1e9) / (ms_call * 1e-3);
        r.overhead_vs_plain_pct = ((ms_call / plain_ms) - 1.0) * 100.0;
        rows.push_back(r);
    };

    double bytes_plain = (double)n_elems * 4.0 + (double)n_blocks * 9.0;
    double bytes_mc = bytes_plain + (double)n_blocks * 4.0;
    double bytes_adapt = bytes_mc + (double)n_bbytes;

    CUDA_CHECK(cudaMemcpy(d_X, h_X_mixed.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
    // 2.0 s steady-state GPU thermal/power warmup before phase 1 NVML measurement
    write_phase(phase_file, "ad_power_warmup");
    for (int w = 0; w < 9000; ++w) {
        k_nvfp4_plain_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs_mixed, n_blocks);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    run_sust("ad_plain", "plain_nvfp4", "mixed_transformer_layer_50_50", bytes_plain, [&]() {
        k_nvfp4_plain_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs_mixed, n_blocks);
    });
    run_sust("ad_unc_fwht16", "uncentred_fwht16_nvfp4", "mixed_transformer_layer_50_50", bytes_plain, [&]() {
        k_nvfp4_fwht16_unc_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs_mixed, n_blocks);
    });
    run_sust("ad_mcfwht16", "mcfwht16_nvfp4", "mixed_transformer_layer_50_50", bytes_mc, [&]() {
        k_nvfp4_mcfwht16_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, gs_mixed, n_blocks);
    });
    run_sust("ad_crest_mixed50", "adaptive_crest_mcfwht16_nvfp4", "mixed_transformer_layer_50_50", bytes_adapt, [&]() {
        k_adaptive_mcfwht_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, gs_mixed, n_blocks);
    });
    run_sust("ad_rand_null", "random_1bit_gate_null", "mixed_transformer_layer_50_50", bytes_adapt, [&]() {
        k_random_gate_null_nvfp4<<<qgrid, 256>>>(d_X, d_Bnull, d_Q, d_S, d_MU, gs_mixed, n_blocks);
    });
    run_sust("ad_crest_dequant", "adaptive_crest_dequant", "mixed_transformer_layer_50_50", bytes_adapt, [&]() {
        k_adaptive_mcfwht_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_B, d_OUT, gs_mixed, n_blocks);
    });

    CUDA_CHECK(cudaMemcpy(d_X, h_X_llm.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
    run_sust("ad_crest_llm", "adaptive_crest_mcfwht16_nvfp4", "realistic_llm_dc_shifted", bytes_adapt, [&]() {
        k_adaptive_mcfwht_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, gs_llm, n_blocks);
    });

    CUDA_CHECK(cudaMemcpy(d_X, h_X_sink.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
    run_sust("ad_crest_sink100", "adaptive_crest_mcfwht16_nvfp4", "attention_sink_1sparse", bytes_adapt, [&]() {
        k_adaptive_mcfwht_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, gs_sink, n_blocks);
    });

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    oss << "{\n";
    oss << "  \"device_name\": \"" << prop.name << "\",\n";
    oss << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
    oss << "  \"shape\": {\"M\": " << M << ", \"K\": " << K << ", \"n_blocks\": " << n_blocks << "},\n";
    oss << "  \"benchmarks\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        oss << "    {\"phase\": \"" << r.phase << "\", \"kernel\": \"" << r.kernel
            << "\", \"regime\": \"" << r.regime << "\", \"iters\": " << r.iters
            << ", \"total_ms\": " << r.total_ms
            << ", \"ms_per_call\": " << r.ms_per_call
            << ", \"bytes_moved\": " << (uint64_t)r.bytes_moved
            << ", \"eff_gbps\": " << r.eff_gbps
            << ", \"overhead_vs_plain_pct\": " << r.overhead_vs_plain_pct << "}";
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
    cudaFree(d_X); cudaFree(d_Q); cudaFree(d_S); cudaFree(d_MU);
    cudaFree(d_B); cudaFree(d_Bnull); cudaFree(d_OUT);
    return 0;
}

static void run_ncu_mode() {
    const int M = 8192, K = 4096;
    const int n_elems = M * K;
    const int n_blocks = n_elems / 16;
    const int n_bbytes = n_blocks / 8;

    std::vector<float> h_X;
    generate_regime("mixed_transformer_layer_50_50", h_X, M, K, 4201ULL);
    float gs = compute_global_scale(h_X);
    std::vector<uint8_t> h_Bnull(n_bbytes, 0xAAu);

    float *d_X = nullptr, *d_MU = nullptr, *d_OUT = nullptr;
    uint8_t *d_Q = nullptr, *d_S = nullptr, *d_B = nullptr, *d_Bnull = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_blocks * 8));
    CUDA_CHECK(cudaMalloc(&d_S, (size_t)n_blocks));
    CUDA_CHECK(cudaMalloc(&d_MU, (size_t)n_blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_Bnull, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_OUT, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bnull, h_Bnull.data(), h_Bnull.size(), cudaMemcpyHostToDevice));

    int qgrid = grid_for_blocks(n_blocks, 256);
    k_nvfp4_plain_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs, n_blocks);
    k_nvfp4_fwht16_unc_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs, n_blocks);
    k_nvfp4_mcfwht16_v4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, gs, n_blocks);
    k_adaptive_mcfwht_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, gs, n_blocks);
    k_random_gate_null_nvfp4<<<qgrid, 256>>>(d_X, d_Bnull, d_Q, d_S, d_MU, gs, n_blocks);
    k_adaptive_mcfwht_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_B, d_OUT, gs, n_blocks);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_X); cudaFree(d_Q); cudaFree(d_S); cudaFree(d_MU);
    cudaFree(d_B); cudaFree(d_Bnull); cudaFree(d_OUT);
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

    if (mode == "verify") return run_verify_mode(out_path, prop);
    if (mode == "accuracy") return run_accuracy_mode(out_path, phase_file, prop);
    if (mode == "bench") return run_bench_mode(out_path, phase_file, prop);
    if (mode == "ncu") {
        run_ncu_mode();
        return 0;
    }
    fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
