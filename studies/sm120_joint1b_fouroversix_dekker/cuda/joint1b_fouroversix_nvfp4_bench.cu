// Blackwell sm_120a Fused Joint1b x 4/6 NVFP4 Quantizer Benchmark & Verifier
//
// Compares five register-local, 0 B static SMEM, 0-spill (LDL=0, STL=0) block-16
// NVFP4 quantization kernels on native sm_120a F2FP.SATFINITE.E2M1 hardware:
//   (a) k_plain_nvfp4              : Standard NVFP4 (static max=6, E4M3 cap=448, 4.5000 bpw)
//   (b) k_fouroversix_nvfp4        : Adaptive 4/6 block scaling (mit-han-lab/fouroversix,
//                                    arXiv:2512.02010; E4M3 cap=256, 4.5000 bpw)
//   (c) k_mcfwht16_nvfp4           : Un-gated mean-centered FWHT_16 + max=6 + fp16-mu (5.5000 bpw)
//   (d) k_adaptive_crest_mcfwht_46 : Division-free dual-dyadic crest-gated MC-FWHT_16 + 4/6
//                                    + fp16-mu + 1-bit warp ballot bypass (5.5625 bpw)
//   (e) k_joint1b_mcfwht_46        : Exact register-local sign(L1 - L0) joint MSE selector over
//                                    {plain 4/6, MC-FWHT_16 4/6} using Parseval's identity
//                                    (zero inverse FWHT during quantize), fp16-mu, and warp
//                                    __ballot_sync metadata (5.5625 bpw, zero extra HBM loads)
//
// Plus matched-rate randomized 1-bit null (k_random_null_46) and fused dequantizers.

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
    inline double exp_dist(double scale) {
        return -scale * std::log(uniform01());
    }
};

// ============================================================================
// Independent Bit-Exact E2M1 (FP4), UE4M3 (FP8 E4M3FN+), and Binary16 (FP16)
// ============================================================================
__host__ __device__ __forceinline__ uint8_t sw_float_to_e2m1_nibble(float x) {
    uint32_t xbits = 0u;
    memcpy(&xbits, &x, sizeof(xbits));
    uint8_t sign = (xbits >> 31) ? 8u : 0u;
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
        double scaled = (double)x * 512.0;
        double fl = floor(scaled);
        double frac = scaled - fl;
        int q = (int)fl;
        if (frac > 0.5 || (frac == 0.5 && (q & 1))) q += 1;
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

__host__ __device__ __forceinline__ uint16_t sw_float_to_fp16(float x) {
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int exp_f32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t frac_f32 = bits & 0x7FFFFFu;
    if (exp_f32 == 128) return (uint16_t)(sign | 0x7BFFu);
    int exp_h = exp_f32 + 15;
    if (exp_h >= 31) return (uint16_t)(sign | 0x7BFFu);
    if (exp_h <= 0) {
        if (exp_h < -10) return sign;
        uint32_t sig = 0x800000u | frac_f32;
        int shift = 14 - exp_h;
        uint32_t mant = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (mant & 1u))) mant += 1u;
        return (uint16_t)(sign | (uint16_t)mant);
    }
    uint32_t mant = frac_f32 >> 13;
    uint32_t rem = frac_f32 & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        mant += 1u;
        if (mant == 1024u) {
            mant = 0u;
            exp_h += 1;
            if (exp_h >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint16_t)exp_h << 10) | (uint16_t)mant);
}

__host__ __device__ __forceinline__ float sw_fp16_to_float(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    int exp_h = (int)((h >> 10) & 0x1Fu);
    int mant = (int)(h & 0x3FFu);
    float val = 0.0f;
    if (exp_h == 0) val = ldexpf((float)mant, -24);
    else if (exp_h == 31) val = 65504.0f;
    else val = ldexpf((float)(1024 + mant), exp_h - 25);
    return sign ? -val : val;
}

// ============================================================================
// Native sm_120a Hardware FP4 / FP8 / FP16 Converters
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

__device__ __forceinline__ uint16_t dev_float_to_fp16(float x) {
    float cx = fminf(fmaxf(x, -65504.0f), 65504.0f);
    __half h = __float2half_rn(cx);
    return __half_as_ushort(h);
}

__device__ __forceinline__ float dev_fp16_to_float(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// ============================================================================
// Register-Resident 4-Lane x 4-Float Block-16 Primitives (0 B SMEM, 0 Spills)
// Exact IEEE-754 RN pairwise tree reduction guarantees bit-exact CPU/GPU parity.
// 1 Warp (32 lanes) = 8 NVFP4 Blocks (128 floats) -> exact 1 byte ballot mask.
// ============================================================================
__device__ __forceinline__ void warp4_fwht16_inplace(float& a0, float& a1, float& a2, float& a3, int sub) {
    // Stage 1 (stride 1, in-register)
    float u0 = __fadd_rn(a0, a1);
    float u1 = __fsub_rn(a0, a1);
    float u2 = __fadd_rn(a2, a3);
    float u3 = __fsub_rn(a2, a3);
    // Stage 2 (stride 2, in-register)
    float t0 = __fadd_rn(u0, u2);
    float t2 = __fsub_rn(u0, u2);
    float t1 = __fadd_rn(u1, u3);
    float t3 = __fsub_rn(u1, u3);
    // Stage 3 (stride 4 -> XOR 1)
    float p0 = __shfl_xor_sync(0xffffffffu, t0, 1);
    float p1 = __shfl_xor_sync(0xffffffffu, t1, 1);
    float p2 = __shfl_xor_sync(0xffffffffu, t2, 1);
    float p3 = __shfl_xor_sync(0xffffffffu, t3, 1);
    bool hi1 = (sub & 1) != 0;
    t0 = hi1 ? __fsub_rn(p0, t0) : __fadd_rn(t0, p0);
    t1 = hi1 ? __fsub_rn(p1, t1) : __fadd_rn(t1, p1);
    t2 = hi1 ? __fsub_rn(p2, t2) : __fadd_rn(t2, p2);
    t3 = hi1 ? __fsub_rn(p3, t3) : __fadd_rn(t3, p3);
    // Stage 4 (stride 8 -> XOR 2)
    p0 = __shfl_xor_sync(0xffffffffu, t0, 2);
    p1 = __shfl_xor_sync(0xffffffffu, t1, 2);
    p2 = __shfl_xor_sync(0xffffffffu, t2, 2);
    p3 = __shfl_xor_sync(0xffffffffu, t3, 2);
    bool hi2 = (sub & 2) != 0;
    a0 = __fmul_rn(hi2 ? __fsub_rn(p0, t0) : __fadd_rn(t0, p0), 0.25f);
    a1 = __fmul_rn(hi2 ? __fsub_rn(p1, t1) : __fadd_rn(t1, p1), 0.25f);
    a2 = __fmul_rn(hi2 ? __fsub_rn(p2, t2) : __fadd_rn(t2, p2), 0.25f);
    a3 = __fmul_rn(hi2 ? __fsub_rn(p3, t3) : __fadd_rn(t3, p3), 0.25f);
}

__device__ __forceinline__ float block16_reduce_sum4(float a0, float a1, float a2, float a3) {
    float s = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
    return s;
}

__device__ __forceinline__ float block16_reduce_amax4(float a0, float a1, float a2, float a3) {
    float m = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    return m;
}

__device__ __forceinline__ uint8_t pack_warp8_byte(uint32_t mask) {
    return (uint8_t)(((mask >> 0) & 1u) |
                     (((mask >> 4) & 1u) << 1) |
                     (((mask >> 8) & 1u) << 2) |
                     (((mask >> 12) & 1u) << 3) |
                     (((mask >> 16) & 1u) << 4) |
                     (((mask >> 20) & 1u) << 5) |
                     (((mask >> 24) & 1u) << 6) |
                     (((mask >> 28) & 1u) << 7));
}

struct Quant46Result {
    uint16_t q16;
    uint8_t sc_u8;
    bool sel4;
    float sse;
};

__device__ __forceinline__ Quant46Result quant46_reg4(
    float a0, float a1, float a2, float a3, float global_scale_46
) {
    float amax = block16_reduce_amax4(a0, a1, a2, a3);
    float inv_g6 = (global_scale_46 > 0.0f) ? __fdiv_rn(1.0f, __fmul_rn(6.0f, global_scale_46)) : 0.0f;
    float raw_s6 = __fmul_rn(amax, inv_g6);
    float raw_s4 = __fmul_rn(raw_s6, 1.5f);

    uint8_t sc6_u8 = dev_float_to_ue4m3(raw_s6);
    uint8_t sc4_u8 = dev_float_to_ue4m3(raw_s4);

    float sc6 = __fmul_rn(dev_ue4m3_to_float(sc6_u8), global_scale_46);
    float sc4 = __fmul_rn(dev_ue4m3_to_float(sc4_u8), global_scale_46);
    float inv_sc6 = (sc6 > 0.0f) ? __fdiv_rn(1.0f, sc6) : 0.0f;
    float inv_sc4 = (sc4 > 0.0f) ? __fdiv_rn(1.0f, sc4) : 0.0f;

    // Candidate 6 (max=6)
    uint8_t b6_0 = dev_pack_e2m1x2(__fmul_rn(a0, inv_sc6), __fmul_rn(a1, inv_sc6));
    uint8_t b6_1 = dev_pack_e2m1x2(__fmul_rn(a2, inv_sc6), __fmul_rn(a3, inv_sc6));
    float2 u6_01 = dev_unpack_e2m1x2(b6_0);
    float2 u6_23 = dev_unpack_e2m1x2(b6_1);
    float d6_0 = __fsub_rn(__fmul_rn(u6_01.x, sc6), a0);
    float d6_1 = __fsub_rn(__fmul_rn(u6_01.y, sc6), a1);
    float d6_2 = __fsub_rn(__fmul_rn(u6_23.x, sc6), a2);
    float d6_3 = __fsub_rn(__fmul_rn(u6_23.y, sc6), a3);
    float sse6 = block16_reduce_sum4(__fmul_rn(d6_0, d6_0), __fmul_rn(d6_1, d6_1),
                                     __fmul_rn(d6_2, d6_2), __fmul_rn(d6_3, d6_3));

    // Candidate 4 (max=4, 1.5x scale expansion embedded in E4M3 scale byte)
    uint8_t b4_0 = dev_pack_e2m1x2(__fmul_rn(a0, inv_sc4), __fmul_rn(a1, inv_sc4));
    uint8_t b4_1 = dev_pack_e2m1x2(__fmul_rn(a2, inv_sc4), __fmul_rn(a3, inv_sc4));
    float2 u4_01 = dev_unpack_e2m1x2(b4_0);
    float2 u4_23 = dev_unpack_e2m1x2(b4_1);
    float d4_0 = __fsub_rn(__fmul_rn(u4_01.x, sc4), a0);
    float d4_1 = __fsub_rn(__fmul_rn(u4_01.y, sc4), a1);
    float d4_2 = __fsub_rn(__fmul_rn(u4_23.x, sc4), a2);
    float d4_3 = __fsub_rn(__fmul_rn(u4_23.y, sc4), a3);
    float sse4 = block16_reduce_sum4(__fmul_rn(d4_0, d4_0), __fmul_rn(d4_1, d4_1),
                                     __fmul_rn(d4_2, d4_2), __fmul_rn(d4_3, d4_3));

    bool sel4 = (sse4 < sse6);
    Quant46Result res;
    uint16_t q6 = (uint16_t)b6_0 | ((uint16_t)b6_1 << 8);
    uint16_t q4 = (uint16_t)b4_0 | ((uint16_t)b4_1 << 8);
    res.q16 = sel4 ? q4 : q6;
    res.sc_u8 = sel4 ? sc4_u8 : sc6_u8;
    res.sel4 = sel4;
    res.sse = sel4 ? sse4 : sse6;
    return res;
}

// ============================================================================
// Codec Parity Verification Kernel (HW PTX vs Software Reference)
// ============================================================================
__global__ void k_verify_codecs(const float* __restrict__ in_f4,
                                int n_pairs,
                                const float* __restrict__ in_f8,
                                int n_f8,
                                const float* __restrict__ in_f16,
                                int n_f16,
                                int* __restrict__ fp4_mism,
                                int* __restrict__ fp8_mism,
                                int* __restrict__ fp16_mism) {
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
    if (idx < n_f16) {
        uint16_t hw = dev_float_to_fp16(in_f16[idx]);
        uint16_t sw = sw_float_to_fp16(in_f16[idx]);
        if (hw != sw) atomicAdd(fp16_mism, 1);
    }
}

// ============================================================================
// ALL 5 PRODUCTION QUANTIZATION KERNELS + MATCHED-RATE NULL
// ============================================================================

// (a) Standard Plain NVFP4 (max=6, E4M3 cap=448, 4.5000 bpw)
__global__ void k_plain_nvfp4(const float* __restrict__ X,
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
    float inv_g6 = (global_scale > 0.0f) ? __fdiv_rn(1.0f, __fmul_rn(6.0f, global_scale)) : 0.0f;
    uint8_t sc_u8 = dev_float_to_ue4m3(__fmul_rn(amax, inv_g6));
    float sc_val = __fmul_rn(dev_ue4m3_to_float(sc_u8), global_scale);
    float inv_sc = (sc_val > 0.0f) ? __fdiv_rn(1.0f, sc_val) : 0.0f;

    uint8_t b0 = dev_pack_e2m1x2(__fmul_rn(v.x, inv_sc), __fmul_rn(v.y, inv_sc));
    uint8_t b1 = dev_pack_e2m1x2(__fmul_rn(v.z, inv_sc), __fmul_rn(v.w, inv_sc));
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = (uint16_t)b0 | ((uint16_t)b1 << 8);
        if (sub == 0) S[blk] = sc_u8;
    }
}

// (b) Exact Adaptive 4/6 NVFP4 (mit-han-lab/fouroversix arXiv:2512.02010, E4M3 cap=256, 4.5000 bpw)
__global__ void k_fouroversix_nvfp4(const float* __restrict__ X,
                                    uint8_t* __restrict__ Q,
                                    uint8_t* __restrict__ S,
                                    uint8_t* __restrict__ SEL4_BITS_OPT,
                                    float global_scale_46,
                                    int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
    int warp_global = tid >> 5;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    Quant46Result r = quant46_reg4(v.x, v.y, v.z, v.w, global_scale_46);
    uint32_t s4mask = (SEL4_BITS_OPT != nullptr) ? __ballot_sync(0xffffffffu, r.sel4 ? 1 : 0) : 0u;

    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = r.q16;
        if (sub == 0) S[blk] = r.sc_u8;
        if (lane == 0 && SEL4_BITS_OPT != nullptr) {
            SEL4_BITS_OPT[warp_global] = pack_warp8_byte(s4mask);
        }
    }
}

// (c) Un-gated Mean-Centered FWHT_16 + max=6 NVFP4 + fp16-mu (5.5000 bpw)
__global__ void k_mcfwht16_nvfp4(const float* __restrict__ X,
                                 uint8_t* __restrict__ Q,
                                 uint8_t* __restrict__ S,
                                 uint16_t* __restrict__ MU_FP16,
                                 float global_scale,
                                 int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float mu_raw = __fmul_rn(block16_reduce_sum4(v.x, v.y, v.z, v.w), 0.0625f);
    uint16_t mu_h = dev_float_to_fp16(mu_raw);
    float mu_f = dev_fp16_to_float(mu_h);

    float a0 = __fsub_rn(v.x, mu_f);
    float a1 = __fsub_rn(v.y, mu_f);
    float a2 = __fsub_rn(v.z, mu_f);
    float a3 = __fsub_rn(v.w, mu_f);
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);
    if (sub == 0) a0 = 0.0f;

    float amax = block16_reduce_amax4(a0, a1, a2, a3);
    float inv_g6 = (global_scale > 0.0f) ? __fdiv_rn(1.0f, __fmul_rn(6.0f, global_scale)) : 0.0f;
    uint8_t sc_u8 = dev_float_to_ue4m3(__fmul_rn(amax, inv_g6));
    float sc_val = __fmul_rn(dev_ue4m3_to_float(sc_u8), global_scale);
    float inv_sc = (sc_val > 0.0f) ? __fdiv_rn(1.0f, sc_val) : 0.0f;

    uint8_t b0 = dev_pack_e2m1x2(__fmul_rn(a0, inv_sc), __fmul_rn(a1, inv_sc));
    uint8_t b1 = dev_pack_e2m1x2(__fmul_rn(a2, inv_sc), __fmul_rn(a3, inv_sc));
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = (uint16_t)b0 | ((uint16_t)b1 << 8);
        if (sub == 0) {
            S[blk] = sc_u8;
            MU_FP16[blk] = mu_h;
        }
    }
}

// (d) Crest-Gated MC-FWHT_16 + Adaptive 4/6 + fp16-mu + 1-bit warp ballot (5.5625 bpw)
__global__ void k_adaptive_crest_mcfwht_46(const float* __restrict__ X,
                                           uint8_t* __restrict__ Q,
                                           uint8_t* __restrict__ S,
                                           uint16_t* __restrict__ MU_FP16,
                                           uint8_t* __restrict__ BYPASS_BITS,
                                           uint8_t* __restrict__ SEL4_BITS_OPT,
                                           float gs_raw_46,
                                           float gs_mc_46,
                                           int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
    int warp_global = tid >> 5;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float mu_raw = __fmul_rn(block16_reduce_sum4(v.x, v.y, v.z, v.w), 0.0625f);
    float c0 = __fsub_rn(v.x, mu_raw);
    float c1 = __fsub_rn(v.y, mu_raw);
    float c2 = __fsub_rn(v.z, mu_raw);
    float c3 = __fsub_rn(v.w, mu_raw);

    float c_amax = block16_reduce_amax4(c0, c1, c2, c3);
    float c_ss = block16_reduce_sum4(__fmul_rn(c0, c0), __fmul_rn(c1, c1),
                                     __fmul_rn(c2, c2), __fmul_rn(c3, c3));
    bool bypass = (__fmul_rn(__fmul_rn(2.0f, c_amax), c_amax) > c_ss) &&
                  (__fmul_rn(__fmul_rn(48.0f, mu_raw), mu_raw) < c_ss);

    uint32_t bmask = __ballot_sync(0xffffffffu, bypass ? 1 : 0);
    uint16_t mu_h = 0u;

    float q0 = v.x, q1 = v.y, q2 = v.z, q3 = v.w;
    if (bmask != 0xffffffffu) {
        mu_h = dev_float_to_fp16(mu_raw);
        float mu_f = dev_fp16_to_float(mu_h);
        float h0 = __fsub_rn(v.x, mu_f);
        float h1 = __fsub_rn(v.y, mu_f);
        float h2 = __fsub_rn(v.z, mu_f);
        float h3 = __fsub_rn(v.w, mu_f);
        warp4_fwht16_inplace(h0, h1, h2, h3, sub);
        if (sub == 0) h0 = 0.0f;
        if (!bypass) {
            q0 = h0;
            q1 = h1;
            q2 = h2;
            q3 = h3;
        }
    }

    float gs_dom = bypass ? gs_raw_46 : gs_mc_46;
    Quant46Result r = quant46_reg4(q0, q1, q2, q3, gs_dom);
    uint32_t s4mask = (SEL4_BITS_OPT != nullptr) ? __ballot_sync(0xffffffffu, r.sel4 ? 1 : 0) : 0u;

    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = r.q16;
        if (sub == 0) {
            S[blk] = r.sc_u8;
            MU_FP16[blk] = bypass ? (uint16_t)0u : mu_h;
        }
        if (lane == 0) {
            BYPASS_BITS[warp_global] = pack_warp8_byte(bmask);
            if (SEL4_BITS_OPT != nullptr) {
                SEL4_BITS_OPT[warp_global] = pack_warp8_byte(s4mask);
            }
        }
    }
}

// (e) Fused Joint1b x 4/6 NVFP4 Quantizer (OURS)
// Exact register-local sign(L1 - L0) joint MSE selector between {plain 4/6, MC-FWHT_16 4/6}
// using Parseval's orthogonal involution identity (zero inverse FWHT during quantization),
// fp16-mu (1.0 bpw), and warp __ballot_sync metadata (0.0625 bpw, total 5.5625 bpw).
__global__ void k_joint1b_mcfwht_46(const float* __restrict__ X,
                                    uint8_t* __restrict__ Q,
                                    uint8_t* __restrict__ S,
                                    uint16_t* __restrict__ MU_FP16,
                                    uint8_t* __restrict__ BYPASS_BITS,
                                    uint8_t* __restrict__ SEL4_BITS_OPT,
                                    float gs_raw_46,
                                    float gs_mc_46,
                                    int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
    int warp_global = tid >> 5;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);

    // Candidate 0: Plain adaptive 4/6 (domain-matched raw global scale)
    Quant46Result r_raw = quant46_reg4(v.x, v.y, v.z, v.w, gs_raw_46);

    // Candidate 1: Mean-centered FWHT_16 (with fp16-mu) + adaptive 4/6 (domain-matched MC global scale)
    float mu_raw = __fmul_rn(block16_reduce_sum4(v.x, v.y, v.z, v.w), 0.0625f);
    uint16_t mu_h = dev_float_to_fp16(mu_raw);
    float mu_f = dev_fp16_to_float(mu_h);

    float h0 = __fsub_rn(v.x, mu_f);
    float h1 = __fsub_rn(v.y, mu_f);
    float h2 = __fsub_rn(v.z, mu_f);
    float h3 = __fsub_rn(v.w, mu_f);
    warp4_fwht16_inplace(h0, h1, h2, h3, sub);

    // Exact Parseval DC residual from fp16 rounding of mu: h0_dc^2 = 16*(mu_raw - mu_f)^2
    float h0_dc_sq = (sub == 0) ? __fmul_rn(h0, h0) : 0.0f;
    if (sub == 0) h0 = 0.0f;
    float dc_err = __shfl_sync(0xffffffffu, h0_dc_sq, lane & ~3);

    Quant46Result r_mc = quant46_reg4(h0, h1, h2, h3, gs_mc_46);
    float L0 = r_raw.sse;
    float L1 = __fadd_rn(r_mc.sse, dc_err);

    // Exact 1-bit sign(L1 - L0) gate: tie favors plain 4/6 (bypass = 1)
    bool bypass = (L0 <= L1);
    uint16_t q_out = bypass ? r_raw.q16 : r_mc.q16;
    uint8_t sc_out = bypass ? r_raw.sc_u8 : r_mc.sc_u8;
    bool sel4_out = bypass ? r_raw.sel4 : r_mc.sel4;

    uint32_t bmask = __ballot_sync(0xffffffffu, bypass ? 1 : 0);
    uint32_t s4mask = (SEL4_BITS_OPT != nullptr) ? __ballot_sync(0xffffffffu, sel4_out ? 1 : 0) : 0u;

    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = q_out;
        if (sub == 0) {
            S[blk] = sc_out;
            MU_FP16[blk] = bypass ? (uint16_t)0u : mu_h;
        }
        if (lane == 0) {
            BYPASS_BITS[warp_global] = pack_warp8_byte(bmask);
            if (SEL4_BITS_OPT != nullptr) {
                SEL4_BITS_OPT[warp_global] = pack_warp8_byte(s4mask);
            }
        }
    }
}

// Matched-Rate Random 1-Bit Null + Adaptive 4/6 (for empirical null control)
__global__ void k_random_null_46(const float* __restrict__ X,
                                 const uint8_t* __restrict__ NULL_BYPASS_BITS,
                                 uint8_t* __restrict__ Q,
                                 uint8_t* __restrict__ S,
                                 uint16_t* __restrict__ MU_FP16,
                                 float gs_raw_46,
                                 float gs_mc_46,
                                 int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(X)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    bool bypass = valid ? (((NULL_BYPASS_BITS[blk >> 3] >> (blk & 7)) & 1u) != 0u) : true;
    uint32_t bmask = __ballot_sync(0xffffffffu, bypass ? 1 : 0);

    uint16_t mu_h = 0u;
    float q0 = v.x, q1 = v.y, q2 = v.z, q3 = v.w;
    if (bmask != 0xffffffffu) {
        float mu_raw = __fmul_rn(block16_reduce_sum4(v.x, v.y, v.z, v.w), 0.0625f);
        mu_h = dev_float_to_fp16(mu_raw);
        float mu_f = dev_fp16_to_float(mu_h);
        float h0 = __fsub_rn(v.x, mu_f);
        float h1 = __fsub_rn(v.y, mu_f);
        float h2 = __fsub_rn(v.z, mu_f);
        float h3 = __fsub_rn(v.w, mu_f);
        warp4_fwht16_inplace(h0, h1, h2, h3, sub);
        if (sub == 0) h0 = 0.0f;
        if (!bypass) {
            q0 = h0;
            q1 = h1;
            q2 = h2;
            q3 = h3;
        }
    }
    float gs_dom = bypass ? gs_raw_46 : gs_mc_46;
    Quant46Result r = quant46_reg4(q0, q1, q2, q3, gs_dom);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = r.q16;
        if (sub == 0) {
            S[blk] = r.sc_u8;
            MU_FP16[blk] = bypass ? (uint16_t)0u : mu_h;
        }
    }
}

// ============================================================================
// DEQUANTIZATION KERNELS
// ============================================================================
__global__ void k_dequant_plain(const uint8_t* __restrict__ Q,
                                const uint8_t* __restrict__ S,
                                float* __restrict__ OUT,
                                float global_scale,
                                int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    if (blk >= n_blocks) return;
    float sc = __fmul_rn(dev_ue4m3_to_float(S[blk]), global_scale);
    uint16_t packed2 = reinterpret_cast<const uint16_t*>(Q)[tid];
    float2 v01 = dev_unpack_e2m1x2((uint8_t)(packed2 & 0xFFu));
    float2 v23 = dev_unpack_e2m1x2((uint8_t)((packed2 >> 8) & 0xFFu));
    reinterpret_cast<float4*>(OUT)[tid] = make_float4(
        __fmul_rn(v01.x, sc), __fmul_rn(v01.y, sc),
        __fmul_rn(v23.x, sc), __fmul_rn(v23.y, sc));
}

__global__ void k_dequant_mcfwht16(const uint8_t* __restrict__ Q,
                                   const uint8_t* __restrict__ S,
                                   const uint16_t* __restrict__ MU_FP16,
                                   float* __restrict__ OUT,
                                   float global_scale,
                                   int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, mu = 0.f;
    if (valid) {
        float sc = __fmul_rn(dev_ue4m3_to_float(S[blk]), global_scale);
        mu = dev_fp16_to_float(MU_FP16[blk]);
        uint16_t packed2 = reinterpret_cast<const uint16_t*>(Q)[tid];
        float2 v01 = dev_unpack_e2m1x2((uint8_t)(packed2 & 0xFFu));
        float2 v23 = dev_unpack_e2m1x2((uint8_t)((packed2 >> 8) & 0xFFu));
        a0 = __fmul_rn(v01.x, sc);
        a1 = __fmul_rn(v01.y, sc);
        a2 = __fmul_rn(v23.x, sc);
        a3 = __fmul_rn(v23.y, sc);
    }
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);
    if (valid) {
        reinterpret_cast<float4*>(OUT)[tid] = make_float4(
            __fadd_rn(a0, mu), __fadd_rn(a1, mu),
            __fadd_rn(a2, mu), __fadd_rn(a3, mu));
    }
}

__global__ void k_joint1b_mcfwht_46_dequant(const uint8_t* __restrict__ Q,
                                            const uint8_t* __restrict__ S,
                                            const uint16_t* __restrict__ MU_FP16,
                                            const uint8_t* __restrict__ BYPASS_BITS,
                                            float* __restrict__ OUT,
                                            float gs_raw_46,
                                            float gs_mc_46,
                                            int n_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);

    bool bypass = true;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, mu = 0.f;
    if (valid) {
        bypass = (((BYPASS_BITS[blk >> 3] >> (blk & 7)) & 1u) != 0u);
        float gs_dom = bypass ? gs_raw_46 : gs_mc_46;
        float sc = __fmul_rn(dev_ue4m3_to_float(S[blk]), gs_dom);
        mu = bypass ? 0.0f : dev_fp16_to_float(MU_FP16[blk]);
        uint16_t packed2 = reinterpret_cast<const uint16_t*>(Q)[tid];
        float2 v01 = dev_unpack_e2m1x2((uint8_t)(packed2 & 0xFFu));
        float2 v23 = dev_unpack_e2m1x2((uint8_t)((packed2 >> 8) & 0xFFu));
        r0 = __fmul_rn(v01.x, sc);
        r1 = __fmul_rn(v01.y, sc);
        r2 = __fmul_rn(v23.x, sc);
        r3 = __fmul_rn(v23.y, sc);
    }
    uint32_t bmask = __ballot_sync(0xffffffffu, bypass ? 1 : 0);
    if (bmask != 0xffffffffu) {
        float h0 = r0, h1 = r1, h2 = r2, h3 = r3;
        warp4_fwht16_inplace(h0, h1, h2, h3, sub);
        if (!bypass) {
            r0 = __fadd_rn(h0, mu);
            r1 = __fadd_rn(h1, mu);
            r2 = __fadd_rn(h2, mu);
            r3 = __fadd_rn(h3, mu);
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
// Independent Host IEEE-754 Float32 Reference (Exact Pairwise Tree Parity)
// ============================================================================
static inline float host_tree_sum16(const float v[16]) {
    float l0 = (v[0] + v[1]) + (v[2] + v[3]);
    float l1 = (v[4] + v[5]) + (v[6] + v[7]);
    float l2 = (v[8] + v[9]) + (v[10] + v[11]);
    float l3 = (v[12] + v[13]) + (v[14] + v[15]);
    return (l0 + l1) + (l2 + l3);
}

static void host_fwht16(float v[16]) {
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

struct HostQuant46 {
    uint8_t q8[8];
    uint8_t sc_u8;
    bool sel4;
    float sse;
    float dq[16];
};

static HostQuant46 host_quant46_block(const float src[16], float global_scale_46) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(src[i]));
    float inv_g6 = (global_scale_46 > 0.0f) ? (1.0f / (6.0f * global_scale_46)) : 0.0f;
    float raw_s6 = amax * inv_g6;
    float raw_s4 = raw_s6 * 1.5f;

    uint8_t sc6_u8 = sw_float_to_ue4m3(raw_s6);
    uint8_t sc4_u8 = sw_float_to_ue4m3(raw_s4);
    float sc6 = sw_ue4m3_to_float(sc6_u8) * global_scale_46;
    float sc4 = sw_ue4m3_to_float(sc4_u8) * global_scale_46;
    float inv_sc6 = (sc6 > 0.0f) ? (1.0f / sc6) : 0.0f;
    float inv_sc4 = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;

    uint8_t q6[8], q4[8];
    float dq6[16], dq4[16];
    float e6[16], e4[16];
    for (int i = 0; i < 8; ++i) {
        uint8_t lo6 = sw_float_to_e2m1_nibble(src[2 * i] * inv_sc6);
        uint8_t hi6 = sw_float_to_e2m1_nibble(src[2 * i + 1] * inv_sc6);
        q6[i] = (uint8_t)(lo6 | (hi6 << 4));
        dq6[2 * i] = sw_e2m1_nibble_to_float(lo6) * sc6;
        dq6[2 * i + 1] = sw_e2m1_nibble_to_float(hi6) * sc6;
        float d6a = dq6[2 * i] - src[2 * i];
        float d6b = dq6[2 * i + 1] - src[2 * i + 1];
        e6[2 * i] = d6a * d6a;
        e6[2 * i + 1] = d6b * d6b;

        uint8_t lo4 = sw_float_to_e2m1_nibble(src[2 * i] * inv_sc4);
        uint8_t hi4 = sw_float_to_e2m1_nibble(src[2 * i + 1] * inv_sc4);
        q4[i] = (uint8_t)(lo4 | (hi4 << 4));
        dq4[2 * i] = sw_e2m1_nibble_to_float(lo4) * sc4;
        dq4[2 * i + 1] = sw_e2m1_nibble_to_float(hi4) * sc4;
        float d4a = dq4[2 * i] - src[2 * i];
        float d4b = dq4[2 * i + 1] - src[2 * i + 1];
        e4[2 * i] = d4a * d4a;
        e4[2 * i + 1] = d4b * d4b;
    }
    float sse6 = host_tree_sum16(e6);
    float sse4 = host_tree_sum16(e4);
    HostQuant46 out{};
    out.sel4 = (sse4 < sse6);
    out.sc_u8 = out.sel4 ? sc4_u8 : sc6_u8;
    out.sse = out.sel4 ? sse4 : sse6;
    memcpy(out.q8, out.sel4 ? q4 : q6, 8);
    memcpy(out.dq, out.sel4 ? dq4 : dq6, sizeof(out.dq));
    return out;
}

static void host_joint1b_46_block(const float x[16],
                                  float gs_raw_46,
                                  float gs_mc_46,
                                  uint8_t out_q8[8],
                                  uint8_t& out_sc,
                                  uint16_t& out_mu_h,
                                  bool& out_bypass,
                                  bool& out_sel4,
                                  float out_dq[16]) {
    HostQuant46 r_raw = host_quant46_block(x, gs_raw_46);
    float mu_raw = host_tree_sum16(x) * 0.0625f;
    uint16_t mu_h = sw_float_to_fp16(mu_raw);
    float mu_f = sw_fp16_to_float(mu_h);

    float h[16];
    for (int i = 0; i < 16; ++i) h[i] = x[i] - mu_f;
    host_fwht16(h);
    float dc_err = h[0] * h[0];
    h[0] = 0.0f;

    HostQuant46 r_mc = host_quant46_block(h, gs_mc_46);
    float L0 = r_raw.sse;
    float L1 = r_mc.sse + dc_err;
    bool bypass = (L0 <= L1);
    out_bypass = bypass;
    if (bypass) {
        memcpy(out_q8, r_raw.q8, 8);
        out_sc = r_raw.sc_u8;
        out_mu_h = 0u;
        out_sel4 = r_raw.sel4;
        memcpy(out_dq, r_raw.dq, sizeof(r_raw.dq));
    } else {
        memcpy(out_q8, r_mc.q8, 8);
        out_sc = r_mc.sc_u8;
        out_mu_h = mu_h;
        out_sel4 = r_mc.sel4;
        float dq_h[16];
        memcpy(dq_h, r_mc.dq, sizeof(dq_h));
        host_fwht16(dq_h);
        for (int i = 0; i < 16; ++i) out_dq[i] = dq_h[i] + mu_f;
    }
}

static void host_crest_46_block(const float x[16],
                                float gs_raw_46,
                                float gs_mc_46,
                                uint8_t out_q8[8],
                                uint8_t& out_sc,
                                uint16_t& out_mu_h,
                                bool& out_bypass,
                                bool& out_sel4,
                                float out_dq[16]) {
    float mu_raw = host_tree_sum16(x) * 0.0625f;
    float c[16], c2[16];
    float c_amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        c[i] = x[i] - mu_raw;
        c_amax = std::max(c_amax, std::fabs(c[i]));
        c2[i] = c[i] * c[i];
    }
    float c_ss = host_tree_sum16(c2);
    bool bypass = ((2.0f * c_amax) * c_amax > c_ss) && ((48.0f * mu_raw) * mu_raw < c_ss);
    out_bypass = bypass;
    if (bypass) {
        HostQuant46 r = host_quant46_block(x, gs_raw_46);
        memcpy(out_q8, r.q8, 8);
        out_sc = r.sc_u8;
        out_mu_h = 0u;
        out_sel4 = r.sel4;
        memcpy(out_dq, r.dq, sizeof(r.dq));
    } else {
        uint16_t mu_h = sw_float_to_fp16(mu_raw);
        float mu_f = sw_fp16_to_float(mu_h);
        float h[16];
        for (int i = 0; i < 16; ++i) h[i] = x[i] - mu_f;
        host_fwht16(h);
        h[0] = 0.0f;
        HostQuant46 r = host_quant46_block(h, gs_mc_46);
        memcpy(out_q8, r.q8, 8);
        out_sc = r.sc_u8;
        out_mu_h = mu_h;
        out_sel4 = r.sel4;
        float dq_h[16];
        memcpy(dq_h, r.dq, sizeof(dq_h));
        host_fwht16(dq_h);
        for (int i = 0; i < 16; ++i) out_dq[i] = dq_h[i] + mu_f;
    }
}

// ============================================================================
// 8 Activation Regimes + Walsh Equal-Multiset Permutation Trap
// ============================================================================
static const char* REGIME_NAMES[8] = {
    "gaussian_zero_mean",
    "laplace_heavy_tail",
    "student_t3_outliers",
    "realistic_llm_dc_shifted",
    "bimodal_dc_cliff",
    "attention_sink_1sparse",
    "mixed_transformer_layer_50_50",
    "moe_router_narrow_margin"
};

static const float WALSH_CANONICAL_A[16] = {
    5.0f, 5.0f, 5.0f, 5.0f,
    -5.0f, -5.0f, -5.0f, -5.0f,
    1.1f, 1.1f, 1.1f, 1.1f,
    -1.1f, -1.1f, -1.1f, -1.1f
};
static const int WALSH_PERM[16] = {
    0, 8, 4, 12, 1, 5, 9, 13, 2, 14, 6, 10, 15, 3, 11, 7
};

static void generate_block_for_regime(int regime, SplitMix64& rng, float out[16]) {
    if (regime == 0) {
        for (int i = 0; i < 16; ++i) out[i] = (float)rng.normal();
    } else if (regime == 1) {
        const double b_scale = 0.70710678118654752440;
        for (int i = 0; i < 16; ++i) {
            double u = rng.uniform01() - 0.5;
            double sgn = (u < 0.0) ? -1.0 : 1.0;
            out[i] = (float)(-b_scale * sgn * std::log(1.0 - 2.0 * std::fabs(u)));
        }
    } else if (regime == 2) {
        for (int i = 0; i < 16; ++i) {
            double z = rng.normal();
            double g1 = rng.normal(), g2 = rng.normal(), g3 = rng.normal();
            double chi2 = g1 * g1 + g2 * g2 + g3 * g3;
            double t = z / std::sqrt(std::max(chi2 / 3.0, 1e-12));
            out[i] = (float)std::max(-60.0, std::min(60.0, t));
        }
    } else if (regime == 3) {
        double mu = 2.0 * rng.normal();
        for (int i = 0; i < 16; ++i) {
            double v = mu + 0.7 * rng.normal();
            if (rng.uniform01() < 0.02) {
                double sgn = (rng.uniform01() < 0.5) ? -1.0 : 1.0;
                v += sgn * (4.5 + rng.exp_dist(1.5));
            }
            out[i] = (float)v;
        }
    } else if (regime == 4) {
        double mu = (rng.uniform01() < 0.5) ? 4.0 : -4.0;
        for (int i = 0; i < 16; ++i) {
            double b = (rng.uniform01() < 0.5) ? 0.5 : -0.5;
            out[i] = (float)(mu + b + 0.35 * rng.normal());
        }
    } else if (regime == 5) {
        int spike_idx = (int)(rng.next_u64() & 15ULL);
        double spike_sgn = (rng.uniform01() < 0.5) ? -1.0 : 1.0;
        double spike_mag = 6.0 + rng.exp_dist(2.0);
        for (int i = 0; i < 16; ++i) out[i] = (float)(0.15 * rng.normal());
        out[spike_idx] = (float)(spike_sgn * spike_mag);
    } else if (regime == 6) {
        if (rng.uniform01() < 0.5) generate_block_for_regime(4, rng, out);
        else generate_block_for_regime(5, rng, out);
    } else {
        double mu = 1.2 * rng.normal();
        for (int i = 0; i < 16; ++i) {
            double z = rng.normal();
            double chi2 = 0.0;
            for (int k = 0; k < 4; ++k) {
                double g = rng.normal();
                chi2 += g * g;
            }
            double t4 = z / std::sqrt(std::max(chi2 / 4.0, 1e-12));
            t4 = std::max(-40.0, std::min(40.0, t4));
            out[i] = (float)(mu + 0.55 * t4);
        }
    }
}

static inline int grid_for_blocks(int n_blocks, int block_threads) {
    int total_threads = n_blocks * 4;
    total_threads = ((total_threads + 31) / 32) * 32;
    return (total_threads + block_threads - 1) / block_threads;
}

static void write_phase(const std::string& path, const std::string& tag) {
    if (path.empty()) return;
    std::ofstream pf(path);
    pf << tag << "\n";
    pf.flush();
}

static std::string f32_hex(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, 4);
    char buf[16];
    snprintf(buf, sizeof(buf), "%08x", u);
    return std::string(buf);
}

static void compute_domain_amaxes(const std::vector<float>& X,
                                  int n_blocks,
                                  float& amax_raw_out,
                                  float& amax_mc_out,
                                  float& amax_crest_out) {
    float am_raw = 0.0f, am_mc = 0.0f, am_cr = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = X.data() + (size_t)b * 16;
        float b_raw = 0.0f;
        for (int i = 0; i < 16; ++i) b_raw = std::max(b_raw, std::fabs(xb[i]));
        am_raw = std::max(am_raw, b_raw);

        float mu_raw = host_tree_sum16(xb) * 0.0625f;
        float c[16], c2[16];
        float c_amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            c[i] = xb[i] - mu_raw;
            c_amax = std::max(c_amax, std::fabs(c[i]));
            c2[i] = c[i] * c[i];
        }
        float c_ss = host_tree_sum16(c2);
        bool crest_byp = ((2.0f * c_amax) * c_amax > c_ss) && ((48.0f * mu_raw) * mu_raw < c_ss);

        uint16_t mu_h = sw_float_to_fp16(mu_raw);
        float mu_f = sw_fp16_to_float(mu_h);
        float h[16];
        for (int i = 0; i < 16; ++i) h[i] = xb[i] - mu_f;
        host_fwht16(h);
        h[0] = 0.0f;
        float b_mc = 0.0f;
        for (int i = 0; i < 16; ++i) b_mc = std::max(b_mc, std::fabs(h[i]));
        am_mc = std::max(am_mc, b_mc);
        am_cr = std::max(am_cr, crest_byp ? b_raw : b_mc);
    }
    amax_raw_out = am_raw;
    amax_mc_out = am_mc;
    amax_crest_out = am_cr;
}

// ============================================================================
// Verification Mode: Codec Parity + 5-Kernel Bit-Exact Parity + Exported Witness
// ============================================================================
static int run_verify_mode(const std::string& out_path, const cudaDeviceProp& prop) {
    // 1. Hardware codec parity (FP4 E2M1, FP8 UE4M3, FP16 binary16)
    const int n_pairs = 65536;
    const int n_f8 = 65536;
    const int n_f16 = 65536;
    SplitMix64 rng(0x5a120a33ULL);
    std::vector<float> h_f4(2 * n_pairs), h_f8(n_f8), h_f16(n_f16);
    const float edge_f4[16] = {0.0f, -0.0f, 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f,
                               5.0f, 6.0f, 10.0f, -0.25f, -0.75f, -2.5f, -5.0f, -10.0f};
    for (int i = 0; i < 2 * n_pairs; ++i) {
        h_f4[i] = (i < 16) ? edge_f4[i] : (float)(rng.normal() * 3.0);
    }
    for (int i = 0; i < n_f8; ++i) {
        h_f8[i] = (i == 0) ? 0.0f : (i == 1 ? 448.0f : (float)(std::exp(rng.uniform01() * 14.0 - 8.0)));
    }
    for (int i = 0; i < n_f16; ++i) {
        if (i == 0) h_f16[i] = 0.0f;
        else if (i == 1) h_f16[i] = -0.0f;
        else if (i == 2) h_f16[i] = 65504.0f;
        else if (i == 3) h_f16[i] = -100000.0f;
        else if (i == 4) h_f16[i] = 1.0e-6f;
        else h_f16[i] = (float)(rng.normal() * 50.0);
    }

    float *d_f4 = nullptr, *d_f8 = nullptr, *d_f16 = nullptr;
    int *d_m4 = nullptr, *d_m8 = nullptr, *d_m16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f4, h_f4.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f8, h_f8.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_f16, h_f16.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_m4, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_m8, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_m16, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_m4, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_m8, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_m16, 0, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_f4, h_f4.data(), h_f4.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f8, h_f8.data(), h_f8.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_f16, h_f16.data(), h_f16.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_verify_codecs<<<(n_pairs + 255) / 256, 256>>>(d_f4, n_pairs, d_f8, n_f8, d_f16, n_f16, d_m4, d_m8, d_m16);
    CUDA_CHECK(cudaDeviceSynchronize());
    int fp4_mism = 0, fp8_mism = 0, fp16_mism = 0;
    CUDA_CHECK(cudaMemcpy(&fp4_mism, d_m4, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&fp8_mism, d_m8, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&fp16_mism, d_m16, sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_f4); cudaFree(d_f8); cudaFree(d_f16);
    cudaFree(d_m4); cudaFree(d_m8); cudaFree(d_m16);

    // 2. End-to-end GPU vs CPU parity across 2048 blocks (edge blocks + Walsh trap + all 8 regimes)
    const int n_blocks = 2048;
    const int n_elems = n_blocks * 16;
    const int n_bbytes = (n_blocks + 7) / 8;
    std::vector<float> h_X(n_elems, 0.0f);

    // Block 0: exact E2M1 ties
    const float edge0[16] = {
        0.0f, -0.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.25f, -1.25f,
        1.75f, -1.75f, 2.5f, -2.5f, 3.5f, -3.5f, 5.0f, -6.0f
    };
    memcpy(&h_X[0 * 16], edge0, sizeof(edge0));
    // Block 1: all zeros (already 0)
    // Block 2: pure constant DC
    for (int i = 0; i < 16; ++i) h_X[2 * 16 + i] = 7.5f;
    // Block 3: 1-sparse attention sink spike
    h_X[3 * 16 + 3] = 24.0f;
    // Block 4: Walsh canonical A
    memcpy(&h_X[4 * 16], WALSH_CANONICAL_A, sizeof(WALSH_CANONICAL_A));
    // Block 5: Walsh canonical B (exact permutation of A)
    for (int i = 0; i < 16; ++i) h_X[5 * 16 + i] = WALSH_CANONICAL_A[WALSH_PERM[i]];
    // Block 6: subnormal E4M3 scale block
    for (int i = 0; i < 16; ++i) h_X[6 * 16 + i] = (float)(i - 8) * 1.0e-4f;
    // Block 7: DC-dominated spike
    for (int i = 0; i < 16; ++i) h_X[7 * 16 + i] = 12.0f + ((i == 0) ? 1.5f : 0.0f);
    // Blocks 8..2047: interleaved across all 8 activation regimes
    SplitMix64 vrng(0x20261214003ULL);
    for (int b = 8; b < n_blocks; ++b) {
        generate_block_for_regime((b - 8) % 8, vrng, &h_X[b * 16]);
    }

    float am_raw = 0.f, am_mc = 0.f, am_cr = 0.f;
    compute_domain_amaxes(h_X, n_blocks, am_raw, am_mc, am_cr);
    float gs_plain = am_raw / (6.0f * 448.0f);
    float gs_mc = am_mc / (6.0f * 448.0f);
    float gs_46_raw = am_raw / (6.0f * 256.0f);
    float gs_46_mc = am_mc / (6.0f * 256.0f);

    float *d_X = nullptr, *d_OUT = nullptr;
    uint8_t *d_Q = nullptr, *d_S = nullptr, *d_B = nullptr, *d_S4 = nullptr;
    uint16_t *d_MU = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_OUT, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_blocks * 8));
    CUDA_CHECK(cudaMalloc(&d_S, (size_t)n_blocks));
    CUDA_CHECK(cudaMalloc(&d_MU, (size_t)n_blocks * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_S4, (size_t)n_bbytes));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));

    int qgrid = grid_for_blocks(n_blocks, 256);

    std::vector<uint8_t> h_Q((size_t)n_blocks * 8), h_S(n_blocks), h_B(n_bbytes), h_S4(n_bbytes);
    std::vector<uint16_t> h_MU(n_blocks);
    std::vector<float> h_OUT(n_elems);

    // Check k_plain_nvfp4
    k_plain_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs_plain, n_blocks);
    k_dequant_plain<<<qgrid, 256>>>(d_Q, d_S, d_OUT, gs_plain, n_blocks);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_Q.data(), d_Q, h_Q.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S.data(), d_S, h_S.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_OUT.data(), d_OUT, h_OUT.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int plain_mism = 0;
    double plain_max_err = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = &h_X[b * 16];
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(xb[i]));
        float inv_g6 = (gs_plain > 0.0f) ? (1.0f / (6.0f * gs_plain)) : 0.0f;
        uint8_t sc_u8 = sw_float_to_ue4m3(amax * inv_g6);
        float sc_val = sw_ue4m3_to_float(sc_u8) * gs_plain;
        float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;
        if (h_S[b] != sc_u8) plain_mism++;
        for (int i = 0; i < 8; ++i) {
            uint8_t lo = sw_float_to_e2m1_nibble(xb[2 * i] * inv_sc);
            uint8_t hi = sw_float_to_e2m1_nibble(xb[2 * i + 1] * inv_sc);
            float g0 = sw_e2m1_nibble_to_float(h_Q[b * 8 + i] & 0xFu);
            float g1 = sw_e2m1_nibble_to_float((h_Q[b * 8 + i] >> 4) & 0xFu);
            float r0 = sw_e2m1_nibble_to_float(lo);
            float r1 = sw_e2m1_nibble_to_float(hi);
            if (g0 != r0 || g1 != r1) plain_mism++;
            plain_max_err = std::max(plain_max_err, std::fabs((double)h_OUT[b * 16 + 2 * i] - (double)(r0 * sc_val)));
            plain_max_err = std::max(plain_max_err, std::fabs((double)h_OUT[b * 16 + 2 * i + 1] - (double)(r1 * sc_val)));
        }
    }

    // Check k_mcfwht16_nvfp4
    k_mcfwht16_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, gs_mc, n_blocks);
    k_dequant_mcfwht16<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_OUT, gs_mc, n_blocks);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_Q.data(), d_Q, h_Q.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S.data(), d_S, h_S.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_MU.data(), d_MU, h_MU.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_OUT.data(), d_OUT, h_OUT.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int mc_mism = 0;
    double mc_max_err = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = &h_X[b * 16];
        float mu_raw = host_tree_sum16(xb) * 0.0625f;
        uint16_t mu_h = sw_float_to_fp16(mu_raw);
        float mu_f = sw_fp16_to_float(mu_h);
        float h[16];
        for (int i = 0; i < 16; ++i) h[i] = xb[i] - mu_f;
        host_fwht16(h);
        h[0] = 0.0f;
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(h[i]));
        float inv_g6 = (gs_mc > 0.0f) ? (1.0f / (6.0f * gs_mc)) : 0.0f;
        uint8_t sc_u8 = sw_float_to_ue4m3(amax * inv_g6);
        float sc_val = sw_ue4m3_to_float(sc_u8) * gs_mc;
        float inv_sc = (sc_val > 0.0f) ? (1.0f / sc_val) : 0.0f;
        if (h_S[b] != sc_u8 || h_MU[b] != mu_h) mc_mism++;
        float dq_h[16];
        for (int i = 0; i < 8; ++i) {
            uint8_t lo = sw_float_to_e2m1_nibble(h[2 * i] * inv_sc);
            uint8_t hi = sw_float_to_e2m1_nibble(h[2 * i + 1] * inv_sc);
            float g0 = sw_e2m1_nibble_to_float(h_Q[b * 8 + i] & 0xFu);
            float g1 = sw_e2m1_nibble_to_float((h_Q[b * 8 + i] >> 4) & 0xFu);
            float r0 = sw_e2m1_nibble_to_float(lo);
            float r1 = sw_e2m1_nibble_to_float(hi);
            if (g0 != r0 || g1 != r1) mc_mism++;
            dq_h[2 * i] = r0 * sc_val;
            dq_h[2 * i + 1] = r1 * sc_val;
        }
        host_fwht16(dq_h);
        for (int i = 0; i < 16; ++i) {
            mc_max_err = std::max(mc_max_err, std::fabs((double)h_OUT[b * 16 + i] - (double)(dq_h[i] + mu_f)));
        }
    }

    // Check k_fouroversix_nvfp4
    k_fouroversix_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_S4, gs_46_raw, n_blocks);
    k_dequant_plain<<<qgrid, 256>>>(d_Q, d_S, d_OUT, gs_46_raw, n_blocks);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_Q.data(), d_Q, h_Q.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S.data(), d_S, h_S.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S4.data(), d_S4, h_S4.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_OUT.data(), d_OUT, h_OUT.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int f46_mism = 0;
    double f46_max_err = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        HostQuant46 ref = host_quant46_block(&h_X[b * 16], gs_46_raw);
        bool g_s4 = ((h_S4[b >> 3] >> (b & 7)) & 1u) != 0u;
        if (h_S[b] != ref.sc_u8 || g_s4 != ref.sel4) f46_mism++;
        for (int i = 0; i < 8; ++i) {
            float g0 = sw_e2m1_nibble_to_float(h_Q[b * 8 + i] & 0xFu);
            float g1 = sw_e2m1_nibble_to_float((h_Q[b * 8 + i] >> 4) & 0xFu);
            float r0 = sw_e2m1_nibble_to_float(ref.q8[i] & 0xFu);
            float r1 = sw_e2m1_nibble_to_float((ref.q8[i] >> 4) & 0xFu);
            if (g0 != r0 || g1 != r1) f46_mism++;
        }
        for (int i = 0; i < 16; ++i) {
            f46_max_err = std::max(f46_max_err, std::fabs((double)h_OUT[b * 16 + i] - (double)ref.dq[i]));
        }
    }

    // Check k_adaptive_crest_mcfwht_46
    k_adaptive_crest_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, d_S4, gs_46_raw, gs_46_mc, n_blocks);
    k_joint1b_mcfwht_46_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_B, d_OUT, gs_46_raw, gs_46_mc, n_blocks);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_Q.data(), d_Q, h_Q.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S.data(), d_S, h_S.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_MU.data(), d_MU, h_MU.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_B.data(), d_B, h_B.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S4.data(), d_S4, h_S4.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_OUT.data(), d_OUT, h_OUT.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int cr46_mism = 0;
    double cr46_max_err = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t rq[8], rs = 0;
        uint16_t rmu = 0;
        bool rbyp = false, rs4 = false;
        float rdq[16];
        host_crest_46_block(&h_X[b * 16], gs_46_raw, gs_46_mc, rq, rs, rmu, rbyp, rs4, rdq);
        bool gbyp = ((h_B[b >> 3] >> (b & 7)) & 1u) != 0u;
        bool gs4 = ((h_S4[b >> 3] >> (b & 7)) & 1u) != 0u;
        if (h_S[b] != rs || gbyp != rbyp || gs4 != rs4 || h_MU[b] != rmu) cr46_mism++;
        for (int i = 0; i < 8; ++i) {
            float g0 = sw_e2m1_nibble_to_float(h_Q[b * 8 + i] & 0xFu);
            float g1 = sw_e2m1_nibble_to_float((h_Q[b * 8 + i] >> 4) & 0xFu);
            float r0 = sw_e2m1_nibble_to_float(rq[i] & 0xFu);
            float r1 = sw_e2m1_nibble_to_float((rq[i] >> 4) & 0xFu);
            if (g0 != r0 || g1 != r1) cr46_mism++;
        }
        for (int i = 0; i < 16; ++i) {
            cr46_max_err = std::max(cr46_max_err, std::fabs((double)h_OUT[b * 16 + i] - (double)rdq[i]));
        }
    }

    // Check k_joint1b_mcfwht_46 (OURS)
    k_joint1b_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, d_S4, gs_46_raw, gs_46_mc, n_blocks);
    k_joint1b_mcfwht_46_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_B, d_OUT, gs_46_raw, gs_46_mc, n_blocks);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_Q.data(), d_Q, h_Q.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S.data(), d_S, h_S.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_MU.data(), d_MU, h_MU.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_B.data(), d_B, h_B.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_S4.data(), d_S4, h_S4.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_OUT.data(), d_OUT, h_OUT.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int j1b_byp_mism = 0, j1b_s4_mism = 0, j1b_sc_mism = 0, j1b_mu_mism = 0, j1b_q_mism = 0;
    double j1b_max_err = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t rq[8], rs = 0;
        uint16_t rmu = 0;
        bool rbyp = false, rs4 = false;
        float rdq[16];
        host_joint1b_46_block(&h_X[b * 16], gs_46_raw, gs_46_mc, rq, rs, rmu, rbyp, rs4, rdq);
        bool gbyp = ((h_B[b >> 3] >> (b & 7)) & 1u) != 0u;
        bool gs4 = ((h_S4[b >> 3] >> (b & 7)) & 1u) != 0u;
        if (gbyp != rbyp) j1b_byp_mism++;
        if (gs4 != rs4) j1b_s4_mism++;
        if (h_S[b] != rs) j1b_sc_mism++;
        if (h_MU[b] != rmu) j1b_mu_mism++;
        for (int i = 0; i < 8; ++i) {
            float g0 = sw_e2m1_nibble_to_float(h_Q[b * 8 + i] & 0xFu);
            float g1 = sw_e2m1_nibble_to_float((h_Q[b * 8 + i] >> 4) & 0xFu);
            float r0 = sw_e2m1_nibble_to_float(rq[i] & 0xFu);
            float r1 = sw_e2m1_nibble_to_float((rq[i] >> 4) & 0xFu);
            if (g0 != r0 || g1 != r1) j1b_q_mism++;
        }
        for (int i = 0; i < 16; ++i) {
            j1b_max_err = std::max(j1b_max_err, std::fabs((double)h_OUT[b * 16 + i] - (double)rdq[i]));
        }
    }

    // 3. Dedicated 2-block canonical Walsh equal-multiset permutation trap on GPU!
    std::vector<float> h_walsh(32);
    memcpy(&h_walsh[0], WALSH_CANONICAL_A, 16 * sizeof(float));
    for (int i = 0; i < 16; ++i) h_walsh[16 + i] = WALSH_CANONICAL_A[WALSH_PERM[i]];
    float w_am_raw = 0.f, w_am_mc = 0.f, w_am_cr = 0.f;
    compute_domain_amaxes(h_walsh, 2, w_am_raw, w_am_mc, w_am_cr);
    float w_gs_raw = w_am_raw / (6.0f * 256.0f);
    float w_gs_mc = w_am_mc / (6.0f * 256.0f);
    float w_gs_plain = w_am_raw / (6.0f * 448.0f);

    float *dw_X = nullptr, *dw_OUT = nullptr;
    uint8_t *dw_Q = nullptr, *dw_S = nullptr, *dw_B = nullptr, *dw_S4 = nullptr;
    uint16_t *dw_MU = nullptr;
    CUDA_CHECK(cudaMalloc(&dw_X, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dw_OUT, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dw_Q, 16));
    CUDA_CHECK(cudaMalloc(&dw_S, 2));
    CUDA_CHECK(cudaMalloc(&dw_MU, 2 * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&dw_B, 1));
    CUDA_CHECK(cudaMalloc(&dw_S4, 1));
    CUDA_CHECK(cudaMemcpy(dw_X, h_walsh.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));

    auto run_walsh_sse = [&](int mode, int& b0, int& b1, double& sse0, double& sse1) {
        std::vector<float> out(32);
        uint8_t bbyte = 0u;
        if (mode == 0) {
            k_plain_nvfp4<<<1, 32>>>(dw_X, dw_Q, dw_S, w_gs_plain, 2);
            k_dequant_plain<<<1, 32>>>(dw_Q, dw_S, dw_OUT, w_gs_plain, 2);
            b0 = 1; b1 = 1;
        } else if (mode == 1) {
            k_fouroversix_nvfp4<<<1, 32>>>(dw_X, dw_Q, dw_S, dw_S4, w_am_raw / (6.0f * 256.0f), 2);
            k_dequant_plain<<<1, 32>>>(dw_Q, dw_S, dw_OUT, w_am_raw / (6.0f * 256.0f), 2);
            b0 = 1; b1 = 1;
        } else if (mode == 2) {
            k_adaptive_crest_mcfwht_46<<<1, 32>>>(dw_X, dw_Q, dw_S, dw_MU, dw_B, dw_S4, w_gs_raw, w_gs_mc, 2);
            k_joint1b_mcfwht_46_dequant<<<1, 32>>>(dw_Q, dw_S, dw_MU, dw_B, dw_OUT, w_gs_raw, w_gs_mc, 2);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&bbyte, dw_B, 1, cudaMemcpyDeviceToHost));
            b0 = (bbyte >> 0) & 1; b1 = (bbyte >> 1) & 1;
        } else {
            k_joint1b_mcfwht_46<<<1, 32>>>(dw_X, dw_Q, dw_S, dw_MU, dw_B, dw_S4, w_gs_raw, w_gs_mc, 2);
            k_joint1b_mcfwht_46_dequant<<<1, 32>>>(dw_Q, dw_S, dw_MU, dw_B, dw_OUT, w_gs_raw, w_gs_mc, 2);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(&bbyte, dw_B, 1, cudaMemcpyDeviceToHost));
            b0 = (bbyte >> 0) & 1; b1 = (bbyte >> 1) & 1;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(out.data(), dw_OUT, 32 * sizeof(float), cudaMemcpyDeviceToHost));
        sse0 = 0.0; sse1 = 0.0;
        for (int i = 0; i < 16; ++i) {
            double d0 = (double)out[i] - (double)h_walsh[i];
            double d1 = (double)out[16 + i] - (double)h_walsh[16 + i];
            sse0 += d0 * d0;
            sse1 += d1 * d1;
        }
    };
    int wb_p0, wb_p1, wb_f0, wb_f1, wb_c0, wb_c1, wb_j0, wb_j1;
    double ws_p0, ws_p1, ws_f0, ws_f1, ws_c0, ws_c1, ws_j0, ws_j1;
    run_walsh_sse(0, wb_p0, wb_p1, ws_p0, ws_p1);
    run_walsh_sse(1, wb_f0, wb_f1, ws_f0, ws_f1);
    run_walsh_sse(2, wb_c0, wb_c1, ws_c0, ws_c1);
    run_walsh_sse(3, wb_j0, wb_j1, ws_j0, ws_j1);

    bool walsh_ok = (wb_c0 == wb_c1) && (wb_j0 != wb_j1) && ((ws_j0 + ws_j1) < (ws_c0 + ws_c1) * 0.25);

    // Export first 32 blocks of k_joint1b_mcfwht_46 GPU outputs as offline pure-Python witness
    const int n_wit = 32;
    bool all_ok = (fp4_mism == 0) && (fp8_mism == 0) && (fp16_mism == 0) &&
                  (plain_mism == 0) && (plain_max_err == 0.0) &&
                  (mc_mism == 0) && (mc_max_err == 0.0) &&
                  (f46_mism == 0) && (f46_max_err == 0.0) &&
                  (cr46_mism == 0) && (cr46_max_err == 0.0) &&
                  (j1b_byp_mism == 0) && (j1b_s4_mism == 0) &&
                  (j1b_sc_mism == 0) && (j1b_mu_mism == 0) &&
                  (j1b_q_mism == 0) && (j1b_max_err == 0.0) && walsh_ok;

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(8);
    oss << "{\n";
    oss << "  \"device_name\": \"" << prop.name << "\",\n";
    oss << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
    oss << "  \"fp4_codec_pairs_checked\": " << n_pairs << ",\n";
    oss << "  \"fp4_codec_mismatches\": " << fp4_mism << ",\n";
    oss << "  \"fp8_codec_values_checked\": " << n_f8 << ",\n";
    oss << "  \"fp8_codec_mismatches\": " << fp8_mism << ",\n";
    oss << "  \"fp16_codec_values_checked\": " << n_f16 << ",\n";
    oss << "  \"fp16_codec_mismatches\": " << fp16_mism << ",\n";
    oss << "  \"blocks_checked\": " << n_blocks << ",\n";
    oss << "  \"plain_mismatches\": " << plain_mism << ",\n";
    oss << "  \"plain_max_dequant_abs_err\": " << plain_max_err << ",\n";
    oss << "  \"mcfwht16_mismatches\": " << mc_mism << ",\n";
    oss << "  \"mcfwht16_max_dequant_abs_err\": " << mc_max_err << ",\n";
    oss << "  \"fouroversix_mismatches\": " << f46_mism << ",\n";
    oss << "  \"fouroversix_max_dequant_abs_err\": " << f46_max_err << ",\n";
    oss << "  \"crest_46_mismatches\": " << cr46_mism << ",\n";
    oss << "  \"crest_46_max_dequant_abs_err\": " << cr46_max_err << ",\n";
    oss << "  \"joint1b_46_bypass_mismatches\": " << j1b_byp_mism << ",\n";
    oss << "  \"joint1b_46_select4_mismatches\": " << j1b_s4_mism << ",\n";
    oss << "  \"joint1b_46_scale_mismatches\": " << j1b_sc_mism << ",\n";
    oss << "  \"joint1b_46_mu_fp16_mismatches\": " << j1b_mu_mism << ",\n";
    oss << "  \"joint1b_46_q_value_mismatches\": " << j1b_q_mism << ",\n";
    oss << "  \"joint1b_46_max_dequant_abs_err\": " << j1b_max_err << ",\n";
    oss << "  \"walsh_equal_multiset_trap\": {\n";
    oss << "    \"plain_total_sse\": " << (ws_p0 + ws_p1) << ",\n";
    oss << "    \"fouroversix_total_sse\": " << (ws_f0 + ws_f1) << ",\n";
    oss << "    \"crest_46_bypass_pair\": [" << wb_c0 << ", " << wb_c1 << "],\n";
    oss << "    \"crest_46_total_sse\": " << (ws_c0 + ws_c1) << ",\n";
    oss << "    \"joint1b_46_bypass_pair\": [" << wb_j0 << ", " << wb_j1 << "],\n";
    oss << "    \"joint1b_46_total_sse\": " << (ws_j0 + ws_j1) << ",\n";
    oss << "    \"sse_reduction_vs_crest_x\": " << ((ws_c0 + ws_c1) / std::max(ws_j0 + ws_j1, 1e-12)) << ",\n";
    oss << "    \"verified\": " << (walsh_ok ? "true" : "false") << "\n";
    oss << "  },\n";
    oss << "  \"gpu_witness_batch\": {\n";
    oss << "    \"n_blocks\": " << n_wit << ",\n";
    oss << "    \"global_scale_raw_46_hex\": \"" << f32_hex(gs_46_raw) << "\",\n";
    oss << "    \"global_scale_mc_46_hex\": \"" << f32_hex(gs_46_mc) << "\",\n";
    oss << "    \"input_hex\": [";
    for (int i = 0; i < n_wit * 16; ++i) oss << (i ? "," : "") << "\"" << f32_hex(h_X[i]) << "\"";
    oss << "],\n    \"gpu_scales\": [";
    for (int b = 0; b < n_wit; ++b) oss << (b ? "," : "") << (unsigned)h_S[b];
    oss << "],\n    \"gpu_mu_fp16\": [";
    for (int b = 0; b < n_wit; ++b) oss << (b ? "," : "") << (unsigned)h_MU[b];
    oss << "],\n    \"gpu_bypass\": [";
    for (int b = 0; b < n_wit; ++b) oss << (b ? "," : "") << (((h_B[b >> 3] >> (b & 7)) & 1u) ? 1 : 0);
    oss << "],\n    \"gpu_select4\": [";
    for (int b = 0; b < n_wit; ++b) oss << (b ? "," : "") << (((h_S4[b >> 3] >> (b & 7)) & 1u) ? 1 : 0);
    oss << "],\n    \"gpu_q_bytes\": [";
    for (int i = 0; i < n_wit * 8; ++i) oss << (i ? "," : "") << (unsigned)h_Q[i];
    oss << "],\n    \"gpu_dq_hex\": [";
    for (int i = 0; i < n_wit * 16; ++i) oss << (i ? "," : "") << "\"" << f32_hex(h_OUT[i]) << "\"";
    oss << "]\n  },\n";
    oss << "  \"verify_pass\": " << (all_ok ? "true" : "false") << "\n";
    oss << "}\n";

    std::string js = oss.str();
    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << js;
    }
    std::cout << "{\"verify_pass\": " << (all_ok ? "true" : "false")
              << ", \"fp4_mism\": " << fp4_mism
              << ", \"fp8_mism\": " << fp8_mism
              << ", \"fp16_mism\": " << fp16_mism
              << ", \"f46_mism\": " << f46_mism
              << ", \"cr46_mism\": " << cr46_mism
              << ", \"j1b_mism\": " << (j1b_byp_mism + j1b_s4_mism + j1b_sc_mism + j1b_mu_mism + j1b_q_mism)
              << ", \"walsh_ratio_x\": " << ((ws_c0 + ws_c1) / std::max(ws_j0 + ws_j1, 1e-12))
              << "}\n";

    cudaFree(d_X); cudaFree(d_OUT); cudaFree(d_Q); cudaFree(d_S); cudaFree(d_MU); cudaFree(d_B); cudaFree(d_S4);
    cudaFree(dw_X); cudaFree(dw_OUT); cudaFree(dw_Q); cudaFree(dw_S); cudaFree(dw_MU); cudaFree(dw_B); cudaFree(dw_S4);
    return all_ok ? 0 : 2;
}

// ============================================================================
// Accuracy Mode: All 8 Regimes (65,536 blocks each) + Walsh Trap x All 5 Arms + Null
// ============================================================================
struct AccRow {
    std::string arm;
    double bpw;
    double bypass_rate;
    double select4_rate;
    double rec_rel_l2;
    double proj_rel_l2;
    int argmax_flips;
    double argmax_flip_rate;
};

static int run_accuracy_mode(const std::string& out_path,
                             const std::string& phase_file,
                             const cudaDeviceProp& prop) {
    const int n_blocks = 65536;
    const int n_elems = n_blocks * 16;   // 1,048,576
    const int n_vecs = 4096;
    const int vec_dim = 256;
    const int n_classes = 16;
    const int n_bbytes = n_blocks / 8;

    float *d_X = nullptr, *d_W = nullptr, *d_Xhat = nullptr;
    double *d_Yref = nullptr, *d_Yhat = nullptr;
    uint8_t *d_Q = nullptr, *d_S = nullptr, *d_B = nullptr, *d_S4 = nullptr, *d_Bnull = nullptr;
    uint16_t *d_MU = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)n_classes * vec_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Xhat, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Yref, (size_t)n_vecs * n_classes * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Yhat, (size_t)n_vecs * n_classes * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_blocks * 8));
    CUDA_CHECK(cudaMalloc(&d_S, (size_t)n_blocks));
    CUDA_CHECK(cudaMalloc(&d_MU, (size_t)n_blocks * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_S4, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_Bnull, (size_t)n_bbytes));

    std::vector<float> h_X(n_elems), h_Xhat(n_elems), h_W((size_t)n_classes * vec_dim);
    std::vector<double> h_Yref((size_t)n_vecs * n_classes), h_Yhat((size_t)n_vecs * n_classes);
    std::vector<uint8_t> h_B(n_bbytes), h_S4(n_bbytes), h_Bnull(n_bbytes);
    std::vector<int> ref_argmax(n_vecs);

    int qgrid = grid_for_blocks(n_blocks, 256);
    dim3 proj_blk(16, 16);
    dim3 proj_grd((n_classes + 15) / 16, (n_vecs + 15) / 16);

    auto count_bits = [&](const std::vector<uint8_t>& buf) -> double {
        int c = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if ((buf[b >> 3] >> (b & 7)) & 1u) c++;
        }
        return (double)c / (double)n_blocks;
    };

    auto eval_xhat = [&](const std::string& arm, double bpw, double byp_r, double s4_r,
                         double x_norm2, double y_norm2) -> AccRow {
        CUDA_CHECK(cudaMemcpy(h_Xhat.data(), d_Xhat, (size_t)n_elems * sizeof(float), cudaMemcpyDeviceToHost));
        k_linear_proj_fp64acc<<<proj_grd, proj_blk>>>(d_Xhat, d_W, d_Yhat, n_vecs, n_classes, vec_dim);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_Yhat.data(), d_Yhat, h_Yhat.size() * sizeof(double), cudaMemcpyDeviceToHost));

        double dx2 = 0.0;
        for (int i = 0; i < n_elems; ++i) {
            double d = (double)h_Xhat[i] - (double)h_X[i];
            dx2 += d * d;
        }
        double dy2 = 0.0;
        int flips = 0;
        for (int v = 0; v < n_vecs; ++v) {
            int best_c = 0;
            double best_z = h_Yhat[(size_t)v * n_classes];
            for (int c = 0; c < n_classes; ++c) {
                double yh = h_Yhat[(size_t)v * n_classes + c];
                double yr = h_Yref[(size_t)v * n_classes + c];
                double d = yh - yr;
                dy2 += d * d;
                if (yh > best_z) {
                    best_z = yh;
                    best_c = c;
                }
            }
            if (best_c != ref_argmax[v]) flips++;
        }
        AccRow r;
        r.arm = arm;
        r.bpw = bpw;
        r.bypass_rate = byp_r;
        r.select4_rate = s4_r;
        r.rec_rel_l2 = std::sqrt(dx2 / std::max(x_norm2, 1e-30));
        r.proj_rel_l2 = std::sqrt(dy2 / std::max(y_norm2, 1e-30));
        r.argmax_flips = flips;
        r.argmax_flip_rate = (double)flips / (double)n_vecs;
        return r;
    };

    write_phase(phase_file, "j1b_accuracy_eval");
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(8);
    oss << "{\n";
    oss << "  \"device_name\": \"" << prop.name << "\",\n";
    oss << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
    oss << "  \"config\": {\"blocks_per_regime\": " << n_blocks
        << ", \"elements_per_regime\": " << n_elems
        << ", \"vectors_per_regime\": " << n_vecs
        << ", \"vector_dim\": " << vec_dim
        << ", \"projection_classes\": " << n_classes << "},\n";
    oss << "  \"regimes\": {\n";

    // Run 8 standard regimes + 1 batched Walsh equal-multiset permutation regime
    const int n_total_reg = 9;
    for (int reg = 0; reg < n_total_reg; ++reg) {
        std::string reg_name = (reg < 8) ? std::string(REGIME_NAMES[reg]) : std::string("walsh_equal_multiset_trap");
        SplitMix64 rng(0x9E3779B97F4A7C15ULL ^ ((uint64_t)(reg + 1) * 0xBF58476D1CE4E5B9ULL));
        if (reg < 8) {
            for (int b = 0; b < n_blocks; ++b) {
                generate_block_for_regime(reg, rng, &h_X[(size_t)b * 16]);
            }
        } else {
            // 50% Walsh-structured, 50% equal-multiset coordinate-permuted (paired with random scale & sign)
            for (int b = 0; b < n_blocks; b += 2) {
                float sc = (float)(0.5 + 1.5 * rng.uniform01());
                float sgn = (rng.uniform01() < 0.5) ? 1.0f : -1.0f;
                for (int i = 0; i < 16; ++i) {
                    h_X[(size_t)b * 16 + i] = WALSH_CANONICAL_A[i] * sc * sgn;
                    h_X[(size_t)(b + 1) * 16 + i] = WALSH_CANONICAL_A[WALSH_PERM[i]] * sc * sgn;
                }
            }
        }

        // Held-out projection weights W
        SplitMix64 wrng(0xD1B54A32D192ED03ULL ^ ((uint64_t)(reg + 1) * 0x94D049BB133111EBULL));
        double inv_sqrt_d = 1.0 / std::sqrt((double)vec_dim);
        for (int c = 0; c < n_classes; ++c) {
            for (int j = 0; j < vec_dim; ++j) {
                h_W[(size_t)c * vec_dim + j] = (float)(wrng.normal() * inv_sqrt_d);
            }
        }
        if (reg == 7) {
            for (int c = 0; c < n_classes; c += 2) {
                for (int j = 0; j < vec_dim; ++j) {
                    double base = (double)h_W[(size_t)c * vec_dim + j];
                    double eps = wrng.normal() * inv_sqrt_d;
                    h_W[(size_t)(c + 1) * vec_dim + j] = (float)(0.985 * base + 0.172 * eps);
                }
            }
        }

        double x_norm2 = 0.0;
        for (int i = 0; i < n_elems; ++i) x_norm2 += (double)h_X[i] * (double)h_X[i];

        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(float), cudaMemcpyHostToDevice));
        k_linear_proj_fp64acc<<<proj_grd, proj_blk>>>(d_X, d_W, d_Yref, n_vecs, n_classes, vec_dim);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_Yref.data(), d_Yref, h_Yref.size() * sizeof(double), cudaMemcpyDeviceToHost));

        double y_norm2 = 0.0;
        for (int v = 0; v < n_vecs; ++v) {
            int best_c = 0;
            double best_z = h_Yref[(size_t)v * n_classes];
            for (int c = 0; c < n_classes; ++c) {
                double yr = h_Yref[(size_t)v * n_classes + c];
                y_norm2 += yr * yr;
                if (yr > best_z) {
                    best_z = yr;
                    best_c = c;
                }
            }
            ref_argmax[v] = best_c;
        }

        float am_raw = 0.f, am_mc = 0.f, am_cr = 0.f;
        compute_domain_amaxes(h_X, n_blocks, am_raw, am_mc, am_cr);
        float gs_plain = am_raw / (6.0f * 448.0f);
        float gs_46 = am_raw / (6.0f * 256.0f);
        float gs_mc = am_mc / (6.0f * 448.0f);
        float gs_mc_46 = am_mc / (6.0f * 256.0f);

        std::vector<AccRow> rows;

        // (a) k_plain_nvfp4
        k_plain_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs_plain, n_blocks);
        k_dequant_plain<<<qgrid, 256>>>(d_Q, d_S, d_Xhat, gs_plain, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());
        rows.push_back(eval_xhat("k_plain_nvfp4", 4.5000, 1.0, 0.0, x_norm2, y_norm2));

        // (b) k_fouroversix_nvfp4
        k_fouroversix_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_S4, gs_46, n_blocks);
        k_dequant_plain<<<qgrid, 256>>>(d_Q, d_S, d_Xhat, gs_46, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_S4.data(), d_S4, h_S4.size(), cudaMemcpyDeviceToHost));
        rows.push_back(eval_xhat("k_fouroversix_nvfp4", 4.5000, 1.0, count_bits(h_S4), x_norm2, y_norm2));

        // (c) k_mcfwht16_nvfp4
        k_mcfwht16_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, gs_mc, n_blocks);
        k_dequant_mcfwht16<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_Xhat, gs_mc, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());
        rows.push_back(eval_xhat("k_mcfwht16_nvfp4", 5.5000, 0.0, 0.0, x_norm2, y_norm2));

        // (d) k_adaptive_crest_mcfwht_46
        k_adaptive_crest_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, d_S4, gs_46, gs_mc_46, n_blocks);
        k_joint1b_mcfwht_46_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_B, d_Xhat, gs_46, gs_mc_46, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_B.data(), d_B, h_B.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_S4.data(), d_S4, h_S4.size(), cudaMemcpyDeviceToHost));
        rows.push_back(eval_xhat("k_adaptive_crest_mcfwht_46", 5.5625, count_bits(h_B), count_bits(h_S4), x_norm2, y_norm2));

        // (e) k_joint1b_mcfwht_46 (OURS)
        k_joint1b_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, d_S4, gs_46, gs_mc_46, n_blocks);
        k_joint1b_mcfwht_46_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_B, d_Xhat, gs_46, gs_mc_46, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_B.data(), d_B, h_B.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_S4.data(), d_S4, h_S4.size(), cudaMemcpyDeviceToHost));
        double j1b_byp = count_bits(h_B);
        double j1b_s4 = count_bits(h_S4);
        rows.push_back(eval_xhat("k_joint1b_mcfwht_46", 5.5625, j1b_byp, j1b_s4, x_norm2, y_norm2));

        // (f) 3-seed matched-rate random 1-bit null + 4/6 (matched to k_joint1b_mcfwht_46 bypass rate!)
        int match_cnt = (int)std::llround(j1b_byp * (double)n_blocks);
        double n_rec = 0.0, n_proj = 0.0, n_fr = 0.0;
        int n_flips = 0;
        std::vector<uint8_t> perm_byp(n_blocks);
        for (int ns = 0; ns < 3; ++ns) {
            SplitMix64 nrng(0x60BEE2BEE120FC15ULL ^ ((uint64_t)(reg * 17 + ns + 1) * 0xBF58476D1CE4E5B9ULL));
            std::fill(perm_byp.begin(), perm_byp.end(), (uint8_t)0u);
            for (int b = 0; b < match_cnt; ++b) perm_byp[b] = 1u;
            for (int b = n_blocks - 1; b > 0; --b) {
                int j = (int)(nrng.next_u64() % (uint64_t)(b + 1));
                std::swap(perm_byp[b], perm_byp[j]);
            }
            std::fill(h_Bnull.begin(), h_Bnull.end(), (uint8_t)0u);
            for (int b = 0; b < n_blocks; ++b) {
                if (perm_byp[b]) h_Bnull[b >> 3] |= (uint8_t)(1u << (b & 7));
            }
            CUDA_CHECK(cudaMemcpy(d_Bnull, h_Bnull.data(), h_Bnull.size(), cudaMemcpyHostToDevice));
            k_random_null_46<<<qgrid, 256>>>(d_X, d_Bnull, d_Q, d_S, d_MU, gs_46, gs_mc_46, n_blocks);
            k_joint1b_mcfwht_46_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_Bnull, d_Xhat, gs_46, gs_mc_46, n_blocks);
            CUDA_CHECK(cudaDeviceSynchronize());
            AccRow nm = eval_xhat("k_random_null_46", 5.5625, j1b_byp, 0.0, x_norm2, y_norm2);
            n_rec += nm.rec_rel_l2;
            n_proj += nm.proj_rel_l2;
            n_flips += nm.argmax_flips;
            n_fr += nm.argmax_flip_rate;
        }
        AccRow null_row{"k_random_null_46_3seed", 5.5625, j1b_byp, 0.0,
                        n_rec / 3.0, n_proj / 3.0, (n_flips + 1) / 3, n_fr / 3.0};
        rows.push_back(null_row);

        double e_plain = rows[0].rec_rel_l2;
        double e_46 = rows[1].rec_rel_l2;
        double e_mc = rows[2].rec_rel_l2;
        double e_cr46 = rows[3].rec_rel_l2;
        double e_j1b = rows[4].rec_rel_l2;
        double rho_joint = e_j1b / ((e_46 * e_mc) / std::max(e_plain, 1e-12));
        double gain_vs_46_x = e_46 / std::max(e_j1b, 1e-12);
        double delta_vs_46_pct = (e_j1b / std::max(e_46, 1e-12) - 1.0) * 100.0;
        bool j1b_wins_all = (e_j1b < e_plain) && (e_j1b < e_46) && (e_j1b < e_mc) &&
                            (e_j1b <= e_cr46 + 1e-12) && (e_j1b <= null_row.rec_rel_l2 + 1e-12);

        oss << "    \"" << reg_name << "\": {\n";
        oss << "      \"interaction_rho_joint\": " << rho_joint << ",\n";
        oss << "      \"joint1b_gain_vs_fouroversix_x\": " << gain_vs_46_x << ",\n";
        oss << "      \"joint1b_delta_vs_fouroversix_pct\": " << delta_vs_46_pct << ",\n";
        oss << "      \"joint1b_wins_all_arms\": " << (j1b_wins_all ? "true" : "false") << ",\n";
        oss << "      \"arms\": [\n";
        for (size_t ai = 0; ai < rows.size(); ++ai) {
            const auto& a = rows[ai];
            oss << "        {\"arm\": \"" << a.arm
                << "\", \"bpw\": " << std::setprecision(4) << a.bpw << std::setprecision(8)
                << ", \"bypass_rate\": " << a.bypass_rate
                << ", \"select4_rate\": " << a.select4_rate
                << ", \"rec_rel_l2\": " << a.rec_rel_l2
                << ", \"proj_rel_l2\": " << a.proj_rel_l2
                << ", \"argmax_flips\": " << a.argmax_flips
                << ", \"argmax_flip_rate\": " << a.argmax_flip_rate << "}";
            oss << (ai + 1 < rows.size() ? ",\n" : "\n");
        }
        oss << "      ]\n";
        oss << "    }" << (reg + 1 < n_total_reg ? ",\n" : "\n");
    }
    oss << "  }\n";
    oss << "}\n";

    std::string js = oss.str();
    if (!out_path.empty()) {
        std::ofstream f(out_path);
        f << js;
    }
    std::cout << "ACCURACY_REGIMES_DONE=" << n_total_reg << "\n";

    cudaFree(d_X); cudaFree(d_W); cudaFree(d_Xhat); cudaFree(d_Yref); cudaFree(d_Yhat);
    cudaFree(d_Q); cudaFree(d_S); cudaFree(d_MU); cudaFree(d_B); cudaFree(d_S4); cudaFree(d_Bnull);
    return 0;
}

// ============================================================================
// Sustained Throughput & 10 Hz NVML Microbenchmark (8192 x 4096)
// ============================================================================
struct BenchRow {
    std::string phase;
    std::string kernel;
    std::string regime;
    double bpw;
    int iters;
    double total_ms;
    double ms_per_call;
    double bytes_moved;
    double eff_gbps;
    double overhead_vs_plain_pct;
    double overhead_vs_46_pct;
};

static int run_bench_mode(const std::string& out_path,
                          const std::string& phase_file,
                          const cudaDeviceProp& prop) {
    const int M = 8192, K = 4096;
    const int n_elems = M * K;          // 33,554,432 floats = 134.217728 MB read
    const int n_blocks = n_elems / 16;  // 2,097,152 blocks
    const int n_bbytes = n_blocks / 8;  // 262,144 bytes (0.0625 bpw)

    std::vector<float> h_X_mixed(n_elems), h_X_llm(n_elems), h_X_sink(n_elems);
    SplitMix64 r1(4201ULL), r2(4202ULL), r3(4203ULL);
    for (int b = 0; b < n_blocks; ++b) {
        generate_block_for_regime(6, r1, &h_X_mixed[(size_t)b * 16]);
        generate_block_for_regime(3, r2, &h_X_llm[(size_t)b * 16]);
        generate_block_for_regime(5, r3, &h_X_sink[(size_t)b * 16]);
    }

    auto get_gs = [&](const std::vector<float>& X, float cap) {
        float am = 0.0f;
        for (float v : X) am = std::max(am, std::fabs(v));
        return std::max(1e-6f, am / (6.0f * cap));
    };
    float gs_m_448 = get_gs(h_X_mixed, 448.0f);
    float gs_m_256 = get_gs(h_X_mixed, 256.0f);
    float gs_l_256 = get_gs(h_X_llm, 256.0f);
    float gs_s_256 = get_gs(h_X_sink, 256.0f);

    float *d_X = nullptr, *d_OUT = nullptr;
    uint8_t *d_Q = nullptr, *d_S = nullptr, *d_B = nullptr;
    uint16_t *d_MU = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_blocks * 8));
    CUDA_CHECK(cudaMalloc(&d_S, (size_t)n_blocks));
    CUDA_CHECK(cudaMalloc(&d_MU, (size_t)n_blocks * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_OUT, (size_t)n_elems * sizeof(float)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    int qgrid = grid_for_blocks(n_blocks, 256);

    std::vector<BenchRow> rows;
    double plain_ms = 0.0;
    double f46_ms = 0.0;

    auto run_sust = [&](const std::string& phase, const std::string& kname,
                        const std::string& reg, double bpw, double bytes_moved, auto fn) {
        for (int w = 0; w < 25; ++w) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < 40; ++i) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float probe_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&probe_ms, ev0, ev1));
        double one_ms = std::max((double)probe_ms / 40.0, 0.02);
        int iters = std::max(400, std::min(18000, (int)(2200.0 / one_ms)));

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
        if (kname == "k_plain_nvfp4" && plain_ms == 0.0) plain_ms = ms_call;
        if (kname == "k_fouroversix_nvfp4" && f46_ms == 0.0) f46_ms = ms_call;

        BenchRow r;
        r.phase = phase;
        r.kernel = kname;
        r.regime = reg;
        r.bpw = bpw;
        r.iters = iters;
        r.total_ms = (double)total_ms;
        r.ms_per_call = ms_call;
        r.bytes_moved = bytes_moved;
        r.eff_gbps = (bytes_moved / 1e9) / (ms_call * 1e-3);
        r.overhead_vs_plain_pct = (plain_ms > 0.0) ? (((ms_call / plain_ms) - 1.0) * 100.0) : 0.0;
        r.overhead_vs_46_pct = (f46_ms > 0.0) ? (((ms_call / f46_ms) - 1.0) * 100.0) : 0.0;
        rows.push_back(r);
    };

    double bytes_plain = (double)n_elems * 4.0 + (double)n_blocks * 9.0;               // X + Q(8) + S(1)
    double bytes_mc_fp16 = bytes_plain + (double)n_blocks * 2.0;                       // + MU_fp16(2)
    double bytes_j1b_fp16 = bytes_mc_fp16 + (double)n_bbytes;                          // + BYPASS_BITS(1/8)

    CUDA_CHECK(cudaMemcpy(d_X, h_X_mixed.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
    // Steady-state thermal/power warmup before phase 1 NVML measurement
    write_phase(phase_file, "j1b_power_warmup");
    for (int w = 0; w < 9000; ++w) {
        k_plain_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs_m_448, n_blocks);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    run_sust("j1b_plain", "k_plain_nvfp4", "mixed_transformer_layer_50_50", 4.5000, bytes_plain, [&]() {
        k_plain_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs_m_448, n_blocks);
    });
    run_sust("j1b_fouroversix", "k_fouroversix_nvfp4", "mixed_transformer_layer_50_50", 4.5000, bytes_plain, [&]() {
        k_fouroversix_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, nullptr, gs_m_256, n_blocks);
    });
    run_sust("j1b_mcfwht16", "k_mcfwht16_nvfp4", "mixed_transformer_layer_50_50", 5.5000, bytes_mc_fp16, [&]() {
        k_mcfwht16_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, gs_m_448, n_blocks);
    });
    run_sust("j1b_crest_46", "k_adaptive_crest_mcfwht_46", "mixed_transformer_layer_50_50", 5.5625, bytes_j1b_fp16, [&]() {
        k_adaptive_crest_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, nullptr, gs_m_256, gs_m_256, n_blocks);
    });
    run_sust("j1b_joint_mixed", "k_joint1b_mcfwht_46", "mixed_transformer_layer_50_50", 5.5625, bytes_j1b_fp16, [&]() {
        k_joint1b_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, nullptr, gs_m_256, gs_m_256, n_blocks);
    });
    run_sust("j1b_joint_dequant", "k_joint1b_mcfwht_46_dequant", "mixed_transformer_layer_50_50", 5.5625, bytes_j1b_fp16, [&]() {
        k_joint1b_mcfwht_46_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_B, d_OUT, gs_m_256, gs_m_256, n_blocks);
    });

    CUDA_CHECK(cudaMemcpy(d_X, h_X_llm.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
    run_sust("j1b_joint_llm", "k_joint1b_mcfwht_46", "realistic_llm_dc_shifted", 5.5625, bytes_j1b_fp16, [&]() {
        k_joint1b_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, nullptr, gs_l_256, gs_l_256, n_blocks);
    });

    CUDA_CHECK(cudaMemcpy(d_X, h_X_sink.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));
    run_sust("j1b_joint_sink", "k_joint1b_mcfwht_46", "attention_sink_1sparse", 5.5625, bytes_j1b_fp16, [&]() {
        k_joint1b_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, nullptr, gs_s_256, gs_s_256, n_blocks);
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
            << "\", \"regime\": \"" << r.regime << "\", \"bpw\": " << r.bpw
            << ", \"iters\": " << r.iters << ", \"total_ms\": " << r.total_ms
            << ", \"ms_per_call\": " << r.ms_per_call
            << ", \"bytes_moved\": " << (uint64_t)r.bytes_moved
            << ", \"eff_gbps\": " << r.eff_gbps
            << ", \"overhead_vs_plain_pct\": " << r.overhead_vs_plain_pct
            << ", \"overhead_vs_46_pct\": " << r.overhead_vs_46_pct << "}";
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
    cudaFree(d_X); cudaFree(d_Q); cudaFree(d_S); cudaFree(d_MU); cudaFree(d_B); cudaFree(d_OUT);
    return 0;
}

static void run_ncu_mode() {
    const int M = 8192, K = 4096;
    const int n_elems = M * K;
    const int n_blocks = n_elems / 16;
    const int n_bbytes = n_blocks / 8;

    std::vector<float> h_X(n_elems);
    SplitMix64 r1(4201ULL);
    for (int b = 0; b < n_blocks; ++b) generate_block_for_regime(6, r1, &h_X[(size_t)b * 16]);
    float am = 0.0f;
    for (float v : h_X) am = std::max(am, std::fabs(v));
    float gs448 = std::max(1e-6f, am / (6.0f * 448.0f));
    float gs256 = std::max(1e-6f, am / (6.0f * 256.0f));

    float *d_X = nullptr, *d_OUT = nullptr;
    uint8_t *d_Q = nullptr, *d_S = nullptr, *d_B = nullptr;
    uint16_t *d_MU = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)n_blocks * 8));
    CUDA_CHECK(cudaMalloc(&d_S, (size_t)n_blocks));
    CUDA_CHECK(cudaMalloc(&d_MU, (size_t)n_blocks * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)n_bbytes));
    CUDA_CHECK(cudaMalloc(&d_OUT, (size_t)n_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice));

    int qgrid = grid_for_blocks(n_blocks, 256);
    k_plain_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, gs448, n_blocks);
    k_fouroversix_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, nullptr, gs256, n_blocks);
    k_mcfwht16_nvfp4<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, gs448, n_blocks);
    k_adaptive_crest_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, nullptr, gs256, gs256, n_blocks);
    k_joint1b_mcfwht_46<<<qgrid, 256>>>(d_X, d_Q, d_S, d_MU, d_B, nullptr, gs256, gs256, n_blocks);
    k_joint1b_mcfwht_46_dequant<<<qgrid, 256>>>(d_Q, d_S, d_MU, d_B, d_OUT, gs256, gs256, n_blocks);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaFree(d_X); cudaFree(d_Q); cudaFree(d_S); cudaFree(d_MU); cudaFree(d_B); cudaFree(d_OUT);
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
