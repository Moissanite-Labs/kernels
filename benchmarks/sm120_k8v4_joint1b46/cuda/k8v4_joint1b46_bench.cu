// SPDX-License-Identifier: Apache-2.0
// Blackwell sm_120a Asymmetric K8V4-FWHT Decode Attention & Braided Joint1b x 4/6 Layer Suite
//
// Evaluates:
//   - Arm 0: BF16 Split-KV GQA FlashDecoding + cuBLASLt BF16 projections
//   - Arm 1: K4V4 (FP4 E2M1 K + FP4 E2M1 V) & matched-bit swapped control K4V8 (FP4 K + INT8 V)
//   - FP8 baseline: K8V8 (FP8 E4M3 K + FP8 E4M3 V)
//   - Arm 2: K8V4 (INT8 K + native sm_120a FP4 E2M1 V)
//   - Arm 3: K8V4-FWHT (in-register 128-pt Walsh-Hadamard preconditioned Q/K/V + K8V4)
//   - Arm 4: End-to-end braided Transformer decode layer (Joint1b x 4/6 SIMT B=1 / HMMA B=8,16 + K8V4-FWHT)
//
// Strictly compiled WITHOUT --use_fast_math; zero register spills across all kernels.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublas_v2.h>
#include <cublasLt.h>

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

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t _err = (call);                                                                 \
        if (_err != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                       \
                    cudaGetErrorString(_err));                                                     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define CUBLAS_CHECK(call)                                                                         \
    do {                                                                                           \
        cublasStatus_t _st = (call);                                                               \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                        \
            fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n", __FILE__, __LINE__, (int)_st);   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

static constexpr int H_Q = 32;
static constexpr int H_KV = 8;
static constexpr int GQA_G = H_Q / H_KV; // 4 query heads per KV head
static constexpr int HEAD_D = 128;
static constexpr int D_MODEL = H_Q * HEAD_D; // 4096
static constexpr int D_KV = H_KV * HEAD_D;   // 1024
static constexpr int D_QKV = D_MODEL + 2 * D_KV; // 6144
static constexpr int D_FFN = 14336;
static constexpr int D_GATE_UP = 2 * D_FFN; // 28672

static constexpr float INV_SQRT_128 = 0.08838834764831844f;
static constexpr float LOG2E_F = 1.4426950408889634f;

// ============================================================================
// Deterministic PRNG & Software Reference Quantization Oracles
// ============================================================================
__host__ __device__ __forceinline__ uint64_t splitmix64_step(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__host__ __device__ __forceinline__ float u64_to_unit_f32(uint64_t u) {
    return ((float)((u >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
}

__host__ __device__ __forceinline__ float u64_to_normal_pair(uint64_t u0, uint64_t u1, float& z1) {
    float r1 = fmaxf(u64_to_unit_f32(u0), 1e-7f);
    float r2 = u64_to_unit_f32(u1);
    float mag = sqrtf(-2.0f * logf(r1));
    float ang = 6.2831853071795864769f * r2;
    z1 = mag * sinf(ang);
    return mag * cosf(ang);
}

__host__ __device__ __forceinline__ float sw_e2m1_nibble_to_float(uint8_t nib) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float mag = LUT[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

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

// ============================================================================
// Native Blackwell sm_120a Hardware Codec & Tensor-Core Primitives
// ============================================================================
__device__ __forceinline__ uint8_t dev_pack_e2m1x2(float a, float b) {
    unsigned short storage = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm("{ .reg .b8 b0;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  mov.b16 %0, {b0, 0}; }\n"
        : "=h"(storage)
        : "f"(a), "f"(b));
#else
    storage = (unsigned short)((uint32_t)sw_float_to_e2m1_nibble(a) |
                               ((uint32_t)sw_float_to_e2m1_nibble(b) << 4));
#endif
    return (uint8_t)(storage & 0xFFu);
}

__device__ __forceinline__ __half2 dev_unpack_e2m1x2_h2(uint8_t packed) {
    uint32_t out = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    unsigned short tmp = (unsigned short)packed;
    asm("{ .reg .b8 b0, bz;\n"
        "  mov.b16 {b0, bz}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
        : "=r"(out)
        : "h"(tmp));
#else
    __half2 h = __floats2half2_rn(sw_e2m1_nibble_to_float(packed & 0xFu),
                                  sw_e2m1_nibble_to_float((packed >> 4) & 0xFu));
    out = *reinterpret_cast<const uint32_t*>(&h);
#endif
    return *reinterpret_cast<const __half2*>(&out);
}

__device__ __forceinline__ float2 dev_unpack_e2m1x2(uint8_t packed) {
    return __half22float2(dev_unpack_e2m1x2_h2(packed));
}

__device__ __forceinline__ uint16_t dev_pack_e4m3x2(float a, float b) {
    uint16_t out = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(a), "f"(b));
#else
    __nv_fp8x2_e4m3 p(make_float2(a, b));
    out = p.__x;
#endif
    return out;
}

__device__ __forceinline__ float2 dev_unpack_e4m3x2(uint16_t packed) {
    uint32_t out = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&out));
#else
    __nv_fp8x2_e4m3 p;
    p.__x = packed;
    return static_cast<float2>(p);
#endif
}

__device__ __forceinline__ __half2 dev_unpack_e4m3x2_h2(uint16_t packed) {
    uint32_t out = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed));
    return *reinterpret_cast<const __half2*>(&out);
#else
    __nv_fp8x2_e4m3 p;
    p.__x = packed;
    float2 f = static_cast<float2>(p);
    return __floats2half2_rn(f.x, f.y);
#endif
}

// Bit-exact signed int8x4 + 1152.0 bias -> FP32 via FP16 magic bias (0x6400 = 2^10 = 1024.0):
// Zero I2F/I2FP and zero inner-loop FADD (caller folds -1152.0f * sum(q) once before token loop).
__device__ __forceinline__ float dev_dot4_int8_biased_f32(
    uint32_t w, float q0, float q1, float q2, float q3, float acc
) {
    uint32_t wu = w ^ 0x80808080u;
    uint32_t p0 = __byte_perm(wu, 0x64006400u, 0x7150u);
    uint32_t p1 = __byte_perm(wu, 0x64006400u, 0x7352u);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&p0));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&p1));
    return fmaf(q0, f0.x, fmaf(q1, f0.y, fmaf(q2, f1.x, fmaf(q3, f1.y, acc))));
}

// Bit-exact signed int8x4 -> 2 x FP16x2 via IEEE-754 magic bias (0x6400 = 2^10 = 1024.0):
// Zero I2F/I2FP instructions.
__device__ __forceinline__ void dev_unpack_int8x4_h2x2(
    uint32_t w, __half2& h0, __half2& h1
) {
    uint32_t wu = w ^ 0x80808080u;
    uint32_t p0 = __byte_perm(wu, 0x64006400u, 0x7150u);
    uint32_t p1 = __byte_perm(wu, 0x64006400u, 0x7352u);
    const __half2 bias = __float2half2_rn(1152.0f);
    h0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), bias);
    h1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), bias);
}

__device__ __forceinline__ uint2 dev_pack_f4_to_h2x2(float a0, float a1, float a2, float a3) {
    __half2 h01 = __floats2half2_rn(a0, a1);
    __half2 h23 = __floats2half2_rn(a2, a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h01);
    u.y = *reinterpret_cast<const uint32_t*>(&h23);
    return u;
}

__device__ __forceinline__ uint8_t dev_float_to_ue4m3(float x) {
    __nv_fp8_e4m3 f(fmaxf(0.0f, x));
    return (uint8_t)(f.__x & 0x7Fu);
}

__device__ __forceinline__ float dev_ue4m3_to_float(uint8_t code) {
    __nv_fp8_e4m3 f;
    f.__x = (uint8_t)(code & 0x7Fu);
    return (float)f;
}

__device__ __forceinline__ __half dev_ue4m3_to_half(uint8_t code) {
    __nv_fp8_e4m3 f;
    f.__x = (uint8_t)(code & 0x7Fu);
    return __float2half((float)f);
}

__device__ __forceinline__ uint16_t dev_float_to_fp16(float x) {
    __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float dev_fp16_to_float(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3,
                                            const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// Orthogonal Walsh-Hadamard Transforms
//   1. warp4_fwht16_inplace: 16-pt normalized FWHT across 4 lanes x 4 floats (Joint1b)
//   2. subwarp8_fwht128_inplace: 128-pt normalized FWHT across 8 lanes x 16 floats (K8V4-FWHT)
// ============================================================================
__device__ __forceinline__ void warp4_fwht16_inplace(float& a0, float& a1, float& a2, float& a3, int sub) {
    float t0 = a0 + a1, t1 = a0 - a1;
    float t2 = a2 + a3, t3 = a2 - a3;
    a0 = t0 + t2; a2 = t0 - t2;
    a1 = t1 + t3; a3 = t1 - t3;

    float p0 = __shfl_xor_sync(0xffffffffu, a0, 1);
    float p1 = __shfl_xor_sync(0xffffffffu, a1, 1);
    float p2 = __shfl_xor_sync(0xffffffffu, a2, 1);
    float p3 = __shfl_xor_sync(0xffffffffu, a3, 1);
    if (sub & 1) {
        a0 = p0 - a0; a1 = p1 - a1; a2 = p2 - a2; a3 = p3 - a3;
    } else {
        a0 = a0 + p0; a1 = a1 + p1; a2 = a2 + p2; a3 = a3 + p3;
    }

    p0 = __shfl_xor_sync(0xffffffffu, a0, 2);
    p1 = __shfl_xor_sync(0xffffffffu, a1, 2);
    p2 = __shfl_xor_sync(0xffffffffu, a2, 2);
    p3 = __shfl_xor_sync(0xffffffffu, a3, 2);
    if (sub & 2) {
        a0 = p0 - a0; a1 = p1 - a1; a2 = p2 - a2; a3 = p3 - a3;
    } else {
        a0 = a0 + p0; a1 = a1 + p1; a2 = a2 + p2; a3 = a3 + p3;
    }
    a0 *= 0.25f; a1 *= 0.25f; a2 *= 0.25f; a3 *= 0.25f;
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

__device__ __forceinline__ uint8_t pack_warp8_byte(uint32_t mask) {
    uint8_t b = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if ((mask >> (4 * i)) & 1u) b |= (uint8_t)(1u << i);
    }
    return b;
}

// 128-point normalized Walsh-Hadamard transform (H_128 / sqrt(128))
// Distributed across an 8-lane sub-warp (sub = lane & 7), 16 contiguous elements per lane.
// Symmetric orthogonal involution: H_tilde^T = H_tilde, H_tilde^2 = I_128.
__device__ __forceinline__ void subwarp8_fwht128_inplace(float a[16], int sub) {
    // Stage 0: stride 1
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        float u = a[i], v = a[i + 1];
        a[i] = u + v;
        a[i + 1] = u - v;
    }
    // Stage 1: stride 2
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float u0 = a[i], v0 = a[i + 2];
        float u1 = a[i + 1], v1 = a[i + 3];
        a[i] = u0 + v0; a[i + 2] = u0 - v0;
        a[i + 1] = u1 + v1; a[i + 3] = u1 - v1;
    }
    // Stage 2: stride 4
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float u = a[i + j], v = a[i + j + 4];
            a[i + j] = u + v;
            a[i + j + 4] = u - v;
        }
    }
    // Stage 3: stride 8
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float u = a[j], v = a[j + 8];
        a[j] = u + v;
        a[j + 8] = u - v;
    }
    // Stages 4, 5, 6: inter-lane butterfly across sub-warp masks 1, 2, 4
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float p = __shfl_xor_sync(0xffffffffu, a[k], 1);
        a[k] = (sub & 1) ? (p - a[k]) : (a[k] + p);
    }
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float p = __shfl_xor_sync(0xffffffffu, a[k], 2);
        a[k] = (sub & 2) ? (p - a[k]) : (a[k] + p);
    }
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float p = __shfl_xor_sync(0xffffffffu, a[k], 4);
        a[k] = ((sub & 4) ? (p - a[k]) : (a[k] + p)) * INV_SQRT_128;
    }
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v;
}

__device__ __forceinline__ float subwarp8_reduce_amax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

// ============================================================================
// KV Cache Precision Modes & Quantizers (Zero-Spill 8-Lane Sub-Warp)
// ============================================================================
enum KvArm : int {
    KV_BF16 = 0,
    KV_K8V8_FP8 = 1,
    KV_K4V4 = 2,
    KV_K4V8 = 3,          // Matched-bit swapped control (FP4 K + INT8 V, 200 B/tok/kv_head)
    KV_K8V4 = 4,          // Asymmetric INT8 K + FP4 E2M1 V (200 B/tok/kv_head)
    KV_K8V4_FWHT = 5,     // Hadamard-preconditioned Q/K/V + INT8 K + FP4 E2M1 V (200 B/tok/kv_head)
    KV_K8V4_FP8 = 6,      // Ablation: FP8 E4M3 K + FP4 E2M1 V (unrotated)
    KV_K8V4_FWHT_QK = 7,  // Ablation: FWHT on Q/K only, unrotated FP4 V (isolates V E2M1 underflow)
    KV_K8V4_FWHT_FP8 = 8  // Ablation: FWHT on Q/K/V + FP8 E4M3 K (Quantizer-Rotation Matching Law)
};

enum KvFmt : int {
    FMT_BF16 = 0,
    FMT_INT8 = 1,
    FMT_FP8 = 2,
    FMT_FP4 = 3
};

template <int FMT, bool APPLY_FWHT>
__global__ void __launch_bounds__(256) k_quant_kv_vec128(
    const float* __restrict__ src,     // [num_vecs, 128]
    void* __restrict__ dst_data,       // [num_vecs, bytes_per_vec]
    float* __restrict__ dst_scale,     // [num_vecs] (unused for FMT_BF16)
    unsigned long long* __restrict__ underflow_cnt,
    unsigned long long* __restrict__ nonzero_cnt,
    size_t num_vecs
) {
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t vec_id = tid >> 3;
    int sub = threadIdx.x & 7;
    bool valid = (vec_id < num_vecs);

    float a[16];
    if (valid) {
        const float4* p4 = reinterpret_cast<const float4*>(src + vec_id * 128u + (size_t)sub * 16u);
        float4 v0 = p4[0], v1 = p4[1], v2 = p4[2], v3 = p4[3];
        a[0] = v0.x; a[1] = v0.y; a[2] = v0.z; a[3] = v0.w;
        a[4] = v1.x; a[5] = v1.y; a[6] = v1.z; a[7] = v1.w;
        a[8] = v2.x; a[9] = v2.y; a[10] = v2.z; a[11] = v2.w;
        a[12] = v3.x; a[13] = v3.y; a[14] = v3.z; a[15] = v3.w;
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) a[i] = 0.0f;
    }

    if constexpr (APPLY_FWHT) {
        subwarp8_fwht128_inplace(a, sub);
    }

    if constexpr (FMT == FMT_BF16) {
        if (valid) {
            __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(
                reinterpret_cast<__nv_bfloat16*>(dst_data) + vec_id * 128u + (size_t)sub * 16u);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                out2[i] = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
            }
        }
        return;
    }

    float local_max = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) local_max = fmaxf(local_max, fabsf(a[i]));
    float amax = subwarp8_reduce_amax(local_max);

    if constexpr (FMT == FMT_INT8) {
        float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        float inv_sc = 1.0f / sc;
        uint32_t words[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t packed = 0u;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int qi = __float2int_rn(a[4 * w + b] * inv_sc);
                qi = max(-127, min(127, qi));
                packed |= ((uint32_t)(uint8_t)(int8_t)qi) << (8 * b);
            }
            words[w] = packed;
        }
        if (valid) {
            reinterpret_cast<uint4*>(dst_data)[vec_id * 8u + (size_t)sub] =
                make_uint4(words[0], words[1], words[2], words[3]);
            if (sub == 0) dst_scale[vec_id] = sc;
        }
    } else if constexpr (FMT == FMT_FP8) {
        float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        float inv_sc = 1.0f / sc;
        uint32_t words[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint16_t lo = dev_pack_e4m3x2(a[4 * w + 0] * inv_sc, a[4 * w + 1] * inv_sc);
            uint16_t hi = dev_pack_e4m3x2(a[4 * w + 2] * inv_sc, a[4 * w + 3] * inv_sc);
            words[w] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        if (valid) {
            reinterpret_cast<uint4*>(dst_data)[vec_id * 8u + (size_t)sub] =
                make_uint4(words[0], words[1], words[2], words[3]);
            if (sub == 0) dst_scale[vec_id] = sc;
        }
    } else if constexpr (FMT == FMT_FP4) {
        float sc = fmaxf(amax * (1.0f / 6.0f), 1e-12f);
        float inv_sc = 1.0f / sc;
        uint32_t w0 = 0u, w1 = 0u;
        unsigned int uf = 0u, nz = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float x0 = a[2 * b + 0], x1 = a[2 * b + 1];
            uint8_t p = dev_pack_e2m1x2(x0 * inv_sc, x1 * inv_sc);
            w0 |= ((uint32_t)p) << (8 * b);
            if (x0 != 0.0f) { nz++; if ((p & 7u) == 0u) uf++; }
            if (x1 != 0.0f) { nz++; if (((p >> 4) & 7u) == 0u) uf++; }
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float x0 = a[8 + 2 * b + 0], x1 = a[8 + 2 * b + 1];
            uint8_t p = dev_pack_e2m1x2(x0 * inv_sc, x1 * inv_sc);
            w1 |= ((uint32_t)p) << (8 * b);
            if (x0 != 0.0f) { nz++; if ((p & 7u) == 0u) uf++; }
            if (x1 != 0.0f) { nz++; if (((p >> 4) & 7u) == 0u) uf++; }
        }
        if (valid) {
            reinterpret_cast<uint2*>(dst_data)[vec_id * 8u + (size_t)sub] = make_uint2(w0, w1);
            if (sub == 0) dst_scale[vec_id] = sc;
            if (underflow_cnt && uf) atomicAdd(underflow_cnt, (unsigned long long)uf);
            if (nonzero_cnt && nz) atomicAdd(nonzero_cnt, (unsigned long long)nz);
        }
    }
}

// ============================================================================
// High-Throughput Zero-Spill Split-KV GQA FlashDecoding Kernel (Blackwell sm_120a)
//   - 128 threads/CTA = 4 warps; each warp = 4 sub-warps of 8 lanes (g = 0..3, sub = 0..7)
//   - Each lane owns 16 contiguous head dims -> 100% coalesced 128B/64B LDGs
//   - All 4 GQA query heads read the same K[t], V[t] in lockstep (4x L1 broadcast)
//   - Only 3 __shfl_xor_sync and 2 exp2f per token per warp (pure DRAM-BW bound!)
//   - Single __syncthreads() warp-merge at end of split -> 0 racecheck hazards, 0 spills
// ============================================================================
template <int K_FMT>
__device__ __forceinline__ float dev_k_dot16(
    const void* __restrict__ K_data, size_t tok_idx, int sub, const float q[16], float q_bias
) {
    float dot = (K_FMT == FMT_INT8) ? q_bias : 0.0f;
    if constexpr (K_FMT == FMT_BF16) {
        const uint4* kp = reinterpret_cast<const uint4*>(K_data) + tok_idx * 16u + (size_t)sub * 2u;
        uint4 u0 = __ldg(kp);
        uint4 u1 = __ldg(kp + 1u);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w));
        float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
        float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
        float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z));
        float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w));
        dot = fmaf(q[0], f0.x, fmaf(q[1], f0.y, fmaf(q[2], f1.x, fmaf(q[3], f1.y, dot))));
        dot = fmaf(q[4], f2.x, fmaf(q[5], f2.y, fmaf(q[6], f3.x, fmaf(q[7], f3.y, dot))));
        dot = fmaf(q[8], f4.x, fmaf(q[9], f4.y, fmaf(q[10], f5.x, fmaf(q[11], f5.y, dot))));
        dot = fmaf(q[12], f6.x, fmaf(q[13], f6.y, fmaf(q[14], f7.x, fmaf(q[15], f7.y, dot))));
    } else if constexpr (K_FMT == FMT_INT8) {
        uint4 ku = __ldg(reinterpret_cast<const uint4*>(K_data) + tok_idx * 8u + (size_t)sub);
        dot = dev_dot4_int8_biased_f32(ku.x, q[0], q[1], q[2], q[3], dot);
        dot = dev_dot4_int8_biased_f32(ku.y, q[4], q[5], q[6], q[7], dot);
        dot = dev_dot4_int8_biased_f32(ku.z, q[8], q[9], q[10], q[11], dot);
        dot = dev_dot4_int8_biased_f32(ku.w, q[12], q[13], q[14], q[15], dot);
    } else if constexpr (K_FMT == FMT_FP8) {
        uint4 ku = __ldg(reinterpret_cast<const uint4*>(K_data) + tok_idx * 8u + (size_t)sub);
        const uint32_t kw[4] = {ku.x, ku.y, ku.z, ku.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 f0 = dev_unpack_e4m3x2((uint16_t)(kw[w] & 0xFFFFu));
            float2 f1 = dev_unpack_e4m3x2((uint16_t)(kw[w] >> 16));
            dot = fmaf(q[4 * w + 0], f0.x, fmaf(q[4 * w + 1], f0.y,
                  fmaf(q[4 * w + 2], f1.x, fmaf(q[4 * w + 3], f1.y, dot))));
        }
    } else if constexpr (K_FMT == FMT_FP4) {
        uint2 ku = __ldg(reinterpret_cast<const uint2*>(K_data) + tok_idx * 8u + (size_t)sub);
        const uint32_t kw[2] = {ku.x, ku.y};
        #pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t v = kw[w];
            float2 f0 = dev_unpack_e2m1x2((uint8_t)(v & 0xFFu));
            float2 f1 = dev_unpack_e2m1x2((uint8_t)((v >> 8) & 0xFFu));
            float2 f2 = dev_unpack_e2m1x2((uint8_t)((v >> 16) & 0xFFu));
            float2 f3 = dev_unpack_e2m1x2((uint8_t)(v >> 24));
            int base = w * 8;
            dot = fmaf(q[base + 0], f0.x, fmaf(q[base + 1], f0.y,
                  fmaf(q[base + 2], f1.x, fmaf(q[base + 3], f1.y, dot))));
            dot = fmaf(q[base + 4], f2.x, fmaf(q[base + 5], f2.y,
                  fmaf(q[base + 6], f3.x, fmaf(q[base + 7], f3.y, dot))));
        }
    }
    return dot;
}

__device__ __forceinline__ void dev_v_accum_bf16_f32(
    const void* __restrict__ V_data, size_t tok_idx, int sub, float pv, float acc[16]
) {
    const uint4* vp = reinterpret_cast<const uint4*>(V_data) + tok_idx * 16u + (size_t)sub * 2u;
    uint4 u0 = __ldg(vp);
    uint4 u1 = __ldg(vp + 1u);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.w));
    float2 f4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
    float2 f5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
    float2 f6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.z));
    float2 f7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.w));
    acc[0] = fmaf(pv, f0.x, acc[0]); acc[1] = fmaf(pv, f0.y, acc[1]);
    acc[2] = fmaf(pv, f1.x, acc[2]); acc[3] = fmaf(pv, f1.y, acc[3]);
    acc[4] = fmaf(pv, f2.x, acc[4]); acc[5] = fmaf(pv, f2.y, acc[5]);
    acc[6] = fmaf(pv, f3.x, acc[6]); acc[7] = fmaf(pv, f3.y, acc[7]);
    acc[8] = fmaf(pv, f4.x, acc[8]); acc[9] = fmaf(pv, f4.y, acc[9]);
    acc[10] = fmaf(pv, f5.x, acc[10]); acc[11] = fmaf(pv, f5.y, acc[11]);
    acc[12] = fmaf(pv, f6.x, acc[12]); acc[13] = fmaf(pv, f6.y, acc[13]);
    acc[14] = fmaf(pv, f7.x, acc[14]); acc[15] = fmaf(pv, f7.y, acc[15]);
}

template <int V_FMT, bool FIRST>
__device__ __forceinline__ void dev_v_accum_h2(
    const void* __restrict__ V_data, size_t tok_idx, int sub, __half2 wh2, __half2 t_acc[8]
) {
    if constexpr (V_FMT == FMT_FP4) {
        uint2 vu = __ldg(reinterpret_cast<const uint2*>(V_data) + tok_idx * 8u + (size_t)sub);
        __half2 v0 = dev_unpack_e2m1x2_h2((uint8_t)(vu.x & 0xFFu));
        __half2 v1 = dev_unpack_e2m1x2_h2((uint8_t)((vu.x >> 8) & 0xFFu));
        __half2 v2 = dev_unpack_e2m1x2_h2((uint8_t)((vu.x >> 16) & 0xFFu));
        __half2 v3 = dev_unpack_e2m1x2_h2((uint8_t)(vu.x >> 24));
        __half2 v4 = dev_unpack_e2m1x2_h2((uint8_t)(vu.y & 0xFFu));
        __half2 v5 = dev_unpack_e2m1x2_h2((uint8_t)((vu.y >> 8) & 0xFFu));
        __half2 v6 = dev_unpack_e2m1x2_h2((uint8_t)((vu.y >> 16) & 0xFFu));
        __half2 v7 = dev_unpack_e2m1x2_h2((uint8_t)(vu.y >> 24));
        if constexpr (FIRST) {
            t_acc[0] = __hmul2(wh2, v0); t_acc[1] = __hmul2(wh2, v1);
            t_acc[2] = __hmul2(wh2, v2); t_acc[3] = __hmul2(wh2, v3);
            t_acc[4] = __hmul2(wh2, v4); t_acc[5] = __hmul2(wh2, v5);
            t_acc[6] = __hmul2(wh2, v6); t_acc[7] = __hmul2(wh2, v7);
        } else {
            t_acc[0] = __hfma2(wh2, v0, t_acc[0]); t_acc[1] = __hfma2(wh2, v1, t_acc[1]);
            t_acc[2] = __hfma2(wh2, v2, t_acc[2]); t_acc[3] = __hfma2(wh2, v3, t_acc[3]);
            t_acc[4] = __hfma2(wh2, v4, t_acc[4]); t_acc[5] = __hfma2(wh2, v5, t_acc[5]);
            t_acc[6] = __hfma2(wh2, v6, t_acc[6]); t_acc[7] = __hfma2(wh2, v7, t_acc[7]);
        }
    } else if constexpr (V_FMT == FMT_FP8) {
        uint4 vu = __ldg(reinterpret_cast<const uint4*>(V_data) + tok_idx * 8u + (size_t)sub);
        __half2 v0 = dev_unpack_e4m3x2_h2((uint16_t)(vu.x & 0xFFFFu));
        __half2 v1 = dev_unpack_e4m3x2_h2((uint16_t)(vu.x >> 16));
        __half2 v2 = dev_unpack_e4m3x2_h2((uint16_t)(vu.y & 0xFFFFu));
        __half2 v3 = dev_unpack_e4m3x2_h2((uint16_t)(vu.y >> 16));
        __half2 v4 = dev_unpack_e4m3x2_h2((uint16_t)(vu.z & 0xFFFFu));
        __half2 v5 = dev_unpack_e4m3x2_h2((uint16_t)(vu.z >> 16));
        __half2 v6 = dev_unpack_e4m3x2_h2((uint16_t)(vu.w & 0xFFFFu));
        __half2 v7 = dev_unpack_e4m3x2_h2((uint16_t)(vu.w >> 16));
        if constexpr (FIRST) {
            t_acc[0] = __hmul2(wh2, v0); t_acc[1] = __hmul2(wh2, v1);
            t_acc[2] = __hmul2(wh2, v2); t_acc[3] = __hmul2(wh2, v3);
            t_acc[4] = __hmul2(wh2, v4); t_acc[5] = __hmul2(wh2, v5);
            t_acc[6] = __hmul2(wh2, v6); t_acc[7] = __hmul2(wh2, v7);
        } else {
            t_acc[0] = __hfma2(wh2, v0, t_acc[0]); t_acc[1] = __hfma2(wh2, v1, t_acc[1]);
            t_acc[2] = __hfma2(wh2, v2, t_acc[2]); t_acc[3] = __hfma2(wh2, v3, t_acc[3]);
            t_acc[4] = __hfma2(wh2, v4, t_acc[4]); t_acc[5] = __hfma2(wh2, v5, t_acc[5]);
            t_acc[6] = __hfma2(wh2, v6, t_acc[6]); t_acc[7] = __hfma2(wh2, v7, t_acc[7]);
        }
    } else if constexpr (V_FMT == FMT_INT8) {
        uint4 vu = __ldg(reinterpret_cast<const uint4*>(V_data) + tok_idx * 8u + (size_t)sub);
        __half2 v0, v1, v2, v3, v4, v5, v6, v7;
        dev_unpack_int8x4_h2x2(vu.x, v0, v1);
        dev_unpack_int8x4_h2x2(vu.y, v2, v3);
        dev_unpack_int8x4_h2x2(vu.z, v4, v5);
        dev_unpack_int8x4_h2x2(vu.w, v6, v7);
        if constexpr (FIRST) {
            t_acc[0] = __hmul2(wh2, v0); t_acc[1] = __hmul2(wh2, v1);
            t_acc[2] = __hmul2(wh2, v2); t_acc[3] = __hmul2(wh2, v3);
            t_acc[4] = __hmul2(wh2, v4); t_acc[5] = __hmul2(wh2, v5);
            t_acc[6] = __hmul2(wh2, v6); t_acc[7] = __hmul2(wh2, v7);
        } else {
            t_acc[0] = __hfma2(wh2, v0, t_acc[0]); t_acc[1] = __hfma2(wh2, v1, t_acc[1]);
            t_acc[2] = __hfma2(wh2, v2, t_acc[2]); t_acc[3] = __hfma2(wh2, v3, t_acc[3]);
            t_acc[4] = __hfma2(wh2, v4, t_acc[4]); t_acc[5] = __hfma2(wh2, v5, t_acc[5]);
            t_acc[6] = __hfma2(wh2, v6, t_acc[6]); t_acc[7] = __hfma2(wh2, v7, t_acc[7]);
        }
    }
}

template <int K_FMT, int V_FMT, bool ROTATE_Q>
__global__ void __launch_bounds__(128, 4) k_flashdecode_split(
    const float* __restrict__ Q_in,       // [B, H_Q, 128] (strided by q_stride_b per batch)
    const void* __restrict__ K_data,      // [B, H_KV, L, K_stride]
    const float* __restrict__ K_scale,    // [B, H_KV, L] (null if BF16)
    const void* __restrict__ V_data,      // [B, H_KV, L, V_stride]
    const float* __restrict__ V_scale,    // [B, H_KV, L] (null if BF16)
    float* __restrict__ partial_m,        // [B, H_Q, S]
    float* __restrict__ partial_l,        // [B, H_Q, S]
    float* __restrict__ partial_o,        // [B, H_Q, S, 128]
    int L, int S, int q_stride_b
) {
    const int split_id = (int)blockIdx.x;
    const int h_kv = (int)blockIdx.y;
    const int b = (int)blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;   // query head offset in 0..3
    const int sub = lane & 7;  // dim chunk in 0..7 (16 elems each)
    const int h_q = h_kv * GQA_G + g;

    // Load query vector Q[b, h_q, 16*sub..16*sub+15] into registers
    float q[16];
    {
        const float4* q4 = reinterpret_cast<const float4*>(
            Q_in + (size_t)b * (size_t)q_stride_b + (size_t)h_q * 128u + (size_t)sub * 16u);
        float4 v0 = q4[0], v1 = q4[1], v2 = q4[2], v3 = q4[3];
        q[0] = v0.x; q[1] = v0.y; q[2] = v0.z; q[3] = v0.w;
        q[4] = v1.x; q[5] = v1.y; q[6] = v1.z; q[7] = v1.w;
        q[8] = v2.x; q[9] = v2.y; q[10] = v2.z; q[11] = v2.w;
        q[12] = v3.x; q[13] = v3.y; q[14] = v3.z; q[15] = v3.w;
    }

    if constexpr (ROTATE_Q) {
        subwarp8_fwht128_inplace(q, sub);
    }

    // Fuse (1 / sqrt(128)) * log2(e) into Q once before token loop so softmax uses single-instr exp2f!
    const float q_scale = INV_SQRT_128 * LOG2E_F;
    float q_bias = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q[i] *= q_scale;
        if constexpr (K_FMT == FMT_INT8) q_bias += q[i];
    }
    if constexpr (K_FMT == FMT_INT8) q_bias *= -1152.0f;

    // Split range [t_start, t_end)
    const int base_len = L / S;
    const int rem_len = L - base_len * S;
    const int t_start = split_id * base_len + (split_id < rem_len ? split_id : rem_len);
    const int t_end = t_start + base_len + (split_id < rem_len ? 1 : 0);
    const int t_rem_start = t_start + ((t_end - t_start) & ~15);

    const size_t kv_head_base = ((size_t)b * (size_t)H_KV + (size_t)h_kv) * (size_t)L;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    // 4-token tiled main loop (all 4 warps execute identical iteration counts; lazy alpha rescale + HALF2 V tile)
    #pragma unroll 1
    for (int t0 = t_start + warp_id * 4; t0 < t_rem_start; t0 += 16) {
        const size_t idx0 = kv_head_base + (size_t)t0;

        float ks0 = 1.0f, ks1 = 1.0f, ks2 = 1.0f, ks3 = 1.0f;
        if constexpr (K_FMT != FMT_BF16) {
            ks0 = __ldg(K_scale + idx0 + 0u);
            ks1 = __ldg(K_scale + idx0 + 1u);
            ks2 = __ldg(K_scale + idx0 + 2u);
            ks3 = __ldg(K_scale + idx0 + 3u);
        }
        float d0 = dev_k_dot16<K_FMT>(K_data, idx0 + 0u, sub, q, q_bias);
        float d1 = dev_k_dot16<K_FMT>(K_data, idx0 + 1u, sub, q, q_bias);
        float d2 = dev_k_dot16<K_FMT>(K_data, idx0 + 2u, sub, q, q_bias);
        float d3 = dev_k_dot16<K_FMT>(K_data, idx0 + 3u, sub, q, q_bias);

        float s0 = subwarp8_reduce_sum(d0) * ks0;
        float s1 = subwarp8_reduce_sum(d1) * ks1;
        float s2 = subwarp8_reduce_sum(d2) * ks2;
        float s3 = subwarp8_reduce_sum(d3) * ks3;

        float vs0 = 1.0f, vs1 = 1.0f, vs2 = 1.0f, vs3 = 1.0f;
        if constexpr (V_FMT != FMT_BF16) {
            vs0 = __ldg(V_scale + idx0 + 0u);
            vs1 = __ldg(V_scale + idx0 + 1u);
            vs2 = __ldg(V_scale + idx0 + 2u);
            vs3 = __ldg(V_scale + idx0 + 3u);
        }

        float m_tile = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        float m_new = fmaxf(m_run, m_tile);
        if (m_new > m_run) {
            float alpha = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
            l_run *= alpha;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] *= alpha;
            m_run = m_new;
        }
        float p0 = exp2f(s0 - m_run);
        float p1 = exp2f(s1 - m_run);
        float p2 = exp2f(s2 - m_run);
        float p3 = exp2f(s3 - m_run);
        l_run += (p0 + p1) + (p2 + p3);

        if constexpr (V_FMT == FMT_BF16) {
            dev_v_accum_bf16_f32(V_data, idx0 + 0u, sub, p0, acc);
            dev_v_accum_bf16_f32(V_data, idx0 + 1u, sub, p1, acc);
            dev_v_accum_bf16_f32(V_data, idx0 + 2u, sub, p2, acc);
            dev_v_accum_bf16_f32(V_data, idx0 + 3u, sub, p3, acc);
        } else {
            float pv0 = p0 * vs0, pv1 = p1 * vs1, pv2 = p2 * vs2, pv3 = p3 * vs3;
            float pv_max = fmaxf(fmaxf(pv0, pv1), fmaxf(pv2, pv3));
            float inv_pv = (pv_max > 0.0f) ? (1.0f / pv_max) : 0.0f;
            __half2 w0 = __float2half2_rn(pv0 * inv_pv);
            __half2 w1 = __float2half2_rn(pv1 * inv_pv);
            __half2 w2 = __float2half2_rn(pv2 * inv_pv);
            __half2 w3 = __float2half2_rn(pv3 * inv_pv);
            __half2 t_acc[8];
            dev_v_accum_h2<V_FMT, true>(V_data, idx0 + 0u, sub, w0, t_acc);
            dev_v_accum_h2<V_FMT, false>(V_data, idx0 + 1u, sub, w1, t_acc);
            dev_v_accum_h2<V_FMT, false>(V_data, idx0 + 2u, sub, w2, t_acc);
            dev_v_accum_h2<V_FMT, false>(V_data, idx0 + 3u, sub, w3, t_acc);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 fv = __half22float2(t_acc[j]);
                acc[2 * j + 0] = fmaf(pv_max, fv.x, acc[2 * j + 0]);
                acc[2 * j + 1] = fmaf(pv_max, fv.y, acc[2 * j + 1]);
            }
        }
    }

    // Scalar remainder loop for final 0..15 tokens (supports arbitrary non-multiple L)
    #pragma unroll 1
    for (int t = t_rem_start + warp_id; t < t_end; t += 4) {
        const size_t tok_idx = kv_head_base + (size_t)t;
        float ksc = (K_FMT == FMT_BF16) ? 1.0f : __ldg(K_scale + tok_idx);
        float dot = dev_k_dot16<K_FMT>(K_data, tok_idx, sub, q, q_bias);
        float s_log2 = subwarp8_reduce_sum(dot) * ksc;
        float m_new = fmaxf(m_run, s_log2);
        if (m_new > m_run) {
            float alpha = (l_run > 0.0f) ? exp2f(m_run - m_new) : 0.0f;
            l_run *= alpha;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] *= alpha;
            m_run = m_new;
        }
        float p = exp2f(s_log2 - m_run);
        l_run += p;
        if constexpr (V_FMT == FMT_BF16) {
            dev_v_accum_bf16_f32(V_data, tok_idx, sub, p, acc);
        } else {
            float pv = p * __ldg(V_scale + tok_idx);
            __half2 t_acc[8];
            dev_v_accum_h2<V_FMT, true>(V_data, tok_idx, sub, __float2half2_rn(1.0f), t_acc);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 fv = __half22float2(t_acc[j]);
                acc[2 * j + 0] = fmaf(pv, fv.x, acc[2 * j + 0]);
                acc[2 * j + 1] = fmaf(pv, fv.y, acc[2 * j + 1]);
            }
        }
    }

    // Single warp-merge via SMEM (zero racecheck hazards)
    __shared__ float sm_m[4][4];
    __shared__ float sm_l[4][4];
    __shared__ float sm_acc[4][4][128];

    if (sub == 0) {
        sm_m[warp_id][g] = m_run;
        sm_l[warp_id][g] = l_run;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        sm_acc[warp_id][g][sub * 16 + i] = acc[i];
    }
    __syncthreads();

    if (warp_id == 0) {
        float m0 = sm_m[0][g], m1 = sm_m[1][g], m2 = sm_m[2][g], m3 = sm_m[3][g];
        float l0 = sm_l[0][g], l1 = sm_l[1][g], l2 = sm_l[2][g], l3 = sm_l[3][g];
        float m_tot = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        float w0 = (l0 > 0.0f) ? exp2f(m0 - m_tot) : 0.0f;
        float w1 = (l1 > 0.0f) ? exp2f(m1 - m_tot) : 0.0f;
        float w2 = (l2 > 0.0f) ? exp2f(m2 - m_tot) : 0.0f;
        float w3 = (l3 > 0.0f) ? exp2f(m3 - m_tot) : 0.0f;
        float l_tot = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;

        size_t out_slot = ((size_t)b * (size_t)H_Q + (size_t)h_q) * (size_t)S + (size_t)split_id;
        if (sub == 0) {
            partial_m[out_slot] = m_tot;
            partial_l[out_slot] = l_tot;
        }
        float4* dst4 = reinterpret_cast<float4*>(partial_o + out_slot * 128u + (size_t)sub * 16u);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d0 = sub * 16 + c * 4;
            float r0 = sm_acc[0][g][d0 + 0] * w0 + sm_acc[1][g][d0 + 0] * w1 +
                       sm_acc[2][g][d0 + 0] * w2 + sm_acc[3][g][d0 + 0] * w3;
            float r1 = sm_acc[0][g][d0 + 1] * w0 + sm_acc[1][g][d0 + 1] * w1 +
                       sm_acc[2][g][d0 + 1] * w2 + sm_acc[3][g][d0 + 1] * w3;
            float r2 = sm_acc[0][g][d0 + 2] * w0 + sm_acc[1][g][d0 + 2] * w1 +
                       sm_acc[2][g][d0 + 2] * w2 + sm_acc[3][g][d0 + 2] * w3;
            float r3 = sm_acc[0][g][d0 + 3] * w0 + sm_acc[1][g][d0 + 3] * w1 +
                       sm_acc[2][g][d0 + 3] * w2 + sm_acc[3][g][d0 + 3] * w3;
            dst4[c] = make_float4(r0, r1, r2, r3);
        }
    }
}

template <bool UNROTATE_O, bool WRITE_BF16>
__global__ void __launch_bounds__(128) k_flashdecode_combine(
    const float* __restrict__ partial_m,  // [B, H_Q, S]
    const float* __restrict__ partial_l,  // [B, H_Q, S]
    const float* __restrict__ partial_o,  // [B, H_Q, S, 128]
    float* __restrict__ O_f32,            // [B, H_Q, 128] (may be null if WRITE_BF16)
    __nv_bfloat16* __restrict__ O_bf16,   // [B, H_Q, 128] (may be null if !WRITE_BF16)
    int S
) {
    const int h_q = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int sub = lane & 7;
    const int wid = warp_id * 4 + g; // 0..15 parallel split-workers per query head

    const size_t base_slot = ((size_t)b * (size_t)H_Q + (size_t)h_q) * (size_t)S;

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float o[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.0f;

    for (int s = wid; s < S; s += 16) {
        size_t slot = base_slot + (size_t)s;
        float ls = __ldg(partial_l + slot);
        if (ls > 0.0f) {
            float ms = __ldg(partial_m + slot);
            float m_new = fmaxf(m_loc, ms);
            float alpha = (l_loc > 0.0f) ? exp2f(m_loc - m_new) : 0.0f;
            float w = exp2f(ms - m_new);
            l_loc = fmaf(l_loc, alpha, ls * w);
            m_loc = m_new;
            const float4* p4 = reinterpret_cast<const float4*>(partial_o + slot * 128u + (size_t)sub * 16u);
            float4 v0 = __ldg(p4), v1 = __ldg(p4 + 1), v2 = __ldg(p4 + 2), v3 = __ldg(p4 + 3);
            o[0] = fmaf(o[0], alpha, v0.x * w); o[1] = fmaf(o[1], alpha, v0.y * w);
            o[2] = fmaf(o[2], alpha, v0.z * w); o[3] = fmaf(o[3], alpha, v0.w * w);
            o[4] = fmaf(o[4], alpha, v1.x * w); o[5] = fmaf(o[5], alpha, v1.y * w);
            o[6] = fmaf(o[6], alpha, v1.z * w); o[7] = fmaf(o[7], alpha, v1.w * w);
            o[8] = fmaf(o[8], alpha, v2.x * w); o[9] = fmaf(o[9], alpha, v2.y * w);
            o[10] = fmaf(o[10], alpha, v2.z * w); o[11] = fmaf(o[11], alpha, v2.w * w);
            o[12] = fmaf(o[12], alpha, v3.x * w); o[13] = fmaf(o[13], alpha, v3.y * w);
            o[14] = fmaf(o[14], alpha, v3.z * w); o[15] = fmaf(o[15], alpha, v3.w * w);
        }
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_o[16][128];
    if (sub == 0) {
        sm_m[wid] = m_loc;
        sm_l[wid] = l_loc;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        sm_o[wid][sub * 16 + i] = o[i];
    }
    __syncthreads();

    if (warp_id == 0) {
        float m_tot = -1e30f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (sm_l[k] > 0.0f) m_tot = fmaxf(m_tot, sm_m[k]);
        }
        float l_tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float lk = sm_l[k];
            if (lk > 0.0f) {
                float wk = exp2f(sm_m[k] - m_tot);
                l_tot += lk * wk;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    o[i] = fmaf(sm_o[k][sub * 16 + i], wk, o[i]);
                }
            }
        }
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) o[i] *= inv_l;

        if constexpr (UNROTATE_O) {
            subwarp8_fwht128_inplace(o, sub);
        }

        if (g == 0) {
            size_t out_off = ((size_t)b * (size_t)H_Q + (size_t)h_q) * 128u + (size_t)sub * 16u;
            if constexpr (WRITE_BF16) {
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(O_bf16 + out_off);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst2[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
                }
            } else {
                float4* dst4 = reinterpret_cast<float4*>(O_f32 + out_off);
                dst4[0] = make_float4(o[0], o[1], o[2], o[3]);
                dst4[1] = make_float4(o[4], o[5], o[6], o[7]);
                dst4[2] = make_float4(o[8], o[9], o[10], o[11]);
                dst4[3] = make_float4(o[12], o[13], o[14], o[15]);
            }
        }
    }
}

// ============================================================================
// Independent FP64 Reference Oracle Kernels (Zero Shared Code with Fast Kernels)
// ============================================================================
__device__ __forceinline__ double sw_deq_elem(const void* data, const float* scale,
                                              size_t tok_idx, int d, int fmt) {
    if (fmt == FMT_BF16) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(data);
        return (double)__bfloat162float(p[tok_idx * 128u + (size_t)d]);
    } else if (fmt == FMT_INT8) {
        const int8_t* p = reinterpret_cast<const int8_t*>(data);
        return (double)p[tok_idx * 128u + (size_t)d] * (double)scale[tok_idx];
    } else if (fmt == FMT_FP8) {
        const __nv_fp8_e4m3* p = reinterpret_cast<const __nv_fp8_e4m3*>(data);
        return (double)(float)p[tok_idx * 128u + (size_t)d] * (double)scale[tok_idx];
    } else {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
        uint8_t byte = p[tok_idx * 64u + (size_t)(d >> 1)];
        uint8_t nib = (d & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
        return (double)sw_e2m1_nibble_to_float(nib) * (double)scale[tok_idx];
    }
}

__device__ __forceinline__ void sw_fwht128_f64(double x[128]) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double u = x[i + j];
                double v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    double inv = 1.0 / sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

// Computes exact FP64 attention output & full logit/probability diagnostics against FP64 ground truth
// 1 CTA (128 threads) per (b, h_q) head -> parallel across L tokens
__global__ void k_eval_attn_quality_f64(
    const float* __restrict__ Q_ref,      // [B, H_Q, 128]
    const float* __restrict__ K_ref,      // [B, H_KV, L, 128]
    const float* __restrict__ V_ref,      // [B, H_KV, L, 128]
    const void* __restrict__ K_arm,       // quantized K (or null if ref_only)
    const float* __restrict__ K_arm_sc,
    const void* __restrict__ V_arm,
    const float* __restrict__ V_arm_sc,
    int k_fmt, int v_fmt, int rot_qk, int rot_v,
    int L,
    int* __restrict__ out_top1_flip,      // [B * H_Q]
    double* __restrict__ out_l1,          // [B * H_Q]
    double* __restrict__ out_kl,          // [B * H_Q]
    double* __restrict__ out_mse,         // [B * H_Q]
    double* __restrict__ out_ref_norm2,   // [B * H_Q]
    float* __restrict__ out_o_arm_f32     // [B * H_Q, 128] (optional, for exact kernel parity check)
) {
    const int head_id = (int)blockIdx.x; // b * H_Q + h_q
    const int b = head_id / H_Q;
    const int h_q = head_id - b * H_Q;
    const int h_kv = h_q / GQA_G;
    const int tid = threadIdx.x; // 0..127

    __shared__ double sm_q_ref[128];
    __shared__ double sm_q_arm[128];
    __shared__ double sm_red[128];
    __shared__ int sm_idx[128];

    sm_q_ref[tid] = (double)Q_ref[(size_t)head_id * 128u + (size_t)tid];
    sm_q_arm[tid] = sm_q_ref[tid];
    __syncthreads();

    if (rot_qk && tid == 0) {
        sw_fwht128_f64(sm_q_arm);
    }
    __syncthreads();

    const size_t kv_base = ((size_t)b * (size_t)H_KV + (size_t)h_kv) * (size_t)L;
    const double inv_sd = 1.0 / sqrt(128.0);

    // Pass 1: find max logit and argmax for ref and arm
    double lmax_ref = -1e300, lmax_arm = -1e300;
    int arg_ref = -1, arg_arm = -1;
    for (int t = tid; t < L; t += 128) {
        size_t tok = kv_base + (size_t)t;
        const float* kr = K_ref + tok * 128u;
        double dr = 0.0, da = 0.0;
        for (int d = 0; d < 128; ++d) {
            dr += sm_q_ref[d] * (double)kr[d];
            if (K_arm) da += sm_q_arm[d] * sw_deq_elem(K_arm, K_arm_sc, tok, d, k_fmt);
        }
        dr *= inv_sd;
        da *= inv_sd;
        if (dr > lmax_ref) { lmax_ref = dr; arg_ref = t; }
        if (K_arm && da > lmax_arm) { lmax_arm = da; arg_arm = t; }
    }

    // Reduce max + argmax for ref
    sm_red[tid] = lmax_ref;
    sm_idx[tid] = arg_ref;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (sm_red[tid + stride] > sm_red[tid] ||
                (sm_red[tid + stride] == sm_red[tid] && sm_idx[tid + stride] < sm_idx[tid])) {
                sm_red[tid] = sm_red[tid + stride];
                sm_idx[tid] = sm_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    double max_ref = sm_red[0];
    int top1_ref = sm_idx[0];
    __syncthreads();

    // Reduce max + argmax for arm
    sm_red[tid] = lmax_arm;
    sm_idx[tid] = arg_arm;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (sm_red[tid + stride] > sm_red[tid] ||
                (sm_red[tid + stride] == sm_red[tid] && sm_idx[tid + stride] < sm_idx[tid])) {
                sm_red[tid] = sm_red[tid + stride];
                sm_idx[tid] = sm_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    double max_arm = sm_red[0];
    int top1_arm = sm_idx[0];
    __syncthreads();

    // Pass 2: sum exp for ref and arm
    double lsum_ref = 0.0, lsum_arm = 0.0;
    for (int t = tid; t < L; t += 128) {
        size_t tok = kv_base + (size_t)t;
        const float* kr = K_ref + tok * 128u;
        double dr = 0.0, da = 0.0;
        for (int d = 0; d < 128; ++d) {
            dr += sm_q_ref[d] * (double)kr[d];
            if (K_arm) da += sm_q_arm[d] * sw_deq_elem(K_arm, K_arm_sc, tok, d, k_fmt);
        }
        lsum_ref += exp(dr * inv_sd - max_ref);
        if (K_arm) lsum_arm += exp(da * inv_sd - max_arm);
    }

    sm_red[tid] = lsum_ref;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) sm_red[tid] += sm_red[tid + stride];
        __syncthreads();
    }
    double sum_ref = sm_red[0];
    __syncthreads();

    sm_red[tid] = lsum_arm;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) sm_red[tid] += sm_red[tid + stride];
        __syncthreads();
    }
    double sum_arm = sm_red[0];
    __syncthreads();

    // Pass 3: compute L1, KL, and output vectors o_ref[128], o_arm[128]
    __shared__ double sm_o_ref[128];
    __shared__ double sm_o_arm[128];
    sm_o_ref[tid] = 0.0;
    sm_o_arm[tid] = 0.0;
    __syncthreads();

    double log_z_ref = log(sum_ref);
    double log_z_arm = (K_arm && sum_arm > 0.0) ? log(sum_arm) : 0.0;
    double loc_l1 = 0.0, loc_kl = 0.0;

    // Parallelize output accumulation cleanly across tid=d (each thread accumulates its dim d over all L!)
    // Wait: computing dot products 128x would be wasteful, so batch 64 tokens at a time in SMEM!
    __shared__ double sm_pr[128];
    __shared__ double sm_pa[128];
    double o_ref_d = 0.0;
    double o_arm_d = 0.0;

    for (int t0 = 0; t0 < L; t0 += 128) {
        int t = t0 + tid;
        double pr = 0.0, pa = 0.0;
        if (t < L) {
            size_t tok = kv_base + (size_t)t;
            const float* kr = K_ref + tok * 128u;
            double dr = 0.0, da = 0.0;
            for (int d = 0; d < 128; ++d) {
                dr += sm_q_ref[d] * (double)kr[d];
                if (K_arm) da += sm_q_arm[d] * sw_deq_elem(K_arm, K_arm_sc, tok, d, k_fmt);
            }
            double log_pr = (dr * inv_sd - max_ref) - log_z_ref;
            pr = exp(log_pr);
            if (K_arm) {
                double log_pa = (da * inv_sd - max_arm) - log_z_arm;
                pa = exp(log_pa);
                loc_l1 += fabs(pr - pa);
                if (pr > 1e-300) {
                    loc_kl += pr * (log_pr - log_pa);
                }
            }
        }
        sm_pr[tid] = pr;
        sm_pa[tid] = pa;
        __syncthreads();

        int cnt = min(128, L - t0);
        for (int j = 0; j < cnt; ++j) {
            size_t tok = kv_base + (size_t)(t0 + j);
            o_ref_d += sm_pr[j] * (double)V_ref[tok * 128u + (size_t)tid];
            if (V_arm) {
                o_arm_d += sm_pa[j] * sw_deq_elem(V_arm, V_arm_sc, tok, tid, v_fmt);
            }
        }
        __syncthreads();
    }

    sm_o_ref[tid] = o_ref_d;
    sm_o_arm[tid] = o_arm_d;
    __syncthreads();

    if (rot_v && tid == 0) {
        sw_fwht128_f64(sm_o_arm);
    }
    __syncthreads();

    if (out_o_arm_f32 && K_arm) {
        out_o_arm_f32[(size_t)head_id * 128u + (size_t)tid] = (float)sm_o_arm[tid];
    }

    // Reduce loc_l1, loc_kl, and output MSE
    sm_red[tid] = loc_l1;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) sm_red[tid] += sm_red[tid + stride];
        __syncthreads();
    }
    double tot_l1 = sm_red[0];
    __syncthreads();

    sm_red[tid] = loc_kl;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) sm_red[tid] += sm_red[tid + stride];
        __syncthreads();
    }
    double tot_kl = fmax(0.0, sm_red[0]);
    __syncthreads();

    double diff = sm_o_arm[tid] - sm_o_ref[tid];
    sm_red[tid] = diff * diff;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) sm_red[tid] += sm_red[tid + stride];
        __syncthreads();
    }
    double tot_sq = sm_red[0];
    __syncthreads();

    sm_red[tid] = sm_o_ref[tid] * sm_o_ref[tid];
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) sm_red[tid] += sm_red[tid + stride];
        __syncthreads();
    }
    double tot_ref2 = sm_red[0];

    if (tid == 0) {
        out_top1_flip[head_id] = (top1_arm != top1_ref) ? 1 : 0;
        out_l1[head_id] = tot_l1;
        out_kl[head_id] = tot_kl;
        out_mse[head_id] = tot_sq / 128.0;
        out_ref_norm2[head_id] = tot_ref2 / 128.0;
    }
}

// ============================================================================
// Deterministic Synthetic Realistic LLM Attention Distribution Generators
//   dist_id 0: spiky_sink (4 sink tokens + 3 persistent 22x K outlier ch + 2 18x V outlier ch)
//   dist_id 1: needle_in_haystack (deep needle + near-tie distractor + 25x K & 20x V outlier ch)
//   dist_id 2: heavy_tailed_outlier (heavy-tailed cubed-normal + sparse 18x spikes + subnormal V)
// ============================================================================
__global__ void k_gen_qkv_dist(
    float* __restrict__ Q, // [B, H_Q, 128]
    float* __restrict__ K, // [B, H_KV, L, 128]
    float* __restrict__ V, // [B, H_KV, L, 128]
    int B, int L, int dist_id, uint64_t seed
) {
    // Generate Q
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t q_pairs = ((size_t)B * (size_t)H_Q * 128u) >> 1;
    for (size_t qid = tid; qid < q_pairs; qid += (size_t)gridDim.x * (size_t)blockDim.x) {
        uint64_t st = seed ^ (qid * 0x9e3779b97f4a7c15ULL + 0x101u);
        uint64_t u0 = splitmix64_step(st);
        uint64_t u1 = splitmix64_step(st);
        float z1 = 0.0f;
        float z0 = u64_to_normal_pair(u0, u1, z1) * 0.8f;
        z1 *= 0.8f;
        int d0 = (int)((qid * 2u) & 127u);
        int d1 = d0 + 1;
        if (dist_id == 0) {
            if (d0 == 3 || d0 == 41 || d0 == 97) z0 *= 1.8f;
            if (d1 == 3 || d1 == 41 || d1 == 97) z1 *= 1.8f;
        } else if (dist_id == 1) {
            if (d0 == 11 || d0 == 64) z0 *= 1.5f;
            if (d1 == 11 || d1 == 64) z1 *= 1.5f;
        }
        Q[qid * 2u + 0u] = z0;
        Q[qid * 2u + 1u] = z1;
    }

    // Generate K and V
    size_t kv_pairs = ((size_t)B * (size_t)H_KV * (size_t)L * 128u) >> 1;
    for (size_t idx = tid; idx < kv_pairs; idx += (size_t)gridDim.x * (size_t)blockDim.x) {
        size_t elem0 = idx * 2u;
        size_t tok = elem0 >> 7;
        int d0 = (int)(elem0 & 127u);
        int d1 = d0 + 1;
        int t = (int)(tok % (size_t)L);

        uint64_t stk = seed ^ (idx * 0xbf58476d1ce4e5b9ULL + 0x202u);
        float kz1 = 0.0f;
        float kz0 = u64_to_normal_pair(splitmix64_step(stk), splitmix64_step(stk), kz1);

        uint64_t stv = seed ^ (idx * 0x94d049bb133111ebULL + 0x303u);
        float vz1 = 0.0f;
        float vz0 = u64_to_normal_pair(splitmix64_step(stv), splitmix64_step(stv), vz1);

        float k0 = kz0 * 0.8f, k1 = kz1 * 0.8f;
        float v0 = vz0 * 0.8f, v1 = vz1 * 0.8f;

        if (dist_id == 0) {
            // spiky_sink
            if (d0 == 3 || d0 == 41 || d0 == 97) k0 *= 22.0f;
            if (d1 == 3 || d1 == 41 || d1 == 97) k1 *= 22.0f;
            if (t < 4) { k0 *= 3.5f; k1 *= 3.5f; }
            if (d0 == 7 || d0 == 83) v0 *= 18.0f;
            if (d1 == 7 || d1 == 83) v1 *= 18.0f;
        } else if (dist_id == 1) {
            // needle_in_haystack (base outliers; needle & distractor injected in follow-up pass)
            if (d0 == 11 || d0 == 64) k0 *= 25.0f;
            if (d1 == 11 || d1 == 64) k1 *= 25.0f;
            if (d0 == 19 || d0 == 105) v0 *= 20.0f;
            if (d1 == 19 || d1 == 105) v1 *= 20.0f;
        } else {
            // heavy_tailed_outlier: cubed-Gaussian heavy tails + sparse 18x spikes
            k0 = 0.35f * kz0 + 0.14f * kz0 * kz0 * kz0;
            k1 = 0.35f * kz1 + 0.14f * kz1 * kz1 * kz1;
            v0 = 0.35f * vz0 + 0.14f * vz0 * vz0 * vz0;
            v1 = 0.35f * vz1 + 0.14f * vz1 * vz1 * vz1;
            if (u64_to_unit_f32(splitmix64_step(stk)) < 0.018f) k0 *= 18.0f;
            if (u64_to_unit_f32(splitmix64_step(stk)) < 0.018f) k1 *= 18.0f;
            if (u64_to_unit_f32(splitmix64_step(stv)) < 0.018f) v0 *= 18.0f;
            if (u64_to_unit_f32(splitmix64_step(stv)) < 0.018f) v1 *= 18.0f;
        }
        K[elem0 + 0u] = k0;
        K[elem0 + 1u] = k1;
        V[elem0 + 0u] = v0;
        V[elem0 + 1u] = v1;
    }
}

__global__ void k_inject_needle(
    const float* __restrict__ Q,
    float* __restrict__ K,
    int B, int L
) {
    int bh_kv = (int)blockIdx.x;
    int d = (int)threadIdx.x; // 0..127
    if (bh_kv >= B * H_KV) return;
    int b = bh_kv / H_KV;
    int h_kv = bh_kv - b * H_KV;

    // Average normalized direction of the 4 GQA query heads sharing h_kv
    float qdir = 0.0f;
    for (int g = 0; g < GQA_G; ++g) {
        int h_q = h_kv * GQA_G + g;
        qdir += Q[((size_t)b * (size_t)H_Q + (size_t)h_q) * 128u + (size_t)d];
    }
    qdir *= 0.25f;

    __shared__ float sm_n2[128];
    sm_n2[d] = qdir * qdir;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (d < stride) sm_n2[d] += sm_n2[d + stride];
        __syncthreads();
    }
    float inv_norm = rsqrtf(sm_n2[0] + 1e-8f);
    float u = qdir * inv_norm;

    // Deep needle token & near-tie distractor token (narrow Wilkinson margin ~ 1.0 logit unit)
    int t_needle = (int)((int64_t)L * 65 / 100) + (bh_kv % 17);
    int t_dist = (int)((int64_t)L * 35 / 100) + (bh_kv % 13);
    size_t base = (size_t)bh_kv * (size_t)L;
    // Scale u by 18.0 for needle vs 16.8 for distractor so needle sits cleanly above noise with tight margin
    K[(base + (size_t)t_needle) * 128u + (size_t)d] += 18.0f * u;
    K[(base + (size_t)t_dist) * 128u + (size_t)d] += 16.8f * u;
}

// ============================================================================
// Joint1b x 4/6 Dual-Projection Weight Quantization, Packing & GEMV/TC Kernels
//   - SIMT B=1 (zero-spill, 0 inner-loop FWHT)
//   - TC HMMA.16816 B=8, 16 (3-stage/2-stage cp.async, XOR-swizzled SMEM, 0 spills)
// ============================================================================
struct Quant46Result {
    uint16_t q16;
    uint8_t sc_u8;
    float sse;
    bool sel4;
};

__device__ __forceinline__ Quant46Result quant46_reg4(
    float a0, float a1, float a2, float a3, float gs
) {
    float amax = block16_reduce_amax4(a0, a1, a2, a3);
    float inv_g6 = (gs > 0.0f) ? __fdiv_rn(1.0f, __fmul_rn(6.0f, gs)) : 0.0f;
    float inv_g4 = (gs > 0.0f) ? __fdiv_rn(1.0f, __fmul_rn(4.0f, gs)) : 0.0f;

    uint8_t sc6_u8 = dev_float_to_ue4m3(__fmul_rn(amax, inv_g6));
    float sc6 = __fmul_rn(dev_ue4m3_to_float(sc6_u8), gs);
    float inv6 = (sc6 > 0.0f) ? __fdiv_rn(1.0f, sc6) : 0.0f;
    uint8_t b0_6 = dev_pack_e2m1x2(__fmul_rn(a0, inv6), __fmul_rn(a1, inv6));
    uint8_t b1_6 = dev_pack_e2m1x2(__fmul_rn(a2, inv6), __fmul_rn(a3, inv6));
    float2 d01_6 = dev_unpack_e2m1x2(b0_6);
    float2 d23_6 = dev_unpack_e2m1x2(b1_6);
    float e0_6 = __fsub_rn(__fmul_rn(d01_6.x, sc6), a0);
    float e1_6 = __fsub_rn(__fmul_rn(d01_6.y, sc6), a1);
    float e2_6 = __fsub_rn(__fmul_rn(d23_6.x, sc6), a2);
    float e3_6 = __fsub_rn(__fmul_rn(d23_6.y, sc6), a3);
    float sse6 = block16_reduce_sum4(e0_6 * e0_6, e1_6 * e1_6, e2_6 * e2_6, e3_6 * e3_6);

    uint8_t sc4_u8 = dev_float_to_ue4m3(__fmul_rn(amax, inv_g4));
    float sc4 = __fmul_rn(dev_ue4m3_to_float(sc4_u8), gs);
    float inv4 = (sc4 > 0.0f) ? __fdiv_rn(1.0f, sc4) : 0.0f;
    uint8_t b0_4 = dev_pack_e2m1x2(__fmul_rn(a0, inv4), __fmul_rn(a1, inv4));
    uint8_t b1_4 = dev_pack_e2m1x2(__fmul_rn(a2, inv4), __fmul_rn(a3, inv4));
    float2 d01_4 = dev_unpack_e2m1x2(b0_4);
    float2 d23_4 = dev_unpack_e2m1x2(b1_4);
    float e0_4 = __fsub_rn(__fmul_rn(d01_4.x, sc4), a0);
    float e1_4 = __fsub_rn(__fmul_rn(d01_4.y, sc4), a1);
    float e2_4 = __fsub_rn(__fmul_rn(d23_4.x, sc4), a2);
    float e3_4 = __fsub_rn(__fmul_rn(d23_4.y, sc4), a3);
    float sse4 = block16_reduce_sum4(e0_4 * e0_4, e1_4 * e1_4, e2_4 * e2_4, e3_4 * e3_4);

    bool sel4 = (sse4 < sse6);
    Quant46Result res;
    res.q16 = sel4 ? ((uint16_t)b0_4 | ((uint16_t)b1_4 << 8))
                   : ((uint16_t)b0_6 | ((uint16_t)b1_6 << 8));
    res.sc_u8 = sel4 ? sc4_u8 : sc6_u8;
    res.sse = sel4 ? sse4 : sse6;
    res.sel4 = sel4;
    return res;
}

__global__ void k_init_mixed_weights_and_bf16(
    float* __restrict__ W_fp32,
    __nv_bfloat16* __restrict__ W_bf16,
    int64_t n_blocks,
    uint64_t seed
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int sub = threadIdx.x & 3;
    if (blk >= n_blocks) return;

    uint64_t st = seed ^ ((uint64_t)blk * 0x9e3779b97f4a7c15ULL + (uint64_t)sub * 0xbf58476d1ce4e5b9ULL);
    int mode = (int)(blk & 3);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float u = u64_to_unit_f32(splitmix64_step(st)) * 2.0f - 1.0f;
        float u2 = u64_to_unit_f32(splitmix64_step(st)) * 2.0f - 1.0f;
        float g = (u + u2) * 0.5f;
        if (mode == 0) v[i] = 0.04f * g;
        else if (mode == 1) v[i] = 0.05f + 0.025f * g;
        else if (mode == 2) v[i] = ((sub == 0 && i == 0) ? 0.35f : 0.02f * g);
        else v[i] = -0.04f + 0.03f * g * g * g;
    }
    reinterpret_cast<float4*>(W_fp32)[tid] = make_float4(v[0], v[1], v[2], v[3]);
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(W_bf16) + tid * 2;
    dst2[0] = __floats2bfloat162_rn(v[0], v[1]);
    dst2[1] = __floats2bfloat162_rn(v[2], v[3]);
}

__global__ void k_quant_joint1b46_nvfp4(
    const float* __restrict__ W,
    uint8_t* __restrict__ Q,
    uint8_t* __restrict__ S,
    uint16_t* __restrict__ MU_FP16,
    uint8_t* __restrict__ GATE_BITS,
    float gs_raw_46,
    float gs_mc_46,
    int64_t n_blocks
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
    int64_t warp_global = tid >> 5;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(W)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    Quant46Result r_raw = quant46_reg4(v.x, v.y, v.z, v.w, gs_raw_46);

    float mu_raw = __fmul_rn(block16_reduce_sum4(v.x, v.y, v.z, v.w), 0.0625f);
    uint16_t mu_h = dev_float_to_fp16(mu_raw);
    float mu_f = dev_fp16_to_float(mu_h);

    float h0 = __fsub_rn(v.x, mu_f);
    float h1 = __fsub_rn(v.y, mu_f);
    float h2 = __fsub_rn(v.z, mu_f);
    float h3 = __fsub_rn(v.w, mu_f);
    warp4_fwht16_inplace(h0, h1, h2, h3, sub);

    float h0_dc_sq = (sub == 0) ? __fmul_rn(h0, h0) : 0.0f;
    if (sub == 0) h0 = 0.0f;
    float dc_err = __shfl_sync(0xffffffffu, h0_dc_sq, lane & ~3);

    Quant46Result r_mc = quant46_reg4(h0, h1, h2, h3, gs_mc_46);
    bool gate = (__fadd_rn(r_mc.sse, dc_err) < r_raw.sse);
    uint16_t q_out = gate ? r_mc.q16 : r_raw.q16;
    uint8_t sc_out = gate ? r_mc.sc_u8 : r_raw.sc_u8;

    uint32_t gmask = __ballot_sync(0xffffffffu, gate ? 1 : 0);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = q_out;
        if (sub == 0) {
            S[blk] = sc_out;
            MU_FP16[blk] = gate ? mu_h : (uint16_t)0u;
        }
        if (lane == 0) GATE_BITS[warp_global] = pack_warp8_byte(gmask);
    }
}

__global__ void k_pack_joint1b46_tc(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    uint8_t* __restrict__ Q_tc,
    uint8_t* __restrict__ S_tc,
    uint16_t* __restrict__ MU_tc,
    uint8_t* __restrict__ G_tc,
    int N, int K
) {
    int n_b64 = N >> 6;
    int k_tiles = K >> 6;
    int K_b = K >> 4;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total_rows = (size_t)n_b64 * (size_t)k_tiles * 64u;
    if (idx >= total_rows) return;
    int r = (int)(idx & 63u);
    size_t tile_idx = idx >> 6;
    int b64 = (int)(tile_idx / (size_t)k_tiles);
    int tile = (int)(tile_idx - (size_t)b64 * (size_t)k_tiles);
    int grow = b64 * 64 + r;
    int sw = (r >> 2) & 1;
    const uint4* qsrc = reinterpret_cast<const uint4*>(Q + (size_t)grow * (size_t)(K >> 1) + (size_t)tile * 32u);
    uint4* qdst = reinterpret_cast<uint4*>(Q_tc + tile_idx * 2048u + (size_t)r * 32u);
    qdst[0 ^ sw] = qsrc[0];
    qdst[1 ^ sw] = qsrc[1];
    uint32_t s4 = *reinterpret_cast<const uint32_t*>(S + (size_t)grow * (size_t)K_b + (size_t)tile * 4u);
    *reinterpret_cast<uint32_t*>(S_tc + tile_idx * 256u + (size_t)r * 4u) = s4;
    uint2 m4 = *reinterpret_cast<const uint2*>(MU_FP16 + (size_t)grow * (size_t)K_b + (size_t)tile * 4u);
    *reinterpret_cast<uint2*>(MU_tc + tile_idx * 256u + (size_t)r * 4u) = m4;
    if ((r & 1) == 0) {
        int64_t blk0 = (int64_t)grow * (int64_t)K_b + (int64_t)tile * 4;
        int64_t blk1 = (int64_t)(grow + 1) * (int64_t)K_b + (int64_t)tile * 4;
        uint8_t n0 = (GATE_BITS[blk0 >> 3] >> (blk0 & 7)) & 0xFu;
        uint8_t n1 = (GATE_BITS[blk1 >> 3] >> (blk1 & 7)) & 0xFu;
        G_tc[tile_idx * 32u + (size_t)(r >> 1)] = (uint8_t)(n0 | (n1 << 4));
    }
}

__global__ void k_dequant_joint1b46_nvfp4(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    float* __restrict__ OUT,
    float gs_raw_46,
    float gs_mc_46,
    int64_t n_blocks
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);

    bool gate = false;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, mu = 0.f;
    if (valid) {
        gate = (((GATE_BITS[blk >> 3] >> (blk & 7)) & 1u) != 0u);
        float sc = __fmul_rn(dev_ue4m3_to_float(S[blk]), gate ? gs_mc_46 : gs_raw_46);
        mu = gate ? dev_fp16_to_float(MU_FP16[blk]) : 0.0f;
        uint16_t p2 = reinterpret_cast<const uint16_t*>(Q)[tid];
        float2 v01 = dev_unpack_e2m1x2((uint8_t)(p2 & 0xFFu));
        float2 v23 = dev_unpack_e2m1x2((uint8_t)((p2 >> 8) & 0xFFu));
        r0 = __fmul_rn(v01.x, sc);
        r1 = __fmul_rn(v01.y, sc);
        r2 = __fmul_rn(v23.x, sc);
        r3 = __fmul_rn(v23.y, sc);
    }
    uint32_t gmask = __ballot_sync(0xffffffffu, gate ? 1 : 0);
    if (gmask != 0u) {
        float h0 = r0, h1 = r1, h2 = r2, h3 = r3;
        warp4_fwht16_inplace(h0, h1, h2, h3, sub);
        if (gate) {
            r0 = __fadd_rn(h0, mu);
            r1 = __fadd_rn(h1, mu);
            r2 = __fadd_rn(h2, mu);
            r3 = __fadd_rn(h3, mu);
        }
    }
    if (valid) reinterpret_cast<float4*>(OUT)[tid] = make_float4(r0, r1, r2, r3);
}

__global__ void k_gemm_fp64_ref(
    const float* __restrict__ W_deq,
    const __nv_bfloat16* __restrict__ X_bf16,
    double* __restrict__ Y_f64,
    int N, int K, int B
) {
    int row = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (row >= N) return;
    const float* wr = W_deq + (size_t)row * (size_t)K;
    for (int t = 0; t < B; ++t) {
        const __nv_bfloat16* xt = X_bf16 + (size_t)t * (size_t)K;
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            acc += (double)wr[k] * (double)__bfloat162float(xt[k]);
        }
        Y_f64[(size_t)t * (size_t)N + (size_t)row] = acc;
    }
}

__global__ void k_pretransform_x_dual_simt(
    const __nv_bfloat16* __restrict__ X_bf16,
    __half* __restrict__ X_raw_h2,
    __half* __restrict__ X_fwht_h2,
    float* __restrict__ X_sum,
    int B, int K
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int K_b = K >> 4;
    int total_blocks = B * K_b;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < total_blocks);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    size_t out_blk = 0;
    if (valid) {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X_bf16) + (size_t)tid * 2;
        float2 f01 = __bfloat1622float2(x2[0]);
        float2 f23 = __bfloat1622float2(x2[1]);
        a0 = f01.x; a1 = f01.y; a2 = f23.x; a3 = f23.y;
        int t = blk / K_b;
        int kb = blk - t * K_b;
        out_blk = (size_t)kb * (size_t)B + (size_t)t;
        reinterpret_cast<uint2*>(X_raw_h2)[out_blk * 4u + (size_t)sub] =
            dev_pack_f4_to_h2x2(a0, a1, a2, a3);
    }
    float s = block16_reduce_sum4(a0, a1, a2, a3);
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);
    if (valid) {
        reinterpret_cast<uint2*>(X_fwht_h2)[out_blk * 4u + (size_t)sub] =
            dev_pack_f4_to_h2x2(a0, a1, a2, a3);
        if (sub == 0) X_sum[out_blk] = s;
    }
}

__global__ void k_pretransform_x_dual_tc(
    const __nv_bfloat16* __restrict__ X_bf16,
    __half* __restrict__ X_raw_tc,
    __half* __restrict__ X_fwht_tc,
    float* __restrict__ X_sum,
    float gs_raw_ratio,
    float gs_mc_ratio,
    float inv_gs_ref,
    int B, int K
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int K_b = K >> 4;
    int total_blocks = B * K_b;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < total_blocks);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    size_t sum_idx = 0;
    if (valid) {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X_bf16) + (size_t)tid * 2;
        float2 f01 = __bfloat1622float2(x2[0]);
        float2 f23 = __bfloat1622float2(x2[1]);
        a0 = f01.x; a1 = f01.y; a2 = f23.x; a3 = f23.y;
        reinterpret_cast<uint2*>(X_raw_tc)[tid] = dev_pack_f4_to_h2x2(
            a0 * gs_raw_ratio, a1 * gs_raw_ratio, a2 * gs_raw_ratio, a3 * gs_raw_ratio);
        int t = blk / K_b;
        int kb = blk - t * K_b;
        sum_idx = (size_t)kb * (size_t)B + (size_t)t;
    }
    float s = block16_reduce_sum4(a0, a1, a2, a3);
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);
    if (valid) {
        reinterpret_cast<uint2*>(X_fwht_tc)[tid] = dev_pack_f4_to_h2x2(
            a0 * gs_mc_ratio, a1 * gs_mc_ratio, a2 * gs_mc_ratio, a3 * gs_mc_ratio);
        if (sub == 0) X_sum[sum_idx] = s * inv_gs_ref;
    }
}

__device__ __forceinline__ void accum_block16_dualproj_b1(
    uint32_t q_lo, uint32_t q_hi, float sc, float mu, bool gate,
    const uint4* __restrict__ X_raw_u4,
    const uint4* __restrict__ X_fwht_u4,
    const float* __restrict__ X_sum,
    int blk_idx,
    float& acc
) {
    const uint4* x_src = gate ? X_fwht_u4 : X_raw_u4;
    const uint4* x_base = x_src + (size_t)blk_idx * 2u;
    uint4 xlo = __ldg(x_base);
    __half2 d0 = __hmul2(dev_unpack_e2m1x2_h2((uint8_t)(q_lo & 0xFFu)), *reinterpret_cast<const __half2*>(&xlo.x));
    __half2 d1 = __hmul2(dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 8) & 0xFFu)), *reinterpret_cast<const __half2*>(&xlo.y));
    d0 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&xlo.z), d0);
    d1 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)(q_lo >> 24)), *reinterpret_cast<const __half2*>(&xlo.w), d1);
    uint4 xhi = __ldg(x_base + 1u);
    d0 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)(q_hi & 0xFFu)), *reinterpret_cast<const __half2*>(&xhi.x), d0);
    d1 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 8) & 0xFFu)), *reinterpret_cast<const __half2*>(&xhi.y), d1);
    d0 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&xhi.z), d0);
    d1 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)(q_hi >> 24)), *reinterpret_cast<const __half2*>(&xhi.w), d1);
    float2 df = __half22float2(__hadd2(d0, d1));
    acc = fmaf(mu, __ldg(X_sum + blk_idx), fmaf(sc, df.x + df.y, acc));
}

__global__ void __launch_bounds__(128) k_gemv_simt_joint1b46_b1(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    const __half* __restrict__ X_raw_h2,
    const __half* __restrict__ X_fwht_h2,
    const float* __restrict__ X_sum,
    float* __restrict__ Y,
    float gs_raw_46,
    float gs_mc_46,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    int K_b = K >> 4;
    int n_pairs = K_b >> 1;
    const uint4* Q_row = reinterpret_cast<const uint4*>(Q + (size_t)row * (size_t)(K >> 1));
    const uint16_t* S_row = reinterpret_cast<const uint16_t*>(S + (size_t)row * (size_t)K_b);
    const uint32_t* MU_row = reinterpret_cast<const uint32_t*>(MU_FP16 + (size_t)row * (size_t)K_b);
    const uint8_t* GATE_row = GATE_BITS + (size_t)row * (size_t)(K_b >> 3);
    const uint4* X_raw_u4 = reinterpret_cast<const uint4*>(X_raw_h2);
    const uint4* X_fwht_u4 = reinterpret_cast<const uint4*>(X_fwht_h2);

    float acc = 0.0f;
    #pragma unroll 1
    for (int pair = lane; pair < n_pairs; pair += 32) {
        uint4 qv = Q_row[pair];
        uint16_t sv = S_row[pair];
        uint32_t muv = MU_row[pair];
        uint8_t gb = __ldg(GATE_row + (pair >> 2));
        int bit_off = (pair & 3) << 1;
        bool gate0 = ((gb >> bit_off) & 1u) != 0u;
        bool gate1 = ((gb >> (bit_off + 1)) & 1u) != 0u;
        float sc0 = dev_ue4m3_to_float((uint8_t)(sv & 0xFFu)) * (gate0 ? gs_mc_46 : gs_raw_46);
        float sc1 = dev_ue4m3_to_float((uint8_t)(sv >> 8)) * (gate1 ? gs_mc_46 : gs_raw_46);
        float mu0 = gate0 ? dev_fp16_to_float((uint16_t)(muv & 0xFFFFu)) : 0.0f;
        float mu1 = gate1 ? dev_fp16_to_float((uint16_t)(muv >> 16)) : 0.0f;
        int b0 = pair << 1;
        accum_block16_dualproj_b1(qv.x, qv.y, sc0, mu0, gate0, X_raw_u4, X_fwht_u4, X_sum, b0, acc);
        accum_block16_dualproj_b1(qv.z, qv.w, sc1, mu1, gate1, X_raw_u4, X_fwht_u4, X_sum, b0 + 1, acc);
    }

    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane == 0) Y[row] = acc;
}

__global__ void k_reduce_splitk(
    const float* __restrict__ Y_part,
    float* __restrict__ Y_out,
    size_t plane_elems,
    int split_k
) {
    size_t idx4 = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total4 = plane_elems >> 2;
    if (idx4 >= total4) return;
    const float4* p4 = reinterpret_cast<const float4*>(Y_part);
    float4 acc = p4[idx4];
    for (int s = 1; s < split_k; ++s) {
        float4 v = p4[(size_t)s * total4 + idx4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    reinterpret_cast<float4*>(Y_out)[idx4] = acc;
}

template <int BM, int B_CONST, int NW_M, int NW_N, int STAGES>
__global__ void __launch_bounds__(NW_M * NW_N * 32) k_gemm_tc_joint1b46(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    const __half* __restrict__ X_raw_tc,
    const __half* __restrict__ X_fwht_tc,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_out,
    float gs_ref,
    int N, int K, int split_k
) {
    static constexpr int NTH = NW_M * NW_N * 32;
    static constexpr int B_ALIGN = (B_CONST < 8) ? 8 : B_CONST;
    static constexpr int B_PER_WARP = B_ALIGN / NW_N;
    static constexpr int N_TILES = B_PER_WARP / 8;

    __shared__ alignas(16) uint8_t  Q_smem[STAGES][BM][32];
    __shared__ alignas(16) uint8_t  S_smem[STAGES][BM][4];
    __shared__ alignas(16) uint16_t MU_smem[STAGES][BM][4];
    __shared__ alignas(16) uint8_t  G_smem[STAGES][BM >> 1];
    __shared__ alignas(16) __half   X_raw_smem[STAGES][B_ALIGN][64];
    __shared__ alignas(16) __half   X_fwht_smem[STAGES][B_ALIGN][64];
    __shared__ alignas(16) float    X_sum_smem[STAGES][4][B_ALIGN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int wm = warp_id / NW_N;
    const int wn = warp_id - wm * NW_N;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid4 = lane & 3;
    const int cta_row = (int)blockIdx.x * BM;
    if (cta_row >= N) return;

    const int split_id = (int)blockIdx.y;
    const int k_tiles = K >> 6;
    const int base_tiles = k_tiles / split_k;
    const int rem_tiles = k_tiles - base_tiles * split_k;
    const int tile_start = split_id * base_tiles + (split_id < rem_tiles ? split_id : rem_tiles);
    const int n_tiles = base_tiles + (split_id < rem_tiles ? 1 : 0);
    if (n_tiles <= 0) return;

    const int b64_0 = cta_row >> 6;
    auto load_stage = [&](int tile, int stage) {
        if constexpr (BM == 64) {
            size_t t_idx = (size_t)b64_0 * (size_t)k_tiles + (size_t)tile;
            if (tid < 128) {
                cp_async_cg_16(&Q_smem[stage][0][0] + tid * 16, Q + t_idx * 2048u + (size_t)tid * 16u);
            }
            if (tid < 16) {
                cp_async_cg_16(&S_smem[stage][0][0] + tid * 16, S + t_idx * 256u + (size_t)tid * 16u);
            }
            if (tid < 32) {
                cp_async_cg_16(reinterpret_cast<uint8_t*>(&MU_smem[stage][0][0]) + tid * 16,
                               reinterpret_cast<const uint8_t*>(MU_FP16) + t_idx * 512u + (size_t)tid * 16u);
            }
            if (tid < 2) {
                cp_async_ca_16(&G_smem[stage][tid * 16], GATE_BITS + t_idx * 32u + (size_t)tid * 16u);
            }
        } else {
            int sb_q = tid >> 7;
            int lt_q = tid & 127;
            size_t t_q = ((size_t)b64_0 + (size_t)sb_q) * (size_t)k_tiles + (size_t)tile;
            cp_async_cg_16(&Q_smem[stage][sb_q * 64][0] + lt_q * 16, Q + t_q * 2048u + (size_t)lt_q * 16u);
            if (tid < 32) {
                int sb_s = tid >> 4;
                int lt_s = tid & 15;
                size_t t_s = ((size_t)b64_0 + (size_t)sb_s) * (size_t)k_tiles + (size_t)tile;
                cp_async_cg_16(&S_smem[stage][sb_s * 64][0] + lt_s * 16, S + t_s * 256u + (size_t)lt_s * 16u);
            }
            if (tid < 64) {
                int sb_m = tid >> 5;
                int lt_m = tid & 31;
                size_t t_m = ((size_t)b64_0 + (size_t)sb_m) * (size_t)k_tiles + (size_t)tile;
                cp_async_cg_16(reinterpret_cast<uint8_t*>(&MU_smem[stage][sb_m * 64][0]) + lt_m * 16,
                               reinterpret_cast<const uint8_t*>(MU_FP16) + t_m * 512u + (size_t)lt_m * 16u);
            }
            if (tid < 4) {
                int sb_g = tid >> 1;
                int lt_g = tid & 1;
                size_t t_g = ((size_t)b64_0 + (size_t)sb_g) * (size_t)k_tiles + (size_t)tile;
                cp_async_ca_16(&G_smem[stage][sb_g * 32 + lt_g * 16], GATE_BITS + t_g * 32u + (size_t)lt_g * 16u);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < B_CONST * 8; idx += NTH) {
            int col = idx >> 3;
            int ch = idx & 7;
            int ch_swiz = ch ^ (col & 7);
            size_t off = (size_t)col * (size_t)K + (size_t)tile * 64u + (size_t)ch * 8u;
            cp_async_cg_16(&X_raw_smem[stage][col][ch_swiz * 8], X_raw_tc + off);
            cp_async_cg_16(&X_fwht_smem[stage][col][ch_swiz * 8], X_fwht_tc + off);
        }
        constexpr int chunks_per_row = B_CONST >> 2;
        constexpr int total_chunks = 4 * chunks_per_row;
        #pragma unroll
        for (int idx = tid; idx < total_chunks; idx += NTH) {
            int s = idx / chunks_per_row;
            int ch = idx - s * chunks_per_row;
            const float* xs_ptr = X_sum + (size_t)(tile * 4 + s) * (size_t)B_CONST + (size_t)(ch << 2);
            cp_async_ca_16(&X_sum_smem[stage][s][ch << 2], xs_ptr);
        }
        cp_async_commit();
    };

    float d[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d[nt][0] = 0.f; d[nt][1] = 0.f; d[nt][2] = 0.f; d[nt][3] = 0.f;
    }

    const int r0 = wm * 16 + groupID;
    const int r1 = r0 + 8;
    const int r0_sw = (r0 >> 2) & 1;
    const int r1_sw = (r1 >> 2) & 1;
    const int col_base = wn * B_PER_WARP;
    const int grow0 = cta_row + r0;
    const int grow1 = cta_row + r1;
    const int ld_row = lane & 7;
    const int ld_mat = lane >> 3;

    load_stage(tile_start, 0);
    if constexpr (STAGES == 3) {
        if (n_tiles > 1) {
            load_stage(tile_start + 1, 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    for (int i = 0; i < n_tiles; ++i) {
        const int tile = tile_start + i;
        const int stage = (STAGES == 3) ? (i % 3) : (i & 1);
        if constexpr (STAGES == 3) {
            if (i + 2 < n_tiles) load_stage(tile + 2, (i + 2) % 3);
        } else {
            if (i + 1 < n_tiles) load_stage(tile + 1, stage ^ 1);
        }

        const uint32_t g0_nib = (G_smem[stage][r0 >> 1] >> ((r0 & 1) << 2)) & 0xFu;
        const uint32_t g1_nib = (G_smem[stage][r1 >> 1] >> ((r1 & 1) << 2)) & 0xFu;

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const bool gate0 = ((g0_nib >> s) & 1u) != 0u;
            const bool gate1 = ((g1_nib >> s) & 1u) != 0u;

            const int c_log = s >> 1;
            const int in_off = ((s & 1) << 3) + tid4;
            const int qoff0 = ((c_log ^ r0_sw) << 4) + in_off;
            const int qoff1 = ((c_log ^ r1_sw) << 4) + in_off;

            __half2 sc0 = __half2half2(dev_ue4m3_to_half(S_smem[stage][r0][s]));
            __half2 sc1 = __half2half2(dev_ue4m3_to_half(S_smem[stage][r1][s]));

            __half2 w0_lo = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r0][qoff0]), sc0);
            __half2 w0_hi = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r0][qoff0 + 4]), sc0);
            __half2 w1_lo = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r1][qoff1]), sc1);
            __half2 w1_hi = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r1][qoff1 + 4]), sc1);

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0_lo);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1_lo);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0_hi);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1_hi);

            const int ch_l = (s << 1) + (ld_mat & 1);
            uint32_t any_raw = __any_sync(0xffffffffu, (!gate0) || (!gate1));
            uint32_t any_fwht = __any_sync(0xffffffffu, gate0 || gate1);

            if (any_raw) {
                uint32_t ar0 = gate0 ? 0u : a0;
                uint32_t ar1 = gate1 ? 0u : a1;
                uint32_t ar2 = gate0 ? 0u : a2;
                uint32_t ar3 = gate1 ? 0u : a3;
                if constexpr (N_TILES == 1) {
                    int col_l = col_base + ld_row;
                    int ch_sw = ch_l ^ (col_l & 7);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &X_raw_smem[stage][col_l][ch_sw * 8]);
                    mma_m16n8k16_f32_f16(d[0][0], d[0][1], d[0][2], d[0][3], ar0, ar1, ar2, ar3, b0, b1);
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; nt += 2) {
                        int col_l = col_base + (nt + (ld_mat >> 1)) * 8 + ld_row;
                        int ch_sw = ch_l ^ (col_l & 7);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &X_raw_smem[stage][col_l][ch_sw * 8]);
                        mma_m16n8k16_f32_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], ar0, ar1, ar2, ar3, b0, b1);
                        mma_m16n8k16_f32_f16(d[nt + 1][0], d[nt + 1][1], d[nt + 1][2], d[nt + 1][3], ar0, ar1, ar2, ar3, b2, b3);
                    }
                }
            }
            if (any_fwht) {
                uint32_t af0 = gate0 ? a0 : 0u;
                uint32_t af1 = gate1 ? a1 : 0u;
                uint32_t af2 = gate0 ? a2 : 0u;
                uint32_t af3 = gate1 ? a3 : 0u;
                float mu0 = gate0 ? dev_fp16_to_float(MU_smem[stage][r0][s]) : 0.0f;
                float mu1 = gate1 ? dev_fp16_to_float(MU_smem[stage][r1][s]) : 0.0f;
                if constexpr (N_TILES == 1) {
                    int col_l = col_base + ld_row;
                    int ch_sw = ch_l ^ (col_l & 7);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &X_fwht_smem[stage][col_l][ch_sw * 8]);
                    mma_m16n8k16_f32_f16(d[0][0], d[0][1], d[0][2], d[0][3], af0, af1, af2, af3, b0, b1);
                    int col0 = col_base + 2 * tid4;
                    float2 xs = *reinterpret_cast<const float2*>(&X_sum_smem[stage][s][col0]);
                    d[0][0] = fmaf(mu0, xs.x, d[0][0]);
                    d[0][1] = fmaf(mu0, xs.y, d[0][1]);
                    d[0][2] = fmaf(mu1, xs.x, d[0][2]);
                    d[0][3] = fmaf(mu1, xs.y, d[0][3]);
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; nt += 2) {
                        int col_l = col_base + (nt + (ld_mat >> 1)) * 8 + ld_row;
                        int ch_sw = ch_l ^ (col_l & 7);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &X_fwht_smem[stage][col_l][ch_sw * 8]);
                        mma_m16n8k16_f32_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], af0, af1, af2, af3, b0, b1);
                        mma_m16n8k16_f32_f16(d[nt + 1][0], d[nt + 1][1], d[nt + 1][2], d[nt + 1][3], af0, af1, af2, af3, b2, b3);
                        int col0 = col_base + nt * 8 + 2 * tid4;
                        float2 xs0 = *reinterpret_cast<const float2*>(&X_sum_smem[stage][s][col0]);
                        d[nt][0] = fmaf(mu0, xs0.x, d[nt][0]);
                        d[nt][1] = fmaf(mu0, xs0.y, d[nt][1]);
                        d[nt][2] = fmaf(mu1, xs0.x, d[nt][2]);
                        d[nt][3] = fmaf(mu1, xs0.y, d[nt][3]);
                        float2 xs1 = *reinterpret_cast<const float2*>(&X_sum_smem[stage][s][col0 + 8]);
                        d[nt + 1][0] = fmaf(mu0, xs1.x, d[nt + 1][0]);
                        d[nt + 1][1] = fmaf(mu0, xs1.y, d[nt + 1][1]);
                        d[nt + 1][2] = fmaf(mu1, xs1.x, d[nt + 1][2]);
                        d[nt + 1][3] = fmaf(mu1, xs1.y, d[nt + 1][3]);
                    }
                }
            }
        }

        if (i + 1 < n_tiles) {
            if constexpr (STAGES == 3) {
                if (i + 2 < n_tiles) cp_async_wait<1>();
                else cp_async_wait<0>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    float* Y_dst = Y_out + (size_t)split_id * (size_t)B_CONST * (size_t)N;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int col0 = col_base + nt * 8 + 2 * tid4;
        int col1 = col0 + 1;
        if (grow0 < N) {
            if (col0 < B_CONST) Y_dst[(size_t)col0 * (size_t)N + (size_t)grow0] = d[nt][0] * gs_ref;
            if (col1 < B_CONST) Y_dst[(size_t)col1 * (size_t)N + (size_t)grow0] = d[nt][1] * gs_ref;
        }
        if (grow1 < N) {
            if (col0 < B_CONST) Y_dst[(size_t)col0 * (size_t)N + (size_t)grow1] = d[nt][2] * gs_ref;
            if (col1 < B_CONST) Y_dst[(size_t)col1 * (size_t)N + (size_t)grow1] = d[nt][3] * gs_ref;
        }
    }
}

// Lightweight layer glue kernels (Residual Add + BF16 cast, SwiGLU + BF16 cast)
__global__ void k_residual_f32_to_bf16(
    const __nv_bfloat16* __restrict__ X_res,
    const float* __restrict__ Y_f32,
    __nv_bfloat16* __restrict__ Out_bf16,
    int n_elems
) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < n_elems) {
        float v = __bfloat162float(X_res[idx]) + Y_f32[idx];
        Out_bf16[idx] = __float2bfloat16_rn(v);
    }
}

__global__ void k_swiglu_f32_to_bf16(
    const float* __restrict__ GateUp, // [B, 2 * D_FFN]
    __nv_bfloat16* __restrict__ Out_bf16, // [B, D_FFN]
    int B, int d_ffn
) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = B * d_ffn;
    if (idx >= total) return;
    int b = idx / d_ffn;
    int c = idx - b * d_ffn;
    float g = GateUp[(size_t)b * (size_t)(2 * d_ffn) + (size_t)c];
    float u = GateUp[(size_t)b * (size_t)(2 * d_ffn) + (size_t)(d_ffn + c)];
    float silu = g / (1.0f + expf(-g));
    Out_bf16[idx] = __float2bfloat16_rn(silu * u);
}

// ============================================================================
// Verification Helpers (Codec & FWHT Involution)
// ============================================================================
__global__ void k_test_codec_and_fwht(
    int* __restrict__ fp4_mismatches,
    float* __restrict__ fwht_inv_max_err,
    float* __restrict__ fwht_ip_max_err
) {
    int lane = threadIdx.x & 31;
    int sub = lane & 7;
    if (threadIdx.x == 0) {
        int bad = 0;
        for (int b = 0; b < 256; ++b) {
            float2 hw = dev_unpack_e2m1x2((uint8_t)b);
            float s0 = sw_e2m1_nibble_to_float((uint8_t)(b & 0xFu));
            float s1 = sw_e2m1_nibble_to_float((uint8_t)((b >> 4) & 0xFu));
            if (hw.x != s0 || hw.y != s1) bad++;
            uint8_t rp = dev_pack_e2m1x2(s0, s1);
            float2 hw2 = dev_unpack_e2m1x2(rp);
            if (hw2.x != s0 || hw2.y != s1) bad++;
        }
        *fp4_mismatches = bad;
    }

    // Test 128-pt FWHT involution and inner-product preservation on sub-warp 0
    float q0[16], k0[16], qh[16], kh[16];
    uint64_t st = 0x123456789abcdef0ULL ^ ((uint64_t)lane * 0x9e3779b97f4a7c15ULL);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float z1 = 0.0f;
        q0[i] = u64_to_normal_pair(splitmix64_step(st), splitmix64_step(st), z1);
        k0[i] = z1;
        qh[i] = q0[i];
        kh[i] = k0[i];
    }
    float ip_raw = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ip_raw += q0[i] * k0[i];
    ip_raw = subwarp8_reduce_sum(ip_raw);

    subwarp8_fwht128_inplace(qh, sub);
    subwarp8_fwht128_inplace(kh, sub);

    float ip_rot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ip_rot += qh[i] * kh[i];
    ip_rot = subwarp8_reduce_sum(ip_rot);

    subwarp8_fwht128_inplace(qh, sub); // apply twice -> should recover q0
    float inv_err = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) inv_err = fmaxf(inv_err, fabsf(qh[i] - q0[i]));
    inv_err = subwarp8_reduce_amax(inv_err);

    if (threadIdx.x == 0) {
        *fwht_inv_max_err = inv_err;
        *fwht_ip_max_err = fabsf(ip_rot - ip_raw);
    }
}

// ============================================================================
// cuBLASLt Heuristic-Tuned BF16 Runner (Arm 0 Baseline)
// ============================================================================
struct CublasLtRunner {
    cublasHandle_t cb = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 32ULL * 1024ULL * 1024ULL;

    struct Plan {
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t best_algo{};
        bool use_lt = false;
        void destroy() {
            if (op_desc) cublasLtMatmulDescDestroy(op_desc);
            if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
            if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
            if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
            op_desc = nullptr; a_desc = nullptr; b_desc = nullptr; c_desc = nullptr;
        }
    };

    void init() {
        CUBLAS_CHECK(cublasCreate(&cb));
        CUBLAS_CHECK(cublasLtCreate(&lt));
        CUDA_CHECK(cudaMalloc(&ws, ws_bytes));
    }
    void destroy() {
        if (ws) cudaFree(ws);
        if (lt) cublasLtDestroy(lt);
        if (cb) cublasDestroy(cb);
        ws = nullptr; lt = nullptr; cb = nullptr;
    }

    Plan tune(int N, int K, int B, const std::vector<__nv_bfloat16*>& W_ring,
              const __nv_bfloat16* d_X, float* d_Y) {
        Plan p;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, K, B, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_32F, N, B, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

        constexpr int MAX_ALGOS = 12;
        cublasLtMatmulHeuristicResult_t results[MAX_ALGOS];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, MAX_ALGOS, results, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        int n_cand = (st == CUBLAS_STATUS_SUCCESS) ? returned : 0;

        float alpha = 1.0f, beta = 0.0f;
        int R = (int)W_ring.size();
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        float best_ms = 1e30f;
        p.use_lt = false;
        {
            for (int i = 0; i < 3; ++i)
                CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
                    &alpha, W_ring[i % R], CUDA_R_16BF, K, d_X, CUDA_R_16BF, K,
                    &beta, d_Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 10; ++i)
                CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
                    &alpha, W_ring[i % R], CUDA_R_16BF, K, d_X, CUDA_R_16BF, K,
                    &beta, d_Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            best_ms = ms / 10.0f;
        }
        for (int a = 0; a < n_cand; ++a) {
            if (results[a].state != CUBLAS_STATUS_SUCCESS) continue;
            if (cublasLtMatmul(lt, p.op_desc, &alpha, W_ring[0], p.a_desc, d_X, p.b_desc,
                    &beta, d_Y, p.c_desc, d_Y, p.c_desc, &results[a].algo, ws, ws_bytes, 0) != CUBLAS_STATUS_SUCCESS)
                continue;
            for (int i = 0; i < 3; ++i)
                cublasLtMatmul(lt, p.op_desc, &alpha, W_ring[i % R], p.a_desc, d_X, p.b_desc,
                    &beta, d_Y, p.c_desc, d_Y, p.c_desc, &results[a].algo, ws, ws_bytes, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 10; ++i)
                cublasLtMatmul(lt, p.op_desc, &alpha, W_ring[i % R], p.a_desc, d_X, p.b_desc,
                    &beta, d_Y, p.c_desc, d_Y, p.c_desc, &results[a].algo, ws, ws_bytes, 0);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= 10.0f;
            if (ms < best_ms) {
                best_ms = ms;
                p.use_lt = true;
                p.best_algo = results[a].algo;
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        return p;
    }

    void run(const Plan& p, int N, int K, int B,
             const __nv_bfloat16* d_W, const __nv_bfloat16* d_X, float* d_Y) {
        float alpha = 1.0f, beta = 0.0f;
        if (p.use_lt) {
            CUBLAS_CHECK(cublasLtMatmul(lt, p.op_desc, &alpha, d_W, p.a_desc, d_X, p.b_desc,
                &beta, d_Y, p.c_desc, d_Y, p.c_desc, &p.best_algo, ws, ws_bytes, 0));
        } else {
            CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
                &alpha, d_W, CUDA_R_16BF, K, d_X, CUDA_R_16BF, K,
                &beta, d_Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }
};

// ============================================================================
// Dispatchers & Memory Helpers
// ============================================================================
static inline int choose_split_kv(int B, int L, int sm_count) {
    int base = B * H_KV;
    // Floor-align to whole waves on sm_count (never exceed target CTAs/SM -> zero wave tail!)
    int mult = (B == 1) ? ((L <= 2048) ? 1 : ((L <= 8192) ? 2 : 4)) : 5;
    int s_target = (sm_count * mult) / base;
    int s_max_l = std::max(1, L / 64);
    int s = std::max(1, std::min(128, std::min(s_target, s_max_l)));
    return s;
}

static inline int choose_split_k(int N, int K, int BM) {
    if (N <= 4096) return (K >= 8192) ? ((BM == 128) ? 8 : 4) : 4;
    if (N <= 8192) return (K >= 8192) ? ((BM == 128) ? 4 : 2) : 2;
    if (N <= 14336) return (BM == 128) ? 2 : 1;
    return 1;
}

static void launch_flashdecode(
    int arm, const float* d_Q,
    const void* d_K, const float* d_K_sc,
    const void* d_V, const float* d_V_sc,
    float* d_pm, float* d_pl, float* d_po,
    float* d_O_f32, __nv_bfloat16* d_O_bf16,
    int B, int L, int S, int q_stride_b, bool write_bf16
) {
    dim3 grid_s(S, H_KV, B);
    dim3 grid_c(H_Q, B);
    bool unrot_o = false;
    switch (arm) {
        case KV_BF16:
            k_flashdecode_split<FMT_BF16, FMT_BF16, false><<<grid_s, 128>>>(
                d_Q, d_K, nullptr, d_V, nullptr, d_pm, d_pl, d_po, L, S, q_stride_b);
            break;
        case KV_K8V8_FP8:
            k_flashdecode_split<FMT_FP8, FMT_FP8, false><<<grid_s, 128>>>(
                d_Q, d_K, d_K_sc, d_V, d_V_sc, d_pm, d_pl, d_po, L, S, q_stride_b);
            break;
        case KV_K4V4:
            k_flashdecode_split<FMT_FP4, FMT_FP4, false><<<grid_s, 128>>>(
                d_Q, d_K, d_K_sc, d_V, d_V_sc, d_pm, d_pl, d_po, L, S, q_stride_b);
            break;
        case KV_K4V8:
            k_flashdecode_split<FMT_FP4, FMT_INT8, false><<<grid_s, 128>>>(
                d_Q, d_K, d_K_sc, d_V, d_V_sc, d_pm, d_pl, d_po, L, S, q_stride_b);
            break;
        case KV_K8V4:
            k_flashdecode_split<FMT_INT8, FMT_FP4, false><<<grid_s, 128>>>(
                d_Q, d_K, d_K_sc, d_V, d_V_sc, d_pm, d_pl, d_po, L, S, q_stride_b);
            break;
        case KV_K8V4_FWHT:
            k_flashdecode_split<FMT_INT8, FMT_FP4, true><<<grid_s, 128>>>(
                d_Q, d_K, d_K_sc, d_V, d_V_sc, d_pm, d_pl, d_po, L, S, q_stride_b);
            unrot_o = true;
            break;
        default:
            fprintf(stderr, "Unknown KV arm %d\n", arm);
            std::exit(1);
    }
    if (write_bf16) {
        if (unrot_o) k_flashdecode_combine<true, true><<<grid_c, 128>>>(d_pm, d_pl, d_po, nullptr, d_O_bf16, S);
        else k_flashdecode_combine<false, true><<<grid_c, 128>>>(d_pm, d_pl, d_po, nullptr, d_O_bf16, S);
    } else {
        if (unrot_o) k_flashdecode_combine<true, false><<<grid_c, 128>>>(d_pm, d_pl, d_po, d_O_f32, nullptr, S);
        else k_flashdecode_combine<false, false><<<grid_c, 128>>>(d_pm, d_pl, d_po, d_O_f32, nullptr, S);
    }
}

struct JointWeightMat {
    int N = 0, K = 0;
    float gs_raw = 0.0f, gs_mc = 0.0f;
    __nv_bfloat16* W_bf16 = nullptr;
    uint8_t* Q_simt = nullptr;
    uint8_t* S_simt = nullptr;
    uint16_t* MU_simt = nullptr;
    uint8_t* G_simt = nullptr;
    uint8_t* Q_tc = nullptr;
    uint8_t* S_tc = nullptr;
    uint16_t* MU_tc = nullptr;
    uint8_t* G_tc = nullptr;

    void allocate_and_quantize(int n, int k, uint64_t seed) {
        N = n; K = k;
        int64_t n_blocks = ((int64_t)N * (int64_t)K) >> 4;
        float* d_W_fp32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W_fp32, (size_t)N * (size_t)K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&W_bf16, (size_t)N * (size_t)K * sizeof(__nv_bfloat16)));
        int64_t th = n_blocks * 4;
        k_init_mixed_weights_and_bf16<<<(int)((th + 255) / 256), 256>>>(d_W_fp32, W_bf16, n_blocks, seed);
        CUDA_CHECK(cudaGetLastError());

        // Analytic conservative global scales matching mixed weight distribution (amax ~ 0.40)
        gs_raw = 0.45f / (448.0f * 4.0f);
        gs_mc = 0.45f / (448.0f * 4.0f);

        CUDA_CHECK(cudaMalloc(&Q_simt, (size_t)N * (size_t)(K >> 1)));
        CUDA_CHECK(cudaMalloc(&S_simt, (size_t)n_blocks));
        CUDA_CHECK(cudaMalloc(&MU_simt, (size_t)n_blocks * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&G_simt, (size_t)(n_blocks >> 3)));
        CUDA_CHECK(cudaMemset(G_simt, 0, (size_t)(n_blocks >> 3)));

        k_quant_joint1b46_nvfp4<<<(int)((th + 255) / 256), 256>>>(
            d_W_fp32, Q_simt, S_simt, MU_simt, G_simt, gs_raw, gs_mc, n_blocks);
        CUDA_CHECK(cudaGetLastError());

        size_t n_tiles = (size_t)(N >> 6) * (size_t)(K >> 6);
        CUDA_CHECK(cudaMalloc(&Q_tc, n_tiles * 2048u));
        CUDA_CHECK(cudaMalloc(&S_tc, n_tiles * 256u));
        CUDA_CHECK(cudaMalloc(&MU_tc, n_tiles * 256u * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&G_tc, n_tiles * 32u));
        size_t pack_rows = n_tiles * 64u;
        k_pack_joint1b46_tc<<<(int)((pack_rows + 255) / 256), 256>>>(
            Q_simt, S_simt, MU_simt, G_simt, Q_tc, S_tc, MU_tc, G_tc, N, K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaFree(d_W_fp32));
    }

    void free_all() {
        if (W_bf16) cudaFree(W_bf16);
        if (Q_simt) cudaFree(Q_simt);
        if (S_simt) cudaFree(S_simt);
        if (MU_simt) cudaFree(MU_simt);
        if (G_simt) cudaFree(G_simt);
        if (Q_tc) cudaFree(Q_tc);
        if (S_tc) cudaFree(S_tc);
        if (MU_tc) cudaFree(MU_tc);
        if (G_tc) cudaFree(G_tc);
        W_bf16 = nullptr; Q_simt = S_simt = G_simt = Q_tc = S_tc = G_tc = nullptr;
        MU_simt = MU_tc = nullptr;
    }
};

struct JointWorkspace {
    __half* X_raw_simt = nullptr;
    __half* X_fwht_simt = nullptr;
    __half* X_raw_tc = nullptr;
    __half* X_fwht_tc = nullptr;
    float* X_sum = nullptr;
    float* Y_part = nullptr;

    void init(int max_B, int max_N, int max_K) {
        size_t x_elems = (size_t)max_B * (size_t)max_K;
        CUDA_CHECK(cudaMalloc(&X_raw_simt, x_elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&X_fwht_simt, x_elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&X_raw_tc, x_elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&X_fwht_tc, x_elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&X_sum, (size_t)max_B * (size_t)(max_K >> 4) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&Y_part, 8u * (size_t)max_B * (size_t)max_N * sizeof(float)));
        CUDA_CHECK(cudaMemset(X_raw_simt, 0, x_elems * sizeof(__half)));
        CUDA_CHECK(cudaMemset(X_fwht_simt, 0, x_elems * sizeof(__half)));
        CUDA_CHECK(cudaMemset(X_raw_tc, 0, x_elems * sizeof(__half)));
        CUDA_CHECK(cudaMemset(X_fwht_tc, 0, x_elems * sizeof(__half)));
        CUDA_CHECK(cudaMemset(X_sum, 0, (size_t)max_B * (size_t)(max_K >> 4) * sizeof(float)));
        CUDA_CHECK(cudaMemset(Y_part, 0, 8u * (size_t)max_B * (size_t)max_N * sizeof(float)));
    }
    void destroy() {
        if (X_raw_simt) cudaFree(X_raw_simt);
        if (X_fwht_simt) cudaFree(X_fwht_simt);
        if (X_raw_tc) cudaFree(X_raw_tc);
        if (X_fwht_tc) cudaFree(X_fwht_tc);
        if (X_sum) cudaFree(X_sum);
        if (Y_part) cudaFree(Y_part);
    }
};

static void launch_joint1b46_proj(
    const JointWeightMat& W, const __nv_bfloat16* d_X, float* d_Y,
    JointWorkspace& ws, int B
) {
    int pre_threads = B * (W.K >> 2);
    if (B == 1) {
        k_pretransform_x_dual_simt<<<(pre_threads + 255) / 256, 256>>>(
            d_X, ws.X_raw_simt, ws.X_fwht_simt, ws.X_sum, 1, W.K);
        k_gemv_simt_joint1b46_b1<<<(W.N + 3) / 4, 128>>>(
            W.Q_simt, W.S_simt, W.MU_simt, W.G_simt,
            ws.X_raw_simt, ws.X_fwht_simt, ws.X_sum, d_Y,
            W.gs_raw, W.gs_mc, W.N, W.K);
    } else {
        float gs_ref = fmaxf(W.gs_raw, W.gs_mc);
        float inv_gs_ref = (gs_ref > 0.0f) ? (1.0f / gs_ref) : 0.0f;
        k_pretransform_x_dual_tc<<<(pre_threads + 255) / 256, 256>>>(
            d_X, ws.X_raw_tc, ws.X_fwht_tc, ws.X_sum,
            W.gs_raw * inv_gs_ref, W.gs_mc * inv_gs_ref, inv_gs_ref, B, W.K);
        int BM = (B == 16) ? 128 : 64;
        int split_k = choose_split_k(W.N, W.K, BM);
        float* Y_dst = (split_k > 1) ? ws.Y_part : d_Y;
        dim3 grid((W.N + BM - 1) / BM, split_k);
        if (B == 8) {
            k_gemm_tc_joint1b46<64, 8, 4, 1, 3><<<grid, 128>>>(
                W.Q_tc, W.S_tc, W.MU_tc, W.G_tc, ws.X_raw_tc, ws.X_fwht_tc, ws.X_sum,
                Y_dst, gs_ref, W.N, W.K, split_k);
        } else {
            k_gemm_tc_joint1b46<128, 16, 8, 1, 2><<<grid, 256>>>(
                W.Q_tc, W.S_tc, W.MU_tc, W.G_tc, ws.X_raw_tc, ws.X_fwht_tc, ws.X_sum,
                Y_dst, gs_ref, W.N, W.K, split_k);
        }
        if (split_k > 1) {
            size_t plane_elems = (size_t)B * (size_t)W.N;
            k_reduce_splitk<<<(int)(((plane_elems >> 2) + 255) / 256), 256>>>(
                ws.Y_part, d_Y, plane_elems, split_k);
        }
    }
}

static size_t kv_bytes_per_tok_head(int arm) {
    switch (arm) {
        case KV_BF16: return 512u;
        case KV_K8V8_FP8: return 264u;
        case KV_K4V4: return 136u;
        case KV_K4V8: return 200u;
        case KV_K8V4: return 200u;
        case KV_K8V4_FWHT: return 200u;
        default: return 200u;
    }
}

static const char* kv_arm_name(int arm) {
    switch (arm) {
        case KV_BF16: return "bf16";
        case KV_K8V8_FP8: return "k8v8_fp8";
        case KV_K4V4: return "k4v4";
        case KV_K4V8: return "k4v8_swapped";
        case KV_K8V4: return "k8v4";
        case KV_K8V4_FWHT: return "k8v4_fwht";
        case KV_K8V4_FP8: return "k8v4_fp8";
        case KV_K8V4_FWHT_QK: return "k8v4_fwht_qk";
        case KV_K8V4_FWHT_FP8: return "k8v4_fwht_fp8";
        default: return "unknown";
    }
}

static void write_phase(const std::string& path, const std::string& tag) {
    if (path.empty()) return;
    std::ofstream ofs(path, std::ios::trunc);
    if (ofs) {
        ofs << tag << "\n";
        ofs.flush();
    }
}

// ============================================================================
// Mode 1: Exact Verification (--mode verify)
// ============================================================================
static int run_verify(const std::string& out_json, int sm_count) {
    std::ostringstream js;
    js << std::setprecision(10);
    js << "{\n";

    // 1. Hardware FP4 E2M1 codec & 128-pt FWHT involution / inner-product check
    int* d_bad = nullptr;
    float *d_inv = nullptr, *d_ip = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bad, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_inv, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ip, sizeof(float)));
    k_test_codec_and_fwht<<<1, 32>>>(d_bad, d_inv, d_ip);
    CUDA_CHECK(cudaDeviceSynchronize());
    int h_bad = 0; float h_inv = 0.f, h_ip = 0.f;
    CUDA_CHECK(cudaMemcpy(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_inv, d_inv, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_ip, d_ip, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_bad)); CUDA_CHECK(cudaFree(d_inv)); CUDA_CHECK(cudaFree(d_ip));

    js << "  \"fp4_codec_mismatches\": " << h_bad << ",\n";
    js << "  \"fwht128_involution_max_abs\": " << h_inv << ",\n";
    js << "  \"fwht128_inner_prod_max_abs\": " << h_ip << ",\n";

    // 2. FlashDecoding Split-KV parity vs independent FP64 oracle across all 6 arms (odd L=257 & L=2048)
    js << "  \"attention_parity\": [\n";
    const int test_Bs[2] = {2, 1};
    const int test_Ls[2] = {257, 2048};
    const int arms[6] = {KV_BF16, KV_K8V8_FP8, KV_K4V4, KV_K4V8, KV_K8V4, KV_K8V4_FWHT};
    bool first_ap = true;
    bool all_ok = (h_bad == 0 && h_inv < 1e-5f && h_ip < 1e-4f);

    for (int ci = 0; ci < 2; ++ci) {
        int B = test_Bs[ci], L = test_Ls[ci];
        int S = (L == 257) ? 4 : choose_split_kv(B, L, sm_count);
        size_t n_vecs = (size_t)B * (size_t)H_KV * (size_t)L;
        float *d_Q = nullptr, *d_K_f32 = nullptr, *d_V_f32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_Q, (size_t)B * H_Q * 128u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_K_f32, n_vecs * 128u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_V_f32, n_vecs * 128u * sizeof(float)));
        k_gen_qkv_dist<<<256, 256>>>(d_Q, d_K_f32, d_V_f32, B, L, 0, 12345ULL + ci);
        CUDA_CHECK(cudaDeviceSynchronize());

        float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
        float *d_O_fast = nullptr, *d_O_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pm, (size_t)B * H_Q * (size_t)S * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pl, (size_t)B * H_Q * (size_t)S * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_po, (size_t)B * H_Q * (size_t)S * 128u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_O_fast, (size_t)B * H_Q * 128u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_O_ref, (size_t)B * H_Q * 128u * sizeof(float)));

        int* d_flip = nullptr;
        double *d_l1 = nullptr, *d_kl = nullptr, *d_mse = nullptr, *d_r2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_flip, (size_t)B * H_Q * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_l1, (size_t)B * H_Q * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_kl, (size_t)B * H_Q * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_mse, (size_t)B * H_Q * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_r2, (size_t)B * H_Q * sizeof(double)));

        void *d_K_q = nullptr, *d_V_q = nullptr;
        float *d_K_sc = nullptr, *d_V_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_K_q, n_vecs * 256u));
        CUDA_CHECK(cudaMalloc(&d_V_q, n_vecs * 256u));
        CUDA_CHECK(cudaMalloc(&d_K_sc, n_vecs * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_V_sc, n_vecs * sizeof(float)));

        int qgrid = (int)((n_vecs * 8u + 255u) / 256u);

        for (int ai = 0; ai < 6; ++ai) {
            int arm = arms[ai];
            int kf = FMT_BF16, vf = FMT_BF16, rqk = 0, rv = 0;
            if (arm == KV_BF16) {
                k_quant_kv_vec128<FMT_BF16, false><<<qgrid, 256>>>(d_K_f32, d_K_q, nullptr, nullptr, nullptr, n_vecs);
                k_quant_kv_vec128<FMT_BF16, false><<<qgrid, 256>>>(d_V_f32, d_V_q, nullptr, nullptr, nullptr, n_vecs);
                kf = FMT_BF16; vf = FMT_BF16;
            } else if (arm == KV_K8V8_FP8) {
                k_quant_kv_vec128<FMT_FP8, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, n_vecs);
                k_quant_kv_vec128<FMT_FP8, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, n_vecs);
                kf = FMT_FP8; vf = FMT_FP8;
            } else if (arm == KV_K4V4) {
                k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, n_vecs);
                k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, n_vecs);
                kf = FMT_FP4; vf = FMT_FP4;
            } else if (arm == KV_K4V8) {
                k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, n_vecs);
                k_quant_kv_vec128<FMT_INT8, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, n_vecs);
                kf = FMT_FP4; vf = FMT_INT8;
            } else if (arm == KV_K8V4) {
                k_quant_kv_vec128<FMT_INT8, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, n_vecs);
                k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, n_vecs);
                kf = FMT_INT8; vf = FMT_FP4;
            } else {
                k_quant_kv_vec128<FMT_INT8, true><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, n_vecs);
                k_quant_kv_vec128<FMT_FP4, true><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, n_vecs);
                kf = FMT_INT8; vf = FMT_FP4; rqk = 1; rv = 1;
            }
            CUDA_CHECK(cudaMemset(d_pm, 0, (size_t)B * H_Q * (size_t)S * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_pl, 0, (size_t)B * H_Q * (size_t)S * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_po, 0, (size_t)B * H_Q * (size_t)S * 128u * sizeof(float)));
            launch_flashdecode(arm, d_Q, d_K_q, d_K_sc, d_V_q, d_V_sc,
                               d_pm, d_pl, d_po, d_O_fast, nullptr, B, L, S, D_MODEL, false);
            k_eval_attn_quality_f64<<<B * H_Q, 128>>>(
                d_Q, d_K_f32, d_V_f32, d_K_q, d_K_sc, d_V_q, d_V_sc,
                kf, vf, rqk, rv, L, d_flip, d_l1, d_kl, d_mse, d_r2, d_O_ref);
            CUDA_CHECK(cudaDeviceSynchronize());

            size_t oe = (size_t)B * H_Q * 128u;
            std::vector<float> h_fast(oe), h_ref(oe);
            CUDA_CHECK(cudaMemcpy(h_fast.data(), d_O_fast, oe * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ref.data(), d_O_ref, oe * sizeof(float), cudaMemcpyDeviceToHost));
            double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
            int nonfinite = 0;
            for (size_t i = 0; i < oe; ++i) {
                if (!std::isfinite(h_fast[i]) || !std::isfinite(h_ref[i])) nonfinite++;
                double d = (double)h_fast[i] - (double)h_ref[i];
                sq_err += d * d;
                sq_ref += (double)h_ref[i] * (double)h_ref[i];
                max_abs = std::max(max_abs, std::fabs(d));
            }
            double rel_l2 = std::sqrt(sq_err / (sq_ref + 1e-30));
            bool pass = (nonfinite == 0 && rel_l2 < 5e-4);
            if (!pass) all_ok = false;

            if (!first_ap) js << ",\n";
            first_ap = false;
            js << "    {\"arm\": \"" << kv_arm_name(arm) << "\", \"B\": " << B << ", \"L\": " << L
               << ", \"S\": " << S << ", \"rel_l2_vs_f64\": " << rel_l2
               << ", \"max_abs_vs_f64\": " << max_abs << ", \"nonfinite\": " << nonfinite
               << ", \"pass\": " << (pass ? "true" : "false") << "}";
        }
        CUDA_CHECK(cudaFree(d_Q)); CUDA_CHECK(cudaFree(d_K_f32)); CUDA_CHECK(cudaFree(d_V_f32));
        CUDA_CHECK(cudaFree(d_pm)); CUDA_CHECK(cudaFree(d_pl)); CUDA_CHECK(cudaFree(d_po));
        CUDA_CHECK(cudaFree(d_O_fast)); CUDA_CHECK(cudaFree(d_O_ref));
        CUDA_CHECK(cudaFree(d_flip)); CUDA_CHECK(cudaFree(d_l1)); CUDA_CHECK(cudaFree(d_kl));
        CUDA_CHECK(cudaFree(d_mse)); CUDA_CHECK(cudaFree(d_r2));
        CUDA_CHECK(cudaFree(d_K_q)); CUDA_CHECK(cudaFree(d_V_q));
        CUDA_CHECK(cudaFree(d_K_sc)); CUDA_CHECK(cudaFree(d_V_sc));
    }
    js << "\n  ],\n";

    // 3. Joint1b x 4/6 SIMT (B=1) and TC (B=8, 16) exact parity vs FP64 explicit dequantize oracle
    js << "  \"joint1b_parity\": [\n";
    JointWorkspace ws;
    ws.init(16, D_QKV, D_MODEL);
    const int p_Bs[3] = {1, 8, 16};
    JointWeightMat Wqkv;
    Wqkv.allocate_and_quantize(D_QKV, D_MODEL, 77777ULL);

    float* d_W_deq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W_deq, (size_t)D_QKV * D_MODEL * sizeof(float)));
    int64_t n_blk = ((int64_t)D_QKV * D_MODEL) >> 4;
    k_dequant_joint1b46_nvfp4<<<(int)((n_blk * 4 + 255) / 256), 256>>>(
        Wqkv.Q_simt, Wqkv.S_simt, Wqkv.MU_simt, Wqkv.G_simt, d_W_deq, Wqkv.gs_raw, Wqkv.gs_mc, n_blk);

    __nv_bfloat16* d_X = nullptr;
    float* d_Y = nullptr;
    double* d_Y_f64 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, 16u * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y, 16u * D_QKV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y_f64, 16u * D_QKV * sizeof(double)));

    std::vector<__nv_bfloat16> h_X(16u * D_MODEL);
    uint64_t stx = 99991ULL;
    for (size_t i = 0; i < h_X.size(); ++i) {
        float z1 = 0.0f;
        h_X[i] = __float2bfloat16_rn(0.5f * u64_to_normal_pair(splitmix64_step(stx), splitmix64_step(stx), z1));
    }
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int bi = 0; bi < 3; ++bi) {
        int B = p_Bs[bi];
        launch_joint1b46_proj(Wqkv, d_X, d_Y, ws, B);
        k_gemm_fp64_ref<<<(D_QKV + 255) / 256, 256>>>(d_W_deq, d_X, d_Y_f64, D_QKV, D_MODEL, B);
        CUDA_CHECK(cudaDeviceSynchronize());

        size_t ne = (size_t)B * D_QKV;
        std::vector<float> hy(ne);
        std::vector<double> hr(ne);
        CUDA_CHECK(cudaMemcpy(hy.data(), d_Y, ne * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hr.data(), d_Y_f64, ne * sizeof(double), cudaMemcpyDeviceToHost));
        double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
        int nf = 0;
        for (size_t i = 0; i < ne; ++i) {
            if (!std::isfinite(hy[i])) nf++;
            double d = (double)hy[i] - hr[i];
            sq_err += d * d;
            sq_ref += hr[i] * hr[i];
            max_abs = std::max(max_abs, std::fabs(d));
        }
        double rel_l2 = std::sqrt(sq_err / (sq_ref + 1e-30));
        bool pass = (nf == 0 && rel_l2 < 6e-4);
        if (!pass) all_ok = false;

        if (bi > 0) js << ",\n";
        js << "    {\"shape\": \"6144x4096\", \"B\": " << B << ", \"path\": \""
           << (B == 1 ? "simt" : "tc_hmma") << "\", \"rel_l2_vs_f64\": " << rel_l2
           << ", \"max_abs_vs_f64\": " << max_abs << ", \"nonfinite\": " << nf
           << ", \"pass\": " << (pass ? "true" : "false") << "}";
    }
    js << "\n  ],\n";
    js << "  \"all_pass\": " << (all_ok ? "true" : "false") << "\n}\n";

    Wqkv.free_all();
    ws.destroy();
    CUDA_CHECK(cudaFree(d_W_deq));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_Y_f64));

    std::ofstream ofs(out_json);
    ofs << js.str();
    printf("[VERIFY] all_pass=%d fp4_bad=%d fwht_inv=%.3e fwht_ip=%.3e\n",
           all_ok ? 1 : 0, h_bad, h_inv, h_ip);
    return all_ok ? 0 : 1;
}

// ============================================================================
// Mode 2: Comprehensive Sanitizer Smoke Sweep (--mode sanitizer_smoke)
//   Exercises EVERY custom kernel (all 6 KV arms + Joint1b SIMT/TC + layer glue)
// ============================================================================
static int run_sanitizer_smoke(int sm_count) {
    int B_list[3] = {1, 8, 16};
    int L = 257;
    int S = 4;
    size_t max_vecs = 16u * H_KV * (size_t)L;

    float *d_Q = nullptr, *d_K_f32 = nullptr, *d_V_f32 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, 16u * H_Q * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K_f32, max_vecs * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V_f32, max_vecs * 128u * sizeof(float)));
    k_gen_qkv_dist<<<128, 256>>>(d_Q, d_K_f32, d_V_f32, 16, L, 0, 4242ULL);

    void *d_K_q = nullptr, *d_V_q = nullptr;
    float *d_K_sc = nullptr, *d_V_sc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_K_q, max_vecs * 256u));
    CUDA_CHECK(cudaMalloc(&d_V_q, max_vecs * 256u));
    CUDA_CHECK(cudaMalloc(&d_K_sc, max_vecs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V_sc, max_vecs * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_K_q, 0, max_vecs * 256u));
    CUDA_CHECK(cudaMemset(d_V_q, 0, max_vecs * 256u));
    CUDA_CHECK(cudaMemset(d_K_sc, 0, max_vecs * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_V_sc, 0, max_vecs * sizeof(float)));

    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr, *d_O = nullptr;
    __nv_bfloat16* d_O_bf16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pm, 16u * H_Q * (size_t)S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pl, 16u * H_Q * (size_t)S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_po, 16u * H_Q * (size_t)S * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O, 16u * H_Q * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O_bf16, 16u * H_Q * 128u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_pm, 0, 16u * H_Q * (size_t)S * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_pl, 0, 16u * H_Q * (size_t)S * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_po, 0, 16u * H_Q * (size_t)S * 128u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_O, 0, 16u * H_Q * 128u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_O_bf16, 0, 16u * H_Q * 128u * sizeof(__nv_bfloat16)));

    int qgrid = (int)((max_vecs * 8u + 255u) / 256u);
    const int arms[6] = {KV_BF16, KV_K8V8_FP8, KV_K4V4, KV_K4V8, KV_K8V4, KV_K8V4_FWHT};
    for (int ai = 0; ai < 6; ++ai) {
        int arm = arms[ai];
        if (arm == KV_BF16) {
            k_quant_kv_vec128<FMT_BF16, false><<<qgrid, 256>>>(d_K_f32, d_K_q, nullptr, nullptr, nullptr, max_vecs);
            k_quant_kv_vec128<FMT_BF16, false><<<qgrid, 256>>>(d_V_f32, d_V_q, nullptr, nullptr, nullptr, max_vecs);
        } else if (arm == KV_K8V8_FP8) {
            k_quant_kv_vec128<FMT_FP8, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, max_vecs);
            k_quant_kv_vec128<FMT_FP8, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, max_vecs);
        } else if (arm == KV_K4V4) {
            k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, max_vecs);
            k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, max_vecs);
        } else if (arm == KV_K4V8) {
            k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, max_vecs);
            k_quant_kv_vec128<FMT_INT8, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, max_vecs);
        } else if (arm == KV_K8V4) {
            k_quant_kv_vec128<FMT_INT8, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, max_vecs);
            k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, max_vecs);
        } else {
            k_quant_kv_vec128<FMT_INT8, true><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, max_vecs);
            k_quant_kv_vec128<FMT_FP4, true><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, max_vecs);
        }
        for (int bi = 0; bi < 3; ++bi) {
            launch_flashdecode(arm, d_Q, d_K_q, d_K_sc, d_V_q, d_V_sc,
                               d_pm, d_pl, d_po, d_O, d_O_bf16, B_list[bi], L, S, D_MODEL, (bi == 2));
        }
    }

    // Exercise Joint1b SIMT (B=1), TC (B=8, 16), SwiGLU, and Residual kernels on compact 512x512 / 1024x512 shapes
    JointWorkspace ws;
    ws.init(16, 1024, 512);
    JointWeightMat Wsm;
    Wsm.allocate_and_quantize(1024, 512, 8888ULL);
    __nv_bfloat16* d_X = nullptr;
    __nv_bfloat16* d_Act = nullptr;
    float* d_Y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, 16u * 512u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Act, 16u * 512u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y, 16u * 1024u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_X, 0, 16u * 512u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_Act, 0, 16u * 512u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_Y, 0, 16u * 1024u * sizeof(float)));

    for (int bi = 0; bi < 3; ++bi) {
        int B = B_list[bi];
        launch_joint1b46_proj(Wsm, d_X, d_Y, ws, B);
        k_swiglu_f32_to_bf16<<<(B * 512 + 255) / 256, 256>>>(d_Y, d_Act, B, 512);
        k_residual_f32_to_bf16<<<(B * 512 + 255) / 256, 256>>>(d_X, d_Y, d_Act, B * 512);
    }

    // Also exercise codec, needle injection, and FP64 oracle kernels under sanitizer
    {
        int* d_bad = nullptr;
        float *d_inv = nullptr, *d_ip = nullptr;
        int* d_flip = nullptr;
        double *d_l1 = nullptr, *d_kl = nullptr, *d_mse = nullptr, *d_r2 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bad, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_inv, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ip, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_flip, (size_t)H_Q * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_l1, (size_t)H_Q * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_kl, (size_t)H_Q * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_mse, (size_t)H_Q * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_r2, (size_t)H_Q * sizeof(double)));
        k_test_codec_and_fwht<<<1, 32>>>(d_bad, d_inv, d_ip);
        k_inject_needle<<<H_KV, 128>>>(d_Q, d_K_f32, 1, 64);
        k_eval_attn_quality_f64<<<H_Q, 128>>>(
            d_Q, d_K_f32, d_V_f32, d_K_q, d_K_sc, d_V_q, d_V_sc,
            FMT_INT8, FMT_FP4, 1, 1, 64, d_flip, d_l1, d_kl, d_mse, d_r2, d_O);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d_bad)); CUDA_CHECK(cudaFree(d_inv)); CUDA_CHECK(cudaFree(d_ip));
        CUDA_CHECK(cudaFree(d_flip)); CUDA_CHECK(cudaFree(d_l1)); CUDA_CHECK(cudaFree(d_kl));
        CUDA_CHECK(cudaFree(d_mse)); CUDA_CHECK(cudaFree(d_r2));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    Wsm.free_all();
    ws.destroy();
    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Act)); CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_Q)); CUDA_CHECK(cudaFree(d_K_f32)); CUDA_CHECK(cudaFree(d_V_f32));
    CUDA_CHECK(cudaFree(d_K_q)); CUDA_CHECK(cudaFree(d_V_q));
    CUDA_CHECK(cudaFree(d_K_sc)); CUDA_CHECK(cudaFree(d_V_sc));
    CUDA_CHECK(cudaFree(d_pm)); CUDA_CHECK(cudaFree(d_pl)); CUDA_CHECK(cudaFree(d_po));
    CUDA_CHECK(cudaFree(d_O)); CUDA_CHECK(cudaFree(d_O_bf16));
    printf("[SANITIZER_SMOKE] PASS sm_count=%d\n", sm_count);
    return 0;
}

// ============================================================================
// Mode 3: Full Causal Softmax-Key Wilkinson-Tube Quality Study (--mode quality)
//   3 distributions x 3 context lengths (2048, 8192, 32768) x 128 query heads x 9 arms
//   Records per-head paired wins for exact non-parametric sign-test & Holm-Bonferroni!
// ============================================================================
static int run_quality(const std::string& out_json) {
    const char* dist_names[3] = {"spiky_sink", "needle_in_haystack", "heavy_tailed_outlier"};
    const int Ls[3] = {2048, 8192, 32768};
    const int B_eval = 4; // 4 * 32 = 128 independent query heads per (dist, L)
    const int N_HEADS = B_eval * H_Q; // 128

    struct ArmCfg {
        int id;
        int kf;
        int vf;
        int rot_qk;
        int rot_v;
    };
    const ArmCfg cfgs[9] = {
        {KV_BF16,          FMT_BF16, FMT_BF16, 0, 0},
        {KV_K8V8_FP8,      FMT_FP8,  FMT_FP8,  0, 0},
        {KV_K4V4,          FMT_FP4,  FMT_FP4,  0, 0},
        {KV_K4V8,          FMT_FP4,  FMT_INT8, 0, 0},
        {KV_K8V4,          FMT_INT8, FMT_FP4,  0, 0},
        {KV_K8V4_FP8,      FMT_FP8,  FMT_FP4,  0, 0},
        {KV_K8V4_FWHT_QK,  FMT_INT8, FMT_FP4,  1, 0},
        {KV_K8V4_FWHT,     FMT_INT8, FMT_FP4,  1, 1},
        {KV_K8V4_FWHT_FP8, FMT_FP8,  FMT_FP4,  1, 1}
    };

    size_t max_vecs = (size_t)B_eval * (size_t)H_KV * 32768u;
    float *d_Q = nullptr, *d_K_f32 = nullptr, *d_V_f32 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)N_HEADS * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K_f32, max_vecs * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V_f32, max_vecs * 128u * sizeof(float)));

    void *d_K_q = nullptr, *d_V_q = nullptr;
    float *d_K_sc = nullptr, *d_V_sc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_K_q, max_vecs * 256u));
    CUDA_CHECK(cudaMalloc(&d_V_q, max_vecs * 256u));
    CUDA_CHECK(cudaMalloc(&d_K_sc, max_vecs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V_sc, max_vecs * sizeof(float)));

    int* d_flip = nullptr;
    double *d_l1 = nullptr, *d_kl = nullptr, *d_mse = nullptr, *d_r2 = nullptr;
    unsigned long long *d_uf = nullptr, *d_nz = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flip, (size_t)N_HEADS * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_l1, (size_t)N_HEADS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_kl, (size_t)N_HEADS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_mse, (size_t)N_HEADS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r2, (size_t)N_HEADS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_uf, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_nz, sizeof(unsigned long long)));

    std::ostringstream js;
    js << std::setprecision(10);
    js << "{\n  \"B_eval\": " << B_eval << ",\n  \"H_q\": " << H_Q
       << ",\n  \"H_kv\": " << H_KV << ",\n  \"D\": " << HEAD_D
       << ",\n  \"heads_per_cell\": " << N_HEADS << ",\n  \"cells\": [\n";

    bool first_cell = true;
    for (int di = 0; di < 3; ++di) {
        for (int li = 0; li < 3; ++li) {
            int L = Ls[li];
            size_t n_vecs = (size_t)B_eval * (size_t)H_KV * (size_t)L;
            uint64_t seed = 0x51a0ULL + (uint64_t)di * 10007ULL + (uint64_t)L * 31ULL;
            k_gen_qkv_dist<<<512, 256>>>(d_Q, d_K_f32, d_V_f32, B_eval, L, di, seed);
            if (di == 1) {
                k_inject_needle<<<B_eval * H_KV, 128>>>(d_Q, d_K_f32, B_eval, L);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            int qgrid = (int)((n_vecs * 8u + 255u) / 256u);

            // Store per-arm per-head vectors for paired comparisons
            std::vector<std::vector<int>> flips(9, std::vector<int>(N_HEADS));
            std::vector<std::vector<double>> l1s(9, std::vector<double>(N_HEADS));
            std::vector<std::vector<double>> kls(9, std::vector<double>(N_HEADS));
            std::vector<std::vector<double>> mses(9, std::vector<double>(N_HEADS));
            std::vector<std::vector<double>> r2s(9, std::vector<double>(N_HEADS));
            double k_uf_rate[9] = {0}, v_uf_rate[9] = {0};

            for (int ai = 0; ai < 9; ++ai) {
                const auto& c = cfgs[ai];
                unsigned long long h_uf = 0, h_nz = 0;

                // Quantize K
                CUDA_CHECK(cudaMemset(d_uf, 0, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMemset(d_nz, 0, sizeof(unsigned long long)));
                if (c.kf == FMT_BF16) {
                    k_quant_kv_vec128<FMT_BF16, false><<<qgrid, 256>>>(d_K_f32, d_K_q, nullptr, nullptr, nullptr, n_vecs);
                } else if (c.kf == FMT_INT8) {
                    if (c.rot_qk) k_quant_kv_vec128<FMT_INT8, true><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, n_vecs);
                    else k_quant_kv_vec128<FMT_INT8, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, n_vecs);
                } else if (c.kf == FMT_FP8) {
                    if (c.rot_qk) k_quant_kv_vec128<FMT_FP8, true><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, n_vecs);
                    else k_quant_kv_vec128<FMT_FP8, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, nullptr, nullptr, n_vecs);
                } else {
                    k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_K_f32, d_K_q, d_K_sc, d_uf, d_nz, n_vecs);
                }
                CUDA_CHECK(cudaMemcpy(&h_uf, d_uf, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&h_nz, d_nz, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                k_uf_rate[ai] = (h_nz > 0) ? ((double)h_uf / (double)h_nz) : 0.0;

                // Quantize V
                CUDA_CHECK(cudaMemset(d_uf, 0, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMemset(d_nz, 0, sizeof(unsigned long long)));
                if (c.vf == FMT_BF16) {
                    k_quant_kv_vec128<FMT_BF16, false><<<qgrid, 256>>>(d_V_f32, d_V_q, nullptr, nullptr, nullptr, n_vecs);
                } else if (c.vf == FMT_INT8) {
                    k_quant_kv_vec128<FMT_INT8, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, n_vecs);
                } else if (c.vf == FMT_FP8) {
                    k_quant_kv_vec128<FMT_FP8, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, nullptr, nullptr, n_vecs);
                } else {
                    if (c.rot_v) k_quant_kv_vec128<FMT_FP4, true><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, d_uf, d_nz, n_vecs);
                    else k_quant_kv_vec128<FMT_FP4, false><<<qgrid, 256>>>(d_V_f32, d_V_q, d_V_sc, d_uf, d_nz, n_vecs);
                }
                CUDA_CHECK(cudaMemcpy(&h_uf, d_uf, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&h_nz, d_nz, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                v_uf_rate[ai] = (h_nz > 0) ? ((double)h_uf / (double)h_nz) : 0.0;

                k_eval_attn_quality_f64<<<N_HEADS, 128>>>(
                    d_Q, d_K_f32, d_V_f32, d_K_q, d_K_sc, d_V_q, d_V_sc,
                    c.kf, c.vf, c.rot_qk, c.rot_v, L,
                    d_flip, d_l1, d_kl, d_mse, d_r2, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());

                CUDA_CHECK(cudaMemcpy(flips[ai].data(), d_flip, N_HEADS * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(l1s[ai].data(), d_l1, N_HEADS * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(kls[ai].data(), d_kl, N_HEADS * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(mses[ai].data(), d_mse, N_HEADS * sizeof(double), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(r2s[ai].data(), d_r2, N_HEADS * sizeof(double), cudaMemcpyDeviceToHost));
            }

            if (!first_cell) js << ",\n";
            first_cell = false;
            js << "    {\n      \"dist\": \"" << dist_names[di] << "\", \"L\": " << L << ",\n      \"arms\": {\n";
            for (int ai = 0; ai < 9; ++ai) {
                auto mean_vec = [](const std::vector<double>& v) {
                    double s = 0.0;
                    for (double x : v) s += x;
                    return s / (double)v.size();
                };
                auto med_vec = [](std::vector<double> v) {
                    std::sort(v.begin(), v.end());
                    size_t n = v.size();
                    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
                };
                int flip_cnt = 0;
                for (int f : flips[ai]) flip_cnt += f;
                double kl_mean = mean_vec(kls[ai]);
                double kl_med = med_vec(kls[ai]);
                double l1_mean = mean_vec(l1s[ai]);
                double mse_mean = mean_vec(mses[ai]);
                double ref2_mean = mean_vec(r2s[ai]);
                double rel_rmse = std::sqrt(mse_mean / (ref2_mean + 1e-30));

                // Paired win counts vs K4V4 (idx 2), K4V8 (idx 3), K8V4 (idx 4)
                int kl_win_k4v4 = 0, kl_win_k4v8 = 0, kl_win_k8v4 = 0;
                int mse_win_k4v4 = 0, mse_win_k4v8 = 0, mse_win_k8v4 = 0;
                int flip_win_k4v8 = 0, flip_loss_k4v8 = 0;
                for (int h = 0; h < N_HEADS; ++h) {
                    if (kls[ai][h] < kls[2][h]) kl_win_k4v4++;
                    if (kls[ai][h] < kls[3][h]) kl_win_k4v8++;
                    if (kls[ai][h] < kls[4][h]) kl_win_k8v4++;
                    if (mses[ai][h] < mses[2][h]) mse_win_k4v4++;
                    if (mses[ai][h] < mses[3][h]) mse_win_k4v8++;
                    if (mses[ai][h] < mses[4][h]) mse_win_k8v4++;
                    if (flips[ai][h] < flips[3][h]) flip_win_k4v8++;
                    if (flips[ai][h] > flips[3][h]) flip_loss_k4v8++;
                }

                if (ai > 0) js << ",\n";
                js << "        \"" << kv_arm_name(cfgs[ai].id) << "\": {"
                   << "\"top1_flip_count\": " << flip_cnt
                   << ", \"top1_flip_rate\": " << ((double)flip_cnt / (double)N_HEADS)
                   << ", \"attn_l1_mean\": " << l1_mean
                   << ", \"attn_kl_mean\": " << kl_mean
                   << ", \"attn_kl_median\": " << kl_med
                   << ", \"out_mse_mean\": " << mse_mean
                   << ", \"out_rel_rmse\": " << rel_rmse
                   << ", \"k_e2m1_underflow_rate\": " << k_uf_rate[ai]
                   << ", \"v_e2m1_underflow_rate\": " << v_uf_rate[ai]
                   << ", \"kl_wins_vs_k4v4\": " << kl_win_k4v4
                   << ", \"kl_wins_vs_k4v8\": " << kl_win_k4v8
                   << ", \"kl_wins_vs_k8v4\": " << kl_win_k8v4
                   << ", \"mse_wins_vs_k4v4\": " << mse_win_k4v4
                   << ", \"mse_wins_vs_k4v8\": " << mse_win_k4v8
                   << ", \"mse_wins_vs_k8v4\": " << mse_win_k8v4
                   << ", \"flip_discordant_wins_vs_k4v8\": " << flip_win_k4v8
                   << ", \"flip_discordant_losses_vs_k4v8\": " << flip_loss_k4v8
                   << "}";
            }
            js << "\n      }\n    }";
            printf("[QUALITY] dist=%s L=%d K4V8_KL=%.3e K8V4_KL=%.3e K8V4_FWHT_KL=%.3e K4V8_flip=%.3f K8V4_FWHT_flip=%.3f V_uf=%.3f->%.3f\n",
                   dist_names[di], L,
                   [&](){double s=0;for(double x:kls[3])s+=x;return s/N_HEADS;}(),
                   [&](){double s=0;for(double x:kls[4])s+=x;return s/N_HEADS;}(),
                   [&](){double s=0;for(double x:kls[7])s+=x;return s/N_HEADS;}(),
                   [&](){int s=0;for(int x:flips[3])s+=x;return (double)s/N_HEADS;}(),
                   [&](){int s=0;for(int x:flips[7])s+=x;return (double)s/N_HEADS;}(),
                   v_uf_rate[4], v_uf_rate[7]);
            fflush(stdout);
        }
    }
    js << "\n  ]\n}\n";

    CUDA_CHECK(cudaFree(d_Q)); CUDA_CHECK(cudaFree(d_K_f32)); CUDA_CHECK(cudaFree(d_V_f32));
    CUDA_CHECK(cudaFree(d_K_q)); CUDA_CHECK(cudaFree(d_V_q));
    CUDA_CHECK(cudaFree(d_K_sc)); CUDA_CHECK(cudaFree(d_V_sc));
    CUDA_CHECK(cudaFree(d_flip)); CUDA_CHECK(cudaFree(d_l1)); CUDA_CHECK(cudaFree(d_kl));
    CUDA_CHECK(cudaFree(d_mse)); CUDA_CHECK(cudaFree(d_r2));
    CUDA_CHECK(cudaFree(d_uf)); CUDA_CHECK(cudaFree(d_nz));

    std::ofstream ofs(out_json);
    ofs << js.str();
    return 0;
}

// ============================================================================
// Mode 4: Cold-DRAM-Ring Live Blackwell Benchmark (--mode bench)
//   Part A: 6 Decode Attention Arms x B in {1,8,16} x L in {2048,8192,32768}
//   Part B: Arm 4 Full Braided Decode Layer vs 100% BF16 Layer x B in {1,8,16} x L in {2048,8192,32768}
// ============================================================================
static int run_bench(const std::string& out_json, const std::string& phase_file,
                     int min_ms_attn, int min_ms_layer, int sm_count, double mem_bw_gbs) {
    const int Bs[3] = {1, 8, 16};
    const int Ls[3] = {2048, 8192, 32768};
    const int attn_arms[6] = {KV_BF16, KV_K8V8_FP8, KV_K4V4, KV_K4V8, KV_K8V4, KV_K8V4_FWHT};

    std::ostringstream js;
    js << std::setprecision(8);
    js << "{\n  \"sm_count\": " << sm_count << ",\n  \"peak_bw_gbs\": " << mem_bw_gbs << ",\n";
    js << "  \"attention_bench\": [\n";

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // Shared scratch for Split-KV partials & Q/O
    float *d_Q = nullptr, *d_O = nullptr;
    __nv_bfloat16* d_O_bf16 = nullptr;
    float *d_pm = nullptr, *d_pl = nullptr, *d_po = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, 16u * H_Q * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O, 16u * H_Q * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O_bf16, 16u * H_Q * 128u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pm, 16u * H_Q * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pl, 16u * H_Q * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_po, 16u * H_Q * 128u * 128u * sizeof(float)));

    // Populate Q deterministically
    {
        std::vector<float> hq(16u * H_Q * 128u);
        uint64_t st = 0xabcde1234ULL;
        for (size_t i = 0; i < hq.size(); ++i) {
            float z1 = 0.0f;
            hq[i] = 0.5f * u64_to_normal_pair(splitmix64_step(st), splitmix64_step(st), z1);
        }
        CUDA_CHECK(cudaMemcpy(d_Q, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    bool first_ab = true;
    for (int bi = 0; bi < 3; ++bi) {
        int B = Bs[bi];
        for (int li = 0; li < 3; ++li) {
            int L = Ls[li];
            int S = choose_split_kv(B, L, sm_count);
            size_t vecs_per_slot = (size_t)B * (size_t)H_KV * (size_t)L;

            for (int ai = 0; ai < 6; ++ai) {
                int arm = attn_arms[ai];
                size_t bpt = kv_bytes_per_tok_head(arm);
                size_t bytes_per_slot = vecs_per_slot * bpt;
                // Cold DRAM ring >= 200 MiB (> 3x 64 MiB L2), capped so total <= 4.5 GiB
                size_t target_ring = 200ULL * 1024ULL * 1024ULL;
                int R = (int)((target_ring + bytes_per_slot - 1u) / bytes_per_slot);
                R = std::max(2, std::min(R, 64));
                while ((size_t)R * bytes_per_slot > 4500ULL * 1024ULL * 1024ULL && R > 2) R--;

                size_t k_b = (arm == KV_BF16) ? 256u : ((arm == KV_K4V4 || arm == KV_K4V8) ? 64u : 128u);
                size_t v_b = (arm == KV_BF16) ? 256u : ((arm == KV_K4V4 || arm == KV_K8V4 || arm == KV_K8V4_FWHT) ? 64u : 128u);
                bool has_sc = (arm != KV_BF16);

                size_t total_vecs = (size_t)R * vecs_per_slot;
                void *d_K_ring = nullptr, *d_V_ring = nullptr;
                float *d_Ksc_ring = nullptr, *d_Vsc_ring = nullptr;
                CUDA_CHECK(cudaMalloc(&d_K_ring, total_vecs * k_b));
                CUDA_CHECK(cudaMalloc(&d_V_ring, total_vecs * v_b));
                CUDA_CHECK(cudaMemset(d_K_ring, 0x3c, total_vecs * k_b));
                CUDA_CHECK(cudaMemset(d_V_ring, 0x24, total_vecs * v_b));
                if (has_sc) {
                    CUDA_CHECK(cudaMalloc(&d_Ksc_ring, total_vecs * sizeof(float)));
                    CUDA_CHECK(cudaMalloc(&d_Vsc_ring, total_vecs * sizeof(float)));
                    std::vector<float> hsc(vecs_per_slot, 0.05f);
                    for (int r = 0; r < R; ++r) {
                        CUDA_CHECK(cudaMemcpy(d_Ksc_ring + (size_t)r * vecs_per_slot, hsc.data(),
                                              vecs_per_slot * sizeof(float), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_Vsc_ring + (size_t)r * vecs_per_slot, hsc.data(),
                                              vecs_per_slot * sizeof(float), cudaMemcpyHostToDevice));
                    }
                }

                auto run_one = [&](int slot) {
                    const uint8_t* kp = reinterpret_cast<const uint8_t*>(d_K_ring) + (size_t)slot * vecs_per_slot * k_b;
                    const uint8_t* vp = reinterpret_cast<const uint8_t*>(d_V_ring) + (size_t)slot * vecs_per_slot * v_b;
                    const float* ksp = has_sc ? (d_Ksc_ring + (size_t)slot * vecs_per_slot) : nullptr;
                    const float* vsp = has_sc ? (d_Vsc_ring + (size_t)slot * vecs_per_slot) : nullptr;
                    launch_flashdecode(arm, d_Q, kp, ksp, vp, vsp,
                                       d_pm, d_pl, d_po, d_O, nullptr, B, L, S, D_MODEL, false);
                };

                // Warmup + calibration
                for (int i = 0; i < std::max(R, 8); ++i) run_one(i % R);
                CUDA_CHECK(cudaDeviceSynchronize());

                CUDA_CHECK(cudaEventRecord(ev0));
                int cal_iters = std::max(R, 12);
                for (int i = 0; i < cal_iters; ++i) run_one(i % R);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float cal_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&cal_ms, ev0, ev1));
                double est_ms = std::max(0.005, (double)cal_ms / (double)cal_iters);
                int iters = std::max(R * 2, (int)std::ceil((double)min_ms_attn / est_ms));
                iters = std::min(iters, 60000);

                std::string ptag = std::string("ATTN_") + kv_arm_name(arm) + "_B" + std::to_string(B) + "_L" + std::to_string(L);
                write_phase(phase_file, ptag);
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int i = 0; i < iters; ++i) run_one(i % R);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                write_phase(phase_file, "IDLE");

                float tot_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&tot_ms, ev0, ev1));
                double ms_per_iter = (double)tot_ms / (double)iters;
                double bw_gbs = ((double)bytes_per_slot / 1e9) / (ms_per_iter / 1e3);
                double sol_pct = (mem_bw_gbs > 0.0) ? (100.0 * bw_gbs / mem_bw_gbs) : 0.0;

                if (!first_ab) js << ",\n";
                first_ab = false;
                js << "    {\"phase\": \"" << ptag << "\", \"arm\": \"" << kv_arm_name(arm)
                   << "\", \"B\": " << B << ", \"L\": " << L << ", \"S\": " << S
                   << ", \"ring_slots\": " << R << ", \"ring_mib\": " << ((double)R * (double)bytes_per_slot / (1024.0 * 1024.0))
                   << ", \"bytes_per_iter\": " << bytes_per_slot
                   << ", \"iters\": " << iters << ", \"total_ms\": " << tot_ms
                   << ", \"ms_per_iter\": " << ms_per_iter
                   << ", \"eff_bw_gbs\": " << bw_gbs
                   << ", \"dram_sol_pct\": " << sol_pct << "}";

                printf("[ATTN] %-12s B=%2d L=%5d S=%2d R=%2d ms=%.4f bw=%.1f GB/s (%.1f%% SOL)\n",
                       kv_arm_name(arm), B, L, S, R, ms_per_iter, bw_gbs, sol_pct);
                fflush(stdout);

                CUDA_CHECK(cudaFree(d_K_ring));
                CUDA_CHECK(cudaFree(d_V_ring));
                if (has_sc) { CUDA_CHECK(cudaFree(d_Ksc_ring)); CUDA_CHECK(cudaFree(d_Vsc_ring)); }
            }
        }
    }
    js << "\n  ],\n";

    // ========================================================================
    // Part B: Arm 4 Full Braided Decode Layer vs 100% BF16 Decode Layer
    //   1 layer = QKV (6144x4096) + Decode Attn (H_q=32, H_kv=8, D=128, L) +
    //             O (4096x4096) + Res + GateUp (28672x4096) + SwiGLU + Down (4096x14336) + Res
    //   Cold DRAM ring of R_w = 2 full weight layers (303 MiB Joint1b / 872 MiB BF16 > 4.7x L2!)
    //   AND cold DRAM ring of R_kv KV caches (> 200 MiB > 3x L2!)
    // ========================================================================
    js << "  \"layer_bench\": [\n";
    constexpr int R_W = 2;
    JointWeightMat W_qkv[R_W], W_o[R_W], W_gu[R_W], W_dn[R_W];
    for (int r = 0; r < R_W; ++r) {
        W_qkv[r].allocate_and_quantize(D_QKV, D_MODEL, 1001ULL + r * 17ULL);
        W_o[r].allocate_and_quantize(D_MODEL, D_MODEL, 2002ULL + r * 17ULL);
        W_gu[r].allocate_and_quantize(D_GATE_UP, D_MODEL, 3003ULL + r * 17ULL);
        W_dn[r].allocate_and_quantize(D_MODEL, D_FFN, 4004ULL + r * 17ULL);
    }

    CublasLtRunner cb;
    cb.init();
    JointWorkspace jws;
    jws.init(16, D_GATE_UP, D_FFN);

    __nv_bfloat16 *d_X_in = nullptr, *d_X_mid = nullptr, *d_X_ffn = nullptr, *d_X_out = nullptr;
    float *d_QKV_buf = nullptr, *d_O_proj = nullptr, *d_GU_buf = nullptr, *d_DN_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X_in, 16u * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X_mid, 16u * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X_ffn, 16u * D_FFN * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X_out, 16u * D_MODEL * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_QKV_buf, 16u * D_QKV * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O_proj, 16u * D_MODEL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_GU_buf, 16u * D_GATE_UP * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_DN_buf, 16u * D_MODEL * sizeof(float)));

    {
        std::vector<__nv_bfloat16> hx(16u * D_MODEL);
        uint64_t st = 0xfeedfaceULL;
        for (size_t i = 0; i < hx.size(); ++i) {
            float z1 = 0.0f;
            hx[i] = __float2bfloat16_rn(0.3f * u64_to_normal_pair(splitmix64_step(st), splitmix64_step(st), z1));
        }
        CUDA_CHECK(cudaMemcpy(d_X_in, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_X_mid, 0, 16u * D_MODEL * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_X_ffn, 0, 16u * D_FFN * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_X_out, 0, 16u * D_MODEL * sizeof(__nv_bfloat16)));
    }

    // Weight bytes per layer
    const size_t w_elems_layer = (size_t)D_QKV * D_MODEL + (size_t)D_MODEL * D_MODEL +
                                 (size_t)D_GATE_UP * D_MODEL + (size_t)D_MODEL * D_FFN;
    const size_t w_bytes_bf16 = w_elems_layer * 2u;
    const size_t w_bytes_j1b = (w_elems_layer * 89u) / 128u; // 89 bits per 16 weights = 89/128 bytes/weight

    bool first_lb = true;
    for (int bi = 0; bi < 3; ++bi) {
        int B = Bs[bi];
        // Tune cuBLASLt plans for this B across all 4 projection shapes
        std::vector<__nv_bfloat16*> rqkv = {W_qkv[0].W_bf16, W_qkv[1].W_bf16};
        std::vector<__nv_bfloat16*> ro = {W_o[0].W_bf16, W_o[1].W_bf16};
        std::vector<__nv_bfloat16*> rgu = {W_gu[0].W_bf16, W_gu[1].W_bf16};
        std::vector<__nv_bfloat16*> rdn = {W_dn[0].W_bf16, W_dn[1].W_bf16};
        auto p_qkv = cb.tune(D_QKV, D_MODEL, B, rqkv, d_X_in, d_QKV_buf);
        auto p_o = cb.tune(D_MODEL, D_MODEL, B, ro, d_O_bf16, d_O_proj);
        auto p_gu = cb.tune(D_GATE_UP, D_MODEL, B, rgu, d_X_mid, d_GU_buf);
        auto p_dn = cb.tune(D_MODEL, D_FFN, B, rdn, d_X_ffn, d_DN_buf);

        for (int li = 0; li < 3; ++li) {
            int L = Ls[li];
            int S = choose_split_kv(B, L, sm_count);
            size_t vecs_per_slot = (size_t)B * (size_t)H_KV * (size_t)L;

            for (int mode = 0; mode < 2; ++mode) {
                bool is_braid = (mode == 1);
                int kv_arm = is_braid ? KV_K8V4_FWHT : KV_BF16;
                size_t bpt = kv_bytes_per_tok_head(kv_arm);
                size_t kv_bytes_slot = vecs_per_slot * bpt;
                size_t target_ring = 200ULL * 1024ULL * 1024ULL;
                int R_kv = (int)((target_ring + kv_bytes_slot - 1u) / kv_bytes_slot);
                R_kv = std::max(2, std::min(R_kv, 64));
                while ((size_t)R_kv * kv_bytes_slot > 4200ULL * 1024ULL * 1024ULL && R_kv > 2) R_kv--;

                size_t k_b = is_braid ? 128u : 256u;
                size_t v_b = is_braid ? 64u : 256u;
                size_t total_vecs = (size_t)R_kv * vecs_per_slot;

                void *d_K_ring = nullptr, *d_V_ring = nullptr;
                float *d_Ksc_ring = nullptr, *d_Vsc_ring = nullptr;
                CUDA_CHECK(cudaMalloc(&d_K_ring, total_vecs * k_b));
                CUDA_CHECK(cudaMalloc(&d_V_ring, total_vecs * v_b));
                CUDA_CHECK(cudaMemset(d_K_ring, 0x3c, total_vecs * k_b));
                CUDA_CHECK(cudaMemset(d_V_ring, 0x24, total_vecs * v_b));
                if (is_braid) {
                    CUDA_CHECK(cudaMalloc(&d_Ksc_ring, total_vecs * sizeof(float)));
                    CUDA_CHECK(cudaMalloc(&d_Vsc_ring, total_vecs * sizeof(float)));
                    std::vector<float> hsc(vecs_per_slot, 0.05f);
                    for (int r = 0; r < R_kv; ++r) {
                        CUDA_CHECK(cudaMemcpy(d_Ksc_ring + (size_t)r * vecs_per_slot, hsc.data(),
                                              vecs_per_slot * sizeof(float), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_Vsc_ring + (size_t)r * vecs_per_slot, hsc.data(),
                                              vecs_per_slot * sizeof(float), cudaMemcpyHostToDevice));
                    }
                }

                auto run_layer_step = [&](int iter) {
                    int rw = iter & 1;
                    int rk = iter % R_kv;
                    const uint8_t* kp = reinterpret_cast<const uint8_t*>(d_K_ring) + (size_t)rk * vecs_per_slot * k_b;
                    const uint8_t* vp = reinterpret_cast<const uint8_t*>(d_V_ring) + (size_t)rk * vecs_per_slot * v_b;
                    const float* ksp = is_braid ? (d_Ksc_ring + (size_t)rk * vecs_per_slot) : nullptr;
                    const float* vsp = is_braid ? (d_Vsc_ring + (size_t)rk * vecs_per_slot) : nullptr;

                    if (!is_braid) {
                        // 1. QKV projection (cuBLASLt BF16 -> [B, 6144], first 4096 floats per token = Q!)
                        cb.run(p_qkv, D_QKV, D_MODEL, B, W_qkv[rw].W_bf16, d_X_in, d_QKV_buf);
                        // 2. BF16 FlashDecoding Attention (reads Q directly from d_QKV_buf with stride D_QKV!)
                        launch_flashdecode(KV_BF16, d_QKV_buf, kp, nullptr, vp, nullptr,
                                           d_pm, d_pl, d_po, nullptr, d_O_bf16, B, L, S, D_QKV, true);
                        // 3. O projection + Residual
                        cb.run(p_o, D_MODEL, D_MODEL, B, W_o[rw].W_bf16, d_O_bf16, d_O_proj);
                        k_residual_f32_to_bf16<<<(B * D_MODEL + 255) / 256, 256>>>(d_X_in, d_O_proj, d_X_mid, B * D_MODEL);
                        // 4. Fused Gate+Up MLP + SwiGLU
                        cb.run(p_gu, D_GATE_UP, D_MODEL, B, W_gu[rw].W_bf16, d_X_mid, d_GU_buf);
                        k_swiglu_f32_to_bf16<<<(B * D_FFN + 255) / 256, 256>>>(d_GU_buf, d_X_ffn, B, D_FFN);
                        // 5. Down projection + Residual
                        cb.run(p_dn, D_MODEL, D_FFN, B, W_dn[rw].W_bf16, d_X_ffn, d_DN_buf);
                        k_residual_f32_to_bf16<<<(B * D_MODEL + 255) / 256, 256>>>(d_X_mid, d_DN_buf, d_X_out, B * D_MODEL);
                    } else {
                        // 1. QKV projection (Joint1b x 4/6: SIMT B=1 / TC HMMA B=8,16)
                        launch_joint1b46_proj(W_qkv[rw], d_X_in, d_QKV_buf, jws, B);
                        // 2. K8V4-FWHT FlashDecoding Attention (in-register Q FWHT + K8V4 + epilogue O FWHT)
                        launch_flashdecode(KV_K8V4_FWHT, d_QKV_buf, kp, ksp, vp, vsp,
                                           d_pm, d_pl, d_po, nullptr, d_O_bf16, B, L, S, D_QKV, true);
                        // 3. O projection + Residual
                        launch_joint1b46_proj(W_o[rw], d_O_bf16, d_O_proj, jws, B);
                        k_residual_f32_to_bf16<<<(B * D_MODEL + 255) / 256, 256>>>(d_X_in, d_O_proj, d_X_mid, B * D_MODEL);
                        // 4. Fused Gate+Up MLP + SwiGLU
                        launch_joint1b46_proj(W_gu[rw], d_X_mid, d_GU_buf, jws, B);
                        k_swiglu_f32_to_bf16<<<(B * D_FFN + 255) / 256, 256>>>(d_GU_buf, d_X_ffn, B, D_FFN);
                        // 5. Down projection + Residual
                        launch_joint1b46_proj(W_dn[rw], d_X_ffn, d_DN_buf, jws, B);
                        k_residual_f32_to_bf16<<<(B * D_MODEL + 255) / 256, 256>>>(d_X_mid, d_DN_buf, d_X_out, B * D_MODEL);
                    }
                };

                // Warmup + calibration
                for (int i = 0; i < std::max(R_kv, 6); ++i) run_layer_step(i);
                CUDA_CHECK(cudaDeviceSynchronize());

                CUDA_CHECK(cudaEventRecord(ev0));
                int cal_iters = std::max(R_kv, 8);
                for (int i = 0; i < cal_iters; ++i) run_layer_step(i);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float cal_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&cal_ms, ev0, ev1));
                double est_ms = std::max(0.05, (double)cal_ms / (double)cal_iters);
                int iters = std::max(R_kv * 2, (int)std::ceil((double)min_ms_layer / est_ms));
                iters = std::min(iters, 10000);

                std::string ptag = std::string("LAYER_") + (is_braid ? "braided_joint1b_k8v4_fwht" : "bf16_ref") +
                                   "_B" + std::to_string(B) + "_L" + std::to_string(L);
                write_phase(phase_file, ptag);
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int i = 0; i < iters; ++i) run_layer_step(i);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                write_phase(phase_file, "IDLE");

                float tot_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&tot_ms, ev0, ev1));
                double ms_per_iter = (double)tot_ms / (double)iters;
                double ms_per_tok = ms_per_iter / (double)B;
                size_t total_bytes = (is_braid ? w_bytes_j1b : w_bytes_bf16) + kv_bytes_slot;
                double bw_gbs = ((double)total_bytes / 1e9) / (ms_per_iter / 1e3);
                double sol_pct = (mem_bw_gbs > 0.0) ? (100.0 * bw_gbs / mem_bw_gbs) : 0.0;

                if (!first_lb) js << ",\n";
                first_lb = false;
                js << "    {\"phase\": \"" << ptag << "\", \"layer_arm\": \""
                   << (is_braid ? "braided_joint1b_k8v4_fwht" : "bf16_ref")
                   << "\", \"proj_path\": \"" << (is_braid ? (B == 1 ? "simt_joint1b46" : "tc_hmma_joint1b46") : "cublaslt_bf16")
                   << "\", \"B\": " << B << ", \"L\": " << L << ", \"S\": " << S
                   << ", \"ring_w\": " << R_W << ", \"ring_kv\": " << R_kv
                   << ", \"bytes_per_iter\": " << total_bytes
                   << ", \"iters\": " << iters << ", \"total_ms\": " << tot_ms
                   << ", \"ms_per_iter\": " << ms_per_iter
                   << ", \"ms_per_tok\": " << ms_per_tok
                   << ", \"eff_bw_gbs\": " << bw_gbs
                   << ", \"dram_sol_pct\": " << sol_pct << "}";

                printf("[LAYER] %-26s B=%2d L=%5d ms/step=%.4f ms/tok=%.4f bw=%.1f GB/s (%.1f%% SOL)\n",
                       is_braid ? "braided_joint1b_k8v4_fwht" : "bf16_ref",
                       B, L, ms_per_iter, ms_per_tok, bw_gbs, sol_pct);
                fflush(stdout);

                CUDA_CHECK(cudaFree(d_K_ring));
                CUDA_CHECK(cudaFree(d_V_ring));
                if (is_braid) { CUDA_CHECK(cudaFree(d_Ksc_ring)); CUDA_CHECK(cudaFree(d_Vsc_ring)); }
            }
        }
        p_qkv.destroy(); p_o.destroy(); p_gu.destroy(); p_dn.destroy();
    }
    js << "\n  ]\n}\n";

    for (int r = 0; r < R_W; ++r) {
        W_qkv[r].free_all(); W_o[r].free_all(); W_gu[r].free_all(); W_dn[r].free_all();
    }
    cb.destroy();
    jws.destroy();
    CUDA_CHECK(cudaFree(d_X_in)); CUDA_CHECK(cudaFree(d_X_mid));
    CUDA_CHECK(cudaFree(d_X_ffn)); CUDA_CHECK(cudaFree(d_X_out));
    CUDA_CHECK(cudaFree(d_QKV_buf)); CUDA_CHECK(cudaFree(d_O_proj));
    CUDA_CHECK(cudaFree(d_GU_buf)); CUDA_CHECK(cudaFree(d_DN_buf));
    CUDA_CHECK(cudaFree(d_Q)); CUDA_CHECK(cudaFree(d_O)); CUDA_CHECK(cudaFree(d_O_bf16));
    CUDA_CHECK(cudaFree(d_pm)); CUDA_CHECK(cudaFree(d_pl)); CUDA_CHECK(cudaFree(d_po));
    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));

    std::ofstream ofs(out_json);
    ofs << js.str();
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = "verify";
    std::string out_json = "out.json";
    std::string phase_file = "";
    int min_ms_attn = 350;
    int min_ms_layer = 900;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--phase-file" && i + 1 < argc) phase_file = argv[++i];
        else if (a == "--min-ms-attn" && i + 1 < argc) min_ms_attn = std::atoi(argv[++i]);
        else if (a == "--min-ms-layer" && i + 1 < argc) min_ms_layer = std::atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int sm_count = prop.multiProcessorCount;
    int mem_clk_khz = 0;
    int mem_bus_bits = prop.memoryBusWidth;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0));
    double peak_bw_gbs = 2.0 * (double)mem_clk_khz * 1e3 * ((double)mem_bus_bits / 8.0) / 1e9;

    printf("[GPU] %s cc=%d.%d SMs=%d mem_bw_est=%.1f GB/s mode=%s\n",
           prop.name, prop.major, prop.minor, sm_count, peak_bw_gbs, mode.c_str());

    if (mode == "verify") return run_verify(out_json, sm_count);
    if (mode == "sanitizer_smoke") return run_sanitizer_smoke(sm_count);
    if (mode == "quality") return run_quality(out_json);
    if (mode == "bench") return run_bench(out_json, phase_file, min_ms_attn, min_ms_layer, sm_count, peak_bw_gbs);

    fprintf(stderr, "Unknown --mode: %s\n", mode.c_str());
    return 1;
}
