// SPDX-License-Identifier: Apache-2.0
// Blackwell sm_120a Fused Zero-Inner-Loop-FWHT Dual-Projection Joint1b x 4/6 Decode GEMV
// & Single-Pass In-Register TubeGuard Top-2 Margin LM-Head Epilogue Benchmark.
//
// Core Algebraic Identity (H_16^T = H_16):
//   (mu * 1 + H_16 * z)^T x = mu * (1^T x) + z^T (H_16 * x)
// Precomputing (x_raw, x_fwht = H_16 x, x_sum = 1^T x) once per activation vector
// (O(BK), amortized over all N output rows) removes 100% of Hadamard butterflies from
// the O(NK) GEMV inner loop, leaving one predicated register select + one FMA per block.

#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda/atomic>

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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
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

#define CUBLAS_CHECK(call)                                                                   \
    do {                                                                                     \
        cublasStatus_t _s = (call);                                                          \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                   \
            fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

// ============================================================================
// Phase Tagging for 10 Hz NVML Logger
// ============================================================================
static std::string g_phase_file;
static void set_phase(const std::string& p) {
    if (g_phase_file.empty()) return;
    std::ofstream ofs(g_phase_file, std::ios::trunc);
    if (ofs) {
        ofs << p << "\n";
        ofs.flush();
    }
}

// ============================================================================
// Independent Software IEEE-754 / E2M1 / UE4M3 / FP16 / BF16 Converters
// ============================================================================
__host__ __device__ __forceinline__ uint64_t splitmix64_step(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__host__ __device__ __forceinline__ float u64_to_unit_f32(uint64_t u) {
    return ((float)(u >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

__host__ __device__ __forceinline__ uint8_t sw_float_to_e2m1_nibble(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag = 0u;
    if (ax < 0.25f) mag = 0u;
    else if (ax == 0.25f) mag = 0u;
    else if (ax < 0.75f) mag = 1u;
    else if (ax == 0.75f) mag = 2u;
    else if (ax < 1.25f) mag = 2u;
    else if (ax == 1.25f) mag = 2u;
    else if (ax < 1.75f) mag = 3u;
    else if (ax == 1.75f) mag = 4u;
    else if (ax < 2.5f) mag = 4u;
    else if (ax == 2.5f) mag = 4u;
    else if (ax < 3.5f) mag = 5u;
    else if (ax == 3.5f) mag = 6u;
    else if (ax < 5.0f) mag = 6u;
    else if (ax == 5.0f) mag = 6u;
    else mag = 7u;
    return (uint8_t)(sign | mag);
}

__host__ __device__ __forceinline__ float sw_e2m1_nibble_to_float(uint8_t nib) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = LUT[nib & 7u];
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

static inline float host_bf16_to_float(__nv_bfloat16 b) {
    uint16_t u = 0;
    memcpy(&u, &b, sizeof(u));
    uint32_t bits = ((uint32_t)u) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void host_fwht16_f64(double v[16]) {
    for (int len = 1; len < 16; len <<= 1) {
        for (int i = 0; i < 16; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                double a = v[i + j];
                double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 16; ++i) v[i] *= 0.25;
}

// ============================================================================
// Native sm_120a Hardware FP4 / FP8 / FP16 Converters
// ============================================================================
__device__ __forceinline__ uint8_t dev_pack_e2m1x2(float a, float b) {
#if defined(HAS_CUDA_FP4_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    float2 v2 = make_float2(a, b);
    __nv_fp4x2_storage_t p = __nv_cvt_float2_to_fp4x2(v2, __NV_E2M1, cudaRoundNearest);
    return (uint8_t)p;
#else
    return (uint8_t)(sw_float_to_e2m1_nibble(a) | (sw_float_to_e2m1_nibble(b) << 4));
#endif
}

__device__ __forceinline__ __half2 dev_unpack_e2m1x2_h2(uint8_t packed) {
#if defined(HAS_CUDA_FP4_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)packed, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&h2);
#else
    return __floats2half2_rn(sw_e2m1_nibble_to_float(packed & 0xFu),
                             sw_e2m1_nibble_to_float((packed >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float2 dev_unpack_e2m1x2(uint8_t packed) {
    return __half22float2(dev_unpack_e2m1x2_h2(packed));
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
// ============================================================================
__device__ __forceinline__ void warp4_fwht16_inplace(float& a0, float& a1, float& a2, float& a3, int sub) {
    float u0 = __fadd_rn(a0, a1);
    float u1 = __fsub_rn(a0, a1);
    float u2 = __fadd_rn(a2, a3);
    float u3 = __fsub_rn(a2, a3);

    float t0 = __fadd_rn(u0, u2);
    float t2 = __fsub_rn(u0, u2);
    float t1 = __fadd_rn(u1, u3);
    float t3 = __fsub_rn(u1, u3);

    float p0 = __shfl_xor_sync(0xffffffffu, t0, 1);
    float p1 = __shfl_xor_sync(0xffffffffu, t1, 1);
    float p2 = __shfl_xor_sync(0xffffffffu, t2, 1);
    float p3 = __shfl_xor_sync(0xffffffffu, t3, 1);
    bool hi1 = (sub & 1) != 0;
    t0 = hi1 ? __fsub_rn(p0, t0) : __fadd_rn(t0, p0);
    t1 = hi1 ? __fsub_rn(p1, t1) : __fadd_rn(t1, p1);
    t2 = hi1 ? __fsub_rn(p2, t2) : __fadd_rn(t2, p2);
    t3 = hi1 ? __fsub_rn(p3, t3) : __fadd_rn(t3, p3);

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

// ============================================================================
// Realistic Mixed LLM Weight & Activation Synthesis (Deterministic SplitMix64)
// ============================================================================
__global__ void k_init_mixed_weights_and_bf16(float* __restrict__ W_fp32,
                                              __nv_bfloat16* __restrict__ W_bf16,
                                              int N, int K, uint64_t seed) {
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blocks = ((int64_t)N * (int64_t)K) >> 4;
    if (blk >= total_blocks) return;

    uint64_t st = seed ^ ((uint64_t)blk * 0x9e3779b97f4a7c15ULL);
    int regime = (int)(splitmix64_step(st) % 100ULL);
    float dc = 0.0f;
    float sigma = 0.035f;
    int spike_idx = -1;
    float spike_val = 0.0f;
    bool walsh_mode = false;

    if (regime < 35) {
        // Zero-mean Gaussian
        sigma = 0.040f;
    } else if (regime < 68) {
        // Channel DC-shifted Gaussian (strongly favors MC-FWHT_16 4/6: gate=1)
        float u = u64_to_unit_f32(splitmix64_step(st)) * 2.0f - 1.0f;
        dc = (u >= 0.0f ? 0.08f : -0.08f) + 0.14f * u;
        sigma = 0.025f;
    } else if (regime < 88) {
        // Heavy-tailed 1-sparse outlier (strongly favors raw 4/6: gate=0)
        sigma = 0.020f;
        spike_idx = (int)(splitmix64_step(st) & 15ULL);
        float sgn = (splitmix64_step(st) & 1ULL) ? 1.0f : -1.0f;
        spike_val = sgn * (0.28f + 0.18f * u64_to_unit_f32(splitmix64_step(st)));
    } else {
        // Structured bimodal / Walsh-like
        walsh_mode = true;
        dc = 0.05f * (u64_to_unit_f32(splitmix64_step(st)) * 2.0f - 1.0f);
        sigma = 0.015f;
    }

    int64_t base = blk << 4;
    float vals[16];
    for (int i = 0; i < 16; i += 2) {
        float u1 = fmaxf(u64_to_unit_f32(splitmix64_step(st)), 1e-6f);
        float u2 = u64_to_unit_f32(splitmix64_step(st));
        float r = sqrtf(-2.0f * logf(u1));
        float ang = 6.2831853071795864f * u2;
        vals[i] = dc + sigma * r * cosf(ang);
        vals[i + 1] = dc + sigma * r * sinf(ang);
    }
    if (spike_idx >= 0) {
        vals[spike_idx] += spike_val;
    }
    if (walsh_mode) {
        float amp = 0.12f;
        for (int i = 0; i < 16; ++i) {
            vals[i] += (__popc(i & 5) & 1) ? -amp : amp;
        }
    }
    for (int i = 0; i < 16; ++i) {
        W_fp32[base + i] = vals[i];
        W_bf16[base + i] = __float2bfloat16_rn(vals[i]);
    }
}

__global__ void k_compute_block_amaxes(const float* __restrict__ W,
                                       float* __restrict__ out_raw_amax,
                                       float* __restrict__ out_mc_amax,
                                       int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);
    float4 v = valid ? reinterpret_cast<const float4*>(W)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float raw_a = block16_reduce_amax4(v.x, v.y, v.z, v.w);

    float mu_raw = __fmul_rn(block16_reduce_sum4(v.x, v.y, v.z, v.w), 0.0625f);
    float mu_f = dev_fp16_to_float(dev_float_to_fp16(mu_raw));
    float h0 = __fsub_rn(v.x, mu_f);
    float h1 = __fsub_rn(v.y, mu_f);
    float h2 = __fsub_rn(v.z, mu_f);
    float h3 = __fsub_rn(v.w, mu_f);
    warp4_fwht16_inplace(h0, h1, h2, h3, sub);
    if (sub == 0) h0 = 0.0f;
    float mc_a = block16_reduce_amax4(h0, h1, h2, h3);

    __shared__ float s_raw[256];
    __shared__ float s_mc[256];
    s_raw[threadIdx.x] = (valid && sub == 0) ? raw_a : 0.0f;
    s_mc[threadIdx.x] = (valid && sub == 0) ? mc_a : 0.0f;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_raw[threadIdx.x] = fmaxf(s_raw[threadIdx.x], s_raw[threadIdx.x + stride]);
            s_mc[threadIdx.x] = fmaxf(s_mc[threadIdx.x], s_mc[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMax(reinterpret_cast<unsigned int*>(out_raw_amax), __float_as_uint(s_raw[0]));
        atomicMax(reinterpret_cast<unsigned int*>(out_mc_amax), __float_as_uint(s_mc[0]));
    }
}

// ============================================================================
// Offline Weight Quantizers (Exact Parity with Plain / 4/6 / Joint1b x 4/6)
// ============================================================================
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
    uint8_t b0 = sel4 ? b4_0 : b6_0;
    uint8_t b1 = sel4 ? b4_1 : b6_1;
    Quant46Result res;
    res.q16 = (uint16_t)b0 | ((uint16_t)b1 << 8);
    res.sc_u8 = sel4 ? sc4_u8 : sc6_u8;
    res.sel4 = sel4;
    res.sse = sel4 ? sse4 : sse6;
    return res;
}

__global__ void k_quant_plain_nvfp4(const float* __restrict__ W,
                                    uint8_t* __restrict__ Q,
                                    uint8_t* __restrict__ S,
                                    float gs_plain,
                                    int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);
    float4 v = valid ? reinterpret_cast<const float4*>(W)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float amax = block16_reduce_amax4(v.x, v.y, v.z, v.w);
    float inv_g6 = (gs_plain > 0.0f) ? __fdiv_rn(1.0f, __fmul_rn(6.0f, gs_plain)) : 0.0f;
    uint8_t sc_u8 = dev_float_to_ue4m3(__fmul_rn(amax, inv_g6));
    float sc = __fmul_rn(dev_ue4m3_to_float(sc_u8), gs_plain);
    float inv_sc = (sc > 0.0f) ? __fdiv_rn(1.0f, sc) : 0.0f;
    uint8_t b0 = dev_pack_e2m1x2(__fmul_rn(v.x, inv_sc), __fmul_rn(v.y, inv_sc));
    uint8_t b1 = dev_pack_e2m1x2(__fmul_rn(v.z, inv_sc), __fmul_rn(v.w, inv_sc));
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = (uint16_t)b0 | ((uint16_t)b1 << 8);
        if (sub == 0) S[blk] = sc_u8;
    }
}

__global__ void k_quant_fouroversix_nvfp4(const float* __restrict__ W,
                                          uint8_t* __restrict__ Q,
                                          uint8_t* __restrict__ S,
                                          unsigned long long* __restrict__ sel4_count,
                                          float gs_raw_46,
                                          int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);
    float4 v = valid ? reinterpret_cast<const float4*>(W)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    Quant46Result r = quant46_reg4(v.x, v.y, v.z, v.w, gs_raw_46);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = r.q16;
        if (sub == 0) {
            S[blk] = r.sc_u8;
            if (r.sel4 && sel4_count) atomicAdd(sel4_count, 1ULL);
        }
    }
}

// Joint1b x 4/6 quantizer:
// GATE_BITS stores 1 bit per 16-weight block: gate=1 -> MC-FWHT_16 4/6, gate=0 -> raw 4/6.
__global__ void k_quant_joint1b46_nvfp4(const float* __restrict__ W,
                                        uint8_t* __restrict__ Q,
                                        uint8_t* __restrict__ S,
                                        uint16_t* __restrict__ MU_FP16,
                                        uint8_t* __restrict__ GATE_BITS,
                                        unsigned long long* __restrict__ gate1_count,
                                        unsigned long long* __restrict__ sel4_count,
                                        float gs_raw_46,
                                        float gs_mc_46,
                                        int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
    int64_t warp_global = tid >> 5;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(W)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);

    // Candidate 0: raw 4/6
    Quant46Result r_raw = quant46_reg4(v.x, v.y, v.z, v.w, gs_raw_46);

    // Candidate 1: MC-FWHT_16 + fp16-mu + 4/6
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
    float L0 = r_raw.sse;
    float L1 = __fadd_rn(r_mc.sse, dc_err);

    // gate = 1 iff MC-FWHT_16 4/6 strictly beats raw 4/6
    bool gate = (L1 < L0);
    uint16_t q_out = gate ? r_mc.q16 : r_raw.q16;
    uint8_t sc_out = gate ? r_mc.sc_u8 : r_raw.sc_u8;
    bool sel4_out = gate ? r_mc.sel4 : r_raw.sel4;

    uint32_t gmask = __ballot_sync(0xffffffffu, gate ? 1 : 0);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = q_out;
        if (sub == 0) {
            S[blk] = sc_out;
            MU_FP16[blk] = gate ? mu_h : (uint16_t)0u;
            if (gate && gate1_count) atomicAdd(gate1_count, 1ULL);
            if (sel4_out && sel4_count) atomicAdd(sel4_count, 1ULL);
        }
        if (lane == 0) {
            GATE_BITS[warp_global] = pack_warp8_byte(gmask);
        }
    }
}

// ============================================================================
// Explicit Dequantizers & FP64 Reference GEMV (0-Shared-Code Correctness Oracle)
// ============================================================================
__global__ void k_dequant_plain_nvfp4(const uint8_t* __restrict__ Q,
                                      const uint8_t* __restrict__ S,
                                      float* __restrict__ OUT,
                                      float gs,
                                      int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    if (blk >= n_blocks) return;
    float sc = __fmul_rn(dev_ue4m3_to_float(S[blk]), gs);
    uint16_t p2 = reinterpret_cast<const uint16_t*>(Q)[tid];
    float2 v01 = dev_unpack_e2m1x2((uint8_t)(p2 & 0xFFu));
    float2 v23 = dev_unpack_e2m1x2((uint8_t)((p2 >> 8) & 0xFFu));
    reinterpret_cast<float4*>(OUT)[tid] = make_float4(
        __fmul_rn(v01.x, sc), __fmul_rn(v01.y, sc),
        __fmul_rn(v23.x, sc), __fmul_rn(v23.y, sc));
}

__global__ void k_dequant_joint1b46_nvfp4(const uint8_t* __restrict__ Q,
                                          const uint8_t* __restrict__ S,
                                          const uint16_t* __restrict__ MU_FP16,
                                          const uint8_t* __restrict__ GATE_BITS,
                                          float* __restrict__ OUT,
                                          float gs_raw_46,
                                          float gs_mc_46,
                                          int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);

    bool gate = false;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, mu = 0.f;
    if (valid) {
        gate = (((GATE_BITS[blk >> 3] >> (blk & 7)) & 1u) != 0u);
        float gs_dom = gate ? gs_mc_46 : gs_raw_46;
        float sc = __fmul_rn(dev_ue4m3_to_float(S[blk]), gs_dom);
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
    if (valid) {
        reinterpret_cast<float4*>(OUT)[tid] = make_float4(r0, r1, r2, r3);
    }
}

__global__ void k_gemv_fp64_ref(const float* __restrict__ W_deq,
                                const __nv_bfloat16* __restrict__ X_bf16,
                                double* __restrict__ Y_f64,
                                int N, int K, int B) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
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

// ============================================================================
// O(BK) Activation Packing & Dual-Projection Pre-Transform:
// Stores block-major [K_b][B][16 half] (eliminating power-of-2 L1 set conflicts
// for B in {4, 8} and matching native sm_120a F2FP.F16.E2M1 -> HFMA2 inner dots)
// and [K_b][B] FP32 block sums.
// ============================================================================
__global__ void k_pack_x_h2(const __nv_bfloat16* __restrict__ X_bf16,
                            __half* __restrict__ X_raw_h2,
                            int B, int K) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int K_b = K >> 4;
    int total_blocks = B * K_b;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    if (blk >= total_blocks) return;

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X_bf16) + (size_t)tid * 2;
    float2 f01 = __bfloat1622float2(x2[0]);
    float2 f23 = __bfloat1622float2(x2[1]);
    int t = blk / K_b;
    int kb = blk - t * K_b;
    size_t out_blk = (size_t)kb * (size_t)B + (size_t)t;
    reinterpret_cast<uint2*>(X_raw_h2)[out_blk * 4u + (size_t)sub] =
        dev_pack_f4_to_h2x2(f01.x, f01.y, f23.x, f23.y);
}

__global__ void k_pretransform_x_dual(const __nv_bfloat16* __restrict__ X_bf16,
                                      __half* __restrict__ X_raw_h2,
                                      __half* __restrict__ X_fwht_h2,
                                      float* __restrict__ X_sum,
                                      int B, int K) {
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
        a0 = f01.x;
        a1 = f01.y;
        a2 = f23.x;
        a3 = f23.y;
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
        if (sub == 0) {
            X_sum[out_blk] = s;
        }
    }
}

// ============================================================================
// Shared Register-Resident Native F2FP.F16.E2M1 -> HFMA2 Block-16 Dot Helpers
// (0 B SMEM, 0 Spills, block scale sc factored outside 16-elem inner dot!)
// ============================================================================
template <int B_CONST>
__device__ __forceinline__ void accum_block16_h2(
    uint32_t q_lo, uint32_t q_hi, float sc,
    const uint4* __restrict__ X_h2_u4,
    int blk_idx,
    float acc[B_CONST]
) {
    const uint4* x_base = X_h2_u4 + (size_t)blk_idx * (size_t)B_CONST * 2u;
    if constexpr (B_CONST == 1) {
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
        acc[0] = fmaf(sc, df.x + df.y, acc[0]);
    } else {
        __half2 w0 = dev_unpack_e2m1x2_h2((uint8_t)(q_lo & 0xFFu));
        __half2 w1 = dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 8) & 0xFFu));
        __half2 w2 = dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 16) & 0xFFu));
        __half2 w3 = dev_unpack_e2m1x2_h2((uint8_t)(q_lo >> 24));
        __half2 w4 = dev_unpack_e2m1x2_h2((uint8_t)(q_hi & 0xFFu));
        __half2 w5 = dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 8) & 0xFFu));
        __half2 w6 = dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 16) & 0xFFu));
        __half2 w7 = dev_unpack_e2m1x2_h2((uint8_t)(q_hi >> 24));
        #pragma unroll
        for (int t = 0; t < B_CONST; ++t) {
            uint4 xlo = __ldg(x_base + (size_t)t * 2u);
            uint4 xhi = __ldg(x_base + (size_t)t * 2u + 1u);
            __half2 d0 = __hmul2(w0, *reinterpret_cast<const __half2*>(&xlo.x));
            __half2 d1 = __hmul2(w1, *reinterpret_cast<const __half2*>(&xlo.y));
            d0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xlo.z), d0);
            d1 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xlo.w), d1);
            d0 = __hfma2(w4, *reinterpret_cast<const __half2*>(&xhi.x), d0);
            d1 = __hfma2(w5, *reinterpret_cast<const __half2*>(&xhi.y), d1);
            d0 = __hfma2(w6, *reinterpret_cast<const __half2*>(&xhi.z), d0);
            d1 = __hfma2(w7, *reinterpret_cast<const __half2*>(&xhi.w), d1);
            float2 df = __half22float2(__hadd2(d0, d1));
            acc[t] = fmaf(sc, df.x + df.y, acc[t]);
        }
    }
}

template <int B_CONST>
__device__ __forceinline__ void accum_block16_dualproj(
    uint32_t q_lo, uint32_t q_hi, float sc, float mu, bool gate,
    const uint4* __restrict__ X_raw_u4,
    const uint4* __restrict__ X_fwht_u4,
    const float* __restrict__ X_sum,
    int blk_idx,
    float acc[B_CONST]
) {
    const uint4* x_src = gate ? X_fwht_u4 : X_raw_u4;
    const uint4* x_base = x_src + (size_t)blk_idx * (size_t)B_CONST * 2u;
    const float* s_base = X_sum + (size_t)blk_idx * (size_t)B_CONST;
    if constexpr (B_CONST == 1) {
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
        float s_dot = fmaf(sc, df.x + df.y, acc[0]);
        acc[0] = fmaf(mu, __ldg(s_base), s_dot);
    } else {
        __half2 w0 = dev_unpack_e2m1x2_h2((uint8_t)(q_lo & 0xFFu));
        __half2 w1 = dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 8) & 0xFFu));
        __half2 w2 = dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 16) & 0xFFu));
        __half2 w3 = dev_unpack_e2m1x2_h2((uint8_t)(q_lo >> 24));
        __half2 w4 = dev_unpack_e2m1x2_h2((uint8_t)(q_hi & 0xFFu));
        __half2 w5 = dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 8) & 0xFFu));
        __half2 w6 = dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 16) & 0xFFu));
        __half2 w7 = dev_unpack_e2m1x2_h2((uint8_t)(q_hi >> 24));
        #pragma unroll
        for (int t = 0; t < B_CONST; ++t) {
            uint4 xlo = __ldg(x_base + (size_t)t * 2u);
            uint4 xhi = __ldg(x_base + (size_t)t * 2u + 1u);
            __half2 d0 = __hmul2(w0, *reinterpret_cast<const __half2*>(&xlo.x));
            __half2 d1 = __hmul2(w1, *reinterpret_cast<const __half2*>(&xlo.y));
            d0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xlo.z), d0);
            d1 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xlo.w), d1);
            d0 = __hfma2(w4, *reinterpret_cast<const __half2*>(&xhi.x), d0);
            d1 = __hfma2(w5, *reinterpret_cast<const __half2*>(&xhi.y), d1);
            d0 = __hfma2(w6, *reinterpret_cast<const __half2*>(&xhi.z), d0);
            d1 = __hfma2(w7, *reinterpret_cast<const __half2*>(&xhi.w), d1);
            float2 df = __half22float2(__hadd2(d0, d1));
            float s_dot = fmaf(sc, df.x + df.y, acc[t]);
            acc[t] = fmaf(mu, __ldg(s_base + t), s_dot);
        }
    }
}

template <int B_CONST>
__device__ __forceinline__ void warp_reduce_sum_b(float acc[B_CONST]) {
    #pragma unroll
    for (int t = 0; t < B_CONST; ++t) {
        float v = acc[t];
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        acc[t] = v;
    }
}

// ============================================================================
// Arm 1: Fused Plain NVFP4 Decode GEMV (4.5 bpw, 0 B SMEM, 0 Spills)
// 4 warps/CTA (128 threads), 1 warp = 1 output row, LDG.E.128 (2 blocks/lane)
// ============================================================================
template <int B_CONST>
__global__ void __launch_bounds__(128) k_gemv_plain_nvfp4(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X_raw_h2,
    float* __restrict__ Y,
    float gs_plain,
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
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_raw_h2);

    float acc[B_CONST];
    #pragma unroll
    for (int t = 0; t < B_CONST; ++t) acc[t] = 0.0f;

    if constexpr (B_CONST == 1) {
        #pragma unroll 2
        for (int pair = lane; pair < n_pairs; pair += 32) {
            uint4 qv = Q_row[pair];
            uint16_t sv = S_row[pair];
            float sc0 = dev_ue4m3_to_float((uint8_t)(sv & 0xFFu)) * gs_plain;
            float sc1 = dev_ue4m3_to_float((uint8_t)(sv >> 8)) * gs_plain;
            int b0 = pair << 1;
            accum_block16_h2<B_CONST>(qv.x, qv.y, sc0, X_u4, b0, acc);
            accum_block16_h2<B_CONST>(qv.z, qv.w, sc1, X_u4, b0 + 1, acc);
        }
    } else {
        #pragma unroll 1
        for (int pair = lane; pair < n_pairs; pair += 32) {
            uint4 qv = Q_row[pair];
            uint16_t sv = S_row[pair];
            float sc0 = dev_ue4m3_to_float((uint8_t)(sv & 0xFFu)) * gs_plain;
            float sc1 = dev_ue4m3_to_float((uint8_t)(sv >> 8)) * gs_plain;
            int b0 = pair << 1;
            accum_block16_h2<B_CONST>(qv.x, qv.y, sc0, X_u4, b0, acc);
            accum_block16_h2<B_CONST>(qv.z, qv.w, sc1, X_u4, b0 + 1, acc);
        }
    }

    warp_reduce_sum_b<B_CONST>(acc);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_CONST; ++t) {
            Y[(size_t)t * (size_t)N + (size_t)row] = acc[t];
        }
    }
}

// ============================================================================
// Arm 2: Fused Adaptive 4/6 (fouroversix) Decode GEMV (4.5 bpw, branchless 4/6)
// Distinct kernel instantiation for independent ptxas/cuobjdump/ncu profiling.
// ============================================================================
template <int B_CONST>
__global__ void __launch_bounds__(128) k_gemv_fouroversix_nvfp4(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X_raw_h2,
    float* __restrict__ Y,
    float gs_raw_46,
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
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X_raw_h2);

    float acc[B_CONST];
    #pragma unroll
    for (int t = 0; t < B_CONST; ++t) acc[t] = 0.0f;

    if constexpr (B_CONST == 1) {
        #pragma unroll 2
        for (int pair = lane; pair < n_pairs; pair += 32) {
            uint4 qv = Q_row[pair];
            uint16_t sv = S_row[pair];
            // Branchless Adaptive 4/6: max=4 (1.5x scale) and max=6 share identical UE4M3 decode.
            float sc0 = dev_ue4m3_to_float((uint8_t)(sv & 0xFFu)) * gs_raw_46;
            float sc1 = dev_ue4m3_to_float((uint8_t)(sv >> 8)) * gs_raw_46;
            int b0 = pair << 1;
            accum_block16_h2<B_CONST>(qv.x, qv.y, sc0, X_u4, b0, acc);
            accum_block16_h2<B_CONST>(qv.z, qv.w, sc1, X_u4, b0 + 1, acc);
        }
    } else {
        #pragma unroll 1
        for (int pair = lane; pair < n_pairs; pair += 32) {
            uint4 qv = Q_row[pair];
            uint16_t sv = S_row[pair];
            float sc0 = dev_ue4m3_to_float((uint8_t)(sv & 0xFFu)) * gs_raw_46;
            float sc1 = dev_ue4m3_to_float((uint8_t)(sv >> 8)) * gs_raw_46;
            int b0 = pair << 1;
            accum_block16_h2<B_CONST>(qv.x, qv.y, sc0, X_u4, b0, acc);
            accum_block16_h2<B_CONST>(qv.z, qv.w, sc1, X_u4, b0 + 1, acc);
        }
    }

    warp_reduce_sum_b<B_CONST>(acc);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_CONST; ++t) {
            Y[(size_t)t * (size_t)N + (size_t)row] = acc[t];
        }
    }
}

// ============================================================================
// Arm 3: Fused Joint1b x 4/6 Dual-Projection Decode GEMV (5.5625 bpw)
// ZERO inner-loop FWHT butterflies, 0 B SMEM, 0 Spills, LDG.E.128 coalesced!
// ============================================================================
template <int B_CONST>
__device__ __forceinline__ void eval_row_joint1b46_dualproj(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    const uint4* __restrict__ X_raw_u4,
    const uint4* __restrict__ X_fwht_u4,
    const float* __restrict__ X_sum,
    float gs_raw_46,
    float gs_mc_46,
    int row, int K, int lane,
    float acc[B_CONST]
) {
    int K_b = K >> 4;
    int n_pairs = K_b >> 1;

    const uint4* Q_row = reinterpret_cast<const uint4*>(Q + (size_t)row * (size_t)(K >> 1));
    const uint16_t* S_row = reinterpret_cast<const uint16_t*>(S + (size_t)row * (size_t)K_b);
    const uint32_t* MU_row = reinterpret_cast<const uint32_t*>(MU_FP16 + (size_t)row * (size_t)K_b);
    const uint64_t* GATE_row64 = reinterpret_cast<const uint64_t*>(GATE_BITS + (size_t)row * (size_t)(K_b >> 3));

    #pragma unroll
    for (int t = 0; t < B_CONST; ++t) acc[t] = 0.0f;

    if constexpr (B_CONST == 1) {
        #pragma unroll 2
        for (int pair = lane; pair < n_pairs; pair += 32) {
            uint4 qv = Q_row[pair];
            uint16_t sv = S_row[pair];
            uint32_t muv = MU_row[pair];
            uint64_t g64 = __ldg(GATE_row64 + (pair >> 5));

            bool gate0 = ((g64 >> (2 * lane)) & 1ULL) != 0ULL;
            bool gate1 = ((g64 >> (2 * lane + 1)) & 1ULL) != 0ULL;

            float sc0 = dev_ue4m3_to_float((uint8_t)(sv & 0xFFu)) * (gate0 ? gs_mc_46 : gs_raw_46);
            float sc1 = dev_ue4m3_to_float((uint8_t)(sv >> 8)) * (gate1 ? gs_mc_46 : gs_raw_46);
            float mu0 = gate0 ? dev_fp16_to_float((uint16_t)(muv & 0xFFFFu)) : 0.0f;
            float mu1 = gate1 ? dev_fp16_to_float((uint16_t)(muv >> 16)) : 0.0f;

            int b0 = pair << 1;
            accum_block16_dualproj<B_CONST>(qv.x, qv.y, sc0, mu0, gate0, X_raw_u4, X_fwht_u4, X_sum, b0, acc);
            accum_block16_dualproj<B_CONST>(qv.z, qv.w, sc1, mu1, gate1, X_raw_u4, X_fwht_u4, X_sum, b0 + 1, acc);
        }
    } else {
        #pragma unroll 1
        for (int pair = lane; pair < n_pairs; pair += 32) {
            uint4 qv = Q_row[pair];
            uint16_t sv = S_row[pair];
            uint32_t muv = MU_row[pair];
            uint64_t g64 = __ldg(GATE_row64 + (pair >> 5));

            bool gate0 = ((g64 >> (2 * lane)) & 1ULL) != 0ULL;
            bool gate1 = ((g64 >> (2 * lane + 1)) & 1ULL) != 0ULL;

            float sc0 = dev_ue4m3_to_float((uint8_t)(sv & 0xFFu)) * (gate0 ? gs_mc_46 : gs_raw_46);
            float sc1 = dev_ue4m3_to_float((uint8_t)(sv >> 8)) * (gate1 ? gs_mc_46 : gs_raw_46);
            float mu0 = gate0 ? dev_fp16_to_float((uint16_t)(muv & 0xFFFFu)) : 0.0f;
            float mu1 = gate1 ? dev_fp16_to_float((uint16_t)(muv >> 16)) : 0.0f;

            int b0 = pair << 1;
            accum_block16_dualproj<B_CONST>(qv.x, qv.y, sc0, mu0, gate0, X_raw_u4, X_fwht_u4, X_sum, b0, acc);
            accum_block16_dualproj<B_CONST>(qv.z, qv.w, sc1, mu1, gate1, X_raw_u4, X_fwht_u4, X_sum, b0 + 1, acc);
        }
    }

    warp_reduce_sum_b<B_CONST>(acc);
}

template <int B_CONST>
__global__ void __launch_bounds__(128) k_gemv_joint1b46_dualproj(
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

    const uint4* X_raw_u4 = reinterpret_cast<const uint4*>(X_raw_h2);
    const uint4* X_fwht_u4 = reinterpret_cast<const uint4*>(X_fwht_h2);

    float acc[B_CONST];
    eval_row_joint1b46_dualproj<B_CONST>(
        Q, S, MU_FP16, GATE_BITS, X_raw_u4, X_fwht_u4, X_sum,
        gs_raw_46, gs_mc_46, row, K, lane, acc);

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_CONST; ++t) {
            Y[(size_t)t * (size_t)N + (size_t)row] = acc[t];
        }
    }
}

// ============================================================================
// Arm 4: Fused Joint1b x 4/6 LM-Head + Single-Pass In-Register TubeGuard Top-2
// Strict Associative Total Order (determinism + fail-closed NaN escalation)
// ============================================================================
struct alignas(16) Top2 {
    float v1;
    int32_t i1;
    float v2;
    int32_t i2;
};

struct TubeGuardOut {
    int32_t argmax_1;
    int32_t argmax_2;
    float z1;
    float z2;
    float margin;
    int32_t esc_flag;
};

__host__ __device__ __forceinline__ bool tg_isnan(float x) {
#ifdef __CUDA_ARCH__
    return isnan(x);
#else
    return std::isnan(x);
#endif
}

__host__ __device__ __forceinline__ bool tg_is_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    bool na = tg_isnan(va);
    bool nb = tg_isnan(vb);
    if (na || nb) {
        if (na && nb) return ia < ib;
        return na;
    }
    if (va != vb) return va > vb;
    return ia < ib;
}

__host__ __device__ __forceinline__ Top2 tg_top2_empty() {
    Top2 t;
    t.v1 = -3.402823466e+38f;
    t.i1 = -1;
    t.v2 = -3.402823466e+38f;
    t.i2 = -1;
    return t;
}

__host__ __device__ __forceinline__ void tg_top2_insert(Top2& acc, float v, int32_t idx) {
    if (idx < 0) return;
    if (idx == acc.i1 || idx == acc.i2) return;
    if (tg_is_better(v, idx, acc.v1, acc.i1)) {
        acc.v2 = acc.v1;
        acc.i2 = acc.i1;
        acc.v1 = v;
        acc.i1 = idx;
    } else if (tg_is_better(v, idx, acc.v2, acc.i2)) {
        acc.v2 = v;
        acc.i2 = idx;
    }
}

__host__ __device__ __forceinline__ Top2 tg_top2_merge(const Top2& a, const Top2& b) {
    Top2 r = a;
    tg_top2_insert(r, b.v1, b.i1);
    tg_top2_insert(r, b.v2, b.i2);
    return r;
}

__device__ __forceinline__ Top2 shfl_top2_xor(const Top2& a, int mask_lane) {
    Top2 r;
    r.v1 = __shfl_xor_sync(0xffffffffu, a.v1, mask_lane);
    r.i1 = __shfl_xor_sync(0xffffffffu, a.i1, mask_lane);
    r.v2 = __shfl_xor_sync(0xffffffffu, a.v2, mask_lane);
    r.i2 = __shfl_xor_sync(0xffffffffu, a.i2, mask_lane);
    return r;
}

__device__ __forceinline__ Top2 load_top2_cg(const Top2* ptr) {
    int4 raw = __ldcg(reinterpret_cast<const int4*>(ptr));
    Top2 r;
    r.v1 = __int_as_float(raw.x);
    r.i1 = raw.y;
    r.v2 = __int_as_float(raw.z);
    r.i2 = raw.w;
    return r;
}

// Persistent Grid-Stride Fused LM-Head + Single-Pass In-Register TubeGuard Top-2
// Returns (argmax_1, argmax_2, z1, z2, z1 - z2, esc_flag) directly without a second logit read!
template <int B_CONST>
__global__ void __launch_bounds__(128, (B_CONST == 1 ? 10 : 4)) k_lmhead_joint1b46_tubeguard(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    const __half* __restrict__ X_raw_h2,
    const __half* __restrict__ X_fwht_h2,
    const float* __restrict__ X_sum,
    Top2* __restrict__ partial_buf,   // [B_CONST * gridDim.x]
    int* __restrict__ done_counter,   // single int initialized to 0
    TubeGuardOut* __restrict__ out,   // [B_CONST]
    float gs_raw_46,
    float gs_mc_46,
    float tau_margin,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;   // 0..3
    int lane = threadIdx.x & 31;
    int global_warp_id = (int)blockIdx.x * 4 + warp_id;
    int total_warps = (int)gridDim.x * 4;

    const uint4* X_raw_u4 = reinterpret_cast<const uint4*>(X_raw_h2);
    const uint4* X_fwht_u4 = reinterpret_cast<const uint4*>(X_fwht_h2);

    __shared__ Top2 s_wtop[B_CONST][4];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_CONST; ++t) {
            s_wtop[t][warp_id] = tg_top2_empty();
        }
    }

    for (int row = global_warp_id; row < N; row += total_warps) {
        float acc[B_CONST];
        eval_row_joint1b46_dualproj<B_CONST>(
            Q, S, MU_FP16, GATE_BITS, X_raw_u4, X_fwht_u4, X_sum,
            gs_raw_46, gs_mc_46, row, K, lane, acc);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < B_CONST; ++t) {
                Top2 cur = s_wtop[t][warp_id];
                tg_top2_insert(cur, acc[t], row);
                s_wtop[t][warp_id] = cur;
            }
        }
    }

    // CTA-level 4-warp Top-2 reduction
    __syncthreads();

    if (warp_id == 0) {
        #pragma unroll 1
        for (int t = 0; t < B_CONST; ++t) {
            Top2 v = (lane < 4) ? s_wtop[t][lane] : tg_top2_empty();
            v = tg_top2_merge(v, shfl_top2_xor(v, 2));
            v = tg_top2_merge(v, shfl_top2_xor(v, 1));
            if (lane == 0) {
                partial_buf[(size_t)t * (size_t)gridDim.x + (size_t)blockIdx.x] = v;
            }
        }
    }

    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        __threadfence();
        cuda::atomic_ref<int, cuda::thread_scope_device> ctr(*done_counter);
        int prev = ctr.fetch_add(1, cuda::memory_order_acq_rel);
        s_is_last = (prev == (int)gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        int G = (int)gridDim.x;
        #pragma unroll 1
        for (int t = 0; t < B_CONST; ++t) {
            Top2 local = tg_top2_empty();
            for (int p = threadIdx.x; p < G; p += (int)blockDim.x) {
                Top2 pv = load_top2_cg(partial_buf + (size_t)t * (size_t)G + (size_t)p);
                local = tg_top2_merge(local, pv);
            }
            // Warp reduce 32 -> 1
            local = tg_top2_merge(local, shfl_top2_xor(local, 16));
            local = tg_top2_merge(local, shfl_top2_xor(local, 8));
            local = tg_top2_merge(local, shfl_top2_xor(local, 4));
            local = tg_top2_merge(local, shfl_top2_xor(local, 2));
            local = tg_top2_merge(local, shfl_top2_xor(local, 1));
            if (lane == 0) s_wtop[t][warp_id] = local;
        }
        __syncthreads();

        if (warp_id == 0) {
            #pragma unroll 1
            for (int t = 0; t < B_CONST; ++t) {
                Top2 v = (lane < 4) ? s_wtop[t][lane] : tg_top2_empty();
                v = tg_top2_merge(v, shfl_top2_xor(v, 2));
                v = tg_top2_merge(v, shfl_top2_xor(v, 1));
                if (lane == 0) {
                    TubeGuardOut o;
                    o.argmax_1 = v.i1;
                    o.argmax_2 = v.i2;
                    o.z1 = v.v1;
                    o.z2 = v.v2;
                    bool non_finite = !isfinite(v.v1) || !isfinite(v.v2);
                    o.margin = non_finite ? NAN : (v.v1 - v.v2);
                    o.esc_flag = (non_finite || (o.margin < tau_margin)) ? 1 : 0;
                    out[t] = o;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            *done_counter = 0;
        }
    }
}

// ============================================================================
// cuBLASLt Tuned BF16 Baseline Wrapper (Arm 0)
// Computes Y[B, N] (row-major) = X[B, K] @ W[N, K]^T via col-major:
//   C(N x B) = A^T(N x K) @ B(K x B), A = W(K x N, lda=K), B = X(K x B, ldb=K)
// ============================================================================
struct CublasLtRunner {
    cublasLtHandle_t lt = nullptr;
    cublasHandle_t cb = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 32ULL * 1024ULL * 1024ULL;

    void init() {
        CUBLAS_CHECK(cublasLtCreate(&lt));
        CUBLAS_CHECK(cublasCreate(&cb));
        CUDA_CHECK(cudaMalloc(&ws, ws_bytes));
    }
    void destroy() {
        if (ws) cudaFree(ws);
        if (lt) cublasLtDestroy(lt);
        if (cb) cublasDestroy(cb);
    }

    struct Plan {
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t best_algo{};
        bool use_lt = false;
        int algo_idx = -1;
        int n_candidates = 0;

        void destroy() {
            if (op_desc) cublasLtMatmulDescDestroy(op_desc);
            if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
            if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
            if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
            op_desc = nullptr;
            a_desc = nullptr;
            b_desc = nullptr;
            c_desc = nullptr;
        }
    };

    Plan tune(int N, int K, int B,
              const std::vector<__nv_bfloat16*>& W_ring,
              const __nv_bfloat16* d_X,
              float* d_Y) {
        Plan p;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, K, B, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_32F, N, B, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

        constexpr int MAX_ALGOS = 16;
        cublasLtMatmulHeuristicResult_t results[MAX_ALGOS];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, MAX_ALGOS, results, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        p.n_candidates = (st == CUBLAS_STATUS_SUCCESS) ? returned : 0;

        float alpha = 1.0f, beta = 0.0f;
        int R = (int)W_ring.size();
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        // Time cublasGemmEx baseline first
        float best_ms = 1e30f;
        p.use_lt = false;
        p.algo_idx = -1;
        {
            for (int i = 0; i < 4; ++i) {
                CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
                    &alpha, W_ring[i % R], CUDA_R_16BF, K,
                    d_X, CUDA_R_16BF, K, &beta, d_Y, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 12; ++i) {
                CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
                    &alpha, W_ring[i % R], CUDA_R_16BF, K,
                    d_X, CUDA_R_16BF, K, &beta, d_Y, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            best_ms = ms / 12.0f;
        }

        // Time every cuBLASLt heuristic candidate and keep strictly fastest valid algorithm
        for (int a = 0; a < p.n_candidates; ++a) {
            if (results[a].state != CUBLAS_STATUS_SUCCESS) continue;
            cublasStatus_t r0 = cublasLtMatmul(
                lt, p.op_desc, &alpha, W_ring[0], p.a_desc, d_X, p.b_desc,
                &beta, d_Y, p.c_desc, d_Y, p.c_desc, &results[a].algo, ws, ws_bytes, 0);
            if (r0 != CUBLAS_STATUS_SUCCESS) continue;
            for (int i = 0; i < 4; ++i) {
                cublasLtMatmul(lt, p.op_desc, &alpha, W_ring[i % R], p.a_desc, d_X, p.b_desc,
                    &beta, d_Y, p.c_desc, d_Y, p.c_desc, &results[a].algo, ws, ws_bytes, 0);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 12; ++i) {
                cublasLtMatmul(lt, p.op_desc, &alpha, W_ring[i % R], p.a_desc, d_X, p.b_desc,
                    &beta, d_Y, p.c_desc, d_Y, p.c_desc, &results[a].algo, ws, ws_bytes, 0);
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= 12.0f;
            if (ms < best_ms) {
                best_ms = ms;
                p.use_lt = true;
                p.best_algo = results[a].algo;
                p.algo_idx = a;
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
            CUBLAS_CHECK(cublasLtMatmul(
                lt, p.op_desc, &alpha, d_W, p.a_desc, d_X, p.b_desc,
                &beta, d_Y, p.c_desc, d_Y, p.c_desc, &p.best_algo, ws, ws_bytes, 0));
        } else {
            CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
                &alpha, d_W, CUDA_R_16BF, K,
                d_X, CUDA_R_16BF, K, &beta, d_Y, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }
};

// ============================================================================
// Shape & Ring Bundle
// ============================================================================
struct ShapeSpec {
    const char* name;
    int N;
    int K;
    int ring_slots;
    bool is_lmhead;
};

static const ShapeSpec SHAPES[5] = {
    {"4096x4096",    4096,   4096, 24, false},
    {"4096x14336",   4096,  14336,  8, false},
    {"14336x4096",  14336,   4096,  8, false},
    {"8192x8192",    8192,   8192,  6, false},
    {"151936x4096", 151936,  4096,  2, true},
};

struct ShapeBuffers {
    int N = 0;
    int K = 0;
    int R = 1;
    float gs_plain = 0.0f;
    float gs_raw_46 = 0.0f;
    float gs_mc_46 = 0.0f;
    double gate1_frac = 0.0;
    double sel4_46_frac = 0.0;
    double sel4_j1b_frac = 0.0;

    std::vector<__nv_bfloat16*> W_bf16;
    std::vector<uint8_t*> Q_plain, S_plain;
    std::vector<uint8_t*> Q_46, S_46;
    std::vector<uint8_t*> Q_j1b, S_j1b, GATE_j1b;
    std::vector<uint16_t*> MU_j1b;

    void allocate_and_init(int n_in, int k_in, int ring_in, uint64_t seed) {
        N = n_in;
        K = k_in;
        R = ring_in;
        int64_t elems = (int64_t)N * (int64_t)K;
        int64_t n_blocks = elems >> 4;
        size_t bytes_bf16 = (size_t)elems * sizeof(__nv_bfloat16);
        size_t bytes_q = (size_t)(elems >> 1);
        size_t bytes_s = (size_t)n_blocks;
        size_t bytes_mu = (size_t)n_blocks * sizeof(uint16_t);
        size_t bytes_gate = (size_t)(n_blocks >> 3);

        // Allocate temporary FP32 source weights on GPU
        float* d_W_fp32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W_fp32, (size_t)elems * sizeof(float)));

        W_bf16.resize(R, nullptr);
        Q_plain.resize(R, nullptr); S_plain.resize(R, nullptr);
        Q_46.resize(R, nullptr);    S_46.resize(R, nullptr);
        Q_j1b.resize(R, nullptr);   S_j1b.resize(R, nullptr);
        MU_j1b.resize(R, nullptr);  GATE_j1b.resize(R, nullptr);

        // Slot 0 allocations
        CUDA_CHECK(cudaMalloc(&W_bf16[0], bytes_bf16));
        CUDA_CHECK(cudaMalloc(&Q_plain[0], bytes_q));
        CUDA_CHECK(cudaMalloc(&S_plain[0], bytes_s));
        CUDA_CHECK(cudaMalloc(&Q_46[0], bytes_q));
        CUDA_CHECK(cudaMalloc(&S_46[0], bytes_s));
        CUDA_CHECK(cudaMalloc(&Q_j1b[0], bytes_q));
        CUDA_CHECK(cudaMalloc(&S_j1b[0], bytes_s));
        CUDA_CHECK(cudaMalloc(&MU_j1b[0], bytes_mu));
        CUDA_CHECK(cudaMalloc(&GATE_j1b[0], bytes_gate));

        // Deterministic mixed LLM weights
        {
            int threads = 256;
            int blocks = (int)((n_blocks + threads - 1) / threads);
            k_init_mixed_weights_and_bf16<<<blocks, threads>>>(d_W_fp32, W_bf16[0], N, K, seed);
            CUDA_CHECK(cudaGetLastError());
        }

        // Exact tensor-level global scales for raw & MC domains
        float *d_raw_amax = nullptr, *d_mc_amax = nullptr;
        CUDA_CHECK(cudaMalloc(&d_raw_amax, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mc_amax, sizeof(float)));
        CUDA_CHECK(cudaMemset(d_raw_amax, 0, sizeof(float)));
        CUDA_CHECK(cudaMemset(d_mc_amax, 0, sizeof(float)));
        {
            int64_t total_threads = n_blocks * 4;
            int threads = 256;
            int blocks = (int)((total_threads + threads - 1) / threads);
            k_compute_block_amaxes<<<blocks, threads>>>(d_W_fp32, d_raw_amax, d_mc_amax, n_blocks);
            CUDA_CHECK(cudaGetLastError());
        }
        float raw_amax = 0.0f, mc_amax = 0.0f;
        CUDA_CHECK(cudaMemcpy(&raw_amax, d_raw_amax, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&mc_amax, d_mc_amax, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_raw_amax));
        CUDA_CHECK(cudaFree(d_mc_amax));

        gs_plain = (raw_amax > 0.0f) ? (raw_amax / (6.0f * 448.0f)) : 1.0f;
        gs_raw_46 = (raw_amax > 0.0f) ? (raw_amax / (4.0f * 448.0f)) : 1.0f;
        gs_mc_46 = (mc_amax > 0.0f) ? (mc_amax / (4.0f * 448.0f)) : 1.0f;

        unsigned long long* d_cnt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cnt, 3 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_cnt, 0, 3 * sizeof(unsigned long long)));

        int64_t q_threads = n_blocks * 4;
        int threads = 256;
        int blocks = (int)((q_threads + threads - 1) / threads);
        k_quant_plain_nvfp4<<<blocks, threads>>>(d_W_fp32, Q_plain[0], S_plain[0], gs_plain, n_blocks);
        k_quant_fouroversix_nvfp4<<<blocks, threads>>>(d_W_fp32, Q_46[0], S_46[0], d_cnt + 0, gs_raw_46, n_blocks);
        k_quant_joint1b46_nvfp4<<<blocks, threads>>>(
            d_W_fp32, Q_j1b[0], S_j1b[0], MU_j1b[0], GATE_j1b[0],
            d_cnt + 1, d_cnt + 2, gs_raw_46, gs_mc_46, n_blocks);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        unsigned long long h_cnt[3] = {0, 0, 0};
        CUDA_CHECK(cudaMemcpy(h_cnt, d_cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_cnt));
        sel4_46_frac = (double)h_cnt[0] / (double)n_blocks;
        gate1_frac = (double)h_cnt[1] / (double)n_blocks;
        sel4_j1b_frac = (double)h_cnt[2] / (double)n_blocks;

        // Free temporary FP32 source before allocating cold ring slots 1..R-1
        CUDA_CHECK(cudaFree(d_W_fp32));

        for (int r = 1; r < R; ++r) {
            CUDA_CHECK(cudaMalloc(&W_bf16[r], bytes_bf16));
            CUDA_CHECK(cudaMalloc(&Q_plain[r], bytes_q));
            CUDA_CHECK(cudaMalloc(&S_plain[r], bytes_s));
            CUDA_CHECK(cudaMalloc(&Q_46[r], bytes_q));
            CUDA_CHECK(cudaMalloc(&S_46[r], bytes_s));
            CUDA_CHECK(cudaMalloc(&Q_j1b[r], bytes_q));
            CUDA_CHECK(cudaMalloc(&S_j1b[r], bytes_s));
            CUDA_CHECK(cudaMalloc(&MU_j1b[r], bytes_mu));
            CUDA_CHECK(cudaMalloc(&GATE_j1b[r], bytes_gate));

            CUDA_CHECK(cudaMemcpy(W_bf16[r], W_bf16[0], bytes_bf16, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(Q_plain[r], Q_plain[0], bytes_q, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(S_plain[r], S_plain[0], bytes_s, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(Q_46[r], Q_46[0], bytes_q, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(S_46[r], S_46[0], bytes_s, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(Q_j1b[r], Q_j1b[0], bytes_q, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(S_j1b[r], S_j1b[0], bytes_s, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(MU_j1b[r], MU_j1b[0], bytes_mu, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(GATE_j1b[r], GATE_j1b[0], bytes_gate, cudaMemcpyDeviceToDevice));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void free_all() {
        for (int r = 0; r < R; ++r) {
            if (W_bf16[r]) cudaFree(W_bf16[r]);
            if (Q_plain[r]) cudaFree(Q_plain[r]);
            if (S_plain[r]) cudaFree(S_plain[r]);
            if (Q_46[r]) cudaFree(Q_46[r]);
            if (S_46[r]) cudaFree(S_46[r]);
            if (Q_j1b[r]) cudaFree(Q_j1b[r]);
            if (S_j1b[r]) cudaFree(S_j1b[r]);
            if (MU_j1b[r]) cudaFree(MU_j1b[r]);
            if (GATE_j1b[r]) cudaFree(GATE_j1b[r]);
        }
        W_bf16.clear(); Q_plain.clear(); S_plain.clear();
        Q_46.clear(); S_46.clear();
        Q_j1b.clear(); S_j1b.clear(); MU_j1b.clear(); GATE_j1b.clear();
    }
};

// ============================================================================
// Launch Dispatch Helpers for B in {1, 4, 8}
// ============================================================================
static inline void launch_pack_x_h2(const __nv_bfloat16* d_X,
                                    __half* d_X_raw_h2,
                                    int B, int K) {
    int total_threads = B * (K >> 2);
    int threads = 256;
    int blocks = (total_threads + threads - 1) / threads;
    k_pack_x_h2<<<blocks, threads>>>(d_X, d_X_raw_h2, B, K);
}

static inline void launch_pretransform(const __nv_bfloat16* d_X,
                                       __half* d_X_raw_h2, __half* d_X_fwht_h2, float* d_X_sum,
                                       int B, int K) {
    int total_threads = B * (K >> 2);
    int threads = 256;
    int blocks = (total_threads + threads - 1) / threads;
    k_pretransform_x_dual<<<blocks, threads>>>(d_X, d_X_raw_h2, d_X_fwht_h2, d_X_sum, B, K);
}

static inline void launch_plain(const uint8_t* Q, const uint8_t* S,
                                const __nv_bfloat16* X_bf16, __half* X_raw_h2, float* Y,
                                float gs, int N, int K, int B) {
    launch_pack_x_h2(X_bf16, X_raw_h2, B, K);
    int blocks = (N + 3) / 4;
    if (B == 1) k_gemv_plain_nvfp4<1><<<blocks, 128>>>(Q, S, X_raw_h2, Y, gs, N, K);
    else if (B == 4) k_gemv_plain_nvfp4<4><<<blocks, 128>>>(Q, S, X_raw_h2, Y, gs, N, K);
    else k_gemv_plain_nvfp4<8><<<blocks, 128>>>(Q, S, X_raw_h2, Y, gs, N, K);
}

static inline void launch_fouroversix(const uint8_t* Q, const uint8_t* S,
                                      const __nv_bfloat16* X_bf16, __half* X_raw_h2, float* Y,
                                      float gs, int N, int K, int B) {
    launch_pack_x_h2(X_bf16, X_raw_h2, B, K);
    int blocks = (N + 3) / 4;
    if (B == 1) k_gemv_fouroversix_nvfp4<1><<<blocks, 128>>>(Q, S, X_raw_h2, Y, gs, N, K);
    else if (B == 4) k_gemv_fouroversix_nvfp4<4><<<blocks, 128>>>(Q, S, X_raw_h2, Y, gs, N, K);
    else k_gemv_fouroversix_nvfp4<8><<<blocks, 128>>>(Q, S, X_raw_h2, Y, gs, N, K);
}

static inline void launch_joint1b46(const uint8_t* Q, const uint8_t* S,
                                    const uint16_t* MU, const uint8_t* GATE,
                                    const __nv_bfloat16* X_bf16,
                                    __half* X_raw_h2, __half* X_fwht_h2, float* X_sum,
                                    float* Y, float gs_raw, float gs_mc,
                                    int N, int K, int B) {
    launch_pretransform(X_bf16, X_raw_h2, X_fwht_h2, X_sum, B, K);
    int blocks = (N + 3) / 4;
    if (B == 1) k_gemv_joint1b46_dualproj<1><<<blocks, 128>>>(Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, Y, gs_raw, gs_mc, N, K);
    else if (B == 4) k_gemv_joint1b46_dualproj<4><<<blocks, 128>>>(Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, Y, gs_raw, gs_mc, N, K);
    else k_gemv_joint1b46_dualproj<8><<<blocks, 128>>>(Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, Y, gs_raw, gs_mc, N, K);
}

static inline int compute_tubeguard_grid(int num_sms, int max_G, int N, int B) {
    int active_ctas = 8;
    if (B == 1) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_ctas, k_lmhead_joint1b46_tubeguard<1>, 128, 0));
    } else if (B == 4) {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_ctas, k_lmhead_joint1b46_tubeguard<4>, 128, 0));
    } else {
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_ctas, k_lmhead_joint1b46_tubeguard<8>, 128, 0));
    }
    int persistent_grid = std::max(1, num_sms * std::max(1, active_ctas));
    int row_blocks = std::max(1, (N + 3) / 4);
    return std::min(max_G, std::min(persistent_grid, row_blocks));
}

static inline void launch_lmhead_tubeguard(const uint8_t* Q, const uint8_t* S,
                                           const uint16_t* MU, const uint8_t* GATE,
                                           const __nv_bfloat16* X_bf16,
                                           __half* X_raw_h2, __half* X_fwht_h2, float* X_sum,
                                           Top2* partial_buf, int* done_counter, TubeGuardOut* out,
                                           float gs_raw, float gs_mc, float tau_margin,
                                           int N, int K, int B, int grid_ctas) {
    launch_pretransform(X_bf16, X_raw_h2, X_fwht_h2, X_sum, B, K);
    if (B == 1) {
        k_lmhead_joint1b46_tubeguard<1><<<grid_ctas, 128>>>(
            Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, partial_buf, done_counter, out,
            gs_raw, gs_mc, tau_margin, N, K);
    } else if (B == 4) {
        k_lmhead_joint1b46_tubeguard<4><<<grid_ctas, 128>>>(
            Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, partial_buf, done_counter, out,
            gs_raw, gs_mc, tau_margin, N, K);
    } else {
        k_lmhead_joint1b46_tubeguard<8><<<grid_ctas, 128>>>(
            Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, partial_buf, done_counter, out,
            gs_raw, gs_mc, tau_margin, N, K);
    }
}

// ============================================================================
// Independent Host CPU Float64 Reference for Joint1b x 4/6 (0-Shared-Code)
// ============================================================================
static void cpu_joint1b46_ref_rows(
    const std::vector<uint8_t>& h_Q,
    const std::vector<uint8_t>& h_S,
    const std::vector<uint16_t>& h_MU,
    const std::vector<uint8_t>& h_GATE,
    const std::vector<__nv_bfloat16>& h_X,
    float gs_raw_46, float gs_mc_46,
    int n_rows, int K, int B,
    std::vector<double>& y_explicit_deq,
    std::vector<double>& y_dual_proj
) {
    int K_b = K >> 4;
    y_explicit_deq.assign((size_t)B * n_rows, 0.0);
    y_dual_proj.assign((size_t)B * n_rows, 0.0);

    // Precompute host FP64 x_raw, x_fwht, x_sum
    std::vector<double> x_raw((size_t)B * K, 0.0);
    std::vector<double> x_fwht((size_t)B * K, 0.0);
    std::vector<double> x_sum((size_t)B * K_b, 0.0);
    for (int t = 0; t < B; ++t) {
        for (int b = 0; b < K_b; ++b) {
            double blk[16];
            double s = 0.0;
            for (int j = 0; j < 16; ++j) {
                double v = (double)host_bf16_to_float(h_X[(size_t)t * K + b * 16 + j]);
                x_raw[(size_t)t * K + b * 16 + j] = v;
                blk[j] = v;
                s += v;
            }
            x_sum[(size_t)t * K_b + b] = s;
            host_fwht16_f64(blk);
            for (int j = 0; j < 16; ++j) x_fwht[(size_t)t * K + b * 16 + j] = blk[j];
        }
    }

    for (int r = 0; r < n_rows; ++r) {
        for (int b = 0; b < K_b; ++b) {
            int64_t gblk = (int64_t)r * K_b + b;
            bool gate = (((h_GATE[gblk >> 3] >> (gblk & 7)) & 1u) != 0u);
            double gs = gate ? (double)gs_mc_46 : (double)gs_raw_46;
            double sc = (double)sw_ue4m3_to_float(h_S[gblk]) * gs;
            double mu = gate ? (double)sw_fp16_to_float(h_MU[gblk]) : 0.0;
            double z[16];
            for (int i = 0; i < 8; ++i) {
                uint8_t byte = h_Q[(size_t)gblk * 8 + i];
                z[2 * i] = (double)sw_e2m1_nibble_to_float(byte & 0xFu) * sc;
                z[2 * i + 1] = (double)sw_e2m1_nibble_to_float((byte >> 4) & 0xFu) * sc;
            }
            double w_deq[16];
            for (int j = 0; j < 16; ++j) w_deq[j] = z[j];
            if (gate) {
                host_fwht16_f64(w_deq);
                for (int j = 0; j < 16; ++j) w_deq[j] += mu;
            }
            for (int t = 0; t < B; ++t) {
                double d_exp = 0.0;
                double d_dual = mu * x_sum[(size_t)t * K_b + b];
                for (int j = 0; j < 16; ++j) {
                    size_t idx = (size_t)t * K + b * 16 + j;
                    d_exp += w_deq[j] * x_raw[idx];
                    d_dual += z[j] * (gate ? x_fwht[idx] : x_raw[idx]);
                }
                y_explicit_deq[(size_t)t * n_rows + r] += d_exp;
                y_dual_proj[(size_t)t * n_rows + r] += d_dual;
            }
        }
    }
}

// ============================================================================
// Verification Suite (--mode verify)
// ============================================================================
static int run_verify(const std::string& out_path, int num_sms) {
    CublasLtRunner cublas;
    cublas.init();

    const int B_VER = 4;
    const float TAU_MARGIN = 0.25f;
    int max_K = 14336;
    int max_N = 151936;
    int max_G = std::max(1, num_sms * 16);

    __nv_bfloat16* d_X = nullptr;
    __half *d_X_raw = nullptr, *d_X_fwht = nullptr;
    float *d_X_sum = nullptr;
    float *d_Y0 = nullptr, *d_Y1 = nullptr, *d_Y2 = nullptr, *d_Y3 = nullptr;
    double* d_Y_ref = nullptr;
    Top2* d_partial = nullptr;
    int* d_done = nullptr;
    TubeGuardOut* d_tg = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, (size_t)8 * max_K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X_raw, (size_t)8 * max_K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_fwht, (size_t)8 * max_K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_sum, (size_t)8 * (max_K >> 4) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y0, (size_t)8 * max_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y1, (size_t)8 * max_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y2, (size_t)8 * max_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y3, (size_t)8 * max_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y_ref, (size_t)8 * max_N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_partial, (size_t)8 * max_G * sizeof(Top2)));
    CUDA_CHECK(cudaMalloc(&d_done, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tg, (size_t)8 * sizeof(TubeGuardOut)));
    CUDA_CHECK(cudaMemset(d_done, 0, sizeof(int)));

    // Deterministic host activations X_bf16
    std::vector<__nv_bfloat16> h_X((size_t)8 * max_K);
    uint64_t xseed = 0x51a7c0debeef1234ULL;
    for (size_t i = 0; i < h_X.size(); ++i) {
        float u = u64_to_unit_f32(splitmix64_step(xseed)) * 2.0f - 1.0f;
        h_X[i] = __float2bfloat16_rn(u * 0.75f);
    }
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::ostringstream js;
    js << std::setprecision(10);
    js << "{\n";
    js << "  \"verify_batch_size\": " << B_VER << ",\n";
    js << "  \"shapes\": [\n";

    bool all_pass = true;
    int total_tg_mismatches = 0;

    for (int s = 0; s < 5; ++s) {
        const ShapeSpec& sp = SHAPES[s];
        ShapeBuffers sb;
        sb.allocate_and_init(sp.N, sp.K, 1, 0x100000ULL + (uint64_t)s * 0x1337ULL);

        // Build cuBLASLt plan for slot 0
        auto plan = cublas.tune(sp.N, sp.K, B_VER, sb.W_bf16, d_X, d_Y0);
        cublas.run(plan, sp.N, sp.K, B_VER, sb.W_bf16[0], d_X, d_Y0);
        launch_plain(sb.Q_plain[0], sb.S_plain[0], d_X, d_X_raw, d_Y1, sb.gs_plain, sp.N, sp.K, B_VER);
        launch_fouroversix(sb.Q_46[0], sb.S_46[0], d_X, d_X_raw, d_Y2, sb.gs_raw_46, sp.N, sp.K, B_VER);
        launch_joint1b46(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
                         d_X, d_X_raw, d_X_fwht, d_X_sum, d_Y3,
                         sb.gs_raw_46, sb.gs_mc_46, sp.N, sp.K, B_VER);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Explicit GPU dequant(W) @ x (FP64 reference) for Plain, 4/6, and Joint1b x 4/6
        int64_t elems = (int64_t)sp.N * (int64_t)sp.K;
        int64_t n_blocks = elems >> 4;
        float* d_W_deq = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W_deq, (size_t)elems * sizeof(float)));

        auto eval_err = [&](float* d_Y_test, double& max_abs, double& max_rel) {
            std::vector<float> h_y((size_t)B_VER * sp.N);
            std::vector<double> h_r((size_t)B_VER * sp.N);
            CUDA_CHECK(cudaMemcpy(h_y.data(), d_Y_test, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_r.data(), d_Y_ref, h_r.size() * sizeof(double), cudaMemcpyDeviceToHost));
            max_abs = 0.0;
            double l2_err = 0.0, l2_ref = 0.0;
            for (size_t i = 0; i < h_y.size(); ++i) {
                double diff = fabs((double)h_y[i] - h_r[i]);
                if (diff > max_abs) max_abs = diff;
                l2_err += diff * diff;
                l2_ref += h_r[i] * h_r[i];
            }
            max_rel = (l2_ref > 0.0) ? sqrt(l2_err / l2_ref) : 0.0;
        };

        int dq_blocks = (int)((n_blocks * 4 + 255) / 256);
        int mv_blocks = (sp.N + 255) / 256;

        // 1) Plain NVFP4 vs dequant_plain @ x
        k_dequant_plain_nvfp4<<<dq_blocks, 256>>>(sb.Q_plain[0], sb.S_plain[0], d_W_deq, sb.gs_plain, n_blocks);
        k_gemv_fp64_ref<<<mv_blocks, 256>>>(d_W_deq, d_X, d_Y_ref, sp.N, sp.K, B_VER);
        CUDA_CHECK(cudaDeviceSynchronize());
        double plain_max_abs = 0.0, plain_rel = 0.0;
        eval_err(d_Y1, plain_max_abs, plain_rel);

        // 2) Adaptive 4/6 vs dequant_46 @ x
        k_dequant_plain_nvfp4<<<dq_blocks, 256>>>(sb.Q_46[0], sb.S_46[0], d_W_deq, sb.gs_raw_46, n_blocks);
        k_gemv_fp64_ref<<<mv_blocks, 256>>>(d_W_deq, d_X, d_Y_ref, sp.N, sp.K, B_VER);
        CUDA_CHECK(cudaDeviceSynchronize());
        double f46_max_abs = 0.0, f46_rel = 0.0;
        eval_err(d_Y2, f46_max_abs, f46_rel);

        // 3) Joint1b x 4/6 Dual-Projection vs explicit dequant_joint1b46 @ x (GPU FP64)
        k_dequant_joint1b46_nvfp4<<<dq_blocks, 256>>>(
            sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0], d_W_deq,
            sb.gs_raw_46, sb.gs_mc_46, n_blocks);
        k_gemv_fp64_ref<<<mv_blocks, 256>>>(d_W_deq, d_X, d_Y_ref, sp.N, sp.K, B_VER);
        CUDA_CHECK(cudaDeviceSynchronize());
        double j1b_gpu_max_abs = 0.0, j1b_gpu_rel = 0.0;
        eval_err(d_Y3, j1b_gpu_max_abs, j1b_gpu_rel);

        CUDA_CHECK(cudaFree(d_W_deq));

        // 4) Independent CPU FP64 spot-check (first 512 rows of every shape, explicit dequant & dual-proj)
        int cpu_rows = std::min(sp.N, 512);
        int K_b = sp.K >> 4;
        std::vector<uint8_t> h_Q((size_t)cpu_rows * (sp.K >> 1));
        std::vector<uint8_t> h_S((size_t)cpu_rows * K_b);
        std::vector<uint16_t> h_MU((size_t)cpu_rows * K_b);
        std::vector<uint8_t> h_GATE((size_t)cpu_rows * (K_b >> 3));
        CUDA_CHECK(cudaMemcpy(h_Q.data(), sb.Q_j1b[0], h_Q.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_S.data(), sb.S_j1b[0], h_S.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_MU.data(), sb.MU_j1b[0], h_MU.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_GATE.data(), sb.GATE_j1b[0], h_GATE.size(), cudaMemcpyDeviceToHost));

        std::vector<double> y_cpu_deq, y_cpu_dual;
        cpu_joint1b46_ref_rows(h_Q, h_S, h_MU, h_GATE, h_X, sb.gs_raw_46, sb.gs_mc_46,
                               cpu_rows, sp.K, B_VER, y_cpu_deq, y_cpu_dual);

        std::vector<float> h_Y3((size_t)B_VER * sp.N);
        CUDA_CHECK(cudaMemcpy(h_Y3.data(), d_Y3, h_Y3.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double cpu_alg_max_abs = 0.0;
        double gpu_vs_cpu_max_abs = 0.0;
        double gpu_vs_cpu_l2_err = 0.0, gpu_vs_cpu_l2_ref = 0.0;
        for (int t = 0; t < B_VER; ++t) {
            for (int r = 0; r < cpu_rows; ++r) {
                double deq_v = y_cpu_deq[(size_t)t * cpu_rows + r];
                double dual_v = y_cpu_dual[(size_t)t * cpu_rows + r];
                double gpu_v = (double)h_Y3[(size_t)t * sp.N + r];
                cpu_alg_max_abs = std::max(cpu_alg_max_abs, fabs(deq_v - dual_v));
                double dg = fabs(gpu_v - deq_v);
                gpu_vs_cpu_max_abs = std::max(gpu_vs_cpu_max_abs, dg);
                gpu_vs_cpu_l2_err += dg * dg;
                gpu_vs_cpu_l2_ref += deq_v * deq_v;
            }
        }
        double gpu_vs_cpu_rel = (gpu_vs_cpu_l2_ref > 0.0) ? sqrt(gpu_vs_cpu_l2_err / gpu_vs_cpu_l2_ref) : 0.0;

        // 5) Quantization accuracy vs BF16 output & independent CPU FP64 check on Arm 0 cuBLAS BF16
        std::vector<float> h_Y0((size_t)B_VER * sp.N), h_Y1((size_t)B_VER * sp.N), h_Y2((size_t)B_VER * sp.N);
        CUDA_CHECK(cudaMemcpy(h_Y0.data(), d_Y0, h_Y0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_Y1.data(), d_Y1, h_Y1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_Y2.data(), d_Y2, h_Y2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<__nv_bfloat16> h_W_bf16((size_t)cpu_rows * sp.K);
        CUDA_CHECK(cudaMemcpy(h_W_bf16.data(), sb.W_bf16[0], h_W_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        double cb_l2_err = 0.0, cb_l2_ref = 0.0, cb_max_abs = 0.0;
        for (int t = 0; t < B_VER; ++t) {
            for (int r = 0; r < cpu_rows; ++r) {
                double ref_v = 0.0;
                const __nv_bfloat16* wrow = h_W_bf16.data() + (size_t)r * sp.K;
                const __nv_bfloat16* xrow = h_X.data() + (size_t)t * sp.K;
                for (int k = 0; k < sp.K; ++k) {
                    ref_v += (double)host_bf16_to_float(wrow[k]) * (double)host_bf16_to_float(xrow[k]);
                }
                double diff = fabs((double)h_Y0[(size_t)t * sp.N + r] - ref_v);
                if (diff > cb_max_abs) cb_max_abs = diff;
                cb_l2_err += diff * diff;
                cb_l2_ref += ref_v * ref_v;
            }
        }
        double cublas_vs_cpu_rel = (cb_l2_ref > 0.0) ? sqrt(cb_l2_err / cb_l2_ref) : 0.0;
        auto rmse_vs_bf16 = [&](const std::vector<float>& yq) {
            double se = 0.0, sr = 0.0;
            for (size_t i = 0; i < yq.size(); ++i) {
                double d = (double)yq[i] - (double)h_Y0[i];
                se += d * d;
                sr += (double)h_Y0[i] * (double)h_Y0[i];
            }
            return (sr > 0.0) ? sqrt(se / sr) : 0.0;
        };
        double rel_rmse_plain_vs_bf16 = rmse_vs_bf16(h_Y1);
        double rel_rmse_46_vs_bf16 = rmse_vs_bf16(h_Y2);
        double rel_rmse_j1b_vs_bf16 = rmse_vs_bf16(h_Y3);

        // 6) For LM-Head (151936x4096), verify Arm 4 Fused TubeGuard Top-2 Margin across B in {1, 4, 8}
        //    plus adversarial NaN injection fail-closed escalation check.
        int tg_mismatches = 0;
        double tg_max_margin_err = 0.0;
        bool tg_nan_failclosed = true;
        if (sp.is_lmhead) {
            const int b_list[3] = {1, 4, 8};
            for (int bi = 0; bi < 3; ++bi) {
                int bv = b_list[bi];
                int grid_ctas = compute_tubeguard_grid(num_sms, max_G, sp.N, bv);
                // Compute bare Arm 3 logits on GPU (identical eval_row_joint1b46_dualproj)
                launch_joint1b46(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
                                 d_X, d_X_raw, d_X_fwht, d_X_sum, d_Y3,
                                 sb.gs_raw_46, sb.gs_mc_46, sp.N, sp.K, bv);
                // Run Arm 4 twice consecutively to also verify counter reset determinism
                CUDA_CHECK(cudaMemset(d_done, 0, sizeof(int)));
                launch_lmhead_tubeguard(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
                                        d_X, d_X_raw, d_X_fwht, d_X_sum,
                                        d_partial, d_done, d_tg,
                                        sb.gs_raw_46, sb.gs_mc_46, TAU_MARGIN, sp.N, sp.K, bv, grid_ctas);
                launch_lmhead_tubeguard(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
                                        d_X, d_X_raw, d_X_fwht, d_X_sum,
                                        d_partial, d_done, d_tg,
                                        sb.gs_raw_46, sb.gs_mc_46, TAU_MARGIN, sp.N, sp.K, bv, grid_ctas);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> h_logits((size_t)bv * sp.N);
                std::vector<TubeGuardOut> h_tg((size_t)bv);
                CUDA_CHECK(cudaMemcpy(h_logits.data(), d_Y3, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_tg.data(), d_tg, h_tg.size() * sizeof(TubeGuardOut), cudaMemcpyDeviceToHost));

                for (int t = 0; t < bv; ++t) {
                    Top2 ref = tg_top2_empty();
                    for (int r = 0; r < sp.N; ++r) {
                        tg_top2_insert(ref, h_logits[(size_t)t * sp.N + r], r);
                    }
                    bool ref_nf = !std::isfinite(ref.v1) || !std::isfinite(ref.v2);
                    float ref_margin = ref_nf ? NAN : (ref.v1 - ref.v2);
                    int ref_esc = (ref_nf || (ref_margin < TAU_MARGIN)) ? 1 : 0;
                    double merr = ref_nf ? 0.0 : fabs((double)h_tg[t].margin - (double)ref_margin);
                    tg_max_margin_err = std::max(tg_max_margin_err, merr);
                    if (h_tg[t].argmax_1 != ref.i1 || h_tg[t].argmax_2 != ref.i2 ||
                        h_tg[t].z1 != ref.v1 || h_tg[t].z2 != ref.v2 ||
                        h_tg[t].esc_flag != ref_esc) {
                        tg_mismatches++;
                    }
                }
            }
            // Adversarial NaN injection check on B=1: verify fail-closed escalation (esc_flag == 1)
            int grid_ctas_b1 = compute_tubeguard_grid(num_sms, max_G, sp.N, 1);
            __nv_bfloat16 saved_x0 = h_X[0];
            __nv_bfloat16 nan_x0 = __float2bfloat16_rn(NAN);
            CUDA_CHECK(cudaMemcpy(d_X, &nan_x0, sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_done, 0, sizeof(int)));
            launch_lmhead_tubeguard(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
                                    d_X, d_X_raw, d_X_fwht, d_X_sum,
                                    d_partial, d_done, d_tg,
                                    sb.gs_raw_46, sb.gs_mc_46, TAU_MARGIN, sp.N, sp.K, 1, grid_ctas_b1);
            CUDA_CHECK(cudaDeviceSynchronize());
            TubeGuardOut h_nan_tg{};
            CUDA_CHECK(cudaMemcpy(&h_nan_tg, d_tg, sizeof(TubeGuardOut), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(d_X, &saved_x0, sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            tg_nan_failclosed = (h_nan_tg.esc_flag == 1) && std::isnan(h_nan_tg.margin);
            if (!tg_nan_failclosed) tg_mismatches++;
            total_tg_mismatches += tg_mismatches;
        }

        bool shape_ok = (cublas_vs_cpu_rel < 1e-4) && (plain_rel < 2e-3) && (f46_rel < 2e-3) &&
                        (j1b_gpu_rel < 2e-3) && (cpu_alg_max_abs < 1e-12) &&
                        (gpu_vs_cpu_rel < 2e-3) && (tg_mismatches == 0) && tg_nan_failclosed;
        if (!shape_ok) all_pass = false;

        js << "    {\n";
        js << "      \"shape\": \"" << sp.name << "\",\n";
        js << "      \"N\": " << sp.N << ", \"K\": " << sp.K << ",\n";
        js << "      \"gate1_frac\": " << sb.gate1_frac << ",\n";
        js << "      \"sel4_46_frac\": " << sb.sel4_46_frac << ",\n";
        js << "      \"sel4_j1b_frac\": " << sb.sel4_j1b_frac << ",\n";
        js << "      \"cublas_bf16_vs_cpu_f64_max_abs\": " << cb_max_abs << ",\n";
        js << "      \"cublas_bf16_vs_cpu_f64_rel_l2\": " << cublas_vs_cpu_rel << ",\n";
        js << "      \"plain_vs_deq_gpu_max_abs\": " << plain_max_abs << ",\n";
        js << "      \"plain_vs_deq_gpu_rel_l2\": " << plain_rel << ",\n";
        js << "      \"fouroversix_vs_deq_gpu_max_abs\": " << f46_max_abs << ",\n";
        js << "      \"fouroversix_vs_deq_gpu_rel_l2\": " << f46_rel << ",\n";
        js << "      \"joint1b46_dual_vs_deq_gpu_max_abs\": " << j1b_gpu_max_abs << ",\n";
        js << "      \"joint1b46_dual_vs_deq_gpu_rel_l2\": " << j1b_gpu_rel << ",\n";
        js << "      \"cpu_f64_rows_checked\": " << cpu_rows << ",\n";
        js << "      \"cpu_f64_dual_vs_deq_max_abs\": " << cpu_alg_max_abs << ",\n";
        js << "      \"gpu_dual_vs_cpu_f64_deq_max_abs\": " << gpu_vs_cpu_max_abs << ",\n";
        js << "      \"gpu_dual_vs_cpu_f64_deq_rel_l2\": " << gpu_vs_cpu_rel << ",\n";
        js << "      \"output_rel_rmse_vs_bf16\": {\n";
        js << "        \"plain_nvfp4\": " << rel_rmse_plain_vs_bf16 << ",\n";
        js << "        \"fouroversix\": " << rel_rmse_46_vs_bf16 << ",\n";
        js << "        \"joint1b46\": " << rel_rmse_j1b_vs_bf16 << "\n";
        js << "      },\n";
        js << "      \"tubeguard_lmhead_mismatches\": " << tg_mismatches << ",\n";
        js << "      \"tubeguard_lmhead_max_margin_err\": " << tg_max_margin_err << ",\n";
        js << "      \"tubeguard_nan_failclosed_pass\": " << (tg_nan_failclosed ? "true" : "false") << ",\n";
        js << "      \"pass\": " << (shape_ok ? "true" : "false") << "\n";
        js << "    }" << (s + 1 < 5 ? "," : "") << "\n";

        plan.destroy();
        sb.free_all();
    }

    js << "  ],\n";
    js << "  \"total_tubeguard_mismatches\": " << total_tg_mismatches << ",\n";
    js << "  \"all_pass\": " << (all_pass ? "true" : "false") << "\n";
    js << "}\n";

    std::ofstream ofs(out_path);
    ofs << js.str();
    ofs.close();
    printf("VERIFY_ALL_PASS=%d total_tg_mismatches=%d\n", all_pass ? 1 : 0, total_tg_mismatches);

    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_X_raw));
    CUDA_CHECK(cudaFree(d_X_fwht));
    CUDA_CHECK(cudaFree(d_X_sum));
    CUDA_CHECK(cudaFree(d_Y0));
    CUDA_CHECK(cudaFree(d_Y1));
    CUDA_CHECK(cudaFree(d_Y2));
    CUDA_CHECK(cudaFree(d_Y3));
    CUDA_CHECK(cudaFree(d_Y_ref));
    CUDA_CHECK(cudaFree(d_partial));
    CUDA_CHECK(cudaFree(d_done));
    CUDA_CHECK(cudaFree(d_tg));
    cublas.destroy();
    return all_pass ? 0 : 1;
}

// ============================================================================
// Sustained Cold-Ring Silicon Benchmark (--mode bench) with 10 Hz NVML Phases
// ============================================================================
struct ArmTiming {
    std::string shape;
    int N, K, B, ring_slots;
    std::string arm;
    std::string phase;
    int iters;
    double elapsed_s;
    double latency_ms;
    double tok_per_s;
    double weight_bytes;
    double effective_bytes;
    double achieved_gbps;
    double gate1_frac;
    std::string cublas_mode;
};

static int run_bench(const std::string& out_path, int num_sms) {
    CublasLtRunner cublas;
    cublas.init();

    const int max_K = 14336;
    const int max_N = 151936;
    const int max_G = std::max(1, num_sms * 16);
    const float TAU_MARGIN = 0.25f;

    __nv_bfloat16* d_X = nullptr;
    __half *d_X_raw = nullptr, *d_X_fwht = nullptr;
    float *d_X_sum = nullptr, *d_Y = nullptr;
    Top2* d_partial = nullptr;
    int* d_done = nullptr;
    TubeGuardOut* d_tg = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, (size_t)8 * max_K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X_raw, (size_t)8 * max_K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_fwht, (size_t)8 * max_K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_sum, (size_t)8 * (max_K >> 4) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, (size_t)8 * max_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial, (size_t)8 * max_G * sizeof(Top2)));
    CUDA_CHECK(cudaMalloc(&d_done, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tg, (size_t)8 * sizeof(TubeGuardOut)));
    CUDA_CHECK(cudaMemset(d_done, 0, sizeof(int)));

    std::vector<__nv_bfloat16> h_X((size_t)8 * max_K);
    uint64_t xseed = 0xfeedfacecafebeefULL;
    for (size_t i = 0; i < h_X.size(); ++i) {
        float u = u64_to_unit_f32(splitmix64_step(xseed)) * 2.0f - 1.0f;
        h_X[i] = __float2bfloat16_rn(u * 0.75f);
    }
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // Measure standalone O(BK) pretransform overhead across K in {4096, 8192, 14336} x B in {1, 4, 8}
    struct PreTiming { int K, B; double us; };
    std::vector<PreTiming> pre_timings;
    const int k_list[3] = {4096, 8192, 14336};
    const int b_list[3] = {1, 4, 8};
    for (int ki = 0; ki < 3; ++ki) {
        for (int bi = 0; bi < 3; ++bi) {
            int kv = k_list[ki], bv = b_list[bi];
            for (int i = 0; i < 50; ++i) launch_pretransform(d_X, d_X_raw, d_X_fwht, d_X_sum, bv, kv);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 1000; ++i) launch_pretransform(d_X, d_X_raw, d_X_fwht, d_X_sum, bv, kv);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            pre_timings.push_back({kv, bv, (double)ms}); // ms / 1000 * 1000 = us
        }
    }

    std::vector<ArmTiming> records;

    auto time_phase = [&](const ShapeSpec& sp, int B, const std::string& arm,
                          double w_bytes, double eff_bytes, double gate1_frac,
                          const std::string& cb_mode, double target_s,
                          auto&& fn_iter) {
        std::string phase = arm + "__" + std::string(sp.name) + "__B" + std::to_string(B);
        // Warmup + calibrate iteration count for sustained >= target_s NVML window
        for (int i = 0; i < 8; ++i) fn_iter(i);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        const int cal_iters = 24;
        for (int i = 0; i < cal_iters; ++i) fn_iter(i);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float cal_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&cal_ms, ev0, ev1));
        double one_s = std::max((double)cal_ms / (1000.0 * cal_iters), 1e-6);
        int run_iters = std::max(32, (int)std::ceil(target_s / one_s));
        // Cap runaway iterations if somehow huge
        run_iters = std::min(run_iters, 200000);

        set_phase(phase);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < run_iters; ++i) fn_iter(i);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        set_phase("idle_between");

        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
        double lat_ms = (double)total_ms / (double)run_iters;
        double elapsed_s = (double)total_ms / 1000.0;
        double tok_s = ((double)B * 1000.0) / lat_ms;
        double gbps = (eff_bytes / (lat_ms * 1e-3)) / 1e9;

        records.push_back({
            sp.name, sp.N, sp.K, B, sp.ring_slots, arm, phase,
            run_iters, elapsed_s, lat_ms, tok_s, w_bytes, eff_bytes, gbps,
            gate1_frac, cb_mode
        });
        printf("[%-26s] %11s B=%d | %7.4f ms | %9.1f tok/s | %6.2f GB/s | iters=%d (%.2fs)\n",
               arm.c_str(), sp.name, B, lat_ms, tok_s, gbps, run_iters, elapsed_s);
        fflush(stdout);
    };

    for (int s = 0; s < 5; ++s) {
        const ShapeSpec& sp = SHAPES[s];
        set_phase("init_" + std::string(sp.name));
        ShapeBuffers sb;
        sb.allocate_and_init(sp.N, sp.K, sp.ring_slots, 0x200000ULL + (uint64_t)s * 0x9973ULL);
        int R = sp.ring_slots;

        double elems = (double)sp.N * (double)sp.K;
        double w_bf16 = elems * 2.0;
        double w_nvfp4 = elems * (4.5 / 8.0);
        double w_j1b = elems * (5.5625 / 8.0);

        for (int bi = 0; bi < 3; ++bi) {
            int B = b_list[bi];
            int grid_tg = compute_tubeguard_grid(num_sms, max_G, sp.N, B);
            double target_s = (B == 1) ? 2.0 : 1.2;
            double x_bf16_b = (double)B * (double)sp.K * 2.0;
            double y_f32_b = (double)B * (double)sp.N * 4.0;
            double x_dual_b = (double)B * ((double)sp.K * 4.0 + (double)(sp.K >> 4) * 4.0);

            // Tune Arm 0 (cuBLASLt BF16)
            set_phase("tune_cublas_" + std::string(sp.name) + "_B" + std::to_string(B));
            auto plan = cublas.tune(sp.N, sp.K, B, sb.W_bf16, d_X, d_Y);
            std::string cb_mode = plan.use_lt
                ? ("cublasLt_heuristic_" + std::to_string(plan.algo_idx))
                : "cublasGemmEx_default";

            // Arm 0: cuBLAS BF16
            time_phase(sp, B, "arm0_cublas_bf16", w_bf16, w_bf16 + x_bf16_b + y_f32_b,
                       sb.gate1_frac, cb_mode, target_s, [&](int i) {
                cublas.run(plan, sp.N, sp.K, B, sb.W_bf16[i % R], d_X, d_Y);
            });

            // Arm 1: Fused Plain NVFP4 GEMV (4.5 bpw)
            time_phase(sp, B, "arm1_plain_nvfp4", w_nvfp4, w_nvfp4 + x_bf16_b + y_f32_b,
                       sb.gate1_frac, "native_sm120a", target_s, [&](int i) {
                int slot = i % R;
                launch_plain(sb.Q_plain[slot], sb.S_plain[slot], d_X, d_X_raw, d_Y, sb.gs_plain, sp.N, sp.K, B);
            });

            // Arm 2: Fused Adaptive 4/6 GEMV (4.5 bpw)
            time_phase(sp, B, "arm2_fouroversix_nvfp4", w_nvfp4, w_nvfp4 + x_bf16_b + y_f32_b,
                       sb.gate1_frac, "native_sm120a", target_s, [&](int i) {
                int slot = i % R;
                launch_fouroversix(sb.Q_46[slot], sb.S_46[slot], d_X, d_X_raw, d_Y, sb.gs_raw_46, sp.N, sp.K, B);
            });

            // Arm 3: Fused Joint1b x 4/6 Dual-Projection GEMV (5.5625 bpw, incl. O(BK) pretransform!)
            time_phase(sp, B, "arm3_joint1b46_dualproj", w_j1b, w_j1b + x_dual_b + y_f32_b,
                       sb.gate1_frac, "native_sm120a", target_s, [&](int i) {
                int slot = i % R;
                launch_joint1b46(sb.Q_j1b[slot], sb.S_j1b[slot], sb.MU_j1b[slot], sb.GATE_j1b[slot],
                                 d_X, d_X_raw, d_X_fwht, d_X_sum, d_Y,
                                 sb.gs_raw_46, sb.gs_mc_46, sp.N, sp.K, B);
            });

            // Arm 4: Fused Joint1b x 4/6 LM-Head + Single-Pass In-Register TubeGuard Top-2 (151936x4096)
            if (sp.is_lmhead) {
                CUDA_CHECK(cudaMemset(d_done, 0, sizeof(int)));
                double eff_tg = w_j1b + x_dual_b + (double)B * sizeof(TubeGuardOut);
                time_phase(sp, B, "arm4_lmhead_tubeguard", w_j1b, eff_tg,
                           sb.gate1_frac, "native_sm120a_singlepass", target_s, [&](int i) {
                    int slot = i % R;
                    launch_lmhead_tubeguard(
                        sb.Q_j1b[slot], sb.S_j1b[slot], sb.MU_j1b[slot], sb.GATE_j1b[slot],
                        d_X, d_X_raw, d_X_fwht, d_X_sum, d_partial, d_done, d_tg,
                        sb.gs_raw_46, sb.gs_mc_46, TAU_MARGIN, sp.N, sp.K, B, grid_tg);
                });
            }

            plan.destroy();
        }
        sb.free_all();
    }

    // Write JSON receipt
    std::ostringstream js;
    js << std::setprecision(8);
    js << "{\n";
    js << "  \"pretransform_x_dual_us\": [\n";
    for (size_t i = 0; i < pre_timings.size(); ++i) {
        js << "    {\"K\": " << pre_timings[i].K << ", \"B\": " << pre_timings[i].B
           << ", \"latency_us\": " << pre_timings[i].us << "}"
           << (i + 1 < pre_timings.size() ? "," : "") << "\n";
    }
    js << "  ],\n";
    js << "  \"records\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& r = records[i];
        js << "    {\n";
        js << "      \"shape\": \"" << r.shape << "\", \"N\": " << r.N << ", \"K\": " << r.K
           << ", \"B\": " << r.B << ", \"ring_slots\": " << r.ring_slots << ",\n";
        js << "      \"arm\": \"" << r.arm << "\", \"phase\": \"" << r.phase << "\",\n";
        js << "      \"iters\": " << r.iters << ", \"elapsed_s\": " << r.elapsed_s << ",\n";
        js << "      \"latency_ms\": " << r.latency_ms << ", \"tok_per_s\": " << r.tok_per_s << ",\n";
        js << "      \"weight_bytes\": " << (uint64_t)r.weight_bytes
           << ", \"effective_bytes\": " << (uint64_t)r.effective_bytes << ",\n";
        js << "      \"achieved_gbps\": " << r.achieved_gbps
           << ", \"gate1_frac\": " << r.gate1_frac
           << ", \"impl\": \"" << r.cublas_mode << "\"\n";
        js << "    }" << (i + 1 < records.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";

    std::ofstream ofs(out_path);
    ofs << js.str();
    ofs.close();

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_X_raw));
    CUDA_CHECK(cudaFree(d_X_fwht));
    CUDA_CHECK(cudaFree(d_X_sum));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_partial));
    CUDA_CHECK(cudaFree(d_done));
    CUDA_CHECK(cudaFree(d_tg));
    cublas.destroy();
    return 0;
}

// ============================================================================
// Targeted Nsight Compute Profiling Mode (--mode ncu)
// Profiles 1 clean cold launch of every arm on 4096x14336 (B=1), 8192x8192 (B=1,8),
// and 151936x4096 (B=1, incl. Arm 4 TubeGuard LM-Head).
// ============================================================================
static int run_ncu(int num_sms) {
    CublasLtRunner cublas;
    cublas.init();

    const int max_K = 14336;
    const int max_N = 151936;
    const int max_G = std::max(1, num_sms * 16);
    const float TAU_MARGIN = 0.25f;

    __nv_bfloat16* d_X = nullptr;
    __half *d_X_raw = nullptr, *d_X_fwht = nullptr;
    float *d_X_sum = nullptr, *d_Y = nullptr;
    Top2* d_partial = nullptr;
    int* d_done = nullptr;
    TubeGuardOut* d_tg = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, (size_t)8 * max_K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X_raw, (size_t)8 * max_K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_fwht, (size_t)8 * max_K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_sum, (size_t)8 * (max_K >> 4) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, (size_t)8 * max_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial, (size_t)8 * max_G * sizeof(Top2)));
    CUDA_CHECK(cudaMalloc(&d_done, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_tg, (size_t)8 * sizeof(TubeGuardOut)));
    CUDA_CHECK(cudaMemset(d_done, 0, sizeof(int)));

    std::vector<__nv_bfloat16> h_X((size_t)8 * max_K, __float2bfloat16_rn(0.25f));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Profile indices: 1 (4096x14336 B=1), 3 (8192x8192 B=1 & B=8), 4 (151936x4096 B=1)
    const int prof_shapes[3] = {1, 3, 4};
    for (int pi = 0; pi < 3; ++pi) {
        const ShapeSpec& sp = SHAPES[prof_shapes[pi]];
        ShapeBuffers sb;
        sb.allocate_and_init(sp.N, sp.K, 1, 0x300000ULL + (uint64_t)pi);

        std::vector<int> bs = (prof_shapes[pi] == 3) ? std::vector<int>{1, 8} : std::vector<int>{1};
        for (int B : bs) {
            int grid_tg = compute_tubeguard_grid(num_sms, max_G, sp.N, B);
            // Use cuBLASGemmEx or single heuristic query without multi-launch tuning loop under ncu!
            cublasLtMatmulDesc_t op_desc = nullptr;
            cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
            CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, sp.K, sp.N, sp.K));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, sp.K, B, sp.K));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F, sp.N, B, sp.N));
            cublasLtMatmulPreference_t pref = nullptr;
            CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
            CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cublas.ws_bytes, sizeof(cublas.ws_bytes)));
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            float alpha = 1.0f, beta = 0.0f;
            bool use_lt = (cublasLtMatmulAlgoGetHeuristic(
                cublas.lt, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaProfilerStart());
            if (use_lt) {
                CUBLAS_CHECK(cublasLtMatmul(cublas.lt, op_desc, &alpha, sb.W_bf16[0], a_desc, d_X, b_desc,
                    &beta, d_Y, c_desc, d_Y, c_desc, &res.algo, cublas.ws, cublas.ws_bytes, 0));
            } else {
                CUBLAS_CHECK(cublasGemmEx(cublas.cb, CUBLAS_OP_T, CUBLAS_OP_N, sp.N, B, sp.K,
                    &alpha, sb.W_bf16[0], CUDA_R_16BF, sp.K, d_X, CUDA_R_16BF, sp.K,
                    &beta, d_Y, CUDA_R_32F, sp.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
            launch_plain(sb.Q_plain[0], sb.S_plain[0], d_X, d_X_raw, d_Y, sb.gs_plain, sp.N, sp.K, B);
            launch_fouroversix(sb.Q_46[0], sb.S_46[0], d_X, d_X_raw, d_Y, sb.gs_raw_46, sp.N, sp.K, B);
            launch_joint1b46(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
                             d_X, d_X_raw, d_X_fwht, d_X_sum, d_Y,
                             sb.gs_raw_46, sb.gs_mc_46, sp.N, sp.K, B);
            if (sp.is_lmhead) {
                CUDA_CHECK(cudaMemset(d_done, 0, sizeof(int)));
                launch_lmhead_tubeguard(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
                                        d_X, d_X_raw, d_X_fwht, d_X_sum, d_partial, d_done, d_tg,
                                        sb.gs_raw_46, sb.gs_mc_46, TAU_MARGIN, sp.N, sp.K, B, grid_tg);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaProfilerStop());
            cublasLtMatmulPreferenceDestroy(pref);
            cublasLtMatmulDescDestroy(op_desc);
            cublasLtMatrixLayoutDestroy(a_desc);
            cublasLtMatrixLayoutDestroy(b_desc);
            cublasLtMatrixLayoutDestroy(c_desc);
        }
        sb.free_all();
    }

    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_X_raw));
    CUDA_CHECK(cudaFree(d_X_fwht));
    CUDA_CHECK(cudaFree(d_X_sum));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_partial));
    CUDA_CHECK(cudaFree(d_done));
    CUDA_CHECK(cudaFree(d_tg));
    cublas.destroy();
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = "verify";
    std::string out_path = "out.json";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (std::strcmp(argv[i], "--phase-file") == 0 && i + 1 < argc) g_phase_file = argv[++i];
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("DEVICE=%s CC=%d.%d SMs=%d L2=%dKB VRAM=%.2fGiB\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / 1024, (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    if (mode == "verify") return run_verify(out_path, prop.multiProcessorCount);
    if (mode == "bench") return run_bench(out_path, prop.multiProcessorCount);
    if (mode == "ncu") return run_ncu(prop.multiProcessorCount);
    fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 2;
}
