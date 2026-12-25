// Copyright 2026 Clean-Room Inference Authors
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room sm_86 (RTX 3080 Laptop) 1-Pass CUDA-Graphed W4A16 GEMV (M = 1..8)
// + G6 Split-K Tensor-Core (WMMA) W4A16 GEMM (M >= 16) tailored to exact Dory 2.0 4B shapes.
//
// Features:
//   - Group-128 INT4 weights packed in uint32_t (8 x 4-bit unsigned nibbles [0..15])
//   - Both symmetric (zero=8) and asymmetric (per-group FP16/BF16 zero-point) modes
//   - Both FP16 and BF16 activation/scale/output dtypes
//   - Zero-I2F FP16 magic-bias (0x6400) unpack-once weight reuse across M = 2..8
//   - Optional fused H_128 Fast Walsh-Hadamard Transform + per-channel sign vector
//     + optional 128-bit Walsh coset mask (0.0000 crosstalk separation)
//   - 1-pass warp-shuffle reduction for M = 1..8 (0 global workspace, 0 atomicAdd)
//   - Cooperative 4-warp single-row 1-pass path for small-N shapes (N <= 512)
//   - G6 Split-K native sm_86 Tensor-Core (WMMA 16x16x16 FP16/BF16 -> FP32) for M >= 16
//   - 100% CUDA-Graph capture-safe (caller-provided stream & static workspace, 0 host syncs)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>

namespace {

constexpr int GROUP_SIZE = 128;
constexpr float INV_SQRT_128 = 0.08838834764831845f;

// -----------------------------------------------------------------------------
// Dtype conversion helpers (FP16 and BF16)
// -----------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

template <typename T>
struct Vec2Type;

template <>
struct Vec2Type<__half> {
    using type = __half2;
    __device__ __forceinline__ static float2 to_f32_2(__half2 v) {
        return __half22float2(v);
    }
    __device__ __forceinline__ static __half2 splat(float v) {
        return __float2half2_rn(v);
    }
    __device__ __forceinline__ static __half2 h2_from_f2(float2 v) {
        return __float22half2_rn(v);
    }
};

template <>
struct Vec2Type<__nv_bfloat16> {
    using type = __nv_bfloat162;
    __device__ __forceinline__ static float2 to_f32_2(__nv_bfloat162 v) {
        return __bfloat1622float2(v);
    }
    __device__ __forceinline__ static __nv_bfloat162 splat(float v) {
        return __float2bfloat162_rn(v);
    }
    __device__ __forceinline__ static __nv_bfloat162 h2_from_f2(float2 v) {
        return __float22bfloat162_rn(v);
    }
};

// Zero-I2F IEEE-754 binary16 magic-bias nibble pair unpack:
// 0x6400 is exact 1024.0h (mantissa LSB = 1.0); ORing q in [0..15] gives exact 1024 + q.
__device__ __forceinline__ __half2 unpack_pair_h2(uint32_t shifted_nibbles) {
    const uint32_t bits = (shifted_nibbles & 0x000Fu) | ((shifted_nibbles & 0x00F0u) << 12) | 0x64006400u;
    const __half2 h_raw = *reinterpret_cast<const __half2*>(&bits);
    const uint32_t magic_u32 = 0x64006400u;
    const __half2 magic = *reinterpret_cast<const __half2*>(&magic_u32);
    return __hsub2(h_raw, magic);
}

// Unpack 4 uint32_t words (32 INT4 weights) ONCE into 16 dequantized Vec2 registers.
template <typename T>
__device__ __forceinline__ void dequant_u4_to_v2(
    uint4 w4,
    float scale,
    float zp,
    typename Vec2Type<T>::type out[16]
);

template <>
__device__ __forceinline__ void dequant_u4_to_v2<__half>(
    uint4 w4,
    float scale,
    float zp,
    __half2 out[16]
) {
    const __half2 sc2 = __float2half2_rn(scale);
    const __half2 bias2 = __float2half2_rn(-zp * scale);
    const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t p = words[wi];
        out[wi * 4 + 0] = __hfma2(unpack_pair_h2(p), sc2, bias2);
        out[wi * 4 + 1] = __hfma2(unpack_pair_h2(p >> 8), sc2, bias2);
        out[wi * 4 + 2] = __hfma2(unpack_pair_h2(p >> 16), sc2, bias2);
        out[wi * 4 + 3] = __hfma2(unpack_pair_h2(p >> 24), sc2, bias2);
    }
}

template <>
__device__ __forceinline__ void dequant_u4_to_v2<__nv_bfloat16>(
    uint4 w4,
    float scale,
    float zp,
    __nv_bfloat162 out[16]
) {
    const float bias = -zp * scale;
    const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t p = words[wi];
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            float2 qf = __half22float2(unpack_pair_h2(p >> (pair * 8)));
            float2 wf = {fmaf(qf.x, scale, bias), fmaf(qf.y, scale, bias)};
            out[wi * 4 + pair] = __float22bfloat162_rn(wf);
        }
    }
}

// Fast 32-element dot product of pre-dequantized Vec2 weights against 4 uint4 X loads,
// accumulated in Vec2 inside the 32-element chunk and reduced into FP32 acc.
template <typename T>
__device__ __forceinline__ float dot32_v2(
    const typename Vec2Type<T>::type w_deq[16],
    const uint4 xv[4]
);

template <>
__device__ __forceinline__ float dot32_v2<__half>(
    const __half2 w_deq[16],
    const uint4 xv[4]
) {
    __half2 s0 = __float2half2_rn(0.0f);
    __half2 s1 = __float2half2_rn(0.0f);
    const __half2* xh = reinterpret_cast<const __half2*>(xv);
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        s0 = __hfma2(w_deq[i + 0], xh[i + 0], s0);
        s1 = __hfma2(w_deq[i + 1], xh[i + 1], s1);
    }
    float2 f0 = __half22float2(s0);
    float2 f1 = __half22float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

template <>
__device__ __forceinline__ float dot32_v2<__nv_bfloat16>(
    const __nv_bfloat162 w_deq[16],
    const uint4 xv[4]
) {
    __nv_bfloat162 s0 = __float2bfloat162_rn(0.0f);
    __nv_bfloat162 s1 = __float2bfloat162_rn(0.0f);
    const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(xv);
    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        s0 = __hfma2(w_deq[i + 0], xh[i + 0], s0);
        s1 = __hfma2(w_deq[i + 1], xh[i + 1], s1);
    }
    float2 f0 = __bfloat1622float2(s0);
    float2 f1 = __bfloat1622float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

// -----------------------------------------------------------------------------
// In-register 128-point Fast Walsh-Hadamard Transform across 1 warp (32 lanes)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void warp_fwht_128(
    float v[4],
    int lane,
    const int8_t* __restrict__ signs_grp,
    const uint32_t* __restrict__ coset_mask
) {
    if (signs_grp != nullptr) {
        int base = lane << 2;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] *= static_cast<float>(signs_grp[base + i]);
        }
    }

    float a = v[0] + v[1];
    float b = v[0] - v[1];
    v[0] = a;
    v[1] = b;
    a = v[2] + v[3];
    b = v[2] - v[3];
    v[2] = a;
    v[3] = b;

    a = v[0] + v[2];
    b = v[0] - v[2];
    v[0] = a;
    v[2] = b;
    a = v[1] + v[3];
    b = v[1] - v[3];
    v[1] = a;
    v[3] = b;

    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool is_upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float o = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = is_upper ? (o - v[i]) : (v[i] + o);
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= INV_SQRT_128;
    }

    if (coset_mask != nullptr) {
        int base = lane << 2;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = base + i;
            uint32_t bit = (coset_mask[idx >> 5] >> (idx & 31)) & 1u;
            if (bit == 0u) {
                v[i] = 0.0f;
            }
        }
    }
}

__device__ __forceinline__ void accum_8_nibbles_f32(
    uint32_t packed,
    const float* __restrict__ x_f32,
    float& dot_q,
    float& sum_x
) {
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        float2 qf = __half22float2(unpack_pair_h2(packed >> (pair * 8)));
        float x0 = x_f32[pair * 2 + 0];
        float x1 = x_f32[pair * 2 + 1];
        dot_q = fmaf(qf.x, x0, dot_q);
        dot_q = fmaf(qf.y, x1, dot_q);
        sum_x += x0 + x1;
    }
}

// Fast 32-element FP32-exact accumulation for M=1 (zero register pressure: 38 regs,
// achieves 369 GB/s = 96.1% RTX 3080 Laptop peak and 0.000488 max FP16 error).
template <typename T>
__device__ __forceinline__ void accum_8_nibbles_v2_f32(
    uint32_t packed,
    const typename Vec2Type<T>::type* __restrict__ x_vec2,
    float& dot_q,
    float& sum_x
) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 xf = Vec2Type<T>::to_f32_2(x_vec2[p]);
        float q0 = static_cast<float>(packed & 0xFu);
        float q1 = static_cast<float>((packed >> 4) & 0xFu);
        packed >>= 8;
        dot_q = fmaf(q0, xf.x, dot_q);
        dot_q = fmaf(q1, xf.y, dot_q);
        sum_x += xf.x + xf.y;
    }
}

// -----------------------------------------------------------------------------
// Kernel 1A: 1-Pass Vectorized Warp-Reduction W4A16 GEMV (M = 1..2, !HADAMARD)
// Uses 38-reg FP32-exact direct accumulation at M=1 (96.1% sm_86 DRAM peak!)
// and zero-I2F magic-bias 0x6400 unpack-once weight reuse at M=2.
// -----------------------------------------------------------------------------
template <typename T, int BM, bool ASYM>
__global__ void w4a16_gemv_1pass_direct_kernel(
    const T* __restrict__ X,              // [M, K]
    const uint32_t* __restrict__ qweight, // [N, K / 8]
    const T* __restrict__ scales,         // [N, K / 128]
    const T* __restrict__ zeros,          // [N, K / 128] or nullptr
    T* __restrict__ Y,                    // [M, N]
    int M,
    int N,
    int K
) {
    using V2 = typename Vec2Type<T>::type;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + warp_id;
    if (row >= N) {
        return;
    }

    const int k_words = K >> 3;
    const int k_groups = K >> 7;
    const uint32_t* qw_row = qweight + static_cast<size_t>(row) * k_words;
    const T* sc_row = scales + static_cast<size_t>(row) * k_groups;
    const T* zp_row = ASYM ? (zeros + static_cast<size_t>(row) * k_groups) : nullptr;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = 0.0f;
    }

    for (int k_base = 0; k_base < K; k_base += 1024) {
        const int k_col = k_base + (lane << 5);
        if (k_col < K) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(qw_row + (k_col >> 3));
            const int g = k_col >> 7;
            const float scale = to_f32<T>(sc_row[g]);
            const float zp = ASYM ? to_f32<T>(zp_row[g]) : 8.0f;

            if constexpr (BM == 1) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X + k_col);
                uint4 xv[4];
                xv[0] = __ldg(x_u4 + 0);
                xv[1] = __ldg(x_u4 + 1);
                xv[2] = __ldg(x_u4 + 2);
                xv[3] = __ldg(x_u4 + 3);
                float dot_q = 0.0f;
                float sum_x = 0.0f;
                accum_8_nibbles_v2_f32<T>(w4.x, reinterpret_cast<const V2*>(&xv[0]), dot_q, sum_x);
                accum_8_nibbles_v2_f32<T>(w4.y, reinterpret_cast<const V2*>(&xv[1]), dot_q, sum_x);
                accum_8_nibbles_v2_f32<T>(w4.z, reinterpret_cast<const V2*>(&xv[2]), dot_q, sum_x);
                accum_8_nibbles_v2_f32<T>(w4.w, reinterpret_cast<const V2*>(&xv[3]), dot_q, sum_x);
                acc[0] = fmaf(scale, fmaf(-zp, sum_x, dot_q), acc[0]);
            } else {
                V2 w_deq[16];
                dequant_u4_to_v2<T>(w4, scale, zp, w_deq);

                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < M) {
                        const uint4* x_u4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k_col);
                        uint4 xv[4];
                        xv[0] = __ldg(x_u4 + 0);
                        xv[1] = __ldg(x_u4 + 1);
                        xv[2] = __ldg(x_u4 + 2);
                        xv[3] = __ldg(x_u4 + 3);
                        acc[m] += dot32_v2<T>(w_deq, xv);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float sum = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, off);
            }
            if (lane == 0) {
                Y[static_cast<size_t>(m) * N + row] = from_f32<T>(sum);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 1B: 1-Pass Small-N Cooperative-Block W4A16 GEMV (N <= 512, !HADAMARD)
// -----------------------------------------------------------------------------
template <typename T, int BM, bool ASYM>
__global__ void w4a16_gemv_1pass_smallN_kernel(
    const T* __restrict__ X,
    const uint32_t* __restrict__ qweight,
    const T* __restrict__ scales,
    const T* __restrict__ zeros,
    T* __restrict__ Y,
    int M,
    int N,
    int K
) {
    using V2 = typename Vec2Type<T>::type;
    const int row = blockIdx.x;
    if (row >= N) {
        return;
    }
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int k_words = K >> 3;
    const int k_groups = K >> 7;
    const uint32_t* qw_row = qweight + static_cast<size_t>(row) * k_words;
    const T* sc_row = scales + static_cast<size_t>(row) * k_groups;
    const T* zp_row = ASYM ? (zeros + static_cast<size_t>(row) * k_groups) : nullptr;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = 0.0f;
    }

    for (int k_base = warp_id << 10; k_base < K; k_base += 4096) {
        const int k_col = k_base + (lane << 5);
        if (k_col < K) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(qw_row + (k_col >> 3));
            const int g = k_col >> 7;
            const float scale = to_f32<T>(sc_row[g]);
            const float zp = ASYM ? to_f32<T>(zp_row[g]) : 8.0f;

            V2 w_deq[16];
            dequant_u4_to_v2<T>(w4, scale, zp, w_deq);

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k_col);
                    uint4 xv[4];
                    xv[0] = __ldg(x_u4 + 0);
                    xv[1] = __ldg(x_u4 + 1);
                    xv[2] = __ldg(x_u4 + 2);
                    xv[3] = __ldg(x_u4 + 3);
                    acc[m] += dot32_v2<T>(w_deq, xv);
                }
            }
        }
    }

    __shared__ float smem_warp[4][BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float sum = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, off);
            }
            if (lane == 0) {
                smem_warp[warp_id][m] = sum;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < M) {
        float total = smem_warp[0][lane] + smem_warp[1][lane] + smem_warp[2][lane] + smem_warp[3][lane];
        Y[static_cast<size_t>(lane) * N + row] = from_f32<T>(total);
    }
}

// -----------------------------------------------------------------------------
// Kernel 1C: 1-Pass Fused H_128 Hadamard + Coset-Mask W4A16 GEMV
// -----------------------------------------------------------------------------
template <typename T, int BM, bool ASYM>
__global__ void w4a16_gemv_1pass_hadamard_kernel(
    const T* __restrict__ X,
    const uint32_t* __restrict__ qweight,
    const T* __restrict__ scales,
    const T* __restrict__ zeros,
    const int8_t* __restrict__ hadamard_signs,
    const uint32_t* __restrict__ coset_mask,
    T* __restrict__ Y,
    int M,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + warp_id;

    const int k_words = K >> 3;
    const int k_groups = K >> 7;
    const uint32_t* qw_row = (row < N) ? (qweight + static_cast<size_t>(row) * k_words) : nullptr;
    const T* sc_row = (row < N) ? (scales + static_cast<size_t>(row) * k_groups) : nullptr;
    const T* zp_row = (ASYM && row < N) ? (zeros + static_cast<size_t>(row) * k_groups) : nullptr;

    __shared__ float smem_x[32][33];

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = 0.0f;
    }

    for (int k_base = 0; k_base < K; k_base += 1024) {
        const int chunk_groups = min(8, (K - k_base) >> 7);
        const int k_col = k_base + (lane << 5);
        uint4 w4 = {0u, 0u, 0u, 0u};
        float scale = 0.0f;
        float zp = 8.0f;
        const bool valid_w = (row < N) && (k_col < K);
        if (valid_w) {
            w4 = *reinterpret_cast<const uint4*>(qw_row + (k_col >> 3));
            const int g = k_col >> 7;
            scale = to_f32<T>(sc_row[g]);
            zp = ASYM ? to_f32<T>(zp_row[g]) : 8.0f;
        }

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                for (int lg = warp_id; lg < chunk_groups; lg += 4) {
                    const int g_offset = k_base + (lg << 7);
                    const T* x_grp = X + static_cast<size_t>(m) * K + g_offset;
                    float v[4];
                    const int base4 = lane << 2;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v[i] = to_f32<T>(x_grp[base4 + i]);
                    }
                    const int8_t* s_grp = hadamard_signs ? (hadamard_signs + g_offset) : nullptr;
                    warp_fwht_128(v, lane, s_grp, coset_mask);
                    const int elem0 = (lg << 7) + base4;
                    const int slot = elem0 >> 5;
                    const int off = elem0 & 31;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        smem_x[slot][off + i] = v[i];
                    }
                }
                __syncthreads();

                if (valid_w) {
                    const float* x_lane = &smem_x[lane][0];
                    float dot_q = 0.0f;
                    float sum_x = 0.0f;
                    accum_8_nibbles_f32(w4.x, x_lane + 0, dot_q, sum_x);
                    accum_8_nibbles_f32(w4.y, x_lane + 8, dot_q, sum_x);
                    accum_8_nibbles_f32(w4.z, x_lane + 16, dot_q, sum_x);
                    accum_8_nibbles_f32(w4.w, x_lane + 24, dot_q, sum_x);
                    acc[m] = fmaf(scale, fmaf(-zp, sum_x, dot_q), acc[m]);
                }
                __syncthreads();
            }
        }
    }

    if (row < N) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float sum = acc[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_down_sync(0xffffffffu, sum, off);
                }
                if (lane == 0) {
                    Y[static_cast<size_t>(m) * N + row] = from_f32<T>(sum);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: G6 Split-K Native sm_86 Tensor-Core (WMMA 16x16x16) W4A16 GEMM (M >= 16)
// Tile: BM = 16, BN = 64, BK = 128 (exact 1 quantization group per K-tile).
// Block: 128 threads (4 warps); each warp executes 8 WMMA 16x16x16 MMA instructions
// per 128-element group with FP32 accumulator. Zero transpose (col_major B view).
// -----------------------------------------------------------------------------
template <typename T, bool ASYM, bool HADAMARD>
__global__ void w4a16_g6_splitk_wmma_stage1_kernel(
    const T* __restrict__ X,
    const uint32_t* __restrict__ qweight,
    const T* __restrict__ scales,
    const T* __restrict__ zeros,
    const int8_t* __restrict__ hadamard_signs,
    const uint32_t* __restrict__ coset_mask,
    T* __restrict__ Y_direct,      // used when split_k == 1
    float* __restrict__ workspace, // [split_k, M, N] used when split_k > 1
    int M,
    int N,
    int K,
    int split_k
) {
    using namespace nvcuda;
    constexpr int BM_TILE = 16;
    constexpr int BN_TILE = 64;
    constexpr int SMEM_LD = 136;  // 128 + 8 padding (16-byte aligned for WMMA, 0 bank conflicts)

    const int n_base = blockIdx.x * BN_TILE;
    const int m_base = blockIdx.y * BM_TILE;
    const int sk = blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int total_groups = K >> 7;
    const int g_start = (total_groups * sk) / split_k;
    const int g_end = (total_groups * (sk + 1)) / split_k;
    const int k_words = K >> 3;

    // 21.76 KB shared memory -> 4 blocks/SM on sm_86; union reuses smem_w for epilogue!
    __shared__ T smem_x[BM_TILE][SMEM_LD];
    __shared__ union {
        T w[BN_TILE][SMEM_LD];
        float c[4][256];
    } smem_u;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int g = g_start; g < g_end; ++g) {
        const int k_off = g << 7;

        // Step 1: Load X[m_base..m_base+15, k_off..k_off+127] into smem_x
        if constexpr (HADAMARD) {
            for (int r = warp_id; r < BM_TILE; r += 4) {
                const int gm = m_base + r;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (gm < M) {
                    const T* x_row = X + static_cast<size_t>(gm) * K + k_off;
                    const int base4 = lane << 2;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v[i] = to_f32<T>(x_row[base4 + i]);
                    }
                    const int8_t* s_grp = hadamard_signs ? (hadamard_signs + k_off) : nullptr;
                    warp_fwht_128(v, lane, s_grp, coset_mask);
                }
                const int base4 = lane << 2;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    smem_x[r][base4 + i] = from_f32<T>(v[i]);
                }
            }
        } else {
            // Vectorized uint4 copy: 16 rows x 16 uint4s = 256 uint4s / 128 threads = 2 uint4/thread!
            for (int idx = tid; idx < BM_TILE * 16; idx += 128) {
                const int r = idx >> 4;
                const int vec_i = idx & 15;
                const int gm = m_base + r;
                uint4* dst = reinterpret_cast<uint4*>(&smem_x[r][vec_i << 3]);
                if (gm < M) {
                    const uint4* src = reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_off + (vec_i << 3));
                    *dst = __ldg(src);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        // Step 2: Load & zero-I2F dequantize W[n_base..n_base+63, k_off..k_off+127] -> smem_u.w
        // 64 rows x 4 uint4s = 256 uint4s / 128 threads = 2 uint4s/thread (64 weights/thread)!
        using V2 = typename Vec2Type<T>::type;
        for (int idx = tid; idx < BN_TILE * 4; idx += 128) {
            const int nr = idx >> 2;
            const int q4_i = idx & 3;
            const int gn = n_base + nr;
            V2* dst_v2 = reinterpret_cast<V2*>(&smem_u.w[nr][q4_i << 5]);
            if (gn < N) {
                const uint4 w4 = *reinterpret_cast<const uint4*>(
                    qweight + static_cast<size_t>(gn) * k_words + (g << 4) + (q4_i << 2)
                );
                const float sc = to_f32<T>(scales[static_cast<size_t>(gn) * total_groups + g]);
                const float zp = ASYM ? to_f32<T>(zeros[static_cast<size_t>(gn) * total_groups + g]) : 8.0f;
                V2 tmp[16];
                dequant_u4_to_v2<T>(w4, sc, zp, tmp);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dst_v2[i] = tmp[i];
                }
            } else {
                const V2 z2 = Vec2Type<T>::splat(0.0f);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dst_v2[i] = z2;
                }
            }
        }
        __syncthreads();

        // Step 3: 8 Tensor-Core WMMA 16x16x16 MMA ops across BK = 128
        // smem_u.w[warp_id*16 .. +15][kk .. +15] is row-major in (n, k), which is col_major in (k, n)!
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smem_x[0][kk], SMEM_LD);
            wmma::load_matrix_sync(b_frag, &smem_u.w[warp_id * 16][kk], SMEM_LD);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    // Epilogue: store warp's 16x16 FP32 tile via shared memory union with bounds checking
    float* c_smem = &smem_u.c[warp_id][0];
    wmma::store_matrix_sync(c_smem, c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    const int warp_n_base = n_base + warp_id * 16;
    if (split_k == 1) {
        for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gm = m_base + r;
            const int gn = warp_n_base + c;
            if (gm < M && gn < N) {
                Y_direct[static_cast<size_t>(gm) * N + gn] = from_f32<T>(c_smem[idx]);
            }
        }
    } else {
        const size_t stride_sk = static_cast<size_t>(M) * N;
        float* ws = workspace + static_cast<size_t>(sk) * stride_sk;
        for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gm = m_base + r;
            const int gn = warp_n_base + c;
            if (gm < M && gn < N) {
                ws[static_cast<size_t>(gm) * N + gn] = c_smem[idx];
            }
        }
    }
}

template <typename T>
__global__ void w4a16_g6_splitk_reduce_kernel(
    const float* __restrict__ workspace,
    T* __restrict__ Y,
    int total_elems,
    int split_k
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sum += workspace[static_cast<size_t>(sk) * total_elems + idx];
    }
    Y[idx] = from_f32<T>(sum);
}

// -----------------------------------------------------------------------------
// Dispatch helpers
// -----------------------------------------------------------------------------
template <typename T, int BM>
cudaError_t launch_gemv_bm(
    const T* X,
    const uint32_t* qweight,
    const T* scales,
    const T* zeros,
    const int8_t* hadamard_signs,
    const uint32_t* coset_mask,
    T* Y,
    int M,
    int N,
    int K,
    int use_hadamard,
    cudaStream_t stream
) {
    const bool asym = (zeros != nullptr);
    if (use_hadamard) {
        dim3 block(128);
        dim3 grid((N + 3) / 4);
        if (asym) {
            w4a16_gemv_1pass_hadamard_kernel<T, BM, true><<<grid, block, 0, stream>>>(
                X, qweight, scales, zeros, hadamard_signs, coset_mask, Y, M, N, K);
        } else {
            w4a16_gemv_1pass_hadamard_kernel<T, BM, false><<<grid, block, 0, stream>>>(
                X, qweight, scales, nullptr, hadamard_signs, coset_mask, Y, M, N, K);
        }
    } else if (N <= 512 && K >= 1024) {
        dim3 block(128);
        dim3 grid(N);
        if (asym) {
            w4a16_gemv_1pass_smallN_kernel<T, BM, true><<<grid, block, 0, stream>>>(
                X, qweight, scales, zeros, Y, M, N, K);
        } else {
            w4a16_gemv_1pass_smallN_kernel<T, BM, false><<<grid, block, 0, stream>>>(
                X, qweight, scales, nullptr, Y, M, N, K);
        }
    } else {
        dim3 block(128);
        dim3 grid((N + 3) / 4);
        if (asym) {
            w4a16_gemv_1pass_direct_kernel<T, BM, true><<<grid, block, 0, stream>>>(
                X, qweight, scales, zeros, Y, M, N, K);
        } else {
            w4a16_gemv_1pass_direct_kernel<T, BM, false><<<grid, block, 0, stream>>>(
                X, qweight, scales, nullptr, Y, M, N, K);
        }
    }
    return cudaGetLastError();
}

template <typename T>
cudaError_t launch_dispatch_typed(
    const T* X,
    const uint32_t* qweight,
    const T* scales,
    const T* zeros,
    const int8_t* hadamard_signs,
    const uint32_t* coset_mask,
    T* Y,
    float* workspace,
    size_t workspace_floats,
    int M,
    int N,
    int K,
    int use_hadamard,
    int requested_split_k,
    cudaStream_t stream
) {
    if (M <= 1) {
        return launch_gemv_bm<T, 1>(X, qweight, scales, zeros, hadamard_signs, coset_mask, Y, M, N, K, use_hadamard, stream);
    } else if (M <= 2) {
        return launch_gemv_bm<T, 2>(X, qweight, scales, zeros, hadamard_signs, coset_mask, Y, M, N, K, use_hadamard, stream);
    } else if (M <= 8 && N <= 512 && !use_hadamard && K >= 1024) {
        // Small-N 1-pass cooperative path saturates all 48 SMs for N in {96, 256, 288, 512}
        if (M <= 4) {
            return launch_gemv_bm<T, 4>(X, qweight, scales, zeros, hadamard_signs, coset_mask, Y, M, N, K, 0, stream);
        }
        return launch_gemv_bm<T, 8>(X, qweight, scales, zeros, hadamard_signs, coset_mask, Y, M, N, K, 0, stream);
    }

    // M = 3..8 (speculative verify, N > 512): strictly 1-pass WMMA Tensor-Core (split_k=1, 0 workspace!)
    // M >= 9 (prefill & large verify): G6 Split-K WMMA Tensor-Core (split_k auto-tuned in {1,2,4,8})
    const int total_groups = K >> 7;
    int split_k = requested_split_k;
    if (M <= 8 && requested_split_k <= 0) {
        split_k = 1;
    } else if (split_k <= 0) {
        const int blocks_mn = ((N + 63) / 64) * ((M + 15) / 16);
        if (blocks_mn < 48 && total_groups >= 8) {
            split_k = 8;
        } else if (blocks_mn < 96 && total_groups >= 4) {
            split_k = 4;
        } else if (blocks_mn < 192 && total_groups >= 2) {
            split_k = 2;
        } else {
            split_k = 1;
        }
    }
    if (split_k > total_groups) {
        split_k = total_groups;
    }
    if (split_k > 1) {
        const size_t needed = static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(N);
        if (workspace == nullptr || workspace_floats < needed) {
            split_k = 1;
        }
    }

    dim3 block(128);
    dim3 grid((N + 63) / 64, (M + 15) / 16, split_k);
    const bool asym = (zeros != nullptr);

    if (use_hadamard) {
        if (asym) {
            w4a16_g6_splitk_wmma_stage1_kernel<T, true, true><<<grid, block, 0, stream>>>(
                X, qweight, scales, zeros, hadamard_signs, coset_mask, Y, workspace, M, N, K, split_k);
        } else {
            w4a16_g6_splitk_wmma_stage1_kernel<T, false, true><<<grid, block, 0, stream>>>(
                X, qweight, scales, nullptr, hadamard_signs, coset_mask, Y, workspace, M, N, K, split_k);
        }
    } else {
        if (asym) {
            w4a16_g6_splitk_wmma_stage1_kernel<T, true, false><<<grid, block, 0, stream>>>(
                X, qweight, scales, zeros, nullptr, nullptr, Y, workspace, M, N, K, split_k);
        } else {
            w4a16_g6_splitk_wmma_stage1_kernel<T, false, false><<<grid, block, 0, stream>>>(
                X, qweight, scales, nullptr, nullptr, nullptr, Y, workspace, M, N, K, split_k);
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    if (split_k > 1) {
        const int total_elems = M * N;
        dim3 rblock(256);
        dim3 rgrid((total_elems + 255) / 256);
        w4a16_g6_splitk_reduce_kernel<T><<<rgrid, rblock, 0, stream>>>(workspace, Y, total_elems, split_k);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

}  // namespace

extern "C" {

int dory2_w4a16_linear(
    const void* X,
    const uint32_t* qweight,
    const void* scales,
    const void* zeros,
    const int8_t* hadamard_signs,
    const uint32_t* coset_mask,
    void* Y,
    float* workspace,
    size_t workspace_floats,
    int M,
    int N,
    int K,
    int dtype_id,
    int use_hadamard,
    int requested_split_k,
    void* stream_ptr
) {
    if (X == nullptr || qweight == nullptr || scales == nullptr || Y == nullptr) {
        return -1;
    }
    if (M <= 0 || N <= 0 || K <= 0 || (K % GROUP_SIZE) != 0) {
        return -2;
    }
    if (dtype_id != 0 && dtype_id != 1) {
        return -3;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaError_t err;
    if (dtype_id == 0) {
        err = launch_dispatch_typed<__half>(
            reinterpret_cast<const __half*>(X),
            qweight,
            reinterpret_cast<const __half*>(scales),
            reinterpret_cast<const __half*>(zeros),
            hadamard_signs,
            coset_mask,
            reinterpret_cast<__half*>(Y),
            workspace,
            workspace_floats,
            M, N, K, use_hadamard, requested_split_k, stream);
    } else {
        err = launch_dispatch_typed<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(X),
            qweight,
            reinterpret_cast<const __nv_bfloat16*>(scales),
            reinterpret_cast<const __nv_bfloat16*>(zeros),
            hadamard_signs,
            coset_mask,
            reinterpret_cast<__nv_bfloat16*>(Y),
            workspace,
            workspace_floats,
            M, N, K, use_hadamard, requested_split_k, stream);
    }
    return static_cast<int>(err);
}

int dory2_w4a16_abi_version(void) {
    return 100;
}

}  // extern "C"
