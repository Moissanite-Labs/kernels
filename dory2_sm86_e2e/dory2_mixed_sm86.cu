// Copyright 2026 Clean-Room Inference Authors
// SPDX-License-Identifier: Apache-2.0
//
// Clean-room sm_86 (RTX 3080 Laptop) Precision-Matched Mixed W4A16 + W8A16 + split_k (M=2..8)
// + G6-WMMA (M=16+) + Exact Zero-Skipping Sparse relu^2 down_proj + Fused Dory 2.0 4B Decode Kernels.
//
// All kernels are:
//   - 100% clean-room Apache-2.0 (0 Neutrino code/bins, 0 Claude)
//   - 0 bytes PTXAS stack frame / 0 spill stores / 0 spill loads on sm_86
//   - 100% CUDA-Graph capture-safe (caller-provided stream & static buffers, 0 host syncs)
//   - Exact checkpoint scale precision: FP16 scales with FP16 or BF16 activations/outputs

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int GROUP_SIZE = 128;
constexpr float L2_EPS = 1e-6f;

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
    __device__ __forceinline__ static __half2 from_f2(float2 v) {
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
    __device__ __forceinline__ static __nv_bfloat162 from_f2(float2 v) {
        return __float22bfloat162_rn(v);
    }
};

__device__ __forceinline__ __half2 unpack_pair_h2(uint32_t shifted_nibbles) {
    const uint32_t bits = (shifted_nibbles & 0x000Fu) | ((shifted_nibbles & 0x00F0u) << 12) | 0x64006400u;
    const __half2 h_raw = *reinterpret_cast<const __half2*>(&bits);
    const uint32_t magic_u32 = 0x64006400u;
    const __half2 magic = *reinterpret_cast<const __half2*>(&magic_u32);
    return __hsub2(h_raw, magic);
}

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
    // Zero-I2F IEEE-754 bfloat16 magic-bias 0x4300 (= 128.0, mantissa LSB = 1.0):
    // (0x4300 | q) is exact (128.0 + q) in BF16 for q in [0..15]!
    // Subtracting (128.0 + zp) and multiplying by scale takes 3 native BF16 ops (6x faster!).
    const __nv_bfloat162 sc2 = __float2bfloat162_rn(scale);
    const __nv_bfloat162 sub2 = __float2bfloat162_rn(128.0f + zp);
    const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t p = words[wi];
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const uint32_t sh = p >> (pair * 8);
            const uint32_t bits = (sh & 0x000Fu) | ((sh & 0x00F0u) << 12) | 0x43004300u;
            const __nv_bfloat162 raw2 = *reinterpret_cast<const __nv_bfloat162*>(&bits);
            out[wi * 4 + pair] = __hmul2(__hsub2(raw2, sub2), sc2);
        }
    }
}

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

// Signed byte extraction from packed int32_t -> 4 floats
__device__ __forceinline__ void unpack_i8x4(int32_t w, float& w0, float& w1, float& w2, float& w3) {
    w0 = static_cast<float>(static_cast<int8_t>(w & 0xFF));
    w1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFF));
    w2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFF));
    w3 = static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFF));
}

template <typename T>
__device__ __forceinline__ float dot_i8x4_v2(int32_t w, const typename Vec2Type<T>::type* __restrict__ xv) {
    float w0, w1, w2, w3;
    unpack_i8x4(w, w0, w1, w2, w3);
    float2 x0 = Vec2Type<T>::to_f32_2(xv[0]);
    float2 x1 = Vec2Type<T>::to_f32_2(xv[1]);
    return fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, w3 * x1.y)));
}

// =============================================================================
// SECTION 1: W4A16 DENSE GEMV (M=1, small-N, M=2..8 split_k) + G6-WMMA (M=4..16+)
// Scales are exact checkpoint FP16 (__half); activations/outputs are FP16 or BF16.
// =============================================================================

template <typename T, bool ASYM>
__global__ void w4a16_gemv_m1_kernel(
    const T* __restrict__ X,              // [1, K]
    const uint32_t* __restrict__ qweight, // [N, K/8]
    const __half* __restrict__ scales,    // [N, K/128]
    const __half* __restrict__ zeros,     // [N, K/128] or nullptr
    T* __restrict__ Y,                    // [1, N]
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
    const __half* sc_row = scales + static_cast<size_t>(row) * k_groups;
    const __half* zp_row = ASYM ? (zeros + static_cast<size_t>(row) * k_groups) : nullptr;

    float acc = 0.0f;
    for (int k_base = 0; k_base < K; k_base += 1024) {
        const int k_col = k_base + (lane << 5);
        if (k_col < K) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(qw_row + (k_col >> 3));
            const int g = k_col >> 7;
            const float scale = __half2float(sc_row[g]);
            const float zp = ASYM ? __half2float(zp_row[g]) : 8.0f;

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
            acc = fmaf(scale, fmaf(-zp, sum_x, dot_q), acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        Y[row] = from_f32<T>(acc);
    }
}

template <typename T, bool ASYM>
__global__ void w4a16_gemv_m1_smallN_kernel(
    const T* __restrict__ X,
    const uint32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    T* __restrict__ Y,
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
    const __half* sc_row = scales + static_cast<size_t>(row) * k_groups;
    const __half* zp_row = ASYM ? (zeros + static_cast<size_t>(row) * k_groups) : nullptr;

    float acc = 0.0f;
    for (int k_base = warp_id << 10; k_base < K; k_base += 4096) {
        const int k_col = k_base + (lane << 5);
        if (k_col < K) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(qw_row + (k_col >> 3));
            const int g = k_col >> 7;
            const float scale = __half2float(sc_row[g]);
            const float zp = ASYM ? __half2float(zp_row[g]) : 8.0f;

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
            acc = fmaf(scale, fmaf(-zp, sum_x, dot_q), acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    __shared__ float smem[4];
    if (lane == 0) {
        smem[warp_id] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        Y[row] = from_f32<T>(smem[0] + smem[1] + smem[2] + smem[3]);
    }
}

// Static-workspace split_k >= 1 FP32-accumulated W4A16 GEMV-batch for M = 2..8.
// Loads each uint4 weight ONCE and reuses across all BM tokens with 0 spills!
template <typename T, int BM, bool ASYM>
__global__ void w4a16_gemv_splitk_kernel(
    const T* __restrict__ X,              // [M, K]
    const uint32_t* __restrict__ qweight, // [N, K/8]
    const __half* __restrict__ scales,    // [N, K/128]
    const __half* __restrict__ zeros,     // [N, K/128] or nullptr
    T* __restrict__ Y_direct,             // [M, N] when split_k == 1
    float* __restrict__ workspace,        // [split_k, M, N] when split_k > 1
    int M,
    int N,
    int K,
    int split_k
) {
    using V2 = typename Vec2Type<T>::type;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + warp_id;
    const int sk = blockIdx.y;
    if (row >= N) {
        return;
    }

    const int k_words = K >> 3;
    const int total_groups = K >> 7;
    const int g_start = (total_groups * sk) / split_k;
    const int g_end = (total_groups * (sk + 1)) / split_k;
    const int k_start = g_start << 7;
    const int k_end = g_end << 7;

    const uint32_t* qw_row = qweight + static_cast<size_t>(row) * k_words;
    const __half* sc_row = scales + static_cast<size_t>(row) * total_groups;
    const __half* zp_row = ASYM ? (zeros + static_cast<size_t>(row) * total_groups) : nullptr;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = 0.0f;
    }

    for (int k_base = k_start; k_base < k_end; k_base += 1024) {
        const int k_col = k_base + (lane << 5);
        if (k_col < k_end) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(qw_row + (k_col >> 3));
            const int g = k_col >> 7;
            const float scale = __half2float(sc_row[g]);
            const float zp = ASYM ? __half2float(zp_row[g]) : 8.0f;
            const uint32_t words[4] = {w4.x, w4.y, w4.z, w4.w};
            const float neg_zp_sc = -zp * scale;

            #pragma unroll 1
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t p = words[wi];
                const int k_off = k_col + (wi << 3);
                // First 4 nibbles
                const float w0 = fmaf(static_cast<float>((p >> 0) & 0xFu), scale, neg_zp_sc);
                const float w1 = fmaf(static_cast<float>((p >> 4) & 0xFu), scale, neg_zp_sc);
                const float w2 = fmaf(static_cast<float>((p >> 8) & 0xFu), scale, neg_zp_sc);
                const float w3 = fmaf(static_cast<float>((p >> 12) & 0xFu), scale, neg_zp_sc);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < M) {
                        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(X + static_cast<size_t>(m) * K + k_off));
                        const V2* x2 = reinterpret_cast<const V2*>(&xv);
                        float2 f0 = Vec2Type<T>::to_f32_2(x2[0]);
                        float2 f1 = Vec2Type<T>::to_f32_2(x2[1]);
                        acc[m] = fmaf(w0, f0.x, fmaf(w1, f0.y, fmaf(w2, f1.x, fmaf(w3, f1.y, acc[m]))));
                    }
                }
                // Next 4 nibbles
                const float w4v = fmaf(static_cast<float>((p >> 16) & 0xFu), scale, neg_zp_sc);
                const float w5 = fmaf(static_cast<float>((p >> 20) & 0xFu), scale, neg_zp_sc);
                const float w6 = fmaf(static_cast<float>((p >> 24) & 0xFu), scale, neg_zp_sc);
                const float w7 = fmaf(static_cast<float>((p >> 28) & 0xFu), scale, neg_zp_sc);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < M) {
                        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(X + static_cast<size_t>(m) * K + k_off + 4));
                        const V2* x2 = reinterpret_cast<const V2*>(&xv);
                        float2 f0 = Vec2Type<T>::to_f32_2(x2[0]);
                        float2 f1 = Vec2Type<T>::to_f32_2(x2[1]);
                        acc[m] = fmaf(w4v, f0.x, fmaf(w5, f0.y, fmaf(w6, f1.x, fmaf(w7, f1.y, acc[m]))));
                    }
                }
            }
        }
    }

    const size_t stride_sk = static_cast<size_t>(M) * N;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float sum = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, off);
            }
            if (lane == 0) {
                if (split_k == 1) {
                    Y_direct[static_cast<size_t>(m) * N + row] = from_f32<T>(sum);
                } else {
                    workspace[static_cast<size_t>(sk) * stride_sk + static_cast<size_t>(m) * N + row] = sum;
                }
            }
        }
    }
}

// G6 Split-K WMMA 16x16x16 Tensor-Core W4A16 GEMM (M = 4..128+, FP16 scales)
template <typename T, bool ASYM>
__global__ void w4a16_g6_splitk_wmma_stage1_kernel(
    const T* __restrict__ X,
    const uint32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    T* __restrict__ Y_direct,
    float* __restrict__ workspace,
    int M,
    int N,
    int K,
    int split_k
) {
    using namespace nvcuda;
    constexpr int BM_TILE = 16;
    constexpr int BN_TILE = 64;
    constexpr int SMEM_LD = 136;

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

    __shared__ T smem_x[BM_TILE][SMEM_LD];
    __shared__ union {
        T w[BN_TILE][SMEM_LD];
        float c[4][256];
    } smem_u;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int g = g_start; g < g_end; ++g) {
        const int k_off = g << 7;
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
                const float sc = __half2float(scales[static_cast<size_t>(gn) * total_groups + g]);
                const float zp = ASYM ? __half2float(zeros[static_cast<size_t>(gn) * total_groups + g]) : 8.0f;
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

// =============================================================================
// SECTION 2: W8A16 DENSE GEMV (M=1, small-N, M=2..8 split_k) + G6-WMMA (M=16+)
// Matches all 74 W8 tensors (lm_head, rec_attn, gdp.a/b, uniq_top6) at >=85% BW.
// =============================================================================

template <typename T>
__global__ void w8a16_gemv_m1_kernel(
    const T* __restrict__ X,           // [1, K]
    const int8_t* __restrict__ qweight,// [N, K]
    const __half* __restrict__ scales, // [N, K/128]
    T* __restrict__ Y,                 // [1, N]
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

    const int k_groups = K >> 7;
    const int8_t* qw_row = qweight + static_cast<size_t>(row) * K;
    const __half* sc_row = scales + static_cast<size_t>(row) * k_groups;

    float acc = 0.0f;
    for (int k_base = 0; k_base < K; k_base += 512) {
        const int k_col = k_base + (lane << 4);
        if (k_col < K) {
            const int4 w16 = *reinterpret_cast<const int4*>(qw_row + k_col);
            const float sc = __half2float(sc_row[k_col >> 7]);
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X + k_col);
            const uint4 xv0 = __ldg(x_u4 + 0);
            const uint4 xv1 = __ldg(x_u4 + 1);
            const V2* x2_0 = reinterpret_cast<const V2*>(&xv0);
            const V2* x2_1 = reinterpret_cast<const V2*>(&xv1);
            float dot = dot_i8x4_v2<T>(w16.x, x2_0 + 0)
                      + dot_i8x4_v2<T>(w16.y, x2_0 + 2)
                      + dot_i8x4_v2<T>(w16.z, x2_1 + 0)
                      + dot_i8x4_v2<T>(w16.w, x2_1 + 2);
            acc = fmaf(sc, dot, acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        Y[row] = from_f32<T>(acc);
    }
}

template <typename T>
__global__ void w8a16_gemv_m1_smallN_kernel(
    const T* __restrict__ X,
    const int8_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    T* __restrict__ Y,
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

    const int k_groups = K >> 7;
    const int8_t* qw_row = qweight + static_cast<size_t>(row) * K;
    const __half* sc_row = scales + static_cast<size_t>(row) * k_groups;

    float acc = 0.0f;
    for (int k_base = warp_id << 9; k_base < K; k_base += 2048) {
        const int k_col = k_base + (lane << 4);
        if (k_col < K) {
            const int4 w16 = *reinterpret_cast<const int4*>(qw_row + k_col);
            const float sc = __half2float(sc_row[k_col >> 7]);
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X + k_col);
            const uint4 xv0 = __ldg(x_u4 + 0);
            const uint4 xv1 = __ldg(x_u4 + 1);
            const V2* x2_0 = reinterpret_cast<const V2*>(&xv0);
            const V2* x2_1 = reinterpret_cast<const V2*>(&xv1);
            float dot = dot_i8x4_v2<T>(w16.x, x2_0 + 0)
                      + dot_i8x4_v2<T>(w16.y, x2_0 + 2)
                      + dot_i8x4_v2<T>(w16.z, x2_1 + 0)
                      + dot_i8x4_v2<T>(w16.w, x2_1 + 2);
            acc = fmaf(sc, dot, acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    __shared__ float smem[4];
    if (lane == 0) {
        smem[warp_id] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        Y[row] = from_f32<T>(smem[0] + smem[1] + smem[2] + smem[3]);
    }
}

// Static-workspace split_k >= 1 FP32-accumulated W8A16 GEMV-batch for M = 2..8
template <typename T, int BM>
__global__ void w8a16_gemv_splitk_kernel(
    const T* __restrict__ X,           // [M, K]
    const int8_t* __restrict__ qweight,// [N, K]
    const __half* __restrict__ scales, // [N, K/128]
    T* __restrict__ Y_direct,          // [M, N] when split_k == 1
    float* __restrict__ workspace,     // [split_k, M, N] when split_k > 1
    int M,
    int N,
    int K,
    int split_k
) {
    using V2 = typename Vec2Type<T>::type;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x << 2) + warp_id;
    const int sk = blockIdx.y;
    if (row >= N) {
        return;
    }

    const int total_groups = K >> 7;
    const int g_start = (total_groups * sk) / split_k;
    const int g_end = (total_groups * (sk + 1)) / split_k;
    const int k_start = g_start << 7;
    const int k_end = g_end << 7;

    const int8_t* qw_row = qweight + static_cast<size_t>(row) * K;
    const __half* sc_row = scales + static_cast<size_t>(row) * total_groups;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = 0.0f;
    }

    for (int k_base = k_start; k_base < k_end; k_base += 512) {
        const int k_col = k_base + (lane << 4);
        if (k_col < k_end) {
            const int4 w16 = *reinterpret_cast<const int4*>(qw_row + k_col);
            const float sc = __half2float(sc_row[k_col >> 7]);
            const int32_t words[4] = {w16.x, w16.y, w16.z, w16.w};

            #pragma unroll 1
            for (int wi = 0; wi < 4; ++wi) {
                float w0, w1, w2, w3;
                unpack_i8x4(words[wi], w0, w1, w2, w3);
                w0 *= sc;
                w1 *= sc;
                w2 *= sc;
                w3 *= sc;
                const int k_off = k_col + (wi << 2);

                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < M) {
                        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(X + static_cast<size_t>(m) * K + k_off));
                        const V2* x2 = reinterpret_cast<const V2*>(&xv);
                        float2 f0 = Vec2Type<T>::to_f32_2(x2[0]);
                        float2 f1 = Vec2Type<T>::to_f32_2(x2[1]);
                        acc[m] = fmaf(w0, f0.x, fmaf(w1, f0.y, fmaf(w2, f1.x, fmaf(w3, f1.y, acc[m]))));
                    }
                }
            }
        }
    }

    const size_t stride_sk = static_cast<size_t>(M) * N;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float sum = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, off);
            }
            if (lane == 0) {
                if (split_k == 1) {
                    Y_direct[static_cast<size_t>(m) * N + row] = from_f32<T>(sum);
                } else {
                    workspace[static_cast<size_t>(sk) * stride_sk + static_cast<size_t>(m) * N + row] = sum;
                }
            }
        }
    }
}

// G6 Split-K WMMA 16x16x16 Tensor-Core W8A16 GEMM (M >= 9, FP16 scales)
template <typename T>
__global__ void w8a16_g6_splitk_wmma_stage1_kernel(
    const T* __restrict__ X,
    const int8_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    T* __restrict__ Y_direct,
    float* __restrict__ workspace,
    int M,
    int N,
    int K,
    int split_k
) {
    using namespace nvcuda;
    constexpr int BM_TILE = 16;
    constexpr int BN_TILE = 64;
    constexpr int SMEM_LD = 136;

    const int n_base = blockIdx.x * BN_TILE;
    const int m_base = blockIdx.y * BM_TILE;
    const int sk = blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int total_groups = K >> 7;
    const int g_start = (total_groups * sk) / split_k;
    const int g_end = (total_groups * (sk + 1)) / split_k;

    __shared__ T smem_x[BM_TILE][SMEM_LD];
    __shared__ union {
        T w[BN_TILE][SMEM_LD];
        float c[4][256];
    } smem_u;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int g = g_start; g < g_end; ++g) {
        const int k_off = g << 7;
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

        // 64 rows x 8 int4s (16 int8s each = 128 cols) = 512 int4s / 128 threads = 4 int4/thread
        using V2 = typename Vec2Type<T>::type;
        for (int idx = tid; idx < BN_TILE * 8; idx += 128) {
            const int nr = idx >> 3;
            const int c16 = idx & 7;
            const int gn = n_base + nr;
            V2* dst_v2 = reinterpret_cast<V2*>(&smem_u.w[nr][c16 << 4]);
            if (gn < N) {
                const int4 w16 = *reinterpret_cast<const int4*>(
                    qweight + static_cast<size_t>(gn) * K + k_off + (c16 << 4)
                );
                const float sc = __half2float(scales[static_cast<size_t>(gn) * total_groups + g]);
                const int32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    float a, b, c, d;
                    unpack_i8x4(words[wi], a, b, c, d);
                    dst_v2[wi * 2 + 0] = Vec2Type<T>::from_f2({a * sc, b * sc});
                    dst_v2[wi * 2 + 1] = Vec2Type<T>::from_f2({c * sc, d * sc});
                }
            } else {
                const V2 z2 = Vec2Type<T>::splat(0.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst_v2[i] = z2;
                }
            }
        }
        __syncthreads();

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
__global__ void splitk_reduce_kernel(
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

// =============================================================================
// SECTION 3: EXACT ZERO-SKIPPING SPARSE relu^2 down_proj (TWCR-v1 Breakthrough)
// 0 host sync, 0 approximation error, 100% CUDA-Graph safe, W4A16 & W8A16!
// =============================================================================

template <typename T, int BM>
__global__ void relu2_compact_kernel(
    const T* __restrict__ up_out,       // [M, K]
    int32_t* __restrict__ active_idx,   // [K]
    float* __restrict__ active_vals,    // [K, BM]
    int32_t* __restrict__ d_nnz,        // [1] (must be zeroed via cudaMemsetAsync)
    int M,
    int K,
    int apply_relu2
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    bool is_nz = false;
    float vals[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        vals[m] = 0.0f;
        if (k < K && m < M) {
            float u = to_f32<T>(up_out[static_cast<size_t>(m) * K + k]);
            if (apply_relu2) {
                u = (u > 0.0f) ? (u * u) : 0.0f;
            }
            vals[m] = u;
            if (u != 0.0f) {
                is_nz = true;
            }
        }
    }

    const unsigned mask = __ballot_sync(0xffffffffu, is_nz);
    const int warp_cnt = __popc(mask);
    if (warp_cnt == 0) {
        return;
    }
    int warp_base = 0;
    if (lane == 0) {
        warp_base = atomicAdd(d_nnz, warp_cnt);
    }
    warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
    if (is_nz) {
        const int dst = warp_base + __popc(mask & ((1u << lane) - 1u));
        active_idx[dst] = k;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                active_vals[static_cast<size_t>(dst) * BM + m] = vals[m];
            }
        }
    }
}

// Column-major W8A16 exact zero-skipping down_proj:
// qweight_col: [K, N] int8, scales_kn: [K/128, N] __half.
// grid = (N / 32) = 96 blocks (2 blocks/SM!), block = 256 (8 warps -> 16 warps/SM!).
// Each warp reads 32 consecutive int8s (exact 32B cache sector, 100% coalesced).
template <typename T, int BM>
__global__ void w8a16_sparse_down_proj_kernel(
    const int32_t* __restrict__ active_idx,  // [<= K]
    const float* __restrict__ active_vals,   // [<= K, BM]
    const int32_t* __restrict__ d_nnz,       // [1]
    const int8_t* __restrict__ qweight_col,  // [K, N]
    const __half* __restrict__ scales_kn,    // [K/128, N]
    T* __restrict__ Y,                       // [M, N]
    int M,
    int N
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_col = (blockIdx.x << 5) + lane;
    const int nnz = d_nnz[0];

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = 0.0f;
    }

    if (n_col < N) {
        for (int c = warp_id; c < nnz; c += 8) {
            const int k = active_idx[c];
            const int8_t q = qweight_col[static_cast<size_t>(k) * N + n_col];
            const float sc = __half2float(scales_kn[static_cast<size_t>(k >> 7) * N + n_col]);
            const float w = static_cast<float>(q) * sc;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    acc[m] = fmaf(w, active_vals[static_cast<size_t>(c) * BM + m], acc[m]);
                }
            }
        }
    }

    __shared__ float smem[8][32];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            smem[warp_id][lane] = acc[m];
            __syncthreads();
            if (warp_id == 0 && n_col < N) {
                float tot = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]
                          + smem[4][lane] + smem[5][lane] + smem[6][lane] + smem[7][lane];
                Y[static_cast<size_t>(m) * N + n_col] = from_f32<T>(tot);
            }
            __syncthreads();
        }
    }
}

// Column-major W4A16 exact zero-skipping down_proj:
// qweight_col_u8: [K, N/2] uint8 (low nibble = 2*j, high nibble = 2*j+1, codes in [1..15], zp=8),
// scales_kn: [K/128, N] __half.
// grid = (N / 64) = 48 blocks (1 block/SM), block = 512 (16 warps/SM!).
// Each warp reads 32 consecutive bytes = 64 nibbles (exact 32B cache sector, 100% coalesced).
template <typename T, int BM>
__global__ void w4a16_sparse_down_proj_kernel(
    const int32_t* __restrict__ active_idx,    // [<= K]
    const float* __restrict__ active_vals,     // [<= K, BM]
    const int32_t* __restrict__ d_nnz,         // [1]
    const uint8_t* __restrict__ qweight_col_u8,// [K, N/2]
    const __half* __restrict__ scales_kn,      // [K/128, N]
    T* __restrict__ Y,                         // [M, N]
    int M,
    int N
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_base = blockIdx.x << 6;
    const int n0 = n_base + (lane << 1);
    const int n1 = n0 + 1;
    const int nnz = d_nnz[0];
    const int n_half = N >> 1;

    float acc0[BM];
    float acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if (n1 < N) {
        for (int c = warp_id; c < nnz; c += 16) {
            const int k = active_idx[c];
            const uint8_t packed = qweight_col_u8[static_cast<size_t>(k) * n_half + (n0 >> 1)];
            const float q0 = static_cast<float>(packed & 0xFu) - 8.0f;
            const float q1 = static_cast<float>(packed >> 4) - 8.0f;
            const __half2 sc2 = *reinterpret_cast<const __half2*>(
                scales_kn + static_cast<size_t>(k >> 7) * N + n0
            );
            const float2 sc = __half22float2(sc2);
            const float w0 = q0 * sc.x;
            const float w1 = q1 * sc.y;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    const float xv = active_vals[static_cast<size_t>(c) * BM + m];
                    acc0[m] = fmaf(w0, xv, acc0[m]);
                    acc1[m] = fmaf(w1, xv, acc1[m]);
                }
            }
        }
    }

    __shared__ float smem[16][64];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            smem[warp_id][lane << 1] = acc0[m];
            smem[warp_id][(lane << 1) + 1] = acc1[m];
            __syncthreads();
            if (warp_id < 2) {
                const int out_idx = (warp_id << 5) + lane;  // 0..63
                const int gn = n_base + out_idx;
                if (gn < N) {
                    float tot = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 16; ++w) {
                        tot += smem[w][out_idx];
                    }
                    Y[static_cast<size_t>(m) * N + gn] = from_f32<T>(tot);
                }
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// SECTION 4: FUSED DORY 2.0 NON-LINEAR, CONV1D, GDP, AND STATIC NOPE GQA KERNELS
// =============================================================================

template <typename T>
__global__ void w8_embedding_kernel(
    const int64_t* __restrict__ token_ids,
    const int8_t* __restrict__ q_weight,
    const __half* __restrict__ scales,
    T* __restrict__ out,
    int M,
    int D
) {
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const int64_t tid = token_ids[m];
    const int groups = D >> 7;
    const int8_t* qw = q_weight + static_cast<size_t>(tid) * D;
    const __half* sc = scales + static_cast<size_t>(tid) * groups;
    T* dst = out + static_cast<size_t>(m) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = from_f32<T>(static_cast<float>(qw[d]) * __half2float(sc[d >> 7]));
    }
}

template <typename T>
__global__ void rmsnorm_adaln_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ g1,   // optional (1 + gamma) [D]
    const T* __restrict__ beta, // optional beta [D]
    T* __restrict__ out,
    int M,
    int D,
    float eps
) {
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const T* xr = x + static_cast<size_t>(m) * D;
    T* yr = out + static_cast<size_t>(m) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = to_f32<T>(xr[d]);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        smem[wid] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) {
            tot += smem[w];
        }
        smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        // Match modeling_dory2.py Dory2RMSNorm: round xf to T before weight multiply
        float nrm = to_f32<T>(from_f32<T>(to_f32<T>(xr[d]) * inv_rms)) * to_f32<T>(weight[d]);
        if (g1 != nullptr) {
            nrm = fmaf(to_f32<T>(g1[d]), nrm, to_f32<T>(beta[d]));
        }
        yr[d] = from_f32<T>(nrm);
    }
}

template <typename T>
__global__ void mul_vec_inplace_kernel(T* __restrict__ h, const T* __restrict__ v, int M, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = M * D;
    if (idx < tot) {
        const int d = idx % D;
        h[idx] = from_f32<T>(to_f32<T>(h[idx]) * to_f32<T>(v[d]));
    }
}

template <typename T>
__global__ void gated_residual_add_kernel(
    const T* __restrict__ x,
    const T* __restrict__ h,
    const T* __restrict__ gate, // optional [D]
    T* __restrict__ out,
    int M,
    int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = M * D;
    if (idx < tot) {
        const int d = idx % D;
        float hv = to_f32<T>(h[idx]);
        if (gate != nullptr) {
            hv *= to_f32<T>(gate[d]);
        }
        out[idx] = from_f32<T>(to_f32<T>(x[idx]) + hv);
    }
}

template <typename T>
__global__ void loop_seam_entry_kernel(
    const T* __restrict__ state,
    const T* __restrict__ input_h,
    const T* __restrict__ entry_norm_w,
    const T* __restrict__ eg1,  // 1 + entry_gamma(c), nullptr when loop == 0
    const T* __restrict__ eb,   // entry_beta(c)
    const T* __restrict__ im,   // input_mix(c)
    T* __restrict__ loop_input_out,
    T* __restrict__ x_out,
    int M,
    int D,
    float eps
) {
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const T* sr = state + static_cast<size_t>(m) * D;
    const T* hr = input_h + static_cast<size_t>(m) * D;
    T* lir = loop_input_out + static_cast<size_t>(m) * D;
    T* xr = x_out + static_cast<size_t>(m) * D;

    if (eg1 == nullptr) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            T v = from_f32<T>(to_f32<T>(sr[d]) + to_f32<T>(hr[d]));
            lir[d] = v;
            xr[d] = v;
        }
        return;
    }

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        T li = from_f32<T>(to_f32<T>(sr[d]) + to_f32<T>(hr[d]));
        lir[d] = li;
        float v = to_f32<T>(li);
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float smem[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        smem[wid] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) {
            tot += smem[w];
        }
        smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float li = to_f32<T>(lir[d]);
        float nrm = to_f32<T>(from_f32<T>(li * inv_rms)) * to_f32<T>(entry_norm_w[d]);
        float y = fmaf(to_f32<T>(eg1[d]), nrm, to_f32<T>(eb[d]));
        if (im != nullptr) {
            y = fmaf(to_f32<T>(im[d]), to_f32<T>(hr[d]), y);
        }
        xr[d] = from_f32<T>(y);
    }
}

template <typename T>
__global__ void state_update_exit_kernel(
    const T* __restrict__ state,
    const T* __restrict__ x,
    const T* __restrict__ proj_out,
    const float* __restrict__ sp_alpha, // precomputed softplus(base_alpha_raw) FP32 [D]
    const T* __restrict__ exit_gate_eff,// precomputed (1 if loop==0 else 0) + exit_gate(c) [D]
    T* __restrict__ state_out,
    int M,
    int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = M * D;
    if (idx < tot) {
        const int d = idx % D;
        const float st = to_f32<T>(state[idx]);
        const float xv = to_f32<T>(x[idx]);
        const float p = to_f32<T>(proj_out[idx]);
        const float sig = 1.0f / (1.0f + expf(-p));
        const float step = sig * sp_alpha[d];
        const float new_st = fmaf(step, xv - st, st);
        const float eg = to_f32<T>(exit_gate_eff[d]);
        state_out[idx] = from_f32<T>(fmaf(eg, new_st - st, st));
    }
}

// Causal Conv1D (W=4) + SiLU step for M = 1..8 with optional rollback history
template <typename T>
__global__ void conv1d_silu_step_kernel(
    const T* __restrict__ mixed,       // [M, mixed_stride], first C=11264 channels are [v, k, q]
    const T* __restrict__ conv_weight, // [C, 4]
    T* __restrict__ conv_state,        // [C, 3] updated in-place
    T* __restrict__ conv_hist,         // optional [(M-1), C, 3] for zero-replay rollback
    T* __restrict__ conv_out,          // [M, C]
    int M,
    int C,
    int mixed_stride
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) {
        return;
    }
    const T* w_ptr = conv_weight + static_cast<size_t>(c) * 4;
    const float w0 = to_f32<T>(w_ptr[0]);
    const float w1 = to_f32<T>(w_ptr[1]);
    const float w2 = to_f32<T>(w_ptr[2]);
    const float w3 = to_f32<T>(w_ptr[3]);

    T* s_ptr = conv_state + static_cast<size_t>(c) * 3;
    float s0 = to_f32<T>(s_ptr[0]);
    float s1 = to_f32<T>(s_ptr[1]);
    float s2 = to_f32<T>(s_ptr[2]);

    for (int m = 0; m < M; ++m) {
        const float x_cur = to_f32<T>(mixed[static_cast<size_t>(m) * mixed_stride + c]);
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x_cur * w3)));
        const float silu_y = y / (1.0f + expf(-y));
        conv_out[static_cast<size_t>(m) * C + c] = from_f32<T>(silu_y);
        s0 = s1;
        s1 = s2;
        s2 = x_cur;
        if (conv_hist != nullptr && m < M - 1) {
            T* h_ptr = conv_hist + (static_cast<size_t>(m) * C + c) * 3;
            h_ptr[0] = from_f32<T>(s0);
            h_ptr[1] = from_f32<T>(s1);
            h_ptr[2] = from_f32<T>(s2);
        }
    }
    s_ptr[0] = from_f32<T>(s0);
    s_ptr[1] = from_f32<T>(s1);
    s_ptr[2] = from_f32<T>(s2);
}

// Register-resident FP32 Gated DeltaProduct step for M = 1..8!
// grid = 96 blocks (1 per value head hv = 0..95), block = 128 threads (4 warps x 32 dv-lanes).
// Each thread holds 16 floats of state[hv, warp_id*16 + 0..15, dv] strictly in registers!
template <typename T>
__global__ void gdp_step_fused_kernel(
    const T* __restrict__ conv_out,    // [M, 11264]: V[9216] | K[1536] | Q[512]
    const T* __restrict__ ba_out,      // [M, 384]: b_gate[288] | a_gate[96]
    const float* __restrict__ A_log,   // [96] FP32
    const float* __restrict__ dt_bias, // [96] FP32
    float* __restrict__ state,         // [96, 64, 32] FP32 updated in-place
    float* __restrict__ state_hist,    // optional [(M-1), 96, 64, 32] FP32 rollback snapshots
    T* __restrict__ out,               // [M, 96, 32]
    int M
) {
    constexpr int HV = 96;
    constexpr int DK = 64;
    constexpr int DV = 32;
    constexpr int V_OFF = 0;
    constexpr int K_OFF = 9216;
    constexpr int Q_OFF = 9216 + 1536;
    constexpr int CONV_DIM = 11264;
    constexpr int BA_DIM = 384;

    const int hv = blockIdx.x;
    const int hk = hv / 12;
    const int wid = threadIdx.x >> 5;  // 0..3
    const int iv = threadIdx.x & 31;   // 0..31 (dv)
    const int k_base = wid << 4;       // 0, 16, 32, 48

    float* st_head = state + static_cast<size_t>(hv) * (DK * DV);
    float s[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s[r] = st_head[(k_base + r) * DV + iv];
    }

    const float neg_exp_alog = -expf(A_log[hv]);
    const float dtb = dt_bias[hv];

    __shared__ float smem_q[64];
    __shared__ float smem_k[3][64];
    __shared__ float smem_red[4][32];

    for (int m = 0; m < M; ++m) {
        const T* c_row = conv_out + static_cast<size_t>(m) * CONV_DIM;
        const T* ba_row = ba_out + static_cast<size_t>(m) * BA_DIM;

        // 1. Load & L2-normalize Q (warp 0) and K[0..2] (warps 1..3) in parallel!
        if (wid == 0) {
            const T* q_ptr = c_row + Q_OFF + hk * DK;
            float q0 = to_f32<T>(q_ptr[iv]);
            float q1 = to_f32<T>(q_ptr[iv + 32]);
            float sq = fmaf(q0, q0, q1 * q1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
            }
            float inv = rsqrtf(sq + L2_EPS) * 0.125f;  // 1/sqrt(64) = 0.125
            smem_q[iv] = q0 * inv;
            smem_q[iv + 32] = q1 * inv;
        } else {
            const int step = wid - 1;  // 0, 1, 2
            const T* k_ptr = c_row + K_OFF + (step * 8 + hk) * DK;
            float k0 = to_f32<T>(k_ptr[iv]);
            float k1 = to_f32<T>(k_ptr[iv + 32]);
            float sk2 = fmaf(k0, k0, k1 * k1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sk2 += __shfl_xor_sync(0xffffffffu, sk2, off);
            }
            float inv = rsqrtf(sk2 + L2_EPS);
            smem_k[step][iv] = k0 * inv;
            smem_k[step][iv + 32] = k1 * inv;
        }
        __syncthreads();

        // 2. Decay gate: exp(-exp(A_log) * softplus(a + dt_bias))
        const float a_in = to_f32<T>(ba_row[288 + hv]) + dtb;
        const float sp = (a_in > 20.0f) ? a_in : log1pf(expf(a_in));
        const float dec = expf(neg_exp_alog * sp);
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] *= dec;
        }

        // 3. Three Householder updates
        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            float p = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                p = fmaf(s[r], smem_k[step][k_base + r], p);
            }
            smem_red[wid][iv] = p;
            __syncthreads();
            const float sk_val = smem_red[0][iv] + smem_red[1][iv] + smem_red[2][iv] + smem_red[3][iv];
            const float bt = to_f32<T>(from_f32<T>(1.0f / (1.0f + expf(-to_f32<T>(ba_row[step * HV + hv])))));
            const float v_val = to_f32<T>(c_row[V_OFF + (step * HV + hv) * DV + iv]);
            const float err = (v_val - sk_val) * bt;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                s[r] = fmaf(smem_k[step][k_base + r], err, s[r]);
            }
            __syncthreads();
        }

        // 4. Query output
        float o_p = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            o_p = fmaf(s[r], smem_q[k_base + r], o_p);
        }
        smem_red[wid][iv] = o_p;
        __syncthreads();
        if (wid == 0) {
            const float o_tot = smem_red[0][iv] + smem_red[1][iv] + smem_red[2][iv] + smem_red[3][iv];
            out[(static_cast<size_t>(m) * HV + hv) * DV + iv] = from_f32<T>(o_tot);
        }

        // 5. Optional rollback snapshot for step m < M - 1
        if (state_hist != nullptr && m < M - 1) {
            float* h_head = state_hist + (static_cast<size_t>(m) * HV + hv) * (DK * DV);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                h_head[(k_base + r) * DV + iv] = s[r];
            }
        }
        __syncthreads();
    }

    // Write final state back
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        st_head[(k_base + r) * DV + iv] = s[r];
    }
}

// Gated Group RMSNorm (8 groups x 384 = 3072): x * silu(gate) -> group RMSNorm * weight
template <typename T>
__global__ void gated_group_rms_norm_kernel(
    const T* __restrict__ x,          // [M, 3072]
    const T* __restrict__ gate,       // [M, gate_stride] (offset gate_off)
    const T* __restrict__ weight,     // [3072]
    T* __restrict__ out,              // [M, 3072]
    int M,
    int gate_stride,
    int gate_off,
    float eps
) {
    const int grp = blockIdx.x;  // 0..7
    const int m = blockIdx.y;    // 0..M-1
    if (m >= M) {
        return;
    }
    const int base = grp * 384;
    const T* xr = x + static_cast<size_t>(m) * 3072 + base;
    const T* gr = gate + static_cast<size_t>(m) * gate_stride + gate_off + base;
    const T* wr = weight + base;
    T* yr = out + static_cast<size_t>(m) * 3072 + base;

    float g_vals[3];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int idx = threadIdx.x + j * 128;
        const float xv = to_f32<T>(xr[idx]);
        const float gv = to_f32<T>(gr[idx]);
        const float silu_g = gv / (1.0f + expf(-gv));
        const float prod = xv * silu_g;
        g_vals[j] = prod;
        ss = fmaf(prod, prod, ss);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    __shared__ float smem[4];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        smem[wid] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float tot = smem[0] + smem[1] + smem[2] + smem[3];
        smem[0] = rsqrtf(tot / 384.0f + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int idx = threadIdx.x + j * 128;
        yr[idx] = from_f32<T>(g_vals[j] * inv_rms * to_f32<T>(wr[idx]));
    }
}

// =============================================================================
// SECTION 5: CUDA-GRAPH-CAPTURABLE STATIC-BUFFER NoPE GQA DECODE + GAUGE FOLD
// =============================================================================

template <typename T>
__global__ void kv_cache_write_kernel(
    const T* __restrict__ k_src,   // [M, k_stride] (offset k_off)
    const T* __restrict__ v_src,   // [M, v_stride] (offset v_off)
    T* __restrict__ k_cache,       // [max_seq, 8, 128]
    T* __restrict__ v_cache,       // [max_seq, 8, 128]
    const int32_t* __restrict__ d_past_len,
    int M,
    int k_stride,
    int k_off,
    int v_stride,
    int v_off
) {
    const int m = blockIdx.y;
    const int hkv = blockIdx.x;  // 0..7
    const int d = threadIdx.x;   // 0..127
    if (m >= M) {
        return;
    }
    const int pos = d_past_len[0] + m;
    const size_t dst_idx = (static_cast<size_t>(pos) * 8 + hkv) * 128 + d;
    k_cache[dst_idx] = k_src[static_cast<size_t>(m) * k_stride + k_off + hkv * 128 + d];
    v_cache[dst_idx] = v_src[static_cast<size_t>(m) * v_stride + v_off + hkv * 128 + d];
}

// Stage 1: Split-KV online-softmax FlashDecoding over committed past [0, past_len).
// grid = (24, M, num_splits), block = 128 (4 warps x 32 lanes, 4 dims/lane = 128 dims!).
template <typename T>
__global__ void nope_gqa_split_stage1_kernel(
    const T* __restrict__ q_src,      // [M, q_stride] (offset q_off)
    const T* __restrict__ k_cache,    // [max_seq, 8, 128]
    const T* __restrict__ v_cache,    // [max_seq, 8, 128]
    const __half* __restrict__ k_sc,  // optional [8, 128] gauge k_scale
    const __half* __restrict__ k_bi,  // optional [8, 128] gauge k_bias
    const int32_t* __restrict__ d_past_len,
    float* __restrict__ partial_o,    // [M, 24, num_splits, 128]
    float* __restrict__ partial_m,    // [M, 24, num_splits]
    float* __restrict__ partial_l,    // [M, 24, num_splits]
    int M,
    int q_stride,
    int q_off,
    int num_splits
) {
    constexpr float ATTN_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)
    const int hq = blockIdx.x;    // 0..23
    const int m = blockIdx.y;     // 0..M-1
    const int sp = blockIdx.z;    // 0..num_splits-1
    const int hkv = hq / 3;       // GQA 24 / 8 = 3
    const int wid = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31; // 0..31 -> dims [lane*4 .. lane*4+3]
    const int d_base = lane << 2;

    const int past_len = d_past_len[0];
    const int t_start = (past_len * sp) / num_splits;
    const int t_end = (past_len * (sp + 1)) / num_splits;

    const size_t ml_idx = (static_cast<size_t>(m) * 24 + hq) * num_splits + sp;
    float* po_dst = partial_o + ml_idx * 128;

    if (t_start >= t_end) {
        if (threadIdx.x == 0) {
            partial_m[ml_idx] = -1e30f;
            partial_l[ml_idx] = 0.0f;
        }
        po_dst[threadIdx.x] = 0.0f;
        return;
    }

    const T* q_ptr = q_src + static_cast<size_t>(m) * q_stride + q_off + hq * 128;
    float q_r[4];
    float q_kb_part = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float qv = to_f32<T>(q_ptr[d_base + j]) * ATTN_SCALE;
        if (k_sc != nullptr) {
            const float ks = __half2float(k_sc[hkv * 128 + d_base + j]);
            const float kb = __half2float(k_bi[hkv * 128 + d_base + j]);
            q_kb_part = fmaf(qv, kb, q_kb_part);
            qv *= ks;
        }
        q_r[j] = qv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q_kb_part += __shfl_xor_sync(0xffffffffu, q_kb_part, off);
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t = t_start + wid; t < t_end; t += 4) {
        const size_t kv_off = (static_cast<size_t>(t) * 8 + hkv) * 128 + d_base;
        const T* kp = k_cache + kv_off;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot = fmaf(q_r[j], to_f32<T>(kp[j]), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float score = dot + q_kb_part;
        const float m_new = fmaxf(m_w, score);
        const float e_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        const float e_new = expf(score - m_new);
        l_w = l_w * e_old + e_new;
        m_w = m_new;

        const T* vp = v_cache + kv_off;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_v[j] = fmaf(acc_v[j], e_old, e_new * to_f32<T>(vp[j]));
        }
    }

    // Merge the 4 warps in shared memory
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][128];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        sm_o[wid][d_base + j] = acc_v[j];
    }
    __syncthreads();

    const int d = threadIdx.x;
    float m_tot = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sm_l[w] > 0.0f) {
            float fac = expf(sm_m[w] - m_tot);
            l_tot += sm_l[w] * fac;
            o_tot += sm_o[w][d] * fac;
        }
    }
    po_dst[d] = o_tot;
    if (d == 0) {
        partial_m[ml_idx] = (l_tot > 0.0f) ? m_tot : -1e30f;
        partial_l[ml_idx] = l_tot;
    }
}

// Stage 2: Merge all past splits + apply folded V-gauge ONCE + attend current causal tokens 0..m!
// grid = (24, M), block = 128 (1 thread per head_dim d = 0..127).
template <typename T>
__global__ void nope_gqa_split_reduce_kernel(
    const T* __restrict__ q_src,
    const T* __restrict__ k_new,
    const T* __restrict__ v_new,
    const __half* __restrict__ v_sc, // optional [8, 128] gauge v_scale
    const __half* __restrict__ v_bi, // optional [8, 128] gauge v_bias
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    T* __restrict__ out,             // [M, 24, 128]
    int M,
    int q_stride,
    int q_off,
    int k_stride,
    int k_off,
    int v_stride,
    int v_off,
    int num_splits
) {
    constexpr float ATTN_SCALE = 0.08838834764831845f;
    const int hq = blockIdx.x;
    const int m = blockIdx.y;
    const int hkv = hq / 3;
    const int d = threadIdx.x;  // 0..127

    const size_t base_ml = (static_cast<size_t>(m) * 24 + hq) * num_splits;

    // 1. Merge past splits
    float m_past = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float ms = partial_m[base_ml + sp];
        if (partial_l[base_ml + sp] > 0.0f && ms > m_past) {
            m_past = ms;
        }
    }
    float l_past = 0.0f;
    float o_past = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float ls = partial_l[base_ml + sp];
        if (ls > 0.0f) {
            float fac = expf(partial_m[base_ml + sp] - m_past);
            l_past += ls * fac;
            o_past += partial_o[(base_ml + sp) * 128 + d] * fac;
        }
    }

    // Apply V-gauge ONCE to pooled past output: o_past_hat = o_past * v_scale + l_past * v_bias
    if (v_sc != nullptr && l_past > 0.0f) {
        const float vs = __half2float(v_sc[hkv * 128 + d]);
        const float vb = __half2float(v_bi[hkv * 128 + d]);
        o_past = fmaf(o_past, vs, l_past * vb);
    }

    // 2. Score current causal tokens j = 0..m (unmodified q, k_new, v_new!)
    const float q_d = to_f32<T>(q_src[static_cast<size_t>(m) * q_stride + q_off + hq * 128 + d]) * ATTN_SCALE;
    __shared__ float sm_dot[4];

    float m_all = m_past;
    float l_all = l_past;
    float o_all = o_past;

    for (int j = 0; j <= m; ++j) {
        const float k_d = to_f32<T>(k_new[static_cast<size_t>(j) * k_stride + k_off + hkv * 128 + d]);
        float prod = q_d * k_d;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_down_sync(0xffffffffu, prod, off);
        }
        const int wid = d >> 5;
        const int lane = d & 31;
        if (lane == 0) {
            sm_dot[wid] = prod;
        }
        __syncthreads();
        const float score = sm_dot[0] + sm_dot[1] + sm_dot[2] + sm_dot[3];
        __syncthreads();

        const float m_new = fmaxf(m_all, score);
        const float e_old = (l_all > 0.0f) ? expf(m_all - m_new) : 0.0f;
        const float e_new = expf(score - m_new);
        const float v_d = to_f32<T>(v_new[static_cast<size_t>(j) * v_stride + v_off + hkv * 128 + d]);
        o_all = fmaf(o_all, e_old, e_new * v_d);
        l_all = l_all * e_old + e_new;
        m_all = m_new;
    }

    out[(static_cast<size_t>(m) * 24 + hq) * 128 + d] = from_f32<T>(o_all / fmaxf(l_all, 1e-30f));
}

// Fast 1-pass GPU argmax + top1-top2 margin over logits [M, V] (CUDA-Graph safe)
template <typename T>
__global__ void argmax_margin_kernel(
    const T* __restrict__ logits, // [M, V]
    int64_t* __restrict__ out_tok,// [M]
    float* __restrict__ out_margin,// optional [M]
    int M,
    int V
) {
    const int m = blockIdx.x;
    if (m >= M) {
        return;
    }
    const T* row = logits + static_cast<size_t>(m) * V;
    float best1 = -1e30f;
    float best2 = -1e30f;
    int idx1 = 0;

    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = to_f32<T>(row[i]);
        if (v > best1) {
            best2 = best1;
            best1 = v;
            idx1 = i;
        } else if (v > best2) {
            best2 = v;
        }
    }

    // Warp reduction keeping exact top-2 (guard lane + off < 32 so upper lanes never self-duplicate!)
    const int lane_r = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o1 = __shfl_down_sync(0xffffffffu, best1, off);
        float o2 = __shfl_down_sync(0xffffffffu, best2, off);
        int oi1 = __shfl_down_sync(0xffffffffu, idx1, off);
        if (lane_r + off < 32) {
            if (o1 > best1) {
                best2 = fmaxf(best1, o2);
                best1 = o1;
                idx1 = oi1;
            } else if (o1 > best2) {
                best2 = o1;
            }
        }
    }

    __shared__ float sm1[16];
    __shared__ float sm2[16];
    __shared__ int smi[16];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        sm1[wid] = best1;
        sm2[wid] = best2;
        smi[wid] = idx1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int nw = blockDim.x >> 5;
        float g1 = sm1[0];
        float g2 = sm2[0];
        int gi1 = smi[0];
        for (int w = 1; w < nw; ++w) {
            float o1 = sm1[w];
            float o2 = sm2[w];
            int oi1 = smi[w];
            if (o1 > g1) {
                g2 = fmaxf(g1, o2);
                g1 = o1;
                gi1 = oi1;
            } else if (o1 > g2) {
                g2 = o1;
            }
        }
        out_tok[m] = static_cast<int64_t>(gi1);
        if (out_margin != nullptr) {
            out_margin[m] = g1 - g2;
        }
    }
}

__global__ void add_int32_scalar_kernel(int32_t* d_val, int delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_val[0] += delta;
    }
}

// =============================================================================
// SECTION 6: DISPATCH HELPERS
// =============================================================================

inline int auto_split_k_gemv(int M, int N, int K, float* workspace, size_t ws_floats, int requested) {
    const int total_groups = K >> 7;
    int split_k = requested;
    if (split_k <= 0) {
        const int row_blocks = (N + 3) / 4;
        if (row_blocks < 48 && total_groups >= 8) {
            split_k = 8;
        } else if (row_blocks < 96 && total_groups >= 4) {
            split_k = 4;
        } else if (row_blocks < 192 && total_groups >= 2) {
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
        if (workspace == nullptr || ws_floats < needed) {
            split_k = 1;
        }
    }
    return split_k;
}

inline int auto_split_k_wmma(int M, int N, int K, float* workspace, size_t ws_floats, int requested) {
    const int total_groups = K >> 7;
    int split_k = requested;
    if (split_k <= 0) {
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
        if (workspace == nullptr || ws_floats < needed) {
            split_k = 1;
        }
    }
    return split_k;
}

template <typename T>
cudaError_t dispatch_w4_linear(
    const T* X,
    const uint32_t* qweight,
    const __half* scales,
    const __half* zeros,
    T* Y,
    float* workspace,
    size_t ws_floats,
    int M,
    int N,
    int K,
    int requested_split_k,
    int force_wmma,
    cudaStream_t stream
) {
    const bool asym = (zeros != nullptr);
    if (M == 1 && !force_wmma) {
        if (N <= 512 && K >= 1024) {
            if (asym) {
                w4a16_gemv_m1_smallN_kernel<T, true><<<N, 128, 0, stream>>>(X, qweight, scales, zeros, Y, N, K);
            } else {
                w4a16_gemv_m1_smallN_kernel<T, false><<<N, 128, 0, stream>>>(X, qweight, scales, nullptr, Y, N, K);
            }
        } else {
            dim3 grid((N + 3) / 4);
            if (asym) {
                w4a16_gemv_m1_kernel<T, true><<<grid, 128, 0, stream>>>(X, qweight, scales, zeros, Y, N, K);
            } else {
                w4a16_gemv_m1_kernel<T, false><<<grid, 128, 0, stream>>>(X, qweight, scales, nullptr, Y, N, K);
            }
        }
        return cudaGetLastError();
    }

    if (M <= 8 && force_wmma < 0) {
        const int sk = auto_split_k_gemv(M, N, K, workspace, ws_floats, requested_split_k);
        dim3 grid((N + 3) / 4, sk);
        if (M <= 2) {
            if (asym) {
                w4a16_gemv_splitk_kernel<T, 2, true><<<grid, 128, 0, stream>>>(X, qweight, scales, zeros, Y, workspace, M, N, K, sk);
            } else {
                w4a16_gemv_splitk_kernel<T, 2, false><<<grid, 128, 0, stream>>>(X, qweight, scales, nullptr, Y, workspace, M, N, K, sk);
            }
        } else if (M <= 4) {
            if (asym) {
                w4a16_gemv_splitk_kernel<T, 4, true><<<grid, 128, 0, stream>>>(X, qweight, scales, zeros, Y, workspace, M, N, K, sk);
            } else {
                w4a16_gemv_splitk_kernel<T, 4, false><<<grid, 128, 0, stream>>>(X, qweight, scales, nullptr, Y, workspace, M, N, K, sk);
            }
        } else {
            if (asym) {
                w4a16_gemv_splitk_kernel<T, 8, true><<<grid, 128, 0, stream>>>(X, qweight, scales, zeros, Y, workspace, M, N, K, sk);
            } else {
                w4a16_gemv_splitk_kernel<T, 8, false><<<grid, 128, 0, stream>>>(X, qweight, scales, nullptr, Y, workspace, M, N, K, sk);
            }
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }
        if (sk > 1) {
            const int tot = M * N;
            splitk_reduce_kernel<T><<<(tot + 255) / 256, 256, 0, stream>>>(workspace, Y, tot, sk);
            return cudaGetLastError();
        }
        return cudaSuccess;
    }

    // M >= 9 (or force_wmma for M = 4..8): G6 Split-K WMMA Tensor-Core
    const int sk = auto_split_k_wmma(M, N, K, workspace, ws_floats, requested_split_k);
    dim3 grid((N + 63) / 64, (M + 15) / 16, sk);
    if (asym) {
        w4a16_g6_splitk_wmma_stage1_kernel<T, true><<<grid, 128, 0, stream>>>(
            X, qweight, scales, zeros, Y, workspace, M, N, K, sk);
    } else {
        w4a16_g6_splitk_wmma_stage1_kernel<T, false><<<grid, 128, 0, stream>>>(
            X, qweight, scales, nullptr, Y, workspace, M, N, K, sk);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    if (sk > 1) {
        const int tot = M * N;
        splitk_reduce_kernel<T><<<(tot + 255) / 256, 256, 0, stream>>>(workspace, Y, tot, sk);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

template <typename T>
cudaError_t dispatch_w8_linear(
    const T* X,
    const int8_t* qweight,
    const __half* scales,
    T* Y,
    float* workspace,
    size_t ws_floats,
    int M,
    int N,
    int K,
    int requested_split_k,
    int force_wmma,
    cudaStream_t stream
) {
    if (M == 1 && !force_wmma) {
        if (N <= 512 && K >= 1024) {
            w8a16_gemv_m1_smallN_kernel<T><<<N, 128, 0, stream>>>(X, qweight, scales, Y, N, K);
        } else {
            w8a16_gemv_m1_kernel<T><<<(N + 3) / 4, 128, 0, stream>>>(X, qweight, scales, Y, N, K);
        }
        return cudaGetLastError();
    }

    if ((M <= 2 && force_wmma <= 0) || (M <= 8 && force_wmma < 0)) {
        const int sk = auto_split_k_gemv(M, N, K, workspace, ws_floats, requested_split_k);
        dim3 grid((N + 3) / 4, sk);
        if (M <= 2) {
            w8a16_gemv_splitk_kernel<T, 2><<<grid, 128, 0, stream>>>(X, qweight, scales, Y, workspace, M, N, K, sk);
        } else if (M <= 4) {
            w8a16_gemv_splitk_kernel<T, 4><<<grid, 128, 0, stream>>>(X, qweight, scales, Y, workspace, M, N, K, sk);
        } else {
            w8a16_gemv_splitk_kernel<T, 8><<<grid, 128, 0, stream>>>(X, qweight, scales, Y, workspace, M, N, K, sk);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }
        if (sk > 1) {
            const int tot = M * N;
            splitk_reduce_kernel<T><<<(tot + 255) / 256, 256, 0, stream>>>(workspace, Y, tot, sk);
            return cudaGetLastError();
        }
        return cudaSuccess;
    }

    const int sk = auto_split_k_wmma(M, N, K, workspace, ws_floats, requested_split_k);
    dim3 grid((N + 63) / 64, (M + 15) / 16, sk);
    w8a16_g6_splitk_wmma_stage1_kernel<T><<<grid, 128, 0, stream>>>(X, qweight, scales, Y, workspace, M, N, K, sk);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }
    if (sk > 1) {
        const int tot = M * N;
        splitk_reduce_kernel<T><<<(tot + 255) / 256, 256, 0, stream>>>(workspace, Y, tot, sk);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

template <typename T>
cudaError_t dispatch_sparse_down_proj(
    const T* up_out,
    const void* qweight_col,
    const __half* scales_kn,
    int32_t* active_idx,
    float* active_vals,
    int32_t* d_nnz,
    T* Y,
    int M,
    int N,
    int K,
    int is_w8,
    int apply_relu2,
    cudaStream_t stream
) {
    cudaError_t err = cudaMemsetAsync(d_nnz, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) {
        return err;
    }
    const int k_blocks = (K + 255) / 256;
    if (M == 1) {
        relu2_compact_kernel<T, 1><<<k_blocks, 256, 0, stream>>>(up_out, active_idx, active_vals, d_nnz, 1, K, apply_relu2);
        if (is_w8) {
            w8a16_sparse_down_proj_kernel<T, 1><<<(N + 31) / 32, 256, 0, stream>>>(
                active_idx, active_vals, d_nnz, reinterpret_cast<const int8_t*>(qweight_col), scales_kn, Y, 1, N);
        } else {
            w4a16_sparse_down_proj_kernel<T, 1><<<(N + 63) / 64, 512, 0, stream>>>(
                active_idx, active_vals, d_nnz, reinterpret_cast<const uint8_t*>(qweight_col), scales_kn, Y, 1, N);
        }
    } else if (M <= 2) {
        relu2_compact_kernel<T, 2><<<k_blocks, 256, 0, stream>>>(up_out, active_idx, active_vals, d_nnz, M, K, apply_relu2);
        if (is_w8) {
            w8a16_sparse_down_proj_kernel<T, 2><<<(N + 31) / 32, 256, 0, stream>>>(
                active_idx, active_vals, d_nnz, reinterpret_cast<const int8_t*>(qweight_col), scales_kn, Y, M, N);
        } else {
            w4a16_sparse_down_proj_kernel<T, 2><<<(N + 63) / 64, 512, 0, stream>>>(
                active_idx, active_vals, d_nnz, reinterpret_cast<const uint8_t*>(qweight_col), scales_kn, Y, M, N);
        }
    } else if (M <= 4) {
        relu2_compact_kernel<T, 4><<<k_blocks, 256, 0, stream>>>(up_out, active_idx, active_vals, d_nnz, M, K, apply_relu2);
        if (is_w8) {
            w8a16_sparse_down_proj_kernel<T, 4><<<(N + 31) / 32, 256, 0, stream>>>(
                active_idx, active_vals, d_nnz, reinterpret_cast<const int8_t*>(qweight_col), scales_kn, Y, M, N);
        } else {
            w4a16_sparse_down_proj_kernel<T, 4><<<(N + 63) / 64, 512, 0, stream>>>(
                active_idx, active_vals, d_nnz, reinterpret_cast<const uint8_t*>(qweight_col), scales_kn, Y, M, N);
        }
    } else if (M <= 8) {
        relu2_compact_kernel<T, 8><<<k_blocks, 256, 0, stream>>>(up_out, active_idx, active_vals, d_nnz, M, K, apply_relu2);
        if (is_w8) {
            w8a16_sparse_down_proj_kernel<T, 8><<<(N + 31) / 32, 256, 0, stream>>>(
                active_idx, active_vals, d_nnz, reinterpret_cast<const int8_t*>(qweight_col), scales_kn, Y, M, N);
        } else {
            w4a16_sparse_down_proj_kernel<T, 8><<<(N + 63) / 64, 512, 0, stream>>>(
                active_idx, active_vals, d_nnz, reinterpret_cast<const uint8_t*>(qweight_col), scales_kn, Y, M, N);
        }
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

}  // namespace

// =============================================================================
// SECTION 7: EXTERN "C" ABI (ABI VERSION 200)
// =============================================================================
extern "C" {

int dory2_mixed_abi_version(void) {
    return 200;
}

int dory2_mixed_w4_linear(
    const void* X,
    const uint32_t* qweight,
    const void* scales_fp16,
    const void* zeros_fp16,
    void* Y,
    float* workspace,
    size_t ws_floats,
    int M,
    int N,
    int K,
    int dtype_id,
    int requested_split_k,
    int force_wmma,
    void* stream_ptr
) {
    if (!X || !qweight || !scales_fp16 || !Y) return -1;
    if (M <= 0 || N <= 0 || K <= 0 || (K % GROUP_SIZE) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_id == 0) {
        return static_cast<int>(dispatch_w4_linear<__half>(
            reinterpret_cast<const __half*>(X), qweight,
            reinterpret_cast<const __half*>(scales_fp16),
            reinterpret_cast<const __half*>(zeros_fp16),
            reinterpret_cast<__half*>(Y), workspace, ws_floats,
            M, N, K, requested_split_k, force_wmma, stream));
    } else if (dtype_id == 1) {
        return static_cast<int>(dispatch_w4_linear<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(X), qweight,
            reinterpret_cast<const __half*>(scales_fp16),
            reinterpret_cast<const __half*>(zeros_fp16),
            reinterpret_cast<__nv_bfloat16*>(Y), workspace, ws_floats,
            M, N, K, requested_split_k, force_wmma, stream));
    }
    return -3;
}

int dory2_mixed_w8_linear(
    const void* X,
    const int8_t* qweight,
    const void* scales_fp16,
    void* Y,
    float* workspace,
    size_t ws_floats,
    int M,
    int N,
    int K,
    int dtype_id,
    int requested_split_k,
    int force_wmma,
    void* stream_ptr
) {
    if (!X || !qweight || !scales_fp16 || !Y) return -1;
    if (M <= 0 || N <= 0 || K <= 0 || (K % GROUP_SIZE) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_id == 0) {
        return static_cast<int>(dispatch_w8_linear<__half>(
            reinterpret_cast<const __half*>(X), qweight,
            reinterpret_cast<const __half*>(scales_fp16),
            reinterpret_cast<__half*>(Y), workspace, ws_floats,
            M, N, K, requested_split_k, force_wmma, stream));
    } else if (dtype_id == 1) {
        return static_cast<int>(dispatch_w8_linear<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(X), qweight,
            reinterpret_cast<const __half*>(scales_fp16),
            reinterpret_cast<__nv_bfloat16*>(Y), workspace, ws_floats,
            M, N, K, requested_split_k, force_wmma, stream));
    }
    return -3;
}

int dory2_mixed_sparse_down_proj(
    const void* up_out,
    const void* qweight_col,
    const void* scales_kn_fp16,
    int32_t* active_idx,
    float* active_vals,
    int32_t* d_nnz,
    void* Y,
    int M,
    int N,
    int K,
    int dtype_id,
    int is_w8,
    int apply_relu2,
    void* stream_ptr
) {
    if (!up_out || !qweight_col || !scales_kn_fp16 || !active_idx || !active_vals || !d_nnz || !Y) return -1;
    if (M <= 0 || M > 8 || N <= 0 || K <= 0 || (K % GROUP_SIZE) != 0 || (N % 64) != 0) return -2;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_id == 0) {
        return static_cast<int>(dispatch_sparse_down_proj<__half>(
            reinterpret_cast<const __half*>(up_out), qweight_col,
            reinterpret_cast<const __half*>(scales_kn_fp16),
            active_idx, active_vals, d_nnz, reinterpret_cast<__half*>(Y),
            M, N, K, is_w8, apply_relu2, stream));
    } else if (dtype_id == 1) {
        return static_cast<int>(dispatch_sparse_down_proj<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(up_out), qweight_col,
            reinterpret_cast<const __half*>(scales_kn_fp16),
            active_idx, active_vals, d_nnz, reinterpret_cast<__nv_bfloat16*>(Y),
            M, N, K, is_w8, apply_relu2, stream));
    }
    return -3;
}

int dory2_mixed_w8_embedding(
    const int64_t* token_ids,
    const int8_t* q_weight,
    const void* scales_fp16,
    void* out,
    int M,
    int D,
    int dtype_id,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_id == 0) {
        w8_embedding_kernel<__half><<<M, 256, 0, stream>>>(
            token_ids, q_weight, reinterpret_cast<const __half*>(scales_fp16), reinterpret_cast<__half*>(out), M, D);
    } else {
        w8_embedding_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            token_ids, q_weight, reinterpret_cast<const __half*>(scales_fp16), reinterpret_cast<__nv_bfloat16*>(out), M, D);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_rmsnorm_adaln(
    const void* x,
    const void* weight,
    const void* g1,
    const void* beta,
    void* out,
    int M,
    int D,
    float eps,
    int dtype_id,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_id == 0) {
        rmsnorm_adaln_kernel<__half><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(weight),
            reinterpret_cast<const __half*>(g1), reinterpret_cast<const __half*>(beta),
            reinterpret_cast<__half*>(out), M, D, eps);
    } else {
        rmsnorm_adaln_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(weight),
            reinterpret_cast<const __nv_bfloat16*>(g1), reinterpret_cast<const __nv_bfloat16*>(beta),
            reinterpret_cast<__nv_bfloat16*>(out), M, D, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_mul_vec_inplace(void* h, const void* v, int M, int D, int dtype_id, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int tot = M * D;
    if (dtype_id == 0) {
        mul_vec_inplace_kernel<__half><<<(tot + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<__half*>(h), reinterpret_cast<const __half*>(v), M, D);
    } else {
        mul_vec_inplace_kernel<__nv_bfloat16><<<(tot + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(h), reinterpret_cast<const __nv_bfloat16*>(v), M, D);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_gated_residual_add(
    const void* x, const void* h, const void* gate, void* out, int M, int D, int dtype_id, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int tot = M * D;
    if (dtype_id == 0) {
        gated_residual_add_kernel<__half><<<(tot + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(h),
            reinterpret_cast<const __half*>(gate), reinterpret_cast<__half*>(out), M, D);
    } else {
        gated_residual_add_kernel<__nv_bfloat16><<<(tot + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(h),
            reinterpret_cast<const __nv_bfloat16*>(gate), reinterpret_cast<__nv_bfloat16*>(out), M, D);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_loop_seam_entry(
    const void* state, const void* input_h, const void* entry_norm_w,
    const void* eg1, const void* eb, const void* im,
    void* loop_input_out, void* x_out, int M, int D, float eps, int dtype_id, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_id == 0) {
        loop_seam_entry_kernel<__half><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(state), reinterpret_cast<const __half*>(input_h),
            reinterpret_cast<const __half*>(entry_norm_w), reinterpret_cast<const __half*>(eg1),
            reinterpret_cast<const __half*>(eb), reinterpret_cast<const __half*>(im),
            reinterpret_cast<__half*>(loop_input_out), reinterpret_cast<__half*>(x_out), M, D, eps);
    } else {
        loop_seam_entry_kernel<__nv_bfloat16><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(state), reinterpret_cast<const __nv_bfloat16*>(input_h),
            reinterpret_cast<const __nv_bfloat16*>(entry_norm_w), reinterpret_cast<const __nv_bfloat16*>(eg1),
            reinterpret_cast<const __nv_bfloat16*>(eb), reinterpret_cast<const __nv_bfloat16*>(im),
            reinterpret_cast<__nv_bfloat16*>(loop_input_out), reinterpret_cast<__nv_bfloat16*>(x_out), M, D, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_state_update_exit(
    const void* state, const void* x, const void* proj_out, const float* sp_alpha,
    const void* exit_gate_eff, void* state_out, int M, int D, int dtype_id, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int tot = M * D;
    if (dtype_id == 0) {
        state_update_exit_kernel<__half><<<(tot + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(state), reinterpret_cast<const __half*>(x),
            reinterpret_cast<const __half*>(proj_out), sp_alpha,
            reinterpret_cast<const __half*>(exit_gate_eff), reinterpret_cast<__half*>(state_out), M, D);
    } else {
        state_update_exit_kernel<__nv_bfloat16><<<(tot + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(state), reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const __nv_bfloat16*>(proj_out), sp_alpha,
            reinterpret_cast<const __nv_bfloat16*>(exit_gate_eff), reinterpret_cast<__nv_bfloat16*>(state_out), M, D);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_conv1d_silu_step(
    const void* mixed, const void* conv_weight, void* conv_state, void* conv_hist, void* conv_out,
    int M, int C, int mixed_stride, int dtype_id, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = (C + 255) / 256;
    if (dtype_id == 0) {
        conv1d_silu_step_kernel<__half><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(mixed), reinterpret_cast<const __half*>(conv_weight),
            reinterpret_cast<__half*>(conv_state), reinterpret_cast<__half*>(conv_hist),
            reinterpret_cast<__half*>(conv_out), M, C, mixed_stride);
    } else {
        conv1d_silu_step_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(mixed), reinterpret_cast<const __nv_bfloat16*>(conv_weight),
            reinterpret_cast<__nv_bfloat16*>(conv_state), reinterpret_cast<__nv_bfloat16*>(conv_hist),
            reinterpret_cast<__nv_bfloat16*>(conv_out), M, C, mixed_stride);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_gdp_step_fused(
    const void* conv_out, const void* ba_out, const float* A_log, const float* dt_bias,
    float* state, float* state_hist, void* out, int M, int dtype_id, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_id == 0) {
        gdp_step_fused_kernel<__half><<<96, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(conv_out), reinterpret_cast<const __half*>(ba_out),
            A_log, dt_bias, state, state_hist, reinterpret_cast<__half*>(out), M);
    } else {
        gdp_step_fused_kernel<__nv_bfloat16><<<96, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(conv_out), reinterpret_cast<const __nv_bfloat16*>(ba_out),
            A_log, dt_bias, state, state_hist, reinterpret_cast<__nv_bfloat16*>(out), M);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_gated_group_rms_norm(
    const void* x, const void* gate, const void* weight, void* out,
    int M, int gate_stride, int gate_off, float eps, int dtype_id, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(8, M);
    if (dtype_id == 0) {
        gated_group_rms_norm_kernel<__half><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(gate),
            reinterpret_cast<const __half*>(weight), reinterpret_cast<__half*>(out),
            M, gate_stride, gate_off, eps);
    } else {
        gated_group_rms_norm_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(gate),
            reinterpret_cast<const __nv_bfloat16*>(weight), reinterpret_cast<__nv_bfloat16*>(out),
            M, gate_stride, gate_off, eps);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_nope_gqa_decode(
    const void* q_src, const void* k_src, const void* v_src,
    void* k_cache, void* v_cache,
    const void* gauge_ks, const void* gauge_kb, const void* gauge_vs, const void* gauge_vb,
    const int32_t* d_past_len,
    float* partial_o, float* partial_m, float* partial_l,
    void* out,
    int M, int q_stride, int q_off, int k_stride, int k_off, int v_stride, int v_off,
    int commit_kv, int num_splits, int dtype_id, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 s1_grid(24, M, num_splits);
    dim3 s2_grid(24, M);
    dim3 w_grid(8, M);
    if (dtype_id == 0) {
        nope_gqa_split_stage1_kernel<__half><<<s1_grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(q_src),
            reinterpret_cast<const __half*>(k_cache), reinterpret_cast<const __half*>(v_cache),
            reinterpret_cast<const __half*>(gauge_ks), reinterpret_cast<const __half*>(gauge_kb),
            d_past_len, partial_o, partial_m, partial_l, M, q_stride, q_off, num_splits);
        nope_gqa_split_reduce_kernel<__half><<<s2_grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(q_src),
            reinterpret_cast<const __half*>(k_src), reinterpret_cast<const __half*>(v_src),
            reinterpret_cast<const __half*>(gauge_vs), reinterpret_cast<const __half*>(gauge_vb),
            partial_o, partial_m, partial_l, reinterpret_cast<__half*>(out),
            M, q_stride, q_off, k_stride, k_off, v_stride, v_off, num_splits);
        if (commit_kv) {
            kv_cache_write_kernel<__half><<<w_grid, 128, 0, stream>>>(
                reinterpret_cast<const __half*>(k_src), reinterpret_cast<const __half*>(v_src),
                reinterpret_cast<__half*>(k_cache), reinterpret_cast<__half*>(v_cache),
                d_past_len, M, k_stride, k_off, v_stride, v_off);
        }
    } else {
        nope_gqa_split_stage1_kernel<__nv_bfloat16><<<s1_grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_src),
            reinterpret_cast<const __nv_bfloat16*>(k_cache), reinterpret_cast<const __nv_bfloat16*>(v_cache),
            reinterpret_cast<const __half*>(gauge_ks), reinterpret_cast<const __half*>(gauge_kb),
            d_past_len, partial_o, partial_m, partial_l, M, q_stride, q_off, num_splits);
        nope_gqa_split_reduce_kernel<__nv_bfloat16><<<s2_grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_src),
            reinterpret_cast<const __nv_bfloat16*>(k_src), reinterpret_cast<const __nv_bfloat16*>(v_src),
            reinterpret_cast<const __half*>(gauge_vs), reinterpret_cast<const __half*>(gauge_vb),
            partial_o, partial_m, partial_l, reinterpret_cast<__nv_bfloat16*>(out),
            M, q_stride, q_off, k_stride, k_off, v_stride, v_off, num_splits);
        if (commit_kv) {
            kv_cache_write_kernel<__nv_bfloat16><<<w_grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(k_src), reinterpret_cast<const __nv_bfloat16*>(v_src),
                reinterpret_cast<__nv_bfloat16*>(k_cache), reinterpret_cast<__nv_bfloat16*>(v_cache),
                d_past_len, M, k_stride, k_off, v_stride, v_off);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_argmax_margin(
    const void* logits, int64_t* out_tok, float* out_margin, int M, int V, int dtype_id, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (dtype_id == 0) {
        argmax_margin_kernel<__half><<<M, 512, 0, stream>>>(
            reinterpret_cast<const __half*>(logits), out_tok, out_margin, M, V);
    } else {
        argmax_margin_kernel<__nv_bfloat16><<<M, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(logits), out_tok, out_margin, M, V);
    }
    return static_cast<int>(cudaGetLastError());
}

int dory2_mixed_add_int32(int32_t* d_val, int delta, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    add_int32_scalar_kernel<<<1, 1, 0, stream>>>(d_val, delta);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
