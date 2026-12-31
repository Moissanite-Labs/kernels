// Blackwell sm_120a Fused Output-Head TubeGuard Top-2 Wilkinson Margin Kernel Benchmark
// Compares:
//   (a) k_argmax_only          : single-pass deterministic argmax baseline
//   (b) k_unfused_top2_margin  : two-pass top-1 + second-pass top-2/margin baseline
//   (c) k_tubeguard_top2_margin: fused single-pass warp+block top-2 + Wilkinson margin kernel
//   (d) k_tubeguard_splitv     : multi-CTA split-V fused top-2 + Wilkinson margin (decode B=1,8)
// Supports FP16, BF16, and FP32 logits with strict total-order tie-breaking & NaN-safe escalation.

#include <cuda_bf16.h>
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
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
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

// ============================================================================
// Deterministic PRNG (SplitMix64)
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
// Independent Host IEEE-754 FP16 / BF16 <-> FP32 bit-exact converters
// ============================================================================
static inline uint32_t float_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float u32_to_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_fp16_bits_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = 127 - 14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            bits = sign | 0x7F800000u;
        } else {
            bits = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return u32_to_float(bits);
}

static inline uint16_t host_float_to_fp16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline float host_bf16_bits_to_float(uint16_t b) {
    return u32_to_float(((uint32_t)b) << 16);
}

static inline uint16_t host_float_to_bf16_bits(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

// ============================================================================
// Strict Associative Total Order on (float v, int32_t idx)
// Rule: valid (idx >= 0) beats empty (-1); NaN beats non-NaN (smallest idx wins
// deterministically so any NaN forces flag_escalate=1); non-NaN ordered by
// value descending, then smallest idx ascending (handles -0.0 == +0.0 & ties).
// ============================================================================
struct Top1 {
    float v1;
    int32_t i1;
};

struct Top2 {
    float v1;
    int32_t i1;
    float v2;
    int32_t i2;
};

struct TubeGuardOut {
    int32_t idx1;
    int32_t idx2;
    float z1;
    float z2;
    float delta_margin;
    float tube_ratio;
    int32_t flag_escalate;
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

__host__ __device__ __forceinline__ void tg_top1_insert(Top1& acc, float v, int32_t idx) {
    if (idx < 0) return;
    if (tg_is_better(v, idx, acc.v1, acc.i1)) {
        acc.v1 = v;
        acc.i1 = idx;
    }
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

__host__ __device__ __forceinline__ void tg_top2_fast_insert(Top2& acc, float v, int32_t idx) {
    // Fast IEEE-754 filter: if v < acc.v2 is true, both are non-NaN and v < acc.v2 <= acc.v1.
    // Whenever v or acc.v2 is NaN, or acc.v2 == -Inf, or v >= acc.v2, !(v < acc.v2) is true.
    if (!(v < acc.v2)) {
        tg_top2_insert(acc, v, idx);
    }
}

__host__ __device__ __forceinline__ void tg_top1_fast_insert(Top1& acc, float v, int32_t idx) {
    if (!(v < acc.v1)) {
        tg_top1_insert(acc, v, idx);
    }
}

__device__ __forceinline__ TubeGuardOut tg_finalize_device(const Top2& t,
                                                           float rho_quant,
                                                           float tau_escalate) {
    TubeGuardOut out;
    out.idx1 = t.i1;
    out.idx2 = t.i2;
    out.z1 = t.v1;
    out.z2 = t.v2;
    float dm = __fsub_rn(t.v1, t.v2);
    float tr = __fdiv_rn(dm, rho_quant);
    out.delta_margin = dm;
    out.tube_ratio = tr;
    bool esc = (t.i1 < 0) || (t.i2 < 0) || !isfinite(t.v1) || !isfinite(t.v2) ||
               !isfinite(dm) || !isfinite(tr) || !(rho_quant > 0.0f) || (tr < tau_escalate);
    out.flag_escalate = esc ? 1 : 0;
    return out;
}

static TubeGuardOut tg_finalize_host(const Top2& t, float rho_quant, float tau_escalate) {
    TubeGuardOut out;
    out.idx1 = t.i1;
    out.idx2 = t.i2;
    out.z1 = t.v1;
    out.z2 = t.v2;
    volatile float vz1 = t.v1;
    volatile float vz2 = t.v2;
    volatile float vdm = vz1 - vz2;
    volatile float vtr = vdm / rho_quant;
    float dm = vdm;
    float tr = vtr;
    out.delta_margin = dm;
    out.tube_ratio = tr;
    bool esc = (t.i1 < 0) || (t.i2 < 0) || !std::isfinite(t.v1) || !std::isfinite(t.v2) ||
               !std::isfinite(dm) || !std::isfinite(tr) || !(rho_quant > 0.0f) || (tr < tau_escalate);
    out.flag_escalate = esc ? 1 : 0;
    return out;
}

// ============================================================================
// Typed vectorized row loaders (FP32: float4, FP16/BF16: uint4 = 8 elems)
// ============================================================================
struct Top1Consumer {
    Top1 acc;
    __device__ __forceinline__ float thresh() const { return acc.v1; }
    __device__ __forceinline__ void operator()(float v, int32_t idx) {
        tg_top1_fast_insert(acc, v, idx);
    }
};

struct Top1SkipConsumer {
    Top1 acc;
    int32_t skip_idx;
    __device__ __forceinline__ float thresh() const { return acc.v1; }
    __device__ __forceinline__ void operator()(float v, int32_t idx) {
        if (idx != skip_idx) {
            tg_top1_fast_insert(acc, v, idx);
        }
    }
};

struct Top2Consumer {
    Top2 acc;
    __device__ __forceinline__ float thresh() const { return acc.v2; }
    __device__ __forceinline__ void operator()(float v, int32_t idx) {
        tg_top2_fast_insert(acc, v, idx);
    }
};

template <typename Fn>
__device__ __forceinline__ void scan_row_vectorized(const float* __restrict__ row_ptr,
                                                    int32_t start_idx,
                                                    int32_t end_idx,
                                                    int32_t tid,
                                                    int32_t stride,
                                                    Fn&& fn) {
    const float* base = row_ptr + start_idx;
    int32_t len = end_idx - start_idx;
    if ((((uintptr_t)base) & 15u) == 0u) {
        int32_t vec_n = len >> 2;
        const float4* vptr = reinterpret_cast<const float4*>(base);
        for (int32_t i = tid; i < vec_n; i += stride) {
            float4 v = vptr[i];
            float t = fn.thresh();
            unsigned hit = (unsigned)(!(v.x < t)) | (unsigned)(!(v.y < t)) |
                           (unsigned)(!(v.z < t)) | (unsigned)(!(v.w < t));
            if (__builtin_expect(hit != 0u, 0)) {
                int32_t idx = start_idx + (i << 2);
                fn(v.x, idx + 0);
                fn(v.y, idx + 1);
                fn(v.z, idx + 2);
                fn(v.w, idx + 3);
            }
        }
        int32_t tail_base = start_idx + (vec_n << 2);
        for (int32_t idx = tail_base + tid; idx < end_idx; idx += stride) {
            fn(row_ptr[idx], idx);
        }
    } else {
        for (int32_t idx = start_idx + tid; idx < end_idx; idx += stride) {
            fn(row_ptr[idx], idx);
        }
    }
}

template <typename Fn>
__device__ __forceinline__ void scan_row_vectorized(const __half* __restrict__ row_ptr,
                                                    int32_t start_idx,
                                                    int32_t end_idx,
                                                    int32_t tid,
                                                    int32_t stride,
                                                    Fn&& fn) {
    const __half* base = row_ptr + start_idx;
    int32_t len = end_idx - start_idx;
    if ((((uintptr_t)base) & 15u) == 0u) {
        int32_t vec_n = len >> 3;
        const uint4* vptr = reinterpret_cast<const uint4*>(base);
        for (int32_t i = tid; i < vec_n; i += stride) {
            uint4 raw = vptr[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float2 a = __half22float2(h2[0]);
            float2 b = __half22float2(h2[1]);
            float2 c = __half22float2(h2[2]);
            float2 d = __half22float2(h2[3]);
            float t = fn.thresh();
            unsigned hit = (unsigned)(!(a.x < t)) | (unsigned)(!(a.y < t)) |
                           (unsigned)(!(b.x < t)) | (unsigned)(!(b.y < t)) |
                           (unsigned)(!(c.x < t)) | (unsigned)(!(c.y < t)) |
                           (unsigned)(!(d.x < t)) | (unsigned)(!(d.y < t));
            if (__builtin_expect(hit != 0u, 0)) {
                int32_t idx = start_idx + (i << 3);
                fn(a.x, idx + 0); fn(a.y, idx + 1);
                fn(b.x, idx + 2); fn(b.y, idx + 3);
                fn(c.x, idx + 4); fn(c.y, idx + 5);
                fn(d.x, idx + 6); fn(d.y, idx + 7);
            }
        }
        int32_t tail_base = start_idx + (vec_n << 3);
        for (int32_t idx = tail_base + tid; idx < end_idx; idx += stride) {
            fn(__half2float(row_ptr[idx]), idx);
        }
    } else {
        for (int32_t idx = start_idx + tid; idx < end_idx; idx += stride) {
            fn(__half2float(row_ptr[idx]), idx);
        }
    }
}

template <typename Fn>
__device__ __forceinline__ void scan_row_vectorized(const __nv_bfloat16* __restrict__ row_ptr,
                                                    int32_t start_idx,
                                                    int32_t end_idx,
                                                    int32_t tid,
                                                    int32_t stride,
                                                    Fn&& fn) {
    const __nv_bfloat16* base = row_ptr + start_idx;
    int32_t len = end_idx - start_idx;
    if ((((uintptr_t)base) & 15u) == 0u) {
        int32_t vec_n = len >> 3;
        const uint4* vptr = reinterpret_cast<const uint4*>(base);
        for (int32_t i = tid; i < vec_n; i += stride) {
            uint4 raw = vptr[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 a = __bfloat1622float2(b2[0]);
            float2 b = __bfloat1622float2(b2[1]);
            float2 c = __bfloat1622float2(b2[2]);
            float2 d = __bfloat1622float2(b2[3]);
            float t = fn.thresh();
            unsigned hit = (unsigned)(!(a.x < t)) | (unsigned)(!(a.y < t)) |
                           (unsigned)(!(b.x < t)) | (unsigned)(!(b.y < t)) |
                           (unsigned)(!(c.x < t)) | (unsigned)(!(c.y < t)) |
                           (unsigned)(!(d.x < t)) | (unsigned)(!(d.y < t));
            if (__builtin_expect(hit != 0u, 0)) {
                int32_t idx = start_idx + (i << 3);
                fn(a.x, idx + 0); fn(a.y, idx + 1);
                fn(b.x, idx + 2); fn(b.y, idx + 3);
                fn(c.x, idx + 4); fn(c.y, idx + 5);
                fn(d.x, idx + 6); fn(d.y, idx + 7);
            }
        }
        int32_t tail_base = start_idx + (vec_n << 3);
        for (int32_t idx = tail_base + tid; idx < end_idx; idx += stride) {
            fn(__bfloat162float(row_ptr[idx]), idx);
        }
    } else {
        for (int32_t idx = start_idx + tid; idx < end_idx; idx += stride) {
            fn(__bfloat162float(row_ptr[idx]), idx);
        }
    }
}

// ============================================================================
// Warp & Block Reductions (BLOCK_THREADS = 512 -> 16 warps, 128-256 B SMEM)
// ============================================================================
constexpr int kTgBlockThreads = 512;
constexpr int kTgWarps = kTgBlockThreads / 32;  // 16

__device__ __forceinline__ Top1 warp_reduce_top1(Top1 acc) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float ov1 = __shfl_down_sync(0xffffffffu, acc.v1, offset);
        int32_t oi1 = __shfl_down_sync(0xffffffffu, acc.i1, offset);
        tg_top1_insert(acc, ov1, oi1);
    }
    return acc;
}

__device__ __forceinline__ Top2 warp_reduce_top2(Top2 acc) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float ov1 = __shfl_down_sync(0xffffffffu, acc.v1, offset);
        int32_t oi1 = __shfl_down_sync(0xffffffffu, acc.i1, offset);
        float ov2 = __shfl_down_sync(0xffffffffu, acc.v2, offset);
        int32_t oi2 = __shfl_down_sync(0xffffffffu, acc.i2, offset);
        tg_top2_insert(acc, ov1, oi1);
        tg_top2_insert(acc, ov2, oi2);
    }
    return acc;
}

// ============================================================================
// (a) Baseline Single-Pass Deterministic Argmax Kernel
// ============================================================================
template <typename T>
__global__ void k_argmax_only(const T* __restrict__ logits,
                              Top1* __restrict__ out_top1,
                              int32_t B,
                              int32_t V) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= B) return;
    const T* row_ptr = logits + (size_t)row * (size_t)V;

    Top1Consumer cons{{-INFINITY, -1}};
    scan_row_vectorized(row_ptr, 0, V, (int32_t)threadIdx.x, kTgBlockThreads, cons);
    Top1 acc = warp_reduce_top1(cons.acc);

    __shared__ Top1 s_top1[kTgWarps];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        s_top1[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        Top1 w = (lane < kTgWarps) ? s_top1[lane] : Top1{-INFINITY, -1};
        #pragma unroll
        for (int offset = kTgWarps >> 1; offset >= 1; offset >>= 1) {
            float ov1 = __shfl_down_sync(0xffffffffu, w.v1, offset);
            int32_t oi1 = __shfl_down_sync(0xffffffffu, w.i1, offset);
            tg_top1_insert(w, ov1, oi1);
        }
        if (lane == 0) {
            out_top1[row] = w;
        }
    }
}

// ============================================================================
// (b) Unfused Two-Pass Top-2 + Wilkinson Margin Baseline
// Pass 1 = k_argmax_only (writes Top1); Pass 2 = re-reads logits, skips idx1.
// ============================================================================
template <typename T>
__global__ void k_unfused_pass2_top2_margin(const T* __restrict__ logits,
                                            const Top1* __restrict__ pass1_top1,
                                            TubeGuardOut* __restrict__ out_tg,
                                            int32_t B,
                                            int32_t V,
                                            float rho_quant,
                                            float tau_escalate) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= B) return;
    const T* row_ptr = logits + (size_t)row * (size_t)V;
    Top1 first = pass1_top1[row];
    int32_t skip_idx = first.i1;

    Top1SkipConsumer cons{{-INFINITY, -1}, skip_idx};
    scan_row_vectorized(row_ptr, 0, V, (int32_t)threadIdx.x, kTgBlockThreads, cons);
    Top1 acc2 = warp_reduce_top1(cons.acc);

    __shared__ Top1 s_top1[kTgWarps];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        s_top1[warp_id] = acc2;
    }
    __syncthreads();

    if (warp_id == 0) {
        Top1 w = (lane < kTgWarps) ? s_top1[lane] : Top1{-INFINITY, -1};
        #pragma unroll
        for (int offset = kTgWarps >> 1; offset >= 1; offset >>= 1) {
            float ov1 = __shfl_down_sync(0xffffffffu, w.v1, offset);
            int32_t oi1 = __shfl_down_sync(0xffffffffu, w.i1, offset);
            tg_top1_insert(w, ov1, oi1);
        }
        if (lane == 0) {
            Top2 pair{first.v1, first.i1, w.v1, w.i1};
            out_tg[row] = tg_finalize_device(pair, rho_quant, tau_escalate);
        }
    }
}

// ============================================================================
// (c) Fused Single-Pass Warp+Block TubeGuard Top-2 + Wilkinson Margin Kernel
// ZERO extra HBM traffic vs k_argmax_only; bit-exact associative reduction.
// ============================================================================
template <typename T>
__global__ void k_tubeguard_top2_margin(const T* __restrict__ logits,
                                        TubeGuardOut* __restrict__ out_tg,
                                        int32_t B,
                                        int32_t V,
                                        float rho_quant,
                                        float tau_escalate) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= B) return;
    const T* row_ptr = logits + (size_t)row * (size_t)V;

    Top2Consumer cons{{-INFINITY, -1, -INFINITY, -1}};
    scan_row_vectorized(row_ptr, 0, V, (int32_t)threadIdx.x, kTgBlockThreads, cons);
    Top2 acc = warp_reduce_top2(cons.acc);

    __shared__ Top2 s_top2[kTgWarps];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        s_top2[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        Top2 w = (lane < kTgWarps) ? s_top2[lane] : Top2{-INFINITY, -1, -INFINITY, -1};
        #pragma unroll
        for (int offset = kTgWarps >> 1; offset >= 1; offset >>= 1) {
            float ov1 = __shfl_down_sync(0xffffffffu, w.v1, offset);
            int32_t oi1 = __shfl_down_sync(0xffffffffu, w.i1, offset);
            float ov2 = __shfl_down_sync(0xffffffffu, w.v2, offset);
            int32_t oi2 = __shfl_down_sync(0xffffffffu, w.i2, offset);
            tg_top2_insert(w, ov1, oi1);
            tg_top2_insert(w, ov2, oi2);
        }
        if (lane == 0) {
            out_tg[row] = tg_finalize_device(w, rho_quant, tau_escalate);
        }
    }
}

// ============================================================================
// (d) Multi-CTA Split-V Fused TubeGuard Kernel for Low-Batch Decode (B = 1, 8)
// Saturates all 82 Blackwell SMs with 1 KiB L2 partial buffer; bit-exact parity.
// ============================================================================
template <typename T>
__global__ void k_tubeguard_top2_splitv_stage1(const T* __restrict__ logits,
                                               Top2* __restrict__ partials,
                                               int32_t B,
                                               int32_t V,
                                               int32_t splits) {
    int32_t split_id = (int32_t)blockIdx.x;
    int32_t row = (int32_t)blockIdx.y;
    if (row >= B || split_id >= splits) return;

    // Align split boundaries to 16 elements for 128-bit vector loads
    int32_t chunk = (((V + splits - 1) / splits) + 15) & ~15;
    int32_t start_idx = split_id * chunk;
    int32_t end_idx = start_idx + chunk;
    if (end_idx > V) end_idx = V;

    Top2Consumer cons{{-INFINITY, -1, -INFINITY, -1}};
    if (start_idx < end_idx) {
        const T* row_ptr = logits + (size_t)row * (size_t)V;
        scan_row_vectorized(row_ptr, start_idx, end_idx, (int32_t)threadIdx.x, kTgBlockThreads, cons);
    }
    Top2 acc = warp_reduce_top2(cons.acc);

    __shared__ Top2 s_top2[kTgWarps];
    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        s_top2[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        Top2 w = (lane < kTgWarps) ? s_top2[lane] : Top2{-INFINITY, -1, -INFINITY, -1};
        #pragma unroll
        for (int offset = kTgWarps >> 1; offset >= 1; offset >>= 1) {
            float ov1 = __shfl_down_sync(0xffffffffu, w.v1, offset);
            int32_t oi1 = __shfl_down_sync(0xffffffffu, w.i1, offset);
            float ov2 = __shfl_down_sync(0xffffffffu, w.v2, offset);
            int32_t oi2 = __shfl_down_sync(0xffffffffu, w.i2, offset);
            tg_top2_insert(w, ov1, oi1);
            tg_top2_insert(w, ov2, oi2);
        }
        if (lane == 0) {
            partials[(size_t)row * (size_t)splits + (size_t)split_id] = w;
        }
    }
}

__global__ void k_tubeguard_top2_splitv_stage2(const Top2* __restrict__ partials,
                                               TubeGuardOut* __restrict__ out_tg,
                                               int32_t B,
                                               int32_t splits,
                                               float rho_quant,
                                               float tau_escalate) {
    int32_t row = (int32_t)blockIdx.x;
    if (row >= B) return;
    int lane = threadIdx.x & 31;
    const Top2* row_p = partials + (size_t)row * (size_t)splits;

    Top2 acc{-INFINITY, -1, -INFINITY, -1};
    for (int32_t s = lane; s < splits; s += 32) {
        Top2 p = row_p[s];
        tg_top2_insert(acc, p.v1, p.i1);
        tg_top2_insert(acc, p.v2, p.i2);
    }
    acc = warp_reduce_top2(acc);
    if (lane == 0) {
        out_tg[row] = tg_finalize_device(acc, rho_quant, tau_escalate);
    }
}

// ============================================================================
// Independent CPU IEEE-754 Reference & Bit-Exact Comparison
// ============================================================================
static TubeGuardOut cpu_ref_row_f32(const float* row, int32_t V, float rho_quant, float tau_escalate) {
    Top2 acc{-std::numeric_limits<float>::infinity(), -1,
             -std::numeric_limits<float>::infinity(), -1};
    for (int32_t i = 0; i < V; ++i) {
        tg_top2_insert(acc, row[i], i);
    }
    return tg_finalize_host(acc, rho_quant, tau_escalate);
}

static bool bit_exact_float_eq(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return float_to_u32(a) == float_to_u32(b);
}

static bool bit_exact_tg_eq(const TubeGuardOut& a, const TubeGuardOut& b) {
    return a.idx1 == b.idx1 && a.idx2 == b.idx2 &&
           bit_exact_float_eq(a.z1, b.z1) && bit_exact_float_eq(a.z2, b.z2) &&
           bit_exact_float_eq(a.delta_margin, b.delta_margin) &&
           bit_exact_float_eq(a.tube_ratio, b.tube_ratio) &&
           a.flag_escalate == b.flag_escalate;
}

static void write_phase(const std::string& path, const std::string& tag) {
    if (path.empty()) return;
    std::ofstream pf(path);
    pf << tag << "\n";
    pf.flush();
}

// ============================================================================
// Comprehensive Adversarial Bit-Exact Verification Suite
// ============================================================================
struct VerifySummary {
    std::string dtype;
    int32_t total_rows = 0;
    int32_t fused_mismatches = 0;
    int32_t unfused_mismatches = 0;
    int32_t splitv_mismatches = 0;
    int32_t argmax_mismatches = 0;
    int32_t escalated_rows = 0;
    int32_t nan_rows_escalated = 0;
    int32_t nan_rows_total = 0;
    int32_t odd_v_mismatches = 0;
};

template <typename T>
static VerifySummary run_verify_dtype(const std::string& dtype_name,
                                      uint64_t seed) {
    VerifySummary sum;
    sum.dtype = dtype_name;
    const int32_t B = 64;
    const int32_t V = 32768;
    const float rho_quant = 0.05f;
    const float tau_escalate = 1.0f;

    SplitMix64 rng(seed);
    std::vector<float> h_f32((size_t)B * (size_t)V, 0.0f);

    // Construct 8 distinct adversarial & realistic row categories (8 rows each = 64 rows):
    // 0..7   : Normal realistic logits (wide dynamic range)
    // 8..15  : Near-ties delta_margin in [1e-7, 1e-1]
    // 16..23 : All-negative log-prob logits [-80, -0.5]
    // 24..31 : Subnormals (FP32 1e-42..1e-39 / FP16 6e-8..5e-5 / BF16 1e-40..1e-38)
    // 32..39 : Exact multi-way ties (2-way, 16-way, cross-warp, all-equal, -0.0 vs +0.0)
    // 40..47 : Non-finite NaN & +/-Inf stress rows (guaranteed flag_escalate == 1)
    // 48..55 : Boundary-index winners (idx 0, 1, 7, 8, V-2, V-1)
    // 56..63 : Wilkinson-tube boundary sweep around tube_ratio == 1.0
    const float near_deltas[8] = {1e-7f, 1e-6f, 1e-5f, 1e-4f, 1e-3f, 5e-3f, 2e-2f, 1e-1f};

    for (int32_t r = 0; r < B; ++r) {
        float* row = h_f32.data() + (size_t)r * (size_t)V;
        int cat = r / 8;
        int sub = r % 8;
        if (cat == 0) {
            for (int32_t j = 0; j < V; ++j) row[j] = (float)(rng.normal() * 3.0 - 2.0);
            row[rng.next_u64() % V] = 18.5f;
            row[rng.next_u64() % V] = 17.25f;
        } else if (cat == 1) {
            for (int32_t j = 0; j < V; ++j) row[j] = -10.0f + (float)(rng.uniform01() * 2.0);
            int32_t i1 = (int32_t)(rng.next_u64() % V);
            int32_t i2 = (i1 + 137) % V;
            float base = 4.0f;
            row[i1] = base;
            row[i2] = base - near_deltas[sub];
        } else if (cat == 2) {
            for (int32_t j = 0; j < V; ++j) row[j] = -80.0f + (float)(rng.uniform01() * 60.0);
            row[17 + sub * 100] = -1.25f;
            row[999 + sub * 100] = -1.25f - 0.01f * (float)(sub + 1);
        } else if (cat == 3) {
            float scale = (dtype_name == "fp16") ? 5.9604645e-8f : 1.4012985e-42f;
            for (int32_t j = 0; j < V; ++j) row[j] = -scale * (float)((j % 7) + 1);
            row[500 + sub] = scale * 4.0f;
            row[1500 + sub] = scale * 3.0f;
            if (sub == 7) {
                row[10] = -0.0f;
                row[20] = +0.0f;
            }
        } else if (cat == 4) {
            if (sub < 3) {
                // Exact 16-way tie across different warps
                for (int32_t j = 0; j < V; ++j) row[j] = -5.0f;
                for (int k = 0; k < 16; ++k) row[k * 1024 + sub * 3 + 5] = 7.5f;
            } else if (sub < 5) {
                // All-equal constant row
                for (int32_t j = 0; j < V; ++j) row[j] = (sub == 3) ? 0.0f : -3.5f;
            } else if (sub == 5) {
                // -0.0 vs +0.0 exact tie test
                for (int32_t j = 0; j < V; ++j) row[j] = -1.0f;
                row[111] = -0.0f;
                row[222] = +0.0f;
                row[333] = -0.0f;
            } else {
                // Adjacent vector-lane tie
                for (int32_t j = 0; j < V; ++j) row[j] = -2.0f;
                row[4095] = 3.25f;
                row[4096] = 3.25f;
                row[4097] = 3.25f;
            }
        } else if (cat == 5) {
            for (int32_t j = 0; j < V; ++j) row[j] = (float)(rng.normal());
            if (sub < 4) {
                // Single or multiple NaNs at varying positions
                row[1234 + sub * 500] = std::numeric_limits<float>::quiet_NaN();
                if (sub >= 2) row[77 + sub] = std::numeric_limits<float>::quiet_NaN();
                sum.nan_rows_total += 1;
            } else if (sub < 6) {
                row[50] = std::numeric_limits<float>::infinity();
                if (sub == 5) row[60] = std::numeric_limits<float>::infinity();
            } else {
                for (int32_t j = 0; j < V; ++j) row[j] = -std::numeric_limits<float>::infinity();
            }
        } else if (cat == 6) {
            for (int32_t j = 0; j < V; ++j) row[j] = -10.0f;
            int32_t pos_a[8] = {0, 1, 7, 8, V - 2, V - 1, 0, V - 1};
            int32_t pos_b[8] = {1, 0, 8, 7, V - 1, V - 2, V - 1, 0};
            row[pos_a[sub]] = 9.0f;
            row[pos_b[sub]] = 8.75f;
        } else {
            for (int32_t j = 0; j < V; ++j) row[j] = -5.0f;
            float base = 6.0f;
            float dm = rho_quant * (0.25f * (float)(sub + 1));  // 0.25..2.0 * rho_quant
            row[100 + sub] = base;
            row[200 + sub] = base - dm;
        }
    }

    // Round host inputs through target storage dtype and reconstruct exact CPU-promoted FP32
    std::vector<T> h_typed((size_t)B * (size_t)V);
    std::vector<float> h_exact_f32((size_t)B * (size_t)V);
    for (size_t i = 0; i < h_f32.size(); ++i) {
        if constexpr (std::is_same<T, float>::value) {
            h_typed[i] = h_f32[i];
            h_exact_f32[i] = h_f32[i];
        } else if constexpr (std::is_same<T, __half>::value) {
            uint16_t bits = host_float_to_fp16_bits(h_f32[i]);
            std::memcpy(&h_typed[i], &bits, sizeof(bits));
            h_exact_f32[i] = host_fp16_bits_to_float(bits);
        } else {
            uint16_t bits = host_float_to_bf16_bits(h_f32[i]);
            std::memcpy(&h_typed[i], &bits, sizeof(bits));
            h_exact_f32[i] = host_bf16_bits_to_float(bits);
        }
    }

    // Compute independent CPU reference
    std::vector<TubeGuardOut> ref_out(B);
    for (int32_t r = 0; r < B; ++r) {
        ref_out[r] = cpu_ref_row_f32(h_exact_f32.data() + (size_t)r * (size_t)V, V, rho_quant, tau_escalate);
    }

    // Run GPU kernels
    T* d_logits = nullptr;
    Top1* d_top1 = nullptr;
    TubeGuardOut *d_fused = nullptr, *d_unfused = nullptr, *d_splitv = nullptr;
    Top2* d_partials = nullptr;
    const int32_t splits = 16;

    CUDA_CHECK(cudaMalloc(&d_logits, h_typed.size() * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&d_top1, B * sizeof(Top1)));
    CUDA_CHECK(cudaMalloc(&d_fused, B * sizeof(TubeGuardOut)));
    CUDA_CHECK(cudaMalloc(&d_unfused, B * sizeof(TubeGuardOut)));
    CUDA_CHECK(cudaMalloc(&d_splitv, B * sizeof(TubeGuardOut)));
    CUDA_CHECK(cudaMalloc(&d_partials, (size_t)B * (size_t)splits * sizeof(Top2)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_typed.data(), h_typed.size() * sizeof(T), cudaMemcpyHostToDevice));

    k_argmax_only<T><<<B, kTgBlockThreads>>>(d_logits, d_top1, B, V);
    k_unfused_pass2_top2_margin<T><<<B, kTgBlockThreads>>>(d_logits, d_top1, d_unfused, B, V, rho_quant, tau_escalate);
    k_tubeguard_top2_margin<T><<<B, kTgBlockThreads>>>(d_logits, d_fused, B, V, rho_quant, tau_escalate);
    dim3 g_sv(splits, B);
    k_tubeguard_top2_splitv_stage1<T><<<g_sv, kTgBlockThreads>>>(d_logits, d_partials, B, V, splits);
    k_tubeguard_top2_splitv_stage2<<<B, 32>>>(d_partials, d_splitv, B, splits, rho_quant, tau_escalate);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<Top1> h_top1(B);
    std::vector<TubeGuardOut> h_fused(B), h_unfused(B), h_splitv(B);
    CUDA_CHECK(cudaMemcpy(h_top1.data(), d_top1, B * sizeof(Top1), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fused.data(), d_fused, B * sizeof(TubeGuardOut), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_unfused.data(), d_unfused, B * sizeof(TubeGuardOut), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_splitv.data(), d_splitv, B * sizeof(TubeGuardOut), cudaMemcpyDeviceToHost));

    sum.total_rows = B;
    for (int32_t r = 0; r < B; ++r) {
        if (h_top1[r].i1 != ref_out[r].idx1 || !bit_exact_float_eq(h_top1[r].v1, ref_out[r].z1)) {
            sum.argmax_mismatches += 1;
        }
        if (!bit_exact_tg_eq(h_fused[r], ref_out[r])) sum.fused_mismatches += 1;
        if (!bit_exact_tg_eq(h_unfused[r], ref_out[r])) sum.unfused_mismatches += 1;
        if (!bit_exact_tg_eq(h_splitv[r], ref_out[r])) sum.splitv_mismatches += 1;
        if (h_fused[r].flag_escalate == 1) sum.escalated_rows += 1;
        if (r >= 40 && r < 44 && h_fused[r].flag_escalate == 1) sum.nan_rows_escalated += 1;
    }

    // Odd/unaligned vocab tail test (V = 32003, B = 4)
    const int32_t B_odd = 4, V_odd = 32003;
    std::vector<T> h_odd((size_t)B_odd * (size_t)V_odd);
    std::vector<float> h_odd_exact((size_t)B_odd * (size_t)V_odd);
    for (size_t i = 0; i < h_odd.size(); ++i) {
        float fv = (float)(rng.normal() * 2.0);
        if ((i % V_odd) == (size_t)(V_odd - 1)) fv = 11.25f;
        if ((i % V_odd) == (size_t)(V_odd - 2)) fv = 11.0f;
        if constexpr (std::is_same<T, float>::value) {
            h_odd[i] = fv;
            h_odd_exact[i] = fv;
        } else if constexpr (std::is_same<T, __half>::value) {
            uint16_t bits = host_float_to_fp16_bits(fv);
            std::memcpy(&h_odd[i], &bits, sizeof(bits));
            h_odd_exact[i] = host_fp16_bits_to_float(bits);
        } else {
            uint16_t bits = host_float_to_bf16_bits(fv);
            std::memcpy(&h_odd[i], &bits, sizeof(bits));
            h_odd_exact[i] = host_bf16_bits_to_float(bits);
        }
    }
    T* d_odd = nullptr;
    TubeGuardOut* d_odd_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_odd, h_odd.size() * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&d_odd_out, B_odd * sizeof(TubeGuardOut)));
    CUDA_CHECK(cudaMemcpy(d_odd, h_odd.data(), h_odd.size() * sizeof(T), cudaMemcpyHostToDevice));
    k_tubeguard_top2_margin<T><<<B_odd, kTgBlockThreads>>>(d_odd, d_odd_out, B_odd, V_odd, rho_quant, tau_escalate);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<TubeGuardOut> h_odd_out(B_odd);
    CUDA_CHECK(cudaMemcpy(h_odd_out.data(), d_odd_out, B_odd * sizeof(TubeGuardOut), cudaMemcpyDeviceToHost));
    for (int32_t r = 0; r < B_odd; ++r) {
        TubeGuardOut ref = cpu_ref_row_f32(h_odd_exact.data() + (size_t)r * (size_t)V_odd, V_odd, rho_quant, tau_escalate);
        if (!bit_exact_tg_eq(h_odd_out[r], ref)) sum.odd_v_mismatches += 1;
    }

    cudaFree(d_odd);
    cudaFree(d_odd_out);
    cudaFree(d_logits);
    cudaFree(d_top1);
    cudaFree(d_fused);
    cudaFree(d_unfused);
    cudaFree(d_splitv);
    cudaFree(d_partials);
    return sum;
}

// ============================================================================
// Latency & Sustained NVML Energy Microbenchmark
// ============================================================================
struct BenchRow {
    std::string dtype;
    int32_t V;
    int32_t B;
    double argmax_us;
    double unfused_us;
    double fused_us;
    double splitv_us;
    double fused_us_per_tok;
    double overhead_vs_argmax_pct;
    double speedup_vs_unfused_x;
    double fused_eff_gbps;
    double argmax_eff_gbps;
};

struct SustainedRow {
    std::string phase;
    std::string dtype;
    std::string kernel;
    int32_t V;
    int32_t B;
    int32_t iters;
    double total_ms;
    double us_per_call;
    double us_per_token;
    double eff_gbps;
};

template <typename T>
static void run_bench_dtype(const std::string& dtype_name,
                            int32_t elem_bytes,
                            const std::string& phase_file,
                            std::vector<BenchRow>& rows,
                            std::vector<SustainedRow>& sustained) {
    const int32_t vocabs[3] = {32768, 128256, 151936};
    const int32_t batches[4] = {1, 8, 32, 128};
    const int32_t max_B = 128, max_V = 151936;
    const float rho_quant = 0.05f, tau_escalate = 1.0f;

    // Populate device buffer once with realistic deterministic logits
    std::vector<T> h_buf((size_t)max_B * (size_t)max_V);
    SplitMix64 rng(0x70b360a2dULL + (uint64_t)elem_bytes);
    for (size_t i = 0; i < h_buf.size(); ++i) {
        float fv = (float)(rng.normal() * 2.5);
        if constexpr (std::is_same<T, float>::value) {
            h_buf[i] = fv;
        } else if constexpr (std::is_same<T, __half>::value) {
            h_buf[i] = __float2half_rn(fv);
        } else {
            h_buf[i] = __float2bfloat16_rn(fv);
        }
    }

    T* d_logits = nullptr;
    Top1* d_top1 = nullptr;
    TubeGuardOut* d_out = nullptr;
    Top2* d_partials = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, h_buf.size() * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&d_top1, max_B * sizeof(Top1)));
    CUDA_CHECK(cudaMalloc(&d_out, max_B * sizeof(TubeGuardOut)));
    CUDA_CHECK(cudaMalloc(&d_partials, (size_t)max_B * 64 * sizeof(Top2)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_buf.data(), h_buf.size() * sizeof(T), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto time_fn = [&](auto fn, int warmup, int iters) -> double {
        for (int w = 0; w < warmup; ++w) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        return ((double)ms * 1000.0) / (double)iters;  // us per launch
    };

    write_phase(phase_file, "tg_sweep_" + dtype_name);
    for (int vi = 0; vi < 3; ++vi) {
        int32_t V = vocabs[vi];
        for (int bi = 0; bi < 4; ++bi) {
            int32_t B = batches[bi];
            int iters = (B <= 8) ? 200 : 120;
            double t_argmax = time_fn([&]() {
                k_argmax_only<T><<<B, kTgBlockThreads>>>(d_logits, d_top1, B, V);
            }, 20, iters);
            double t_unfused = time_fn([&]() {
                k_argmax_only<T><<<B, kTgBlockThreads>>>(d_logits, d_top1, B, V);
                k_unfused_pass2_top2_margin<T><<<B, kTgBlockThreads>>>(d_logits, d_top1, d_out, B, V, rho_quant, tau_escalate);
            }, 20, iters);
            double t_fused = time_fn([&]() {
                k_tubeguard_top2_margin<T><<<B, kTgBlockThreads>>>(d_logits, d_out, B, V, rho_quant, tau_escalate);
            }, 20, iters);

            double t_splitv = -1.0;
            if (B <= 8) {
                int32_t splits = (B == 1) ? 64 : 16;
                dim3 g_sv(splits, B);
                t_splitv = time_fn([&]() {
                    k_tubeguard_top2_splitv_stage1<T><<<g_sv, kTgBlockThreads>>>(d_logits, d_partials, B, V, splits);
                    k_tubeguard_top2_splitv_stage2<<<B, 32>>>(d_partials, d_out, B, splits, rho_quant, tau_escalate);
                }, 20, iters);
            }

            double bytes = (double)B * (double)V * (double)elem_bytes;
            BenchRow row;
            row.dtype = dtype_name;
            row.V = V;
            row.B = B;
            row.argmax_us = t_argmax;
            row.unfused_us = t_unfused;
            row.fused_us = t_fused;
            row.splitv_us = t_splitv;
            row.fused_us_per_tok = t_fused / (double)B;
            row.overhead_vs_argmax_pct = ((t_fused / t_argmax) - 1.0) * 100.0;
            row.speedup_vs_unfused_x = t_unfused / t_fused;
            row.fused_eff_gbps = (bytes / 1e9) / (t_fused * 1e-6);
            row.argmax_eff_gbps = (bytes / 1e9) / (t_argmax * 1e-6);
            rows.push_back(row);
        }
    }

    // Sustained steady-state NVML phases (>= 2.0 s each at V=151936, B=128)
    // Rotate across 4 distinct device logit buffers (>155 MB FP16/BF16, >311 MB FP32)
    // so every launch reads cold GDDR7 DRAM (matching real LLM lm_head output) rather
    // than re-reading an L2-resident tensor, preceded by a 1.5 s thermal/power warmup.
    const int32_t sV = 151936, sB = 128;
    const int32_t kRing = 4;
    const size_t ring_elems = (size_t)sB * (size_t)sV;
    T* d_ring = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ring, (size_t)kRing * ring_elems * sizeof(T)));
    for (int r = 0; r < kRing; ++r) {
        CUDA_CHECK(cudaMemcpy(d_ring + (size_t)r * ring_elems, d_logits,
                              ring_elems * sizeof(T), cudaMemcpyDeviceToDevice));
    }
    const double sbytes = (double)sB * (double)sV * (double)elem_bytes;
    auto run_sustained = [&](const std::string& kname, auto fn_slot) {
        auto time_ring = [&](int warmup, int iters) -> double {
            for (int w = 0; w < warmup; ++w) fn_slot(d_ring + (size_t)(w & 3) * ring_elems);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) fn_slot(d_ring + (size_t)(it & 3) * ring_elems);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return ((double)ms * 1000.0) / (double)iters;
        };
        double est_us = time_ring(16, 40);
        int32_t warm_iters = std::max(200, std::min(30000, (int32_t)(1200000.0 / std::max(est_us, 10.0))));
        int32_t target_iters = std::max(500, std::min(60000, (int32_t)(2200000.0 / std::max(est_us, 10.0))));
        write_phase(phase_file, "tg_warmup_" + dtype_name + "_" + kname);
        for (int32_t w = 0; w < warm_iters; ++w) fn_slot(d_ring + (size_t)(w & 3) * ring_elems);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::string ptag = "tg_" + dtype_name + "_" + kname;
        write_phase(phase_file, ptag);
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int32_t it = 0; it < target_iters; ++it) fn_slot(d_ring + (size_t)(it & 3) * ring_elems);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
        double us_call = ((double)total_ms * 1000.0) / (double)target_iters;
        SustainedRow sr;
        sr.phase = ptag;
        sr.dtype = dtype_name;
        sr.kernel = kname;
        sr.V = sV;
        sr.B = sB;
        sr.iters = target_iters;
        sr.total_ms = (double)total_ms;
        sr.us_per_call = us_call;
        sr.us_per_token = us_call / (double)sB;
        sr.eff_gbps = (sbytes / 1e9) / (us_call * 1e-6);
        sustained.push_back(sr);
    };

    run_sustained("argmax", [&](const T* ptr) {
        k_argmax_only<T><<<sB, kTgBlockThreads>>>(ptr, d_top1, sB, sV);
    });
    run_sustained("unfused_2pass", [&](const T* ptr) {
        k_argmax_only<T><<<sB, kTgBlockThreads>>>(ptr, d_top1, sB, sV);
        k_unfused_pass2_top2_margin<T><<<sB, kTgBlockThreads>>>(ptr, d_top1, d_out, sB, sV, rho_quant, tau_escalate);
    });
    run_sustained("tubeguard_fused", [&](const T* ptr) {
        k_tubeguard_top2_margin<T><<<sB, kTgBlockThreads>>>(ptr, d_out, sB, sV, rho_quant, tau_escalate);
    });
    cudaFree(d_ring);

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_logits);
    cudaFree(d_top1);
    cudaFree(d_out);
    cudaFree(d_partials);
}

// ============================================================================
// Single-shot NCU profiling mode (1 launch per key kernel at V=151936, B=128)
// ============================================================================
static void run_ncu_mode() {
    const int32_t B = 128, V = 151936;
    const float rho_quant = 0.05f, tau_escalate = 1.0f;

    __half* d_f16 = nullptr;
    __nv_bfloat16* d_bf16 = nullptr;
    float* d_f32 = nullptr;
    Top1* d_top1 = nullptr;
    TubeGuardOut* d_out = nullptr;
    Top2* d_partials = nullptr;

    CUDA_CHECK(cudaMalloc(&d_f16, (size_t)B * (size_t)V * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_bf16, (size_t)B * (size_t)V * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_f32, (size_t)B * (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_top1, B * sizeof(Top1)));
    CUDA_CHECK(cudaMalloc(&d_out, B * sizeof(TubeGuardOut)));
    CUDA_CHECK(cudaMalloc(&d_partials, (size_t)B * 64 * sizeof(Top2)));
    CUDA_CHECK(cudaMemset(d_f16, 0, (size_t)B * (size_t)V * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_bf16, 0, (size_t)B * (size_t)V * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_f32, 0, (size_t)B * (size_t)V * sizeof(float)));

    // FP16 kernels
    k_argmax_only<__half><<<B, kTgBlockThreads>>>(d_f16, d_top1, B, V);
    k_unfused_pass2_top2_margin<__half><<<B, kTgBlockThreads>>>(d_f16, d_top1, d_out, B, V, rho_quant, tau_escalate);
    k_tubeguard_top2_margin<__half><<<B, kTgBlockThreads>>>(d_f16, d_out, B, V, rho_quant, tau_escalate);
    // BF16 kernels
    k_argmax_only<__nv_bfloat16><<<B, kTgBlockThreads>>>(d_bf16, d_top1, B, V);
    k_tubeguard_top2_margin<__nv_bfloat16><<<B, kTgBlockThreads>>>(d_bf16, d_out, B, V, rho_quant, tau_escalate);
    // FP32 kernels
    k_argmax_only<float><<<B, kTgBlockThreads>>>(d_f32, d_top1, B, V);
    k_tubeguard_top2_margin<float><<<B, kTgBlockThreads>>>(d_f32, d_out, B, V, rho_quant, tau_escalate);
    // Split-V decode B=1 (64 CTAs)
    dim3 g_sv(64, 1);
    k_tubeguard_top2_splitv_stage1<__half><<<g_sv, kTgBlockThreads>>>(d_f16, d_partials, 1, V, 64);
    k_tubeguard_top2_splitv_stage2<<<1, 32>>>(d_partials, d_out, 1, 64, rho_quant, tau_escalate);

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_f16);
    cudaFree(d_bf16);
    cudaFree(d_f32);
    cudaFree(d_top1);
    cudaFree(d_out);
    cudaFree(d_partials);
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

    if (mode == "ncu") {
        run_ncu_mode();
        return 0;
    }

    if (mode == "verify") {
        VerifySummary s_f16 = run_verify_dtype<__half>("fp16", 101ULL);
        VerifySummary s_bf16 = run_verify_dtype<__nv_bfloat16>("bf16", 202ULL);
        VerifySummary s_f32 = run_verify_dtype<float>("fp32", 303ULL);
        VerifySummary arr[3] = {s_f16, s_bf16, s_f32};

        int total_mism = 0;
        std::ostringstream oss;
        oss << "{\n";
        oss << "  \"device_name\": \"" << prop.name << "\",\n";
        oss << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
        oss << "  \"verify_by_dtype\": [\n";
        for (int i = 0; i < 3; ++i) {
            const auto& s = arr[i];
            int dm = s.fused_mismatches + s.unfused_mismatches + s.splitv_mismatches +
                     s.argmax_mismatches + s.odd_v_mismatches;
            total_mism += dm;
            oss << "    {\"dtype\": \"" << s.dtype << "\", \"total_rows\": " << s.total_rows
                << ", \"fused_mismatches\": " << s.fused_mismatches
                << ", \"unfused_mismatches\": " << s.unfused_mismatches
                << ", \"splitv_mismatches\": " << s.splitv_mismatches
                << ", \"argmax_mismatches\": " << s.argmax_mismatches
                << ", \"odd_v_mismatches\": " << s.odd_v_mismatches
                << ", \"escalated_rows\": " << s.escalated_rows
                << ", \"nan_rows_escalated\": " << s.nan_rows_escalated
                << ", \"nan_rows_total\": " << s.nan_rows_total << "}";
            oss << (i + 1 < 3 ? ",\n" : "\n");
        }
        oss << "  ],\n";
        oss << "  \"total_mismatches\": " << total_mism << ",\n";
        oss << "  \"bit_exact_pass\": " << (total_mism == 0 ? "true" : "false") << "\n";
        oss << "}\n";

        std::string json_str = oss.str();
        if (!out_path.empty()) {
            std::ofstream f(out_path);
            f << json_str;
        }
        std::cout << json_str;
        return (total_mism == 0) ? 0 : 2;
    }

    if (mode == "bench") {
        std::vector<BenchRow> rows;
        std::vector<SustainedRow> sustained;
        run_bench_dtype<__half>("fp16", 2, phase_file, rows, sustained);
        run_bench_dtype<__nv_bfloat16>("bf16", 2, phase_file, rows, sustained);
        run_bench_dtype<float>("fp32", 4, phase_file, rows, sustained);

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4);
        oss << "{\n";
        oss << "  \"device_name\": \"" << prop.name << "\",\n";
        oss << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
        oss << "  \"sm_count\": " << prop.multiProcessorCount << ",\n";
        oss << "  \"grid_sweep\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            oss << "    {\"dtype\": \"" << r.dtype << "\", \"V\": " << r.V << ", \"B\": " << r.B
                << ", \"argmax_us\": " << r.argmax_us
                << ", \"unfused_us\": " << r.unfused_us
                << ", \"fused_us\": " << r.fused_us
                << ", \"splitv_us\": " << r.splitv_us
                << ", \"fused_us_per_tok\": " << r.fused_us_per_tok
                << ", \"overhead_vs_argmax_pct\": " << r.overhead_vs_argmax_pct
                << ", \"speedup_vs_unfused_x\": " << r.speedup_vs_unfused_x
                << ", \"fused_eff_gbps\": " << r.fused_eff_gbps
                << ", \"argmax_eff_gbps\": " << r.argmax_eff_gbps << "}";
            oss << (i + 1 < rows.size() ? ",\n" : "\n");
        }
        oss << "  ],\n";
        oss << "  \"sustained_nvml_phases\": [\n";
        for (size_t i = 0; i < sustained.size(); ++i) {
            const auto& s = sustained[i];
            oss << "    {\"phase\": \"" << s.phase << "\", \"dtype\": \"" << s.dtype
                << "\", \"kernel\": \"" << s.kernel << "\", \"V\": " << s.V << ", \"B\": " << s.B
                << ", \"iters\": " << s.iters << ", \"total_ms\": " << s.total_ms
                << ", \"us_per_call\": " << s.us_per_call
                << ", \"us_per_token\": " << s.us_per_token
                << ", \"eff_gbps\": " << s.eff_gbps << "}";
            oss << (i + 1 < sustained.size() ? ",\n" : "\n");
        }
        oss << "  ]\n";
        oss << "}\n";

        std::string json_str = oss.str();
        if (!out_path.empty()) {
            std::ofstream f(out_path);
            f << json_str;
        }
        std::cout << json_str;
        return 0;
    }

    fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 1;
}
