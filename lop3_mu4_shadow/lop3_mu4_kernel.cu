#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

struct PhasePlanes {
    uint32_t pulses, a, b, observed, expected;
};

struct Quad4 {
    int32_t n0, n1, n2, n3, i, q, total, power, missing, unexpected;
};

struct ByteQuad {
    uint8_t n0, n1, n2, n3, power;
};

__device__ __constant__ unsigned short squares[33] = {
    0, 1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225,
    256, 289, 324, 361, 400, 441, 484, 529, 576, 625, 676, 729, 784, 841,
    900, 961, 1024
};

template <unsigned Lut>
__device__ __forceinline__ uint32_t lop3(uint32_t mask, uint32_t a, uint32_t b) {
    uint32_t result;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(result) : "r"(mask), "r"(a), "r"(b), "n"(Lut));
    return result;
}

__device__ __forceinline__ int4 phase_bins(uint32_t mask, const PhasePlanes& w) {
    return make_int4(__popc(lop3<0x10>(mask, w.a, w.b)),
                     __popc(lop3<0x20>(mask, w.a, w.b)),
                     __popc(lop3<0x80>(mask, w.a, w.b)),
                     __popc(lop3<0x40>(mask, w.a, w.b)));
}

__device__ __forceinline__ int2 observation_flags(const PhasePlanes& w) {
    return make_int2((w.expected & ~w.observed) != 0,
                     (((w.observed | w.pulses) & ~w.expected) |
                      (w.pulses & ~w.observed)) != 0);
}

__device__ __forceinline__ Quad4 summarize(const PhasePlanes& w, int4 bins) {
    const int i = bins.x - bins.z;
    const int q = bins.y - bins.w;
    const int2 flags = observation_flags(w);
    return {bins.x, bins.y, bins.z, bins.w, i, q,
            bins.x + bins.y + bins.z + bins.w, squares[abs(i)] + squares[abs(q)],
            flags.x, flags.y};
}

extern "C" __global__ void lop3_mu4_planes(
    const PhasePlanes* in, Quad4* out, size_t count
) {
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count; idx += size_t(gridDim.x) * blockDim.x) {
        const PhasePlanes w = in[idx];
        const uint32_t mask = w.pulses & w.observed & w.expected;
        out[idx] = summarize(w, phase_bins(mask, w));
    }
}

// A count-only observer with optional four-bin block totals. Use one thread
// per window, 128 threads per block and one shadow record per block.
template <bool Shadow>
__global__ void observe_planes(const PhasePlanes* in, int4* ordinary,
                               int4* totals, size_t count) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int4 bins = make_int4(0, 0, 0, 0);
    if (idx < count) {
        const PhasePlanes w = in[idx];
        const uint32_t mask = w.pulses & w.observed & w.expected;
        const int2 flags = observation_flags(w);
        ordinary[idx] = make_int4(__popc(mask), flags.x, flags.y, 0);
        if constexpr (Shadow) bins = phase_bins(mask, w);
    }
    if constexpr (Shadow) {
        __shared__ int4 warp_totals[4];
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        bins = make_int4(__reduce_add_sync(0xffffffffu, bins.x),
                         __reduce_add_sync(0xffffffffu, bins.y),
                         __reduce_add_sync(0xffffffffu, bins.z),
                         __reduce_add_sync(0xffffffffu, bins.w));
        if (lane == 0) warp_totals[warp] = bins;
        __syncthreads();
        if (threadIdx.x == 0) {
            int4 total = warp_totals[0];
            for (int w = 1; w < 4; ++w) {
                total.x += warp_totals[w].x;
                total.y += warp_totals[w].y;
                total.z += warp_totals[w].z;
                total.w += warp_totals[w].w;
            }
            totals[blockIdx.x] = total;
        }
    }
}

// Complete eight-tick windows only, low bit first and phase zero at bit zero.
// table[256] is initialized before use from the independent CPU byte reference.
extern "C" __global__ void lop3_mu4_bytes(
    const uint8_t* in, const ByteQuad* table, Quad4* out, size_t count
) {
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < count; idx += size_t(gridDim.x) * blockDim.x) {
        const ByteQuad r = table[in[idx]];
        out[idx] = {r.n0, r.n1, r.n2, r.n3, int(r.n0) - r.n2, int(r.n1) - r.n3,
                    r.n0 + r.n1 + r.n2 + r.n3, r.power, 0, 0};
    }
}

__device__ __forceinline__ float relu2_value(
    const __nv_bfloat16* up, int row, int k, int K, bool square
) {
    const float x = __bfloat162float(up[size_t(row) * K + k]);
    return square ? (x > 0.0f ? __fmul_rn(x, x) : 0.0f) : x;
}

// Launch count and scatter with the same grid and a 32-aligned block size.
// Block grid must cover K, and all launched warps have a slot in counts.
extern "C" __global__ void relu2_count_warps_bf16(
    const __nv_bfloat16* up, int32_t* counts, int M, int K, bool square
) {
    const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
    bool active = false;
    if (k < K) {
        for (int row = 0; row < M; ++row) {
            active |= (relu2_value(up, row, k, K, square) != 0.0f);
        }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    if ((threadIdx.x & 31) == 0) {
        counts[k / 32] = __popc(mask);
    }
}

// Exclusive scan in original warp order.
extern "C" __global__ void relu2_prefix_warps(
    const int32_t* counts, int32_t* offsets, int32_t* nnz, int warps
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int sum = 0;
        for (int warp = 0; warp < warps; ++warp) {
            offsets[warp] = sum;
            sum += counts[warp];
        }
        *nnz = sum;
    }
}

// active_vals is [K, stride], where stride >= M (BM in the companion layout).
extern "C" __global__ void relu2_scatter_bf16(
    const __nv_bfloat16* up, const int32_t* offsets, int32_t* active_idx,
    float* active_vals, int M, int K, int stride, bool square
) {
    const int k = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int lane = threadIdx.x & 31;
    bool active = false;
    if (k < K) {
        for (int row = 0; row < M; ++row) {
            active |= (relu2_value(up, row, k, K, square) != 0.0f);
        }
    }
    const unsigned mask = __ballot_sync(0xffffffffu, active);
    if (active) {
        const int dst = offsets[k / 32] + __popc(mask & ((1u << lane) - 1u));
        active_idx[dst] = k;
        for (int row = 0; row < M; ++row) {
            active_vals[size_t(dst) * stride + row] = relu2_value(up, row, k, K, square);
        }
    }
}

// One thread per output, ascending original k, skip per-row zero entries.
// Weight layout: W8 [K,N] signed, W4 [K,N/2] zp=8 (N even), FP16 scales
// [ceil(K/128),N]. Finite inputs with finite FP32 intermediates are required.
// The single RNE BF16 store follows the FP32 FMA chain. No inter-warp ordering.
extern "C" __global__ void relu2_down_fixed_bf16(
    const int32_t* active_idx, const float* active_vals, const int32_t* nnz,
    const void* qweight_col, const __half* scales, __nv_bfloat16* out,
    int M, int N, int stride, bool w8
) {
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < size_t(M) * N; idx += size_t(gridDim.x) * blockDim.x) {
        const int row = int(idx / N);
        const int col = int(idx % N);
        float acc = 0.0f;
        for (int c = 0; c < *nnz; ++c) {
            const float x = active_vals[size_t(c) * stride + row];
            if (x == 0.0f) continue;
            const int k = active_idx[c];
            int code;
            if (w8) {
                code = static_cast<const int8_t*>(qweight_col)[size_t(k) * N + col];
            } else {
                const uint8_t pair = static_cast<const uint8_t*>(qweight_col)[size_t(k) * (N / 2) + col / 2];
                code = int((pair >> (4 * (col & 1))) & 15u) - 8;
            }
            const float weight = __fmul_rn(float(code), __half2float(scales[size_t(k / 128) * N + col]));
            acc = __fmaf_rn(weight, x, acc);
        }
        out[idx] = __float2bfloat16_rn(acc);
    }
}
