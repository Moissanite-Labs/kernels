// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace s5 {
using Word = uint16_t;
constexpr Word identity = 0 | (1 << 3) | (2 << 6) | (3 << 9) | (4 << 12);

// The later event acts on the left. Each field holds one image.
__host__ __device__ inline Word compose(unsigned later, unsigned earlier) {
    unsigned out = 0;
    for (int i = 0; i < 5; ++i) {
        unsigned j = (earlier >> (3 * i)) & 7;
        out |= ((later >> (3 * j)) & 7) << (3 * i);
    }
    return out;
}

__device__ inline Word warp_prefix(Word v) {
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        Word prev = __shfl_up_sync(0xffffffff, unsigned(v), d);
        if ((threadIdx.x & 31) >= d) v = compose(v, prev);
    }
    return v;
}

// All threads participate, including lanes past the end of a row.
template<int Threads>
__device__ inline Word block_prefix(Word v) {
    constexpr int warps = Threads / 32;
    __shared__ Word ends[warps];
    int t = threadIdx.x, w = t / 32;
    v = warp_prefix(v);
    if (t % 32 == 31) ends[w] = v;
    __syncthreads();
    if (w == 0) {
        Word prefix = warp_prefix(t < warps ? ends[t] : identity);
        if (t < warps) ends[t] = prefix;
    }
    __syncthreads();
    return w ? compose(v, ends[w - 1]) : v;
}

template<int Threads, int Items>
__device__ inline void scan_items(Word (&x)[Items]) {
    #pragma unroll
    for (int i = 1; i < Items; ++i) x[i] = compose(x[i], x[i - 1]);

    Word total = block_prefix<Threads>(x[Items - 1]);
    if constexpr (Items > 1) {
        // Shift across thread boundaries, including the first lane of each warp.
        __shared__ Word last[Threads / 32];
        int t = threadIdx.x;
        if (t % 32 == 31) last[t / 32] = total;
        Word carry = __shfl_up_sync(0xffffffff, unsigned(total), 1);
        __syncthreads();
        if (t % 32 == 0) carry = t ? last[t / 32 - 1] : identity;
        #pragma unroll
        for (int i = 0; i < Items - 1; ++i) x[i] = compose(x[i], carry);
    }
    x[Items - 1] = total;
}

template<int Threads, int Items>
__global__ void fused(const Word* in, Word* out, int length) {
    int pos = threadIdx.x * Items;
    size_t base = size_t(blockIdx.x) * length + pos;
    Word x[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i)
        x[i] = pos + i < length ? in[base + i] : identity;
    scan_items<Threads>(x);
    #pragma unroll
    for (int i = 0; i < Items; ++i)
        if (pos + i < length) out[base + i] = x[i];
}

constexpr int tile = 256;
static __global__ void local_prefix(const Word* in, Word* out, Word* totals, int length) {
    int pos = blockIdx.x * tile + threadIdx.x;
    size_t i = size_t(blockIdx.y) * length + pos;
    Word v = block_prefix<tile>(pos < length ? in[i] : identity);
    if (pos < length) out[i] = v;
    if (totals && threadIdx.x == tile - 1)
        totals[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = v;
}

static __global__ void propagate(Word* out, const Word* totals, int length) {
    int pos = blockIdx.x * tile + threadIdx.x;
    if (blockIdx.x && pos < length) {
        size_t i = size_t(blockIdx.y) * length + pos;
        out[i] = compose(out[i], totals[size_t(blockIdx.y) * gridDim.x + blockIdx.x - 1]);
    }
}

// Scratch holds rows * ceil(length / 256) words for long rows only.
inline cudaError_t scan(const Word* in, Word* out, Word* scratch,
                        int rows, int length, cudaStream_t stream = nullptr) {
    if (!in || !out || rows < 1 || rows > 65535 || length < 1 || length > 65536)
        return cudaErrorInvalidValue;
    if (length <= 256)
        fused<256, 1><<<rows, 256, 0, stream>>>(in, out, length);
    else if (length <= 1024)
        fused<256, 4><<<rows, 256, 0, stream>>>(in, out, length);
    else if (length <= 2048)
        fused<512, 4><<<rows, 512, 0, stream>>>(in, out, length);
    else {
        if (!scratch) return cudaErrorInvalidValue;
        int tiles = (length + tile - 1) / tile;
        dim3 grid(tiles, rows);
        local_prefix<<<grid, tile, 0, stream>>>(in, out, scratch, length);
        if (auto err = cudaGetLastError()) return err;
        // One block per row can scan all tile totals in place.
        local_prefix<<<dim3(1, rows), tile, 0, stream>>>(scratch, scratch, nullptr, tiles);
        if (auto err = cudaGetLastError()) return err;
        propagate<<<grid, tile, 0, stream>>>(out, scratch, length);
    }
    return cudaGetLastError();
}
}  // namespace s5
