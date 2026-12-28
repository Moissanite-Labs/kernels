#pragma once
#include <cuda_runtime.h>
#include "../cpp/lanes.hpp"

namespace packed {
struct Projection {
    lanes::Tables p;
    const float* x;
    const unsigned* route;
    float* y;
    unsigned rows, cols;
    unsigned pairs;
    std::size_t bytes;
};

template<unsigned B>
__device__ __forceinline__ void fetch(unsigned* dst, const unsigned char* src,
                                       unsigned rows, std::size_t pitch, unsigned t) {
    constexpr unsigned width=8*B;
    const unsigned col=threadIdx.x;
    // Eight four-byte copies per group, four groups in flight. The last K
    // tile issues only live words. Inactive rows are never read.
    #pragma unroll
    for (unsigned start=0; start<32; start+=8) {
        #pragma unroll
        for (unsigned i=0; i<8; ++i) {
            const unsigned row=start+i;
            if (row<rows && col<width && std::size_t(t)*width+col<pitch) {
                const auto slot=dst+staging::address(width,row,col,t);
                const unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(slot));
                const auto from=src+4*(std::size_t(row)*pitch+std::size_t(t)*width+col);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                             :: "r"(addr), "l"(from) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
}

// Launch <<<dim3(ceil(rows/32),batch),32>>>. One warp per 32 output rows.
// Tensor pitch is measured in words. Each expert has rows*cols weights.
template<unsigned B>
__global__ void lut(Projection a) {
    constexpr unsigned size=32*8*B;
    __shared__ unsigned tile[2][size];
    const unsigned b=blockIdx.y, lane=threadIdx.x;
    const std::size_t first=32ull*blockIdx.x;
    const std::size_t remaining=first<a.rows ? a.rows-first : 0;
    const unsigned rows=static_cast<unsigned>(remaining<32 ? remaining : 32);
    const unsigned groups=a.cols/64;
    const std::size_t pitch=std::size_t(groups)*2*B;
    const std::size_t base=std::size_t(a.route[b])*a.rows+first;
    const unsigned char* src=a.p.bytes+4*base*pitch;
    const float* x=a.x+std::size_t(b)*a.cols;
    const lanes::Register reg{a.p.scalar, a.p.scalar[lane&((1u<<B)-1)]};
    float sum=0;
    fetch<B>(tile[0],src,rows,pitch,0);
    for (unsigned t=0; t<(groups+3)/4; ++t) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        if ((t+1)*4ull<groups) fetch<B>(tile[(t+1)&1],src,rows,pitch,t+1);
        // Duplicate row zero for inactive lanes so all shuffles converge.
        const unsigned row=lane<rows ? lane : 0;
        #pragma unroll 1
        for (unsigned g=0; g<4 && std::size_t(t)*4+g<groups; ++g) {
            const std::size_t k=std::size_t(t)*4+g;
            const unsigned m=a.p.meta[(base+row)*groups+k];
            sum=lanes::group<B>(a.p,reg,tile[t&1],t,row,g,m,x+64ull*k,a.p.signs+64ull*k,sum);
        }
        __syncwarp(); // All reads finish before reuse of this slot.
    }
    if (lane<rows) a.y[std::size_t(b)*a.rows+first+lane]=sum;
}

__global__ void w80(Projection a) {
    const std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const unsigned b=blockIdx.y;
    if (row>=a.rows) return;
    const std::size_t index=std::size_t(a.route[b])*a.rows+row;
    a.y[std::size_t(b)*a.rows+row]=lanes::folded(a.p.bytes,a.bytes,a.p.polar,a.pairs,
                                                 index*a.cols,a.cols,a.x+std::size_t(b)*a.cols);
}
} // namespace packed
