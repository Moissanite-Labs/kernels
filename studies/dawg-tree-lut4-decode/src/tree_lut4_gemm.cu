// Derived from the shipped v4-Turbo chunk and transform. Same byte permutation,
// low nibble first, FP16 products, two ordered FP32 FMAs, scalar reduction tree.
// No CUDA device discovery, allocations or device-global state.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
using bf = __nv_bfloat16;
using sz = std::size_t;

namespace {
__global__ void rotate64(const bf* x, const half* signs, float2* dst, unsigned k) {
    const unsigned i = blockIdx.x * 128 + threadIdx.x, lane = i % 32, j = (2*i) % k;
    const float a = float(x[2*i]) * float(signs[j]);
    const float b = float(x[2*i+1]) * float(signs[j+1]);
    float u = a+b, v = a-b;
    #pragma unroll
    for (unsigned bit=1; bit<=16; bit*=2) {
        const float p = __shfl_xor_sync(0xffffffffu, u, bit);
        const float r = __shfl_xor_sync(0xffffffffu, v, bit);
        u = p + ((lane & bit) ? -u : u);
        v = r + ((lane & bit) ? -v : v);
    }
    dst[i] = make_float2(u*.125f, v*.125f);
}

__device__ __forceinline__ float reduce32(float a) {
    #pragma unroll
    for (int h=16; h; h>>=1)
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, h));
    return a;
}

// CTA = 4 output rows x W nodes. 128 workers read exactly 2048 code
// bytes per tile. The first 64 workers stage its 64 independent scales.
// Each decoded pair lives in registers across the whole node loop.
template<unsigned W>
__global__ void tree_tile(const float2* __restrict__ x, const uint4* __restrict__ codes,
        const half* __restrict__ scale, const half* levels, bf* y, unsigned n, unsigned k) {
    const unsigned id=threadIdx.x, warp=id/32, lane=id%32, row=4*blockIdx.x;
    __shared__ float partial[W][4][4];
    __shared__ half table[16], scales[2][4][16];
    __shared__ half2 pairs[256];
    if (id < 16) table[id] = levels[id];
    __syncthreads();
    #pragma unroll
    for (unsigned i=id; i<256; i+=128)
        pairs[i] = __halves2half2(table[i&15], table[i>>4]);

    float acc[W][4] = {};
    for (unsigned tile=0; tile<k/1024; ++tile) {
        const uint4 pack = codes[(blockIdx.x*(k/1024)+tile)*128+id];
        const unsigned word[4] = {pack.x,pack.y,pack.z,pack.w};
        // Ping-pong means the next CTA barrier also protects current reads.
        if (id<64)
            scales[tile&1][id/16][id%16] = scale[(row+id/16)*(k/64)+tile*16+id%16];
        __syncthreads();
        #pragma unroll
        for (unsigned step=0; step<4; ++step) {
            const unsigned local=step*4+warp, g=tile*16+local;
            float2 w[4];
            #pragma unroll
            for (unsigned r=0; r<4; ++r) {
                const unsigned key = (word[step]>>(8*r))&255;
                w[r] = __half22float2(__hmul2(pairs[key], __half2half2(scales[tile&1][r][local])));
            }
            #pragma unroll
            for (unsigned t=0; t<W; ++t) {
                const float2 a = x[t*(k/2)+g*32+lane];
                #pragma unroll
                for (unsigned r=0; r<4; ++r) {
                    acc[t][r] = __fmaf_rn(a.x,w[r].x,acc[t][r]);
                    acc[t][r] = __fmaf_rn(a.y,w[r].y,acc[t][r]);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned t=0; t<W; ++t) {
        #pragma unroll
        for (unsigned r=0; r<4; ++r) {
            const float a = reduce32(acc[t][r]);
            if (!lane) partial[t][warp][r] = a;
        }
    }
    __syncthreads();
    if (id < W*4) {
        const unsigned t=id/4, r=id%4;
        const float even = __fadd_rn(partial[t][0][r],partial[t][2][r]);
        const float odd = __fadd_rn(partial[t][1][r],partial[t][3][r]);
        y[t*n+row+r] = __float2bfloat16_rn(__fadd_rn(even,odd));
    }
}

// W8 pins and the LM head do not use H64. Keep 64-bit row offsets.
template<unsigned W>
__global__ void tree_i8(const bf* x, const char4* q, const half* scales, bf* y, sz n, sz k) {
    const sz row=sz(blockIdx.x)*4+threadIdx.x/32, lane=threadIdx.x%32;
    float sum[W]={};
    for (sz i=lane; i<k/4; i+=32) {
        const sz idx=row*(k/4)+i;
        const char4 c=q[idx];
        const float s=float(scales[idx/16]);
        const float w[]={float(c.x),float(c.y),float(c.z),float(c.w)};
        #pragma unroll
        for (unsigned j=0; j<4; ++j) {
            const float v=float(__float2bfloat16_rn(float(__float2half_rn(w[j]*s))));
            #pragma unroll
            for (unsigned t=0; t<W; ++t)
                sum[t]=__fmaf_rn(v,float(x[t*k+i*4+j]),sum[t]);
        }
    }
    #pragma unroll
    for (unsigned t=0; t<W; ++t) {
        const float z=reduce32(sum[t]);
        if (!lane) y[t*n+row]=__float2bfloat16_rn(z);
    }
}
} // namespace

extern "C" int tree_rotate(const bf* x, const half* signs, float2* dst,
                           unsigned k, unsigned width, cudaStream_t stream) {
    if (!x || !signs || !dst || !width || width>16 || !k || k%1024 || k>65536) return -1;
    rotate64<<<k*width/256,128,0,stream>>>(x,signs,dst,k);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int tree_multi(const void* x, const void* q, const half* s, const half* levels,
                          bf* y, unsigned n, unsigned k, unsigned width, cudaStream_t stream) {
    if (!x || !q || !s || !y || !n || n%4 || n>131072 || !k || k%1024 || k>65536) return -1;
#define TILE(W) case W: \
    if (levels) tree_tile<W><<<n/4,128,0,stream>>>(static_cast<const float2*>(x),static_cast<const uint4*>(q),s,levels,y,n,k); \
    else tree_i8<W><<<n/4,128,0,stream>>>(static_cast<const bf*>(x),static_cast<const char4*>(q),s,y,n,k); \
    break
    switch (width) {
        TILE(1); TILE(2); TILE(4); TILE(8); TILE(12); TILE(16);
        default: return -2;
    }
#undef TILE
    return static_cast<int>(cudaGetLastError());
}
