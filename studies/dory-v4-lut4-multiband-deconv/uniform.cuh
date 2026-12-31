#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>

using bf = __nv_bfloat16;
using sz = std::size_t;

// One warp owns a row. Each lane accumulates two adjacent columns
// before moving forward 64 columns. Neither order depends on the width.
template<unsigned W>
__global__ void rows(const __nv_bfloat162* __restrict__ x,
                     const __nv_bfloat162* __restrict__ w,
                     const bf* __restrict__ bias, bf* __restrict__ out,
                     sz n, sz pairs) {
    const sz lane=threadIdx.x%32, row=sz(blockIdx.x)*4+threadIdx.x/32;
    float a[W]={};
    for(sz j=lane;j<pairs;j+=32) {
        const float2 v=__bfloat1622float2(w[row*pairs+j]);
        #pragma unroll
        for(unsigned t=0;t<W;++t) {
            const float2 u=__bfloat1622float2(x[t*pairs+j]);
            a[t]=__fmaf_rn(v.x,u.x,a[t]);
            a[t]=__fmaf_rn(v.y,u.y,a[t]);
        }
    }
    #pragma unroll
    for(unsigned t=0;t<W;++t) {
        #pragma unroll
        for(int shift=16;shift>0;shift/=2)
            a[t]=__fadd_rn(a[t],__shfl_down_sync(0xffffffffu,a[t],shift));
        if(!lane)
            out[t*n+row]=__float2bfloat16_rn(bias?__fadd_rn(a[t],float(bias[row])):a[t]);
    }
}

extern "C" int gemv(const __nv_bfloat162* x,const __nv_bfloat162* w,const bf* bias,
                    bf* out,sz n,sz k,int count,cudaStream_t stream) {
    if(!x||!w||!out||!n||n%4||n>131072||!k||k%64||k>65536) return -1;
    const unsigned blocks=static_cast<unsigned>(n/4);
#define LAUNCH(T) case T: rows<T><<<blocks,128,0,stream>>>(x,w,bias,out,n,k/2); break
    switch(count) {
        LAUNCH(1);
        LAUNCH(4);
        LAUNCH(6);
        LAUNCH(8);
        default: return -2;
    }
    return static_cast<int>(cudaGetLastError());
}

