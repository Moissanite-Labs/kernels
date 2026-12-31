#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
using bf=__nv_bfloat16;
using sz=std::size_t;

// Four rows by four successive visits to this lane. The layout permutes
// complete bytes only. Each vector load is independent of token count.
template<unsigned W>
__global__ void tiles(const float2* __restrict__ x,const uint4* __restrict__ q,
        const half* __restrict__ scales,const half* levels,bf* y,unsigned n,unsigned k) {
    constexpr unsigned R=4;
    const unsigned tid=threadIdx.x,lane=tid%32,warp=tid/32,row=blockIdx.x*R;
    __shared__ float partial[W][4][R];
    // The 16 aligned words occupy distinct banks. Equal addresses broadcast.
#ifdef PAIR_TABLE
    __shared__ half2 pairs[256];
    #pragma unroll
    for(unsigned j=tid;j<256;j+=128)
        pairs[j]=__halves2half2(levels[j&15],levels[j>>4]);
#else
    __shared__ float code[16];
    if(tid<16) code[tid]=float(levels[tid]);
#endif
    __syncthreads();
    float acc[W][R]={};
    for(unsigned base=0;base<k/1024;++base) {
        const uint4 pack=q[(blockIdx.x*(k/1024)+base)*128+tid];
        const unsigned words[]={pack.x,pack.y,pack.z,pack.w};
        #pragma unroll
        for(unsigned step=0;step<4;++step) {
            const unsigned g=base*16+step*4+warp;
            float2 weights[R];
            #pragma unroll
            for(unsigned r=0;r<R;++r) {
                const unsigned key=(words[step]>>(8*r))&255;
#ifdef PAIR_TABLE
                weights[r]=__half22float2(__hmul2(pairs[key],__half2half2(scales[(row+r)*(k/64)+g])));
#else
                const float s=float(scales[(row+r)*(k/64)+g]);
                weights[r]=make_float2(float(__float2half_rn(code[key&15]*s)),
                                       float(__float2half_rn(code[key>>4]*s)));
#endif
            }
            #pragma unroll
            for(unsigned t=0;t<W;++t) {
                float2 input=x[t*(k/2)+g*32+lane];
                #pragma unroll
                for(unsigned r=0;r<R;++r) {
                    acc[t][r]=__fmaf_rn(input.x,weights[r].x,acc[t][r]);
                    acc[t][r]=__fmaf_rn(input.y,weights[r].y,acc[t][r]);
                }
            }
        }
    }
    #pragma unroll
    for(unsigned t=0;t<W;++t) {
        #pragma unroll
        for(unsigned r=0;r<R;++r) {
            float a=acc[t][r];
            #pragma unroll
            for(int h=16;h;h>>=1) a=__fadd_rn(a,__shfl_down_sync(0xffffffffu,a,h));
            if(!lane) partial[t][warp][r]=a;
        }
    }
    __syncthreads();
    if(tid<W*R) {
        const unsigned t=tid/R,r=tid%R;
        float a=(partial[t][0][r]+partial[t][2][r])+(partial[t][1][r]+partial[t][3][r]);
        y[t*n+row+r]=__float2bfloat16_rn(a);
    }
}
template<int T>
__global__ void direct_chunk(const bf* x,const char4* q,const half* scales,bf* y,sz n,sz k) {
    const sz row=sz(blockIdx.x)*4+threadIdx.x/32,lane=threadIdx.x%32;
    float s[T]={};
    for(sz i=lane;i<k/4;i+=32) {
        const sz idx=row*(k/4)+i;
        const char4 c=q[idx];
        const float scale=__half2float(scales[idx/16]);
        const float w[]={float(c.x),float(c.y),float(c.z),float(c.w)};
        #pragma unroll
        for(sz j=0;j<4;++j) {
            const float v=float(__float2bfloat16(__half2float(__float2half_rn(w[j]*scale))));
            #pragma unroll
            for(sz t=0;t<T;++t) s[t]=__fmaf_rn(v,float(x[t*k+i*4+j]),s[t]);
        }
    }
    #pragma unroll
    for(sz t=0;t<T;++t) {
        #pragma unroll
        for(int h=16;h;h>>=1) s[t]+=__shfl_down_sync(0xffffffffu,s[t],h);
        if(!lane) y[t*n+row]=__float2bfloat16(s[t]);
    }
}
extern "C" int multi(const void* x,const void* q,const half* scales,const half* levels,
                     bf* y,unsigned n,unsigned k,unsigned width,cudaStream_t stream) {
    if(!x||!q||!scales||!y||!n||n>131072||n%4||!k||k>65536||k%1024) return -1;
#define RUN(W) case W: if(levels) tiles<W><<<n/4,128,0,stream>>>(static_cast<const float2*>(x),static_cast<const uint4*>(q),scales,levels,y,n,k); \
    else direct_chunk<W><<<n/4,128,0,stream>>>(static_cast<const bf*>(x),static_cast<const char4*>(q),scales,y,n,k); break
    switch(width) {RUN(1); RUN(4); RUN(6); RUN(8); default:return -2;}
    return static_cast<int>(cudaGetLastError());
}
