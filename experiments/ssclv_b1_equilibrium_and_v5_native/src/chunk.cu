#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
using sz = std::size_t;
using bf = __nv_bfloat16;

// Each weight pair serves all T positions. Keep the scalar kernel's group
// assignment, FP16 reconstruction, FMA sequence and warp tree unchanged.
template<int T>
__global__ void rotate_chunk(const bf* x,const signed char* sign,const unsigned char* q,
                             const half* scales,const half* levels,bf* y,sz n,sz k) {
    constexpr sz rows=4;
    __shared__ half2 pairs[256];
    __shared__ float partial[T][4][rows];
    const sz tid=threadIdx.x,lane=tid%32,warp=tid/32,row=sz(blockIdx.x)*rows;
    for(sz j=tid;j<256;j+=128)
        pairs[j]=__halves2half2(levels[j&15],levels[j>>4]);
    __syncthreads();
    float acc[T][rows]={};
    for(sz group=warp;group<k/64;group+=4) {
        const sz ix=group*64+lane*2;
        float2 w[rows];
        #pragma unroll
        for(sz r=0;r<rows;++r) {
            const sz g=(row+r)*(k/64)+group;
            w[r]=__half22float2(__hmul2(pairs[q[g*32+lane]],__half2half2(scales[g])));
        }
        #pragma unroll
        for(sz t=0;t<T;++t) {
            float a=float(x[t*k+ix])*float(sign[ix]);
            float b=float(x[t*k+ix+1])*float(sign[ix+1]);
            float u=a+b,v=a-b;
            #pragma unroll
            for(unsigned bit=1;bit<=16;bit<<=1) {
                float p=__shfl_xor_sync(0xffffffffu,u,bit);
                float r=__shfl_xor_sync(0xffffffffu,v,bit);
                u=p+((lane&bit)?-u:u);
                v=r+((lane&bit)?-v:v);
            }
            #pragma unroll
            for(sz r=0;r<rows;++r) {
                acc[t][r]=__fmaf_rn(u*.125f,w[r].x,acc[t][r]);
                acc[t][r]=__fmaf_rn(v*.125f,w[r].y,acc[t][r]);
            }
        }
    }
    #pragma unroll
    for(sz t=0;t<T;++t) {
        #pragma unroll
        for(sz r=0;r<rows;++r) {
            float sum=acc[t][r];
            #pragma unroll
            for(int h=16;h;h>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,h);
            if(!lane) partial[t][warp][r]=sum;
        }
    }
    __syncthreads();
    if(tid<T*rows) {
        const sz t=tid/rows,r=tid%rows;
        float sum=(partial[t][0][r]+partial[t][2][r])+(partial[t][1][r]+partial[t][3][r]);
        y[t*n+row+r]=__float2bfloat16(sum);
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

extern "C" int launch(const bf* x,const signed char* d,const unsigned char* q,
                      const half* s,const half* levels,bf* y,sz n,sz k,int count,cudaStream_t stream) {
    if(!x||!q||!s||!y||!n||n>131072||n%4||!k||k>65536||k%64) return -1;
    const unsigned blocks=static_cast<unsigned>(n/4);
#define CHUNK(T) case T: if(d) rotate_chunk<T><<<blocks,128,0,stream>>>(x,d,q,s,levels,y,n,k); \
    else direct_chunk<T><<<blocks,128,0,stream>>>(x,reinterpret_cast<const char4*>(q),s,y,n,k); break
    switch(count) {
        CHUNK(4);
        CHUNK(5);
        CHUNK(7);
        CHUNK(9);
        default: return -2;
    }
    return static_cast<int>(cudaGetLastError());
}
