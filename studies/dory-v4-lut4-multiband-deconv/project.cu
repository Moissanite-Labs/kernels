#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
using sz = std::size_t;
using bf = __nv_bfloat16;
static_assert(sizeof(sz)==8);

// Four warps transform disjoint groups. Each warp reuses both activation
// registers across eight rows, with one shared lookup per code byte.
template<bool Raw, bool Rotate=true>
__global__ void project(const bf* x,const half* sign,const unsigned char* q,
                        const half* scales,const half* levels,void* y,sz k) {
    __shared__ half2 pairs[256];
    __shared__ float partial[4][8];
    const sz tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const sz row=sz(blockIdx.x)*8;
    for(sz j=tid;j<256;j+=128)
        pairs[j]=__halves2half2(levels[j&15],levels[j>>4]);
    __syncthreads();
    float acc[8]={};
    for(sz group=warp;group<k/64;group+=4) {
        const sz ix=group*64+lane*2;
        float a=float(x[ix])*float(Rotate ? float(sign[ix]) : 1.f);
        float b=float(x[ix+1])*float(Rotate ? float(sign[ix+1]) : 1.f);
        float u=Rotate ? a+b : a*8.f,v=Rotate ? a-b : b*8.f;
        if constexpr(Rotate) {
        #pragma unroll
        for(unsigned bit=1;bit<=16;bit<<=1) {
            float p=__shfl_xor_sync(0xffffffffu,u,bit);
            float r=__shfl_xor_sync(0xffffffffu,v,bit);
            u=p+((lane&bit)?-u:u);
            v=r+((lane&bit)?-v:v);
        }
        }
        #pragma unroll
        for(sz r=0;r<8;++r) {
            const sz g=(row+r)*(k/64)+group;
            half2 w=__hmul2(pairs[q[g*32+lane]],__half2half2(scales[g]));
            float2 f=__half22float2(w);
            acc[r]=__fmaf_rn(u*.125f,f.x,acc[r]);
            acc[r]=__fmaf_rn(v*.125f,f.y,acc[r]);
        }
    }
    #pragma unroll
    for(sz r=0;r<8;++r) {
        float sum=acc[r];
        #pragma unroll
        for(int h=16;h;h>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,h);
        if(!lane) partial[warp][r]=sum;
    }
    __syncthreads();
    if(tid<8) {
        float sum=(partial[0][tid]+partial[2][tid])+(partial[1][tid]+partial[3][tid]);
        if constexpr(Raw) static_cast<float*>(y)[row+tid]=sum;
        else static_cast<bf*>(y)[row+tid]=__float2bfloat16(sum);
    }
}

// The protected rows share the packed loader's FP16 then BF16 rounding.
template<bool Raw, bool Rotate=true>
__global__ void direct(const bf* x,const char4* q,const half* scales,void* y,sz k) {
    const sz row=sz(blockIdx.x)*4+threadIdx.x/32,lane=threadIdx.x%32;
    float s=0;
    for(sz i=lane;i<k/4;i+=32) {
        const sz idx=row*(k/4)+i;
        const char4 c=q[idx];
        const float scale=__half2float(scales[idx/16]);
        const float w[]={float(c.x),float(c.y),float(c.z),float(c.w)};
        #pragma unroll
        for(sz j=0;j<4;++j) {
            float v=__half2float(__float2half_rn(w[j]*scale));
            s=__fmaf_rn(float(__float2bfloat16(v)),float(x[i*4+j]),s);
        }
    }
    #pragma unroll
    for(int h=16;h;h>>=1) s+=__shfl_down_sync(0xffffffffu,s,h);
    if(!lane) {
        if constexpr(Raw) static_cast<float*>(y)[row]=s;
        else static_cast<bf*>(y)[row]=__float2bfloat16(s);
    }
}

extern "C" int launch(const bf* x,const half* d,const unsigned char* q,
                      const half* s,const half* levels,void* y,sz n,sz k,int mode,cudaStream_t stream) {
    if(!x||!q||!s||!y||!n||n>131072||n%8||!k||k>65536||k%64) return -1;
    if(mode==2)
        direct<false><<<static_cast<unsigned>(n/4),128,0,stream>>>(x,reinterpret_cast<const char4*>(q),s,y,k);
    else if(mode==3)
        direct<true><<<static_cast<unsigned>(n/4),128,0,stream>>>(x,reinterpret_cast<const char4*>(q),s,y,k);
    else if(mode==4 && levels) project<false,false><<<static_cast<unsigned>(n/8),128,0,stream>>>(x,d,q,s,levels,y,k);
    else if(!d||!levels) return -2;
    else if(mode==1) project<true><<<static_cast<unsigned>(n/8),128,0,stream>>>(x,d,q,s,levels,y,k);
    else project<false><<<static_cast<unsigned>(n/8),128,0,stream>>>(x,d,q,s,levels,y,k);
    return int(cudaGetLastError());
}
