#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
using sz = std::size_t;
static_assert(sizeof(sz)==8);

struct Params {
    const uint4* codes;
    const unsigned short* meta;
    const half* x;
    const float *sign, *table;
    float4* planes;
    float* y;
    sz n,k;
};

// A warp takes one group of 64. Plane layout [plane, batch, quad, chunk, 4].
template<int Mode>
__global__ void prepare(Params a) {
    const sz b=blockIdx.y, lane=threadIdx.x&31u;
    const sz group=sz(blockIdx.x)*4+(threadIdx.x>>5);
    if (group>=a.k/64) return;
    const sz first=group*64+lane*2;
    float2 x=__half22float2(*reinterpret_cast<const half2*>(a.x+b*a.k+first));
    float u=x.x*a.sign[first], v=x.y*a.sign[first+1];
    float p=u+v,q=u-v;
    if constexpr (Mode!=0) {
        #pragma unroll
        for (unsigned h=1;h<32;h<<=1) {
            float l=__shfl_xor_sync(0xffffffffu,p,h);
            float r=__shfl_xor_sync(0xffffffffu,q,h);
            p=l+((lane&h)?-p:p);
            q=r+((lane&h)?-q:q);
        }
    }
    sz dst=b*a.k/4+(lane/2%8)*(a.k/32)+first/32;
    auto out=reinterpret_cast<float2*>(a.planes+dst)+(lane&1);
    if constexpr (Mode!=1) out[0]=x;
    if constexpr (Mode==2) out+=sz(gridDim.y)*a.k/2;
    if constexpr (Mode!=0) out[0]=make_float2(p*.125f,q*.125f);
}

// Mode 0 scalar, 1 signed Walsh W80 plus residuals, 2 all four LUT modes.
template<sz B,int Mode>
__global__ void project(Params a) {
    __shared__ float tab[16];
    if(threadIdx.x<16) tab[threadIdx.x]=a.table[threadIdx.x];
    __syncthreads();
    const sz lane=threadIdx.x&31u, row=sz(blockIdx.x)*4+(threadIdx.x>>5);
    if(row>=a.n) return;
    float acc[B]={};
    const sz stride=a.k/32;
    for(sz j=lane;j<stride;j+=32) {
        const sz pos=row*stride+j;
        uint4 v=a.codes[pos];
        unsigned w[]={v.x,v.y,v.z,v.w};
        unsigned m=a.meta[pos/2];
        const float gain=__half2float(__ushort_as_half(Mode==0 ? m : (m&16383u)<<1));
        const sz plane=(Mode==2 && (m&16384))?B*a.k/4:0;
        #pragma unroll
        for(sz i=0;i<8;++i) {
            float4 z;
            if constexpr (Mode==1) {
                unsigned dir=(w[i/4]>>(8*(i%4)))&255;
                unsigned r=(w[2+i/4]>>(8*(i%4)))&255;
                z=reinterpret_cast<const float4*>(a.table+16)[dir];
                z.x+=tab[r&3]; z.y+=tab[(r>>2)&3];
                z.z+=tab[(r>>4)&3]; z.w+=tab[r>>6];
            } else {
                unsigned u=(w[i/2]>>(16*(i&1)))&65535;
                if(Mode==2 && (m&32768)) {
                    const float2* pairs=reinterpret_cast<const float2*>(a.table+16);
                    float2 lo=pairs[u&255], hi=pairs[u>>8];
                    z=make_float4(lo.x,lo.y,hi.x,hi.y);
                } else {
                    z=make_float4(tab[u&15],tab[(u>>4)&15],tab[(u>>8)&15],tab[u>>12]);
                }
            }
            z.x*=gain; z.y*=gain; z.z*=gain; z.w*=gain;
            #pragma unroll
            for(sz b=0;b<B;++b) {
                float4 t=a.planes[plane+b*(a.k/4)+i*stride+j];
                float s=__fmaf_rn(z.x,t.x,acc[b]);
                s=__fmaf_rn(z.y,t.y,s);
                s=__fmaf_rn(z.z,t.z,s);
                acc[b]=__fmaf_rn(z.w,t.w,s);
            }
        }
    }
    #pragma unroll
    for(sz b=0;b<B;++b) {
        float s=acc[b];
        #pragma unroll
        for(int h=16;h;h/=2) s+=__shfl_down_sync(0xffffffffu,s,h);
        if(!lane) a.y[b*a.n+row]=s;
    }
}

// Mode 3/4: adaptive A/B. Mode 5/6: single codebook with full half scale.
template<sz B, sz Mode>
__global__ void paired(Params a) {
    constexpr bool A = Mode==3 || Mode==5;
    constexpr bool adaptive = Mode<5;
    __shared__ half2 pairs[adaptive ? 512 : 256];
    __shared__ float2 precise[Mode==5?256:1];
    const sz tid=threadIdx.x, lane=tid&31u;
    const float reg=a.table[lane&15u];
    for(sz i=tid;i<256;i+=blockDim.x) {
        if constexpr(Mode==5) precise[i]=make_float2(a.table[i&15u],a.table[i>>4]);
        else if constexpr(A) pairs[i]=__floats2half2_rn(a.table[i&15u],a.table[i>>4]);
        if constexpr(adaptive) {
            float2 p=reinterpret_cast<const float2*>(a.table+16)[i];
            pairs[256+i]=__floats2half2_rn(p.x,p.y);
        }
    }
    __syncthreads();
    const sz row=sz(blockIdx.x)*4+tid/32, stride=a.k/32;
    if(row>=a.n) return;
    float acc[B]={};
    // A partial tail still needs all sixteen source lanes for B, even
    // if fewer than sixteen lanes have codes. Dummy lanes read a valid
    // chunk and accumulate zeros. Every lane reaches each full-mask shuffle.
    for(sz base=0;base<stride;base+=32) {
        const bool live=base+lane<stride;
        if constexpr(A) { if(!live) break; }
        const sz j=live ? base+lane : 0;
        const sz pos=row*stride+j;
        uint4 v=a.codes[pos];
        unsigned w[]={v.x,v.y,v.z,v.w};
        unsigned m=a.meta[pos/2];
        float g=live ? __half2float(__ushort_as_half(adaptive ? (m&16383u)<<1 : m)) : 0.f;
        sz plane=(adaptive && (m&16384u))?B*a.k/4:0;
        sz panel=(adaptive && (m&32768u))?256:0;
        #pragma unroll
        for(sz i=0;i<8;++i) {
            unsigned u=w[i/2]>>(16*(i&1));
            float z[4];
            if constexpr(!A) {
                #pragma unroll
                for(sz h=0;h<4;++h) z[h]=__shfl_sync(0xffffffffu,reg,(u>>(4*h))&15u);
            }
            if constexpr(Mode==5) {
                float2 l=precise[u&255u],r=precise[(u>>8)&255u];
                z[0]=l.x; z[1]=l.y; z[2]=r.x; z[3]=r.y;
            } else if(A || panel) {
                float2 l=__half22float2(pairs[panel+(u&255u)]);
                float2 r=__half22float2(pairs[panel+((u>>8)&255u)]);
                z[0]=l.x; z[1]=l.y; z[2]=r.x; z[3]=r.y;
            }
            #pragma unroll
            for(sz h=0;h<4;++h) z[h]=__fmul_rn(z[h],g);
            #pragma unroll
            for(sz b=0;b<B;++b) {
                float4 t=a.planes[plane+b*(a.k/4)+i*stride+j];
                float s=__fmaf_rn(z[0],t.x,acc[b]);
                s=__fmaf_rn(z[1],t.y,s);
                s=__fmaf_rn(z[2],t.z,s);
                acc[b]=__fmaf_rn(z[3],t.w,s);
            }
        }
    }
    #pragma unroll
    for(sz b=0;b<B;++b) {
        float s=acc[b];
        #pragma unroll
        for(unsigned h=16;h;h/=2) s+=__shfl_down_sync(0xffffffffu,s,h);
        if(!lane) a.y[b*a.n+row]=s;
    }
}
template<sz B,sz M> void run(Params a,cudaStream_t stream) {
    const unsigned grid=static_cast<unsigned>((a.n+3)/4);
    if constexpr(M<3) project<B,M><<<grid,128,0,stream>>>(a);
    else paired<B,M><<<grid,128,0,stream>>>(a);
}
template<sz M> int dispatch(Params a,sz b,cudaStream_t stream) {
    prepare<(M==0 || M>=5)?0:2><<<dim3(static_cast<unsigned>((a.k+255)/256),static_cast<unsigned>(b)),128,0,stream>>>(a);
    #define BATCH(N) case N: run<N,M>(a,stream); break
    switch(b) {
        BATCH(1); BATCH(2); BATCH(3); BATCH(4); BATCH(5); BATCH(6); BATCH(7);
        BATCH(8); BATCH(9); BATCH(10); BATCH(11); BATCH(12); BATCH(13);
        BATCH(14); BATCH(15); BATCH(16);
        default:return -1;
    }
    #undef BATCH
    return int(cudaGetLastError());
}
extern "C" int launch(Params a,sz b,sz mode,cudaStream_t stream) {
    if(!a.n || !a.k || a.n>65536 || a.k>65536 || a.k%64 || b<1 || b>16) return -1;
    #define MODE(N) case N: return dispatch<N>(a,b,stream)
    switch(mode) {
        MODE(0); MODE(2); MODE(3); MODE(4); MODE(5); MODE(6);
        default: return -1;
    }
}
#include <cublas_v2.h>
extern "C" int dense(cublasHandle_t h, Params a, sz b, half* out) {
    const float alpha=1, beta=0;
    if(!a.n || !a.k || a.n>65536 || a.k>65536 || b<1 || b>16) return -1;
    return int(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,static_cast<int>(a.n),static_cast<int>(b),static_cast<int>(a.k),&alpha,
        a.codes,CUDA_R_16F,static_cast<int>(a.k),a.x,CUDA_R_16F,static_cast<int>(a.k),&beta,out,CUDA_R_16F,static_cast<int>(a.n),
        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
