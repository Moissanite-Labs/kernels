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
    sz n,k,per_row;
};

// A warp takes one group of 64. Plane layout [plane, batch, quad, chunk, 4].
template<int Mode>
__global__ void prepare(Params a) {
    const sz b=blockIdx.y, lane=threadIdx.x&31u;
    const sz group=static_cast<size_t>(blockIdx.x)*4+(threadIdx.x>>5);
    if (group>=a.k/64) return;
    const sz first=static_cast<size_t>(group)*64+static_cast<size_t>(lane)*2;
    float2 x=__half22float2(*reinterpret_cast<const half2*>(a.x+static_cast<size_t>(b)*a.k+first));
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
    sz dst=static_cast<size_t>(b)*a.k/4+static_cast<size_t>((lane/2%8))*(a.k/32)+first/32;
    auto out=reinterpret_cast<float2*>(a.planes+dst)+(lane&1);
    if constexpr (Mode!=1) out[0]=x;
    if constexpr (Mode==2) out+=static_cast<size_t>(gridDim.y)*a.k/2;
    if constexpr (Mode!=0) out[0]=make_float2(p*.125f,q*.125f);
}

// Mode 3 adaptive, 5 NF4, 7 per-matrix LUT after signed H64.
template<sz B, sz Mode>
__global__ void paired(Params a) {
    static_assert(Mode==3 || Mode==5 || Mode==7);
    constexpr bool adaptive = Mode<5;
    __shared__ half2 pairs[adaptive ? 512 : 256];
    __shared__ float2 precise[Mode==5?256:1];
    const sz tid=threadIdx.x, lane=tid&31u;

    for(sz i=tid;i<256;i+=blockDim.x) {
        if constexpr(Mode==5) precise[i]=make_float2(a.table[i&15u],a.table[i>>4]);
        else pairs[i]=__floats2half2_rn(a.table[i&15u],a.table[i>>4]);
        if constexpr(adaptive) {
            float2 p=reinterpret_cast<const float2*>(a.table+16)[i];
            pairs[256+i]=__floats2half2_rn(p.x,p.y);
        }
    }
    __syncthreads();
    const sz row=static_cast<size_t>(blockIdx.x)*4+tid/32, stride=a.k/32;
    if(row>=a.n) return;
    float acc[B]={};
    for(sz j=lane;j<stride;j+=32) {
        const sz pos=static_cast<size_t>(row)*stride+j;
        uint4 v=a.codes[pos];
        unsigned w[]={v.x,v.y,v.z,v.w};
        unsigned m=a.meta[a.per_row ? row : pos/2];
        float g=__half2float(__ushort_as_half(adaptive ? (m&16383u)<<1 : m));
        sz plane=(adaptive && (m&16384u))?static_cast<size_t>(B)*a.k/4:0;
        sz panel=(adaptive && (m&32768u))?256:0;
        #pragma unroll
        for(sz i=0;i<8;++i) {
            unsigned u=w[i/2]>>(static_cast<size_t>(16)*(i&1));
            float z[4];
            if constexpr(Mode==5) {
                float2 l=precise[u&255u],r=precise[(u>>8)&255u];
                z[0]=l.x; z[1]=l.y; z[2]=r.x; z[3]=r.y;
            } else {
                float2 l=__half22float2(pairs[panel+(u&255u)]);
                float2 r=__half22float2(pairs[panel+((u>>8)&255u)]);
                z[0]=l.x; z[1]=l.y; z[2]=r.x; z[3]=r.y;
            }
            #pragma unroll
            for(sz h=0;h<4;++h) z[h]=Mode==7 ? __half2float(__float2half_rn(z[h]*g)) : __fmul_rn(z[h],g);
            #pragma unroll
            for(sz b=0;b<B;++b) {
                float4 t=a.planes[plane+static_cast<size_t>(b)*(a.k/4)+static_cast<size_t>(i)*stride+j];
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
        if(!lane) a.y[static_cast<size_t>(b)*a.n+row]=s;
    }
}
template<sz B,sz M> void run(Params a,cudaStream_t stream) {
    const unsigned grid=static_cast<unsigned int>((a.n+3)/4);
    paired<B,M><<<grid,128,0,stream>>>(a);
}
template<sz M> int dispatch(Params a,sz b,cudaStream_t stream) {
    prepare<M==7 ? 1 : (M==0 || M>=5)?0:2><<<dim3(static_cast<unsigned int>((a.k+255)/256),static_cast<unsigned int>(b)),128,0,stream>>>(a);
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
        MODE(3); MODE(5); MODE(7);
        default: return -1;
    }
}
