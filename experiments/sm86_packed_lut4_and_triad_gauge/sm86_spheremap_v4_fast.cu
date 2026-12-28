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
template<int B,int Mode>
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
        const float gain=__half2float(__ushort_as_half((m&16383u)<<1));
        const sz plane=(Mode==2 && (m&16384))?sz(B)*a.k/4:0;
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

template<int Mode>
int dispatch(Params a,int b,cudaStream_t stream) {
    // launch() caps n and k at 65536, so both grid dimensions fit in unsigned.
    const unsigned grid_k=static_cast<unsigned>((a.k+255)/256);
    const unsigned grid_n=static_cast<unsigned>((a.n+3)/4);
    prepare<Mode><<<dim3(grid_k,static_cast<unsigned>(b)),128,0,stream>>>(a);
    #define BATCH(N) case N: project<N,Mode><<<grid_n,128,0,stream>>>(a); break
    switch(b) {
#ifdef INTERMEDIATE
        BATCH(3); BATCH(5); BATCH(6); BATCH(7);
#else
        BATCH(1); BATCH(2); BATCH(4); BATCH(8); BATCH(16);
#endif
        default: return -1;
    }
    #undef BATCH
    return int(cudaGetLastError());
}

extern "C" int launch(Params a,int b,int mode,cudaStream_t stream) {
    if(!a.n || !a.k || a.n>65536 || a.k>65536 || a.k%64 || b<1 || b>16) return -1;
    switch(mode) {
        case 0: return dispatch<0>(a,b,stream);
        case 1: return dispatch<1>(a,b,stream);
        case 2: return dispatch<2>(a,b,stream);
        default: return -1;
    }
}
