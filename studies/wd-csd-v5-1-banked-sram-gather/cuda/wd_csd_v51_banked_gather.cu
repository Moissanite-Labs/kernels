// One CTA per query group. The host supplies a compact union of token ids
// and an activity bit per query head. All five treatments use the same loop.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <math_constants.h>
#include <initializer_list>

namespace {
constexpr int H = 8, B = 12, MAX_N = 131072, MAX_K = 1024, MAX_D = 128;
constexpr unsigned FULL = 0xffffffffu;
using Word = uint32_t;
struct Data {
    Word *cache, *tags, *dump;
    int *id, *mask;
    float *q, *out;
    int n, k, g;
};
Data data{};
cudaEvent_t startEvent, stopEvent;
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA line %d: %s\n", __LINE__, cudaGetErrorString(e)); return int(e); } } while(0)

template<int A,int D>
__device__ __forceinline__ int address(int r, int c) {
    int x = r*D+c;
    if constexpr (A == 0) return x;
    if constexpr (A == 1) return x+r;
    if constexpr (A == 2) return r*D+(c^(r&31));
    return (x & ~31) | ((x+23*(x>>5)+31*(x>>10)) & 31);
}

template<int A,int D>
__device__ __forceinline__ void stage(Data a, const Word *src, int head,
                                     int first, int rows, int pitch,
                                     volatile Word *sm) {
    // Each warp issues full 32-word row segments. The two planes have
    // independent word coordinates and bank-aligned origins.
    for (int i=threadIdx.x; i<rows*D; i+=blockDim.x) {
        int r=i/D, c=i%D, token=a.id[first+r];
        int global=(head*a.n+token)*D+c;
        Word key=src[global], value=src[global+H*a.n*D];
        int off=address<A,D>(r,c);
        sm[off]=key;
        sm[pitch+off]=value;
    }
}

template<int A,int D>
__global__ void inspect(Data a, int tile, bool integer) {
    extern __shared__ Word storage[];
    volatile Word *sm=storage;
    int pitch=tile*(D+(A==1));
    for(int t=0;t<a.k;t+=tile) {
        int rows=min(tile,a.k-t);
        stage<A,D>(a,integer?a.tags:a.cache,blockIdx.x,t,rows,pitch,sm);
        __syncthreads();
        // A different ownership pattern from stage: lanes traverse survivors.
        for(int j=threadIdx.x;j<rows*D;j+=blockDim.x) {
            int r=j%rows, c=j/rows, off=address<A,D>(r,c);
            int dest=(blockIdx.x*a.k+t+r)*D+c;
            a.dump[dest]=sm[off];
            a.dump[dest+H*a.k*D]=sm[pitch+off];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float sum32(float v) {
    #pragma unroll
    for(int i=16;i;i/=2) v+=__shfl_xor_sync(FULL,v,i);
    return v;
}
__device__ __forceinline__ float max32(float v) {
    #pragma unroll
    for(int i=16;i;i/=2) v=fmaxf(v,__shfl_xor_sync(FULL,v,i));
    return v;
}

template<int A,int D,bool Row>
__global__ void attention(Data a, int tile) {
    extern __shared__ Word storage[];
    volatile Word *sm=storage;
    int head=blockIdx.x%H, warp=threadIdx.x/32, lane=threadIdx.x%32;
    int base=(blockIdx.x*a.g+warp)*D, pitch=tile*(D+(A==1));
    const float *q=a.q+base;
    float acc[D/32]={}, m=-CUDART_INF_F, z=0;
    for(int t=0;t<a.k;t+=tile) {
        int rows=min(tile,a.k-t);
        stage<A,D>(a,a.cache,head,t,rows,pitch,sm);
        __syncthreads();
        for(int u=0;u<rows;u+=32) {
            float dot=0;
            if constexpr(Row) {
                // A warp reduces one token across adjacent features.
                #pragma unroll 1
                for(int i=0;i<32;i++) {
                    float v=0;
                    #pragma unroll
                    for(int c=lane;c<D;c+=32)
                        v=fmaf(q[c],__uint_as_float(sm[address<A,D>(u+i,c)]),v);
                    v=sum32(v);
                    if(lane==i) dot=v;
                }
            } else {
                // Lanes visit distinct survivors at one common feature.
                #pragma unroll 8
                for(int c=0;c<D;c++)
                    dot=fmaf(q[c],__uint_as_float(sm[address<A,D>(u+lane,c)]),dot);
            }
            bool active=(a.mask[t+u+lane]>>warp)&1;
            float score=active ? dot*(1.0f/sqrtf(float(D))) : -CUDART_INF_F;
            float next=fmaxf(m,max32(score));
            float center=next == -CUDART_INF_F ? 0.0f : next;
            float scale=expf(m-center), p=expf(score-center);
            z=fmaf(scale,z,sum32(p));
            m=next;
            #pragma unroll
            for(int j=0;j<D/32;j++) acc[j]*=scale;
            #pragma unroll 4
            for(int i=0;i<32;i++) {
                float w=__shfl_sync(FULL,p,i);
                #pragma unroll
                for(int j=0;j<D/32;j++)
                    acc[j]=fmaf(w,__uint_as_float(sm[pitch+address<A,D>(u+i,j*32+lane)]),acc[j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int j=0;j<D/32;j++) a.out[base+32*j+lane]=acc[j]/z;
}

template<int A,int D,bool Row>
int dispatch(int tile,int mode,int reps,void *out) {
    int bytes=8*tile*(D+(A==1)), threads=32*data.g;
    auto fun=attention<A,D,Row>;
    if(mode==0) {
        if(A==3) {
            CHECK(cudaFuncSetAttribute(fun,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
            CHECK(cudaFuncSetAttribute(inspect<A,D>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536));
        }
        cudaFuncAttributes prop{};
        CHECK(cudaFuncGetAttributes(&prop,fun));
        int *v=static_cast<int*>(out);
        v[0]=bytes; v[1]=prop.numRegs; v[2]=prop.localSizeBytes; v[3]=prop.sharedSizeBytes;
        CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(v+4,fun,threads,bytes));
        return 0;
    }
    if(mode==1 || mode==2) {
        inspect<A,D><<<H,threads,bytes>>>(data,tile,mode==2);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(out,data.dump,8*H*data.k*D,cudaMemcpyDeviceToHost));
        return 0;
    }
    if(mode==3) CHECK(cudaEventRecord(startEvent));
    for(int rep=0;rep<reps;rep++)
        attention<A,D,Row><<<H*B,threads,bytes>>>(data,tile);
    CHECK(cudaGetLastError());
    if(mode==3) {
        CHECK(cudaEventRecord(stopEvent));
        CHECK(cudaEventSynchronize(stopEvent));
        CHECK(cudaEventElapsedTime(static_cast<float*>(out),startEvent,stopEvent));
    } else if(mode==4) {
        CHECK(cudaMemcpy(out,data.out,4*B*H*data.g*D,cudaMemcpyDeviceToHost));
    } else CHECK(cudaDeviceSynchronize());
    return 0;
}
template<int D,bool Row>
int byLayout(int a,int tile,int mode,int reps,void *out) {
    switch(a) {
        case 0: return dispatch<0,D,Row>(tile,mode,reps,out);
        case 1: return dispatch<1,D,Row>(tile,mode,reps,out);
        case 2: return dispatch<2,D,Row>(tile,mode,reps,out);
        case 3: return dispatch<3,D,Row>(tile,mode,reps,out);
        default: return -1;
    }
}
} // namespace

extern "C" int initialize(const Word *fp,const Word *tags,int *v) {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,0));
    if(prop.major!=8 || prop.minor!=6 || prop.warpSize!=32) return -1;
    v[0]=prop.multiProcessorCount; v[1]=prop.maxThreadsPerMultiProcessor;
    v[2]=prop.sharedMemPerMultiprocessor; v[3]=prop.sharedMemPerBlockOptin;
    CHECK(cudaRuntimeGetVersion(v+4));
    const size_t size=8ULL*H*MAX_N*MAX_D;
    CHECK(cudaMalloc(&data.cache,size)); CHECK(cudaMalloc(&data.tags,size));
    CHECK(cudaMemcpy(data.cache,fp,size,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(data.tags,tags,size,cudaMemcpyHostToDevice));
    CHECK(cudaMalloc(&data.dump,8*H*MAX_K*MAX_D));
    CHECK(cudaMalloc(&data.id,4*MAX_K)); CHECK(cudaMalloc(&data.mask,4*MAX_K));
    CHECK(cudaMalloc(&data.q,4*B*H*4*MAX_D)); CHECK(cudaMalloc(&data.out,4*B*H*4*MAX_D));
    CHECK(cudaEventCreate(&startEvent)); CHECK(cudaEventCreate(&stopEvent));
    return 0;
}

extern "C" int prepare(int n,int k,int g,int d,const int *ids,const int *mask,const float *q) {
    if(n<k || n>MAX_N || k<=0 || k>MAX_K || k%32 || (g!=2 && g!=4) || (d!=64 && d!=128)) return -1;
    for(int i=0;i<k;i++)
        if(ids[i]<0 || ids[i]>=n || (i && ids[i-1]>=ids[i]) || mask[i]<=0 || mask[i]>=(1<<g)) return -2;
    data.n=n; data.k=k; data.g=g;
    CHECK(cudaMemcpy(data.id,ids,4*k,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(data.mask,mask,4*k,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(data.q,q,4*B*H*g*d,cudaMemcpyHostToDevice));
    return 0;
}
extern "C" int launch(int a,int d,int row,int tile,int mode,int reps,void *out) {
    if(tile<32 || tile%32 || (a!=3 && tile!=32) || 8*tile*d>65536 || reps<1 || reps>10000) return -1;
    if(d==64) return row ? byLayout<64,true>(a,tile,mode,reps,out) : byLayout<64,false>(a,tile,mode,reps,out);
    if(d==128) return row ? byLayout<128,true>(a,tile,mode,reps,out) : byLayout<128,false>(a,tile,mode,reps,out);
    return -2;
}
extern "C" int release() {
    CHECK(cudaEventDestroy(startEvent)); CHECK(cudaEventDestroy(stopEvent));
    for (void *p : {static_cast<void*>(data.cache),static_cast<void*>(data.tags),
                    static_cast<void*>(data.id),static_cast<void*>(data.mask),
                    static_cast<void*>(data.q),static_cast<void*>(data.out),static_cast<void*>(data.dump)})
        CHECK(cudaFree(p));
    CHECK(cudaDeviceReset());
    return 0;
}
