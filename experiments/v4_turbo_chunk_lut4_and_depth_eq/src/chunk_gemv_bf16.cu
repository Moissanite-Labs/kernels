#ifdef UNIFORM_TREE
#include "uniform.cuh"
#else
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
using bf=__nv_bfloat16;
using sz=std::size_t;

// Each lane accumulates one residue modulo 32, then the warp folds
// the lane sums from the high bit to the low bit.
template<unsigned W>
__global__ void down(const bf* x,const bf* w,bf* out) {
    const unsigned lane=threadIdx.x%32, row=blockIdx.x*4+threadIdx.x/32;
    float a[W]={};
    for(unsigned i=lane;i<3072;i+=32) {
        const float v=float(w[row*3072+i]);
        #pragma unroll
        for(unsigned t=0;t<W;++t) a[t]=__fmaf_rn(v,float(x[t*3072+i]),a[t]);
    }
    #pragma unroll
    for(unsigned t=0;t<W;++t) {
        #pragma unroll
        for(int bit=16;bit>0;bit/=2)
            a[t]=__fadd_rn(a[t],__shfl_down_sync(0xffffffffu,a[t],bit));
        if(!lane)out[t*256+row]=__float2bfloat16_rn(a[t]);
    }
}

// The scalar reference uses a tensor core on this shape. Each warp
// visits K in consecutive tiles and masks the unused output columns.
template<unsigned W>
__global__ void up(const unsigned* x,const unsigned* w,bf* out) {
    const unsigned lane=threadIdx.x%32, group=lane/4, pair=lane%4;
    const unsigned row=blockIdx.x*16+group;
    float a=0,b=0,c=0,d=0;
    #pragma unroll
    for(unsigned j=pair;j<128;j+=8) {
        const unsigned i=row*128+j;
        const unsigned v=(group<W?group:0)*128+j;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(a),"+f"(b),"+f"(c),"+f"(d)
                     : "r"(w[i]),"r"(w[i+1024]),"r"(w[i+4]),"r"(w[i+1028]),
                       "r"(x[v]),"r"(x[v+4]));
    }
    const unsigned t=2*pair;
    if(t<W) {
        out[t*3072+row]=__float2bfloat16_rn(a);
        out[t*3072+row+8]=__float2bfloat16_rn(c);
    }
    if(t+1<W) {
        out[(t+1)*3072+row]=__float2bfloat16_rn(b);
        out[(t+1)*3072+row+8]=__float2bfloat16_rn(d);
    }
}

// Separate 512-column sums in 16 lanes, then combine lanes in order.
template<unsigned W>
__global__ void update(const bf* x,const bf* w,const bf* bias,bf* out) {
    const unsigned lane=threadIdx.x%16,row=blockIdx.x*8+threadIdx.x/16;
    float a[W]={};
    for(unsigned j=0;j<3072;j+=512) {
        float part[W]={};
        for(unsigned k=0;k<512;k+=16) {
            const unsigned i=j+k+lane;
            const float v=float(w[row*3072+i]);
            #pragma unroll
            for(unsigned t=0;t<W;++t)
                part[t]=__fmaf_rn(v,float(x[t*3072+i]),part[t]);
        }
        #pragma unroll
        for(unsigned t=0;t<W;++t) a[t]=__fadd_rn(a[t],part[t]);
    }
    #pragma unroll
    for(unsigned t=0;t<W;++t) {
        float z=a[t];
        #pragma unroll
        for(int i=1;i<16;++i) z=__fadd_rn(z,__shfl_sync(0xffffffffu,a[t],i,16));
        if(!lane) out[t*3072+row]=__float2bfloat16_rn(__fadd_rn(z,float(bias[row])));
    }
}

extern "C" int gemv(const bf* x,const bf* w,const bf* bias,bf* out,
                     sz n,sz k,int count,cudaStream_t stream) {
    if(!x||!w||!out) return -1;
#define LAUNCH(T) case T: \
    if(n==256&&k==3072&&!bias)down<T><<<64,128,0,stream>>>(x,w,out); \
    else if(n==3072&&k==256&&!bias)up<T><<<192,32,0,stream>>>(reinterpret_cast<const unsigned*>(x),reinterpret_cast<const unsigned*>(w),out); \
    else if(n==3072&&k==3072&&bias)update<T><<<384,128,0,stream>>>(x,w,bias,out); \
    else return -3; break
    switch(count) {
        LAUNCH(1);
        LAUNCH(4);
        LAUNCH(6);
        LAUNCH(8);
        default: return -2;
    }
    return static_cast<int>(cudaGetLastError());
}
#endif
extern "C" int kernels(cudaGraph_t graph) {
    sz n=0;
    if(cudaGraphGetNodes(graph,nullptr,&n)!=cudaSuccess) return -1;
    cudaGraphNode_t* nodes=new cudaGraphNode_t[n];
    if(cudaGraphGetNodes(graph,nodes,&n)!=cudaSuccess) { delete[] nodes; return -2; }
    int found=0;
    for(sz j=0;j<n;++j) {
        cudaGraphNodeType kind;
        if(cudaGraphNodeGetType(nodes[j],&kind)!=cudaSuccess) { delete[] nodes; return -3; }
        if(kind==cudaGraphNodeTypeKernel) ++found;
    }
    delete[] nodes;
    return found;
}
