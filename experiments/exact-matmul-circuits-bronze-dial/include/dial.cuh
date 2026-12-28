#pragma once
// sm_80 or later. Launch exactly one 32-thread warp per block.
// src contains prepacked physical panels from dial44::packTile (stride S).
namespace cuda44 {
template<unsigned W,unsigned S=13>
__device__ __forceinline__ unsigned word(unsigned x,unsigned phase){
    static_assert(W && (W<32 ? 32%W==0 : W%32==0) && S<32 && S%2,"bad layout");
    return (x&~31u) | ((x+S*(x/(W<32?32:W))+phase)&31u);
}
__device__ __forceinline__ void copyWord(unsigned* dst,const unsigned* src){
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(addr),"l"(src) : "memory");
}
template<unsigned Words>
__device__ __forceinline__ void fetch(unsigned* dst,const unsigned* src){
    static_assert(Words>0 && Words%32==0,"whole panels required");
    for(unsigned base=0;base<Words;base+=256){
        asm volatile("cp.async.wait_group 7;" ::: "memory");
        #pragma unroll
        for(unsigned i=0;i<8;i++){
            unsigned x=base+i*32+threadIdx.x;
            if(x<Words)copyWord(dst+x,src+x);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
}
// body(t, tile, phase) must be warp-converged and finish all shared reads
// before returning. Each lane waits for its copies before the warp barrier.
template<unsigned Words,class Body>
__device__ __forceinline__ void run(unsigned* slots,const unsigned* src,
        const unsigned* phases,unsigned tiles,Body body){
    if(!tiles)return;
    fetch<Words>(slots,src);
    for(unsigned t=0;t<tiles;t++){
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        if(t+1<tiles)fetch<Words>(slots+((t+1)&1)*Words,src+(t+1)*Words);
        body(t,slots+(t&1)*Words,phases[t]);
        __syncwarp();
    }
}
// One output row for each block, K=tiles*R. One packed word holds 8 columns.
// Accumulate signed bytes from a caller-provided 16-entry dequant table.
template<unsigned R,unsigned N,unsigned S=13> struct Dot {
    const signed char *a,*lut;
    int* out;
    __device__ void operator()(unsigned t,const unsigned* tile,unsigned phase)const{
        unsigned l=threadIdx.x;
        for(unsigned base=0;base<R;base+=32)for(unsigned j=0;j<N/8;j++){
            unsigned r=base+l;
            unsigned w=r<R?tile[word<N/8,S>(r*(N/8)+j,phase)]:0;
            int x=r<R?a[t*R+r]:0;
            #pragma unroll
            for(int b=0;b<8;b++){
                int z=x*int(lut[(w>>(4*b))&15]);
                #pragma unroll
                for(int d=16;d;d>>=1)z+=__shfl_down_sync(0xffffffffu,z,d);
                if(!l)out[8*j+b]+=z;
            }
        }
    }
};
template<unsigned R,unsigned N,unsigned S=13>
__global__ void gemm(const signed char* a,const unsigned* packed,const signed char* lut,
                     const unsigned* phases,unsigned tiles,int* out){
    static_assert(N%8==0 && R>0,"incomplete words");
    constexpr unsigned Words=R*(N/8);
    __shared__ unsigned sm[2*Words];
    int* row=out+blockIdx.x*N;
    for(unsigned j=threadIdx.x;j<N;j+=32)row[j]=0;
    __syncwarp();
    run<Words>(sm,packed,phases,tiles,Dot<R,N,S>{a+blockIdx.x*tiles*R,lut,row});
}
}

#include "fragment.hpp"
namespace cuda44 {
// Warp IMMA path. Each block computes 16 x 32 outputs from tiles of
// 32 x 32 packed weights. A is row-major signed int8 in groups of four
// little-endian bytes per unsigned word. K must equal 32*tiles.
struct Imma32 {
    const unsigned* a;
    const signed char* lut;
    unsigned tiles;
    int (*acc)[4];
    __device__ void operator()(unsigned t,const unsigned* tile,unsigned ph)const{
        unsigned lane=threadIdx.x,ra[4];
        #pragma unroll
        for(unsigned i=0;i<4;i++)
            ra[i]=a[(frag44::aRow(lane,i)*tiles+t)*8+frag44::aWord(lane,i)];
        #pragma unroll
        for(unsigned j=0;j<4;j++){
            unsigned src=tile[word<4>(lane*4+j,ph)];
            unsigned rb[2]={0,0};
            #pragma unroll
            for(unsigned i=0;i<8;i++){
                unsigned other=__shfl_sync(0xffffffffu,src,frag44::bRow(lane,i));
                unsigned idx=(other>>(4*frag44::bCol(lane)))&15;
                rb[i/4]|=(unsigned(lut[idx])&255u)<<(8*(i%4));
            }
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(acc[j][0]),"+r"(acc[j][1]),"+r"(acc[j][2]),"+r"(acc[j][3])
                         : "r"(ra[0]),"r"(ra[1]),"r"(ra[2]),"r"(ra[3]),"r"(rb[0]),"r"(rb[1]));
        }
    }
};
template<int Variant=0> __global__ void imma(const unsigned* a,const unsigned* packed,const signed char* lut,
                            const unsigned* phases,unsigned tiles,int* out){
    __shared__ unsigned sm[256];
    int acc[4][4]={};
    run<128>(sm,packed,phases,tiles,Imma32{a+blockIdx.x*16*tiles*8,lut,tiles,acc});
    #pragma unroll
    for(unsigned j=0;j<4;j++){
        #pragma unroll
        for(unsigned i=0;i<4;i++){
            unsigned row=16*blockIdx.x+frag44::cRow(threadIdx.x,i);
            out[32*row+8*j+frag44::cCol(threadIdx.x,i)]=acc[j][i];
        }
    }
}
}
