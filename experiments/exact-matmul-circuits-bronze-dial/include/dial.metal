#ifndef MATMUL_DIAL_METAL
#define MATMUL_DIAL_METAL
#include <metal_stdlib>
using namespace metal;
// Exactly one 32-lane SIMD group per threadgroup. Input already prepacked.
// Optional MATMUL_DIAL_EVENT is an SDK/provider type with collective
// .async_copy(threadgroup uint*, device const uint*, uint) and static wait.
// The default uses ordinary MSL device reads and a register staging array.
namespace msl44 {
template<uint W,uint S>
inline uint word(uint x,uint phase){
    return (x&~31u) | ((x+S*(x/(W<32?32:W))+phase)&31u);
}
template<uint R,uint N,uint S>
inline void consume(threadgroup const uint* tile,device const char* a,
                    constant const char* lut,device int* out,uint phase,uint lane){
    for(uint base=0;base<R;base+=32)for(uint j=0;j<N/8;++j){
        uint r=base+lane;
        uint w=r<R?tile[word<N/8,S>(r*(N/8)+j,phase)]:0;
        int x=r<R?int(a[r]):0;
        for(uint b=0;b<8;b++){
            int z=simd_sum(x*int(lut[(w>>(4*b))&15]));
            if(lane==0)out[8*j+b]+=z;
        }
    }
}
template<uint R,uint N,uint S>
inline void run(threadgroup uint* slots,device const uint* src,
                device const uint* phases,device const char* a,
                constant const char* lut,device int* out,uint tiles,uint lane){
    constexpr uint Words=R*(N/8);
    if(lane==0)for(uint j=0;j<N;j++)out[j]=0;
    if(!tiles)return;
#ifdef MATMUL_DIAL_EVENT
    MATMUL_DIAL_EVENT pending;
    pending.async_copy(slots,src,Words);
#else
    for(uint x=lane;x<Words;x+=32)slots[x]=src[x];
    uint nextTile[Words/32];
#endif
    for(uint t=0;t<tiles;t++){
#ifdef MATMUL_DIAL_EVENT
        MATMUL_DIAL_EVENT::wait(1,&pending);
#endif
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup uint* dest=slots+((t+1)&1)*Words;
        if(t+1<tiles){
#ifdef MATMUL_DIAL_EVENT
            pending.async_copy(dest,src+(t+1)*Words,Words);
#else
            for(uint x=lane;x<Words;x+=32)nextTile[x/32]=src[(t+1)*Words+x];
#endif
        }
        consume<R,N,S>(slots+(t&1)*Words,a+t*R,lut,out,phases[t],lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#ifndef MATMUL_DIAL_EVENT
        if(t+1<tiles)for(uint x=lane;x<Words;x+=32)dest[x]=nextTile[x/32];
#endif
    }
}
}
// One threadgroup per output row. Change R,N and the allocation together.
kernel void matmul_dial_int4(device const char* a [[buffer(0)]],
                         device const uint* src [[buffer(1)]],
                         device const uint* phases [[buffer(2)]],
                         constant const char* lut [[buffer(3)]],
                         constant uint& tiles [[buffer(4)]],
                         device int* out [[buffer(5)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint3 pos [[threadgroup_position_in_grid]]){
    threadgroup uint slots[2*32*4];
    msl44::run<32,32,13>(slots,src,phases,a+pos.x*tiles*32,lut,out+pos.x*32,tiles,lane);
}
#endif
