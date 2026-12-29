#pragma once
#include <cuda_runtime.h>
using U = unsigned;
using Tick = unsigned long long;
struct Result { Tick cycles; U check[4][32]; };
struct Entry { const void* fn; int n, read, sink; };

// One warp owns a ring. Lane l copies and consumes the same four 16-byte vectors.
// Independent stripes avoid a serial multiply/add chain on the critical path.
template<int R, int W> struct Warp {
    const uint4* src;
    U base, acc[4];
    __device__ __forceinline__ Warp(const uint4* in, uint4* smem)
        : src(in+threadIdx.x), base(U(__cvta_generic_to_shared(smem+threadIdx.x))),
          acc{1,2,3,4} {}
    __device__ __forceinline__ Tick start() {
        __syncwarp();
        Tick t;
        asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory");
        return t;
    }
    template<int I,int Slot> __device__ __forceinline__ void read() {
        #pragma unroll
        for (int j=0;j<R;++j)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                :: "r"(base+512*(4*Slot+j)), "l"(src+32*(4*I+j)) : "memory");
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    template<int K> __device__ __forceinline__ void wait() {
        static_assert(K>=0 && K<=7);
        asm volatile("cp.async.wait_group %0;" :: "n"(K) : "memory");
    }
    template<int Slot> __device__ __forceinline__ void sink() {
        #pragma unroll
        for (int j=0;j<W;++j) {
            uint4 v;
            asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
                : "r"(base+512*(4*Slot+j)) : "memory");
            acc[j] = 33u*acc[j] + v.x;
        }
    }
    __device__ __forceinline__ void finish(Result* out,Tick t) {
        U dep = acc[0] | (W>=2 ? acc[1] : 0u) | (W>=3 ? acc[2] : 0u) | (W>=4 ? acc[3] : 0u);
        Tick end;
        asm volatile("{ .reg .pred p; setp.ne.u32 p,%1,0; @!p trap; mov.u64 %0, %%clock64; }"
            : "=l"(end) : "r"(dep) : "memory");
        #pragma unroll
        for(int j=0;j<4;++j) out->check[j][threadIdx.x]=acc[j];
        if(!threadIdx.x) out->cycles=end-t;
    }
};
