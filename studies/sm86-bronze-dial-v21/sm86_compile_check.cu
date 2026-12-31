// Compile-only check, never executed. Self-contained: no file outside this directory is needed.
#include "branchless_ptx_synth.hpp"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error cp.async needs sm_80 or later
#endif
template <int TileBytes> struct Copy {
    static constexpr int Rows = TileBytes / 512;      // one LDGSTS.128 per warp moves 512 bytes
    const uint4* src; uint4* ring; int lane; uint4 acc;
    template <int I, int S> __device__ __forceinline__ void read() {
        for_rows<0>([&](int r) { const uint4* s = src + (I * Rows + r) * 32 + lane; uint4* d = ring + (S * Rows + r) * 32 + lane;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(unsigned(__cvta_generic_to_shared(d))), "l"(s) : "memory"); });
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    template <int K> __device__ __forceinline__ void wait() { static_assert(K >= 0 && K < 8); asm volatile("cp.async.wait_group %0;" :: "n"(K) : "memory"); }
    template <int S> __device__ __forceinline__ void sink() {
        for_rows<0>([&](int r) { uint4 v;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(unsigned(__cvta_generic_to_shared(ring + (S * Rows + r) * 32 + lane))) : "memory");
            acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w; });
    }
    template <int R, class F> __device__ __forceinline__ void for_rows(F f) { if constexpr (R < Rows) { f(R); for_rows<R + 1>(f); } }
};
template <class S, int TileBytes> __device__ __forceinline__ void run(const uint4* src, uint4* out, uint4* ring) {
    Copy<TileBytes> v{src, ring, int(threadIdx.x & 31), {0, 0, 0, 0}};
    bronze::emit<S>(v);
    out[threadIdx.x] = v.acc;
}
using K2048 = bronze::AutoLag<64, 16, 2048>;          // depth 6
using K512 = bronze::AutoLag<64, 16, 512>;            // depth 8, the credit limit
static_assert(K2048::depth == 6 && K512::depth == 8);
extern "C" __global__ void lag_2048(const uint4* src, uint4* out) { __shared__ uint4 ring[K2048::smem_bytes / 16]; run<K2048, 2048>(src, out, ring); }
extern "C" __global__ void lag_512(const uint4* src, uint4* out) { __shared__ uint4 ring[K512::smem_bytes / 16]; run<K512, 512>(src, out, ring); }
// 32x32 transpose: each lane writes one swizzled row slot and reads one swizzled column slot. Every access is a conflict-free warp.
extern "C" __global__ void transpose32(const unsigned* in, unsigned* out) {
    __shared__ unsigned t[1024];
    const unsigned lane = threadIdx.x & 31;
    for (unsigned r = 0; r < 32; ++r) t[bronze::swizzled_smem_word(r, lane)] = in[r * 32 + lane];
    __syncthreads();
    for (unsigned c = 0; c < 32; ++c) out[c * 32 + lane] = t[bronze::swizzled_smem_word(lane, c)];
}
