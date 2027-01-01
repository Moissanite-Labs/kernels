// Real SM_86 CUDA 32-Bank Shared-Memory Bank-Conflict Benchmark
// Compares 6 swizzle maps across 6 warp access patterns on 32x32 uint32_t tiles:
//   Modes:
//     0 = none        : phys_c = c
//     1 = xor         : phys_c = c ^ r
//     2 = affine_3r   : phys_c = (c + 3 * r) & 31
//     3 = rol1        : phys_c = (c + rol5(r, 1)) & 31
//     4 = rol2        : phys_c = (c + rol5(r, 2)) & 31
//     5 = rol3        : phys_c = (c + rol5(r, 3)) & 31
//   Patterns (32 threads = 1 warp, lane t in 0..31):
//     0 = row         : (r = off,                   c = t)
//     1 = col         : (r = t,                     c = off)
//     2 = diag        : (r = t,                     c = (t - off) & 31)
//     3 = anti        : (r = t,                     c = (off - t) & 31)
//     4 = tile_8x4    : (r = (off + (t >> 2)) & 31, c = ((off * 3) + (t & 3)) & 31)
//     5 = tile_4x8    : (r = (off + (t >> 3)) & 31, c = ((off * 5) + (t & 7)) & 31)
//
// Measures TWO independent hardware metrics per (mode, pattern):
//   (A) Isolated single-warp clock64() cycles/load on precomputed worst-case
//       offset (using volatile ld.shared.u32 PTX to expose true hardware bank-
//       conflict replay cycles without compiler hoisting!).
//   (B) Full-GPU multi-CTA live-address throughput (clock64() & wall-time GB/s
//       across all 32 offsets with live swizzle address calculation included!).
// Also verifies 100% bit-exact output parity on every (mode, pattern, offset, lane).

#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t rol5(uint32_t r, int s) {
    r &= 31u;
    return ((r << s) | (r >> (5 - s))) & 31u;
}

template <int MODE>
__device__ __forceinline__ uint32_t swizzle_col(uint32_t r, uint32_t c) {
    if constexpr (MODE == 0) {
        return c & 31u;
    } else if constexpr (MODE == 1) {
        return (c ^ r) & 31u;
    } else if constexpr (MODE == 2) {
        return (c + 3u * r) & 31u;
    } else if constexpr (MODE == 3) {
        return (c + rol5(r, 1)) & 31u;
    } else if constexpr (MODE == 4) {
        return (c + rol5(r, 2)) & 31u;
    } else {
        return (c + rol5(r, 3)) & 31u;
    }
}

__device__ __forceinline__ uint32_t ref_val(uint32_t r, uint32_t c) {
    return ((r * 37u + c * 101u + 17u) ^ 0xA5A5u);
}

template <int PAT>
__device__ __forceinline__ void pattern_rc(uint32_t t, uint32_t off, uint32_t& r, uint32_t& c) {
    if constexpr (PAT == 0) {
        r = off & 31u;
        c = t;
    } else if constexpr (PAT == 1) {
        r = t;
        c = off & 31u;
    } else if constexpr (PAT == 2) {
        r = t;
        c = (t - off) & 31u;
    } else if constexpr (PAT == 3) {
        r = t;
        c = (off - t) & 31u;
    } else if constexpr (PAT == 4) {
        // 8 rows x 4 cols sub-tile (worst offset off=0 is origin window!)
        r = (off + (t >> 2)) & 31u;
        c = (off + (t & 3u)) & 31u;
    } else {
        // 4 rows x 8 cols sub-tile
        r = (off + (t >> 3)) & 31u;
        c = (off + (t & 7u)) & 31u;
    }
}

__device__ __forceinline__ uint32_t ld_shared_volatile(uint32_t smem_addr) {
    uint32_t val;
    asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(val) : "r"(smem_addr) : "memory");
    return val;
}

__device__ __forceinline__ uint64_t read_clock64_fenced() {
    uint64_t clk;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(clk) :: "memory");
    return clk;
}

// Kernel A: Exactness verification + Isolated-warp clock64() replay cycles/load
// Runs 1 warp (32 threads) on caller-specified offset `target_off` (e.g. exact
// worst-case offset per (mode, pattern) OR aligned off=0 tile!).
template <int MODE, int PAT>
__global__ void smem_verify_and_clock_kernel(
    uint64_t* __restrict__ out_cycles,
    uint32_t* __restrict__ out_errors,
    uint32_t* __restrict__ out_sink,
    int iters,
    uint32_t target_off,
    uint32_t zero_mask
) {
    __shared__ uint32_t smem[32][32];
    uint32_t t = threadIdx.x;

    // 1. Populate 32x32 logical tile into swizzled shared memory
    for (uint32_t r = 0; r < 32u; ++r) {
        uint32_t pc = swizzle_col<MODE>(r, t);
        smem[r][pc] = ref_val(r, t);
    }
    __syncthreads();

    // 2. Full exactness check across ALL 32 offsets x 32 lanes = 1,024 reads
    uint32_t errs = 0u;
    for (uint32_t off = 0; off < 32u; ++off) {
        uint32_t r, c;
        pattern_rc<PAT>(t, off, r, c);
        uint32_t got = smem[r][swizzle_col<MODE>(r, c)];
        if (got != ref_val(r, c)) {
            errs += 1u;
        }
    }
    // Warp-reduce errors
    for (int d = 16; d >= 1; d >>= 1) {
        errs += __shfl_xor_sync(0xFFFFFFFFu, errs, d);
    }

    // 3. Precompute shared-memory byte address for caller-specified offset
    uint32_t r0, c0;
    pattern_rc<PAT>(t, target_off, r0, c0);
    uint32_t pc0 = swizzle_col<MODE>(r0, c0);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[r0][pc0]));

    // Warmup
    uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    for (int i = 0; i < 8; ++i) {
        acc0 += ld_shared_volatile(addr);
    }
    __syncthreads();

    // Timed throughput loop: 16 back-to-back volatile ld.volatile.shared.u32 per iter
    // (exposes exact SM_86 bank-conflict replay serialization cycles per warp load!)
    // Runtime-zero `zero_mask` prevents ptxas from folding `addr` across iterations
    // without introducing a per-load serial latency chain inside the 16-load burst!
    uint64_t t0 = read_clock64_fenced();
    for (int i = 0; i < iters; ++i) {
        uint32_t a = addr + (acc0 & zero_mask);
        acc0 += ld_shared_volatile(a);
        acc1 += ld_shared_volatile(a);
        acc2 += ld_shared_volatile(a);
        acc3 += ld_shared_volatile(a);
        acc0 += ld_shared_volatile(a);
        acc1 += ld_shared_volatile(a);
        acc2 += ld_shared_volatile(a);
        acc3 += ld_shared_volatile(a);
        acc0 += ld_shared_volatile(a);
        acc1 += ld_shared_volatile(a);
        acc2 += ld_shared_volatile(a);
        acc3 += ld_shared_volatile(a);
        acc0 += ld_shared_volatile(a);
        acc1 += ld_shared_volatile(a);
        acc2 += ld_shared_volatile(a);
        acc3 += ld_shared_volatile(a);
    }
    // Force full register scoreboard completion of all 4 accumulators before clock64()!
    uint32_t fold = acc0 ^ acc1 ^ acc2 ^ acc3;
    if ((fold & zero_mask) != 0u) {
        out_sink[t] = fold;
    }
    __syncthreads();
    uint64_t t1 = read_clock64_fenced();

    if (t == 0u) {
        out_cycles[0] = t1 - t0;
        out_errors[0] = errs;
    }
    out_sink[t] = fold;
}

// Kernel B: Multi-CTA Full-GPU Live-Address Shared-Memory Bandwidth Benchmark
// Sweeps ALL 32 offsets with live swizzle math INSIDE the timed loop (zero precomputation!)
template <int MODE, int PAT>
__global__ void smem_live_bw_kernel(uint32_t* __restrict__ out_sink, int sweeps) {
    __shared__ uint32_t smem[32][32];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;

    // Populate smem cooperatively (128 threads = 4 warps/CTA)
    for (uint32_t r = tid >> 5; r < 32u; r += 4u) {
        smem[r][swizzle_col<MODE>(r, lane)] = ref_val(r, lane);
    }
    __syncthreads();

    uint32_t acc = 0u;
    for (int sw = 0; sw < sweeps; ++sw) {
        #pragma unroll 8
        for (uint32_t off = 0u; off < 32u; ++off) {
            uint32_t r, c;
            pattern_rc<PAT>(lane, off, r, c);
            uint32_t pc = swizzle_col<MODE>(r, c);
            uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem[r][pc]));
            acc += ld_shared_volatile(addr);
        }
    }
    if (tid == 0u) {
        out_sink[blockIdx.x] = acc;
    }
}

template <int MODE>
static void dispatch_pat_clock(int pat, uint64_t* cyc, uint32_t* err, uint32_t* sink, int iters, uint32_t target_off, uint32_t zero_mask, cudaStream_t s) {
    switch (pat) {
        case 0: smem_verify_and_clock_kernel<MODE, 0><<<1, 32, 0, s>>>(cyc, err, sink, iters, target_off, zero_mask); break;
        case 1: smem_verify_and_clock_kernel<MODE, 1><<<1, 32, 0, s>>>(cyc, err, sink, iters, target_off, zero_mask); break;
        case 2: smem_verify_and_clock_kernel<MODE, 2><<<1, 32, 0, s>>>(cyc, err, sink, iters, target_off, zero_mask); break;
        case 3: smem_verify_and_clock_kernel<MODE, 3><<<1, 32, 0, s>>>(cyc, err, sink, iters, target_off, zero_mask); break;
        case 4: smem_verify_and_clock_kernel<MODE, 4><<<1, 32, 0, s>>>(cyc, err, sink, iters, target_off, zero_mask); break;
        case 5: smem_verify_and_clock_kernel<MODE, 5><<<1, 32, 0, s>>>(cyc, err, sink, iters, target_off, zero_mask); break;
    }
}

template <int MODE>
static void dispatch_pat_bw(int pat, uint32_t* sink, int blocks, int sweeps, cudaStream_t s) {
    switch (pat) {
        case 0: smem_live_bw_kernel<MODE, 0><<<blocks, 128, 0, s>>>(sink, sweeps); break;
        case 1: smem_live_bw_kernel<MODE, 1><<<blocks, 128, 0, s>>>(sink, sweeps); break;
        case 2: smem_live_bw_kernel<MODE, 2><<<blocks, 128, 0, s>>>(sink, sweeps); break;
        case 3: smem_live_bw_kernel<MODE, 3><<<blocks, 128, 0, s>>>(sink, sweeps); break;
        case 4: smem_live_bw_kernel<MODE, 4><<<blocks, 128, 0, s>>>(sink, sweeps); break;
        case 5: smem_live_bw_kernel<MODE, 5><<<blocks, 128, 0, s>>>(sink, sweeps); break;
    }
}

extern "C" void launch_smem_clock(
    int mode, int pat, uint64_t* cyc, uint32_t* err, uint32_t* sink, int iters, uint32_t target_off, uint32_t zero_mask, cudaStream_t s
) {
    switch (mode) {
        case 0: dispatch_pat_clock<0>(pat, cyc, err, sink, iters, target_off, zero_mask, s); break;
        case 1: dispatch_pat_clock<1>(pat, cyc, err, sink, iters, target_off, zero_mask, s); break;
        case 2: dispatch_pat_clock<2>(pat, cyc, err, sink, iters, target_off, zero_mask, s); break;
        case 3: dispatch_pat_clock<3>(pat, cyc, err, sink, iters, target_off, zero_mask, s); break;
        case 4: dispatch_pat_clock<4>(pat, cyc, err, sink, iters, target_off, zero_mask, s); break;
        case 5: dispatch_pat_clock<5>(pat, cyc, err, sink, iters, target_off, zero_mask, s); break;
    }
}

extern "C" void launch_smem_live_bw(
    int mode, int pat, uint32_t* sink, int blocks, int sweeps, cudaStream_t s
) {
    switch (mode) {
        case 0: dispatch_pat_bw<0>(pat, sink, blocks, sweeps, s); break;
        case 1: dispatch_pat_bw<1>(pat, sink, blocks, sweeps, s); break;
        case 2: dispatch_pat_bw<2>(pat, sink, blocks, sweeps, s); break;
        case 3: dispatch_pat_bw<3>(pat, sink, blocks, sweeps, s); break;
        case 4: dispatch_pat_bw<4>(pat, sink, blocks, sweeps, s); break;
        case 5: dispatch_pat_bw<5>(pat, sink, blocks, sweeps, s); break;
    }
}
