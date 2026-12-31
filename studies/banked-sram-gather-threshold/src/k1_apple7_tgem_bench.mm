/*
 * k1_apple7_tgem_bench.mm
 *
 * Track K1 Part I (Empirical): Live Apple M1 Max (Apple7 32-core GPU) Metal TGEM
 * verification and randomized-order bank-conflict timing suite.
 *
 * Strictly separated from Part E (exact theorems). Records raw integer GPU
 * nanosecond durations and CPU cntvct_el0 ticks so exact-Fraction verifiers
 * compute median speedup ratios without floating-point rounding.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

static const uint8_t kG256[256] = {
    14, 3,30,29,24,28,10,31, 0,13,27,24,26,24,18, 7,
    30,14, 1, 1,26,30,22,13,20, 3,12,25, 3,28, 4, 0,
    29,20,25, 4,14,30, 9, 0,20, 9,31,19,12,31,22, 9,
     2,20, 4,20,27, 1, 8,20, 5,30,14, 1,24,21,26, 8,
     6,18, 4,26,16,13, 1,23, 5,30,12,22,29, 3,22,18,
     3, 6, 5,26,29, 5, 7,22,19,24,23,22, 1,21, 5,11,
    14,12, 9,20,31,20,29,15,22,23, 4, 9,16,16,21,25,
    14, 3,17, 1,19,16,22,15,29,29,23, 3,23,22,10,26,
     1, 1, 5, 7, 0,13,11,31,23,20, 0, 5,24,15, 9, 1,
    24, 3,12,19,15,10, 6,19, 1,28,14,16,20,11,12, 5,
    14, 1, 3,31,31, 3,27, 2,22,28, 0,24,31,24,25, 9,
    18,16,21,19,29, 6,27,26,24,24, 3,20,28, 0, 2,15,
     0, 8, 3,16,23,22,13,30, 8,21,25,31,19,23,25, 4,
    18,10,14, 7,23, 4, 9, 6,19, 6, 3,16, 7,13,27, 1,
     0, 4,31, 7, 4,21,15,27, 7,22,12,29,27,29,28,18,
    13, 6,14, 2,13,30, 1,25, 2,28,21,24,29, 0,29, 4
};

static inline uint64_t read_cntvct(void) {
    uint64_t v = 0;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0\n\tisb" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t f = 0;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(f));
    return f ? f : 24000000ULL;
}

static inline uint32_t cpu_map(uint32_t x, uint32_t mode) {
    uint32_t xm = x & 8191u;
    uint32_t c = xm & 31u;
    uint32_t row = xm - c;
    switch (mode) {
        case 0u: return xm;                                                                  /* linear */
        case 1u: return row | ((xm + 23u * (xm >> 5) + 31u * (xm >> 10)) & 31u);             /* old_23_31 */
        case 2u: return row + (c & 16u) + (((row % 41u) + c) & 15u);                         /* k1_41_h16 */
        case 3u: return row + (c & 24u) + (((row % 41u) + c) & 7u);                          /* k1_41_h8 */
        case 4u: return row + (c & 24u) + (((row % 66u) + c) & 7u);                          /* k1_66_h8 */
        case 5u: return row + (c & 16u) + (((row % 66u) + c) & 15u);                         /* k1_66_h16 */
        case 6u: return row | ((xm + 5u * (xm >> 5)) & 31u);                                 /* affine2d_c5 */
        case 7u: return row | ((xm + 23u * (xm >> 5)) & 31u);                                /* affine2d_c23 */
        case 8u: return row | ((xm + (uint32_t)kG256[xm >> 5]) & 31u);                       /* nonaffine_g256 */
        default: return xm;
    }
}

static inline uint32_t cpu_inv(uint32_t y, uint32_t mode) {
    uint32_t ym = y & 8191u;
    uint32_t c = ym & 31u;
    uint32_t row = ym - c;
    switch (mode) {
        case 0u: return ym;
        case 1u: {
            uint32_t shift = (23u * (ym >> 5) + 31u * (ym >> 10)) & 31u;
            return row | ((c + 32u - shift) & 31u);
        }
        case 2u: {
            uint32_t ph = (row % 41u) & 15u;
            return row + (c & 16u) + ((c + 16u - ph) & 15u);
        }
        case 3u: {
            uint32_t ph = (row % 41u) & 7u;
            return row + (c & 24u) + ((c + 8u - ph) & 7u);
        }
        case 4u: {
            uint32_t ph = (row % 66u) & 7u;
            return row + (c & 24u) + ((c + 8u - ph) & 7u);
        }
        case 5u: {
            uint32_t ph = (row % 66u) & 15u;
            return row + (c & 16u) + ((c + 16u - ph) & 15u);
        }
        case 6u: return row | ((c + 32u - ((5u * (ym >> 5)) & 31u)) & 31u);
        case 7u: return row | ((c + 32u - ((23u * (ym >> 5)) & 31u)) & 31u);
        case 8u: return row | ((c + 32u - ((uint32_t)kG256[ym >> 5] & 31u)) & 31u);
        default: return ym;
    }
}

static NSString *const kMetalSource = @R"(
#include <metal_stdlib>
using namespace metal;

constant uint MAP_MODE   [[function_constant(0)]];
constant uint INLINE_MAP [[function_constant(1)]];

kernel void p6_warmup(device float *out [[buffer(0)]],
                      constant uint &iters [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {
    float a = 1.0000001f + float(tid & 31u) * 1e-7f;
    float b = 0.9999999f;
    float c0 = 0.1f, c1 = 0.2f, c2 = 0.3f, c3 = 0.4f;
    float c4 = 0.5f, c5 = 0.6f, c6 = 0.7f, c7 = 0.8f;
    for (uint i = 0u; i < iters; ++i) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            c0 = fma(c0, a, b); c1 = fma(c1, a, b);
            c2 = fma(c2, a, b); c3 = fma(c3, a, b);
            c4 = fma(c4, a, b); c5 = fma(c5, a, b);
            c6 = fma(c6, a, b); c7 = fma(c7, a, b);
        }
    }
    if (tid < 256u) out[tid] = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
}

inline uint gpu_map(uint x, constant uchar *g256) {
    uint xm = x & 8191u;
    uint c = xm & 31u;
    uint row = xm - c;
    if (MAP_MODE == 0u) {
        return xm;
    } else if (MAP_MODE == 1u) {
        return row | ((xm + 23u * (xm >> 5) + 31u * (xm >> 10)) & 31u);
    } else if (MAP_MODE == 2u) {
        uint phase = row % 41u;
        return row + (c & 16u) + ((phase + c) & 15u);
    } else if (MAP_MODE == 3u) {
        uint phase = row % 41u;
        return row + (c & 24u) + ((phase + c) & 7u);
    } else if (MAP_MODE == 4u) {
        uint phase = row % 66u;
        return row + (c & 24u) + ((phase + c) & 7u);
    } else if (MAP_MODE == 5u) {
        uint phase = row % 66u;
        return row + (c & 16u) + ((phase + c) & 15u);
    } else if (MAP_MODE == 6u) {
        return row | ((xm + 5u * (xm >> 5)) & 31u);
    } else if (MAP_MODE == 7u) {
        return row | ((xm + 23u * (xm >> 5)) & 31u);
    } else {
        return row | ((xm + uint(g256[xm >> 5])) & 31u);
    }
}

inline uint gpu_inv(uint y, constant uchar *g256) {
    uint ym = y & 8191u;
    uint c = ym & 31u;
    uint row = ym - c;
    if (MAP_MODE == 0u) {
        return ym;
    } else if (MAP_MODE == 1u) {
        uint shift = (23u * (ym >> 5) + 31u * (ym >> 10)) & 31u;
        return row | ((c + 32u - shift) & 31u);
    } else if (MAP_MODE == 2u) {
        uint ph = (row % 41u) & 15u;
        return row + (c & 16u) + ((c + 16u - ph) & 15u);
    } else if (MAP_MODE == 3u) {
        uint ph = (row % 41u) & 7u;
        return row + (c & 24u) + ((c + 8u - ph) & 7u);
    } else if (MAP_MODE == 4u) {
        uint ph = (row % 66u) & 7u;
        return row + (c & 24u) + ((c + 8u - ph) & 7u);
    } else if (MAP_MODE == 5u) {
        uint ph = (row % 66u) & 15u;
        return row + (c & 16u) + ((c + 16u - ph) & 15u);
    } else if (MAP_MODE == 6u) {
        return row | ((c + 32u - ((5u * (ym >> 5)) & 31u)) & 31u);
    } else if (MAP_MODE == 7u) {
        return row | ((c + 32u - ((23u * (ym >> 5)) & 31u)) & 31u);
    } else {
        return row | ((c + 32u - (uint(g256[ym >> 5]) & 31u)) & 31u);
    }
}

kernel void verify_map_gpu(device uint *fwd_out [[buffer(0)]],
                           device uint *inv_out [[buffer(1)]],
                           constant uchar *g256 [[buffer(2)]],
                           constant uint &count [[buffer(3)]],
                           uint tid [[thread_position_in_grid]]) {
    if (tid >= count) return;
    uint y = gpu_map(tid, g256);
    uint x2 = gpu_inv(y, g256);
    fwd_out[tid] = y;
    inv_out[tid] = x2;
}

/*
 * Confound-free ILP-4 scalar TGEM microbenchmark.
 * Each lane owns logical address lane_addrs[lane].
 * Four non-contiguous bank-preserving copies live at +0, +2048, +4096, +6144
 * (all multiples of 32 words, preventing uint4 load merging while keeping
 * exact bank assignment invariant).
 */
kernel void bench_tgem_gather(device const uint *init_data [[buffer(0)]],
                              device const uint *lane_addrs [[buffer(1)]],
                              constant uchar *g256 [[buffer(2)]],
                              device uint *out [[buffer(3)]],
                              constant uint &iters [[buffer(4)]],
                              constant uint &zero_mask [[buffer(5)]],
                              uint tid [[thread_position_in_grid]],
                              uint ltid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint smem[8192];
    for (uint i = ltid; i < 8192u; i += 256u) {
        smem[i] = init_data[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lx = lane_addrs[lane];
    uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;

    if (INLINE_MAP == 0u) {
        uint px = gpu_map(lx, g256);
        uint p0 = px & 8191u;
        uint p1 = (px + 2048u) & 8191u;
        uint p2 = (px + 4096u) & 8191u;
        uint p3 = (px + 6144u) & 8191u;
        for (uint it = 0u; it < iters; ++it) {
            uint hi = (it & 1u) << 5;
            a0 ^= smem[(p0 + hi) & 8191u];
            a1 ^= smem[(p1 + hi) & 8191u];
            a2 ^= smem[(p2 + hi) & 8191u];
            a3 ^= smem[(p3 + hi) & 8191u];
        }
    } else {
        /* Runtime zero_mask prevents loop hoisting of gpu_map while keeping x0 == lx exact */
        for (uint it = 0u; it < iters; ++it) {
            uint hi = (it & 1u) << 5;
            uint x0 = (lx + ((a0 ^ it) & zero_mask)) & 8191u;
            uint px = gpu_map(x0, g256);
            a0 ^= smem[(px + hi) & 8191u];
            a1 ^= smem[(px + 2048u + hi) & 8191u];
            a2 ^= smem[(px + 4096u + hi) & 8191u];
            a3 ^= smem[(px + 6144u + hi) & 8191u];
        }
    }

    if (tid < 256u) {
        out[tid] = a0 ^ a1 ^ a2 ^ a3;
    }
}
)";

struct BenchCase {
    std::string id;
    std::string group;
    std::string layout_name;
    uint32_t map_mode;
    uint32_t inline_map;
    std::array<uint32_t, 32> logical_addrs;
    uint32_t exact_max_conflict;
    uint32_t distinct_banks;
    std::vector<uint64_t> gpu_ns;
    std::vector<uint64_t> cpu_ticks;
};

static bool check_cb(id<MTLCommandBuffer> cb, const char *label) {
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError *e = [cb error];
        std::fprintf(stderr, "ERROR: Metal CB failed (%s): status=%ld err=%s\n",
                     label, (long)[cb status], e ? [[e localizedDescription] UTF8String] : "nil");
        return false;
    }
    return true;
}

static std::pair<uint32_t, uint32_t> analyze_conflict(const std::array<uint32_t, 32> &addrs, uint32_t mode) {
    uint32_t counts[32] = {0};
    for (uint32_t i = 0; i < 32; ++i) {
        uint32_t p = cpu_map(addrs[i], mode);
        counts[p & 31u]++;
    }
    uint32_t mx = 0, nb = 0;
    for (uint32_t b = 0; b < 32; ++b) {
        if (counts[b] > mx) mx = counts[b];
        if (counts[b] > 0) nb++;
    }
    return {mx, nb};
}

static std::array<uint32_t, 32> make_stride(uint32_t base, uint32_t stride, uint32_t mod_mask) {
    std::array<uint32_t, 32> a{};
    for (uint32_t i = 0; i < 32; ++i) {
        uint32_t x = base + i * stride;
        a[i] = mod_mask ? (x & mod_mask) : x;
    }
    return a;
}

static uint64_t median_u64(std::vector<uint64_t> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static bool write_checked(const std::string &path, const std::string &content) {
    if (path == "/dev/null") {
        std::fprintf(stderr, "ERROR: refusing /dev/null output path\n");
        return false;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        std::fprintf(stderr, "ERROR: cannot open %s for writing\n", path.c_str());
        return false;
    }
    ofs.write(content.data(), (std::streamsize)content.size());
    ofs.flush();
    if (!ofs.good()) {
        std::fprintf(stderr, "ERROR: write failure on %s\n", path.c_str());
        return false;
    }
    ofs.close();
    return !ofs.fail();
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string out_json = "data/part_i_apple7_metal.json";
        std::string out_csv = "data/part_i_apple7_metal.csv";
        uint32_t trials = 7;
        uint32_t iters = 10000;
        uint64_t seed = 20261227ULL;

        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--out-json" && i + 1 < argc) {
                out_json = argv[++i];
            } else if (arg == "--out-csv" && i + 1 < argc) {
                out_csv = argv[++i];
            } else if (arg == "--trials" && i + 1 < argc) {
                long v = std::strtol(argv[++i], nullptr, 10);
                if (v < 1 || v > 25) { std::fprintf(stderr, "ERROR: --trials out of range [1..25]\n"); return 2; }
                trials = (uint32_t)v;
            } else if (arg == "--iters" && i + 1 < argc) {
                long v = std::strtol(argv[++i], nullptr, 10);
                if (v < 100 || v > 50000) { std::fprintf(stderr, "ERROR: --iters out of range [100..50000]\n"); return 2; }
                iters = (uint32_t)v;
            } else if (arg == "--seed" && i + 1 < argc) {
                seed = std::strtoull(argv[++i], nullptr, 10);
            } else {
                std::fprintf(stderr, "Usage: %s [--out-json P] [--out-csv P] [--trials 1..25] [--iters 100..50000] [--seed U64]\n", argv[0]);
                return 2;
            }
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "ERROR: No Metal device found\n");
            return 1;
        }
        std::string dev_name = [[dev name] UTF8String];
        uint64_t cntfrq = read_cntfrq();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) { std::fprintf(stderr, "ERROR: Cannot create command queue\n"); return 1; }

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalSource options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "ERROR: Metal compile failed: %s\n", err ? [[err localizedDescription] UTF8String] : "nil");
            return 1;
        }

        id<MTLBuffer> g256_buf = [dev newBufferWithBytes:kG256 length:256 options:MTLResourceStorageModeShared];
        std::vector<uint32_t> init_host(8192);
        for (uint32_t i = 0; i < 8192; ++i) init_host[i] = (i * 2654435761u) ^ 0xA5A55A5Au;
        id<MTLBuffer> init_buf = [dev newBufferWithBytes:init_host.data() length:8192 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_buf = [dev newBufferWithLength:256 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> warm_buf = [dev newBufferWithLength:256 * sizeof(float) options:MTLResourceStorageModeShared];

        /* Step 1: Exhaustive GPU bit-exact functional equivalence & bijectivity check */
        struct FuncCheckSpec { std::string name; uint32_t mode; uint32_t count; };
        std::vector<FuncCheckSpec> func_specs = {
            {"k1_41_h16",      2u, 1312u},
            {"k1_41_h8",       3u, 1312u},
            {"k1_66_h8",       4u, 2112u},
            {"k1_66_h16",      5u, 2112u},
            {"old_23_31",      1u, 8192u},
            {"nonaffine_g256", 8u, 8192u},
        };

        uint64_t total_func_words = 0;
        uint64_t total_func_mismatches = 0;
        id<MTLBuffer> fwd_buf = [dev newBufferWithLength:8192 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> inv_buf = [dev newBufferWithLength:8192 * sizeof(uint32_t) options:MTLResourceStorageModeShared];

        for (const auto &fs : func_specs) {
            MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
            uint32_t m = fs.mode, inl = 0u;
            [cv setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
            [cv setConstantValue:&inl type:MTLDataTypeUInt atIndex:1];
            id<MTLFunction> fn = [lib newFunctionWithName:@"verify_map_gpu" constantValues:cv error:&err];
            if (!fn) { std::fprintf(stderr, "ERROR: verify_map_gpu missing\n"); return 1; }
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { std::fprintf(stderr, "ERROR: verify_map_gpu pso failed\n"); return 1; }

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:fwd_buf offset:0 atIndex:0];
            [enc setBuffer:inv_buf offset:0 atIndex:1];
            [enc setBuffer:g256_buf offset:0 atIndex:2];
            uint32_t cnt = fs.count;
            [enc setBytes:&cnt length:sizeof(uint32_t) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb(cb, fs.name.c_str())) return 1;

            const uint32_t *fwd = (const uint32_t *)[fwd_buf contents];
            const uint32_t *inv = (const uint32_t *)[inv_buf contents];
            std::vector<uint8_t> seen(fs.count, 0);
            for (uint32_t x = 0; x < fs.count; ++x) {
                uint32_t exp_y = cpu_map(x, fs.mode);
                uint32_t exp_inv = cpu_inv(exp_y, fs.mode);
                if (fwd[x] != exp_y || inv[x] != x || exp_inv != x || (fwd[x] >> 5) != (x >> 5) || fwd[x] >= fs.count || seen[fwd[x]]) {
                    total_func_mismatches++;
                }
                if (fwd[x] < fs.count) seen[fwd[x]] = 1;
            }
            total_func_words += fs.count;
        }
        if (total_func_mismatches != 0) {
            std::fprintf(stderr, "ERROR: GPU functional verification failed (%llu mismatches)\n",
                         (unsigned long long)total_func_mismatches);
            return 1;
        }
        std::printf("GPU functional equivalence PASS (%llu words across 6 layouts, 0 mismatches, 100%% bijective row-preserving)\n",
                    (unsigned long long)total_func_words);

        /* Step 2: Build P6 warmup & benchmark pipelines */
        id<MTLFunction> warm_fn = [lib newFunctionWithName:@"p6_warmup"];
        id<MTLComputePipelineState> warm_pso = [dev newComputePipelineStateWithFunction:warm_fn error:&err];
        if (!warm_pso) { std::fprintf(stderr, "ERROR: warmup pso failed\n"); return 1; }

        id<MTLComputePipelineState> bench_pso[9][2];
        for (uint32_t m = 0; m < 9; ++m) {
            for (uint32_t inl = 0; inl < 2; ++inl) {
                MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
                [cv setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
                [cv setConstantValue:&inl type:MTLDataTypeUInt atIndex:1];
                id<MTLFunction> fn = [lib newFunctionWithName:@"bench_tgem_gather" constantValues:cv error:&err];
                if (!fn) { std::fprintf(stderr, "ERROR: bench_tgem_gather fn failed\n"); return 1; }
                bench_pso[m][inl] = [dev newComputePipelineStateWithFunction:fn error:&err];
                if (!bench_pso[m][inl]) { std::fprintf(stderr, "ERROR: bench_tgem_gather pso failed\n"); return 1; }
            }
        }

        /* Step 3: Preregistered benchmark matrix (exact gather vectors + controls) */
        const std::array<uint32_t, 32> g66_worst = {
            992, 1125, 9, 1794, 2059, 546, 1075, 91, 1216, 100, 2017, 769, 1034, 50, 1571, 2100,
            323, 1116, 0, 1, 4, 5, 6, 7, 8, 10, 11, 14, 15, 16, 17, 20
        };
        const std::array<uint32_t, 32> g41_worst = {
            455, 992, 9, 546, 100, 678, 232, 769, 323, 901, 0, 1, 2, 3, 5, 6,
            7, 10, 11, 12, 14, 15, 16, 17, 19, 20, 21, 23, 24, 25, 26, 28
        };

        std::vector<BenchCase> cases;
        auto add_case = [&](const std::string &id, const std::string &grp, const std::string &lname,
                            uint32_t mode, uint32_t inl, const std::array<uint32_t, 32> &addrs) {
            auto [mx, nb] = analyze_conflict(addrs, mode);
            cases.push_back(BenchCase{id, grp, lname, mode, inl, addrs, mx, nb, {}, {}});
        };

        /* 66-word attention-certificate headline 18-to-4 gather (precomp + inline) */
        add_case("tile66_gather_old_pre",    "tile66_gather_18to4", "old_23_31", 1u, 0u, g66_worst);
        add_case("tile66_gather_k1h8_pre",   "tile66_gather_18to4", "k1_66_h8",  4u, 0u, g66_worst);
        add_case("tile66_gather_k1h16_pre",  "tile66_gather_18to4", "k1_66_h16", 5u, 0u, g66_worst);
        add_case("tile66_gather_lin_pre",    "tile66_gather_18to4", "linear",    0u, 0u, g66_worst);
        add_case("tile66_gather_old_inl",    "tile66_gather_18to4_inl", "old_23_31", 1u, 1u, g66_worst);
        add_case("tile66_gather_k1h8_inl",   "tile66_gather_18to4_inl", "k1_66_h8",  4u, 1u, g66_worst);
        add_case("tile66_gather_k1h16_inl",  "tile66_gather_18to4_inl", "k1_66_h16", 5u, 1u, g66_worst);

        /* 66-word matched same-field s=66 and honest negative control s=32 */
        auto s66 = make_stride(0u, 66u, 0u);
        auto s32 = make_stride(0u, 32u, 0u);
        add_case("tile66_s66_old_pre",       "tile66_samefield_s66", "old_23_31", 1u, 0u, s66);
        add_case("tile66_s66_k1h8_pre",      "tile66_samefield_s66", "k1_66_h8",  4u, 0u, s66);
        add_case("tile66_s32_old_pre",       "tile66_negctrl_s32",   "old_23_31", 1u, 0u, s32);
        add_case("tile66_s32_k1h8_pre",      "tile66_negctrl_s32",   "k1_66_h8",  4u, 0u, s32);

        /* 41-word theorem tile: worst gather (10->2), favorable s=33 (8->3), sharpness (s=13,b=173), controls */
        auto s33 = make_stride(0u, 33u, 0u);
        auto s13_173 = make_stride(173u, 13u, 0u);
        auto s41 = make_stride(0u, 41u, 0u);
        add_case("tile41_gather_old_pre",    "tile41_gather_10to2",  "old_23_31", 1u, 0u, g41_worst);
        add_case("tile41_gather_k1h16_pre",  "tile41_gather_10to2",  "k1_41_h16", 2u, 0u, g41_worst);
        add_case("tile41_gather_old_inl",    "tile41_gather_10to2_inl", "old_23_31", 1u, 1u, g41_worst);
        add_case("tile41_gather_k1h16_inl",  "tile41_gather_10to2_inl", "k1_41_h16", 2u, 1u, g41_worst);
        add_case("tile41_s33_old_pre",       "tile41_favorable_s33", "old_23_31", 1u, 0u, s33);
        add_case("tile41_s33_k1h16_pre",     "tile41_favorable_s33", "k1_41_h16", 2u, 0u, s33);
        add_case("tile41_s13_old_pre",       "tile41_sharp_s13",     "old_23_31", 1u, 0u, s13_173);
        add_case("tile41_s13_k1h16_pre",     "tile41_sharp_s13",     "k1_41_h16", 2u, 0u, s13_173);
        add_case("tile41_s32_old_pre",       "tile41_negctrl_s32",   "old_23_31", 1u, 0u, s32);
        add_case("tile41_s32_k1h16_pre",     "tile41_negctrl_s32",   "k1_41_h16", 2u, 0u, s32);
        add_case("tile41_s41_old_pre",       "tile41_samefield_s41", "old_23_31", 1u, 0u, s41);
        add_case("tile41_s41_k1h16_pre",     "tile41_samefield_s41", "k1_41_h16", 2u, 0u, s41);
        add_case("tile41_s41_k1h8_pre",      "tile41_samefield_s41", "k1_41_h8",  3u, 0u, s41);

        /* K1-B companion: 4 KiB c=23 vs c=5 AND 32 KiB wrapped (16->3) & non-wrap (8->4, 8 vs 7) */
        auto s132 = make_stride(0u, 132u, 0u);
        auto s27_b31 = make_stride(31u, 27u, 0u);
        auto wrap_2761 = make_stride(4176u, 2761u, 8191u);
        auto g256_worst = make_stride(2686u, 27u, 0u);
        add_case("k1b_4k_c23_worst_pre",     "k1b_4kib_worst",       "affine2d_c23",   7u, 0u, s132);
        add_case("k1b_4k_c5_worst_pre",      "k1b_4kib_worst",       "affine2d_c5",    6u, 0u, s27_b31);
        add_case("k1b_32k_wrap_old_pre",     "k1b_32k_wrap_16to3",   "old_23_31",      1u, 0u, wrap_2761);
        add_case("k1b_32k_wrap_g256_pre",    "k1b_32k_wrap_16to3",   "nonaffine_g256", 8u, 0u, wrap_2761);
        add_case("k1b_32k_wrap_old_inl",     "k1b_32k_wrap_16to3_inl", "old_23_31",      1u, 1u, wrap_2761);
        add_case("k1b_32k_wrap_g256_inl",    "k1b_32k_wrap_16to3_inl", "nonaffine_g256", 8u, 1u, wrap_2761);
        add_case("k1b_32k_s132_old_pre",     "k1b_32k_nonwrap_8to4", "old_23_31",      1u, 0u, s132);
        add_case("k1b_32k_s132_g256_pre",    "k1b_32k_nonwrap_8to4", "nonaffine_g256", 8u, 0u, s132);
        add_case("k1b_32k_g256_worst_pre",   "k1b_32k_minimax_8vs7", "nonaffine_g256", 8u, 0u, g256_worst);

        /* Pre-allocate lane address buffers */
        std::vector<id<MTLBuffer>> addr_bufs;
        addr_bufs.reserve(cases.size());
        for (const auto &c : cases) {
            addr_bufs.push_back([dev newBufferWithBytes:c.logical_addrs.data()
                                                 length:32 * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared]);
        }

        /* P6 warmup before timed trials */
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:warm_pso];
            [enc setBuffer:warm_buf offset:0 atIndex:0];
            uint32_t wi = 4000u;
            [enc setBytes:&wi length:sizeof(uint32_t) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb(cb, "p6_warmup")) return 1;
        }

        /* Randomized-order trials (fresh xorshift64 permutation each trial) */
        const uint32_t n_tgs = 128u;
        const uint32_t tg_thr = 256u;
        uint64_t rng = seed;
        auto next_u64 = [&]() -> uint64_t {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return rng * 0x2545F4914F6CDD1DULL;
        };

        std::vector<size_t> order(cases.size());
        std::iota(order.begin(), order.end(), 0);

        for (uint32_t t = 0; t < trials; ++t) {
            for (size_t i = order.size() - 1; i > 0; --i) {
                size_t j = (size_t)(next_u64() % (i + 1));
                std::swap(order[i], order[j]);
            }
            for (size_t idx : order) {
                BenchCase &bc = cases[idx];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:bench_pso[bc.map_mode][bc.inline_map]];
                [enc setBuffer:init_buf offset:0 atIndex:0];
                [enc setBuffer:addr_bufs[idx] offset:0 atIndex:1];
                [enc setBuffer:g256_buf offset:0 atIndex:2];
                [enc setBuffer:out_buf offset:0 atIndex:3];
                [enc setBytes:&iters length:sizeof(uint32_t) atIndex:4];
                uint32_t zm = 0u;
                [enc setBytes:&zm length:sizeof(uint32_t) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
                [enc endEncoding];
                uint64_t t0 = read_cntvct();
                [cb commit];
                [cb waitUntilCompleted];
                uint64_t t1 = read_cntvct();
                if (!check_cb(cb, bc.id.c_str())) return 1;
                double dt_s = [cb GPUEndTime] - [cb GPUStartTime];
                uint64_t ns = (dt_s > 0.0) ? (uint64_t)std::llround(dt_s * 1e9) : 0ULL;
                bc.gpu_ns.push_back(ns);
                bc.cpu_ticks.push_back(t1 - t0);
            }
        }

        /* Emit CSV and JSON (raw integer nanoseconds + ticks; zero derived float claims!) */
        const uint64_t total_loads_per_launch = (uint64_t)n_tgs * (uint64_t)tg_thr * (uint64_t)iters * 4ULL;
        const uint64_t total_bytes_per_launch = total_loads_per_launch * 4ULL;

        std::string csv = "id,group,layout,inline_map,exact_max_conflict,distinct_banks,median_gpu_ns,min_gpu_ns,max_gpu_ns,median_cpu_ticks,total_bytes\n";
        std::string js = "{\n";
        js += "  \"schema\": \"k1.part_i_apple7_metal.v1\",\n";
        js += "  \"oracle_class\": \"sampled\",\n";
        js += "  \"device\": \"" + dev_name + "\",\n";
        js += "  \"cntfrq_hz\": " + std::to_string(cntfrq) + ",\n";
        js += "  \"threadgroups\": " + std::to_string(n_tgs) + ",\n";
        js += "  \"threads_per_tg\": " + std::to_string(tg_thr) + ",\n";
        js += "  \"iters\": " + std::to_string(iters) + ",\n";
        js += "  \"trials\": " + std::to_string(trials) + ",\n";
        js += "  \"seed\": " + std::to_string(seed) + ",\n";
        js += "  \"total_bytes_per_launch\": " + std::to_string(total_bytes_per_launch) + ",\n";
        js += "  \"gpu_func_words_verified\": " + std::to_string(total_func_words) + ",\n";
        js += "  \"gpu_func_mismatches\": " + std::to_string(total_func_mismatches) + ",\n";
        js += "  \"cases\": [\n";

        std::printf("\n%-26s | %-14s | inl | W  | bk | med_gpu_ns | TB/s\n",
                    "case_id", "layout");
        std::printf("---------------------------+----------------+-----+----+----+------------+------\n");

        for (size_t i = 0; i < cases.size(); ++i) {
            const auto &bc = cases[i];
            uint64_t med_ns = median_u64(bc.gpu_ns);
            uint64_t min_ns = *std::min_element(bc.gpu_ns.begin(), bc.gpu_ns.end());
            uint64_t max_ns = *std::max_element(bc.gpu_ns.begin(), bc.gpu_ns.end());
            uint64_t med_ticks = median_u64(bc.cpu_ticks);
            double tbps = med_ns > 0 ? ((double)total_bytes_per_launch / ((double)med_ns * 1e3)) : 0.0;
            std::printf("%-26s | %-14s |  %u  | %2u | %2u | %10llu | %5.3f\n",
                        bc.id.c_str(), bc.layout_name.c_str(), bc.inline_map,
                        bc.exact_max_conflict, bc.distinct_banks,
                        (unsigned long long)med_ns, tbps);

            csv += bc.id + "," + bc.group + "," + bc.layout_name + "," +
                   std::to_string(bc.inline_map) + "," +
                   std::to_string(bc.exact_max_conflict) + "," +
                   std::to_string(bc.distinct_banks) + "," +
                   std::to_string(med_ns) + "," + std::to_string(min_ns) + "," +
                   std::to_string(max_ns) + "," + std::to_string(med_ticks) + "," +
                   std::to_string(total_bytes_per_launch) + "\n";

            js += "    {\n";
            js += "      \"id\": \"" + bc.id + "\",\n";
            js += "      \"group\": \"" + bc.group + "\",\n";
            js += "      \"layout\": \"" + bc.layout_name + "\",\n";
            js += "      \"inline_map\": " + std::to_string(bc.inline_map) + ",\n";
            js += "      \"exact_max_conflict\": " + std::to_string(bc.exact_max_conflict) + ",\n";
            js += "      \"distinct_banks\": " + std::to_string(bc.distinct_banks) + ",\n";
            js += "      \"median_gpu_ns\": " + std::to_string(med_ns) + ",\n";
            js += "      \"min_gpu_ns\": " + std::to_string(min_ns) + ",\n";
            js += "      \"max_gpu_ns\": " + std::to_string(max_ns) + ",\n";
            js += "      \"median_cpu_ticks\": " + std::to_string(med_ticks) + ",\n";
            js += "      \"gpu_ns_trials\": [";
            for (size_t k = 0; k < bc.gpu_ns.size(); ++k) {
                js += std::to_string(bc.gpu_ns[k]) + (k + 1 < bc.gpu_ns.size() ? ", " : "");
            }
            js += "]\n    }" + std::string(i + 1 < cases.size() ? ",\n" : "\n");
        }
        js += "  ]\n}\n";

        if (!write_checked(out_csv, csv) || !write_checked(out_json, js)) return 1;
        std::printf("\nWrote %s and %s cleanly.\n", out_csv.c_str(), out_json.c_str());
        return 0;
    }
}
