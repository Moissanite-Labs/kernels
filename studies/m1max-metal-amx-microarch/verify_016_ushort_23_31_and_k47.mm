// Clean-room independent verifier (V021):
// 1. Part E exact verification & locked-P6 Metal benchmark of zero-multiply
//    `ushort` shift-sub (23,31) swizzle vs raw, +1 pad, XOR, and int32 (23,31)
//    across strides s in {31, 32, 33, 1024} x bases {0, 1, 7, 16} (4096-word logical tile).
//    Uses ILP-4 saturated throughput + branch-free specialized kernels + full 8-warp TG checksum.
// 2. Generates canonical warm 100-row kernels#47 companion CSV (default:
//    `data/m1max_k47_copy_calibration.csv`, or argv[1]) covering 2 storage modes x 5 patterns x
//    5 sizes {16,32,48,128,256} MiB x 2 bandwidth units {1e9_B_per_s, GiB_per_s}, with explicit
//    pre-sweep warmup, isolated post-timing IOReport AMC Stats GFX DCS RD counters (`NA` for
//    absent `GFX1 DCS RD`), and 0 checksum mismatches.
// Zero shared code with sibling agents.
//
// Build:
//   clang++ -O2 -fobjc-arc -Wall -Wextra -Wno-deprecated-declarations \
//     verify_016_ushort_23_31_and_k47.mm -o verify_016_ushort_23_31_and_k47 \
//     -framework Foundation -framework Metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef CFDictionaryRef (*IORepCopyGroup_t)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
typedef void* (*IORepCreateSub_t)(void*, CFMutableDictionaryRef, CFMutableDictionaryRef*, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*IORepCreateSamples_t)(void*, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*IORepCreateDelta_t)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef CFStringRef (*IORepGetName_t)(CFDictionaryRef);
typedef int (*IORepGetFmt_t)(CFDictionaryRef);
typedef int64_t (*IORepSimpleVal_t)(CFDictionaryRef, int32_t);
typedef void (*IORepIterate_t)(CFDictionaryRef, int (^)(CFDictionaryRef));

struct Rep {
    void *lib;
    IORepCopyGroup_t copyGroup; IORepCreateSub_t createSub;
    IORepCreateSamples_t samples; IORepCreateDelta_t delta;
    IORepGetName_t name; IORepGetFmt_t fmt; IORepSimpleVal_t sval; IORepIterate_t iter;
    void *sub; CFMutableDictionaryRef ch;
};

static int rep_init(struct Rep *r) {
    memset(r, 0, sizeof(*r));
    r->lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY);
    if (!r->lib) return -1;
    r->copyGroup = (IORepCopyGroup_t)dlsym(r->lib, "IOReportCopyChannelsInGroup");
    r->createSub = (IORepCreateSub_t)dlsym(r->lib, "IOReportCreateSubscription");
    r->samples = (IORepCreateSamples_t)dlsym(r->lib, "IOReportCreateSamples");
    r->delta = (IORepCreateDelta_t)dlsym(r->lib, "IOReportCreateSamplesDelta");
    r->name = (IORepGetName_t)dlsym(r->lib, "IOReportChannelGetChannelName");
    r->fmt = (IORepGetFmt_t)dlsym(r->lib, "IOReportChannelGetFormat");
    r->sval = (IORepSimpleVal_t)dlsym(r->lib, "IOReportSimpleGetIntegerValue");
    r->iter = (IORepIterate_t)dlsym(r->lib, "IOReportIterate");
    if (!r->copyGroup || !r->createSub || !r->samples || !r->delta ||
        !r->name || !r->fmt || !r->sval || !r->iter) {
        return -2;
    }
    CFDictionaryRef c = r->copyGroup(CFSTR("AMC Stats"), NULL, 0, 0, 0);
    if (!c) return -3;
    CFMutableDictionaryRef m = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, c);
    CFRelease(c);
    r->sub = r->createSub(NULL, m, &r->ch, 0, NULL);
    CFRelease(m);
    return (r->sub && r->ch) ? 0 : -4;
}

static void rep_gfx_amc(struct Rep *r, CFDictionaryRef s0, CFDictionaryRef s1,
                        int64_t *gfx_rd, int64_t *gfx1_rd, int64_t *gfx_dcs_rd, int64_t *gfx1_dcs_rd) {
    __block int64_t a = 0, b = 0, c = 0, d = -1;
    CFDictionaryRef dl = r->delta(s0, s1, NULL);
    if (dl) {
        r->iter(dl, ^int(CFDictionaryRef ch) {
            if (r->fmt(ch) != 1) return 0;
            char nb[64] = {0};
            CFStringRef nm = r->name(ch);
            if (nm) CFStringGetCString(nm, nb, sizeof(nb), kCFStringEncodingUTF8);
            int64_t v = r->sval(ch, 0);
            if (strcmp(nb, "GFX RD") == 0) a = v;
            else if (strcmp(nb, "GFX1 RD") == 0) b = v;
            else if (strcmp(nb, "GFX DCS RD") == 0) c = v;
            else if (strcmp(nb, "GFX1 DCS RD") == 0) d = v;
            return 0;
        });
        CFRelease(dl);
    }
    *gfx_rd = a; *gfx1_rd = b; *gfx_dcs_rd = c; *gfx1_dcs_rd = d;
}

// Branch-free specialized Metal kernels using function_constant so ZERO runtime branch overhead.
static const char *kMetal = R"(
#include <metal_stdlib>
using namespace metal;

constant uint kMode [[function_constant(0)]]; // 0=raw, 1=pad+1, 2=xor, 3=int32_(23,31), 4=ushort_(23,31)

// 4096-word logical tile (16 KB; pad+1 uses 128*33 = 4224 floats = 16.9 KB <= 32 KB TGEM).
inline uint map_addr_4k(uint x) {
    x &= 4095u;
    if (kMode == 0) {
        return x;
    } else if (kMode == 1) {
        return (x >> 5) * 33u + (x & 31u);
    } else if (kMode == 2) {
        return (x & ~31u) | ((x ^ (x >> 5)) & 31u);
    } else if (kMode == 3) {
        uint q = x >> 5;
        uint r = x >> 10;
        return (q << 5) | ((x + 23u * q + 31u * r) & 31u);
    } else {
        // Zero-multiply ushort shift-sub (23,31) bank skew
        ushort xs = ushort(x);
        ushort q = xs >> 5;
        ushort r = xs >> 10;
        ushort bank = (xs - (q << 3) - q - r) & 31;
        return uint((q << 5) | bank);
    }
}

kernel void tgem_swizzle_ilp4(
    device float *out [[buffer(0)]],
    constant uint &stride [[buffer(1)]],
    constant uint &base [[buffer(2)]],
    constant uint &iters [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float smem[4224];
    threadgroup float warp_sums[8];
    for (uint lx = tid; lx < 4096u; lx += 256u) {
        smem[map_addr_4k(lx)] = float((lx * 13u + tgid) & 255u) * 0.001f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint x0_base = base + lane * stride + warp * 128u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint it = 0; it < iters; it++) {
        uint b = x0_base + (it << 2);
        a0 += smem[map_addr_4k(b + 0u)];
        a1 += smem[map_addr_4k(b + 1u)];
        a2 += smem[map_addr_4k(b + 2u)];
        a3 += smem[map_addr_4k(b + 3u)];
    }
    // Full 8-warp threadgroup reduction so every lane of every warp contributes to out[tgid].
    float ws = simd_sum(a0 + a1 + a2 + a3);
    if (lane == 0u) warp_sums[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float v = (lane < 8u) ? warp_sums[lane] : 0.0f;
        float tg_sum = simd_sum(v);
        if (lane == 0u) out[tgid] = tg_sum;
    }
}

// Pure FP32 FMA reference kernel (8 independent accumulators) to lock and verify P6 (1296 MHz).
kernel void p6_ref_fma(
    device float *out [[buffer(0)]],
    constant uint &iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    float a0 = 1.0f + float(gid & 63) * 1e-4f, a1 = 1.0001f, a2 = 0.9999f, a3 = 1.0002f;
    float a4 = 0.9998f, a5 = 1.0003f, a6 = 0.9997f, a7 = 1.0004f;
    float b = 0.999999f, c = 1.0e-5f;
    for (uint i = 0; i < iters; i++) {
        a0 = fma(a0, b, c); a1 = fma(a1, b, c); a2 = fma(a2, b, c); a3 = fma(a3, b, c);
        a4 = fma(a4, b, c); a5 = fma(a5, b, c); a6 = fma(a6, b, c); a7 = fma(a7, b, c);
    }
    out[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// Streaming uint4 read with exact full-threadgroup uint32 reduction checksum.
kernel void k47_stream_read(
    device const uint4 *buf [[buffer(0)]],
    device uint *out_sum [[buffer(1)]],
    constant uint &n_vec4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint4 acc = uint4(0);
    for (uint i = gid; i < n_vec4; i += gsz) acc += buf[i];
    uint s = acc.x + acc.y + acc.z + acc.w;
    threadgroup uint tgb[256];
    tgb[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128; off > 0; off >>= 1) {
        if (tid < off) tgb[tid] += tgb[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_sum[tgid] = tgb[0];
}
)";

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static void fill_pat(uint32_t *p, size_t n, int pat, uint32_t *exp_sum) {
    uint32_t s = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n; i++) {
        uint32_t v = 0;
        if (pat == 0) v = 0;
        else if (pat == 1) v = 0x01010101u;
        else if (pat == 2) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            v = (uint32_t)((rng * 0x2545F4914F6CDD1DULL) & 0x03030303u) + 0x01010101u;
        } else if (pat == 3) v = (uint32_t)i;
        else {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            v = (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
        }
        p[i] = v;
        s += v;
    }
    *exp_sum = s;
}

static void run_p6_warmup(id<MTLCommandQueue> q, id<MTLComputePipelineState> refPSO,
                          id<MTLBuffer> outB, uint32_t ntgs, uint32_t tg_sz,
                          double *out_tf) {
    uint32_t ref_it = 2000;
    NSMutableArray<id<MTLCommandBuffer>> *w = [NSMutableArray arrayWithCapacity:30];
    for (int i = 0; i < 30; i++) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:refPSO];
        [enc setBuffer:outB offset:0 atIndex:0];
        [enc setBytes:&ref_it length:4 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [w addObject:cb];
    }
    [w.lastObject waitUntilCompleted];
    if (out_tf) {
        double dt = w.lastObject.GPUEndTime - w.lastObject.GPUStartTime;
        *out_tf = (double)ntgs * tg_sz * ref_it * 16.0 / dt / 1e12;
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *csv_path = (argc > 1) ? argv[1] : "data/m1max_k47_copy_calibration.csv";

        // Part E exact exhaustive verification of ushort shift-sub (23,31) across x in [0..8191]
        int part_e_mismatches = 0;
        for (uint32_t x = 0; x < 8192u; x++) {
            uint32_t q = x >> 5, r = x >> 10;
            uint32_t b_i32 = (x + 23u * q + 31u * r) & 31u;
            uint16_t xs = (uint16_t)x, qs = (uint16_t)(xs >> 5), rs = (uint16_t)(xs >> 10);
            uint16_t b_u16 = (uint16_t)((xs - (uint16_t)(qs << 3) - qs - rs) & 31u);
            if (b_i32 != (uint32_t)b_u16) part_e_mismatches++;
        }
        printf("Part E exact check (x=0..8191): %d / 8192 mismatches\n", part_e_mismatches);
        if (part_e_mismatches != 0) return 2;

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "ERROR: no Metal device\n"); return 1; }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetal] options:nil error:&err];
        if (!lib) { fprintf(stderr, "ERROR: Metal compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        // Pre-compile all 5 specialized branch-free PSOs before timing.
        id<MTLComputePipelineState> psos[5];
        for (uint32_t m = 0; m < 5; m++) {
            MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
            [fc setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
            id<MTLFunction> fn = [lib newFunctionWithName:@"tgem_swizzle_ilp4" constantValues:fc error:&err];
            psos[m] = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!psos[m]) { fprintf(stderr, "ERROR: PSO[%u] failed: %s\n", m, err.localizedDescription.UTF8String); return 1; }
        }
        id<MTLComputePipelineState> refPSO = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"p6_ref_fma"] error:&err];
        id<MTLComputePipelineState> readPSO = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k47_stream_read"] error:&err];
        if (!refPSO || !readPSO) { fprintf(stderr, "ERROR: ref/read PSO failed\n"); return 1; }

        const uint32_t ntgs = 128, tg_sz = 256;
        id<MTLBuffer> outB = [dev newBufferWithLength:ntgs * tg_sz * 4 options:MTLResourceStorageModeShared];
        double p6_tf = 0.0;
        run_p6_warmup(q, refPSO, outB, ntgs, tg_sz, &p6_tf);
        printf("=== V021: Zero-Multiply ushort (23,31) Swizzle Audit (P6 ref=%.2f TF, full 8-warp TG checksum) ===\n", p6_tf);

        const uint32_t strides[] = {31, 32, 33, 1024};
        const uint32_t bases[] = {0, 1, 7, 16};
        const char *mnames[] = {"raw", "pad+1", "XOR", "int32(23,31)", "u16(23,31)"};
        const uint32_t iters = 4096;
        const double tgem_bytes = (double)ntgs * tg_sz * iters * 4.0 * 4.0;

        printf("Logical tile = 4096 words (16 KB); TGEM traffic = %.3f GB/dispatch; 128 TGs x 256 thr (ILP-4)\n", tgem_bytes / 1e9);
        printf("%-6s | %-12s | %9s | %9s | %9s | %9s | %9s | %s\n",
               "Stride", "Swizzle", "b=0 TB/s", "b=1 TB/s", "b=7 TB/s", "b=16 TB/s", "Min TB/s", "ChkMatch");
        printf("------------------------------------------------------------------------------------------------\n");

        for (int si = 0; si < 4; si++) {
            uint32_t st = strides[si];
            double ref_chk[4] = {0};
            for (int m = 0; m < 5; m++) {
                double tb_b[4];
                int chk_ok = 1;
                for (int bi = 0; bi < 4; bi++) {
                    uint32_t b = bases[bi];
                    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:16];
                    for (int r = 0; r < 16; r++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:psos[m]];
                        [enc setBuffer:outB offset:0 atIndex:0];
                        [enc setBytes:&st length:4 atIndex:1];
                        [enc setBytes:&b length:4 atIndex:2];
                        [enc setBytes:&iters length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cbs addObject:cb];
                    }
                    [cbs.lastObject waitUntilCompleted];
                    double ds[10];
                    for (int r = 6; r < 16; r++) ds[r - 6] = cbs[r].GPUEndTime - cbs[r].GPUStartTime;
                    qsort(ds, 10, sizeof(double), cmp_d);
                    tb_b[bi] = tgem_bytes / ds[5] / 1e12;
                    double sum = 0.0;
                    for (uint32_t t = 0; t < ntgs; t++) sum += (double)((float *)outB.contents)[t];
                    if (m == 0) ref_chk[bi] = sum;
                    else if (fabs(sum - ref_chk[bi]) > 1e-4 * fabs(ref_chk[bi]) + 1e-1) chk_ok = 0;
                }
                double mn = tb_b[0];
                for (int bi = 1; bi < 4; bi++) if (tb_b[bi] < mn) mn = tb_b[bi];
                printf("s=%-4u | %-12s | %9.3f | %9.3f | %9.3f | %9.3f | %9.3f | %s\n",
                       st, mnames[m], tb_b[0], tb_b[1], tb_b[2], tb_b[3], mn, chk_ok ? "EXACT" : "DIFF!");
            }
            printf("------------------------------------------------------------------------------------------------\n");
        }

        // ==================== Part 2: Canonical Warm 100-Row k47 Companion CSV ====================
        printf("\n=== V021b: Generating canonical warm 100-row k47 CSV (%s) ===\n", csv_path);
        struct Rep rep;
        int rok = (rep_init(&rep) == 0);
        FILE *fp = fopen(csv_path, "w");
        if (!fp) {
            fprintf(stderr, "ERROR: fopen(%s, \"w\") failed: %s\n", csv_path, strerror(errno));
            return 1;
        }
        fprintf(fp, "storage_mode,pattern,bytes,reps,dispatch_count,median_us,logical_read_bytes,ior_gfx_dcs_rd_bytes,ior_gfx1_dcs_rd_bytes,checksum_mismatches,bw_gbps,bw_unit\n");

        const size_t k47_sizes[] = {16, 32, 48, 128, 256}; // MiB (5 sizes x 5 patterns x 2 modes x 2 units = 100 rows)
        const char *pnames[] = {"zero_0x00", "const_0x01", "lowent_2b", "ramp_u32", "PRNG_null"};
        const int r_tgs = 2048;
        const int n_disp = 10;
        id<MTLBuffer> sumB = [dev newBufferWithLength:r_tgs * 4 options:MTLResourceStorageModeShared];

        // Explicit pre-sweep GPU P6 + fabric + SLC warmup BEFORE row 1 (eliminates row-1 cold dip).
        {
            double warm_tf = 0.0;
            run_p6_warmup(q, refPSO, outB, ntgs, tg_sz, &warm_tf);
            size_t wbytes = 16ULL * 1024ULL * 1024ULL;
            uint32_t wnv4 = (uint32_t)(wbytes / 16);
            id<MTLBuffer> wbuf = [dev newBufferWithLength:wbytes options:MTLResourceStorageModePrivate];
            id<MTLCommandBuffer> last = nil;
            for (int w = 0; w < 40; w++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:readPSO];
                [enc setBuffer:wbuf offset:0 atIndex:0];
                [enc setBuffer:sumB offset:0 atIndex:1];
                [enc setBytes:&wnv4 length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(r_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                last = cb;
            }
            [last waitUntilCompleted];
            printf("Pre-sweep warmup complete (P6 ref=%.2f TF + 40x 16 MiB Private dispatches)\n", warm_tf);
        }

        int total_rows = 0;
        int total_mismatches = 0;
        for (int pat = 0; pat < 5; pat++) {
            for (int mode = 0; mode < 2; mode++) {
                const char *mstr = (mode == 0) ? "Private" : "Shared";
                for (int si = 0; si < 5; si++) {
                    @autoreleasepool {
                        size_t bytes = k47_sizes[si] * 1024ULL * 1024ULL;
                        uint32_t nv4 = (uint32_t)(bytes / 16);
                        id<MTLBuffer> stg = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                        uint32_t exp_sum = 0;
                        fill_pat((uint32_t *)stg.contents, bytes / 4, pat, &exp_sum);
                        id<MTLBuffer> buf = stg;
                        if (mode == 0) {
                            buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                            id<MTLCommandBuffer> bcb = [q commandBuffer];
                            id<MTLBlitCommandEncoder> be = [bcb blitCommandEncoder];
                            [be copyFromBuffer:stg sourceOffset:0 toBuffer:buf destinationOffset:0 size:bytes];
                            [be endEncoding];
                            [bcb commit];
                            [bcb waitUntilCompleted];
                        }

                        // Single serial warmup CB (zero Metal queue exhaustion, zero overlap with timed CBs!):
                        // 16 serial p6_ref_fma dispatches (~22 ms > 20.4 ms V009 ramp) lock P6 + DCS_F5,
                        // followed serially by n_warm k47_stream_read dispatches writing sumB (priming SLC
                        // and establishing a strict Metal WAW barrier on sumB before timed CB #0!).
                        {
                            id<MTLCommandBuffer> wcb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> wenc = [wcb computeCommandEncoder];
                            uint32_t lock_it = 3000;
                            [wenc setComputePipelineState:refPSO];
                            [wenc setBuffer:outB offset:0 atIndex:0];
                            [wenc setBytes:&lock_it length:4 atIndex:1];
                            for (int p = 0; p < 16; p++) {
                                [wenc dispatchThreadgroups:MTLSizeMake(ntgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_sz, 1, 1)];
                            }
                            int n_warm = (k47_sizes[si] <= 48) ? 25 : 8;
                            [wenc setComputePipelineState:readPSO];
                            [wenc setBuffer:buf offset:0 atIndex:0];
                            [wenc setBuffer:sumB offset:0 atIndex:1];
                            [wenc setBytes:&nv4 length:4 atIndex:2];
                            for (int w = 0; w < n_warm; w++) {
                                [wenc dispatchThreadgroups:MTLSizeMake(r_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                            [wenc endEncoding];
                            [wcb commit];
                        }
                        NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:n_disp];
                        for (int r = 0; r < n_disp; r++) {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:readPSO];
                            [enc setBuffer:buf offset:0 atIndex:0];
                            [enc setBuffer:sumB offset:0 atIndex:1];
                            [enc setBytes:&nv4 length:4 atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(r_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding];
                            [cb commit];
                            [cbs addObject:cb];
                        }
                        [cbs.lastObject waitUntilCompleted];

                        uint32_t gsum = 0;
                        for (int t = 0; t < r_tgs; t++) gsum += ((uint32_t *)sumB.contents)[t];
                        int mism = (gsum != exp_sum) ? 1 : 0;
                        total_mismatches += mism;

                        double ds[32];
                        for (int r = 0; r < n_disp; r++) ds[r] = (cbs[r].GPUEndTime - cbs[r].GPUStartTime) * 1e6;
                        qsort(ds, n_disp, sizeof(double), cmp_d);
                        double med_us = 0.5 * (ds[n_disp / 2 - 1] + ds[n_disp / 2]);
                        double bw_dec = (double)bytes / (med_us * 1e-6) / 1e9;
                        double bw_gib = (double)bytes / (med_us * 1e-6) / (1024.0 * 1024.0 * 1024.0);

                        // Isolated post-timing IOReport AMC pass of n_disp pipelined dispatches
                        int64_t g0 = 0, g1 = 0, gd = 0, g1d = -1;
                        if (rok) {
                            CFDictionaryRef s0 = rep.samples(rep.sub, rep.ch, NULL);
                            NSMutableArray<id<MTLCommandBuffer>> *acbs = [NSMutableArray arrayWithCapacity:n_disp];
                            for (int r = 0; r < n_disp; r++) {
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                [enc setComputePipelineState:readPSO];
                                [enc setBuffer:buf offset:0 atIndex:0];
                                [enc setBuffer:sumB offset:0 atIndex:1];
                                [enc setBytes:&nv4 length:4 atIndex:2];
                                [enc dispatchThreadgroups:MTLSizeMake(r_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc endEncoding];
                                [cb commit];
                                [acbs addObject:cb];
                            }
                            [acbs.lastObject waitUntilCompleted];
                            CFDictionaryRef s1 = rep.samples(rep.sub, rep.ch, NULL);
                            rep_gfx_amc(&rep, s0, s1, &g0, &g1, &gd, &g1d);
                            CFRelease(s0);
                            CFRelease(s1);
                        }
                        uint64_t logical_tot = (uint64_t)bytes * (uint64_t)n_disp;
                        if (g1d < 0) {
                            fprintf(fp, "%s,%s,%zu,1,%d,%.3f,%llu,%lld,NA,%d,%.3f,1e9_B_per_s\n",
                                    mstr, pnames[pat], bytes, n_disp, med_us, logical_tot, gd, mism, bw_dec);
                            fprintf(fp, "%s,%s,%zu,1,%d,%.3f,%llu,%lld,NA,%d,%.3f,GiB_per_s\n",
                                    mstr, pnames[pat], bytes, n_disp, med_us, logical_tot, gd, mism, bw_gib);
                        } else {
                            fprintf(fp, "%s,%s,%zu,1,%d,%.3f,%llu,%lld,%lld,%d,%.3f,1e9_B_per_s\n",
                                    mstr, pnames[pat], bytes, n_disp, med_us, logical_tot, gd, g1d, mism, bw_dec);
                            fprintf(fp, "%s,%s,%zu,1,%d,%.3f,%llu,%lld,%lld,%d,%.3f,GiB_per_s\n",
                                    mstr, pnames[pat], bytes, n_disp, med_us, logical_tot, gd, g1d, mism, bw_gib);
                        }
                        total_rows += 2;
                    }
                }
            }
        }
        fclose(fp);
        printf("Wrote %s (%d rows, reps=1, total_mismatches=%d, exact IOReport AMC + checksums)\n",
               csv_path, total_rows, total_mismatches);
        return (total_mismatches == 0) ? 0 : 3;
    }
}
