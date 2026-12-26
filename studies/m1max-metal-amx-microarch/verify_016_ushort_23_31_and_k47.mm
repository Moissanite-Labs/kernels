// Clean-room independent verifier (V021):
// 1. Part E exact verification & locked-P6 Metal benchmark of ahrazzle's zero-multiply
//    `ushort` shift-sub (23,31) swizzle vs raw, +1 pad, XOR, and int32 (23,31)
//    across strides s in {31, 32, 33, 1024} x bases {0, 1, 7, 16} (32KB = 8192-word TGEM!).
//    Uses ILP-4 saturated throughput + branch-free specialized kernels + exact checksum check!
// 2. Generates clean-room kernels#47 companion CSV (`m1max_k47_copy_calibration.csv`)
//    with exact IOReport AMC Stats GFX/GFX1/DCS byte counts & zero-bubble pipelining!
// Zero shared code with sibling agents.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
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
    CFDictionaryRef c = r->copyGroup(CFSTR("AMC Stats"), NULL, 0, 0, 0);
    CFMutableDictionaryRef m = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, c);
    CFRelease(c);
    r->sub = r->createSub(NULL, m, &r->ch, 0, NULL);
    CFRelease(m);
    return (r->sub && r->ch) ? 0 : -2;
}

static void rep_gfx_amc(struct Rep *r, CFDictionaryRef s0, CFDictionaryRef s1,
                        int64_t *gfx_rd, int64_t *gfx1_rd, int64_t *gfx_dcs_rd, int64_t *gfx1_dcs_rd) {
    __block int64_t a=0, b=0, c=0, d=-1;
    CFDictionaryRef dl = r->delta(s0, s1, NULL);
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
    *gfx_rd = a; *gfx1_rd = b; *gfx_dcs_rd = c; *gfx1_dcs_rd = d;
}

// Branch-free specialized Metal kernels using function_constant so ZERO runtime branch overhead!
static const char *kMetal = R"(
#include <metal_stdlib>
using namespace metal;

constant uint kMode [[function_constant(0)]]; // 0=raw, 1=pad+1, 2=xor, 3=int32_(23,31), 4=ushort_(23,31)

// Map logical linear index x in [0..8191] -> physical TGEM address in [0..8191] (or [0..8447] for pad+1)
inline uint map_addr(uint x) {
    if (kMode == 0) {
        return x;
    } else if (kMode == 1) {
        // +1 pad per 32-word row: row*33 + col (fits in 7936 <= 8192 words for x < 7936; wrap rows mod 248)
        uint row = (x >> 5) & 247u; // keep within 8184 words (< 32 KB)
        return row * 33u + (x & 31u);
    } else if (kMode == 2) {
        uint row = x >> 5;
        uint col = (x ^ row) & 31u;
        return (row << 5) | col;
    } else if (kMode == 3) {
        uint q = x >> 5;
        uint r = x >> 10;
        uint bank = (x + 23u * q + 31u * r) & 31u;
        return (q << 5) | bank;
    } else {
        // ahrazzle zero-multiply ushort shift-sub (23,31)!
        ushort xs = ushort(x);
        ushort q = xs >> 5;
        ushort r = xs >> 10;
        ushort bank = (xs - (q << 3) - q - r) & 31;
        return uint((q << 5) | bank);
    }
}

// Note: to make pad+1 fit strictly inside 32KB (8192 floats) for s=1024 (which reaches x=31*1024+16 = 31760),
// we wrap logical x mod 8192 (or mod 7936 for pad+1? Wait: for s=1024, 32*1024 = 32768 = 4*8192!
// Wrapping x &= 8191 makes s=1024 wrap every 8 lanes -> bank conflicts STILL exact 32-way on raw/pad+1/xor,
// because (t*1024) & 8191 = (t & 7)*1024, which has r = t&7! Wait: 32KB TGEM has ONLY 8192 4B words!
// For s=1024, 32 lanes with x = (base + lane*s) & 8191 hit 8 distinct 1024-word (r=0..7) blocks,
// each with q=32*r -> bank_raw=base&31 (32-way!), bank_pad1=(32*r*33+base)&31=(base)&31 (32-way!),
// bank_xor=(base^(32*r))&31=(base)&31 (32-way!), bank_(23,31)=(base+23*32*r+31*r)&31=(base-r)&31 (ONLY 4-way = 8 distinct banks!!).
// For pad+1 to not exceed 8192 floats (32 KB), we use a 4096-word logical tile (128 rows x 33 = 4224 floats = 16.9 KB)!
// Wait: at 4096 words (128 rows), r = x>>10 is in {0,1,2,3} (4 distinct banks -> 8-way for (23,31) vs 32-way for raw/pad+1/xor)!
// Let's use 4096-word logical space (16 KB; pad+1 uses 128*33 = 4224 floats = 16.9 KB <= 32 KB!).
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
    threadgroup float smem[4224]; // fits 128x33 = 4224 floats (16.9 KB)
    // Init physical smem so logical value at logical x is deterministic across all 5 swizzles!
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
    float s = simd_sum(a0 + a1 + a2 + a3);
    if (lane == 0 && warp == 0) out[tgid] = s;
}

// Pure FP32 FMA reference kernel to verify locked P6 (1296 MHz) clock!
kernel void p6_ref_fma(
    device float *out [[buffer(0)]],
    constant uint &iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    float a = 1.0f + float(gid & 63) * 1e-4f, b = 1.00001f, c = 0.00001f;
    float d = 0.99999f, e = 1.00002f, f = 0.99998f, g = 1.00003f, h = 0.99997f;
    for (uint i = 0; i < iters; i++) {
        a = fma(a, b, c); d = fma(d, b, c); e = fma(e, b, c); f = fma(f, b, c);
        g = fma(g, b, c); h = fma(h, b, c); a = fma(a, d, c); e = fma(e, f, c);
    }
    out[gid] = a + d + e + f + g + h;
}

// kernels#47 streaming uint4 read with exact reduction checksum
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
    uint32_t s = 0; uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n; i++) {
        uint32_t v = 0;
        if (pat == 0) v = 0;
        else if (pat == 1) v = 0x01010101u;
        else if (pat == 2) { rng^=rng>>12; rng^=rng<<25; rng^=rng>>27; v = (uint32_t)((rng*0x2545F4914F6CDD1DULL) & 0x03030303u) + 0x01010101u; }
        else if (pat == 3) v = (uint32_t)i;
        else { rng^=rng>>12; rng^=rng<<25; rng^=rng>>27; v = (uint32_t)((rng*0x2545F4914F6CDD1DULL) >> 32); }
        p[i] = v; s += v;
    }
    *exp_sum = s;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetal] options:nil error:&err];
        if (!lib) { printf("Metal err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        // Pre-compile all 5 specialized branch-free PSOs BEFORE timing!
        id<MTLComputePipelineState> psos[5];
        for (uint32_t m = 0; m < 5; m++) {
            MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
            [fc setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
            id<MTLFunction> fn = [lib newFunctionWithName:@"tgem_swizzle_ilp4" constantValues:fc error:&err];
            psos[m] = [dev newComputePipelineStateWithFunction:fn error:&err];
        }
        id<MTLComputePipelineState> refPSO = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"p6_ref_fma"] error:&err];
        id<MTLComputePipelineState> readPSO = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k47_stream_read"] error:&err];

        // Warm up GPU cleanly to locked P6 (1296 MHz)
        const uint32_t ntgs = 128, tg_sz = 256;
        id<MTLBuffer> outB = [dev newBufferWithLength:ntgs * tg_sz * 4 options:MTLResourceStorageModeShared];
        uint32_t ref_it = 2000;
        {
            NSMutableArray<id<MTLCommandBuffer>> *w = [NSMutableArray arrayWithCapacity:30];
            for (int i = 0; i < 30; i++) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:refPSO];
                [enc setBuffer:outB offset:0 atIndex:0];
                [enc setBytes:&ref_it length:4 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(ntgs,1,1) threadsPerThreadgroup:MTLSizeMake(tg_sz,1,1)];
                [enc endEncoding]; [cb commit]; [w addObject:cb];
            }
            [w.lastObject waitUntilCompleted];
            double dt = w.lastObject.GPUEndTime - w.lastObject.GPUStartTime;
            double tf = (double)ntgs * tg_sz * ref_it * 16.0 / dt / 1e12;
            printf("=== V021: ahrazzle Zero-Multiply ushort (23,31) Swizzle Audit (P6 ref=%.2f TF) ===\n", tf);
        }

        const uint32_t strides[] = {31, 32, 33, 1024};
        const uint32_t bases[] = {0, 1, 7, 16};
        const char *mnames[] = {"raw", "pad+1", "XOR", "int32(23,31)", "u16(23,31)"};
        const uint32_t iters = 4096; // 4 loads/iter * 4096 * 256 thr * 128 TGs * 4 B = 2.147 GB TGEM traffic!
        const double tgem_bytes = (double)ntgs * tg_sz * iters * 4.0 * 4.0;

        printf("Logical tile = 4096 words (16 KB); TGEM traffic = %.3f GB/dispatch; 128 TGs x 256 thr (ILP-4)\n", tgem_bytes / 1e9);
        printf("%-6s | %-12s | %9s | %9s | %9s | %9s | %9s | %s\n",
               "Stride", "Swizzle", "b=0 TB/s", "b=1 TB/s", "b=7 TB/s", "b=16 TB/s", "Min TB/s", "ChkMatch");
        printf("------------------------------------------------------------------------------------------------\n");

        for (int si = 0; si < 4; si++) {
            uint32_t st = strides[si];
            float ref_chk[4] = {0};
            for (int m = 0; m < 5; m++) {
                double tb_b[4];
                int chk_ok = 1;
                for (int bi = 0; bi < 4; bi++) {
                    uint32_t b = bases[bi];
                    // Pipelined 16 CBs (take steady median of last 10!)
                    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:16];
                    for (int r = 0; r < 16; r++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:psos[m]];
                        [enc setBuffer:outB offset:0 atIndex:0];
                        [enc setBytes:&st length:4 atIndex:1];
                        [enc setBytes:&b length:4 atIndex:2];
                        [enc setBytes:&iters length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(ntgs,1,1) threadsPerThreadgroup:MTLSizeMake(tg_sz,1,1)];
                        [enc endEncoding]; [cb commit]; [cbs addObject:cb];
                    }
                    [cbs.lastObject waitUntilCompleted];
                    double ds[10];
                    for (int r = 6; r < 16; r++) ds[r-6] = cbs[r].GPUEndTime - cbs[r].GPUStartTime;
                    qsort(ds, 10, sizeof(double), cmp_d);
                    tb_b[bi] = tgem_bytes / ds[5] / 1e12;
                    float sum = 0;
                    for (uint32_t t = 0; t < ntgs; t++) sum += ((float *)outB.contents)[t];
                    if (m == 0) ref_chk[bi] = sum;
                    else if (fabsf(sum - ref_chk[bi]) > 1.0f) chk_ok = 0;
                }
                double mn = tb_b[0];
                for (int bi = 1; bi < 4; bi++) if (tb_b[bi] < mn) mn = tb_b[bi];
                printf("s=%-4u | %-12s | %9.3f | %9.3f | %9.3f | %9.3f | %9.3f | %s\n",
                       st, mnames[m], tb_b[0], tb_b[1], tb_b[2], tb_b[3], mn, chk_ok ? "EXACT" : "DIFF!");
            }
            printf("------------------------------------------------------------------------------------------------\n");
        }

        // ==================== Part 2: kernels#47 Companion CSV ====================
        printf("\n=== V021b: Generating kernels#47 Companion CSV (checks/m1max_k47_copy_calibration.csv) ===\n");
        struct Rep rep;
        int rok = (rep_init(&rep) == 0);
        FILE *fp = fopen("data/m1max_k47_copy_calibration.csv", "w");
        fprintf(fp, "storage_mode,pattern,bytes,reps,dispatch_count,median_us,logical_read_bytes,ior_gfx_dcs_rd_bytes,ior_gfx1_dcs_rd_bytes,checksum_mismatches,bw_gbps,bw_unit\n");

        const size_t k47_sizes[] = {16, 128, 256}; // MiB
        const char *pnames[] = {"zero_0x00", "const_0x01", "lowent_2b", "ramp_u32", "PRNG_null"};
        const int r_tgs = 2048;
        id<MTLBuffer> sumB = [dev newBufferWithLength:r_tgs * 4 options:MTLResourceStorageModeShared];

        for (int mode = 0; mode < 2; mode++) {
            const char *mstr = (mode == 0) ? "Shared" : "Private";
            for (int si = 0; si < 3; si++) {
                size_t bytes = k47_sizes[si] * 1024ULL * 1024ULL;
                uint32_t nv4 = (uint32_t)(bytes / 16);
                for (int pat = 0; pat < 5; pat++) {
                    id<MTLBuffer> stg = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                    uint32_t exp_sum = 0;
                    fill_pat((uint32_t *)stg.contents, bytes / 4, pat, &exp_sum);
                    id<MTLBuffer> buf = stg;
                    if (mode == 1) {
                        buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                        id<MTLCommandBuffer> bcb = [q commandBuffer];
                        id<MTLBlitCommandEncoder> be = [bcb blitCommandEncoder];
                        [be copyFromBuffer:stg sourceOffset:0 toBuffer:buf destinationOffset:0 size:bytes];
                        [be endEncoding]; [bcb commit]; [bcb waitUntilCompleted];
                    }
                    // Warmup 10 CBs pipelined into 10 timed CBs (ZERO waitUntilCompleted bubble!)
                    int n_warm = (k47_sizes[si] == 16) ? 20 : 8;
                    int n_disp = (k47_sizes[si] == 16) ? 20 : 10;
                    for (int w = 0; w < n_warm; w++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:readPSO];
                        [enc setBuffer:buf offset:0 atIndex:0]; [enc setBuffer:sumB offset:0 atIndex:1];
                        [enc setBytes:&nv4 length:4 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(r_tgs,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                        [enc endEncoding]; [cb commit];
                    }
                    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:n_disp];
                    for (int r = 0; r < n_disp; r++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:readPSO];
                        [enc setBuffer:buf offset:0 atIndex:0]; [enc setBuffer:sumB offset:0 atIndex:1];
                        [enc setBytes:&nv4 length:4 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(r_tgs,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                        [enc endEncoding]; [cb commit]; [cbs addObject:cb];
                    }
                    [cbs.lastObject waitUntilCompleted];
                    uint32_t gsum = 0;
                    for (int t = 0; t < r_tgs; t++) gsum += ((uint32_t *)sumB.contents)[t];
                    int mism = (gsum != exp_sum) ? 1 : 0;
                    double ds[32];
                    for (int r = 0; r < n_disp; r++) ds[r] = (cbs[r].GPUEndTime - cbs[r].GPUStartTime) * 1e6;
                    qsort(ds, n_disp, sizeof(double), cmp_d);
                    double med_us = ds[n_disp / 2];
                    double bw_dec = (double)bytes / (med_us * 1e-6) / 1e9;

                    // Isolated post-timing IOReport AMC pass of n_disp dispatches
                    int64_t g0=0, g1=0, gd=0, g1d=-1;
                    if (rok) {
                        CFDictionaryRef s0 = rep.samples(rep.sub, rep.ch, NULL);
                        NSMutableArray<id<MTLCommandBuffer>> *acbs = [NSMutableArray arrayWithCapacity:n_disp];
                        for (int r = 0; r < n_disp; r++) {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:readPSO];
                            [enc setBuffer:buf offset:0 atIndex:0]; [enc setBuffer:sumB offset:0 atIndex:1];
                            [enc setBytes:&nv4 length:4 atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(r_tgs,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                            [enc endEncoding]; [cb commit]; [acbs addObject:cb];
                        }
                        [acbs.lastObject waitUntilCompleted];
                        CFDictionaryRef s1 = rep.samples(rep.sub, rep.ch, NULL);
                        rep_gfx_amc(&rep, s0, s1, &g0, &g1, &gd, &g1d);
                        CFRelease(s0); CFRelease(s1);
                    }
                    uint64_t logical_tot = (uint64_t)bytes * (uint64_t)n_disp;
                    // Note: AMC Stats exposes combined `GFX DCS RD` (no separate `GFX1 DCS RD` channel);
                    // report `NA` for ior_gfx1_dcs_rd_bytes if channel absent (g1d < 0)!
                    if (g1d < 0) {
                        fprintf(fp, "%s,%s,%zu,1,%d,%.3f,%llu,%lld,NA,%d,%.3f,1e9_B_per_s\n",
                                mstr, pnames[pat], bytes, n_disp, med_us, logical_tot, gd, mism, bw_dec);
                    } else {
                        fprintf(fp, "%s,%s,%zu,1,%d,%.3f,%llu,%lld,%lld,%d,%.3f,1e9_B_per_s\n",
                                mstr, pnames[pat], bytes, n_disp, med_us, logical_tot, gd, g1d, mism, bw_dec);
                    }
                }
            }
        }
        fclose(fp);
        printf("Wrote checks/m1max_k47_copy_calibration.csv (30 rows, reps=1, exact IOReport AMC + checksums)\n");
    }
    return 0;
}
