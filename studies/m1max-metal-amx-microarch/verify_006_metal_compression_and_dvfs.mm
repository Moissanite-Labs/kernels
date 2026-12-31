// Clean-room independent adversarial verifier for V007 & V009:
// V007: GPU 128MB/256MB streaming read bandwidth anomaly (643 GB/s at 128MB on const 0x01)
//       Tests 5 patterns at {4, 16, 48, 96, 128, 256} MB:
//         1. zero (0x00)
//         2. const_0x01 (0x01010101)
//         3. low_entropy_q4 (4-bit values 0..15)
//         4. ramp (i & 0xFFFFFFFF)
//         5. prng (xorshift64* incompressible null control!)
//       Verifies exact CPU-recomputed reduction checksum AND reads live IOReport AMC Stats
//       (GFX/GFX1 DRAM & fabric bytes + SLC hits/misses) during 128MB const_0x01 vs 128MB PRNG!
// V009: GPU Synchronous waitUntilCompleted DVFS limit-cycle oscillation vs Pipelined 1296 MHz!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// Dynamic IOReport bindings (clean-room, read-only)
typedef CFDictionaryRef (*IOReportCopyChannelsInGroup_t)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
typedef void* (*IOReportCreateSubscription_t)(void*, CFMutableDictionaryRef, CFMutableDictionaryRef*, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*IOReportCreateSamples_t)(void*, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*IOReportCreateSamplesDelta_t)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef CFStringRef (*IOReportChannelGetChannelName_t)(CFDictionaryRef);
typedef CFStringRef (*IOReportChannelGetSubGroup_t)(CFDictionaryRef);
typedef int64_t (*IOReportSimpleGetIntegerValue_t)(CFDictionaryRef, int32_t);
typedef int (*IOReportChannelGetFormat_t)(CFDictionaryRef);
typedef void (*IOReportIterate_t)(CFDictionaryRef, int (^)(CFDictionaryRef));

struct IORep {
    void *lib;
    IOReportCopyChannelsInGroup_t copyGroup;
    IOReportCreateSubscription_t createSub;
    IOReportCreateSamples_t createSamples;
    IOReportCreateSamplesDelta_t createDelta;
    IOReportChannelGetChannelName_t getName;
    IOReportChannelGetSubGroup_t getSub;
    IOReportSimpleGetIntegerValue_t getSimple;
    IOReportChannelGetFormat_t getFmt;
    IOReportIterate_t iterate;
    void *sub;
    CFMutableDictionaryRef subCh;
};

static int iorep_init(struct IORep *r) {
    memset(r, 0, sizeof(*r));
    r->lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY);
    if (!r->lib) return -1;
    r->copyGroup = (IOReportCopyChannelsInGroup_t)dlsym(r->lib, "IOReportCopyChannelsInGroup");
    r->createSub = (IOReportCreateSubscription_t)dlsym(r->lib, "IOReportCreateSubscription");
    r->createSamples = (IOReportCreateSamples_t)dlsym(r->lib, "IOReportCreateSamples");
    r->createDelta = (IOReportCreateSamplesDelta_t)dlsym(r->lib, "IOReportCreateSamplesDelta");
    r->getName = (IOReportChannelGetChannelName_t)dlsym(r->lib, "IOReportChannelGetChannelName");
    r->getSub = (IOReportChannelGetSubGroup_t)dlsym(r->lib, "IOReportChannelGetSubGroup");
    r->getSimple = (IOReportSimpleGetIntegerValue_t)dlsym(r->lib, "IOReportSimpleGetIntegerValue");
    r->getFmt = (IOReportChannelGetFormat_t)dlsym(r->lib, "IOReportChannelGetFormat");
    r->iterate = (IOReportIterate_t)dlsym(r->lib, "IOReportIterate");
    if (!r->copyGroup || !r->createSub || !r->createSamples || !r->createDelta || !r->iterate) return -2;

    CFDictionaryRef ch = r->copyGroup(CFSTR("AMC Stats"), NULL, 0, 0, 0);
    if (!ch) return -3;
    CFMutableDictionaryRef mch = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, ch);
    CFRelease(ch);
    r->sub = r->createSub(NULL, mch, &r->subCh, 0, NULL);
    CFRelease(mch);
    return (r->sub && r->subCh) ? 0 : -4;
}

static void iorep_print_amc_delta(struct IORep *r, CFDictionaryRef s0, CFDictionaryRef s1, const char *label) {
    if (!r->sub || !s0 || !s1) return;
    CFDictionaryRef delta = r->createDelta(s0, s1, NULL);
    if (!delta) return;
    printf("    [IOReport AMC Stats delta: %s]\n", label);
    r->iterate(delta, ^int(CFDictionaryRef ch) {
        int fmt = r->getFmt(ch);
        if (fmt != 1) return 0; // simple integer counters only
        int64_t val = r->getSimple(ch, 0);
        if (val == 0) return 0;
        CFStringRef name = r->getName(ch);
        CFStringRef sub = r->getSub(ch);
        char nbuf[128] = {0}, sbuf[128] = {0};
        if (name) CFStringGetCString(name, nbuf, sizeof(nbuf), kCFStringEncodingUTF8);
        if (sub) CFStringGetCString(sub, sbuf, sizeof(sbuf), kCFStringEncodingUTF8);
        if (strstr(nbuf, "GFX") || strstr(nbuf, "DCS") || strstr(nbuf, "RD") || strstr(nbuf, "WR") ||
            strstr(sbuf, "Perf") || strstr(nbuf, "SLC") || strstr(nbuf, "HIT") || strstr(nbuf, "MISS") ||
            strstr(nbuf, "DSID") || llabs(val) > 50000000LL) {
            printf("      %-24s | %-36s = %14lld (%.2f MB if bytes)\n", sbuf, nbuf, val, (double)val / 1e6);
        }
        return 0;
    });
    CFRelease(delta);
}

static const char *kMetalSrc = R"(
#include <metal_stdlib>
using namespace metal;

// Streaming read kernel: each thread sums strided uint4 loads across entire buffer.
// Writes exact per-TG XOR+SUM checksum so compiler CANNOT eliminate a single load!
kernel void stream_read_u4(
    device const uint4 *buf [[buffer(0)]],
    device uint *out_sum [[buffer(1)]],
    constant uint &n_vec4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint4 acc = uint4(0);
    for (uint i = gid; i < n_vec4; i += gsz) {
        acc += buf[i];
    }
    uint s = acc.x + acc.y + acc.z + acc.w;
    threadgroup uint tg_buf[256];
    tg_buf[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128; off > 0; off >>= 1) {
        if (tid < off) tg_buf[tid] += tg_buf[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_sum[tgid] = tg_buf[0];
}

// Compute-bound FMA loop for DVFS frequency calibration (~0.6ms at 1296 MHz)
kernel void dvfs_burn(
    device float *out [[buffer(0)]],
    constant uint &iters [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    float a = float(gid & 255) * 0.001f + 1.0f;
    float b = 1.000001f;
    float c = 0.000001f;
    float d = 0.999999f;
    for (uint i = 0; i < iters; i++) {
        a = fma(a, b, c);
        d = fma(d, b, a);
        a = fma(a, d, c);
        d = fma(d, a, b);
    }
    out[gid] = a + d;
}
)";

static void fill_pattern(uint32_t *p, size_t n_u32, int pat, uint32_t *expected_sum) {
    uint32_t sum = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n_u32; i++) {
        uint32_t v = 0;
        if (pat == 0) { // all zero
            v = 0;
        } else if (pat == 1) { // const 0x01 bytes
            v = 0x01010101u;
        } else if (pat == 2) { // Q4-like nibbles (only 16 values per nibble, packed 8 nibbles)
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t r = rng * 0x2545F4914F6CDD1DULL;
            // 2-bit values per byte -> 4 distinct byte values (ultra low entropy)
            v = (uint32_t)((r & 0x03030303u) + 0x01010101u);
        } else if (pat == 3) { // arithmetic ramp
            v = (uint32_t)i;
        } else { // incompressible xorshift64* PRNG
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            v = (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
        }
        p[i] = v;
        sum += v;
    }
    *expected_sum = sum;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("No Metal device\n"); return 1; }
        printf("=== V007 & V009: Clean-Room Metal GPU Compression & DVFS Limit-Cycle Audit ===\n");
        printf("Device: %s\n", dev.name.UTF8String);

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:nil error:&err];
        if (!lib) { printf("Compile err: %s\n", err.localizedDescription.UTF8String); return 1; }

        id<MTLComputePipelineState> readPSO = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stream_read_u4"] error:&err];
        id<MTLComputePipelineState> burnPSO = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"dvfs_burn"] error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];

        struct IORep rep;
        int rep_ok = (iorep_init(&rep) == 0);
        printf("IOReport AMC Stats opened: %s\n\n", rep_ok ? "YES" : "NO");

        // --- PART A: V007 Compression / Bandwidth Test ---
        printf("--- PART A (V007): GPU Streaming Read Bandwidth (decimal GB/s = MiB*1048576 / dt / 1e9) ---\n");
        printf("Using MTLStorageModePrivate (staged via blit) AND MTLStorageModeShared comparison!\n");

        const size_t sizes_mb[] = {4, 16, 48, 96, 128, 256};
        const char *pat_names[] = {"zero_0x00", "const_0x01", "lowent_2b", "ramp_u32", "PRNG_null"};
        const int num_tgs = 2048;
        const int tg_size = 256;
        id<MTLBuffer> outBuf = [dev newBufferWithLength:num_tgs * sizeof(uint32_t) options:MTLResourceStorageModeShared];

        for (int mode = 0; mode < 2; mode++) {
            printf("\nStorageMode = %s:\n", mode == 0 ? "Shared" : "Private(blitted)");
            printf("%-10s | %8s | %8s | %8s | %8s | %8s | %8s\n",
                   "Pattern", "4MB", "16MB", "48MB", "96MB", "128MB", "256MB");
            printf("------------------------------------------------------------------------\n");

            for (int pat = 0; pat < 5; pat++) {
                printf("%-10s", pat_names[pat]);
                for (int si = 0; si < 6; si++) {
                    size_t bytes = sizes_mb[si] * 1024ULL * 1024ULL;
                    uint32_t n_vec4 = (uint32_t)(bytes / 16);

                    id<MTLBuffer> stage = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                    uint32_t expected_sum = 0;
                    fill_pattern((uint32_t *)stage.contents, bytes / 4, pat, &expected_sum);

                    id<MTLBuffer> testBuf = stage;
                    if (mode == 1) {
                        testBuf = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
                        id<MTLCommandBuffer> bcb = [q commandBuffer];
                        id<MTLBlitCommandEncoder> be = [bcb blitCommandEncoder];
                        [be copyFromBuffer:stage sourceOffset:0 toBuffer:testBuf destinationOffset:0 size:bytes];
                        [be endEncoding];
                        [bcb commit];
                        [bcb waitUntilCompleted];
                    }

                    // Warmup GPU DVFS to 1296 MHz with pipelined dispatches
                    int warm = (sizes_mb[si] <= 48) ? 20 : 6;
                    for (int w = 0; w < warm; w++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:readPSO];
                        [enc setBuffer:testBuf offset:0 atIndex:0];
                        [enc setBuffer:outBuf offset:0 atIndex:1];
                        [enc setBytes:&n_vec4 length:4 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                    }

                    // Measure pipelined CBs seamlessly after warmup (NO waitUntilCompleted bubble!)
                    int nruns = (sizes_mb[si] <= 48) ? 20 : 10;
                    int log_amc = (rep_ok && sizes_mb[si] == 128 && (pat == 1 || pat == 4));

                    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:nruns];
                    for (int r = 0; r < nruns; r++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:readPSO];
                        [enc setBuffer:testBuf offset:0 atIndex:0];
                        [enc setBuffer:outBuf offset:0 atIndex:1];
                        [enc setBytes:&n_vec4 length:4 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cbs addObject:cb];
                    }
                    [cbs.lastObject waitUntilCompleted];

                    // Verify exact checksum from last dispatch!
                    uint32_t *outp = (uint32_t *)outBuf.contents;
                    uint32_t gpu_sum = 0;
                    for (int t = 0; t < num_tgs; t++) gpu_sum += outp[t];
                    if (gpu_sum != expected_sum) {
                        fprintf(stderr, "\nCHECKSUM MISMATCH mode=%d pat=%s sz=%zuMB: gpu=0x%08x exp=0x%08x\n",
                                mode, pat_names[pat], sizes_mb[si], gpu_sum, expected_sum);
                    }

                    double bws[32];
                    for (int r = 0; r < nruns; r++) {
                        double dt = cbs[r].GPUEndTime - cbs[r].GPUStartTime;
                        bws[r] = (double)bytes / dt / 1e9;
                    }
                    qsort(bws, nruns, sizeof(double), cmp_d);
                    printf(" | %8.1f", bws[nruns / 2]);

                    // Separate isolated IOReport AMC pass AFTER timing completes (zero bubble on timing!)
                    if (log_amc) {
                        CFDictionaryRef s0 = rep.createSamples(rep.sub, rep.subCh, NULL);
                        NSMutableArray<id<MTLCommandBuffer>> *acbs = [NSMutableArray arrayWithCapacity:nruns];
                        for (int r = 0; r < nruns; r++) {
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:readPSO];
                            [enc setBuffer:testBuf offset:0 atIndex:0];
                            [enc setBuffer:outBuf offset:0 atIndex:1];
                            [enc setBytes:&n_vec4 length:4 atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
                            [enc endEncoding];
                            [cb commit];
                            [acbs addObject:cb];
                        }
                        [acbs.lastObject waitUntilCompleted];
                        CFDictionaryRef s1 = rep.createSamples(rep.sub, rep.subCh, NULL);
                        printf("\n");
                        char lbl[128];
                        snprintf(lbl, sizeof(lbl), "mode=%s pat=%s 128MiB x %d (total=%.2f MB)",
                                 mode == 0 ? "Shared" : "Private", pat_names[pat], nruns, (double)nruns * (double)bytes / 1e6);
                        iorep_print_amc_delta(&rep, s0, s1, lbl);
                        CFRelease(s0);
                        CFRelease(s1);
                        printf("%-10s", "(cont)");
                    }
                }
                printf("\n");
            }
        }

        // --- PART B: V009 Synchronous vs Pipelined GPU DVFS Limit-Cycle ---
        printf("\n--- PART B (V009): GPU DVFS Ramp — Pipelined vs Synchronous waitUntilCompleted ---\n");
        const int burn_tgs = 64;
        const int burn_tg_sz = 256;
        uint32_t burn_iters = 4000;
        id<MTLBuffer> burnOut = [dev newBufferWithLength:burn_tgs * burn_tg_sz * sizeof(float) options:MTLResourceStorageModeShared];

        // 1. Sleep 2.0s to cool GPU DVFS to idle
        printf("Cooling GPU idle 2.0s before Pipelined test...\n");
        usleep(2000000);
        const int NCB = 90;
        NSMutableArray<id<MTLCommandBuffer>> *pcbs = [NSMutableArray arrayWithCapacity:NCB];
        for (int i = 0; i < NCB; i++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:burnPSO];
            [enc setBuffer:burnOut offset:0 atIndex:0];
            [enc setBytes:&burn_iters length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(burn_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(burn_tg_sz, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [pcbs addObject:cb];
        }
        [pcbs.lastObject waitUntilCompleted];
        double p_t0 = pcbs[0].GPUStartTime;
        double p_min = 1e9;
        for (int i = 0; i < NCB; i++) {
            double dur = (pcbs[i].GPUEndTime - pcbs[i].GPUStartTime) * 1e6;
            if (dur < p_min) p_min = dur;
        }
        printf("Pipelined min GPU duration = %.1f us (assume 1296.0 MHz). Per-CB trace:\n", p_min);
        for (int i = 0; i < NCB; i++) {
            double dur = (pcbs[i].GPUEndTime - pcbs[i].GPUStartTime) * 1e6;
            double gap = (i > 0) ? (pcbs[i].GPUStartTime - pcbs[i-1].GPUEndTime) * 1e6 : 0.0;
            double est_mhz = 1296.0 * (p_min / dur);
            if (i < 20 || i >= NCB - 5) {
                printf("  pipe[%2d] t=%6.2fms | dur=%7.1f us | gap=%6.1f us | est=%6.1f MHz\n",
                       i, (pcbs[i].GPUStartTime - p_t0) * 1e3, dur, gap, est_mhz);
            }
        }

        // 2. Sleep 2.0s then run Synchronous waitUntilCompleted per CB!
        printf("\nCooling GPU idle 2.0s before Synchronous waitUntilCompleted test...\n");
        usleep(2000000);
        double s_durs[60], s_starts[60], s_gaps[60];
        double prev_end = 0;
        for (int i = 0; i < 60; i++) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:burnPSO];
            [enc setBuffer:burnOut offset:0 atIndex:0];
            [enc setBytes:&burn_iters length:4 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(burn_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(burn_tg_sz, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            s_starts[i] = cb.GPUStartTime;
            s_durs[i] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
            s_gaps[i] = (i > 0) ? (cb.GPUStartTime - prev_end) * 1e6 : 0.0;
            prev_end = cb.GPUEndTime;
        }
        printf("Synchronous waitUntilCompleted trace (relative to pipelined 1296 MHz = %.1f us):\n", p_min);
        for (int i = 0; i < 45; i++) {
            double est_mhz = 1296.0 * (p_min / s_durs[i]);
            printf("  sync[%2d] t=%6.2fms | dur=%7.1f us | gap=%6.1f us | est=%6.1f MHz\n",
                   i, (s_starts[i] - s_starts[0]) * 1e3, s_durs[i], s_gaps[i], est_mhz);
        }
    }
    return 0;
}
