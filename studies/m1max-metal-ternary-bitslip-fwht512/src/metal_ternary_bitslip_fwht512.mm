// Clean-Room Apple7 Metal Ternary Bit-Slip + 5-Trits/Byte + Zero-TGEM FWHT-512 Study
//
// First-principles clean-room implementation and live Apple M1 Max Metal benchmark:
//   - Part E: Exact integer/rational proofs & live GPU unit certificates:
//       * Base-3 5-trits/byte codec bijection (0..242 <-> {-1,0,+1}^5; 243..255 fail-closed)
//       * Exact 143/80 = 1.7875 bits/weight superblock layout (640 w = 128 B trits + 5*(1 B log-scale + 2 B 8x2-bit gains))
//       * Exhaustive 65,536-pattern IEEE-754 binary16 bit-slip mask (0xC000C000u -> {+0,-0,+2,-2} * 0.5, 0 NaN/Inf)
//       * Exact binary16 dyadic gain LUT {635/1024, 1761/2048, 1147/1024, 379/256} (0x38F6/3AE1/3C7B/3DEC)
//         versus FP32 decimal {0.62, 0.86, 1.12, 1.48} drift
//       * Orthogonal 9-stage Sylvester FWHT-512 + Rademacher diagonal D_512 (register-only vs TGEM)
//   - Experiment 1: Zero-TGEM Register-Only FWHT-512 + D_512 (32 lanes x 16 regs: 4 local + 5 simd_shuffle_xor)
//                   vs Radix-2 TGEM (unpadded & padded, 10 barriers/iter) and Radix-8 TGEM (2,048 B, 2-3 barriers/iter)
//   - Experiment 2: Cold-DRAM Ring-Buffered GEMV across Apache-2.0 shapes (2560x2560, 4096x2560, 10240x2560, 2560x10240)
//                   comparing dense FP16 (16 bpw), unpacked 2-bit bit-slip (2.1875 bpw), packed 5-trits/byte branch/arith
//                   (1.7875 bpw), packed 5-trits/byte bit-slip unchecked (1.7875 bpw, matched to 2-bit), packed 5-trits/byte
//                   bit-slip checked (1.7875 bpw, fail-closed poison), and fused 1-CB FWHT-512 + 5-trits/byte bit-slip,
//                   with P6=1296 MHz residency lock, IOReport DCS DRAM bytes (>=50 ms window), and strict Tick-2 SMC PHPC+PMVR.
//   - Experiment 3: 128-Prompt Live Metal Packed-vs-Unpacked Parity Gate (normal, sparse, outlier, subnormal regimes)
//                   + Exhaustive 13-Code Illegal Byte (243..255) Fail-Closed Poison Tests.
//
// Zero external non-Apache code, weights, or outputs. Portable HAVE_M1MAX_SENSE=0/1 builds with -Wall -Wextra -Werror.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#ifndef HAVE_M1MAX_SENSE
#define HAVE_M1MAX_SENSE 0
#endif

#if HAVE_M1MAX_SENSE
#include "m1max_sense.h"
#else
typedef struct m1max_sense_ctx m1max_sense_ctx_t;
typedef struct { uint64_t cntvct_ticks; } m1max_ior_snapshot_t;
typedef struct {
    double duration_s;
    int64_t gfx_fabric_rd_bytes;
    int64_t gfx_dcs_rd_bytes;
    int64_t gpu_energy_nj;
    double gpu_avg_watts;
    double gpuph_weighted_mhz;
    double gpuph_active_duty;
    int32_t gpuph_p6_locked;
} m1max_ior_delta_t;
static inline m1max_sense_ctx_t *m1max_sense_create(void) { return nullptr; }
static inline void m1max_sense_destroy(m1max_sense_ctx_t *) {}
static inline uint64_t m1max_read_cntfrq(void) {
    uint64_t v = 24000000ULL;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}
static inline int m1max_ior_snapshot(m1max_sense_ctx_t *, m1max_ior_snapshot_t *) { return -1; }
static inline int m1max_ior_compute_delta(const m1max_ior_snapshot_t *, const m1max_ior_snapshot_t *,
                                          int64_t, m1max_ior_delta_t *o) {
    memset(o, 0, sizeof(*o));
    return -1;
}
static inline int m1max_smc_read_f32(m1max_sense_ctx_t *, const char[5], float *, uint32_t *) { return -1; }
#endif

static inline uint64_t read_cntvct_ser() {
    uint64_t v;
    asm volatile("isb\nmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t sm64_next(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static bool check_cb_ok(id<MTLCommandBuffer> cb, const char *ctx) {
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "ERROR: Metal command buffer failed in %s (status=%ld)\n", ctx, (long)[cb status]);
        return false;
    }
    return true;
}

/* Strict Tick-2 AppleSMC rail tracker: requires BOTH PHPC > 0 AND PMVR > 0 on a fresh 1 Hz tick. */
struct SmcPowerReading {
    double phpc_w     = 0.0;
    double pmvr_w     = 0.0;
    double rail_sum_w = 0.0;
    int valid         = 0;
};

struct SmcTickTracker {
    uint32_t init_phpc_bits = 0;
    uint32_t last_phpc_bits = 0;
    int ticks_seen = 0;
    SmcPowerReading reading;
};

static SmcTickTracker smc_tracker_start(m1max_sense_ctx_t *sense) {
    SmcTickTracker tr;
    if (!sense) return tr;
    float v = 0.0f;
    uint32_t b = 0;
    if (m1max_smc_read_f32(sense, "PHPC", &v, &b) == 0) {
        tr.init_phpc_bits = b;
        tr.last_phpc_bits = b;
    }
    return tr;
}

static bool smc_tracker_poll(m1max_sense_ctx_t *sense, SmcTickTracker &tr) {
    if (!sense || tr.reading.valid) return tr.reading.valid != 0;
    float vp = 0.0f, vm = 0.0f;
    uint32_t bp = 0, bm = 0;
    if (m1max_smc_read_f32(sense, "PHPC", &vp, &bp) == 0 && bp != tr.last_phpc_bits) {
        tr.last_phpc_bits = bp;
        tr.ticks_seen++;
        if (tr.ticks_seen >= 2 && m1max_smc_read_f32(sense, "PMVR", &vm, &bm) == 0 &&
            std::isfinite(vp) && std::isfinite(vm) && vp > 0.0f && vm > 0.0f) {
            tr.reading.phpc_w     = (double)vp;
            tr.reading.pmvr_w     = (double)vm;
            tr.reading.rail_sum_w = (double)vp + (double)vm;
            tr.reading.valid      = 1;
            return true;
        }
    }
    return false;
}

/* Exact dyadic binary16 gain LUT vs FP32 decimal gain LUT */
static constexpr double kGainF16[4] = {
    635.0 / 1024.0,   /* 0x38F6 = 0.6201171875  */
    1761.0 / 2048.0,  /* 0x3AE1 = 0.85986328125 */
    1147.0 / 1024.0,  /* 0x3C7B = 1.1201171875  */
    379.0 / 256.0     /* 0x3DEC = 1.48046875    */
};
static constexpr uint16_t kGainF16Hex[4] = {0x38F6u, 0x3AE1u, 0x3C7Bu, 0x3DECu};
static constexpr double kGainF32Dec[4]   = {0.62, 0.86, 1.12, 1.48};
static constexpr double kInvSqrt512_d    = 0.044194173824159216; /* 1 / sqrt(512) */

static inline uint16_t f32_to_f16_rne(float f) {
    __fp16 h = (__fp16)f;
    uint16_t bits = 0;
    memcpy(&bits, &h, 2);
    return bits;
}

static inline float f16_to_f32(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return (float)h;
}

/* Exact log-scale table: scale(s) = float(2^((s - 128) / 16)) -> finite, positive, bit-exact across CPU & GPU */
static void build_log_scale_table(float out[256]) {
    for (int s = 0; s < 256; ++s) {
        out[s] = (float)std::exp2(((double)s - 128.0) / 16.0);
    }
}

/* Build 256-entry uint32 bit-slip table (1 KiB):
 *   Legal byte b in 0..242 encodes (t0,t1,t2,t3,t4) in {-1,0,+1}^5 via d_i = t_i + 1:
 *     trit -> 2-bit IEEE-754 binary16 top bits: 0 -> 00 (+0.0), +1 -> 01 (+2.0), -1 -> 11 (-2.0)
 *     t0 -> bits [15:14], t1 -> bits [31:30]  => c & 0xC000C000u       decodes half2(t0, t1)*2
 *     t2 -> bits [13:12], t3 -> bits [29:28]  => (c << 2) & 0xC000C000u decodes half2(t2, t3)*2
 *     t4 -> bits [11:10]                      => (c << 4) & 0xC000u     decodes half(t4)*2
 *     bit 0 = 0 (valid)
 *   Illegal byte b in 243..255 -> 0x00000001u (bit 0 = 1 poison flag, zero data bits). */
static inline uint32_t trit_to_slip2(int t) {
    if (t == 1)  return 1u; /* 01 -> 0x4000 -> +2.0h */
    if (t == -1) return 3u; /* 11 -> 0xC000 -> -2.0h */
    return 0u;              /* 00 -> 0x0000 -> +0.0h */
}

static void build_trit_slip_table(uint32_t tbl[256]) {
    for (int b = 0; b < 256; ++b) {
        if (b >= 243) {
            tbl[b] = 1u; /* poison bit 0 = 1 */
        } else {
            int rem = b;
            int t[5];
            for (int i = 0; i < 5; ++i) {
                t[i] = (rem % 3) - 1;
                rem /= 3;
            }
            uint32_t c = (trit_to_slip2(t[0]) << 14)
                       | (trit_to_slip2(t[1]) << 30)
                       | (trit_to_slip2(t[2]) << 12)
                       | (trit_to_slip2(t[3]) << 28)
                       | (trit_to_slip2(t[4]) << 10);
            tbl[b] = c;
        }
    }
}

static inline uint8_t encode_5trits(const int8_t t[5]) {
    return (uint8_t)((t[0] + 1) + 3 * (t[1] + 1) + 9 * (t[2] + 1) + 27 * (t[3] + 1) + 81 * (t[4] + 1));
}

/* Pack 16 trits into 1 uint32_t for direct 2-bit bit-slip:
 *   For pair k in 0..7: t[2k] -> bits [15-2k : 14-2k], t[2k+1] -> bits [31-2k : 30-2k]
 *   So ((w32 << (2*k)) & 0xC000C000u) decodes half2(t[2k], t[2k+1]) * 2 in TWO ops! */
static inline uint32_t pack_16trits_u32(const int8_t t[16]) {
    uint32_t w = 0u;
    for (int k = 0; k < 8; ++k) {
        w |= (trit_to_slip2(t[2 * k])     << (14 - 2 * k));
        w |= (trit_to_slip2(t[2 * k + 1]) << (30 - 2 * k));
    }
    return w;
}

/* Exact FP64 Sylvester FWHT-512 + Rademacher diagonal D_512 */
static void cpu_fwht512_d512_fp64(const double *in, const int8_t *diag, double *out, uint32_t n_blocks) {
    for (uint32_t blk = 0; blk < n_blocks; ++blk) {
        double tmp[512];
        const double *src = in + (size_t)blk * 512u;
        const int8_t *d   = diag + (size_t)blk * 512u;
        for (int i = 0; i < 512; ++i) tmp[i] = src[i] * (double)d[i];
        for (int len = 1; len < 512; len <<= 1) {
            for (int i = 0; i < 512; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    double u = tmp[i + j];
                    double v = tmp[i + j + len];
                    tmp[i + j]       = u + v;
                    tmp[i + j + len] = u - v;
                }
            }
        }
        double *dst = out + (size_t)blk * 512u;
        for (int i = 0; i < 512; ++i) dst[i] = tmp[i] * kInvSqrt512_d;
    }
}

/* ---------- Metal Shader Source (Clean-Room Apple7) ---------- */
static const char *kMetalSrc = R"(
#include <metal_stdlib>
using namespace metal;

constant uint GAIN_MODE    [[function_constant(0)]]; /* 0 = exact binary16 dyadic LUT, 1 = FP32 decimal LUT */
constant uint TGEM_PAD     [[function_constant(1)]]; /* 0 = 512-float TGEM, 1 = padded TGEM for radix-2 FWHT-512 */
constant uint CHECK_POISON [[function_constant(2)]]; /* 1 = fail-closed illegal-byte check, 0 = unchecked */

constant float kInvSqrt512 = 0.04419417382415922f;

inline float get_gain_lut(uint idx) {
    if (GAIN_MODE == 0u) {
        /* Exact binary16 dyadic constants: {635/1024, 1761/2048, 1147/1024, 379/256} */
        constexpr float lut_f16[4] = {0.6201171875f, 0.85986328125f, 1.1201171875f, 1.48046875f};
        return lut_f16[idx & 3u];
    } else {
        /* FP32 decimal constants: {0.62, 0.86, 1.12, 1.48} */
        constexpr float lut_f32[4] = {0.62f, 0.86f, 1.12f, 1.48f};
        return lut_f32[idx & 3u];
    }
}

/* P6 DVFS warmup kernel */
kernel void p6_warmup_fma(device float *out [[buffer(0)]],
                          constant uint &iters [[buffer(1)]],
                          uint tid [[thread_position_in_grid]]) {
    float4 a = float4(1.0001f + float(tid & 7u) * 1e-4f);
    float4 b = float4(0.9999f);
    float4 c = float4(0.5f);
    for (uint i = 0; i < iters; ++i) {
        a = fma(a, b, c);
        b = fma(b, a, c);
        c = fma(c, a, b);
        a = fma(a, c, b);
    }
    if (tid < 256u) out[tid] = a.x + b.y + c.z + a.w;
}

/* Part E GPU Unit Cert 1: Exhaustive 65,536-pattern binary16 bit-slip check (mask 0xC000C000u -> {+0,-0,+2,-2}*0.5) */
kernel void cert_bitslip_u16_gpu(device atomic_uint *stats [[buffer(0)]],
                                 uint tid [[thread_position_in_grid]]) {
    if (tid >= 65536u) return;
    /* Test both low half (tid) and high half (tid ^ 0xA55Au) simultaneously via 0xC000C000u */
    uint32_t hi = (tid ^ 0xA55Au) & 0xFFFFu;
    uint32_t raw = tid | (hi << 16);
    uint32_t masked = raw & 0xC000C000u;
    half2 h = as_type<half2>(masked) * half2(0.5h);
    uint16_t lo_b = as_type<ushort>(h.x);
    uint16_t hi_b = as_type<ushort>(h.y);

    /* Check NaN/Inf on both lanes */
    if (isnan(h.x) || isinf(h.x) || isnan(h.y) || isinf(h.y)) {
        atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    }
    /* Expected exact binary16 bit pattern after * 0.5h:
     *   top2=00 -> 0x0000 (+0.0h), top2=01 -> 0x3C00 (+1.0h),
     *   top2=10 -> 0x8000 (-0.0h), top2=11 -> 0xBC00 (-1.0h) */
    uint t_lo = (tid >> 14) & 3u;
    uint t_hi = (hi  >> 14) & 3u;
    uint16_t exp_lo = (t_lo == 0u) ? 0x0000u : (t_lo == 1u) ? 0x3C00u : (t_lo == 2u) ? 0x8000u : 0xBC00u;
    uint16_t exp_hi = (t_hi == 0u) ? 0x0000u : (t_hi == 1u) ? 0x3C00u : (t_hi == 2u) ? 0x8000u : 0xBC00u;
    if (lo_b != exp_lo || hi_b != exp_hi) {
        atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
    }
    /* Histogram counts of low lane: stats[2..5] -> {+0, +1, -0, -1} */
    atomic_fetch_add_explicit(&stats[2u + t_lo], 1u, memory_order_relaxed);
}

/* Part E GPU Unit Cert 2: Exhaustive 256-byte base-3 codec + bit-slip vs integer reference */
kernel void cert_codec_256_gpu(constant uint32_t *trit_slip [[buffer(0)]],
                               device atomic_uint *errs     [[buffer(1)]],
                               uint tid [[thread_position_in_grid]]) {
    if (tid >= 256u) return;
    uint32_t c = trit_slip[tid];
    if (tid >= 243u) {
        if ((c & 1u) == 0u) atomic_fetch_add_explicit(&errs[0], 1u, memory_order_relaxed);
        return;
    }
    if ((c & 1u) != 0u) atomic_fetch_add_explicit(&errs[0], 1u, memory_order_relaxed);
    half2 h01 = as_type<half2>(c & 0xC000C000u) * half2(0.5h);
    half2 h23 = as_type<half2>((c << 2) & 0xC000C000u) * half2(0.5h);
    half  h4  = as_type<half>(ushort((c << 4) & 0xC000u)) * half(0.5h);
    float got[5] = {float(h01.x), float(h01.y), float(h23.x), float(h23.y), float(h4)};
    uint rem = tid;
    for (uint i = 0; i < 5u; ++i) {
        float exp_v = float(int(rem % 3u) - 1);
        rem /= 3u;
        if (got[i] != exp_v) atomic_fetch_add_explicit(&errs[1], 1u, memory_order_relaxed);
    }
}

/* =========================================================================
 * EXPERIMENT 1: Zero-TGEM Register-Only FWHT-512 + D_512 vs TGEM Control
 *   Each SIMDgroup (32 lanes) transforms 1 block of 512 floats (16 regs/lane):
 *   Stages 0..3 (strides 1,2,4,8): pure thread-local registers
 *   Stages 4..8 (strides 16,32,64,128,256): 5 simd_shuffle_xor stages
 *   ZERO threadgroup memory, ZERO bank conflicts, ZERO threadgroup_barrier!
 * ========================================================================= */
kernel void fwht512_d512_reg(device const float *in_x   [[buffer(0)]],
                             device const char  *diag   [[buffer(1)]],
                             device float       *out_x  [[buffer(2)]],
                             constant uint      &n_blks [[buffer(3)]],
                             constant uint      &iters  [[buffer(4)]],
                             uint sg_id                 [[simdgroup_index_in_threadgroup]],
                             uint tg_id                 [[threadgroup_position_in_grid]],
                             uint lane                  [[thread_index_in_simdgroup]],
                             uint sgs_per_tg            [[simdgroups_per_threadgroup]]) {
    uint blk = tg_id * sgs_per_tg + sg_id;
    if (blk >= n_blks) return;
    uint base = blk * 512u + lane * 16u;

    float r[16];
    #pragma unroll
    for (uint j = 0; j < 16u; ++j) {
        r[j] = in_x[base + j] * float(diag[base + j]);
    }

    for (uint it = 0; it < iters; ++it) {
        /* Stage 0: stride 1 */
        #pragma unroll
        for (uint i = 0; i < 16u; i += 2u) {
            float a = r[i], b = r[i + 1u];
            r[i] = a + b; r[i + 1u] = a - b;
        }
        /* Stage 1: stride 2 */
        #pragma unroll
        for (uint i = 0; i < 16u; i += 4u) {
            float a0 = r[i], b0 = r[i + 2u]; r[i] = a0 + b0; r[i + 2u] = a0 - b0;
            float a1 = r[i + 1u], b1 = r[i + 3u]; r[i + 1u] = a1 + b1; r[i + 3u] = a1 - b1;
        }
        /* Stage 2: stride 4 */
        #pragma unroll
        for (uint i = 0; i < 16u; i += 8u) {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                float a = r[i + j], b = r[i + j + 4u];
                r[i + j] = a + b; r[i + j + 4u] = a - b;
            }
        }
        /* Stage 3: stride 8 */
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            float a = r[j], b = r[j + 8u];
            r[j] = a + b; r[j + 8u] = a - b;
        }
        /* Stages 4..8: cross-lane simd_shuffle_xor (deltas 1, 2, 4, 8, 16) */
        #pragma unroll
        for (uint s = 0; s < 5u; ++s) {
            ushort delta = ushort(1u << s);
            bool hi = ((lane & uint(delta)) != 0u);
            #pragma unroll
            for (uint j = 0; j < 16u; ++j) {
                float other = simd_shuffle_xor(r[j], delta);
                r[j] = hi ? (other - r[j]) : (r[j] + other);
            }
        }
        #pragma unroll
        for (uint j = 0; j < 16u; ++j) r[j] *= kInvSqrt512;
    }

    #pragma unroll
    for (uint j = 0; j < 16u; ++j) out_x[base + j] = r[j];
}

/* TGEM-Staged FWHT-512 + D_512 Control (1 block of 512 per TG, 128 threads/TG, dynamic TGEM) */
inline uint tgem_fwht_idx(uint i) {
    return (TGEM_PAD == 0u) ? i : (i + (i >> 5));
}

kernel void fwht512_d512_tgem(device const float *in_x   [[buffer(0)]],
                              device const char  *diag   [[buffer(1)]],
                              device float       *out_x  [[buffer(2)]],
                              constant uint      &n_blks [[buffer(3)]],
                              constant uint      &iters  [[buffer(4)]],
                              threadgroup float  *smem   [[threadgroup(0)]],
                              uint blk                   [[threadgroup_position_in_grid]],
                              uint tid                   [[thread_index_in_threadgroup]]) {
    if (blk >= n_blks) return;
    uint base = blk * 512u;
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        uint idx = tid + k * 128u;
        smem[tgem_fwht_idx(idx)] = in_x[base + idx] * float(diag[base + idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0; it < iters; ++it) {
        for (uint len = 1u; len < 512u; len <<= 1) {
            uint mask = len - 1u;
            #pragma unroll
            for (uint p = 0; p < 2u; ++p) {
                uint pair_id = tid + p * 128u; /* 0..255 */
                uint i0 = ((pair_id & ~mask) << 1) | (pair_id & mask);
                uint i1 = i0 + len;
                uint p0 = tgem_fwht_idx(i0);
                uint p1 = tgem_fwht_idx(i1);
                float a = smem[p0];
                float b = smem[p1];
                smem[p0] = a + b;
                smem[p1] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            uint idx = tid + k * 128u;
            smem[tgem_fwht_idx(idx)] *= kInvSqrt512;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        uint idx = tid + k * 128u;
        out_x[base + idx] = smem[tgem_fwht_idx(idx)];
    }
}

/* Radix-8 TGEM-Staged FWHT-512 + D_512 Control (H_512 = H_8 x H_8 x H_8, 64 threads/TG, 2,048 B TGEM).
 * Uses only 2 threadgroup barriers for 1 iteration (3 per iteration in multi-iter loops) vs 10 for radix-2. */
inline void fwht8_reg(thread float v[8]) {
    float a0 = v[0] + v[1], b0 = v[0] - v[1];
    float a1 = v[2] + v[3], b1 = v[2] - v[3];
    float a2 = v[4] + v[5], b2 = v[4] - v[5];
    float a3 = v[6] + v[7], b3 = v[6] - v[7];

    float c0 = a0 + a1, d0 = a0 - a1;
    float c1 = b0 + b1, d1 = b0 - b1;
    float c2 = a2 + a3, d2 = a2 - a3;
    float c3 = b2 + b3, d3 = b2 - b3;

    v[0] = c0 + c2; v[4] = c0 - c2;
    v[1] = c1 + c3; v[5] = c1 - c3;
    v[2] = d0 + d2; v[6] = d0 - d2;
    v[3] = d1 + d3; v[7] = d1 - d3;
}

kernel void fwht512_d512_tgem_radix8(device const float *in_x   [[buffer(0)]],
                                     device const char  *diag   [[buffer(1)]],
                                     device float       *out_x  [[buffer(2)]],
                                     constant uint      &n_blks [[buffer(3)]],
                                     constant uint      &iters  [[buffer(4)]],
                                     threadgroup float  *smem   [[threadgroup(0)]],
                                     uint blk                   [[threadgroup_position_in_grid]],
                                     uint tid                   [[thread_index_in_threadgroup]]) {
    if (blk >= n_blks) return;
    uint base = blk * 512u;
    uint a_id = tid >> 3;
    uint c_id = tid & 7u;
    float v[8];

    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint idx = k * 64u + tid;
        v[k] = in_x[base + idx] * float(diag[base + idx]);
    }

    for (uint it = 0; it < iters; ++it) {
        if (it > 0u) {
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) v[k] = smem[k * 64u + tid];
        }
        /* Pass 1: a-axis (stride 64) */
        fwht8_reg(v);
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) smem[k * 64u + tid] = v[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Pass 2: b-axis (stride 8) */
        #pragma unroll
        for (uint b = 0; b < 8u; ++b) v[b] = smem[a_id * 64u + b * 8u + c_id];
        fwht8_reg(v);
        #pragma unroll
        for (uint b = 0; b < 8u; ++b) smem[a_id * 64u + b * 8u + c_id] = v[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* Pass 3: c-axis (stride 1) + normalize */
        #pragma unroll
        for (uint c = 0; c < 8u; ++c) v[c] = smem[tid * 8u + c];
        fwht8_reg(v);
        #pragma unroll
        for (uint c = 0; c < 8u; ++c) v[c] *= kInvSqrt512;

        if (it + 1u < iters) {
            #pragma unroll
            for (uint c = 0; c < 8u; ++c) smem[tid * 8u + c] = v[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            device float4 *o4 = (device float4 *)(out_x + base + tid * 8u);
            o4[0] = float4(v[0], v[1], v[2], v[3]);
            o4[1] = float4(v[4], v[5], v[6], v[7]);
        }
    }
}

/* =========================================================================
 * EXPERIMENT 2 & 3: Symmetric 4-Rows/SIMDgroup GEMV Kernels (2 SGs/TG = 64 thr/TG = 8 rows/TG)
 *   All 4 GEMV arms share identical 4-row x-in-register reuse and FP32 accumulation:
 *   - gemv_dense_fp16:         16.0 bpw FP16 baseline (coalesced half4 loads)
 *   - gemv_unpacked_2b_bitslip: 2.1875 bpw (16 trits/uint32 direct 0xC000C000u bit-slip, *0.5 in scale)
 *   - gemv_packed_5t_branch:   1.7875 bpw (143/80 exact, integer base-3 % 3 / 3 decode)
 *   - gemv_packed_5t_bitslip:  1.7875 bpw (143/80 exact, 1 KiB kTritSlip + 0xC000C000u bit-slip, *0.5 in scale)
 * ========================================================================= */

kernel void gemv_dense_fp16(device const half  *W     [[buffer(0)]],
                            device const float *x     [[buffer(1)]],
                            device float       *y     [[buffer(2)]],
                            constant uint      &M     [[buffer(3)]],
                            constant uint      &K     [[buffer(4)]],
                            uint sg_id                [[simdgroup_index_in_threadgroup]],
                            uint tg_id                [[threadgroup_position_in_grid]],
                            uint lane                 [[thread_index_in_simdgroup]]) {
    uint r0 = (tg_id * 2u + sg_id) * 4u;
    if (r0 >= M) return;
    uint k4 = K >> 2;
    device const float4 *x4 = (device const float4 *)x;
    device const half4 *w0 = (device const half4 *)(W + (size_t)(r0 + 0u) * K);
    device const half4 *w1 = (device const half4 *)(W + (size_t)(r0 + 1u) * K);
    device const half4 *w2 = (device const half4 *)(W + (size_t)(r0 + 2u) * K);
    device const half4 *w3 = (device const half4 *)(W + (size_t)(r0 + 3u) * K);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = x4[i];
        a0 += dot(float4(w0[i]), xv);
        a1 += dot(float4(w1[i]), xv);
        a2 += dot(float4(w2[i]), xv);
        a3 += dot(float4(w3[i]), xv);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        y[r0 + 0u] = a0; y[r0 + 1u] = a1; y[r0 + 2u] = a2; y[r0 + 3u] = a3;
    }
}

/* Unpacked 2-bit bit-slip (2.1875 bpw), 4 rows/SIMDgroup sharing float4 x in registers, *0.5 absorbed in scale */
kernel void gemv_unpacked_2b_bitslip(device const uint32_t *W_u32  [[buffer(0)]],
                                     device const uint8_t  *scales [[buffer(1)]],
                                     device const uint16_t *gains  [[buffer(2)]],
                                     constant float        *log_s  [[buffer(3)]],
                                     device const float    *x      [[buffer(4)]],
                                     device float          *y      [[buffer(5)]],
                                     constant uint         &M      [[buffer(6)]],
                                     constant uint         &K      [[buffer(7)]],
                                     uint sg_id                    [[simdgroup_index_in_threadgroup]],
                                     uint tg_id                    [[threadgroup_position_in_grid]],
                                     uint lane                     [[thread_index_in_simdgroup]]) {
    uint r0 = (tg_id * 2u + sg_id) * 4u;
    if (r0 >= M) return;
    uint n_sb16 = K >> 4;
    uint n_g128 = K >> 7;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint sb = lane; sb < n_sb16; sb += 32u) {
        uint g = sb >> 3;
        uint loc = sb & 7u;
        device const float4 *x4 = (device const float4 *)(x + sb * 16u);
        float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
        #pragma unroll
        for (uint rr = 0; rr < 4u; ++rr) {
            uint row = r0 + rr;
            uint g_idx = (uint(gains[(size_t)row * n_g128 + g]) >> (2u * loc)) & 3u;
            float eff_s = 0.5f * log_s[scales[(size_t)row * n_g128 + g]] * get_gain_lut(g_idx);
            uint32_t w32 = W_u32[(size_t)row * n_sb16 + sb];
            half2 t0 = as_type<half2>((w32 <<  0u) & 0xC000C000u);
            half2 t1 = as_type<half2>((w32 <<  2u) & 0xC000C000u);
            half2 t2 = as_type<half2>((w32 <<  4u) & 0xC000C000u);
            half2 t3 = as_type<half2>((w32 <<  6u) & 0xC000C000u);
            half2 t4 = as_type<half2>((w32 <<  8u) & 0xC000C000u);
            half2 t5 = as_type<half2>((w32 << 10u) & 0xC000C000u);
            half2 t6 = as_type<half2>((w32 << 12u) & 0xC000C000u);
            half2 t7 = as_type<half2>((w32 << 14u) & 0xC000C000u);
            float sub = dot(float4(t0.x, t0.y, t1.x, t1.y), xv0)
                      + dot(float4(t2.x, t2.y, t3.x, t3.y), xv1)
                      + dot(float4(t4.x, t4.y, t5.x, t5.y), xv2)
                      + dot(float4(t6.x, t6.y, t7.x, t7.y), xv3);
            acc[rr] += sub * eff_s;
        }
    }
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) acc[rr] = simd_sum(acc[rr]);
    if (lane == 0u) {
        y[r0 + 0u] = acc[0]; y[r0 + 1u] = acc[1]; y[r0 + 2u] = acc[2]; y[r0 + 3u] = acc[3];
    }
}

/* Packed 5-trits/byte (143/80 = 1.7875 bpw), 4 rows/SIMDgroup, integer base-3 % 3 / 3 branch/arith decode.
 * Every lane's 20 weights span exactly 2 sub-blocks (s0, s1) aligned cleanly on float4 boundaries! */
kernel void gemv_packed_5t_branch(device const uint32_t *trits_u32 [[buffer(0)]],
                                  device const uint8_t  *scales    [[buffer(1)]],
                                  device const uint16_t *gains     [[buffer(2)]],
                                  constant float        *log_s     [[buffer(3)]],
                                  device const float    *x         [[buffer(4)]],
                                  device float          *y         [[buffer(5)]],
                                  device atomic_uint    *poison_ct [[buffer(6)]],
                                  constant uint         &M         [[buffer(7)]],
                                  constant uint         &K         [[buffer(8)]],
                                  uint sg_id                       [[simdgroup_index_in_threadgroup]],
                                  uint tg_id                       [[threadgroup_position_in_grid]],
                                  uint lane                        [[thread_index_in_simdgroup]]) {
    uint r0 = (tg_id * 2u + sg_id) * 4u;
    if (r0 >= M) return;
    uint n_sb640 = K / 640u;
    uint n_g128  = K >> 7;
    uint row_u32 = n_sb640 * 32u;

    uint j_lane = lane * 20u;
    uint sb16_0 = j_lane >> 4;
    uint sb16_1 = sb16_0 + 1u;
    uint ph = lane & 3u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint bad[4]  = {0u, 0u, 0u, 0u};

    for (uint sb = 0; sb < n_sb640; ++sb) {
        device const float4 *x4 = (device const float4 *)(x + sb * 640u + j_lane);
        float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3], xv4 = x4[4];
        uint g0 = sb * 5u + (sb16_0 >> 3); uint l0 = sb16_0 & 7u;
        uint g1 = sb * 5u + (sb16_1 >> 3); uint l1 = sb16_1 & 7u;

        #pragma unroll
        for (uint rr = 0; rr < 4u; ++rr) {
            uint row = r0 + rr;
            float s0 = log_s[scales[(size_t)row * n_g128 + g0]] * get_gain_lut((uint(gains[(size_t)row * n_g128 + g0]) >> (2u * l0)) & 3u);
            float s1 = log_s[scales[(size_t)row * n_g128 + g1]] * get_gain_lut((uint(gains[(size_t)row * n_g128 + g1]) >> (2u * l1)) & 3u);
            float m1 = (ph <= 2u) ? s0 : s1;
            float m2 = (ph <= 1u) ? s0 : s1;
            float m3 = (ph == 0u) ? s0 : s1;

            uint32_t pack4 = trits_u32[(size_t)row * row_u32 + sb * 32u + lane];
            float tw[20];
            #pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                uint b = (pack4 >> (8u * q)) & 0xFFu;
                if (b >= 243u) {
                    bad[rr] = 1u;
                    tw[q*5u+0u] = 0.0f; tw[q*5u+1u] = 0.0f; tw[q*5u+2u] = 0.0f; tw[q*5u+3u] = 0.0f; tw[q*5u+4u] = 0.0f;
                } else {
                    uint rem = b;
                    #pragma unroll
                    for (uint r = 0; r < 5u; ++r) {
                        uint d = rem % 3u; rem /= 3u;
                        tw[q * 5u + r] = (d == 0u) ? -1.0f : ((d == 2u) ? 1.0f : 0.0f);
                    }
                }
            }
            float d0 = dot(float4(tw[ 0], tw[ 1], tw[ 2], tw[ 3]), xv0);
            float d1 = dot(float4(tw[ 4], tw[ 5], tw[ 6], tw[ 7]), xv1);
            float d2 = dot(float4(tw[ 8], tw[ 9], tw[10], tw[11]), xv2);
            float d3 = dot(float4(tw[12], tw[13], tw[14], tw[15]), xv3);
            float d4 = dot(float4(tw[16], tw[17], tw[18], tw[19]), xv4);
            acc[rr] += d0 * s0 + d1 * m1 + d2 * m2 + d3 * m3 + d4 * s1;
        }
    }

    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
        bool poisoned = simd_any(bad[rr] != 0u);
        float sum = simd_sum(acc[rr]);
        if (lane == 0u) {
            if (poisoned) {
                y[r0 + rr] = NAN;
                atomic_fetch_add_explicit(poison_ct, 1u, memory_order_relaxed);
            } else {
                y[r0 + rr] = sum;
            }
        }
    }
}

/* Packed 5-trits/byte (143/80 = 1.7875 bpw), 4 rows/SIMDgroup, IEEE-754 binary16 bit-slip (0xC000C000u).
 * Zero branches, zero register arrays, *0.5 absorbed into (s0, s1) -> exact float4 sub-block alignment! */
kernel void gemv_packed_5t_bitslip(device const uint32_t *trits_u32 [[buffer(0)]],
                                   device const uint8_t  *scales    [[buffer(1)]],
                                   device const uint16_t *gains     [[buffer(2)]],
                                   constant float        *log_s     [[buffer(3)]],
                                   constant uint32_t     *trit_slip [[buffer(4)]],
                                   device const float    *x         [[buffer(5)]],
                                   device float          *y         [[buffer(6)]],
                                   device atomic_uint    *poison_ct [[buffer(7)]],
                                   constant uint         &M         [[buffer(8)]],
                                   constant uint         &K         [[buffer(9)]],
                                   uint sg_id                       [[simdgroup_index_in_threadgroup]],
                                   uint tg_id                       [[threadgroup_position_in_grid]],
                                   uint lane                        [[thread_index_in_simdgroup]]) {
    uint r0 = (tg_id * 2u + sg_id) * 4u;
    if (r0 >= M) return;
    uint n_sb640 = K / 640u;
    uint n_g128  = K >> 7;
    uint row_u32 = n_sb640 * 32u;

    uint j_lane = lane * 20u;
    uint sb16_0 = j_lane >> 4;
    uint sb16_1 = sb16_0 + 1u;
    uint ph = lane & 3u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint bad[4]  = {0u, 0u, 0u, 0u};

    for (uint sb = 0; sb < n_sb640; ++sb) {
        device const float4 *x4 = (device const float4 *)(x + sb * 640u + j_lane);
        float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3], xv4 = x4[4];
        uint g0 = sb * 5u + (sb16_0 >> 3); uint l0 = sb16_0 & 7u;
        uint g1 = sb * 5u + (sb16_1 >> 3); uint l1 = sb16_1 & 7u;

        #pragma unroll
        for (uint rr = 0; rr < 4u; ++rr) {
            uint row = r0 + rr;
            float s0 = 0.5f * log_s[scales[(size_t)row * n_g128 + g0]] * get_gain_lut((uint(gains[(size_t)row * n_g128 + g0]) >> (2u * l0)) & 3u);
            float s1 = 0.5f * log_s[scales[(size_t)row * n_g128 + g1]] * get_gain_lut((uint(gains[(size_t)row * n_g128 + g1]) >> (2u * l1)) & 3u);
            float m1 = (ph <= 2u) ? s0 : s1;
            float m2 = (ph <= 1u) ? s0 : s1;
            float m3 = (ph == 0u) ? s0 : s1;

            uint32_t pack4 = trits_u32[(size_t)row * row_u32 + sb * 32u + lane];
            uint32_t c0 = trit_slip[(pack4 >>  0u) & 0xFFu];
            uint32_t c1 = trit_slip[(pack4 >>  8u) & 0xFFu];
            uint32_t c2 = trit_slip[(pack4 >> 16u) & 0xFFu];
            uint32_t c3 = trit_slip[(pack4 >> 24u) & 0xFFu];
            if (CHECK_POISON != 0u) {
                bad[rr] |= ((c0 | c1 | c2 | c3) & 1u);
            }

            /* 0xC000C000u bit-slip -> exact {+0,-0,+2,-2}; 0.5f absorbed in (s0, m1, m2, m3, s1) */
            half2 a01 = as_type<half2>(c0 & 0xC000C000u);
            half2 a23 = as_type<half2>((c0 << 2) & 0xC000C000u);
            half  a4  = as_type<half>(ushort((c0 << 4) & 0xC000u));

            half2 b01 = as_type<half2>(c1 & 0xC000C000u);
            half2 b23 = as_type<half2>((c1 << 2) & 0xC000C000u);
            half  b4  = as_type<half>(ushort((c1 << 4) & 0xC000u));

            half2 e01 = as_type<half2>(c2 & 0xC000C000u);
            half2 e23 = as_type<half2>((c2 << 2) & 0xC000C000u);
            half  e4  = as_type<half>(ushort((c2 << 4) & 0xC000u));

            half2 f01 = as_type<half2>(c3 & 0xC000C000u);
            half2 f23 = as_type<half2>((c3 << 2) & 0xC000C000u);
            half  f4  = as_type<half>(ushort((c3 << 4) & 0xC000u));

            float d0 = dot(float4(a01.x, a01.y, a23.x, a23.y), xv0);
            float d1 = dot(float4(a4,    b01.x, b01.y, b23.x), xv1);
            float d2 = dot(float4(b23.y, b4,    e01.x, e01.y), xv2);
            float d3 = dot(float4(e23.x, e23.y, e4,    f01.x), xv3);
            float d4 = dot(float4(f01.y, f23.x, f23.y, f4   ), xv4);
            acc[rr] += d0 * s0 + d1 * m1 + d2 * m2 + d3 * m3 + d4 * s1;
        }
    }

    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
        float sum = simd_sum(acc[rr]);
        if (CHECK_POISON != 0u) {
            bool poisoned = simd_any(bad[rr] != 0u);
            if (lane == 0u) {
                if (poisoned) {
                    y[r0 + rr] = NAN;
                    atomic_fetch_add_explicit(poison_ct, 1u, memory_order_relaxed);
                } else {
                    y[r0 + rr] = sum;
                }
            }
        } else {
            if (lane == 0u) {
                y[r0 + rr] = sum;
            }
        }
    }
}
)";

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib,
                                            NSString *name, uint32_t gain_mode, uint32_t tgem_pad,
                                            uint32_t check_poison = 1u) {
    MTLFunctionConstantValues *fc = [[MTLFunctionConstantValues alloc] init];
    [fc setConstantValue:&gain_mode    type:MTLDataTypeUInt atIndex:0];
    [fc setConstantValue:&tgem_pad     type:MTLDataTypeUInt atIndex:1];
    [fc setConstantValue:&check_poison type:MTLDataTypeUInt atIndex:2];
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fc error:&err];
    if (!fn) {
        fprintf(stderr, "ERROR: newFunctionWithName(%s) failed: %s\n",
                [name UTF8String], err ? [[err localizedDescription] UTF8String] : "nil");
        exit(1);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "ERROR: PSO(%s) failed: %s\n",
                [name UTF8String], err ? [[err localizedDescription] UTF8String] : "nil");
        exit(1);
    }
    return pso;
}

static id<MTLComputePipelineState> make_pso_plain(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { fprintf(stderr, "ERROR: plain fn(%s) nil\n", [name UTF8String]); exit(1); }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "ERROR: plain PSO(%s) failed\n", [name UTF8String]); exit(1); }
    return pso;
}

/* Host ternary matrix container (exact 143/80 bpw + unpacked 2b + dense FP16 materialized views) */
struct TernaryMatrixHost {
    uint32_t M = 0, K = 0;
    std::vector<uint8_t>  trits_5p;   /* M * (K / 5) bytes */
    std::vector<uint32_t> trits_2b;   /* M * (K / 16) uint32s */
    std::vector<uint8_t>  scales_u8;  /* M * (K / 128) bytes */
    std::vector<uint16_t> gains_u16;  /* M * (K / 128) uint16s */
    std::vector<uint16_t> dense_f16;  /* M * K binary16 (computed with exact binary16 gain LUT) */
};

static TernaryMatrixHost generate_ternary_matrix(uint32_t M, uint32_t K, uint64_t seed, const float log_s[256]) {
    TernaryMatrixHost mat;
    mat.M = M; mat.K = K;
    uint32_t bytes_per_row = K / 5u;
    uint32_t u32_per_row   = K / 16u;
    uint32_t g_per_row     = K / 128u;
    mat.trits_5p.resize((size_t)M * bytes_per_row);
    mat.trits_2b.resize((size_t)M * u32_per_row);
    mat.scales_u8.resize((size_t)M * g_per_row);
    mat.gains_u16.resize((size_t)M * g_per_row);
    mat.dense_f16.resize((size_t)M * K);

    uint64_t rng = seed;
    std::vector<int8_t> row_t(K);
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t g = 0; g < g_per_row; ++g) {
            uint64_t z = sm64_next(&rng);
            /* Realistic log-scales around 2^-5 .. 2^-2 (s_u8 in 48..96) -> stable dot-product magnitude */
            mat.scales_u8[(size_t)r * g_per_row + g] = (uint8_t)(48u + (z & 47u));
            mat.gains_u16[(size_t)r * g_per_row + g] = (uint16_t)((z >> 16) & 0xFFFFu);
        }
        /* Generate ternary weights {-1, 0, +1} with ~1/3 each via unbiased byte draw in [0..242] */
        for (uint32_t bi = 0; bi < bytes_per_row; ++bi) {
            uint64_t z = sm64_next(&rng);
            uint8_t b = (uint8_t)(z % 243ULL);
            mat.trits_5p[(size_t)r * bytes_per_row + bi] = b;
            int rem = b;
            for (int k = 0; k < 5; ++k) {
                row_t[bi * 5u + (uint32_t)k] = (int8_t)((rem % 3) - 1);
                rem /= 3;
            }
        }
        for (uint32_t sb = 0; sb < u32_per_row; ++sb) {
            mat.trits_2b[(size_t)r * u32_per_row + sb] = pack_16trits_u32(&row_t[sb * 16u]);
        }
        for (uint32_t j = 0; j < K; ++j) {
            uint32_t g = j >> 7;
            uint32_t loc = (j >> 4) & 7u;
            uint32_t gidx = (mat.gains_u16[(size_t)r * g_per_row + g] >> (2u * loc)) & 3u;
            float w = (float)row_t[j] * log_s[mat.scales_u8[(size_t)r * g_per_row + g]] * (float)kGainF16[gidx];
            mat.dense_f16[(size_t)r * K + j] = f32_to_f16_rne(w);
        }
    }
    return mat;
}

static void cpu_gemv_dense_f16_fp64(const TernaryMatrixHost &mat, const float *x, std::vector<double> &y_out) {
    y_out.assign(mat.M, 0.0);
    for (uint32_t r = 0; r < mat.M; ++r) {
        double acc = 0.0;
        const uint16_t *rw = mat.dense_f16.data() + (size_t)r * mat.K;
        for (uint32_t j = 0; j < mat.K; ++j) {
            acc += (double)f16_to_f32(rw[j]) * (double)x[j];
        }
        y_out[r] = acc;
    }
}

/* Exact FP64 host GEMV oracle directly from packed 5-trits/byte + metadata (gain_mode: 0=f16_dyadic, 1=f32_dec) */
static void cpu_gemv_packed_fp64(const TernaryMatrixHost &mat, const float log_s[256],
                                 const float *x, int gain_mode, std::vector<double> &y_out) {
    y_out.assign(mat.M, 0.0);
    const double *glut = (gain_mode == 0) ? kGainF16 : kGainF32Dec;
    uint32_t bytes_per_row = mat.K / 5u;
    uint32_t g_per_row     = mat.K / 128u;
    for (uint32_t r = 0; r < mat.M; ++r) {
        double acc = 0.0;
        const uint8_t  *rt = mat.trits_5p.data()  + (size_t)r * bytes_per_row;
        const uint8_t  *rs = mat.scales_u8.data() + (size_t)r * g_per_row;
        const uint16_t *rg = mat.gains_u16.data() + (size_t)r * g_per_row;
        for (uint32_t bi = 0; bi < bytes_per_row; ++bi) {
            int rem = rt[bi];
            for (uint32_t k = 0; k < 5u; ++k) {
                int t = (rem % 3) - 1;
                rem /= 3;
                uint32_t j = bi * 5u + k;
                uint32_t g = j >> 7;
                uint32_t loc = (j >> 4) & 7u;
                uint32_t gidx = (rg[g] >> (2u * loc)) & 3u;
                double w = (double)t * (double)log_s[rs[g]] * glut[gidx];
                acc += w * (double)x[j];
            }
        }
        y_out[r] = acc;
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rmse    = 0.0;
    double rel_rmse = 0.0;
    int top1_match = 0;
    int nan_count  = 0;
};

static ErrStats compare_vec(const float *got, const double *ref, uint32_t n) {
    ErrStats es;
    double sum_sq = 0.0, ref_sq = 0.0;
    uint32_t arg_g = 0, arg_r = 0;
    double max_g = -1e300, max_r = -1e300;
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { es.nan_count++; continue; }
        double d = (double)got[i] - ref[i];
        es.max_abs = std::max(es.max_abs, std::fabs(d));
        sum_sq += d * d;
        ref_sq += ref[i] * ref[i];
        if ((double)got[i] > max_g) { max_g = (double)got[i]; arg_g = i; }
        if (ref[i] > max_r) { max_r = ref[i]; arg_r = i; }
    }
    es.rmse = std::sqrt(sum_sq / (double)n);
    es.rel_rmse = (ref_sq > 0.0) ? std::sqrt(sum_sq / ref_sq) : 0.0;
    es.top1_match = (es.nan_count == 0 && arg_g == arg_r) ? 1 : 0;
    return es;
}

static ErrStats compare_f32_f32(const float *a, const float *b, uint32_t n) {
    std::vector<double> bd(n);
    for (uint32_t i = 0; i < n; ++i) bd[i] = (double)b[i];
    return compare_vec(a, bd.data(), n);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string out_dir = "data";
        bool selftest_only = false;
        if (argc > 1) out_dir = argv[1];
        if (argc > 2) {
            if (strcmp(argv[2], "selftest") == 0) {
                selftest_only = true;
            } else {
                fprintf(stderr, "ERROR: Unknown argument '%s' (expected 'selftest')\n", argv[2]);
                return 1;
            }
        }
        if (argc > 3) {
            fprintf(stderr, "ERROR: Too many arguments (%d)\n", argc - 1);
            return 1;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "ERROR: No Metal device found.\n"); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "ERROR: Metal shader compilation failed: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }

        printf("[Device] %s | maxThreadgroupMemoryLength = %lu B | HAVE_M1MAX_SENSE = %d\n",
               [[dev name] UTF8String], (unsigned long)[dev maxThreadgroupMemoryLength], HAVE_M1MAX_SENSE);

        /* Precomputed constant buffers */
        float log_s_host[256];
        uint32_t trit_slip_host[256];
        build_log_scale_table(log_s_host);
        build_trit_slip_table(trit_slip_host);

        id<MTLBuffer> bLogS     = [dev newBufferWithBytes:log_s_host     length:sizeof(log_s_host)     options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTritSlip = [dev newBufferWithBytes:trit_slip_host length:sizeof(trit_slip_host) options:MTLResourceStorageModeShared];

        /* Compile PSOs */
        id<MTLComputePipelineState> pRef          = make_pso_plain(dev, lib, @"p6_warmup_fma");
        id<MTLComputePipelineState> pCertBitslip  = make_pso_plain(dev, lib, @"cert_bitslip_u16_gpu");
        id<MTLComputePipelineState> pCertCodec    = make_pso_plain(dev, lib, @"cert_codec_256_gpu");
        id<MTLComputePipelineState> pFwhtReg      = make_pso(dev, lib, @"fwht512_d512_reg",         0u, 0u, 1u);
        id<MTLComputePipelineState> pFwhtTgemRaw  = make_pso(dev, lib, @"fwht512_d512_tgem",        0u, 0u, 1u);
        id<MTLComputePipelineState> pFwhtTgemPad  = make_pso(dev, lib, @"fwht512_d512_tgem",        0u, 1u, 1u);
        id<MTLComputePipelineState> pFwhtTgemR8   = make_pso(dev, lib, @"fwht512_d512_tgem_radix8", 0u, 0u, 1u);
        id<MTLComputePipelineState> pGemvFp16     = make_pso(dev, lib, @"gemv_dense_fp16",          0u, 0u, 1u);
        id<MTLComputePipelineState> pGemv2bF16    = make_pso(dev, lib, @"gemv_unpacked_2b_bitslip", 0u, 0u, 1u);
        id<MTLComputePipelineState> pGemv5tBrF16  = make_pso(dev, lib, @"gemv_packed_5t_branch",    0u, 0u, 1u);
        id<MTLComputePipelineState> pGemv5tSlF16  = make_pso(dev, lib, @"gemv_packed_5t_bitslip",   0u, 0u, 1u);
        id<MTLComputePipelineState> pGemv5tSlUnch = make_pso(dev, lib, @"gemv_packed_5t_bitslip",   0u, 0u, 0u);
        id<MTLComputePipelineState> pGemv5tSlF32  = make_pso(dev, lib, @"gemv_packed_5t_bitslip",   1u, 0u, 1u);

        /* =====================================================================
         * PART E: Exhaustive Integer/Rational Proofs & Live GPU Unit Certs
         * ===================================================================== */
        int cpu_codec_errs = 0, cpu_illegal_flagged = 0;
        for (int b = 0; b < 256; ++b) {
            if (b >= 243) {
                if ((trit_slip_host[b] & 1u) != 0u) cpu_illegal_flagged++;
            } else {
                int rem = b;
                int8_t t[5];
                for (int i = 0; i < 5; ++i) { t[i] = (int8_t)((rem % 3) - 1); rem /= 3; }
                if (encode_5trits(t) != (uint8_t)b) cpu_codec_errs++;
                uint32_t c = trit_slip_host[b];
                if ((c & 1u) != 0u) cpu_codec_errs++;
                uint16_t raw5[5] = {
                    (uint16_t)(c & 0xC000u),
                    (uint16_t)((c >> 16) & 0xC000u),
                    (uint16_t)((c << 2) & 0xC000u),
                    (uint16_t)(((c << 2) >> 16) & 0xC000u),
                    (uint16_t)((c << 4) & 0xC000u)
                };
                for (int i = 0; i < 5; ++i) {
                    float v = f16_to_f32(raw5[i]) * 0.5f;
                    if (v != (float)t[i]) cpu_codec_errs++;
                }
            }
        }

        /* Exhaustive 65,536 uint16 bit-slip check on CPU + live Metal GPU */
        int cpu_bs_nan_inf = 0, cpu_bs_mismatch = 0;
        uint32_t cpu_bs_hist[4] = {0, 0, 0, 0};
        for (uint32_t u = 0; u < 65536u; ++u) {
            uint16_t masked = (uint16_t)(u & 0xC000u);
            float v = f16_to_f32(masked) * 0.5f;
            uint16_t out_b = f32_to_f16_rne(v);
            if (!std::isfinite(v)) cpu_bs_nan_inf++;
            uint32_t t = (u >> 14) & 3u;
            uint16_t exp_b = (t == 0u) ? 0x0000u : (t == 1u) ? 0x3C00u : (t == 2u) ? 0x8000u : 0xBC00u;
            if (out_b != exp_b) cpu_bs_mismatch++;
            cpu_bs_hist[t]++;
        }

        id<MTLBuffer> bStats = [dev newBufferWithLength:6 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCErrs = [dev newBufferWithLength:2 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        memset(bStats.contents, 0, 6 * sizeof(uint32_t));
        memset(bCErrs.contents, 0, 2 * sizeof(uint32_t));
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pCertBitslip];
            [e setBuffer:bStats offset:0 atIndex:0];
            [e dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e setComputePipelineState:pCertCodec];
            [e setBuffer:bTritSlip offset:0 atIndex:0];
            [e setBuffer:bCErrs offset:0 atIndex:1];
            [e dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb_ok(cb, "partE_gpu_certs")) return 1;
        }
        uint32_t *st = (uint32_t *)bStats.contents;
        uint32_t *ce = (uint32_t *)bCErrs.contents;
        uint32_t gpu_bs_nan_inf = st[0], gpu_bs_mismatch = st[1];
        uint32_t gpu_codec_errs = ce[0] + ce[1];

        /* Verify FWHT-512 + D_512 orthogonality & register-vs-TGEM-vs-FP64 parity (16 blocks = 8192 floats) */
        const uint32_t cert_blks = 16u;
        const uint32_t cert_n = cert_blks * 512u;
        id<MTLBuffer> bFxIn   = [dev newBufferWithLength:cert_n * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFxDiag = [dev newBufferWithLength:cert_n * sizeof(int8_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFxReg  = [dev newBufferWithLength:cert_n * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFxTg0  = [dev newBufferWithLength:cert_n * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFxTg1  = [dev newBufferWithLength:cert_n * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFxTgR8 = [dev newBufferWithLength:cert_n * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFxInv  = [dev newBufferWithLength:cert_n * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bFxOne  = [dev newBufferWithLength:cert_n * sizeof(int8_t) options:MTLResourceStorageModeShared];
        float  *pFxIn = (float *)bFxIn.contents;
        int8_t *pFxD  = (int8_t *)bFxDiag.contents;
        int8_t *pFx1  = (int8_t *)bFxOne.contents;
        std::vector<double> fx_in_d(cert_n), fx_ref_d(cert_n);
        uint64_t rng_e = 0x51C0512FULL;
        for (uint32_t i = 0; i < cert_n; ++i) {
            uint64_t z = sm64_next(&rng_e);
            pFxIn[i] = (float)((int32_t)(z & 0xFFFFu) - 32768) * (1.0f / 8192.0f);
            fx_in_d[i] = (double)pFxIn[i];
            pFxD[i] = ((z >> 20) & 1u) ? 1 : -1;
            pFx1[i] = 1;
        }
        cpu_fwht512_d512_fp64(fx_in_d.data(), pFxD, fx_ref_d.data(), cert_blks);
        {
            uint32_t it1 = 1u, nb = cert_blks;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pFwhtReg];
            [e setBuffer:bFxIn offset:0 atIndex:0];
            [e setBuffer:bFxDiag offset:0 atIndex:1];
            [e setBuffer:bFxReg offset:0 atIndex:2];
            [e setBytes:&nb length:4 atIndex:3];
            [e setBytes:&it1 length:4 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(nb / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            /* Inverse H_512 on bFxReg -> recover diag * x */
            [e setBuffer:bFxReg offset:0 atIndex:0];
            [e setBuffer:bFxOne offset:0 atIndex:1];
            [e setBuffer:bFxInv offset:0 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(nb / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            /* TGEM raw & padded controls */
            [e setComputePipelineState:pFwhtTgemRaw];
            [e setBuffer:bFxIn offset:0 atIndex:0];
            [e setBuffer:bFxDiag offset:0 atIndex:1];
            [e setBuffer:bFxTg0 offset:0 atIndex:2];
            [e setBytes:&nb length:4 atIndex:3];
            [e setBytes:&it1 length:4 atIndex:4];
            [e setThreadgroupMemoryLength:512u * sizeof(float) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [e setComputePipelineState:pFwhtTgemPad];
            [e setBuffer:bFxTg1 offset:0 atIndex:2];
            [e setThreadgroupMemoryLength:(512u + 16u) * sizeof(float) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [e setComputePipelineState:pFwhtTgemR8];
            [e setBuffer:bFxIn offset:0 atIndex:0];
            [e setBuffer:bFxDiag offset:0 atIndex:1];
            [e setBuffer:bFxTgR8 offset:0 atIndex:2];
            [e setBytes:&nb length:4 atIndex:3];
            [e setBytes:&it1 length:4 atIndex:4];
            [e setThreadgroupMemoryLength:512u * sizeof(float) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb_ok(cb, "partE_fwht512")) return 1;
        }
        ErrStats fw_reg_err  = compare_vec((const float *)bFxReg.contents,  fx_ref_d.data(), cert_n);
        ErrStats fw_tg0_err  = compare_vec((const float *)bFxTg0.contents,  fx_ref_d.data(), cert_n);
        ErrStats fw_tg1_err  = compare_vec((const float *)bFxTg1.contents,  fx_ref_d.data(), cert_n);
        ErrStats fw_tgr8_err = compare_vec((const float *)bFxTgR8.contents, fx_ref_d.data(), cert_n);
        ErrStats fw_reg_tgem = compare_f32_f32((const float *)bFxReg.contents, (const float *)bFxTg0.contents, cert_n);
        double fw_ortho_max = 0.0;
        int fw_ortho_nans = 0;
        const float *pInv = (const float *)bFxInv.contents;
        for (uint32_t i = 0; i < cert_n; ++i) {
            if (!std::isfinite(pInv[i])) {
                fw_ortho_nans++;
            } else {
                double rec = (double)pInv[i] * (double)pFxD[i];
                fw_ortho_max = std::max(fw_ortho_max, std::fabs(rec - fx_in_d[i]));
            }
        }

        /* Quick live Metal GEMV (ALL 5 kernel variants) & dual-kernel illegal-byte poison check (selftest!) */
        TernaryMatrixHost stMat = generate_ternary_matrix(640u, 640u, 0xA11CE5EEDULL, log_s_host);
        std::vector<float> stX(640u);
        for (uint32_t i = 0; i < 640u; ++i) stX[i] = (float)((int32_t)(sm64_next(&rng_e) & 1023u) - 512) * 0.01f;
        std::vector<double> stRefF16, stRefDense;
        cpu_gemv_packed_fp64(stMat, log_s_host, stX.data(), 0, stRefF16);
        cpu_gemv_dense_f16_fp64(stMat, stX.data(), stRefDense);

        id<MTLBuffer> bSt5t    = [dev newBufferWithBytes:stMat.trits_5p.data()  length:stMat.trits_5p.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSt2b    = [dev newBufferWithBytes:stMat.trits_2b.data()  length:stMat.trits_2b.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStDense = [dev newBufferWithBytes:stMat.dense_f16.data() length:stMat.dense_f16.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStSc    = [dev newBufferWithBytes:stMat.scales_u8.data() length:stMat.scales_u8.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStGn    = [dev newBufferWithBytes:stMat.gains_u16.data() length:stMat.gains_u16.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStX     = [dev newBufferWithBytes:stX.data()             length:640u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStY5    = [dev newBufferWithLength:640u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStY5u   = [dev newBufferWithLength:640u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStY2    = [dev newBufferWithLength:640u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStYb    = [dev newBufferWithLength:640u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStYd    = [dev newBufferWithLength:640u * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bStPo    = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        memset(bStPo.contents, 0, 4);
        {
            uint32_t M0 = 640u, K0 = 640u;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pGemv5tSlF16];
            [e setBuffer:bSt5t offset:0 atIndex:0]; [e setBuffer:bStSc offset:0 atIndex:1];
            [e setBuffer:bStGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
            [e setBuffer:bTritSlip offset:0 atIndex:4]; [e setBuffer:bStX offset:0 atIndex:5];
            [e setBuffer:bStY5 offset:0 atIndex:6]; [e setBuffer:bStPo offset:0 atIndex:7];
            [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [e setComputePipelineState:pGemv5tSlUnch];
            [e setBuffer:bStY5u offset:0 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [e setComputePipelineState:pGemv5tBrF16];
            [e setBuffer:bSt5t offset:0 atIndex:0]; [e setBuffer:bStSc offset:0 atIndex:1];
            [e setBuffer:bStGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
            [e setBuffer:bStX offset:0 atIndex:4];  [e setBuffer:bStYb offset:0 atIndex:5];
            [e setBuffer:bStPo offset:0 atIndex:6]; [e setBytes:&M0 length:4 atIndex:7];
            [e setBytes:&K0 length:4 atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [e setComputePipelineState:pGemv2bF16];
            [e setBuffer:bSt2b offset:0 atIndex:0]; [e setBuffer:bStSc offset:0 atIndex:1];
            [e setBuffer:bStGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
            [e setBuffer:bStX offset:0 atIndex:4];  [e setBuffer:bStY2 offset:0 atIndex:5];
            [e setBytes:&M0 length:4 atIndex:6];    [e setBytes:&K0 length:4 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [e setComputePipelineState:pGemvFp16];
            [e setBuffer:bStDense offset:0 atIndex:0]; [e setBuffer:bStX offset:0 atIndex:1];
            [e setBuffer:bStYd offset:0 atIndex:2];    [e setBytes:&M0 length:4 atIndex:3];
            [e setBytes:&K0 length:4 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!check_cb_ok(cb, "selftest_gemv")) return 1;
        }
        ErrStats stErr5     = compare_vec((const float *)bStY5.contents,  stRefF16.data(),   640u);
        ErrStats stErr5U    = compare_vec((const float *)bStY5u.contents, stRefF16.data(),   640u);
        ErrStats stErr5Diff = compare_f32_f32((const float *)bStY5.contents, (const float *)bStY5u.contents, 640u);
        ErrStats stErrBr    = compare_vec((const float *)bStYb.contents,  stRefF16.data(),   640u);
        ErrStats stErr2     = compare_vec((const float *)bStY2.contents,  stRefF16.data(),   640u);
        ErrStats stErrDense = compare_vec((const float *)bStYd.contents,  stRefDense.data(), 640u);
        uint32_t stCleanPo  = *(uint32_t *)bStPo.contents;

        /* Test all 13 illegal bytes (243..255) in selftest on row 7 across BOTH bit-slip AND branch kernels */
        int st_poison_caught = 0;
        int st_poison_br_caught = 0;
        for (int bad = 243; bad <= 255; ++bad) {
            uint8_t *p5 = (uint8_t *)bSt5t.contents;
            uint8_t saved = p5[7u * 128u + 19u];
            p5[7u * 128u + 19u] = (uint8_t)bad;
            uint32_t M0 = 640u, K0 = 640u;

            /* Bit-slip poison check */
            memset(bStPo.contents, 0, 4);
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pGemv5tSlF16];
                [e setBuffer:bSt5t offset:0 atIndex:0]; [e setBuffer:bStSc offset:0 atIndex:1];
                [e setBuffer:bStGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
                [e setBuffer:bTritSlip offset:0 atIndex:4]; [e setBuffer:bStX offset:0 atIndex:5];
                [e setBuffer:bStY5 offset:0 atIndex:6]; [e setBuffer:bStPo offset:0 atIndex:7];
                [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (!check_cb_ok(cb, "selftest_poison_bitslip")) return 1;
            }
            {
                const float *py = (const float *)bStY5.contents;
                uint32_t pc = *(uint32_t *)bStPo.contents;
                int clean_ok = 0;
                for (uint32_t r = 0; r < 640u; ++r) if (r != 7u && std::isfinite(py[r])) clean_ok++;
                if (pc == 1u && std::isnan(py[7]) && clean_ok == 639) st_poison_caught++;
            }

            /* Branch poison check */
            memset(bStPo.contents, 0, 4);
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pGemv5tBrF16];
                [e setBuffer:bSt5t offset:0 atIndex:0]; [e setBuffer:bStSc offset:0 atIndex:1];
                [e setBuffer:bStGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
                [e setBuffer:bStX offset:0 atIndex:4];  [e setBuffer:bStYb offset:0 atIndex:5];
                [e setBuffer:bStPo offset:0 atIndex:6]; [e setBytes:&M0 length:4 atIndex:7];
                [e setBytes:&K0 length:4 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (!check_cb_ok(cb, "selftest_poison_branch")) return 1;
            }
            {
                const float *py = (const float *)bStYb.contents;
                uint32_t pc = *(uint32_t *)bStPo.contents;
                int clean_ok = 0;
                for (uint32_t r = 0; r < 640u; ++r) if (r != 7u && std::isfinite(py[r])) clean_ok++;
                if (pc == 1u && std::isnan(py[7]) && clean_ok == 639) st_poison_br_caught++;
            }

            p5[7u * 128u + 19u] = saved;
        }

        int total_st_nans = fw_reg_err.nan_count + fw_tg0_err.nan_count + fw_tg1_err.nan_count +
                            fw_tgr8_err.nan_count + fw_reg_tgem.nan_count + fw_ortho_nans +
                            stErr5.nan_count + stErr5U.nan_count + stErr5Diff.nan_count +
                            stErrBr.nan_count + stErr2.nan_count + stErrDense.nan_count;

        printf("[Part E] Codec 256B: cpu_err=%d gpu_err=%u illegal_flagged=%d/13 | Bitslip 65536: cpu_nan=%d gpu_nan=%u cpu_mm=%d gpu_mm=%u\n",
               cpu_codec_errs, gpu_codec_errs, cpu_illegal_flagged, cpu_bs_nan_inf, gpu_bs_nan_inf, cpu_bs_mismatch, gpu_bs_mismatch);
        printf("[Part E] FWHT-512+D512 (16 blks): reg=%.3e tg2=%.3e tg2_pad=%.3e tg8=%.3e reg_vs_tg2=%.3e ortho=%.3e nans=%d\n",
               fw_reg_err.max_abs, fw_tg0_err.max_abs, fw_tg1_err.max_abs, fw_tgr8_err.max_abs,
               fw_reg_tgem.max_abs, fw_ortho_max, fw_ortho_nans);
        printf("[Part E] Selftest 640x640 GEMV: 5t_slip=%.3e 5t_unch=%.3e 5t_br=%.3e 2b_slip=%.3e dense=%.3e clean_po=%u bad_slip=%d/13 bad_br=%d/13 nans=%d\n",
               stErr5.max_abs, stErr5U.max_abs, stErrBr.max_abs, stErr2.max_abs, stErrDense.max_abs,
               stCleanPo, st_poison_caught, st_poison_br_caught, total_st_nans);

        if (cpu_codec_errs != 0 || gpu_codec_errs != 0 || cpu_illegal_flagged != 13 ||
            cpu_bs_nan_inf != 0 || gpu_bs_nan_inf != 0 || cpu_bs_mismatch != 0 || gpu_bs_mismatch != 0 ||
            total_st_nans != 0 ||
            fw_reg_err.max_abs > 1e-4 || fw_tg0_err.max_abs > 1e-4 || fw_tg1_err.max_abs > 1e-4 ||
            fw_tgr8_err.max_abs > 1e-4 || fw_ortho_max > 1e-4 ||
            stErr5.max_abs > 1e-4 || stErr5U.max_abs > 1e-4 || stErr5Diff.max_abs != 0.0 ||
            stErrBr.max_abs > 1e-4 || stErr2.max_abs > 1e-4 || stErrDense.max_abs > 1e-4 ||
            stCleanPo != 0u || st_poison_caught != 13 || st_poison_br_caught != 13) {
            fprintf(stderr, "ERROR: Part E / selftest failed (total_nans=%d)!\n", total_st_nans);
            return 1;
        }

        if (selftest_only) {
            const char *telem_tag = "OFF";
            #if HAVE_M1MAX_SENSE
            m1max_sense_ctx_t *st_sense = m1max_sense_create();
            if (!st_sense) {
                fprintf(stderr, "ERROR: selftest telemetry m1max_sense_create() failed!\n");
                return 1;
            }
            m1max_ior_snapshot_t st_s0;
            memset(&st_s0, 0, sizeof(st_s0));
            float st_phpc = 0.0f;
            uint32_t st_bits = 0;
            if (m1max_ior_snapshot(st_sense, &st_s0) != 0 ||
                m1max_smc_read_f32(st_sense, "PHPC", &st_phpc, &st_bits) != 0 ||
                !std::isfinite(st_phpc) || st_phpc <= 0.0f) {
                m1max_sense_destroy(st_sense);
                fprintf(stderr, "ERROR: selftest telemetry probe (IOReport/SMC) failed!\n");
                return 1;
            }
            m1max_sense_destroy(st_sense);
            telem_tag = "OK";
            #endif
            printf("SELFTEST PASS: codec=243/13, bitslip=65536/0nan, fwht512_r8=%.3e, ortho=%.3e, gemv_all5=%.3e, poison=26/26, nans=0, telemetry=%s.\n",
                   fw_tgr8_err.max_abs, fw_ortho_max, stErr5.max_abs, telem_tag);
            return 0;
        }

        /* Write Part E Exact Certificates JSON */
        {
            std::string path = out_dir + "/ternary_bitslip_exact_certs.json";
            FILE *fp = fopen(path.c_str(), "w");
            if (!fp) { fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); return 1; }
            fprintf(fp, "{\n");
            fprintf(fp, "  \"schema\": \"apple7_metal_ternary_bitslip_fwht512_certs_v1\",\n");
            fprintf(fp, "  \"device\": \"%s\",\n", [[dev name] UTF8String]);
            fprintf(fp, "  \"max_threadgroup_memory_bytes\": %lu,\n", (unsigned long)[dev maxThreadgroupMemoryLength]);
            fprintf(fp, "  \"base3_5trits_per_byte\": {\n");
            fprintf(fp, "    \"legal_codes\": 243,\n");
            fprintf(fp, "    \"illegal_codes\": 13,\n");
            fprintf(fp, "    \"illegal_range\": [243, 255],\n");
            fprintf(fp, "    \"shannon_efficiency_pct\": %.6f,\n", (5.0 * std::log2(3.0) / 8.0) * 100.0);
            fprintf(fp, "    \"cpu_codec_errors\": %d,\n", cpu_codec_errs);
            fprintf(fp, "    \"gpu_codec_errors\": %u,\n", gpu_codec_errs);
            fprintf(fp, "    \"illegal_bytes_flagged\": %d\n", cpu_illegal_flagged);
            fprintf(fp, "  },\n");
            fprintf(fp, "  \"superblock_143_80\": {\n");
            fprintf(fp, "    \"weights_per_superblock\": 640,\n");
            fprintf(fp, "    \"trit_bytes\": 128,\n");
            fprintf(fp, "    \"groups_per_superblock\": 5,\n");
            fprintf(fp, "    \"log_scale_bytes\": 5,\n");
            fprintf(fp, "    \"gain_2b_bytes\": 10,\n");
            fprintf(fp, "    \"total_bytes\": 143,\n");
            fprintf(fp, "    \"bits_per_weight_num\": 143,\n");
            fprintf(fp, "    \"bits_per_weight_den\": 80,\n");
            fprintf(fp, "    \"bits_per_weight\": 1.7875\n");
            fprintf(fp, "  },\n");
            fprintf(fp, "  \"bitslip_binary16\": {\n");
            fprintf(fp, "    \"mask_u32_hex\": \"0xC000C000\",\n");
            fprintf(fp, "    \"u16_patterns_checked\": 65536,\n");
            fprintf(fp, "    \"cpu_nan_or_inf\": %d,\n", cpu_bs_nan_inf);
            fprintf(fp, "    \"gpu_nan_or_inf\": %u,\n", gpu_bs_nan_inf);
            fprintf(fp, "    \"cpu_mismatches\": %d,\n", cpu_bs_mismatch);
            fprintf(fp, "    \"gpu_mismatches\": %u,\n", gpu_bs_mismatch);
            fprintf(fp, "    \"hist_pos0_pos1_neg0_neg1\": [%u, %u, %u, %u],\n", st[2], st[3], st[4], st[5]);
            fprintf(fp, "    \"u32_half2_zero_nan_inf_proven\": true\n");
            fprintf(fp, "  },\n");
            fprintf(fp, "  \"gain_lut_f16_vs_f32\": [\n");
            const int nums[4] = {635, 1761, 1147, 379};
            const int dens[4] = {1024, 2048, 1024, 256};
            for (int i = 0; i < 4; ++i) {
                double f16v = kGainF16[i], f32v = kGainF32Dec[i];
                double delta = f16v - f32v;
                double rel_pct = (delta / f32v) * 100.0;
                fprintf(fp, "    {\"code\": %d, \"num\": %d, \"den\": %d, \"hex\": \"0x%04X\", \"f16_val\": %.11f, \"f32_dec\": %.2f, \"delta\": %.11f, \"rel_pct\": %.6f}%s\n",
                        i, nums[i], dens[i], kGainF16Hex[i], f16v, f32v, delta, rel_pct, (i < 3) ? "," : "");
            }
            fprintf(fp, "  ],\n");
            fprintf(fp, "  \"fwht512_d512_cert\": {\n");
            fprintf(fp, "    \"blocks_checked\": %u,\n", cert_blks);
            fprintf(fp, "    \"reg_max_abs_err_vs_fp64\": %.9e,\n", fw_reg_err.max_abs);
            fprintf(fp, "    \"tgem_raw_max_abs_err_vs_fp64\": %.9e,\n", fw_tg0_err.max_abs);
            fprintf(fp, "    \"tgem_pad_max_abs_err_vs_fp64\": %.9e,\n", fw_tg1_err.max_abs);
            fprintf(fp, "    \"tgem_radix8_max_abs_err_vs_fp64\": %.9e,\n", fw_tgr8_err.max_abs);
            fprintf(fp, "    \"reg_vs_tgem_max_abs_diff\": %.9e,\n", fw_reg_tgem.max_abs);
            fprintf(fp, "    \"orthogonality_roundtrip_max_err\": %.9e\n", fw_ortho_max);
            fprintf(fp, "  },\n");
            fprintf(fp, "  \"selftest_poison_243_255_caught_bitslip\": %d,\n", st_poison_caught);
            fprintf(fp, "  \"selftest_poison_243_255_caught_branch\": %d\n", st_poison_br_caught);
            fprintf(fp, "}\n");
            fclose(fp);
        }

        /* =====================================================================
         * Shared P6-Locked & Energy-Gated Burst Harness
         * ===================================================================== */
        m1max_sense_ctx_t *sense = m1max_sense_create();
        uint64_t cntfrq = m1max_read_cntfrq();
        id<MTLBuffer> refOut = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        uint32_t refIt = 256u;
        auto warm_p6 = [&](int count) -> double {
            NSMutableArray<id<MTLCommandBuffer>> *w = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
            for (int i = 0; i < count; ++i) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pRef];
                [e setBuffer:refOut offset:0 atIndex:0];
                [e setBytes:&refIt length:4 atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding]; [cb commit]; [w addObject:cb];
            }
            [[w lastObject] waitUntilCompleted];
            double ns = (w[(NSUInteger)(count - 1)].GPUEndTime - w[(NSUInteger)(count - 1)].GPUStartTime) * 1e9;
            return (2048.0 * 256.0 * (double)refIt * 128.0) / (ns * 1e3);
        };

        struct BurstStats {
            double med_cb_us = 0.0;
            double min_cb_us = 0.0;
            double ior_window_ms = 0.0;
            m1max_ior_delta_t dlt;
        };

        auto run_burst = [&](int lead_cbs, int meas_cbs,
                             void (^encode_cb)(id<MTLComputeCommandEncoder> enc, int cb_idx),
                             bool require_energy = false) -> BurstStats {
            BurstStats bs;
            for (int attempt = 0; attempt < 6; ++attempt) {
                memset(&bs.dlt, 0, sizeof(bs.dlt));
                NSMutableArray<id<MTLCommandBuffer>> *lead = [NSMutableArray arrayWithCapacity:(NSUInteger)lead_cbs];
                for (int k = 0; k < lead_cbs; ++k) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_cb(e, k);
                    [e endEncoding]; [cb commit]; [lead addObject:cb];
                }
                NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:(NSUInteger)meas_cbs];
                for (int k = 0; k < meas_cbs; ++k) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_cb(e, lead_cbs + k);
                    [e endEncoding]; [cb commit]; [cbs addObject:cb];
                }
                [[lead lastObject] waitUntilCompleted];
                m1max_ior_snapshot_t s0, s1;
                memset(&s0, 0, sizeof(s0)); memset(&s1, 0, sizeof(s1));
                uint64_t tv0 = read_cntvct_ser();
                if (sense) m1max_ior_snapshot(sense, &s0);
                [[cbs lastObject] waitUntilCompleted];
                uint64_t tv1 = read_cntvct_ser();
                if (sense) {
                    m1max_ior_snapshot(sense, &s1);
                    m1max_ior_compute_delta(&s0, &s1, (int64_t)meas_cbs, &bs.dlt);
                    bs.ior_window_ms = bs.dlt.duration_s * 1e3;
                } else {
                    bs.ior_window_ms = ((double)(tv1 - tv0) / (double)cntfrq) * 1e3;
                }
                std::vector<double> durs;
                durs.reserve((size_t)meas_cbs);
                for (int k = 0; k < meas_cbs; ++k) {
                    if (!check_cb_ok(cbs[(NSUInteger)k], "burst")) exit(1);
                    durs.push_back((cbs[(NSUInteger)k].GPUEndTime - cbs[(NSUInteger)k].GPUStartTime) * 1e6);
                }
                std::sort(durs.begin(), durs.end());
                bs.med_cb_us = durs[durs.size() / 2];
                bs.min_cb_us = durs.front();
                bool ok_p6 = (!sense || bs.dlt.gpuph_p6_locked);
                bool ok_en = (!sense || !require_energy ||
                              (bs.dlt.gpu_avg_watts >= 5.0 && bs.dlt.gpu_avg_watts <= 65.0 && bs.ior_window_ms >= 50.0));
                if (ok_p6 && ok_en) return bs;
                if (sense && require_energy) usleep(15000);
                warm_p6(14);
            }
            fprintf(stderr, "ERROR: Burst telemetry gate failed (mhz=%.1f duty=%.3f gpu_w=%.2f win=%.1fms)\n",
                    bs.dlt.gpuph_weighted_mhz, bs.dlt.gpuph_active_duty, bs.dlt.gpu_avg_watts, bs.ior_window_ms);
            exit(1);
        };

        double warm_tf = warm_p6(24);
        printf("[Warmup] P6 residency primed: %.3f TFLOPS\n", warm_tf);

        /* =====================================================================
         * EXPERIMENT 1: Zero-TGEM Register-Only FWHT-512 vs TGEM-Staged Controls
         * ===================================================================== */
        {
            std::string path = out_dir + "/fwht512_apple7_bench.csv";
            FILE *fp = fopen(path.c_str(), "w");
            if (!fp) return 1;
            fprintf(fp, "regime,n_blocks,n_elems,iters,variant,tgem_alloc_bytes,med_gpu_us,min_gpu_us,ns_per_block_iter,eff_gbps,speedup_vs_tgem_raw,max_err_vs_fp64,ior_gpuph_mhz,ior_gpuph_duty,ior_gpuph_p6_locked\n");

            struct FwhtSpec {
                const char *regime;
                uint32_t n_blocks;
                uint32_t iters;
                uint32_t calls_per_cb;
                int meas_cbs;
            };
            std::vector<FwhtSpec> specs = {
                {"decode_K2560",    5u,    1u, 128u, 28},
                {"decode_K4096",    8u,    1u, 128u, 28},
                {"decode_K10240",  20u,    1u, 128u, 28},
                {"batch_256blk",  256u,    1u,  32u, 28},
                {"batch_4096blk", 4096u,   1u,   4u, 28},
                {"compute_64it",  512u,   64u,   2u, 28},
            };

            const uint32_t max_blk = 4096u;
            const size_t max_elems = (size_t)max_blk * 512u;
            id<MTLBuffer> bIn = [dev newBufferWithLength:max_elems * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bDg = [dev newBufferWithLength:max_elems * sizeof(int8_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bOu = [dev newBufferWithLength:max_elems * sizeof(float) options:MTLResourceStorageModeShared];
            float  *pin = (float *)bIn.contents;
            int8_t *pdg = (int8_t *)bDg.contents;
            uint64_t r1 = 0xF512CAFEULL;
            for (size_t i = 0; i < max_elems; ++i) {
                uint64_t z = sm64_next(&r1);
                pin[i] = (float)((int32_t)(z & 0xFFFFu) - 32768) * (1.0f / 16384.0f);
                pdg[i] = ((z >> 17) & 1u) ? 1 : -1;
            }

            printf("\n=== EXPERIMENT 1: Zero-TGEM Register-Only FWHT-512 + D_512 vs TGEM Controls ===\n");
            for (const auto &sp : specs) {
                /* Compute exact FP64 reference on block 0..min(n_blocks,16)-1 for odd-iter check (or full for 1 iter) */
                uint32_t chk_blks = std::min(sp.n_blocks, 16u);
                std::vector<double> din(chk_blks * 512u), dref(chk_blks * 512u);
                for (uint32_t i = 0; i < chk_blks * 512u; ++i) din[i] = (double)pin[i];
                if (sp.iters == 1u) {
                    cpu_fwht512_d512_fp64(din.data(), pdg, dref.data(), chk_blks);
                } else {
                    /* Even iters (64): H_512^64 = I, so output equals diag * in_x! */
                    for (uint32_t i = 0; i < chk_blks * 512u; ++i) dref[i] = din[i] * (double)pdg[i];
                }

                struct Var { const char *name; id<MTLComputePipelineState> pso; uint32_t tgem_b; uint32_t thr_per_tg; bool is_reg; };
                std::vector<Var> vars = {
                    {"tgem_radix2_raw", pFwhtTgemRaw, 512u * 4u,         128u, false},
                    {"tgem_radix2_pad", pFwhtTgemPad, (512u + 16u) * 4u, 128u, false},
                    {"tgem_radix8",     pFwhtTgemR8,  512u * 4u,          64u, false},
                    {"reg_zero_tgem",   pFwhtReg,     0u,                128u, true},
                };
                double base_us = 0.0;
                for (const auto &v : vars) {
                    uint32_t nb = sp.n_blocks, it = sp.iters, cpc = sp.calls_per_cb;
                    uint32_t tg_b = v.tgem_b;
                    uint32_t tpg  = v.thr_per_tg;
                    id<MTLComputePipelineState> pso = v.pso;
                    bool is_reg = v.is_reg;
                    warm_p6(6);
                    BurstStats bs = run_burst(6, sp.meas_cbs, ^(id<MTLComputeCommandEncoder> e, int) {
                        [e setComputePipelineState:pso];
                        [e setBuffer:bIn offset:0 atIndex:0];
                        [e setBuffer:bDg offset:0 atIndex:1];
                        [e setBuffer:bOu offset:0 atIndex:2];
                        [e setBytes:&nb length:4 atIndex:3];
                        [e setBytes:&it length:4 atIndex:4];
                        if (!is_reg) [e setThreadgroupMemoryLength:tg_b atIndex:0];
                        MTLSize grid = is_reg ? MTLSizeMake((nb + 3u) / 4u, 1, 1) : MTLSizeMake(nb, 1, 1);
                        for (uint32_t c = 0; c < cpc; ++c) {
                            [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
                        }
                    });
                    double med_us = bs.med_cb_us / (double)cpc;
                    double min_us = bs.min_cb_us / (double)cpc;
                    if (strcmp(v.name, "tgem_radix2_raw") == 0) base_us = med_us;
                    double spdup = (base_us > 0.0) ? (base_us / med_us) : 1.0;
                    double ns_blk_it = (med_us * 1e3) / ((double)nb * (double)it);
                    double bytes_moved = 2.0 * (double)nb * 512.0 * 4.0 * (double)it;
                    double gbps = (bytes_moved / (med_us * 1e-6)) / 1e9;
                    ErrStats es = compare_vec((const float *)bOu.contents, dref.data(), chk_blks * 512u);
                    if (es.nan_count != 0 || es.max_abs > 5e-4) {
                        fprintf(stderr, "ERROR: FWHT-512 parity failed on %s %s: err=%.3e nan=%d\n",
                                sp.regime, v.name, es.max_abs, es.nan_count);
                        return 1;
                    }
                    fprintf(fp, "%s,%u,%u,%u,%s,%u,%.3f,%.3f,%.3f,%.2f,%.4f,%.4e,%.1f,%.4f,%d\n",
                            sp.regime, nb, nb * 512u, it, v.name, tg_b, med_us, min_us,
                            ns_blk_it, gbps, spdup, es.max_abs,
                            bs.dlt.gpuph_weighted_mhz, bs.dlt.gpuph_active_duty, bs.dlt.gpuph_p6_locked);
                    printf("  %-14s %-14s (tgem=%4uB): med=%7.3f us (%5.2fx) | %6.1f ns/blk-it | %6.1f GB/s | err=%.2e\n",
                           sp.regime, v.name, tg_b, med_us, spdup, ns_blk_it, gbps, es.max_abs);
                }
            }
            fclose(fp);
        }

        /* =====================================================================
         * EXPERIMENT 2: Cold-DRAM Ring-Buffered GEMV Benchmark Across 4 Shapes
         *   Shapes (M x K): 2560x2560, 4096x2560, 10240x2560, 2560x10240
         *   Arms: dense_fp16, unpacked_2b_bitslip, packed_5t_branch,
         *         packed_5t_bitslip, fwht512_plus_5t_bitslip
         *   Every arm allocates a ring buffer >= 85 MiB (> 48 MiB SLC!) so
         *   IOReport GFX DCS RD reflects genuine cold LPDDR5 DRAM traffic!
         * ===================================================================== */
        {
            std::string path = out_dir + "/ternary_gemv_shapes_apple7.csv";
            FILE *fp = fopen(path.c_str(), "w");
            if (!fp) return 1;
            fprintf(fp, "shape,M,K,arm,bpw,ring_slots,ring_total_mib,logical_wt_mib,calls_per_cb,meas_cbs,med_gpu_us,min_gpu_us,speedup_vs_fp16,eff_dram_gbps,ior_dcs_rd_mib_per_call,dcs_rd_ratio_vs_fp16,ior_window_ms,ior_gpu_avg_w,ior_gpu_mj_per_call,ior_gpuph_mhz,ior_gpuph_duty,ior_gpuph_p6_locked,smc_phpc_w,smc_pmvr_w,smc_rail_sum_w,smc_rail_sum_mj_per_call,smc_valid,max_abs_err_vs_fp64,lut_f16_vs_f32_rmse,lut_f16_vs_f32_max_abs\n");

            struct ShapeSpec {
                const char *name;
                uint32_t M, K;
                uint32_t ring_fp16, ring_2b, ring_5t;
                uint32_t cpc_fp16, cpc_2b, cpc_5t;
                int meas_cbs;
            };
            std::vector<ShapeSpec> shapes = {
                {"2560x2560",   2560u,  2560u,  8u, 52u, 64u,  64u, 320u, 320u, 44},
                {"4096x2560",   4096u,  2560u,  5u, 32u, 40u,  40u, 192u, 192u, 44},
                {"10240x2560", 10240u,  2560u,  3u, 14u, 16u,  16u,  80u,  80u, 44},
                {"2560x10240",  2560u, 10240u,  3u, 14u, 16u,  16u,  80u,  80u, 44},
            };

            printf("\n=== EXPERIMENT 2: Cold-DRAM Ring-Buffered GEMV (Apache-2.0 Shapes, >85 MiB rings) ===\n");
            uint64_t shape_seed = 0x20261227ULL;
            for (const auto &sh : shapes) {
                @autoreleasepool {
                    TernaryMatrixHost base = generate_ternary_matrix(sh.M, sh.K, shape_seed++, log_s_host);
                    std::vector<float> hx(sh.K);
                    std::vector<int8_t> hdiag(sh.K);
                    for (uint32_t i = 0; i < sh.K; ++i) {
                        uint64_t z = sm64_next(&shape_seed);
                        hx[i] = (float)((int32_t)(z & 0xFFFFu) - 32768) * (1.0f / 16384.0f);
                        hdiag[i] = ((z >> 19) & 1u) ? 1 : -1;
                    }
                    /* FP64 references on slot 0 for dense FP16, exact binary16 LUT, and FP32 decimal LUT */
                    std::vector<double> ref_dense, ref_f16, ref_f32;
                    cpu_gemv_dense_f16_fp64(base, hx.data(), ref_dense);
                    cpu_gemv_packed_fp64(base, log_s_host, hx.data(), 0, ref_f16);
                    cpu_gemv_packed_fp64(base, log_s_host, hx.data(), 1, ref_f32);

                    /* Also compute rotated x_rot for fused FWHT-512 parity check */
                    std::vector<double> hx_d(sh.K), hx_rot_d(sh.K);
                    for (uint32_t i = 0; i < sh.K; ++i) hx_d[i] = (double)hx[i];
                    cpu_fwht512_d512_fp64(hx_d.data(), hdiag.data(), hx_rot_d.data(), sh.K / 512u);
                    std::vector<float> hx_rot_f(sh.K);
                    for (uint32_t i = 0; i < sh.K; ++i) hx_rot_f[i] = (float)hx_rot_d[i];
                    std::vector<double> ref_rot_f16;
                    cpu_gemv_packed_fp64(base, log_s_host, hx_rot_f.data(), 0, ref_rot_f16);

                    /* Exact per-slot byte footprints */
                    const size_t sz_fp16 = base.dense_f16.size() * sizeof(uint16_t);
                    const size_t sz_2b   = base.trits_2b.size() * sizeof(uint32_t);
                    const size_t sz_5t   = base.trits_5p.size();
                    const size_t sz_sc   = base.scales_u8.size();
                    const size_t sz_gn   = base.gains_u16.size() * sizeof(uint16_t);

                    /* Allocate cold-DRAM rings (slot 0 = exact verified matrix; slots 1..R-1 = copies in distinct pages) */
                    id<MTLBuffer> bRingFp16 = [dev newBufferWithLength:sz_fp16 * sh.ring_fp16 options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRing2b   = [dev newBufferWithLength:sz_2b   * sh.ring_2b   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRing5t   = [dev newBufferWithLength:sz_5t   * sh.ring_5t   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRingSc   = [dev newBufferWithLength:sz_sc   * sh.ring_5t   options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bRingGn   = [dev newBufferWithLength:sz_gn   * sh.ring_5t   options:MTLResourceStorageModeShared];
                    for (uint32_t s = 0; s < sh.ring_fp16; ++s)
                        memcpy((uint8_t *)bRingFp16.contents + (size_t)s * sz_fp16, base.dense_f16.data(), sz_fp16);
                    for (uint32_t s = 0; s < sh.ring_2b; ++s)
                        memcpy((uint8_t *)bRing2b.contents + (size_t)s * sz_2b, base.trits_2b.data(), sz_2b);
                    for (uint32_t s = 0; s < sh.ring_5t; ++s) {
                        memcpy((uint8_t *)bRing5t.contents + (size_t)s * sz_5t, base.trits_5p.data(), sz_5t);
                        memcpy((uint8_t *)bRingSc.contents + (size_t)s * sz_sc, base.scales_u8.data(), sz_sc);
                        memcpy((uint8_t *)bRingGn.contents + (size_t)s * sz_gn, base.gains_u16.data(), sz_gn);
                    }

                    id<MTLBuffer> bX    = [dev newBufferWithBytes:hx.data()    length:sh.K * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bXrot = [dev newBufferWithLength:sh.K * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bDiag = [dev newBufferWithBytes:hdiag.data() length:sh.K * sizeof(int8_t) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bY    = [dev newBufferWithLength:sh.M * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bY32  = [dev newBufferWithLength:sh.M * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bPo   = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];

                    /* Measure live Metal binary16-LUT vs FP32-LUT output divergence on slot 0 */
                    memset(bPo.contents, 0, 4);
                    {
                        uint32_t M0 = sh.M, K0 = sh.K;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:pGemv5tSlF16];
                        [e setBuffer:bRing5t offset:0 atIndex:0]; [e setBuffer:bRingSc offset:0 atIndex:1];
                        [e setBuffer:bRingGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
                        [e setBuffer:bTritSlip offset:0 atIndex:4]; [e setBuffer:bX offset:0 atIndex:5];
                        [e setBuffer:bY offset:0 atIndex:6]; [e setBuffer:bPo offset:0 atIndex:7];
                        [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                        [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [e setComputePipelineState:pGemv5tSlF32];
                        [e setBuffer:bY32 offset:0 atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        if (!check_cb_ok(cb, "lut_div_check")) return 1;
                    }
                    ErrStats lutDiv = compare_f32_f32((const float *)bY.contents, (const float *)bY32.contents, sh.M);

                    struct ArmDef {
                        const char *name;
                        int kind; /* 0=fp16, 1=2b, 2=5t_branch, 3=5t_bitslip_unchecked, 4=5t_bitslip, 5=fwht+5t_bitslip */
                        double bpw;
                        uint32_t ring_slots;
                        size_t logical_bytes;
                        uint32_t calls_per_cb;
                    };
                    std::vector<ArmDef> arms = {
                        {"dense_fp16",                  0, 16.0,     sh.ring_fp16, sz_fp16,              sh.cpc_fp16},
                        {"unpacked_2b_bitslip",         1, 2.1875,   sh.ring_2b,   sz_2b + sz_sc + sz_gn, sh.cpc_2b},
                        {"packed_5t_branch",            2, 1.7875,   sh.ring_5t,   sz_5t + sz_sc + sz_gn, sh.cpc_5t},
                        {"packed_5t_bitslip_unchecked", 3, 1.7875,   sh.ring_5t,   sz_5t + sz_sc + sz_gn, sh.cpc_5t},
                        {"packed_5t_bitslip",           4, 1.7875,   sh.ring_5t,   sz_5t + sz_sc + sz_gn, sh.cpc_5t},
                        {"fwht512_plus_5t_bitslip",     5, 1.7875,   sh.ring_5t,   sz_5t + sz_sc + sz_gn, sh.cpc_5t},
                    };

                    double fp16_us = 0.0;
                    double fp16_dcs_mib = 0.0;

                    for (const auto &arm : arms) {
                        uint32_t M0 = sh.M, K0 = sh.K;
                        uint32_t cpc = arm.calls_per_cb;
                        uint32_t rslots = arm.ring_slots;
                        int akind = arm.kind;
                        uint32_t nblk512 = K0 / 512u, it1 = 1u;
                        memset(bPo.contents, 0, 4);

                        auto encode_one_cb = ^(id<MTLComputeCommandEncoder> e, int cb_idx) {
                            for (uint32_t c = 0; c < cpc; ++c) {
                                uint32_t slot = ((uint32_t)cb_idx * cpc + c) % rslots;
                                if (akind == 0) {
                                    [e setComputePipelineState:pGemvFp16];
                                    [e setBuffer:bRingFp16 offset:(size_t)slot * sz_fp16 atIndex:0];
                                    [e setBuffer:bX offset:0 atIndex:1];
                                    [e setBuffer:bY offset:0 atIndex:2];
                                    [e setBytes:&M0 length:4 atIndex:3];
                                    [e setBytes:&K0 length:4 atIndex:4];
                                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                } else if (akind == 1) {
                                    [e setComputePipelineState:pGemv2bF16];
                                    [e setBuffer:bRing2b offset:(size_t)slot * sz_2b atIndex:0];
                                    [e setBuffer:bRingSc offset:(size_t)slot * sz_sc atIndex:1];
                                    [e setBuffer:bRingGn offset:(size_t)slot * sz_gn atIndex:2];
                                    [e setBuffer:bLogS   offset:0 atIndex:3];
                                    [e setBuffer:bX      offset:0 atIndex:4];
                                    [e setBuffer:bY      offset:0 atIndex:5];
                                    [e setBytes:&M0 length:4 atIndex:6];
                                    [e setBytes:&K0 length:4 atIndex:7];
                                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                } else if (akind == 2) {
                                    [e setComputePipelineState:pGemv5tBrF16];
                                    [e setBuffer:bRing5t offset:(size_t)slot * sz_5t atIndex:0];
                                    [e setBuffer:bRingSc offset:(size_t)slot * sz_sc atIndex:1];
                                    [e setBuffer:bRingGn offset:(size_t)slot * sz_gn atIndex:2];
                                    [e setBuffer:bLogS   offset:0 atIndex:3];
                                    [e setBuffer:bX      offset:0 atIndex:4];
                                    [e setBuffer:bY      offset:0 atIndex:5];
                                    [e setBuffer:bPo     offset:0 atIndex:6];
                                    [e setBytes:&M0 length:4 atIndex:7];
                                    [e setBytes:&K0 length:4 atIndex:8];
                                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                } else if (akind == 3 || akind == 4) {
                                    [e setComputePipelineState:(akind == 3 ? pGemv5tSlUnch : pGemv5tSlF16)];
                                    [e setBuffer:bRing5t   offset:(size_t)slot * sz_5t atIndex:0];
                                    [e setBuffer:bRingSc   offset:(size_t)slot * sz_sc atIndex:1];
                                    [e setBuffer:bRingGn   offset:(size_t)slot * sz_gn atIndex:2];
                                    [e setBuffer:bLogS     offset:0 atIndex:3];
                                    [e setBuffer:bTritSlip offset:0 atIndex:4];
                                    [e setBuffer:bX        offset:0 atIndex:5];
                                    [e setBuffer:bY        offset:0 atIndex:6];
                                    [e setBuffer:bPo       offset:0 atIndex:7];
                                    [e setBytes:&M0 length:4 atIndex:8];
                                    [e setBytes:&K0 length:4 atIndex:9];
                                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                } else {
                                    /* Single-encoder fused FWHT-512 (0 B TGEM) + memoryBarrier + 5-trits/byte bit-slip */
                                    [e setComputePipelineState:pFwhtReg];
                                    [e setBuffer:bX    offset:0 atIndex:0];
                                    [e setBuffer:bDiag offset:0 atIndex:1];
                                    [e setBuffer:bXrot offset:0 atIndex:2];
                                    [e setBytes:&nblk512 length:4 atIndex:3];
                                    [e setBytes:&it1     length:4 atIndex:4];
                                    [e dispatchThreadgroups:MTLSizeMake((nblk512 + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    [e setComputePipelineState:pGemv5tSlF16];
                                    [e setBuffer:bRing5t   offset:(size_t)slot * sz_5t atIndex:0];
                                    [e setBuffer:bRingSc   offset:(size_t)slot * sz_sc atIndex:1];
                                    [e setBuffer:bRingGn   offset:(size_t)slot * sz_gn atIndex:2];
                                    [e setBuffer:bLogS     offset:0 atIndex:3];
                                    [e setBuffer:bTritSlip offset:0 atIndex:4];
                                    [e setBuffer:bXrot     offset:0 atIndex:5];
                                    [e setBuffer:bY        offset:0 atIndex:6];
                                    [e setBuffer:bPo       offset:0 atIndex:7];
                                    [e setBytes:&M0 length:4 atIndex:8];
                                    [e setBytes:&K0 length:4 atIndex:9];
                                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                }
                            }
                        };

                        warm_p6(8);
                        BurstStats bs = run_burst(6, sh.meas_cbs, encode_one_cb, true);

                        /* Verify live output parity against exact FP64 oracle for this arm */
                        const std::vector<double> &ref_use = (akind == 0) ? ref_dense : ((akind == 5) ? ref_rot_f16 : ref_f16);
                        ErrStats es = compare_vec((const float *)bY.contents, ref_use.data(), sh.M);
                        uint32_t po_cnt = *(uint32_t *)bPo.contents;
                        if (es.nan_count != 0 || po_cnt != 0u || es.max_abs > 5e-4) {
                            fprintf(stderr, "ERROR: Exp2 parity failed %s %s: max_abs=%.4e nan=%d po=%u\n",
                                    sh.name, arm.name, es.max_abs, es.nan_count, po_cnt);
                            return 1;
                        }

                        /* Separate sustained burst for strict Tick-2 AppleSMC PHPC + PMVR (both > 0) */
                        SmcPowerReading smc_r;
                        if (sense) {
                            SmcTickTracker tr = smc_tracker_start(sense);
                            uint64_t t0 = read_cntvct_ser();
                            int scb_idx = 0;
                            while (!tr.reading.valid) {
                                NSMutableArray<id<MTLCommandBuffer>> *scbs = [NSMutableArray arrayWithCapacity:24];
                                for (int k = 0; k < 24; ++k) {
                                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                                    encode_one_cb(e, scb_idx++);
                                    [e endEncoding]; [cb commit]; [scbs addObject:cb];
                                }
                                [[scbs lastObject] waitUntilCompleted];
                                if (smc_tracker_poll(sense, tr)) break;
                                if ((double)(read_cntvct_ser() - t0) / (double)cntfrq > 2.8) break;
                            }
                            smc_r = tr.reading;
                            if (!smc_r.valid) {
                                fprintf(stderr, "ERROR: Strict Tick-2 SMC (PHPC>0 && PMVR>0) failed on %s %s\n", sh.name, arm.name);
                                return 1;
                            }
                            /* Drain IOReport 120 Hz energy accumulator after 2s SMC burst */
                            usleep(15000);
                            m1max_ior_snapshot_t drain_s;
                            m1max_ior_snapshot(sense, &drain_s);
                        }

                        double med_us = bs.med_cb_us / (double)cpc;
                        double min_us = bs.min_cb_us / (double)cpc;
                        if (akind == 0) fp16_us = med_us;
                        double spdup = (fp16_us > 0.0) ? (fp16_us / med_us) : 1.0;
                        double log_wt_mib = (double)arm.logical_bytes / (1024.0 * 1024.0);
                        double ring_mib   = log_wt_mib * (double)rslots;
                        double eff_gbps   = ((double)arm.logical_bytes / (med_us * 1e-6)) / 1e9;
                        double total_calls = (double)sh.meas_cbs * (double)cpc;
                        double dcs_rd_mib = ((double)bs.dlt.gfx_dcs_rd_bytes / total_calls) / (1024.0 * 1024.0);
                        if (akind == 0) fp16_dcs_mib = dcs_rd_mib;
                        double dcs_ratio = (dcs_rd_mib > 0.0 && fp16_dcs_mib > 0.0) ? (fp16_dcs_mib / dcs_rd_mib) : 0.0;
                        double gpu_mj_call = ((double)bs.dlt.gpu_energy_nj / 1e6) / total_calls;
                        double rail_sum_mj_call = smc_r.valid ? (smc_r.rail_sum_w * (med_us * 1e-3)) : 0.0;

                        fprintf(fp, "%s,%u,%u,%s,%.4f,%u,%.2f,%.4f,%u,%d,%.3f,%.3f,%.4f,%.2f,%.4f,%.4f,%.2f,%.3f,%.5f,%.1f,%.4f,%d,%.3f,%.3f,%.3f,%.5f,%d,%.4e,%.4e,%.4e\n",
                                sh.name, sh.M, sh.K, arm.name, arm.bpw, rslots, ring_mib, log_wt_mib,
                                cpc, sh.meas_cbs, med_us, min_us, spdup, eff_gbps, dcs_rd_mib, dcs_ratio,
                                bs.ior_window_ms, bs.dlt.gpu_avg_watts, gpu_mj_call,
                                bs.dlt.gpuph_weighted_mhz, bs.dlt.gpuph_active_duty, bs.dlt.gpuph_p6_locked,
                                smc_r.phpc_w, smc_r.pmvr_w, smc_r.rail_sum_w, rail_sum_mj_call, smc_r.valid,
                                es.max_abs, lutDiv.rmse, lutDiv.max_abs);
                        printf("  %-10s %-28s (%6.4f bpw, ring=%5.1fM): %6.2f us (%4.2fx) | %5.1f GB/s | DCS=%5.2f MiB (%4.2fx) | win=%5.1fms GPU=%5.2fW RAIL=%5.2fW (%.3f mJ) | err=%.2e\n",
                               sh.name, arm.name, arm.bpw, ring_mib, med_us, spdup, eff_gbps,
                               dcs_rd_mib, dcs_ratio, bs.ior_window_ms, bs.dlt.gpu_avg_watts,
                               smc_r.rail_sum_w, rail_sum_mj_call, es.max_abs);
                    }
                }
            }
            fclose(fp);
        }

        /* =====================================================================
         * EXPERIMENT 3A: 128-Prompt Live Metal Packed-vs-Unpacked Parity Gate
         *   32 normal + 32 sparse (90% zero) + 32 outlier (+-1000) + 32 tiny/subnormal (1e-5 / 1e-38)
         *   Tests M=2560, K=2560 across:
         *     - packed_5t_bitslip (binary16 dyadic LUT) vs FP64 host oracle
         *     - packed_5t_bitslip vs unpacked_2b_bitslip (live Metal-to-Metal parity)
         *     - fwht512_plus_5t_bitslip vs FP64 rotated oracle
         *     - binary16 dyadic LUT vs FP32 decimal LUT live divergence!
         * ===================================================================== */
        {
            const uint32_t M = 2560u, K = 2560u;
            TernaryMatrixHost pMat = generate_ternary_matrix(M, K, 0x128A7001ULL, log_s_host);
            std::vector<int8_t> pDiag(K);
            uint64_t prng = 0x128B7002ULL;
            for (uint32_t i = 0; i < K; ++i) pDiag[i] = (sm64_next(&prng) & 1u) ? 1 : -1;

            id<MTLBuffer> b5t   = [dev newBufferWithBytes:pMat.trits_5p.data()  length:pMat.trits_5p.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> b2b   = [dev newBufferWithBytes:pMat.trits_2b.data()  length:pMat.trits_2b.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSc   = [dev newBufferWithBytes:pMat.scales_u8.data() length:pMat.scales_u8.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> bGn   = [dev newBufferWithBytes:pMat.gains_u16.data() length:pMat.gains_u16.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bDg   = [dev newBufferWithBytes:pDiag.data()          length:K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bX    = [dev newBufferWithLength:K * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bXrot = [dev newBufferWithLength:K * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY5   = [dev newBufferWithLength:M * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY2   = [dev newBufferWithLength:M * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bYfw  = [dev newBufferWithLength:M * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY32  = [dev newBufferWithLength:M * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bPo   = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];

            std::string path = out_dir + "/ternary_128prompt_parity.csv";
            FILE *fp = fopen(path.c_str(), "w");
            if (!fp) return 1;
            fprintf(fp, "prompt_id,regime,p5t_vs_fp64_max_abs,p5t_vs_fp64_rmse,p5t_vs_fp64_rel_rmse,p5t_vs_fp64_top1,p5t_vs_u2b_max_abs,p5t_vs_u2b_top1,fwht_vs_fp64_max_abs,fwht_vs_fp64_top1,lut_f16_vs_f32_max_abs,lut_f16_vs_f32_rmse,lut_f16_vs_f32_rel_rmse,lut_f16_vs_f32_top1,nan_count,poison_count\n");

            const char *regimes[4] = {"normal", "sparse_90pct", "hdr_outlier_1e3", "small_subnormal"};
            int top1_p5_ok = 0, top1_u2_ok = 0, top1_fw_ok = 0, top1_lut_ok = 0;
            double worst_p5_rel = 0.0, worst_u2_abs = 0.0, worst_lut_rel = 0.0;

            printf("\n=== EXPERIMENT 3A: 128-Prompt Live Metal Packed-vs-Unpacked Parity Gate (2560x2560) ===\n");
            for (int pid = 0; pid < 128; ++pid) {
                int ridx = pid / 32;
                float *px = (float *)bX.contents;
                std::vector<double> xd(K), xrd(K);
                for (uint32_t i = 0; i < K; ++i) {
                    uint64_t z = sm64_next(&prng);
                    double u = ((double)(int32_t)(z & 0xFFFFu) - 32768.0) / 16384.0; /* ~[-2, +2] */
                    float v = 0.0f;
                    if (ridx == 0) {
                        v = (float)u;
                    } else if (ridx == 1) {
                        v = ((z >> 20) % 10u == 0u) ? (float)(u * 3.0) : 0.0f;
                    } else if (ridx == 2) {
                        v = ((z >> 20) % 64u == 0u) ? (float)(u * 500.0) : (float)(u * 0.25);
                    } else {
                        /* Mix tiny normal 1e-5 with IEEE-754 subnormal magnitudes (2^-130) on 1/8 entries */
                        v = ((z >> 20) & 7u) == 0u ? (float)(u * 7.34683969e-40) : (float)(u * 1e-5);
                    }
                    px[i] = v;
                    xd[i] = (double)v;
                }
                cpu_fwht512_d512_fp64(xd.data(), pDiag.data(), xrd.data(), K / 512u);
                std::vector<float> xrf(K);
                for (uint32_t i = 0; i < K; ++i) xrf[i] = (float)xrd[i];

                std::vector<double> ref_f16, ref_fw;
                cpu_gemv_packed_fp64(pMat, log_s_host, px, 0, ref_f16);
                cpu_gemv_packed_fp64(pMat, log_s_host, xrf.data(), 0, ref_fw);

                memset(bPo.contents, 0, 4);
                {
                    uint32_t M0 = M, K0 = K, nblk = K / 512u, it1 = 1u;
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];

                    /* 1. packed 5t bit-slip (binary16 dyadic LUT) */
                    [e setComputePipelineState:pGemv5tSlF16];
                    [e setBuffer:b5t offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1];
                    [e setBuffer:bGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
                    [e setBuffer:bTritSlip offset:0 atIndex:4]; [e setBuffer:bX offset:0 atIndex:5];
                    [e setBuffer:bY5 offset:0 atIndex:6]; [e setBuffer:bPo offset:0 atIndex:7];
                    [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    /* 2. packed 5t bit-slip (FP32 decimal LUT divergence control) */
                    [e setComputePipelineState:pGemv5tSlF32];
                    [e setBuffer:bY32 offset:0 atIndex:6];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    /* 3. unpacked 2-bit bit-slip */
                    [e setComputePipelineState:pGemv2bF16];
                    [e setBuffer:b2b offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1];
                    [e setBuffer:bGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
                    [e setBuffer:bX offset:0 atIndex:4];  [e setBuffer:bY2 offset:0 atIndex:5];
                    [e setBytes:&M0 length:4 atIndex:6]; [e setBytes:&K0 length:4 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    /* 4. fused FWHT-512 + 5t bit-slip */
                    [e setComputePipelineState:pFwhtReg];
                    [e setBuffer:bX offset:0 atIndex:0]; [e setBuffer:bDg offset:0 atIndex:1];
                    [e setBuffer:bXrot offset:0 atIndex:2]; [e setBytes:&nblk length:4 atIndex:3];
                    [e setBytes:&it1 length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake((nblk + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e setComputePipelineState:pGemv5tSlF16];
                    [e setBuffer:b5t offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1];
                    [e setBuffer:bGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
                    [e setBuffer:bTritSlip offset:0 atIndex:4]; [e setBuffer:bXrot offset:0 atIndex:5];
                    [e setBuffer:bYfw offset:0 atIndex:6]; [e setBuffer:bPo offset:0 atIndex:7];
                    [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (!check_cb_ok(cb, "parity_128")) return 1;
                }

                ErrStats e5   = compare_vec((const float *)bY5.contents, ref_f16.data(), M);
                ErrStats e2   = compare_f32_f32((const float *)bY5.contents, (const float *)bY2.contents, M);
                ErrStats efw  = compare_vec((const float *)bYfw.contents, ref_fw.data(), M);
                ErrStats elut = compare_f32_f32((const float *)bY5.contents, (const float *)bY32.contents, M);
                int nans = e5.nan_count + e2.nan_count + efw.nan_count + elut.nan_count;
                uint32_t po = *(uint32_t *)bPo.contents;

                top1_p5_ok  += e5.top1_match;
                top1_u2_ok  += e2.top1_match;
                top1_fw_ok  += efw.top1_match;
                top1_lut_ok += elut.top1_match;
                worst_p5_rel  = std::max(worst_p5_rel, e5.rel_rmse);
                worst_u2_abs  = std::max(worst_u2_abs, e2.max_abs);
                worst_lut_rel = std::max(worst_lut_rel, elut.rel_rmse);

                fprintf(fp, "%d,%s,%.4e,%.4e,%.4e,%d,%.4e,%d,%.4e,%d,%.4e,%.4e,%.4e,%d,%d,%u\n",
                        pid, regimes[ridx], e5.max_abs, e5.rmse, e5.rel_rmse, e5.top1_match,
                        e2.max_abs, e2.top1_match, efw.max_abs, efw.top1_match,
                        elut.max_abs, elut.rmse, elut.rel_rmse, elut.top1_match, nans, po);
                if (nans != 0 || po != 0u || e5.rel_rmse > 1e-5) {
                    fprintf(stderr, "ERROR: Prompt %d parity violation (rel=%.3e nan=%d po=%u)\n", pid, e5.rel_rmse, nans, po);
                    return 1;
                }
            }
            fclose(fp);
            printf("  128/128 prompts PASS: p5t_vs_fp64 top1=%d/128 (max_rel=%.3e) | p5t_vs_u2b top1=%d/128 (max_abs=%.3e) | fwht top1=%d/128 | f16_vs_f32_lut top1=%d/128 (max_rel=%.3e)\n",
                   top1_p5_ok, worst_p5_rel, top1_u2_ok, worst_u2_abs, top1_fw_ok, top1_lut_ok, worst_lut_rel);

            /* =================================================================
             * EXPERIMENT 3B: Exhaustive 13-Code Illegal Byte (243..255) Poison Matrix
             *   Plus clean max-legal control (byte = 242 -> 0 poison, 0 NaN)
             *   Tested on BOTH bit-slip AND branch kernels!
             * ================================================================= */
            std::string ppath = out_dir + "/ternary_poison_tests.csv";
            FILE *pfp = fopen(ppath.c_str(), "w");
            if (!pfp) return 1;
            fprintf(pfp, "test_id,kernel_arm,byte_code,is_legal,injected_row,injected_byte_off,poison_count,target_row_is_nan,clean_rows_finite,status\n");

            printf("\n=== EXPERIMENT 3B: Exhaustive Fail-Closed Poison Tests (byte 242 clean + 243..255 x 2 kernels) ===\n");
            int tid_p = 0;
            uint8_t *p5b = (uint8_t *)b5t.contents;
            const uint32_t bytes_row = K / 5u;
            for (int k_arm = 0; k_arm < 2; ++k_arm) {
                const char *kname = (k_arm == 0) ? "packed_5t_bitslip" : "packed_5t_branch";
                for (int code = 242; code <= 255; ++code) {
                    uint32_t inj_row = (uint32_t)(17 + (code - 242) * 13);
                    uint32_t inj_off = (uint32_t)((code * 37) % (int)bytes_row);
                    size_t idx = (size_t)inj_row * bytes_row + inj_off;
                    uint8_t saved = p5b[idx];
                    p5b[idx] = (uint8_t)code;
                    memset(bPo.contents, 0, 4);
                    uint32_t M0 = M, K0 = K;
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    if (k_arm == 0) {
                        [e setComputePipelineState:pGemv5tSlF16];
                        [e setBuffer:b5t offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1];
                        [e setBuffer:bGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
                        [e setBuffer:bTritSlip offset:0 atIndex:4]; [e setBuffer:bX offset:0 atIndex:5];
                        [e setBuffer:bY5 offset:0 atIndex:6]; [e setBuffer:bPo offset:0 atIndex:7];
                        [e setBytes:&M0 length:4 atIndex:8]; [e setBytes:&K0 length:4 atIndex:9];
                    } else {
                        [e setComputePipelineState:pGemv5tBrF16];
                        [e setBuffer:b5t offset:0 atIndex:0]; [e setBuffer:bSc offset:0 atIndex:1];
                        [e setBuffer:bGn offset:0 atIndex:2]; [e setBuffer:bLogS offset:0 atIndex:3];
                        [e setBuffer:bX offset:0 atIndex:4];  [e setBuffer:bY5 offset:0 atIndex:5];
                        [e setBuffer:bPo offset:0 atIndex:6]; [e setBytes:&M0 length:4 atIndex:7];
                        [e setBytes:&K0 length:4 atIndex:8];
                    }
                    [e dispatchThreadgroups:MTLSizeMake(M0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (!check_cb_ok(cb, "poison_matrix")) return 1;

                    uint32_t pc = *(uint32_t *)bPo.contents;
                    const float *py = (const float *)bY5.contents;
                    int tgt_nan = std::isnan(py[inj_row]) ? 1 : 0;
                    int clean_fin = 0;
                    for (uint32_t r = 0; r < M; ++r) {
                        if (r != inj_row && std::isfinite(py[r])) clean_fin++;
                    }
                    int is_leg = (code <= 242) ? 1 : 0;
                    bool ok = is_leg ? (pc == 0u && tgt_nan == 0 && clean_fin == (int)(M - 1u))
                                     : (pc == 1u && tgt_nan == 1 && clean_fin == (int)(M - 1u));
                    fprintf(pfp, "%d,%s,%d,%d,%u,%u,%u,%d,%d,%s\n",
                            tid_p++, kname, code, is_leg, inj_row, inj_off, pc, tgt_nan, clean_fin, ok ? "PASS" : "FAIL");
                    p5b[idx] = saved;
                    if (!ok) {
                        fprintf(stderr, "ERROR: Poison test failed %s code=%d pc=%u tgt_nan=%d clean=%d\n",
                                kname, code, pc, tgt_nan, clean_fin);
                        return 1;
                    }
                }
            }
            fclose(pfp);
            printf("  28/28 poison matrix tests PASS (2/2 clean code 242 + 26/26 illegal codes 243..255 fail-closed -> NaN)\n");
        }

        if (sense) m1max_sense_destroy(sense);
        printf("\nmetal_ternary_bitslip_fwht512 complete.\n");
        return 0;
    }
}
