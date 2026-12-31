// wdcsd_v6_metal.mm
// Direct Apple M1 Max Metal Port of WD-CSD v6 (Moissanite-Labs/kernels#56 @ 89642c68)
// + Bit-Identical kernels#58 shared_fixture Parity + Zero-Metadata Joint Ball-Box Lagrangian Ablation
//
// Soundness & Engineering Hardening (closing all W6_V08 Codex & Astra findings):
// 1. Zero silent-zero outputs on nonempty queries:
//    - Gather & stage-2 reduce seed maxima with -INFINITY (never -1e30f) and guard non-finite logits.
//    - Screen & compact bit-check finiteness of UB, lo_min, mid, anchor, and ExactPivot candidates;
//      any non-finite bound or 0 kept clusters on length > 0 poisons HeadCnt=0xFFFFFFFF -> NaN.
// 2. Bit-level Apple7 DAZ/FTZ-immune poison guards:
//    - Checks raw IEEE-754 uint32 bits BEFORE FP ops: rejects negative subnormals (e.g. margin=-2^-149),
//      scale <= 0 / subnormal, BScale <= 0 / subnormal, inverted bmin > bmax, and checks ALL retained
//      clusters' K_scale, V_scale, V_zero, and pivot BScale inside gather!
// 3. Exact FP64 box endpoint enclosure:
//    - fp32_scale_ceil_127 verifies 127.0 * (double)bs >= amax in exact FP64 (zero rounding error;
//      closes the 0x3c010204 -> 1 - 2^-28 counterexample!). Builder & auditor enforce exact FP64 bounds.
// 4. Sound Apple7 FTZ output certificate:
//    - Global cross-cluster midpoint shift bound k_span2 = max||k||_2 + max||m||_2 (and k_span_inf).
//    - Explicit Apple7 DAZ/FTZ subnormal operand error in ds_dot: 2*s*2^-126*(D*k_span_inf + q_norm1).
//    - Conservative 2^-15 (256*2^-23 > 129*2^-23) exp2 step bound over s_tile+5 rescale steps.
//    - Explicit FP32 unnormalized accumulation overflow guard (returns +Inf if 2*N_live*V_stored >= FLT_MAX).
// 5. 100% full-head (ALL Hq) FP64 output verification (NaN-safe, poison-count-safe) + universal
//    parallel HMAC-SHA256 index sealing across ALL sizes (8K..512K + tail + shared_fixture), binding
//    all 8 buffers in int8k_int4v mode (k, v, ks, vs, vz, bminmax, bscale, r_mid) and 5 in bf16 mode.
// 6. Bit-identical kernels#58 shared_fixture.py (sha256 ff5ecfa0a403...) 144/144 active-mask parity
//    arm + Astra zero-metadata Joint Ball-Box Lagrangian ablation (0 B extra metadata!).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <CommonCrypto/CommonDigest.h>
#include <CommonCrypto/CommonHMAC.h>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <unistd.h>

#ifndef HAVE_M1MAX_SENSE
#define HAVE_M1MAX_SENSE 1
#endif

#if HAVE_M1MAX_SENSE
#include "m1max_sense.h"
#else
#include <math.h>
#include <stdint.h>
struct m1max_sense_ctx_t { int dummy; };
struct m1max_ior_snapshot_t { uint64_t t; };
struct m1max_ior_delta_t {
    double duration_s;
    int64_t gfx_fabric_rd_bytes, gfx_dcs_rd_bytes, cpu_dcs_rd_bytes, cpu_dcs_wr_bytes;
    double group13_slc_hit_rate;
    int64_t gpu_energy_nj;
    double gpu_avg_watts, gpu_mj_per_decode, gpu_tok_per_joule;
    double gpuph_active_duty, gpuph_weighted_mhz;
    int32_t gpuph_p6_locked;
};
static inline m1max_sense_ctx_t *m1max_sense_create(void) { static m1max_sense_ctx_t s{0}; return &s; }
static inline void m1max_sense_destroy(m1max_sense_ctx_t *) {}
static inline uint64_t m1max_read_cntvct(void) {
    uint64_t v = 0;
#if defined(__aarch64__)
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
#endif
    return v;
}
static inline uint64_t m1max_read_cntfrq(void) {
    uint64_t v = 24000000ULL;
#if defined(__aarch64__)
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
#endif
    return v;
}
static inline int m1max_ior_snapshot(m1max_sense_ctx_t *, m1max_ior_snapshot_t *out) {
    out->t = m1max_read_cntvct();
    return 0;
}
static inline int m1max_ior_compute_delta(const m1max_ior_snapshot_t *b, const m1max_ior_snapshot_t *a,
                                          int64_t, m1max_ior_delta_t *out) {
    *out = {};
    out->duration_s = (double)(a->t - b->t) / (double)m1max_read_cntfrq();
    return 0;
}
#endif

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

static NSString *kV6Shaders = @R"(
#include <metal_stdlib>
using namespace metal;

inline uint map_ushort_23_31_sub(ushort x) {
    ushort xm = x & ushort(8191);
    ushort q = xm >> 5;
    ushort r = xm >> 10;
    ushort bank = (xm - (q << 3) - q - r) & ushort(31);
    return uint((xm & ushort(~31)) | bank);
}

inline float sub16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float sub8_sum(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

inline float4 unpack_bf16x4(uint2 r) {
    return float4(
        as_type<float>(r.x << 16),
        as_type<float>(r.x & 0xFFFF0000u),
        as_type<float>(r.y << 16),
        as_type<float>(r.y & 0xFFFF0000u)
    );
}

// Bit-level IEEE-754 checks immune to Apple7 DAZ/FTZ and compiler fast-math!
// limit_bits = as_type<uint>(2^50) = 0x58800000u
constant uint LIMIT_2P50_BITS = 0x58800000u;

inline bool f32_is_finite_bits(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline bool vec4_signed_bad(float4 v) {
    uint4 u = as_type<uint4>(v) & 0x7FFFFFFFu;
    return any((u & 0x7F800000u) == 0x7F800000u) || any(u > LIMIT_2P50_BITS);
}

// Rejects NaN, Inf, any negative bit pattern (incl. -2^-149 and -0.0!), positive subnormals, and > 2^50
inline bool scalar_nonneg_bad(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x80000000u) != 0u) return true;                     // any negative sign bit (incl. -2^-149!)
    if ((u & 0x7F800000u) == 0x7F800000u) return true;            // NaN or +Inf
    if (u != 0u && (u & 0x7F800000u) == 0u) return true;          // positive subnormal (< 2^-126)
    return u > LIMIT_2P50_BITS;
}

// Strictly positive finite normal in [2^-126, 2^50]
inline bool scalar_pos_bad(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x80000000u) != 0u) return true;
    uint exp = u & 0x7F800000u;
    if (exp == 0u || exp == 0x7F800000u) return true;             // 0, subnormal, Inf, NaN
    return u > LIMIT_2P50_BITS;
}

inline bool scalar_signed_bad(float x) {
    uint u = as_type<uint>(x) & 0x7FFFFFFFu;
    if ((u & 0x7F800000u) == 0x7F800000u) return true;
    return u > LIMIT_2P50_BITS;
}

inline void unpack_bminmax4(uint2 r, thread float4 &bmin_o, thread float4 &bmax_o) {
    char4 c0 = as_type<char4>(r.x);
    char4 c1 = as_type<char4>(r.y);
    bmin_o = float4(float(c0.x), float(c0.z), float(c1.x), float(c1.z));
    bmax_o = float4(float(c0.y), float(c0.w), float(c1.y), float(c1.w));
}

// ---------------------------------------------------------------------------
// 0. Dense BF16 Flash GQA Baseline (G in {3, 4}, -INFINITY safe, 64-bit ulong)
// ---------------------------------------------------------------------------
template <uint G>
void dense_bf16_flash_gqa_impl(
    device const float* Q, device const uint4* K_bf16, device const uint4* V_bf16,
    device float4* partO, device float2* partML,
    uint Hkv, uint N, uint length, uint nSplits, float scale_log2e,
    uint2 tgid, uint simd_id, uint lane,
    threadgroup float* tg_o, threadgroup float* tg_m, threadgroup float* tg_l)
{
    uint kv_h = tgid.y, split_id = tgid.x;
    if (kv_h >= Hkv || split_id >= nSplits) return;
    uint sub_id = lane >> 4, sl = lane & 15u, sw_id = (simd_id << 1) + sub_id;
    float4 q_lo[G], q_hi[G], o_lo[G], o_hi[G];
    float m_val[G], l_val[G];
    uint base_d = sl << 3;
    #pragma unroll
    for (uint g = 0; g < G; ++g) {
        uint qoff = (kv_h * G + g) * 128u + base_d;
        q_lo[g] = float4(Q[qoff+0u], Q[qoff+2u], Q[qoff+4u], Q[qoff+6u]);
        q_hi[g] = float4(Q[qoff+1u], Q[qoff+3u], Q[qoff+5u], Q[qoff+7u]);
        o_lo[g] = float4(0.0f); o_hi[g] = float4(0.0f);
        m_val[g] = -INFINITY; l_val[g] = 0.0f;
    }
    uint liveN = min(N, length);
    uint toksPerSplit = (liveN + nSplits - 1u) / nSplits;
    uint tokStart = split_id * toksPerSplit;
    uint tokEnd = min(tokStart + toksPerSplit, liveN);
    ulong kvBase = ulong(kv_h) * ulong(N);

    uint t = tokStart + sw_id;
    for (; t + 8u < tokEnd; t += 16u) {
        ulong idx0 = (kvBase + ulong(t)) * 16ul + ulong(sl);
        ulong idx1 = (kvBase + ulong(t + 8u)) * 16ul + ulong(sl);
        uint4 kr0 = K_bf16[idx0], kr1 = K_bf16[idx1];
        float4 k0_lo = as_type<float4>(kr0 << 16), k0_hi = as_type<float4>(kr0 & 0xFFFF0000u);
        float4 k1_lo = as_type<float4>(kr1 << 16), k1_hi = as_type<float4>(kr1 & 0xFFFF0000u);
        float s0[G], s1[G];
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            s0[g] = sub16_sum(dot(q_lo[g], k0_lo) + dot(q_hi[g], k0_hi)) * scale_log2e;
            s1[g] = sub16_sum(dot(q_lo[g], k1_lo) + dot(q_hi[g], k1_hi)) * scale_log2e;
        }
        uint4 vr0 = V_bf16[idx0], vr1 = V_bf16[idx1];
        float4 v0_lo = as_type<float4>(vr0 << 16), v0_hi = as_type<float4>(vr0 & 0xFFFF0000u);
        float4 v1_lo = as_type<float4>(vr1 << 16), v1_hi = as_type<float4>(vr1 & 0xFFFF0000u);
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            float m_new = max(m_val[g], max(s0[g], s1[g]));
            float alpha = (l_val[g] > 0.0f) ? fast::exp2(m_val[g] - m_new) : 0.0f;
            float w0 = fast::exp2(s0[g] - m_new), w1 = fast::exp2(s1[g] - m_new);
            l_val[g] = fma(l_val[g], alpha, w0 + w1); m_val[g] = m_new;
            o_lo[g] = fma(o_lo[g], alpha, fma(v0_lo, w0, v1_lo * w1));
            o_hi[g] = fma(o_hi[g], alpha, fma(v0_hi, w0, v1_hi * w1));
        }
    }
    if (t < tokEnd) {
        ulong idx0 = (kvBase + ulong(t)) * 16ul + ulong(sl);
        uint4 kr0 = K_bf16[idx0], vr0 = V_bf16[idx0];
        float4 k0_lo = as_type<float4>(kr0 << 16), k0_hi = as_type<float4>(kr0 & 0xFFFF0000u);
        float4 v0_lo = as_type<float4>(vr0 << 16), v0_hi = as_type<float4>(vr0 & 0xFFFF0000u);
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            float s0 = sub16_sum(dot(q_lo[g], k0_lo) + dot(q_hi[g], k0_hi)) * scale_log2e;
            float m_new = max(m_val[g], s0);
            float alpha = (l_val[g] > 0.0f) ? fast::exp2(m_val[g] - m_new) : 0.0f;
            float w0 = fast::exp2(s0 - m_new);
            l_val[g] = fma(l_val[g], alpha, w0); m_val[g] = m_new;
            o_lo[g] = fma(o_lo[g], alpha, v0_lo * w0); o_hi[g] = fma(o_hi[g], alpha, v0_hi * w0);
        }
    }
    for (uint g = 0; g < G; ++g) {
        float m_ot = simd_shuffle_xor(m_val[g], 16), l_ot = simd_shuffle_xor(l_val[g], 16);
        float m_sg = max(m_val[g], m_ot);
        float w_me = (l_val[g] > 0.0f) ? fast::exp2(m_val[g] - m_sg) : 0.0f;
        float w_ot = (l_ot > 0.0f) ? fast::exp2(m_ot - m_sg) : 0.0f;
        float l_sg = l_val[g] * w_me + l_ot * w_ot;
        float4 ol = fma(o_lo[g], w_me, simd_shuffle_xor(o_lo[g], 16) * w_ot);
        float4 oh = fma(o_hi[g], w_me, simd_shuffle_xor(o_hi[g], 16) * w_ot);
        if (sub_id == 0u) {
            ushort rb = ushort((simd_id << 7) + base_d);
            tg_o[map_ushort_23_31_sub(rb + ushort(0))] = ol.x; tg_o[map_ushort_23_31_sub(rb + ushort(1))] = oh.x;
            tg_o[map_ushort_23_31_sub(rb + ushort(2))] = ol.y; tg_o[map_ushort_23_31_sub(rb + ushort(3))] = oh.y;
            tg_o[map_ushort_23_31_sub(rb + ushort(4))] = ol.z; tg_o[map_ushort_23_31_sub(rb + ushort(5))] = oh.z;
            tg_o[map_ushort_23_31_sub(rb + ushort(6))] = ol.w; tg_o[map_ushort_23_31_sub(rb + ushort(7))] = oh.w;
            if (sl == 0u) { tg_m[simd_id] = m_sg; tg_l[simd_id] = l_sg; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float m_tg = -INFINITY;
            #pragma unroll
            for (uint sg = 0; sg < 4u; ++sg) if (tg_l[sg] > 0.0f) m_tg = max(m_tg, tg_m[sg]);
            float l_tg = 0.0f; float4 o_tg = float4(0.0f);
            ushort cb = ushort(lane << 2);
            #pragma unroll
            for (uint sg = 0; sg < 4u; ++sg) {
                float ls = tg_l[sg];
                if (ls > 0.0f) {
                    float w = fast::exp2(tg_m[sg] - m_tg); l_tg += ls * w;
                    ushort idx = ushort((sg << 7) + cb);
                    float4 ovs = float4(tg_o[map_ushort_23_31_sub(idx + ushort(0))],
                                        tg_o[map_ushort_23_31_sub(idx + ushort(1))],
                                        tg_o[map_ushort_23_31_sub(idx + ushort(2))],
                                        tg_o[map_ushort_23_31_sub(idx + ushort(3))]);
                    o_tg = fma(ovs, w, o_tg);
                }
            }
            ulong outIdx = ulong(kv_h * G + g) * ulong(nSplits) + ulong(split_id);
            partO[outIdx * 32ul + ulong(lane)] = o_tg;
            if (lane == 0u) partML[outIdx] = float2(m_tg, l_tg);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dense_bf16_flash_gqa_g4(
    device const float* Q [[buffer(0)]], device const uint4* K [[buffer(1)]],
    device const uint4* V [[buffer(2)]], device float4* partO [[buffer(3)]],
    device float2* partML [[buffer(4)]], constant uint32_t& Hkv [[buffer(5)]],
    constant uint32_t& N [[buffer(6)]], constant uint32_t& len [[buffer(7)]],
    constant uint32_t& nSplits [[buffer(8)]], constant float& sc [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_o[512], tg_m[4], tg_l[4];
    dense_bf16_flash_gqa_impl<4>(Q, K, V, partO, partML, Hkv, N, len, nSplits, sc, tgid, simd_id, lane, tg_o, tg_m, tg_l);
}

kernel void dense_bf16_flash_gqa_g3(
    device const float* Q [[buffer(0)]], device const uint4* K [[buffer(1)]],
    device const uint4* V [[buffer(2)]], device float4* partO [[buffer(3)]],
    device float2* partML [[buffer(4)]], constant uint32_t& Hkv [[buffer(5)]],
    constant uint32_t& N [[buffer(6)]], constant uint32_t& len [[buffer(7)]],
    constant uint32_t& nSplits [[buffer(8)]], constant float& sc [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_o[512], tg_m[4], tg_l[4];
    dense_bf16_flash_gqa_impl<3>(Q, K, V, partO, partML, Hkv, N, len, nSplits, sc, tgid, simd_id, lane, tg_o, tg_m, tg_l);
}

// ---------------------------------------------------------------------------
// 1A. WD-CSD v6 Screen Kernel (264 B/cluster, MTLMathModeSafe, fp contract off)
//     JOINT_LAG = 0: standard min(ball, box)
//     JOINT_LAG = 1: Astra zero-metadata joint ball-box Lagrangian refinement!
// ---------------------------------------------------------------------------
#pragma clang fp contract(off)
template <uint G, uint JOINT_LAG>
void v6_screen_split_impl(
    device const float4* Q,            // [Hq, 32]
    device const uint4* BMinMax_u4,    // [Hkv, C, 16]
    device const float* BScale,        // [Hkv, C]
    device const float* RMid,          // [Hkv, C]
    device float* UB_out,              // [Hq, C]
    device float* PartAnchor,          // [Hq, S_SCR]
    device uint32_t* PartPivot,        // [Hq, S_SCR]
    device float* PartMid,             // [Hq, S_SCR]
    device uint32_t* PartMidPiv,       // [Hq, S_SCR]
    device uint32_t* PartPoison,       // [Hq, S_SCR]
    uint Hkv, uint C, uint length, uint S_SCR, float scale,
    uint2 tgid, uint simd_id, uint lane, uint ltid,
    threadgroup uint4* tg_bm,          // [16 * 16] = 4 KB
    threadgroup float* tg_bs,          // [16]
    threadgroup float* tg_rm)          // [16]
{
    uint kv_h = tgid.y, split_s = tgid.x;
    if (kv_h >= Hkv || split_s >= S_SCR) return;

    uint q_h = kv_h * G + simd_id;
    uint sub_id = lane >> 3;
    uint sl = lane & 7u;
    uint nThreads = G * 32u;

    uint qoff = q_h * 32u + (sl << 2);
    float4 q0 = Q[qoff + 0u], q1 = Q[qoff + 1u], q2 = Q[qoff + 2u], q3 = Q[qoff + 3u];
    float4 aq0 = abs(q0), aq1 = abs(q1), aq2 = abs(q2), aq3 = abs(q3);

    const float pad_coeff = 2.44140625e-4f; // 16 * 128 * 2^-23

    bool pois = vec4_signed_bad(q0) || vec4_signed_bad(q1) || vec4_signed_bad(q2) ||
                vec4_signed_bad(q3) || scalar_pos_bad(scale);
    pois = simd_any(pois);

    // Safe scaled L2 norm preventing overflow when |q_i| ~ 2^49 (q_i^2 ~ 2^98 < 2^128, but guard anyway!)
    float q_max_l = max(max(max(aq0.x, aq0.y), max(aq0.z, aq0.w)),
                        max(max(max(aq1.x, aq1.y), max(aq1.z, aq1.w)),
                            max(max(max(aq2.x, aq2.y), max(aq2.z, aq2.w)),
                                max(max(aq3.x, aq3.y), max(aq3.z, aq3.w)))));
    q_max_l = max(q_max_l, simd_shuffle_xor(q_max_l, 4));
    q_max_l = max(q_max_l, simd_shuffle_xor(q_max_l, 2));
    q_max_l = max(q_max_l, simd_shuffle_xor(q_max_l, 1));
    float q_norm = 0.0f;
    if (q_max_l > 0.0f) {
        float inv_qm = 1.0f / q_max_l;
        float4 s0 = aq0 * inv_qm, s1 = aq1 * inv_qm, s2 = aq2 * inv_qm, s3 = aq3 * inv_qm;
        float sq = sub8_sum((s0.x*s0.x + s0.y*s0.y + s0.z*s0.z + s0.w*s0.w) +
                            (s1.x*s1.x + s1.y*s1.y + s1.z*s1.z + s1.w*s1.w) +
                            (s2.x*s2.x + s2.y*s2.y + s2.z*s2.z + s2.w*s2.w) +
                            (s3.x*s3.x + s3.y*s3.y + s3.z*s3.z + s3.w*s3.w));
        q_norm = q_max_l * sqrt(sq);
    }
    if (!f32_is_finite_bits(q_norm)) pois = true;

    uint cPerSplit = (C + S_SCR - 1u) / S_SCR;
    uint cStart = split_s * cPerSplit;
    uint cEnd = min(cStart + cPerSplit, C);
    ulong kvBaseC = ulong(kv_h) * ulong(C);

    float best_anc = -INFINITY, best_mid = -INFINITY;
    uint best_piv = 0u, best_mpiv = 0u;

    for (uint tc = cStart; tc < cEnd; tc += 16u) {
        uint tile_n = min(16u, cEnd - tc);
        uint u4s = tile_n << 4;
        for (uint idx = ltid; idx < u4s; idx += nThreads) {
            uint c = tc + (idx >> 4);
            tg_bm[idx] = BMinMax_u4[(kvBaseC + ulong(c)) * 16ul + ulong(idx & 15u)];
        }
        if (ltid < tile_n) {
            tg_bs[ltid] = BScale[kvBaseC + ulong(tc + ltid)];
            tg_rm[ltid] = RMid[kvBaseC + ulong(tc + ltid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint lc = sub_id; lc < tile_n; lc += 4u) {
            uint c = tc + lc;
            bool live = (c * 32u < length);
            uint4 r01 = tg_bm[(lc << 4) + (sl << 1) + 0u];
            uint4 r23 = tg_bm[(lc << 4) + (sl << 1) + 1u];
            float4 mn0, mx0, mn1, mx1, mn2, mx2, mn3, mx3;
            unpack_bminmax4(r01.xy, mn0, mx0); unpack_bminmax4(r01.zw, mn1, mx1);
            unpack_bminmax4(r23.xy, mn2, mx2); unpack_bminmax4(r23.zw, mn3, mx3);

            float bs = tg_bs[lc], rm = tg_rm[lc];
            bool bad_box = any(mn0 > mx0) || any(mn1 > mx1) || any(mn2 > mx2) || any(mn3 > mx3);
            // BScale must be strictly positive normal; RMid must be non-negative finite normal/zero!
            if (live && (bad_box || scalar_pos_bad(bs) || scalar_nonneg_bad(rm))) {
                pois = true;
            }

            float4 m0 = 0.5f * (mn0 + mx0), h0 = 0.5f * max(mx0 - mn0, float4(0.0f));
            float4 m1 = 0.5f * (mn1 + mx1), h1 = 0.5f * max(mx1 - mn1, float4(0.0f));
            float4 m2 = 0.5f * (mn2 + mx2), h2 = 0.5f * max(mx2 - mn2, float4(0.0f));
            float4 m3 = 0.5f * (mn3 + mx3), h3 = 0.5f * max(mx3 - mn3, float4(0.0f));

            float4 p0 = m0 * q0, p1 = m1 * q1, p2 = m2 * q2, p3 = m3 * q3;
            float m_sum = sub8_sum((p0.x + p0.y + p0.z + p0.w) + (p1.x + p1.y + p1.z + p1.w) +
                                   (p2.x + p2.y + p2.z + p2.w) + (p3.x + p3.y + p3.z + p3.w));
            float a_sum = sub8_sum((abs(p0.x) + abs(p0.y) + abs(p0.z) + abs(p0.w)) +
                                   (abs(p1.x) + abs(p1.y) + abs(p1.z) + abs(p1.w)) +
                                   (abs(p2.x) + abs(p2.y) + abs(p2.z) + abs(p2.w)) +
                                   (abs(p3.x) + abs(p3.y) + abs(p3.z) + abs(p3.w)));
            float4 b0 = h0 * aq0, b1 = h1 * aq1, b2 = h2 * aq2, b3 = h3 * aq3;
            float b_sum = sub8_sum((b0.x + b0.y + b0.z + b0.w) + (b1.x + b1.y + b1.z + b1.w) +
                                   (b2.x + b2.y + b2.z + b2.w) + (b3.x + b3.y + b3.z + b3.w));

            // Optional Astra zero-metadata Joint Ball-Box Lagrangian penalty (0 B extra metadata!)
            float lag_sum = 0.0f;
            if (JOINT_LAG != 0u && rm > 1e-12f && q_norm > 1e-12f) {
                float r_over_q = rm / q_norm;
                float4 e0 = max(float4(0.0f), aq0 * r_over_q - h0 * bs);
                float4 e1 = max(float4(0.0f), aq1 * r_over_q - h1 * bs);
                float4 e2 = max(float4(0.0f), aq2 * r_over_q - h2 * bs);
                float4 e3 = max(float4(0.0f), aq3 * r_over_q - h3 * bs);
                lag_sum = sub8_sum((e0.x*e0.x + e0.y*e0.y + e0.z*e0.z + e0.w*e0.w) +
                                   (e1.x*e1.x + e1.y*e1.y + e1.z*e1.z + e1.w*e1.w) +
                                   (e2.x*e2.x + e2.y*e2.y + e2.z*e2.z + e2.w*e2.w) +
                                   (e3.x*e3.x + e3.y*e3.y + e3.z*e3.z + e3.w*e3.w));
            }

            if (sl == 0u) {
                if (live) {
                    float mid = (m_sum * bs) * scale;
                    float abs_dot = (a_sum * bs) * scale;
                    float box_half = b_sum * bs;
                    float ball_half = q_norm * rm;
                    float half_w = min(ball_half, box_half);
                    if (JOINT_LAG != 0u && rm > 1e-12f && q_norm > 1e-12f && f32_is_finite_bits(lag_sum) && lag_sum > 0.0f) {
                        // Conservative outward-safe penalty shrink (never over-subtracts under FP32!)
                        float pen = (0.5f * (q_norm / rm)) * lag_sum;
                        if (f32_is_finite_bits(pen) && pen > 0.0f) {
                            float pen_safe = pen * (1.0f - 4.0f * pad_coeff);
                            float joint_half = max(0.0f, ball_half - pen_safe);
                            half_w = min(half_w, joint_half);
                        }
                    }
                    float width = half_w * scale;
                    float pad = pad_coeff * (1.0f + (abs_dot + width));
                    float ub = (mid + width) + pad;
                    float lo_min = (mid - width) - pad;
                    if (!f32_is_finite_bits(ub) || !f32_is_finite_bits(lo_min) || !f32_is_finite_bits(mid)) {
                        pois = true;
                        UB_out[ulong(q_h) * ulong(C) + ulong(c)] = NAN;
                    } else {
                        UB_out[ulong(q_h) * ulong(C) + ulong(c)] = ub;
                        if (lo_min > best_anc) { best_anc = lo_min; best_piv = c; }
                        if (mid > best_mid)    { best_mid = mid;    best_mpiv = c; }
                    }
                } else {
                    UB_out[ulong(q_h) * ulong(C) + ulong(c)] = -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    pois = simd_any(pois);
    #pragma unroll
    for (uint xr = 8u; xr <= 16u; xr <<= 1) {
        float oa = simd_shuffle_xor(best_anc, xr); uint op = simd_shuffle_xor(best_piv, xr);
        if (oa > best_anc) { best_anc = oa; best_piv = op; }
        float om = simd_shuffle_xor(best_mid, xr); uint omp = simd_shuffle_xor(best_mpiv, xr);
        if (om > best_mid) { best_mid = om; best_mpiv = omp; }
    }
    if (lane == 0u) {
        ulong outIdx = ulong(q_h) * ulong(S_SCR) + ulong(split_s);
        PartAnchor[outIdx] = pois ? NAN : best_anc;
        PartPivot[outIdx] = best_piv;
        PartMid[outIdx] = pois ? NAN : best_mid;
        PartMidPiv[outIdx] = best_mpiv;
        PartPoison[outIdx] = pois ? 1u : 0u;
    }
}

#define DEF_V6_SCR(NAME, GVAL, JLAG) \
kernel void NAME( \
    device const float4* Q [[buffer(0)]], device const uint4* BM [[buffer(1)]], \
    device const float* BS [[buffer(2)]], device const float* RM [[buffer(3)]], \
    device float* UB [[buffer(4)]], device float* PAnc [[buffer(5)]], \
    device uint32_t* PPiv [[buffer(6)]], device float* PMid [[buffer(7)]], \
    device uint32_t* PMPiv [[buffer(8)]], device uint32_t* PPois [[buffer(9)]], \
    constant uint32_t& Hkv [[buffer(10)]], constant uint32_t& C [[buffer(11)]], \
    constant uint32_t& len [[buffer(12)]], constant uint32_t& S_SCR [[buffer(13)]], \
    constant float& sc [[buffer(14)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint ltid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup uint4 tg_bm[256]; threadgroup float tg_bs[16], tg_rm[16]; \
    v6_screen_split_impl<GVAL, JLAG>(Q, BM, BS, RM, UB, PAnc, PPiv, PMid, PMPiv, PPois, Hkv, C, len, S_SCR, sc, \
                                     tgid, simd_id, lane, ltid, tg_bm, tg_bs, tg_rm); \
}

DEF_V6_SCR(v6_screen_g4,       4, 0)
DEF_V6_SCR(v6_screen_g3,       3, 0)
DEF_V6_SCR(v6_screen_g4_joint, 4, 1)
DEF_V6_SCR(v6_screen_g3_joint, 3, 1)

// ---------------------------------------------------------------------------
// 1B. v5.1 Reference Ball-Only Screen (same-run head-to-head comparison)
// ---------------------------------------------------------------------------
template <uint G>
void v51_screen_ball_impl(
    device const float4* Q, device const uint4* Mu_bf16_u4, device const float* Radius,
    device float* UB_out, device float* PartAnchor, device uint32_t* PartPivot, device uint32_t* PartPoison,
    uint Hkv, uint N, uint C, uint length, uint S_SCR, float scale, uint mean_anchor,
    uint2 tgid, uint simd_id, uint lane, uint ltid,
    threadgroup uint4* tg_mu, threadgroup float* tg_rad)
{
    uint kv_h = tgid.y, split_s = tgid.x;
    if (kv_h >= Hkv || split_s >= S_SCR) return;
    uint q_h = kv_h * G + simd_id, sub_id = lane >> 3, sl = lane & 7u, nThreads = G * 32u;
    uint qoff = q_h * 32u + (sl << 2);
    float4 q0 = Q[qoff+0u], q1 = Q[qoff+1u], q2 = Q[qoff+2u], q3 = Q[qoff+3u];
    float4 aq0 = abs(q0), aq1 = abs(q1), aq2 = abs(q2), aq3 = abs(q3);
    const float inv_255 = 0.003921568859368563f;
    const float bf16_sub_floor = 1.1754943508222875e-38f;
    const float pad_coeff = 2.44140625e-4f;
    bool pois = vec4_signed_bad(q0) || vec4_signed_bad(q1) || vec4_signed_bad(q2) ||
                vec4_signed_bad(q3) || scalar_pos_bad(scale);
    pois = simd_any(pois);
    float q_norm = sqrt(sub8_sum(dot(q0,q0) + dot(q1,q1) + dot(q2,q2) + dot(q3,q3)) + 1e-34f);
    float q_l1 = sub8_sum((aq0.x+aq0.y+aq0.z+aq0.w) + (aq1.x+aq1.y+aq1.z+aq1.w) +
                          (aq2.x+aq2.y+aq2.z+aq2.w) + (aq3.x+aq3.y+aq3.z+aq3.w));
    uint cPerSplit = (C + S_SCR - 1u) / S_SCR, cStart = split_s * cPerSplit, cEnd = min(cStart + cPerSplit, C);
    ulong kvBaseC = ulong(kv_h) * ulong(C);
    float best_anc = -INFINITY; uint best_piv = 0u;

    for (uint tc = cStart; tc < cEnd; tc += 16u) {
        uint tile_n = min(16u, cEnd - tc), mu_u4s = tile_n << 4;
        for (uint idx = ltid; idx < mu_u4s; idx += nThreads) {
            uint c = tc + (idx >> 4);
            tg_mu[idx] = Mu_bf16_u4[(kvBaseC + ulong(c)) * 16ul + ulong(idx & 15u)];
        }
        if (ltid < tile_n) tg_rad[ltid] = Radius[kvBaseC + ulong(tc + ltid)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint lc = sub_id; lc < tile_n; lc += 4u) {
            uint c = tc + lc; bool live = (c * 32u < length);
            uint4 m01 = tg_mu[(lc << 4) + (sl << 1) + 0u], m23 = tg_mu[(lc << 4) + (sl << 1) + 1u];
            float4 mu0 = unpack_bf16x4(m01.xy), mu1 = unpack_bf16x4(m01.zw);
            float4 mu2 = unpack_bf16x4(m23.xy), mu3 = unpack_bf16x4(m23.zw);
            float rad = tg_rad[lc];
            if (live && (vec4_signed_bad(mu0) || vec4_signed_bad(mu1) || vec4_signed_bad(mu2) ||
                         vec4_signed_bad(mu3) || scalar_nonneg_bad(rad))) pois = true;
            float4 p0 = mu0*q0, p1 = mu1*q1, p2 = mu2*q2, p3 = mu3*q3;
            float mid = sub8_sum((p0.x+p0.y+p0.z+p0.w) + (p1.x+p1.y+p1.z+p1.w) +
                                 (p2.x+p2.y+p2.z+p2.w) + (p3.x+p3.y+p3.z+p3.w)) * scale;
            float abs_dot = sub8_sum((abs(p0.x)+abs(p0.y)+abs(p0.z)+abs(p0.w)) +
                                     (abs(p1.x)+abs(p1.y)+abs(p1.z)+abs(p1.w)) +
                                     (abs(p2.x)+abs(p2.y)+abs(p2.z)+abs(p2.w)) +
                                     (abs(p3.x)+abs(p3.y)+abs(p3.z)+abs(p3.w))) * scale;
            if (sl == 0u) {
                if (live) {
                    float width = (q_norm * rad) * scale;
                    float pad = pad_coeff * (1.0f + (abs_dot + width));
                    float ub = (mid + width) + pad;
                    float lo_min = (mid - width) - pad;
                    float lo_anc = lo_min;
                    bool mvalid = (((c + 1u) * 32u) <= length) || (length == N);
                    if (mean_anchor != 0u && mvalid) {
                        float mean_err = inv_255 * abs_dot + bf16_sub_floor * (q_l1 * scale);
                        lo_anc = max(lo_min, (mid - mean_err) - pad);
                    }
                    if (!f32_is_finite_bits(ub) || !f32_is_finite_bits(lo_anc)) {
                        pois = true; UB_out[ulong(q_h) * ulong(C) + ulong(c)] = NAN;
                    } else {
                        UB_out[ulong(q_h) * ulong(C) + ulong(c)] = ub;
                        if (lo_anc > best_anc) { best_anc = lo_anc; best_piv = c; }
                    }
                } else {
                    UB_out[ulong(q_h) * ulong(C) + ulong(c)] = -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    pois = simd_any(pois);
    #pragma unroll
    for (uint xr = 8u; xr <= 16u; xr <<= 1) {
        float oa = simd_shuffle_xor(best_anc, xr); uint op = simd_shuffle_xor(best_piv, xr);
        if (oa > best_anc) { best_anc = oa; best_piv = op; }
    }
    if (lane == 0u) {
        ulong outIdx = ulong(q_h) * ulong(S_SCR) + ulong(split_s);
        PartAnchor[outIdx] = pois ? NAN : best_anc;
        PartPivot[outIdx] = best_piv;
        PartPoison[outIdx] = pois ? 1u : 0u;
    }
}

kernel void v51_screen_g4_ball(
    device const float4* Q [[buffer(0)]], device const uint4* Mu [[buffer(1)]],
    device const float* Rad [[buffer(2)]], device float* UB [[buffer(3)]],
    device float* PAnc [[buffer(4)]], device uint32_t* PPiv [[buffer(5)]],
    device uint32_t* PPois [[buffer(6)]], constant uint32_t& Hkv [[buffer(7)]],
    constant uint32_t& N [[buffer(8)]], constant uint32_t& C [[buffer(9)]],
    constant uint32_t& len [[buffer(10)]], constant uint32_t& S_SCR [[buffer(11)]],
    constant float& sc [[buffer(12)]], constant uint32_t& ma [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint ltid [[thread_index_in_threadgroup]])
{
    threadgroup uint4 tg_mu[256]; threadgroup float tg_rad[16];
    v51_screen_ball_impl<4>(Q, Mu, Rad, UB, PAnc, PPiv, PPois, Hkv, N, C, len, S_SCR, sc, ma,
                            tgid, simd_id, lane, ltid, tg_mu, tg_rad);
}

kernel void v51_screen_g3_ball(
    device const float4* Q [[buffer(0)]], device const uint4* Mu [[buffer(1)]],
    device const float* Rad [[buffer(2)]], device float* UB [[buffer(3)]],
    device float* PAnc [[buffer(4)]], device uint32_t* PPiv [[buffer(5)]],
    device uint32_t* PPois [[buffer(6)]], constant uint32_t& Hkv [[buffer(7)]],
    constant uint32_t& N [[buffer(8)]], constant uint32_t& C [[buffer(9)]],
    constant uint32_t& len [[buffer(10)]], constant uint32_t& S_SCR [[buffer(11)]],
    constant float& sc [[buffer(12)]], constant uint32_t& ma [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint ltid [[thread_index_in_threadgroup]])
{
    threadgroup uint4 tg_mu[256]; threadgroup float tg_rad[16];
    v51_screen_ball_impl<3>(Q, Mu, Rad, UB, PAnc, PPiv, PPois, Hkv, N, C, len, S_SCR, sc, ma,
                            tgid, simd_id, lane, ltid, tg_mu, tg_rad);
}

// ---------------------------------------------------------------------------
// 2. WD-CSD v6 Compact + ExactPivot Kernel (MTLMathModeSafe, DAZ-immune guards!)
// ---------------------------------------------------------------------------
template <uint K_IS_INT8>
void v6_compact_exactpivot_impl(
    device const float4* Q, device const uint4* K_bf16_u4, device const uint4* K_i8_u4,
    device const float* K_scale, device const float* UB,
    device const float* PartAnchor, device const uint32_t* PartPivot,
    device const float* PartMid, device const uint32_t* PartMidPiv, device const uint32_t* PartPoison,
    device uint32_t* HeadBlks, device uint32_t* HeadCnt,
    device uint32_t* PivotOut, device uint32_t* PoisonOut, device float* AnchorOut,
    uint G, uint N, uint C, uint length, uint S_SCR, float scale, float margin, uint exact_pivot,
    uint tgid, uint simd_id, uint lane, uint ltid,
    threadgroup float* tg_anc_arr, threadgroup float* tg_sg_piv,
    threadgroup uint* tg_meta, threadgroup uint* tg_sg_tot, threadgroup uint* tg_sg_off)
{
    uint q_h = tgid;
    const float pad_coeff = 2.44140625e-4f;

    if (simd_id == 0u) {
        float ma = -INFINITY, mm = -INFINITY;
        uint mp = 0u, mmp = 0u;
        // Bit-level DAZ-immune checks on scale (> 0 normal) and margin (>= 0, rejects -2^-149!)
        bool pois = scalar_pos_bad(scale) || scalar_nonneg_bad(margin);
        for (uint s = lane; s < S_SCR; s += 32u) {
            ulong idx = ulong(q_h) * ulong(S_SCR) + ulong(s);
            float a = PartAnchor[idx];
            uint p = PartPivot[idx];
            uint ps = PartPoison[idx];
            if (ps != 0u || ((as_type<uint>(a) & 0x7FFFFFFFu) > 0x7F800000u)) pois = true;
            if (a > ma) { ma = a; mp = p; }
            if (exact_pivot != 0u) {
                float m = PartMid[idx];
                uint mpv = PartMidPiv[idx];
                if (((as_type<uint>(m) & 0x7FFFFFFFu) > 0x7F800000u)) pois = true;
                if (m > mm) { mm = m; mmp = mpv; }
            }
        }
        pois = simd_any(pois);
        #pragma unroll
        for (uint xr = 16u; xr >= 1u; xr >>= 1) {
            float oa = simd_shuffle_xor(ma, xr); uint op = simd_shuffle_xor(mp, xr);
            if (oa > ma) { ma = oa; mp = op; }
            float om = simd_shuffle_xor(mm, xr); uint omp = simd_shuffle_xor(mmp, xr);
            if (om > mm) { mm = om; mmp = omp; }
        }
        if (lane == 0u) {
            if (length > 0u && (!f32_is_finite_bits(ma) || (exact_pivot != 0u && !f32_is_finite_bits(mm)))) {
                pois = true;
            }
            tg_anc_arr[0] = ma;
            tg_meta[0] = mp; tg_meta[1] = mmp; tg_meta[2] = pois ? 1u : 0u; tg_meta[3] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (exact_pivot != 0u && tg_meta[2] == 0u && length > 0u) {
        uint kv_h = q_h / G, mpiv = tg_meta[1], liveN = min(N, length);
        uint sub_id = lane >> 3, sl = lane & 7u, sw_id = (simd_id << 2) + sub_id;
        uint qoff = q_h * 32u + (sl << 2);
        float4 q0 = Q[qoff+0u], q1 = Q[qoff+1u], q2 = Q[qoff+2u], q3 = Q[qoff+3u];
        float ks = (K_IS_INT8 != 0u) ? K_scale[ulong(kv_h) * ulong(C) + ulong(mpiv)] : 1.0f;
        bool pbad = (K_IS_INT8 != 0u) && scalar_pos_bad(ks);

        float best_tok = -INFINITY;
        ulong kvBaseTok = ulong(kv_h) * ulong(N);
        #pragma unroll
        for (uint rep = 0u; rep < 2u; ++rep) {
            uint tok = (mpiv << 5) + sw_id + (rep << 4);
            if (tok < liveN) {
                ulong gt = kvBaseTok + ulong(tok);
                float4 k0, k1, k2, k3;
                if (K_IS_INT8 == 0u) {
                    uint4 r01 = K_bf16_u4[gt * 16ul + ulong(sl << 1) + 0ul];
                    uint4 r23 = K_bf16_u4[gt * 16ul + ulong(sl << 1) + 1ul];
                    k0 = unpack_bf16x4(r01.xy); k1 = unpack_bf16x4(r01.zw);
                    k2 = unpack_bf16x4(r23.xy); k3 = unpack_bf16x4(r23.zw);
                    if (vec4_signed_bad(k0) || vec4_signed_bad(k1) || vec4_signed_bad(k2) || vec4_signed_bad(k3)) pbad = true;
                } else {
                    uint4 ri = K_i8_u4[gt * 8ul + ulong(sl)];
                    k0 = float4(as_type<char4>(ri.x)) * ks; k1 = float4(as_type<char4>(ri.y)) * ks;
                    k2 = float4(as_type<char4>(ri.z)) * ks; k3 = float4(as_type<char4>(ri.w)) * ks;
                }
                float4 d0 = k0 * q0, d1 = k1 * q1, d2 = k2 * q2, d3 = k3 * q3;
                float ds = sub8_sum((d0.x+d0.y+d0.z+d0.w) + (d1.x+d1.y+d1.z+d1.w) +
                                    (d2.x+d2.y+d2.z+d2.w) + (d3.x+d3.y+d3.z+d3.w)) * scale;
                float ad = sub8_sum((abs(d0.x)+abs(d0.y)+abs(d0.z)+abs(d0.w)) +
                                    (abs(d1.x)+abs(d1.y)+abs(d1.z)+abs(d1.w)) +
                                    (abs(d2.x)+abs(d2.y)+abs(d2.z)+abs(d2.w)) +
                                    (abs(d3.x)+abs(d3.y)+abs(d3.z)+abs(d3.w))) * scale;
                float cand = ds - pad_coeff * (1.0f + ad);
                if (sl == 0u) {
                    if (!f32_is_finite_bits(cand)) pbad = true;
                    else if (cand > best_tok) best_tok = cand;
                }
            }
        }
        pbad = simd_any(pbad);
        #pragma unroll
        for (uint xr = 8u; xr <= 16u; xr <<= 1) best_tok = max(best_tok, simd_shuffle_xor(best_tok, xr));
        if (lane == 0u) tg_sg_piv[simd_id] = pbad ? NAN : best_tok;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ltid == 0u) {
            float pb = -INFINITY; bool any_bad = false;
            for (uint s = 0u; s < 4u; ++s) {
                float v = tg_sg_piv[s];
                if (((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u)) any_bad = true;
                else if (v > pb) pb = v;
            }
            if (any_bad || !f32_is_finite_bits(pb)) {
                tg_meta[2] = 1u;
            } else if (pb > tg_anc_arr[0]) {
                tg_anc_arr[0] = pb; tg_meta[0] = mpiv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tg_meta[2] != 0u) {
        if (ltid == 0u) { PivotOut[q_h] = tg_meta[0]; PoisonOut[q_h] = 1u; AnchorOut[q_h] = NAN; HeadCnt[q_h] = 0xFFFFFFFFu; }
        return;
    }
    if (length == 0u) {
        if (ltid == 0u) { PivotOut[q_h] = 0u; PoisonOut[q_h] = 0u; AnchorOut[q_h] = -INFINITY; HeadCnt[q_h] = 0u; }
        return;
    }

    float tau = tg_anc_arr[0] - margin;
    if (!f32_is_finite_bits(tau)) {
        if (ltid == 0u) { PivotOut[q_h] = tg_meta[0]; PoisonOut[q_h] = 1u; AnchorOut[q_h] = NAN; HeadCnt[q_h] = 0xFFFFFFFFu; }
        return;
    }

    ulong rowBase = ulong(q_h) * ulong(C);
    bool row_ub_bad = false;
    for (uint base = 0u; base < C; base += 128u) {
        uint c = base + ltid;
        bool live = (c < C) && (c * 32u < length);
        float u = live ? UB[rowBase + ulong(c)] : -INFINITY;
        if (live && !f32_is_finite_bits(u)) row_ub_bad = true;
        bool keep = live && f32_is_finite_bits(u) && (u >= tau);
        uint k = keep ? 1u : 0u;
        uint loc = simd_prefix_exclusive_sum(k);
        if (lane == 31u) tg_sg_tot[simd_id] = loc + k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ltid == 0u) {
            uint sum = 0u;
            for (uint s = 0u; s < 4u; ++s) { tg_sg_off[s] = sum; sum += tg_sg_tot[s]; }
            tg_sg_tot[0] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (keep) HeadBlks[rowBase + ulong(tg_meta[3] + tg_sg_off[simd_id] + loc)] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ltid == 0u) tg_meta[3] += tg_sg_tot[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    row_ub_bad = simd_any(row_ub_bad);
    if (lane == 0u) tg_sg_tot[simd_id] = row_ub_bad ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ltid == 0u) {
        uint any_ub_bad = tg_sg_tot[0] | tg_sg_tot[1] | tg_sg_tot[2] | tg_sg_tot[3];
        // A nonempty query must keep >= 1 cluster; 0 kept clusters indicates numerical corruption -> NaN!
        if (any_ub_bad != 0u || tg_meta[3] == 0u) {
            PivotOut[q_h] = tg_meta[0]; PoisonOut[q_h] = 1u; AnchorOut[q_h] = NAN; HeadCnt[q_h] = 0xFFFFFFFFu;
        } else {
            PivotOut[q_h] = tg_meta[0]; PoisonOut[q_h] = 0u; AnchorOut[q_h] = tg_anc_arr[0]; HeadCnt[q_h] = tg_meta[3];
        }
    }
}
#pragma clang fp contract(on)

kernel void v6_compact_bf16(
    device const float4* Q [[buffer(0)]], device const uint4* Kbf [[buffer(1)]],
    device const uint4* Ki8 [[buffer(2)]], device const float* KS [[buffer(3)]],
    device const float* UB [[buffer(4)]], device const float* PAnc [[buffer(5)]],
    device const uint32_t* PPiv [[buffer(6)]], device const float* PMid [[buffer(7)]],
    device const uint32_t* PMPiv [[buffer(8)]], device const uint32_t* PPois [[buffer(9)]],
    device uint32_t* HBlk [[buffer(10)]], device uint32_t* HCnt [[buffer(11)]],
    device uint32_t* PivO [[buffer(12)]], device uint32_t* PoisO [[buffer(13)]],
    device float* AncO [[buffer(14)]], constant uint32_t& G [[buffer(15)]],
    constant uint32_t& N [[buffer(16)]], constant uint32_t& C [[buffer(17)]],
    constant uint32_t& len [[buffer(18)]], constant uint32_t& S_SCR [[buffer(19)]],
    constant float& sc [[buffer(20)]], constant float& mgn [[buffer(21)]],
    constant uint32_t& ep [[buffer(22)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint ltid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_anc_arr[1], tg_sg_piv[4];
    threadgroup uint tg_meta[4], tg_sg_tot[4], tg_sg_off[4];
    v6_compact_exactpivot_impl<0>(Q, Kbf, Ki8, KS, UB, PAnc, PPiv, PMid, PMPiv, PPois,
                                  HBlk, HCnt, PivO, PoisO, AncO, G, N, C, len, S_SCR, sc, mgn, ep,
                                  tgid, simd_id, lane, ltid, tg_anc_arr, tg_sg_piv, tg_meta, tg_sg_tot, tg_sg_off);
}

kernel void v6_compact_int8(
    device const float4* Q [[buffer(0)]], device const uint4* Kbf [[buffer(1)]],
    device const uint4* Ki8 [[buffer(2)]], device const float* KS [[buffer(3)]],
    device const float* UB [[buffer(4)]], device const float* PAnc [[buffer(5)]],
    device const uint32_t* PPiv [[buffer(6)]], device const float* PMid [[buffer(7)]],
    device const uint32_t* PMPiv [[buffer(8)]], device const uint32_t* PPois [[buffer(9)]],
    device uint32_t* HBlk [[buffer(10)]], device uint32_t* HCnt [[buffer(11)]],
    device uint32_t* PivO [[buffer(12)]], device uint32_t* PoisO [[buffer(13)]],
    device float* AncO [[buffer(14)]], constant uint32_t& G [[buffer(15)]],
    constant uint32_t& N [[buffer(16)]], constant uint32_t& C [[buffer(17)]],
    constant uint32_t& len [[buffer(18)]], constant uint32_t& S_SCR [[buffer(19)]],
    constant float& sc [[buffer(20)]], constant float& mgn [[buffer(21)]],
    constant uint32_t& ep [[buffer(22)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint ltid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_anc_arr[1], tg_sg_piv[4];
    threadgroup uint tg_meta[4], tg_sg_tot[4], tg_sg_off[4];
    v6_compact_exactpivot_impl<1>(Q, Kbf, Ki8, KS, UB, PAnc, PPiv, PMid, PMPiv, PPois,
                                  HBlk, HCnt, PivO, PoisO, AncO, G, N, C, len, S_SCR, sc, mgn, ep,
                                  tgid, simd_id, lane, ltid, tg_anc_arr, tg_sg_piv, tg_meta, tg_sg_tot, tg_sg_off);
}

// ---------------------------------------------------------------------------
// 3. WD-CSD v6 X-Major Split-K Gather Kernel (-INFINITY safe, guards ALL retained scales!)
// ---------------------------------------------------------------------------
template <uint MODE, uint ORIG_FROM_BM>
void v6_gather_xmajor_impl(
    device const float4* Q,
    device const uint4* K_bf16_u4, device const uint4* V_bf16_u4,
    device const uint2* K_i8_u2,   device const float* K_scale,
    device const uint2* V_i4_u2,   device const float* V_scale, device const float* V_zero,
    device const uint2* BMinMax,   device const float* BScale,
    device const uint2* Mu_bf16,
    device const uint32_t* PivotIdx, device const uint32_t* HeadBlks, device const uint32_t* HeadCnt,
    device float4* partO, device float2* partML,
    uint Hq, uint G, uint N, uint C, uint length, uint maxSplits, uint chunk_c, float scale_log2e,
    uint2 tgid, uint simd_id, uint lane,
    threadgroup float* tg_o, threadgroup float* tg_m, threadgroup float* tg_l)
{
    uint q_h = tgid.x, split_id = tgid.y;
    if (q_h >= Hq || split_id >= maxSplits) return;
    uint cnt = HeadCnt[q_h];
    if (cnt == 0u || cnt == 0xFFFFFFFFu) return;
    uint nSplits = min(maxSplits, max(1u, (cnt + chunk_c - 1u) / chunk_c));
    if (split_id >= nSplits) return;

    uint kv_h = q_h / G, sub_id = lane >> 3, sl = lane & 7u;
    uint sw_id = (simd_id << 2) + sub_id;
    uint lo_v4 = sl << 1, hi_v4 = 16u + (sl << 1);
    float4 q_l0 = Q[q_h * 32u + lo_v4 + 0u], q_l1 = Q[q_h * 32u + lo_v4 + 1u];
    float4 q_h0 = Q[q_h * 32u + hi_v4 + 0u], q_h1 = Q[q_h * 32u + hi_v4 + 1u];

    bool gpois = false;
    uint piv = PivotIdx[q_h];
    ulong pivBase = (ulong(kv_h) * ulong(C) + ulong(piv)) * 32ul;
    float4 mp_l0, mp_l1, mp_h0, mp_h1;
    if (ORIG_FROM_BM != 0u) {
        float pbs = BScale[ulong(kv_h) * ulong(C) + ulong(piv)];
        if (scalar_pos_bad(pbs)) gpois = true;
        float4 mn, mx;
        unpack_bminmax4(BMinMax[pivBase + ulong(lo_v4 + 0u)], mn, mx); mp_l0 = (0.5f * (mn + mx)) * pbs;
        unpack_bminmax4(BMinMax[pivBase + ulong(lo_v4 + 1u)], mn, mx); mp_l1 = (0.5f * (mn + mx)) * pbs;
        unpack_bminmax4(BMinMax[pivBase + ulong(hi_v4 + 0u)], mn, mx); mp_h0 = (0.5f * (mn + mx)) * pbs;
        unpack_bminmax4(BMinMax[pivBase + ulong(hi_v4 + 1u)], mn, mx); mp_h1 = (0.5f * (mn + mx)) * pbs;
    } else {
        mp_l0 = unpack_bf16x4(Mu_bf16[pivBase + ulong(lo_v4 + 0u)]);
        mp_l1 = unpack_bf16x4(Mu_bf16[pivBase + ulong(lo_v4 + 1u)]);
        mp_h0 = unpack_bf16x4(Mu_bf16[pivBase + ulong(hi_v4 + 0u)]);
        mp_h1 = unpack_bf16x4(Mu_bf16[pivBase + ulong(hi_v4 + 1u)]);
    }
    float4 nmp_l0 = -mp_l0, nmp_l1 = -mp_l1, nmp_h0 = -mp_h0, nmp_h1 = -mp_h1;

    float4 o_l0 = float4(0.0f), o_l1 = float4(0.0f), o_h0 = float4(0.0f), o_h1 = float4(0.0f);
    float z_acc = 0.0f, m_val = -INFINITY, l_val = 0.0f;

    uint blksPerSplit = (cnt + nSplits - 1u) / nSplits;
    uint blkStart = split_id * blksPerSplit, blkEnd = min(blkStart + blksPerSplit, cnt);
    uint liveN = min(N, length);
    ulong kvBaseTok = ulong(kv_h) * ulong(N), kvBaseBlk = ulong(kv_h) * ulong(C), actBase = ulong(q_h) * ulong(C);

    for (uint bi = blkStart; bi < blkEnd; ++bi) {
        uint blk = HeadBlks[actBase + ulong(bi)];
        float ks = (MODE > 0u) ? K_scale[kvBaseBlk + ulong(blk)] : 1.0f;
        float vs = (MODE > 0u) ? V_scale[kvBaseBlk + ulong(blk)] : 1.0f;
        float vz = (MODE == 3u) ? V_zero[kvBaseBlk + ulong(blk)] : 0.0f;
        if (MODE == 3u && (scalar_pos_bad(ks) || scalar_pos_bad(vs) || scalar_signed_bad(vz))) {
            gpois = true;
        }

        uint t0 = (blk << 5) + sw_id, t1 = t0 + 16u;
        if (t0 >= liveN) continue;
        bool has1 = (t1 < liveN);
        ulong gt0 = kvBaseTok + ulong(t0), gt1 = kvBaseTok + ulong(t1);

        float s0 = 0.0f, s1 = -INFINITY;
        if (MODE == 0u) {
            uint4 kl0 = K_bf16_u4[gt0 * 16ul + ulong(sl)], kh0 = K_bf16_u4[gt0 * 16ul + 8ul + ulong(sl)];
            s0 = sub8_sum(dot(unpack_bf16x4(kl0.xy) + nmp_l0, q_l0) + dot(unpack_bf16x4(kl0.zw) + nmp_l1, q_l1) +
                          dot(unpack_bf16x4(kh0.xy) + nmp_h0, q_h0) + dot(unpack_bf16x4(kh0.zw) + nmp_h1, q_h1)) * scale_log2e;
            if (has1) {
                uint4 kl1 = K_bf16_u4[gt1 * 16ul + ulong(sl)], kh1 = K_bf16_u4[gt1 * 16ul + 8ul + ulong(sl)];
                s1 = sub8_sum(dot(unpack_bf16x4(kl1.xy) + nmp_l0, q_l0) + dot(unpack_bf16x4(kl1.zw) + nmp_l1, q_l1) +
                              dot(unpack_bf16x4(kh1.xy) + nmp_h0, q_h0) + dot(unpack_bf16x4(kh1.zw) + nmp_h1, q_h1)) * scale_log2e;
            }
        } else {
            uint2 kl0 = K_i8_u2[gt0 * 16ul + ulong(sl)], kh0 = K_i8_u2[gt0 * 16ul + 8ul + ulong(sl)];
            s0 = sub8_sum(dot(fma(float4(as_type<char4>(kl0.x)), ks, nmp_l0), q_l0) +
                          dot(fma(float4(as_type<char4>(kl0.y)), ks, nmp_l1), q_l1) +
                          dot(fma(float4(as_type<char4>(kh0.x)), ks, nmp_h0), q_h0) +
                          dot(fma(float4(as_type<char4>(kh0.y)), ks, nmp_h1), q_h1)) * scale_log2e;
            if (has1) {
                uint2 kl1 = K_i8_u2[gt1 * 16ul + ulong(sl)], kh1 = K_i8_u2[gt1 * 16ul + 8ul + ulong(sl)];
                s1 = sub8_sum(dot(fma(float4(as_type<char4>(kl1.x)), ks, nmp_l0), q_l0) +
                              dot(fma(float4(as_type<char4>(kl1.y)), ks, nmp_l1), q_l1) +
                              dot(fma(float4(as_type<char4>(kh1.x)), ks, nmp_h0), q_h0) +
                              dot(fma(float4(as_type<char4>(kh1.y)), ks, nmp_h1), q_h1)) * scale_log2e;
            }
        }
        if (!f32_is_finite_bits(s0) || (has1 && !f32_is_finite_bits(s1))) gpois = true;

        float m_new = has1 ? max(m_val, max(s0, s1)) : max(m_val, s0);
        float alpha = (l_val > 0.0f) ? fast::exp2(m_val - m_new) : 0.0f;
        float w0 = fast::exp2(s0 - m_new), w1 = has1 ? fast::exp2(s1 - m_new) : 0.0f;
        l_val = fma(l_val, alpha, w0 + w1); m_val = m_new;

        if (MODE == 0u) {
            uint4 vl0 = V_bf16_u4[gt0 * 16ul + ulong(sl)], vh0 = V_bf16_u4[gt0 * 16ul + 8ul + ulong(sl)];
            if (has1) {
                uint4 vl1 = V_bf16_u4[gt1 * 16ul + ulong(sl)], vh1 = V_bf16_u4[gt1 * 16ul + 8ul + ulong(sl)];
                o_l0 = fma(o_l0, alpha, fma(unpack_bf16x4(vl0.xy), w0, unpack_bf16x4(vl1.xy) * w1));
                o_l1 = fma(o_l1, alpha, fma(unpack_bf16x4(vl0.zw), w0, unpack_bf16x4(vl1.zw) * w1));
                o_h0 = fma(o_h0, alpha, fma(unpack_bf16x4(vh0.xy), w0, unpack_bf16x4(vh1.xy) * w1));
                o_h1 = fma(o_h1, alpha, fma(unpack_bf16x4(vh0.zw), w0, unpack_bf16x4(vh1.zw) * w1));
            } else {
                o_l0 = fma(o_l0, alpha, unpack_bf16x4(vl0.xy) * w0);
                o_l1 = fma(o_l1, alpha, unpack_bf16x4(vl0.zw) * w0);
                o_h0 = fma(o_h0, alpha, unpack_bf16x4(vh0.xy) * w0);
                o_h1 = fma(o_h1, alpha, unpack_bf16x4(vh0.zw) * w0);
            }
        } else {
            float w0v = w0 * vs, w1v = w1 * vs;
            z_acc = fma(z_acc, alpha, (w0 + w1) * vz);
            uint2 vp0 = V_i4_u2[gt0 * 8ul + ulong(sl)];
            if (has1) {
                uint2 vp1 = V_i4_u2[gt1 * 8ul + ulong(sl)];
                o_l0 = fma(o_l0, alpha, fma(float4(as_type<uchar4>(vp0.x & 0x0F0F0F0Fu)), w0v,
                                            float4(as_type<uchar4>(vp1.x & 0x0F0F0F0Fu)) * w1v));
                o_l1 = fma(o_l1, alpha, fma(float4(as_type<uchar4>(vp0.y & 0x0F0F0F0Fu)), w0v,
                                            float4(as_type<uchar4>(vp1.y & 0x0F0F0F0Fu)) * w1v));
                o_h0 = fma(o_h0, alpha, fma(float4(as_type<uchar4>((vp0.x >> 4) & 0x0F0F0F0Fu)), w0v,
                                            float4(as_type<uchar4>((vp1.x >> 4) & 0x0F0F0F0Fu)) * w1v));
                o_h1 = fma(o_h1, alpha, fma(float4(as_type<uchar4>((vp0.y >> 4) & 0x0F0F0F0Fu)), w0v,
                                            float4(as_type<uchar4>((vp1.y >> 4) & 0x0F0F0F0Fu)) * w1v));
            } else {
                o_l0 = fma(o_l0, alpha, float4(as_type<uchar4>(vp0.x & 0x0F0F0F0Fu)) * w0v);
                o_l1 = fma(o_l1, alpha, float4(as_type<uchar4>(vp0.y & 0x0F0F0F0Fu)) * w0v);
                o_h0 = fma(o_h0, alpha, float4(as_type<uchar4>((vp0.x >> 4) & 0x0F0F0F0Fu)) * w0v);
                o_h1 = fma(o_h1, alpha, float4(as_type<uchar4>((vp0.y >> 4) & 0x0F0F0F0Fu)) * w0v);
            }
        }
    }

    if (MODE == 3u) { o_l0 += float4(z_acc); o_l1 += float4(z_acc); o_h0 += float4(z_acc); o_h1 += float4(z_acc); }

    #pragma unroll
    for (uint xr = 8u; xr <= 16u; xr <<= 1) {
        float m_ot = simd_shuffle_xor(m_val, xr), l_ot = simd_shuffle_xor(l_val, xr);
        float m_all = max(m_val, m_ot);
        float w_me = (l_val > 0.0f) ? fast::exp2(m_val - m_all) : 0.0f;
        float w_ot = (l_ot > 0.0f) ? fast::exp2(m_ot - m_all) : 0.0f;
        l_val = l_val * w_me + l_ot * w_ot; m_val = m_all;
        o_l0 = fma(o_l0, w_me, simd_shuffle_xor(o_l0, xr) * w_ot);
        o_l1 = fma(o_l1, w_me, simd_shuffle_xor(o_l1, xr) * w_ot);
        o_h0 = fma(o_h0, w_me, simd_shuffle_xor(o_h0, xr) * w_ot);
        o_h1 = fma(o_h1, w_me, simd_shuffle_xor(o_h1, xr) * w_ot);
    }

    gpois = simd_any(gpois);
    if (sub_id == 0u) {
        ushort lb = ushort((simd_id << 7) + (sl << 3)), hb = ushort((simd_id << 7) + 64u + (sl << 3));
        tg_o[map_ushort_23_31_sub(lb+ushort(0))] = o_l0.x; tg_o[map_ushort_23_31_sub(lb+ushort(1))] = o_l0.y;
        tg_o[map_ushort_23_31_sub(lb+ushort(2))] = o_l0.z; tg_o[map_ushort_23_31_sub(lb+ushort(3))] = o_l0.w;
        tg_o[map_ushort_23_31_sub(lb+ushort(4))] = o_l1.x; tg_o[map_ushort_23_31_sub(lb+ushort(5))] = o_l1.y;
        tg_o[map_ushort_23_31_sub(lb+ushort(6))] = o_l1.z; tg_o[map_ushort_23_31_sub(lb+ushort(7))] = o_l1.w;
        tg_o[map_ushort_23_31_sub(hb+ushort(0))] = o_h0.x; tg_o[map_ushort_23_31_sub(hb+ushort(1))] = o_h0.y;
        tg_o[map_ushort_23_31_sub(hb+ushort(2))] = o_h0.z; tg_o[map_ushort_23_31_sub(hb+ushort(3))] = o_h0.w;
        tg_o[map_ushort_23_31_sub(hb+ushort(4))] = o_h1.x; tg_o[map_ushort_23_31_sub(hb+ushort(5))] = o_h1.y;
        tg_o[map_ushort_23_31_sub(hb+ushort(6))] = o_h1.z; tg_o[map_ushort_23_31_sub(hb+ushort(7))] = o_h1.w;
        if (sl == 0u) { tg_m[simd_id] = gpois ? NAN : m_val; tg_l[simd_id] = gpois ? 1.0f : l_val; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        // -INFINITY seed (never -1e30f!) + NaN poison propagation!
        float m_tg = -INFINITY; bool any_p = false;
        #pragma unroll
        for (uint sg = 0; sg < 4u; ++sg) {
            if (tg_l[sg] > 0.0f) {
                if (!f32_is_finite_bits(tg_m[sg])) any_p = true;
                else m_tg = max(m_tg, tg_m[sg]);
            }
        }
        float l_tg = 0.0f; float4 o_tg = float4(0.0f); ushort cb = ushort(lane << 2);
        if (!any_p && f32_is_finite_bits(m_tg)) {
            #pragma unroll
            for (uint sg = 0; sg < 4u; ++sg) {
                float ls = tg_l[sg];
                if (ls > 0.0f) {
                    float w = fast::exp2(tg_m[sg] - m_tg); l_tg += ls * w;
                    ushort idx = ushort((sg << 7) + cb);
                    float4 ovs = float4(tg_o[map_ushort_23_31_sub(idx+ushort(0))],
                                        tg_o[map_ushort_23_31_sub(idx+ushort(1))],
                                        tg_o[map_ushort_23_31_sub(idx+ushort(2))],
                                        tg_o[map_ushort_23_31_sub(idx+ushort(3))]);
                    o_tg = fma(ovs, w, o_tg);
                }
            }
        }
        ulong outIdx = ulong(q_h) * ulong(maxSplits) + ulong(split_id);
        partO[outIdx * 32ul + ulong(lane)] = any_p ? float4(NAN) : o_tg;
        if (lane == 0u) partML[outIdx] = any_p ? float2(NAN, 1.0f) : float2(m_tg, l_tg);
    }
}

#define DEF_GATH(NAME, MVAL, OBM) \
kernel void NAME( \
    device const float4* Q [[buffer(0)]], device const uint4* Kbf [[buffer(1)]], \
    device const uint4* Vbf [[buffer(2)]], device const uint2* Ki8 [[buffer(3)]], \
    device const float* KS [[buffer(4)]], device const uint2* Vi4 [[buffer(5)]], \
    device const float* VS [[buffer(6)]], device const float* VZ [[buffer(7)]], \
    device const uint2* BM [[buffer(8)]], device const float* BS [[buffer(9)]], \
    device const uint2* Mu [[buffer(10)]], device const uint32_t* Piv [[buffer(11)]], \
    device const uint32_t* HBlk [[buffer(12)]], device const uint32_t* HCnt [[buffer(13)]], \
    device float4* partO [[buffer(14)]], device float2* partML [[buffer(15)]], \
    constant uint32_t& Hq [[buffer(16)]], constant uint32_t& G [[buffer(17)]], \
    constant uint32_t& N [[buffer(18)]], constant uint32_t& C [[buffer(19)]], \
    constant uint32_t& len [[buffer(20)]], constant uint32_t& maxS [[buffer(21)]], \
    constant uint32_t& chkC [[buffer(22)]], constant float& sc [[buffer(23)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_o[512], tg_m[4], tg_l[4]; \
    v6_gather_xmajor_impl<MVAL, OBM>(Q, Kbf, Vbf, Ki8, KS, Vi4, VS, VZ, BM, BS, Mu, Piv, HBlk, HCnt, \
                                     partO, partML, Hq, G, N, C, len, maxS, chkC, sc, \
                                     tgid, simd_id, lane, tg_o, tg_m, tg_l); \
}

DEF_GATH(v6_gather_bf16,         0, 1)
DEF_GATH(v6_gather_int8k_int4v,  3, 1)
DEF_GATH(v51_gather_bf16,        0, 0)
DEF_GATH(v51_gather_int8k_int4v, 3, 0)

// 4. Dynamic-Split Stage-2 Reduce (-INFINITY safe, propagates gather NaN poison!)
kernel void v6_stage2_reduce(
    device const float4* partO [[buffer(0)]], device const float2* partML [[buffer(1)]],
    device const uint32_t* HeadCnt [[buffer(2)]], device float4* finalO [[buffer(3)]],
    constant uint32_t& maxSplits [[buffer(4)]], constant uint32_t& chunk_c [[buffer(5)]],
    constant uint32_t& forceStaticSplits [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 tg_o[128]; threadgroup float tg_m[4], tg_l[4];
    uint q_h = tgid, nSplits = forceStaticSplits;
    if (forceStaticSplits == 0u) {
        uint cnt = HeadCnt[q_h];
        if (cnt == 0xFFFFFFFFu) { if (simd_id == 0u) finalO[q_h * 32u + lane] = float4(NAN); return; }
        if (cnt == 0u)          { if (simd_id == 0u) finalO[q_h * 32u + lane] = float4(0.0f); return; }
        nSplits = min(maxSplits, max(1u, (cnt + chunk_c - 1u) / chunk_c));
    }
    float m_loc = -INFINITY; bool p_loc = false;
    for (uint s = simd_id; s < nSplits; s += 4u) {
        float2 ml = partML[ulong(q_h) * ulong(maxSplits) + ulong(s)];
        if (ml.y > 0.0f) {
            if (!f32_is_finite_bits(ml.x)) p_loc = true;
            else m_loc = max(m_loc, ml.x);
        }
    }
    float l_loc = 0.0f; float4 o_loc = float4(0.0f);
    if (!p_loc && f32_is_finite_bits(m_loc)) {
        for (uint s = simd_id; s < nSplits; s += 4u) {
            ulong idx = ulong(q_h) * ulong(maxSplits) + ulong(s);
            float2 ml = partML[idx];
            if (ml.y > 0.0f) {
                float w = fast::exp2(ml.x - m_loc); l_loc += ml.y * w;
                o_loc = fma(partO[idx * 32ul + ulong(lane)], w, o_loc);
            }
        }
    }
    tg_o[simd_id * 32u + lane] = p_loc ? float4(NAN) : o_loc;
    if (lane == 0u) { tg_m[simd_id] = p_loc ? NAN : m_loc; tg_l[simd_id] = p_loc ? 1.0f : l_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float m_all = -INFINITY; bool p_all = false;
        #pragma unroll
        for (uint sg = 0; sg < 4u; ++sg) {
            if (tg_l[sg] > 0.0f) {
                if (!f32_is_finite_bits(tg_m[sg])) p_all = true;
                else m_all = max(m_all, tg_m[sg]);
            }
        }
        if (p_all) { finalO[q_h * 32u + lane] = float4(NAN); return; }
        float l_all = 0.0f; float4 o_all = float4(0.0f);
        if (f32_is_finite_bits(m_all)) {
            #pragma unroll
            for (uint sg = 0; sg < 4u; ++sg) {
                if (tg_l[sg] > 0.0f) {
                    float w = fast::exp2(tg_m[sg] - m_all); l_all += tg_l[sg] * w;
                    o_all = fma(tg_o[sg * 32u + lane], w, o_all);
                }
            }
        }
        finalO[q_h * 32u + lane] = (l_all > 0.0f) ? (o_all / l_all) : float4(NAN);
    }
}

kernel void p6_warmup_fma(device float* out [[buffer(0)]], constant uint32_t& iters [[buffer(1)]],
                          uint tid [[thread_position_in_grid]]) {
    float a = 1.0000001f + float(tid & 31u) * 1e-7f, b = 0.9999999f;
    float c0 = 0.1f, c1 = 0.2f, c2 = 0.3f, c3 = 0.4f;
    for (uint i = 0; i < iters; ++i) {
        c0 = fma(c0, a, b); c1 = fma(c1, a, b); c2 = fma(c2, a, b); c3 = fma(c3, a, b);
    }
    if (tid < 256u) out[tid] = c0 + c1 + c2 + c3;
}
)";

// -------------------- Exact Math, Exact FP64 Scale Ceiling, and Parallel HMAC-SHA256 --------------------

static inline uint64_t splitmix64_next(uint64_t &state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double rand_u01(uint64_t &state) {
    return ((double)(splitmix64_next(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static inline double rand_normal(uint64_t &state) {
    return std::sqrt(-2.0 * std::log(rand_u01(state))) * std::cos(6.28318530717958647692 * rand_u01(state));
}
static inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u;
        return (uint16_t)(u >> 16);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}
static inline float round_to_bf16_f32(float x) { return bf16_to_f32(f32_to_bf16(x)); }
static inline float ceil_f32(double x) {
    float f = (float)x;
    if ((double)f < x) f = std::nextafterf(f, std::numeric_limits<float>::infinity());
    return f;
}
// EXACT FP64 scale ceiling: 127.0 * (double)s is exact (7 + 24 = 31 <= 53 bits), closing 0x3c010204!
// Clamps >= 2^-120 so Apple7 DAZ never flushes BScale to zero.
static inline float fp32_scale_ceil_127_exact(double amax) {
    double floor_s = std::ldexp(1.0, -120);
    float s = (float)std::max(amax / 127.0, floor_s);
    for (int step = 0; step < 8; ++step) {
        if (127.0 * (double)s >= amax) break;
        s = std::nextafterf(s, std::numeric_limits<float>::infinity());
    }
    return s;
}
static inline void pack_v_i4_split_half_k54(const uint8_t q4[128], uint8_t *dst) {
    for (uint32_t j = 0; j < 64u; ++j)
        dst[j] = (uint8_t)((q4[j] & 15u) | ((q4[j + 64u] & 15u) << 4));
}

static std::array<uint8_t, 32> g_hmac_secret = []() {
    std::array<uint8_t, 32> k{};
    arc4random_buf(k.data(), k.size());
    return k;
}();

struct V6IndexMac {
    std::array<uint8_t, 32> digest{};
    bool operator==(const V6IndexMac &o) const {
        uint8_t diff = 0;
        for (size_t i = 0; i < 32; ++i) diff |= (digest[i] ^ o.digest[i]);
        return diff == 0;
    }
};

// -------------------- AppleSMC Tick-#2 Steady-State Power --------------------

struct SmcPowerReading { double phpc_w = 0.0, pmvr_w = 0.0, soc_compute_w = 0.0; int valid = 0, fallback = 0; };
struct SmcTickTracker { uint32_t last_raw = 0u; int ticks_seen = 0; SmcPowerReading reading; };
static SmcTickTracker smc_tracker_start(m1max_sense_ctx_t *sense) {
    SmcTickTracker tr;
#if HAVE_M1MAX_SENSE
    float v = 0.0f; (void)m1max_smc_read_f32(sense, "PHPC", &v, &tr.last_raw);
#else
    (void)sense;
#endif
    return tr;
}
static bool smc_tracker_poll(m1max_sense_ctx_t *sense, SmcTickTracker &tr) {
#if HAVE_M1MAX_SENSE
    float phpc = 0.0f; uint32_t raw = 0u;
    if (m1max_smc_read_f32(sense, "PHPC", &phpc, &raw) == 0 && std::isfinite(phpc) && phpc > 0.0f) {
        if (raw != tr.last_raw) {
            tr.last_raw = raw; tr.ticks_seen++;
            if (tr.ticks_seen >= 2) {
                float pmvr = 0.0f;
                if (m1max_smc_read_f32(sense, "PMVR", &pmvr, nullptr) != 0 || !std::isfinite(pmvr)) pmvr = 0.0f;
                tr.reading = {(double)phpc, (double)pmvr, (double)phpc + (double)pmvr, 1, 0};
                return true;
            }
        }
    }
    return false;
#else
    (void)sense; (void)tr; return true;
#endif
}
static SmcPowerReading smc_read_fallback(m1max_sense_ctx_t *sense) {
    SmcPowerReading r;
#if HAVE_M1MAX_SENSE
    float phpc = 0.0f, pmvr = 0.0f;
    if (m1max_smc_read_f32(sense, "PHPC", &phpc, nullptr) == 0 && std::isfinite(phpc) && phpc > 0.0f) {
        if (m1max_smc_read_f32(sense, "PMVR", &pmvr, nullptr) != 0 || !std::isfinite(pmvr)) pmvr = 0.0f;
        r = {(double)phpc, (double)pmvr, (double)phpc + (double)pmvr, 1, 1};
    }
#else
    (void)sense;
#endif
    return r;
}

// -------------------- Sound 3-Term certify_output_bound (Apple7 MSL Spec + FTZ 2^-126) --------------------

struct OutputCertBounds {
    double stored_kept_bound_sm86 = 0.0, total_bound_sm86 = 0.0;
    double stored_kept_bound_ftz = 0.0,  total_bound_ftz = 0.0;
};

static OutputCertBounds certify_output_bound_v6(
    uint32_t D, uint32_t Bc, uint32_t N_live, uint32_t C, uint32_t max_splits, uint32_t chunk_c,
    float scale_f32, double margin,
    double q_norm2, double q_norm1,
    double delta_k2_max, double delta_kinf_max, double delta_v_max,
    double k_span2_global, double k_span_inf_global,
    double v_ref_inf, double v_stored_inf)
{
    OutputCertBounds b;
    if (N_live == 0u) return b;
    // Sound FP32 unnormalized online-softmax overflow guard (closes V=2^127 -> +Inf counterexample!)
    if (!std::isfinite(v_stored_inf) || !std::isfinite(v_ref_inf) ||
        2.0 * (double)N_live * v_stored_inf >= (double)FLT_MAX ||
        4.0 * v_ref_inf >= (double)FLT_MAX) {
        double inf = std::numeric_limits<double>::infinity();
        return {inf, inf, inf, inf};
    }

    double s = (double)scale_f32, u = std::ldexp(1.0, -24);
    uint32_t c_tile = std::min(C, std::max(chunk_c, (C + max_splits - 1u) / max_splits));
    uint32_t s_tile = c_tile;
    uint32_t n_sp_max = std::min(max_splits, std::max(1u, (C + chunk_c - 1u) / chunk_c));

    double ds_k = s * std::min(q_norm2 * delta_k2_max, q_norm1 * delta_kinf_max);
    double tv_k = std::tanh(0.5 * ds_k);
    double p_drop = std::min(1.0, (double)N_live * std::exp(-margin));
    double gamma_dot = ((double)(D + 2u) * u) / (1.0 - (double)(D + 2u) * u);
    // Uses GLOBAL cross-cluster midpoint shift span (max||k|| + max||m||), closing +1/-1 cluster counterexample!
    double dot_base = gamma_dot * s * std::min(q_norm1 * k_span_inf_global, q_norm2 * k_span2_global);

    double l_acc = (double)(Bc + 2u * s_tile + n_sp_max + 8u);
    if (l_acc * u >= 0.5) {
        double inf = std::numeric_limits<double>::infinity();
        return {inf, inf, inf, inf};
    }
    double gamma_acc = (l_acc * u) / (1.0 - l_acc * u);

    auto eval_arch = [&](double sub_floor, double exp_step_err, double &sk_out, double &tot_out) {
        double ds_exp = (double)(s_tile + 5u) * exp_step_err;
        double rel_f32 = std::tanh(0.5 * ds_exp) + (2.0 * gamma_acc) / (1.0 - gamma_acc) + (double)N_live * std::ldexp(1.0, -126);
        // Includes Apple7 DAZ/FTZ subnormal operand flushing on Q/K/M: 2*s*sub_floor*(D*k_span_inf + q_norm1)
        double ds_dot = dot_base
                      + (double)(D + 2u) * sub_floor * (1.0 + s)
                      + 2.0 * s * sub_floor * ((double)D * k_span_inf_global + q_norm1);
        double tv_dot = std::tanh(0.5 * ds_dot);
        double tv_tot = std::min(1.0, tv_k + p_drop + tv_dot);
        double eta_sub = (double)(2u * N_live + 2u * s_tile + 2u * n_sp_max + 4u) * sub_floor;
        double fp32_t = 2.0 * v_stored_inf * rel_f32 + eta_sub;
        sk_out = 2.0 * v_stored_inf * tv_dot + fp32_t;
        tot_out = 2.0 * v_ref_inf * tv_tot + delta_v_max + fp32_t;
    };
    // sm_86 reference: 2^-149 subnormal floor, 2^-19 exp2 step
    eval_arch(std::ldexp(1.0, -149), std::ldexp(1.0, -19), b.stored_kept_bound_sm86, b.total_bound_sm86);
    // Apple7 Metal conservative bound: 2^-126 DAZ/FTZ floor + 2^-15 exp2 step (256*2^-23 > 129*2^-23) over s_tile+5 steps
    eval_arch(std::ldexp(1.0, -126), std::ldexp(1.0, -15), b.stored_kept_bound_ftz, b.total_bound_ftz);
    return b;
}

// -------------------- Dory-2.0-4B L5 Bundle & Workload Builder --------------------

struct DoryRealBundle {
    uint32_t Hq = 0, Hkv = 0, G = 0, D = 0, C_max = 0, n_ctx = 0;
    float noise_sigma = 0.0f;
    std::vector<uint32_t> ctx_list;
    std::vector<float> Q_by_ctx, K_proto, V_proto, kv_chol;
};

static DoryRealBundle load_dory_bundle(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "FATAL: cannot open Dory L5 bundle: %s\n", path.c_str()); std::exit(1); }
    uint64_t magic = 0; DoryRealBundle b;
    f.read((char *)&magic, 8);
    if (magic != 0x444F52594C355635ULL) { fprintf(stderr, "FATAL: bad magic\n"); std::exit(1); }
    f.read((char *)&b.Hq, 4); f.read((char *)&b.Hkv, 4); f.read((char *)&b.G, 4);
    f.read((char *)&b.D, 4);  f.read((char *)&b.C_max, 4); f.read((char *)&b.n_ctx, 4);
    f.read((char *)&b.noise_sigma, 4);
    b.ctx_list.resize(b.n_ctx);
    b.Q_by_ctx.resize((size_t)b.n_ctx * b.Hq * b.D);
    b.K_proto.resize((size_t)b.Hkv * b.C_max * b.D);
    b.V_proto.resize((size_t)b.Hkv * b.C_max * b.D);
    b.kv_chol.resize((size_t)b.Hkv * (2 * b.D) * (2 * b.D));
    f.read((char *)b.ctx_list.data(), (std::streamsize)(b.ctx_list.size() * 4));
    f.read((char *)b.Q_by_ctx.data(), (std::streamsize)(b.Q_by_ctx.size() * 4));
    f.read((char *)b.K_proto.data(),  (std::streamsize)(b.K_proto.size() * 4));
    f.read((char *)b.V_proto.data(),  (std::streamsize)(b.V_proto.size() * 4));
    f.read((char *)b.kv_chol.data(),  (std::streamsize)(b.kv_chol.size() * 4));
    if (!f) { fprintf(stderr, "FATAL: truncated bundle\n"); std::exit(1); }
    return b;
}

struct V6Workload {
    uint32_t Hq = 0, Hkv = 0, G = 0, D = 128, Bc = 32, N = 0, C = 0, mode = 3;
    float sigma = 12.0f, scale = 0.0f, margin = 20.0f;

    id<MTLBuffer> Qbuf = nil;
    id<MTLBuffer> KbfBuf = nil, VbfBuf = nil;
    id<MTLBuffer> Ki8Buf = nil, KSbuf = nil, Vi4Buf = nil, VSbuf = nil, VZbuf = nil;
    id<MTLBuffer> BMinMaxBuf = nil, BScaleBuf = nil, RMidBuf = nil;
    id<MTLBuffer> MuV51Buf = nil, RadV51Buf = nil;

    V6IndexMac mac_seal;
    double delta_k2_max = 0.0, delta_kinf_max = 0.0, delta_v_max = 0.0;
    double k_max2 = 0.0, m_max2 = 0.0, k_max_inf = 0.0, m_max_inf = 0.0;
    double k_span2_global = 0.0, k_span_inf_global = 0.0;
    double v_ref_inf = 0.0, v_stored_inf = 0.0;
    // FULL-HEAD (ALL Hq!) FP64 dense attention reference on original unquantized BF16 (k_raw, v_raw)!
    std::vector<double> ref_orig_all_fp64;
};

// Parallel per-head Merkle-HMAC-SHA256 seal (binds ALL 8 buffers in int8k_int4v, 5 in bf16 — fast even at 512K!)
static V6IndexMac compute_v6_index_mac(const V6Workload &w) {
    uint32_t Hkv = w.Hkv, N = w.N, C = w.C, D = w.D, mode = w.mode;
    std::vector<std::array<uint8_t, 32>> head_digests(Hkv);
    auto *hd_p = head_digests.data();
    const uint8_t *kbf = (mode == 0u) ? (const uint8_t *)w.KbfBuf.contents : nullptr;
    const uint8_t *vbf = (mode == 0u) ? (const uint8_t *)w.VbfBuf.contents : nullptr;
    const uint8_t *ki8 = (mode == 3u) ? (const uint8_t *)w.Ki8Buf.contents : nullptr;
    const uint8_t *vi4 = (mode == 3u) ? (const uint8_t *)w.Vi4Buf.contents : nullptr;
    const uint8_t *ks  = (mode == 3u) ? (const uint8_t *)w.KSbuf.contents  : nullptr;
    const uint8_t *vs  = (mode == 3u) ? (const uint8_t *)w.VSbuf.contents  : nullptr;
    const uint8_t *vz  = (mode == 3u) ? (const uint8_t *)w.VZbuf.contents  : nullptr;
    const uint8_t *bm  = (const uint8_t *)w.BMinMaxBuf.contents;
    const uint8_t *bs  = (const uint8_t *)w.BScaleBuf.contents;
    const uint8_t *rm  = (const uint8_t *)w.RMidBuf.contents;

    dispatch_apply(Hkv, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h_idx) {
        uint32_t h = (uint32_t)h_idx;
        CC_SHA256_CTX sctx;
        CC_SHA256_Init(&sctx);
        CC_SHA256_Update(&sctx, &h, 4);
        auto feed = [&](const uint8_t *base, size_t per_h_bytes) {
            uint64_t sz = (uint64_t)per_h_bytes;
            CC_SHA256_Update(&sctx, &sz, 8);
            if (base && per_h_bytes > 0) CC_SHA256_Update(&sctx, base + (size_t)h * per_h_bytes, (CC_LONG)per_h_bytes);
        };
        if (mode == 0u) {
            feed(kbf, (size_t)N * D * 2); feed(vbf, (size_t)N * D * 2);
        } else {
            feed(ki8, (size_t)N * D); feed(vi4, (size_t)N * (D / 2));
            feed(ks, (size_t)C * 4); feed(vs, (size_t)C * 4); feed(vz, (size_t)C * 4);
        }
        feed(bm, (size_t)C * D * 2); feed(bs, (size_t)C * 4); feed(rm, (size_t)C * 4);
        CC_SHA256_Final(hd_p[h].data(), &sctx);
    });

    CCHmacContext ctx;
    CCHmacInit(&ctx, kCCHmacAlgSHA256, g_hmac_secret.data(), g_hmac_secret.size());
    const char domain[] = "wdcsd_v6_metal_index_seal_v2";
    CCHmacUpdate(&ctx, domain, sizeof(domain));
    uint32_t hdr[6] = {w.Hq, w.Hkv, w.G, w.N, w.C, w.mode};
    CCHmacUpdate(&ctx, hdr, sizeof(hdr));
    for (uint32_t h = 0; h < Hkv; ++h) CCHmacUpdate(&ctx, head_digests[h].data(), 32);
    V6IndexMac out;
    CCHmacFinal(&ctx, out.digest.data());
    return out;
}

static bool verify_v6_index_mac(const V6Workload &w) {
    return compute_v6_index_mac(w) == w.mac_seal;
}

static V6Workload build_v6_workload(
    id<MTLDevice> dev, int kind, const DoryRealBundle *dory,
    uint32_t N, uint32_t mode, bool build_v51, uint64_t seed)
{
    V6Workload w;
    w.mode = mode;
    if (kind == 1) { w.Hq = dory->Hq; w.Hkv = dory->Hkv; w.G = dory->G; w.sigma = 33.0f; }
    else           { w.Hq = 32u; w.Hkv = 8u; w.G = 4u; w.sigma = 12.0f; }
    w.D = 128u; w.Bc = 32u; w.N = N; w.C = (N + 31u) / 32u;
    w.scale = (float)((double)w.sigma / std::sqrt((double)w.D));
    w.margin = 20.0f;

    w.Qbuf       = [dev newBufferWithLength:(size_t)w.Hq * w.D * 4 options:MTLResourceStorageModeShared];
    w.BMinMaxBuf = [dev newBufferWithLength:(size_t)w.Hkv * w.C * w.D * 2 options:MTLResourceStorageModeShared];
    w.BScaleBuf  = [dev newBufferWithLength:(size_t)w.Hkv * w.C * 4 options:MTLResourceStorageModeShared];
    w.RMidBuf    = [dev newBufferWithLength:(size_t)w.Hkv * w.C * 4 options:MTLResourceStorageModeShared];
    w.MuV51Buf   = [dev newBufferWithLength:(build_v51 ? (size_t)w.Hkv * w.C * w.D * 2 : 16ul) options:MTLResourceStorageModeShared];
    w.RadV51Buf  = [dev newBufferWithLength:(build_v51 ? (size_t)w.Hkv * w.C * 4 : 16ul) options:MTLResourceStorageModeShared];

    w.KbfBuf = [dev newBufferWithLength:(mode == 0u ? (size_t)w.Hkv * N * w.D * 2 : 16ul) options:MTLResourceStorageModeShared];
    w.VbfBuf = [dev newBufferWithLength:(mode == 0u ? (size_t)w.Hkv * N * w.D * 2 : 16ul) options:MTLResourceStorageModeShared];
    w.Ki8Buf = [dev newBufferWithLength:(mode == 3u ? (size_t)w.Hkv * N * w.D : 16ul) options:MTLResourceStorageModeShared];
    w.KSbuf  = [dev newBufferWithLength:(mode == 3u ? (size_t)w.Hkv * w.C * 4 : 16ul) options:MTLResourceStorageModeShared];
    w.Vi4Buf = [dev newBufferWithLength:(mode == 3u ? (size_t)w.Hkv * N * (w.D / 2) : 16ul) options:MTLResourceStorageModeShared];
    w.VSbuf  = [dev newBufferWithLength:(mode == 3u ? (size_t)w.Hkv * w.C * 4 : 16ul) options:MTLResourceStorageModeShared];
    w.VZbuf  = [dev newBufferWithLength:(mode == 3u ? (size_t)w.Hkv * w.C * 4 : 16ul) options:MTLResourceStorageModeShared];

    if (kind == 1) {
        uint32_t ci = 0u;
        for (uint32_t i = 0; i < dory->n_ctx; ++i) if (dory->ctx_list[i] <= N) ci = i;
        std::memcpy(w.Qbuf.contents, &dory->Q_by_ctx[(size_t)ci * w.Hq * w.D], (size_t)w.Hq * w.D * 4);
    }

    std::vector<double> gain(w.D), rho(w.G);
    for (uint32_t d = 0; d < w.D; ++d) gain[d] = 1.2 + (0.7 - 1.2) * ((double)d / (double)(w.D - 1u));
    double r0 = (kind == 2) ? 0.55 : ((kind == 3) ? 0.58 : 0.48);
    double r1 = (kind == 3) ? 0.75 : 0.72;
    for (uint32_t g = 0; g < w.G; ++g) rho[g] = r0 + (r1 - r0) * ((double)g / (double)(w.G - 1u));

    struct HeadStats { double dk2=0, dkinf=0, dv=0, km2=0, mm2=0, kminf=0, mminf=0, vr=0, vs=0; };
    std::vector<HeadStats> hstats(w.Hkv);
    w.ref_orig_all_fp64.assign((size_t)w.Hq * w.D, 0.0);
    double *ref_all_p = w.ref_orig_all_fp64.data();
    double scale_d = (double)w.scale;

    float *q_p = (float *)w.Qbuf.contents;
    uint16_t *kbf_p = (uint16_t *)w.KbfBuf.contents, *vbf_p = (uint16_t *)w.VbfBuf.contents;
    int8_t *ki8_p = (int8_t *)w.Ki8Buf.contents;
    uint8_t *vi4_p = (uint8_t *)w.Vi4Buf.contents;
    float *ks_p = (float *)w.KSbuf.contents, *vs_p = (float *)w.VSbuf.contents, *vz_p = (float *)w.VZbuf.contents;
    uint16_t *bm_p = (uint16_t *)w.BMinMaxBuf.contents;
    float *bs_p = (float *)w.BScaleBuf.contents, *rm_p = (float *)w.RMidBuf.contents;
    uint16_t *mu51_p = build_v51 ? (uint16_t *)w.MuV51Buf.contents : nullptr;
    float *rad51_p = build_v51 ? (float *)w.RadV51Buf.contents : nullptr;
    HeadStats *hs_p = hstats.data();
    const double *gain_p = gain.data(), *rho_p = rho.data();
    uint32_t C = w.C, D = w.D, Bc = w.Bc, G = w.G;

    dispatch_semaphore_t conc_sem = dispatch_semaphore_create(N >= 524288u ? 2 : 8);
    dispatch_apply(w.Hkv, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h_idx) {
        dispatch_semaphore_wait(conc_sem, DISPATCH_TIME_FOREVER);
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        uint32_t h = (uint32_t)h_idx;
        uint64_t st = seed ^ ((uint64_t)(h + 1u) * (kind == 1 ? 0x9E3779B97F4A7C15ULL : 0xD1B54A32D192ED03ULL));
        HeadStats hs;

        std::vector<float> topics;
        if (kind != 1) {
            std::vector<float> z((size_t)C * D);
            for (size_t i = 0; i < z.size(); ++i) z[i] = (float)rand_normal(st);
            topics.resize((size_t)C * D);
            if (kind == 0) {
                for (uint32_t c = 0; c < C; ++c) {
                    uint32_t prev = (c == 0u) ? (C - 1u) : (c - 1u);
                    for (uint32_t d = 0; d < D; ++d)
                        topics[(size_t)c * D + d] = 0.8f * z[(size_t)c * D + d] + 0.6f * z[(size_t)prev * D + d];
                }
            } else {
                topics = z;
            }
            for (uint32_t g = 0; g < G; ++g) {
                uint32_t chosen = (uint32_t)(splitmix64_next(st) % C);
                double r = rho_p[g], s1 = std::sqrt(1.0 - r * r);
                uint32_t q_h = h * G + g;
                for (uint32_t d = 0; d < D; ++d) {
                    double qv = r * (double)topics[(size_t)chosen * D + d] + s1 * rand_normal(st);
                    if (kind == 0) qv *= gain_p[d];
                    else if (kind == 2) qv *= gain_p[d] * ((d < 4u) ? 0.05 : 1.0);
                    else if (kind == 3 && d < 8u) qv = -std::fabs(qv);
                    q_p[(size_t)q_h * D + d] = round_to_bf16_f32((float)qv);
                }
            }
        }

        // Exact FP64 dense reference on original unquantized (k_raw, v_raw) across ALL Hq heads!
        std::vector<double> r_m(G, -1e300), r_l(G, 0.0), r_o((size_t)G * D, 0.0);
        const float *kp_h = (kind == 1) ? &dory->K_proto[(size_t)h * dory->C_max * D] : nullptr;
        const float *vp_h = (kind == 1) ? &dory->V_proto[(size_t)h * dory->C_max * D] : nullptr;
        const float *chol_h = (kind == 1) ? &dory->kv_chol[(size_t)h * (2 * D) * (2 * D)] : nullptr;
        std::vector<float> z_blk(Bc * 2 * D), eps_blk(Bc * 2 * D), k_raw(Bc * D), v_raw(Bc * D), k_stored(Bc * D);
        std::vector<double> mu_fp64(D);

        for (uint32_t c = 0; c < C; ++c) {
            uint32_t tok0 = c * Bc, live = std::min(Bc, N - tok0);
            if (kind == 1) {
                uint32_t pc = c % dory->C_max;
                const float *kpr = &kp_h[(size_t)pc * D], *vpr = &vp_h[(size_t)pc * D];
                for (uint32_t i = 0; i < live * 2 * D; ++i) z_blk[i] = (float)rand_normal(st);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            (int)live, (int)(2 * D), (int)(2 * D),
                            1.0f, z_blk.data(), (int)(2 * D), chol_h, (int)(2 * D),
                            0.0f, eps_blk.data(), (int)(2 * D));
                for (uint32_t t = 0; t < live; ++t) {
                    const float *ek = &eps_blk[(size_t)t * 2 * D], *ev = ek + D;
                    for (uint32_t d = 0; d < D; ++d) {
                        k_raw[t * D + d] = round_to_bf16_f32(kpr[d] + ek[d]);
                        v_raw[t * D + d] = round_to_bf16_f32(vpr[d] + ev[d]);
                    }
                }
            } else {
                double spike[8] = {};
                if (kind == 3) for (uint32_t d = 0; d < 8u; ++d) spike[d] = std::fabs(rand_normal(st)) * 3.2;
                for (uint32_t t = 0; t < live; ++t) {
                    for (uint32_t d = 0; d < D; ++d) {
                        double kv = (double)topics[(size_t)c * D + d];
                        if (kind == 0) kv = (kv + 0.12 * rand_normal(st)) * gain_p[d];
                        else if (kind == 2) kv = (kv + 0.12 * rand_normal(st) * ((d < 4u) ? 22.0 : 1.0)) * gain_p[d];
                        else kv = kv + 0.12 * rand_normal(st) + ((t == 0u && d < 8u) ? spike[d] : 0.0);
                        float kf = round_to_bf16_f32((float)kv);
                        double vc = (kind == 0) ? 0.4 : 0.2;
                        float vf = round_to_bf16_f32((float)std::tanh(0.9 * rand_normal(st) + vc * (double)kf));
                        k_raw[t * D + d] = kf; v_raw[t * D + d] = vf;
                    }
                }
            }

            // Accumulate exact FP64 original dense reference for ALL G heads in KV head h!
            for (uint32_t t = 0; t < live; ++t) {
                const float *kr = &k_raw[t * D], *vr = &v_raw[t * D];
                for (uint32_t g = 0; g < G; ++g) {
                    const float *qv = q_p + (size_t)(h * G + g) * D;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) dot += (double)qv[d] * (double)kr[d];
                    double s = scale_d * dot;
                    double mn = std::max(r_m[g], s), al = std::exp(r_m[g] - mn), wt = std::exp(s - mn);
                    r_l[g] = r_l[g] * al + wt; r_m[g] = mn;
                    double *oa = &r_o[(size_t)g * D];
                    for (uint32_t d = 0; d < D; ++d) oa[d] = oa[d] * al + (double)vr[d] * wt;
                }
            }

            float max_abs_k = 0.0f; double v_min = 1e300, v_max = -1e300;
            for (uint32_t t = 0; t < live; ++t) {
                for (uint32_t d = 0; d < D; ++d) {
                    float kf = k_raw[t * D + d], vf = v_raw[t * D + d];
                    max_abs_k = std::max(max_abs_k, std::fabs(kf));
                    v_min = std::min(v_min, (double)vf); v_max = std::max(v_max, (double)vf);
                    hs.vr = std::max(hs.vr, (double)std::fabs(vf));
                }
            }
            float ks = std::max(max_abs_k / 127.0f, std::ldexp(1.0f, -120));
            float vz_i4 = (float)v_min;
            float vs_i4 = std::max((float)((v_max - v_min) / 15.0), std::ldexp(1.0f, -120));
            if (mode == 3u) {
                ks_p[(size_t)h * C + c] = ks; vs_p[(size_t)h * C + c] = vs_i4; vz_p[(size_t)h * C + c] = vz_i4;
            }

            std::fill(mu_fp64.begin(), mu_fp64.end(), 0.0);
            double xmin[128], xmax[128];
            for (uint32_t d = 0; d < D; ++d) { xmin[d] = 1e300; xmax[d] = -1e300; }

            for (uint32_t t = 0; t < live; ++t) {
                size_t gtok = (size_t)h * N + tok0 + t;
                double dk2 = 0.0; uint8_t q4_tmp[128];
                for (uint32_t d = 0; d < D; ++d) {
                    float kf = k_raw[t * D + d], vf = v_raw[t * D + d], k_st = kf, v_st = vf;
                    if (mode == 0u) {
                        kbf_p[gtok * D + d] = f32_to_bf16(kf); vbf_p[gtok * D + d] = f32_to_bf16(vf);
                    } else {
                        int kq = std::max(-127, std::min(127, (int)std::llround((double)kf / (double)ks)));
                        ki8_p[gtok * D + d] = (int8_t)kq; k_st = (float)kq * ks;
                        int vq4 = std::max(0, std::min(15, (int)std::llround(((double)vf - (double)vz_i4) / (double)vs_i4)));
                        q4_tmp[d] = (uint8_t)vq4; v_st = (float)vq4 * vs_i4 + vz_i4;
                    }
                    k_stored[t * D + d] = k_st;
                    mu_fp64[d] += (double)k_st;
                    xmin[d] = std::min(xmin[d], (double)k_st); xmax[d] = std::max(xmax[d], (double)k_st);
                    double ek = std::fabs((double)k_st - (double)kf);
                    dk2 += ek * ek; hs.dkinf = std::max(hs.dkinf, ek);
                    hs.dv = std::max(hs.dv, std::fabs((double)v_st - (double)vf));
                    hs.vs = std::max(hs.vs, (double)std::fabs(v_st));
                }
                hs.dk2 = std::max(hs.dk2, std::sqrt(dk2));
                if (mode == 3u) pack_v_i4_split_half_k54(q4_tmp, &vi4_p[gtok * (D / 2)]);
            }

            // Build exact FP64-enclosed v6 264 B/cluster BMinMax + BScale + RMid!
            double amax = 0.0;
            for (uint32_t d = 0; d < D; ++d) amax = std::max(amax, std::max(std::fabs(xmin[d]), std::fabs(xmax[d])));
            float bsc = fp32_scale_ceil_127_exact(amax);
            bs_p[(size_t)h * C + c] = bsc;
            uint16_t *bm_dst = &bm_p[((size_t)h * C + c) * D];
            double m_mid[128], m2 = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                int lo = std::max(-127, std::min(127, (int)std::floor(xmin[d] / (double)bsc)));
                int hi = std::max(-127, std::min(127, (int)std::ceil(xmax[d] / (double)bsc)));
                // Exact FP64 directed post-check (lo*bsc and hi*bsc have 0 rounding error in FP64!)
                for (int p = 0; p < 4; ++p) {
                    if ((double)lo * (double)bsc > xmin[d] && lo > -127) lo--;
                    if ((double)hi * (double)bsc < xmax[d] && hi < 127) hi++;
                }
                if (lo > hi) lo = hi;
                bm_dst[d] = (uint16_t)((uint8_t)(int8_t)lo) | ((uint16_t)((uint8_t)(int8_t)hi) << 8);
                m_mid[d] = 0.5 * ((double)lo + (double)hi) * (double)bsc;
                m2 += m_mid[d] * m_mid[d];
                hs.mminf = std::max(hs.mminf, std::fabs(m_mid[d]));
            }
            hs.mm2 = std::max(hs.mm2, std::sqrt(m2));
            double r_mid_f64 = 0.0;
            for (uint32_t t = 0; t < live; ++t) {
                double d2 = 0.0, k2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    double kv = (double)k_stored[t * D + d], df = kv - m_mid[d];
                    d2 += df * df; k2 += kv * kv;
                    hs.kminf = std::max(hs.kminf, std::fabs(kv));
                }
                r_mid_f64 = std::max(r_mid_f64, std::sqrt(d2));
                hs.km2 = std::max(hs.km2, std::sqrt(k2));
            }
            rm_p[(size_t)h * C + c] = std::nextafterf(ceil_f32(r_mid_f64 * (1.0 + 1e-6)), std::numeric_limits<float>::infinity());

            if (build_v51) {
                uint16_t *mu_dst = &mu51_p[((size_t)h * C + c) * D];
                double mu_st[128];
                for (uint32_t d = 0; d < D; ++d) {
                    uint16_t bf = f32_to_bf16((float)(mu_fp64[d] / (double)live));
                    mu_dst[d] = bf; mu_st[d] = (double)bf16_to_f32(bf);
                }
                double r51 = 0.0;
                for (uint32_t t = 0; t < live; ++t) {
                    double d2 = 0.0;
                    for (uint32_t d = 0; d < D; ++d) { double df = (double)k_stored[t * D + d] - mu_st[d]; d2 += df * df; }
                    r51 = std::max(r51, std::sqrt(d2));
                }
                rad51_p[(size_t)h * C + c] = ceil_f32((1.0 + std::ldexp(1.0, -40)) * r51);
            }
        }
        for (uint32_t g = 0; g < G; ++g) {
            if (r_l[g] > 0.0) {
                for (uint32_t d = 0; d < D; ++d)
                    ref_all_p[(size_t)(h * G + g) * D + d] = r_o[(size_t)g * D + d] / r_l[g];
            }
        }
        hs_p[h] = hs;
        dispatch_semaphore_signal(conc_sem);
    });

    for (const auto &hs : hstats) {
        w.delta_k2_max = std::max(w.delta_k2_max, hs.dk2);
        w.delta_kinf_max = std::max(w.delta_kinf_max, hs.dkinf);
        w.delta_v_max = std::max(w.delta_v_max, hs.dv);
        w.k_max2 = std::max(w.k_max2, hs.km2); w.m_max2 = std::max(w.m_max2, hs.mm2);
        w.k_max_inf = std::max(w.k_max_inf, hs.kminf); w.m_max_inf = std::max(w.m_max_inf, hs.mminf);
        w.v_ref_inf = std::max(w.v_ref_inf, hs.vr); w.v_stored_inf = std::max(w.v_stored_inf, hs.vs);
    }
    w.k_span2_global = w.k_max2 + w.m_max2;
    w.k_span_inf_global = w.k_max_inf + w.m_max_inf;
    // Universal HMAC seal across ALL sizes (8K..512K, zero cutoff!)
    w.mac_seal = compute_v6_index_mac(w);
    return w;
}

// -------------------- 100% Head-Cluster & 100% Full-Head FP64 Auditor --------------------

struct V6AuditResult {
    uint64_t total_hc = 0, viol_ub = 0, viol_anchor = 0, viol_tail = 0, viol_box_enclosure = 0;
    double min_anchor_slack = 1e30, avg_ub_slack = 0.0;
};

static V6AuditResult audit_v6_fp64_parallel(
    const V6Workload &w, uint32_t length, const float *gpu_ub, const float *gpu_anchor, const uint32_t *gpu_piv)
{
    uint32_t Hkv = w.Hkv, G = w.G, D = w.D, C = w.C, Bc = w.Bc, N = w.N, mode = w.mode;
    std::vector<V6AuditResult> per_h(Hkv);
    const float *qp = (const float *)w.Qbuf.contents;
    const uint16_t *kbf = (mode == 0u) ? (const uint16_t *)w.KbfBuf.contents : nullptr;
    const int8_t *ki8 = (mode == 3u) ? (const int8_t *)w.Ki8Buf.contents : nullptr;
    const float *ks_p = (mode == 3u) ? (const float *)w.KSbuf.contents : nullptr;
    const uint16_t *bm_p = (const uint16_t *)w.BMinMaxBuf.contents;
    const float *bs_p = (const float *)w.BScaleBuf.contents;
    V6AuditResult *out_p = per_h.data();
    double scale = (double)w.scale;

    dispatch_apply(Hkv, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h_idx) {
        uint32_t h = (uint32_t)h_idx;
        V6AuditResult r;
        // 1. Exact FP64 coordinate box enclosure check (ZERO FP32 rounding tolerance!)
        for (uint32_t c = 0; c < C; ++c) {
            uint32_t tok0 = c * Bc; if (tok0 >= length) continue;
            uint32_t live = std::min(Bc, length - tok0);
            float ks = (mode == 3u) ? ks_p[(size_t)h * C + c] : 1.0f;
            double bs = (double)bs_p[(size_t)h * C + c];
            const uint16_t *bm = &bm_p[((size_t)h * C + c) * D];
            for (uint32_t t = 0; t < live; ++t) {
                size_t gtok = (size_t)h * N + tok0 + t;
                for (uint32_t d = 0; d < D; ++d) {
                    double kv = (mode == 0u) ? (double)bf16_to_f32(kbf[gtok * D + d])
                                             : (double)((float)ki8[gtok * D + d] * ks);
                    int8_t lo = (int8_t)(bm[d] & 0xFFu), hi = (int8_t)((bm[d] >> 8) & 0xFFu);
                    if (!std::isfinite(kv) || !std::isfinite(bs) || kv < (double)lo * bs || kv > (double)hi * bs) r.viol_box_enclosure++;
                }
            }
        }
        // 2. NaN-safe 100% head-cluster UB & anchor verification across ALL Hq heads
        for (uint32_t g = 0; g < G; ++g) {
            uint32_t qh = h * G + g;
            const float *qv = qp + (size_t)qh * D;
            double global_mx = -1e300, piv_mx = -1e300;
            bool global_bad = false, piv_bad = false;
            uint32_t piv = gpu_piv[qh];
            for (uint32_t c = 0; c < C; ++c) {
                uint32_t tok0 = c * Bc; if (tok0 >= length) continue;
                r.total_hc++;
                uint32_t live = std::min(Bc, length - tok0);
                float ks = (mode == 3u) ? ks_p[(size_t)h * C + c] : 1.0f;
                double mx = -1e300;
                bool cl_bad = false;
                for (uint32_t t = 0; t < live; ++t) {
                    size_t gtok = (size_t)h * N + tok0 + t;
                    double dot = 0.0;
                    if (mode == 0u) {
                        const uint16_t *kb = kbf + gtok * D;
                        for (uint32_t d = 0; d < D; ++d) dot += (double)qv[d] * (double)bf16_to_f32(kb[d]);
                    } else {
                        const int8_t *ki = ki8 + gtok * D;
                        for (uint32_t d = 0; d < D; ++d) dot += (double)qv[d] * (double)((float)ki[d] * ks);
                    }
                    double sc = scale * dot;
                    if (!std::isfinite(sc)) cl_bad = true;
                    else mx = std::max(mx, sc);
                }
                double g_ub = (double)gpu_ub[(size_t)qh * C + c];
                if (cl_bad || !std::isfinite(g_ub) || !std::isfinite(mx) || mx > g_ub) { r.viol_ub++; if (live < Bc) r.viol_tail++; }
                if (c == piv) { piv_mx = mx; piv_bad = cl_bad; }
                if (cl_bad) global_bad = true;
                else global_mx = std::max(global_mx, mx);
                r.avg_ub_slack += (g_ub - mx);
            }
            if (length > 0u) {
                double anc = (double)gpu_anchor[qh];
                if (piv_bad || global_bad || !std::isfinite(anc) || !std::isfinite(piv_mx) || !std::isfinite(global_mx) ||
                    anc > piv_mx || anc > global_mx) r.viol_anchor++;
                r.min_anchor_slack = std::min(r.min_anchor_slack, piv_mx - anc);
            }
        }
        out_p[h] = r;
    });

    V6AuditResult tot;
    for (const auto &r : per_h) {
        tot.total_hc += r.total_hc; tot.viol_ub += r.viol_ub;
        tot.viol_anchor += r.viol_anchor; tot.viol_tail += r.viol_tail;
        tot.viol_box_enclosure += r.viol_box_enclosure;
        tot.min_anchor_slack = std::min(tot.min_anchor_slack, r.min_anchor_slack);
        tot.avg_ub_slack += r.avg_ub_slack;
    }
    if (tot.total_hc > 0) tot.avg_ub_slack /= (double)tot.total_hc;
    return tot;
}

// Parallel 100%-HEAD FP64 reference (guards poison count 0xFFFFFFFF -> NaN!)
static std::vector<double> compute_fp64_ref_all_heads(
    const V6Workload &w, uint32_t length, const uint32_t *keptBlks, const uint32_t *keptCnt)
{
    uint32_t Hq = w.Hq, D = w.D, G = w.G, Bc = w.Bc, N = w.N, C = w.C, mode = w.mode;
    std::vector<double> out((size_t)Hq * D, 0.0);
    if (length == 0u) return out;
    const float *qp = (const float *)w.Qbuf.contents;
    const uint16_t *kbf = (mode == 0u) ? (const uint16_t *)w.KbfBuf.contents : nullptr;
    const uint16_t *vbf = (mode == 0u) ? (const uint16_t *)w.VbfBuf.contents : nullptr;
    const int8_t *ki8 = (mode == 3u) ? (const int8_t *)w.Ki8Buf.contents : nullptr;
    const uint8_t *vi4 = (mode == 3u) ? (const uint8_t *)w.Vi4Buf.contents : nullptr;
    const float *ks = (mode == 3u) ? (const float *)w.KSbuf.contents : nullptr;
    const float *vs = (mode == 3u) ? (const float *)w.VSbuf.contents : nullptr;
    const float *vz = (mode == 3u) ? (const float *)w.VZbuf.contents : nullptr;
    double *out_p = out.data();
    double scale = (double)w.scale;
    uint32_t liveN = std::min(N, length);

    dispatch_apply(Hq, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t qh_idx) {
        uint32_t qh = (uint32_t)qh_idx;
        if (keptBlks && keptCnt && keptCnt[qh] == 0xFFFFFFFFu) {
            for (uint32_t d = 0; d < D; ++d) out_p[(size_t)qh * D + d] = std::numeric_limits<double>::quiet_NaN();
            return;
        }
        uint32_t h = qh / G; const float *qv = qp + (size_t)qh * D;
        double m = -1e300, l = 0.0; std::vector<double> acc(D, 0.0);
        auto visit = [&](uint32_t c) {
            uint32_t tok0 = c * Bc, live = std::min(Bc, liveN - tok0);
            float ksc = (mode == 3u) ? ks[(size_t)h * C + c] : 1.0f;
            float vsc = (mode == 3u) ? vs[(size_t)h * C + c] : 1.0f;
            float vzc = (mode == 3u) ? vz[(size_t)h * C + c] : 0.0f;
            for (uint32_t t = 0; t < live; ++t) {
                size_t gtok = (size_t)h * N + tok0 + t;
                double dot = 0.0;
                if (mode == 0u) {
                    const uint16_t *kb = kbf + gtok * D;
                    for (uint32_t d = 0; d < D; ++d) dot += (double)qv[d] * (double)bf16_to_f32(kb[d]);
                } else {
                    const int8_t *ki = ki8 + gtok * D;
                    for (uint32_t d = 0; d < D; ++d) dot += (double)qv[d] * (double)((float)ki[d] * ksc);
                }
                double s = scale * dot;
                double mn = std::max(m, s), al = std::exp(m - mn), wt = std::exp(s - mn);
                l = l * al + wt; m = mn;
                if (mode == 0u) {
                    const uint16_t *vb = vbf + gtok * D;
                    for (uint32_t d = 0; d < D; ++d) acc[d] = acc[d] * al + (double)bf16_to_f32(vb[d]) * wt;
                } else {
                    const uint8_t *vp = vi4 + gtok * 64u;
                    for (uint32_t j = 0; j < 64u; ++j) {
                        uint8_t byte = vp[j];
                        acc[j] = acc[j] * al + ((double)(byte & 15u) * (double)vsc + (double)vzc) * wt;
                        acc[j + 64u] = acc[j + 64u] * al + ((double)((byte >> 4) & 15u) * (double)vsc + (double)vzc) * wt;
                    }
                }
            }
        };
        if (keptBlks && keptCnt) {
            uint32_t cnt = keptCnt[qh];
            for (uint32_t bi = 0; bi < cnt; ++bi) visit(keptBlks[(size_t)qh * C + bi]);
        } else {
            for (uint32_t c = 0; c < C; ++c) if (c * Bc < liveN) visit(c);
        }
        if (l > 0.0) for (uint32_t d = 0; d < D; ++d) out_p[(size_t)qh * D + d] = acc[d] / l;
    });
    return out;
}

static double max_abs_err_checked(const float *got, const double *ref, size_t n, bool &any_bad) {
    double mx = 0.0; any_bad = false;
    for (size_t i = 0; i < n; ++i) {
        double g = (double)got[i], r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) { any_bad = true; return std::numeric_limits<double>::quiet_NaN(); }
        double d = std::fabs(g - r);
        if (d > mx) mx = d;
    }
    return mx;
}

// -------------------- Metal Timing + Strict P6=1 + Tick-#2 SMC Harness --------------------

static id<MTLComputePipelineState> makePSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { fprintf(stderr, "PSO fail %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]); std::exit(1); }
    return pso;
}

static void warmup_p6(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pWarm, id<MTLBuffer> scratchBuf) {
    uint32_t iters = 1600u;
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:28];
    for (int i = 0; i < 28; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pWarm]; [e setBuffer:scratchBuf offset:0 atIndex:0];
        [e setBytes:&iters length:4 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding]; [cb commit]; [cbs addObject:cb];
    }
    [cbs[20] waitUntilCompleted];
}

struct GpuBenchResult {
    double med_us = 0.0, min_us = 0.0, p95_us = 0.0;
    double gfx_dcs_rd_mb = 0.0, group13_slc_hit = 0.0;
    double gpu_mj = 0.0, gpu_tok_per_j = 0.0;
    double e2e_soc_mj = 0.0, e2e_soc_tpj = 0.0;
    double smc_phpc_w = 0.0, smc_pmvr_w = 0.0, smc_soc_w = 0.0;
    double gpuph_mhz = 0.0; int gpuph_p6_locked = 0, smc_fallback = 0;
};

static GpuBenchResult run_gpu_p6_bench(
    m1max_sense_ctx_t *sense, id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pWarm, id<MTLBuffer> scratchBuf,
    void (^encode_one)(id<MTLComputeCommandEncoder> e))
{
    warmup_p6(queue, pWarm, scratchBuf);
    NSMutableArray<id<MTLCommandBuffer>> *probe = [NSMutableArray arrayWithCapacity:8];
    for (int i = 0; i < 8; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        encode_one(e); [e endEncoding]; [cb commit]; [probe addObject:cb];
    }
    [[probe lastObject] waitUntilCompleted];
    double est_us = std::max(10.0, (probe[6].GPUEndTime - probe[6].GPUStartTime) * 1e6);
    int decodes_per_cb = std::max(1, std::min(64, (int)std::llround(4000.0 / est_us)));
    double frq = (double)m1max_read_cntfrq();

    m1max_ior_delta_t delta = {}; SmcPowerReading smc_steady = {};
    std::vector<double> us;
    int total_decodes_final = 1;
    bool locked_ok = false;

    for (int attempt = 0; attempt < 5; ++attempt) {
        if (attempt > 0) usleep(300000);
        warmup_p6(queue, pWarm, scratchBuf);
        NSMutableArray<id<MTLCommandBuffer>> *pre = [NSMutableArray arrayWithCapacity:6];
        for (int i = 0; i < 6; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int k = 0; k < decodes_per_cb; ++k) encode_one(e);
            [e endEncoding]; [cb commit]; [pre addObject:cb];
        }
        [pre[5] waitUntilCompleted];

        // Fresh SMC reading every retry (never leak stale reading across retries!)
        smc_steady = {};
        SmcTickTracker tr = smc_tracker_start(sense);
        m1max_ior_snapshot_t s0 = {}, s1 = {};
        m1max_ior_snapshot(sense, &s0);
        uint64_t t_start = m1max_read_cntvct(), t_poll = t_start;

        const int QDEPTH = 8;
        id<MTLCommandBuffer> ring[QDEPTH];
        for (int q = 0; q < QDEPTH; ++q) ring[q] = nil;
        us.clear(); int cbs_done = 0, total_decodes = 0;
        bool smc_ready = false;

        for (int i = 0; i < 2000; ++i) {
            int slot = i % QDEPTH;
            if (ring[slot] != nil) {
                [ring[slot] waitUntilCompleted];
                if (ring[slot].status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "FATAL: CB error\n"); std::exit(6); }
                double cb_us = (ring[slot].GPUEndTime - ring[slot].GPUStartTime) * 1e6;
                if (cbs_done >= 3 && cb_us > 0.0) us.push_back(cb_us / (double)decodes_per_cb);
                cbs_done++; ring[slot] = nil;
            }
            uint64_t now = m1max_read_cntvct();
            double elapsed_s = (double)(now - t_start) / frq;
            if (!smc_ready && (double)(now - t_poll) / frq >= 0.04) {
                t_poll = now;
                if (smc_tracker_poll(sense, tr)) { smc_steady = tr.reading; smc_ready = true; }
            }
            if ((smc_ready || elapsed_s >= 2.35) && i >= 20) break;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int k = 0; k < decodes_per_cb; ++k) encode_one(e);
            [e endEncoding]; [cb commit];
            ring[slot] = cb; total_decodes += decodes_per_cb;
        }
        for (int q = 0; q < QDEPTH; ++q) {
            if (ring[q] != nil) {
                [ring[q] waitUntilCompleted];
                if (ring[q].status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "FATAL: CB error\n"); std::exit(6); }
                double cb_us = (ring[q].GPUEndTime - ring[q].GPUStartTime) * 1e6;
                if (cbs_done >= 3 && cb_us > 0.0) us.push_back(cb_us / (double)decodes_per_cb);
                cbs_done++; ring[q] = nil;
            }
        }
        if (!smc_steady.valid) smc_steady = smc_read_fallback(sense);
        m1max_ior_snapshot(sense, &s1);
        delta = {}; m1max_ior_compute_delta(&s0, &s1, total_decodes, &delta);
        total_decodes_final = total_decodes;
#if HAVE_M1MAX_SENSE
        if (delta.gpu_energy_nj > 0 && std::isfinite(delta.gpu_tok_per_joule) &&
            delta.gpuph_p6_locked == 1 && smc_steady.valid && smc_steady.fallback == 0) {
            locked_ok = true;
            break;
        }
#else
        locked_ok = true;
        break;
#endif
    }
#if HAVE_M1MAX_SENSE
    if (!locked_ok) {
        fprintf(stderr, "FATAL: failed P6=1 + Tick-2 SMC lock after 5 attempts (P6=%d, fallback=%d)\n",
                delta.gpuph_p6_locked, smc_steady.fallback);
        std::exit(7);
    }
#else
    (void)locked_ok;
#endif

    std::sort(us.begin(), us.end());
    GpuBenchResult r;
    r.med_us = us[us.size() / 2]; r.min_us = us.front(); r.p95_us = us[(us.size() * 95) / 100];
    r.gfx_dcs_rd_mb = ((double)delta.gfx_dcs_rd_bytes / (double)total_decodes_final) / 1e6;
    r.group13_slc_hit = std::isfinite(delta.group13_slc_hit_rate) ? delta.group13_slc_hit_rate : 0.0;
    r.gpu_mj = delta.gpu_mj_per_decode; r.gpu_tok_per_j = delta.gpu_tok_per_joule;
    r.smc_phpc_w = smc_steady.phpc_w; r.smc_pmvr_w = smc_steady.pmvr_w; r.smc_soc_w = smc_steady.soc_compute_w;
    r.e2e_soc_mj = smc_steady.soc_compute_w * (r.med_us * 1e-3);
    r.e2e_soc_tpj = (r.e2e_soc_mj > 0.0) ? (1000.0 / r.e2e_soc_mj) : 0.0;
    r.gpuph_mhz = delta.gpuph_weighted_mhz; r.gpuph_p6_locked = delta.gpuph_p6_locked;
    r.smc_fallback = smc_steady.fallback;
    return r;
}

static double time_single_stage_us(id<MTLCommandQueue> queue, void (^enc)(id<MTLComputeCommandEncoder> e)) {
    std::vector<double> us;
    for (int i = 0; i < 18; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        for (int k = 0; k < 4; ++k) enc(e);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (i >= 3) us.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / 4.0);
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

static double time_eager_single_cb_us(id<MTLCommandQueue> queue, void (^enc)(id<MTLComputeCommandEncoder> e)) {
    double frq = (double)m1max_read_cntfrq();
    std::vector<double> us;
    for (int i = 0; i < 18; ++i) {
        uint64_t t0 = m1max_read_cntvct();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        enc(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        uint64_t t1 = m1max_read_cntvct();
        if (i >= 3) us.push_back((double)(t1 - t0) * 1e6 / frq);
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

// -------------------- Exact kernels#58 shared_fixture.py Builder --------------------
// Matches studies/wd-csd-box-gate/shared_fixture.py (sha256: ff5ecfa0a403...) bit-for-bit!
static V6Workload build_k58_shared_fixture(id<MTLDevice> dev, uint32_t mode) {
    V6Workload w;
    w.Hq = 4u; w.Hkv = 1u; w.G = 4u; w.D = 128u; w.Bc = 32u; w.N = 1037u; w.C = 33u;
    w.mode = mode; w.sigma = (float)std::sqrt(128.0); w.scale = 1.0f; w.margin = 20.0f;

    w.Qbuf       = [dev newBufferWithLength:(size_t)4 * 128 * 4 options:MTLResourceStorageModeShared];
    w.BMinMaxBuf = [dev newBufferWithLength:(size_t)33 * 128 * 2 options:MTLResourceStorageModeShared];
    w.BScaleBuf  = [dev newBufferWithLength:(size_t)33 * 4 options:MTLResourceStorageModeShared];
    w.RMidBuf    = [dev newBufferWithLength:(size_t)33 * 4 options:MTLResourceStorageModeShared];
    w.MuV51Buf   = [dev newBufferWithLength:16ul options:MTLResourceStorageModeShared];
    w.RadV51Buf  = [dev newBufferWithLength:16ul options:MTLResourceStorageModeShared];
    w.KbfBuf = [dev newBufferWithLength:(mode == 0u ? (size_t)1037 * 128 * 2 : 16ul) options:MTLResourceStorageModeShared];
    w.VbfBuf = [dev newBufferWithLength:(mode == 0u ? (size_t)1037 * 128 * 2 : 16ul) options:MTLResourceStorageModeShared];
    w.Ki8Buf = [dev newBufferWithLength:(mode == 3u ? (size_t)1037 * 128 : 16ul) options:MTLResourceStorageModeShared];
    w.KSbuf  = [dev newBufferWithLength:(mode == 3u ? (size_t)33 * 4 : 16ul) options:MTLResourceStorageModeShared];
    w.Vi4Buf = [dev newBufferWithLength:(mode == 3u ? (size_t)1037 * 64 : 16ul) options:MTLResourceStorageModeShared];
    w.VSbuf  = [dev newBufferWithLength:(mode == 3u ? (size_t)33 * 4 : 16ul) options:MTLResourceStorageModeShared];
    w.VZbuf  = [dev newBufferWithLength:(mode == 3u ? (size_t)33 * 4 : 16ul) options:MTLResourceStorageModeShared];

    float *qp = (float *)w.Qbuf.contents;
    std::memset(qp, 0, 4 * 128 * 4);
    for (uint32_t h = 0; h < 4u; ++h) {
        for (uint32_t i = 0; i < 64u; ++i) {
            int pc = __builtin_popcount(h & i);
            qp[h * 128u + 1u + i] = (pc & 1) ? -1.0f : 1.0f;
        }
    }
    std::vector<int> keys(1037u * 128u, 0);
    for (uint32_t tok = 0; tok < 1037u; ++tok) {
        uint32_t c = tok / 32u, t = tok % 32u;
        int *x = &keys[tok * 128u];
        for (uint32_t d = 0; d < 128u; ++d) x[d] = 2 * (int)qp[(c % 4u) * 128u + d];
        x[127] = 127;
        int sign = (t % 2u == 0u) ? 1 : -1;
        if (c < 32u) {
            uint32_t d0 = 1u + 8u * (t / 2u), d1 = std::min(9u + 8u * (t / 2u), 127u);
            for (uint32_t d = d0; d < d1; ++d) x[d] += sign;
        }
        if (c >= 16u && !(c == 32u && t == 12u)) x[0] = sign * 64;
    }

    uint16_t *kbf = (uint16_t *)w.KbfBuf.contents, *vbf = (uint16_t *)w.VbfBuf.contents;
    int8_t *ki8 = (int8_t *)w.Ki8Buf.contents;
    uint8_t *vi4 = (uint8_t *)w.Vi4Buf.contents;
    float *ks = (float *)w.KSbuf.contents, *vs = (float *)w.VSbuf.contents, *vz = (float *)w.VZbuf.contents;
    uint16_t *bm = (uint16_t *)w.BMinMaxBuf.contents;
    float *bs = (float *)w.BScaleBuf.contents, *rm = (float *)w.RMidBuf.contents;

    for (uint32_t c = 0; c < 33u; ++c) {
        uint32_t tok0 = c * 32u, live = std::min(32u, 1037u - tok0);
        if (mode == 3u) { ks[c] = 1.0f; vs[c] = 1.0f / 15.0f; vz[c] = 0.0f; }
        double xmin[128], xmax[128];
        for (uint32_t d = 0; d < 128u; ++d) { xmin[d] = 1e300; xmax[d] = -1e300; }
        for (uint32_t t = 0; t < live; ++t) {
            uint32_t tok = tok0 + t;
            uint8_t q4[128];
            for (uint32_t d = 0; d < 128u; ++d) {
                int kv = keys[tok * 128u + d];
                float vf = (float)((tok + d) % 16u) / 15.0f;
                if (mode == 0u) { kbf[tok * 128u + d] = f32_to_bf16((float)kv); vbf[tok * 128u + d] = f32_to_bf16(vf); }
                else { ki8[tok * 128u + d] = (int8_t)kv; q4[d] = (uint8_t)((tok + d) % 16u); }
                xmin[d] = std::min(xmin[d], (double)kv); xmax[d] = std::max(xmax[d], (double)kv);
            }
            if (mode == 3u) pack_v_i4_split_half_k54(q4, &vi4[tok * 64u]);
        }
        double amax = 0.0;
        for (uint32_t d = 0; d < 128u; ++d) amax = std::max(amax, std::max(std::fabs(xmin[d]), std::fabs(xmax[d])));
        float bsc = fp32_scale_ceil_127_exact(amax);
        bs[c] = bsc;
        double mid[128];
        for (uint32_t d = 0; d < 128u; ++d) {
            int lo = std::max(-127, std::min(127, (int)std::floor(xmin[d] / (double)bsc)));
            int hi = std::max(-127, std::min(127, (int)std::ceil(xmax[d] / (double)bsc)));
            for (int p = 0; p < 4; ++p) {
                if ((double)lo * (double)bsc > xmin[d] && lo > -127) lo--;
                if ((double)hi * (double)bsc < xmax[d] && hi < 127) hi++;
            }
            bm[c * 128u + d] = (uint16_t)((uint8_t)(int8_t)lo) | ((uint16_t)((uint8_t)(int8_t)hi) << 8);
            mid[d] = 0.5 * ((double)lo + (double)hi) * (double)bsc;
        }
        double r2 = 0.0;
        for (uint32_t t = 0; t < live; ++t) {
            double d2 = 0.0;
            for (uint32_t d = 0; d < 128u; ++d) { double df = (double)keys[(tok0 + t) * 128u + d] - mid[d]; d2 += df * df; }
            r2 = std::max(r2, std::sqrt(d2));
        }
        rm[c] = std::nextafterf(ceil_f32(r2 * (1.0 + 1e-6)), std::numeric_limits<float>::infinity());
    }
    w.mac_seal = compute_v6_index_mac(w);
    return w;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <dory_l5_real_inputs.bin> <out_data_dir> [stage]\n", argv[0]);
            fprintf(stderr, "  stages: selftest | all | skewed_128k | aniso_128k | iso_8k | iso_32k | iso_128k |\n"
                            "          iso_256k | iso_512k_bf16 | iso_512k_q | dory_8k | dory_32k | dory_128k |\n"
                            "          dory_512k_bf16 | dory_512k_q | tail_cert | shared_fixture | joint_ablation\n");
            return 1;
        }
        std::string bundlePath = argv[1], outDir = argv[2], stage = (argc >= 4) ? argv[3] : "all";
        bool need_dory = (stage == "all" || stage == "selftest" || stage.rfind("dory_", 0) == 0 || stage == "joint_ablation");
        DoryRealBundle dory;
        if (need_dory) dory = load_dory_bundle(bundlePath);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        MTLCompileOptions *coptsSafe = [MTLCompileOptions new];
        coptsSafe.mathMode = MTLMathModeSafe;
        id<MTLLibrary> libSafe = [dev newLibraryWithSource:kV6Shaders options:coptsSafe error:&err];
        if (!libSafe) { fprintf(stderr, "Metal safe err: %s\n", [[err localizedDescription] UTF8String]); return 1; }
        id<MTLLibrary> libFast = [dev newLibraryWithSource:kV6Shaders options:nil error:&err];
        if (!libFast) { fprintf(stderr, "Metal fast err: %s\n", [[err localizedDescription] UTF8String]); return 1; }

        id<MTLComputePipelineState> pDenseG4   = makePSO(dev, libFast, @"dense_bf16_flash_gqa_g4");
        id<MTLComputePipelineState> pDenseG3   = makePSO(dev, libFast, @"dense_bf16_flash_gqa_g3");
        id<MTLComputePipelineState> pV6ScrG4   = makePSO(dev, libSafe, @"v6_screen_g4");
        id<MTLComputePipelineState> pV6ScrG3   = makePSO(dev, libSafe, @"v6_screen_g3");
        id<MTLComputePipelineState> pV6JntG4   = makePSO(dev, libSafe, @"v6_screen_g4_joint");
        id<MTLComputePipelineState> pV6JntG3   = makePSO(dev, libSafe, @"v6_screen_g3_joint");
        id<MTLComputePipelineState> pV51ScrG4  = makePSO(dev, libSafe, @"v51_screen_g4_ball");
        id<MTLComputePipelineState> pV51ScrG3  = makePSO(dev, libSafe, @"v51_screen_g3_ball");
        id<MTLComputePipelineState> pCmpBF16   = makePSO(dev, libSafe, @"v6_compact_bf16");
        id<MTLComputePipelineState> pCmpI8     = makePSO(dev, libSafe, @"v6_compact_int8");
        id<MTLComputePipelineState> pV6GBF16   = makePSO(dev, libFast, @"v6_gather_bf16");
        id<MTLComputePipelineState> pV6GI4     = makePSO(dev, libFast, @"v6_gather_int8k_int4v");
        id<MTLComputePipelineState> pV51GBF16  = makePSO(dev, libFast, @"v51_gather_bf16");
        id<MTLComputePipelineState> pV51GI4    = makePSO(dev, libFast, @"v51_gather_int8k_int4v");
        id<MTLComputePipelineState> pReduce    = makePSO(dev, libFast, @"v6_stage2_reduce");
        id<MTLComputePipelineState> pWarm      = makePSO(dev, libFast, @"p6_warmup_fma");

        m1max_sense_ctx_t *sense = m1max_sense_create();
        if (!sense) { fprintf(stderr, "Failed to init sense\n"); return 1; }

        const uint32_t MAX_C = 16384u, MAX_SPLITS = 64u, MAX_SSCR = 64u, DENSE_SPLITS = 128u;
        id<MTLBuffer> scratchBuf = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> UBbuf   = [dev newBufferWithLength:(size_t)32 * MAX_C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PAnc    = [dev newBufferWithLength:(size_t)32 * MAX_SSCR * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PPiv    = [dev newBufferWithLength:(size_t)32 * MAX_SSCR * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PMid    = [dev newBufferWithLength:(size_t)32 * MAX_SSCR * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PMPiv   = [dev newBufferWithLength:(size_t)32 * MAX_SSCR * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PPois   = [dev newBufferWithLength:(size_t)32 * MAX_SSCR * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> HBlks   = [dev newBufferWithLength:(size_t)32 * MAX_C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> HCnt    = [dev newBufferWithLength:(size_t)32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PivOut  = [dev newBufferWithLength:(size_t)32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PoisOut = [dev newBufferWithLength:(size_t)32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> AncOut  = [dev newBufferWithLength:(size_t)32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PartO   = [dev newBufferWithLength:(size_t)32 * DENSE_SPLITS * 128 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PartML  = [dev newBufferWithLength:(size_t)32 * DENSE_SPLITS * 8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> FinO    = [dev newBufferWithLength:(size_t)32 * 128 * 4 options:MTLResourceStorageModeShared];

        auto choose_s_scr = [](uint32_t C) -> uint32_t { return (C <= 32u) ? 1u : ((C <= 256u) ? 16u : ((C <= 4096u) ? 32u : 64u)); };
        auto choose_chunk_c = [](uint32_t C) -> uint32_t { return (C <= 256u) ? 4u : ((C <= 4096u) ? 8u : 16u); };
        auto choose_max_s = [&](uint32_t C) -> uint32_t {
            uint32_t chk = choose_chunk_c(C);
            return std::min(MAX_SPLITS, std::max(1u, (C + chk - 1u) / chk));
        };

        auto encode_dense = ^(id<MTLComputeCommandEncoder> e, const V6Workload &w, uint32_t len) {
            uint32_t nSp = std::max(1u, std::min(w.C, (w.C > 1024u) ? 128u : 64u));
            float sc = w.scale * 1.4426950408889634f;
            [e setComputePipelineState:(w.G == 4u ? pDenseG4 : pDenseG3)];
            [e setBuffer:w.Qbuf offset:0 atIndex:0]; [e setBuffer:w.KbfBuf offset:0 atIndex:1];
            [e setBuffer:w.VbfBuf offset:0 atIndex:2]; [e setBuffer:PartO offset:0 atIndex:3];
            [e setBuffer:PartML offset:0 atIndex:4]; [e setBytes:&w.Hkv length:4 atIndex:5];
            [e setBytes:&w.N length:4 atIndex:6]; [e setBytes:&len length:4 atIndex:7];
            [e setBytes:&nSp length:4 atIndex:8]; [e setBytes:&sc length:4 atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake(nSp, w.Hkv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            uint32_t one = 1u;
            [e setComputePipelineState:pReduce];
            [e setBuffer:PartO offset:0 atIndex:0]; [e setBuffer:PartML offset:0 atIndex:1];
            [e setBuffer:HCnt offset:0 atIndex:2]; [e setBuffer:FinO offset:0 atIndex:3];
            [e setBytes:&nSp length:4 atIndex:4]; [e setBytes:&one length:4 atIndex:5];
            [e setBytes:&nSp length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(w.Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto encode_v6_screen = ^(id<MTLComputeCommandEncoder> e, const V6Workload &w, uint32_t len, bool joint_lag) {
            uint32_t s_scr = choose_s_scr(w.C);
            id<MTLComputePipelineState> pso = joint_lag ? (w.G == 4u ? pV6JntG4 : pV6JntG3)
                                                        : (w.G == 4u ? pV6ScrG4 : pV6ScrG3);
            [e setComputePipelineState:pso];
            [e setBuffer:w.Qbuf offset:0 atIndex:0]; [e setBuffer:w.BMinMaxBuf offset:0 atIndex:1];
            [e setBuffer:w.BScaleBuf offset:0 atIndex:2]; [e setBuffer:w.RMidBuf offset:0 atIndex:3];
            [e setBuffer:UBbuf offset:0 atIndex:4]; [e setBuffer:PAnc offset:0 atIndex:5];
            [e setBuffer:PPiv offset:0 atIndex:6]; [e setBuffer:PMid offset:0 atIndex:7];
            [e setBuffer:PMPiv offset:0 atIndex:8]; [e setBuffer:PPois offset:0 atIndex:9];
            [e setBytes:&w.Hkv length:4 atIndex:10]; [e setBytes:&w.C length:4 atIndex:11];
            [e setBytes:&len length:4 atIndex:12]; [e setBytes:&s_scr length:4 atIndex:13];
            [e setBytes:&w.scale length:4 atIndex:14];
            [e dispatchThreadgroups:MTLSizeMake(s_scr, w.Hkv, 1) threadsPerThreadgroup:MTLSizeMake(w.G * 32u, 1, 1)];
        };

        auto encode_v51_screen = ^(id<MTLComputeCommandEncoder> e, const V6Workload &w, uint32_t len, uint32_t ma) {
            uint32_t s_scr = choose_s_scr(w.C);
            [e setComputePipelineState:(w.G == 4u ? pV51ScrG4 : pV51ScrG3)];
            [e setBuffer:w.Qbuf offset:0 atIndex:0]; [e setBuffer:w.MuV51Buf offset:0 atIndex:1];
            [e setBuffer:w.RadV51Buf offset:0 atIndex:2]; [e setBuffer:UBbuf offset:0 atIndex:3];
            [e setBuffer:PAnc offset:0 atIndex:4]; [e setBuffer:PPiv offset:0 atIndex:5];
            [e setBuffer:PPois offset:0 atIndex:6]; [e setBytes:&w.Hkv length:4 atIndex:7];
            [e setBytes:&w.N length:4 atIndex:8]; [e setBytes:&w.C length:4 atIndex:9];
            [e setBytes:&len length:4 atIndex:10]; [e setBytes:&s_scr length:4 atIndex:11];
            [e setBytes:&w.scale length:4 atIndex:12]; [e setBytes:&ma length:4 atIndex:13];
            [e dispatchThreadgroups:MTLSizeMake(s_scr, w.Hkv, 1) threadsPerThreadgroup:MTLSizeMake(w.G * 32u, 1, 1)];
        };

        auto encode_compact = ^(id<MTLComputeCommandEncoder> e, const V6Workload &w, uint32_t len, uint32_t exact_pivot) {
            uint32_t s_scr = choose_s_scr(w.C);
            [e setComputePipelineState:(w.mode == 0u ? pCmpBF16 : pCmpI8)];
            [e setBuffer:w.Qbuf offset:0 atIndex:0]; [e setBuffer:w.KbfBuf offset:0 atIndex:1];
            [e setBuffer:w.Ki8Buf offset:0 atIndex:2]; [e setBuffer:w.KSbuf offset:0 atIndex:3];
            [e setBuffer:UBbuf offset:0 atIndex:4]; [e setBuffer:PAnc offset:0 atIndex:5];
            [e setBuffer:PPiv offset:0 atIndex:6]; [e setBuffer:PMid offset:0 atIndex:7];
            [e setBuffer:PMPiv offset:0 atIndex:8]; [e setBuffer:PPois offset:0 atIndex:9];
            [e setBuffer:HBlks offset:0 atIndex:10]; [e setBuffer:HCnt offset:0 atIndex:11];
            [e setBuffer:PivOut offset:0 atIndex:12]; [e setBuffer:PoisOut offset:0 atIndex:13];
            [e setBuffer:AncOut offset:0 atIndex:14]; [e setBytes:&w.G length:4 atIndex:15];
            [e setBytes:&w.N length:4 atIndex:16]; [e setBytes:&w.C length:4 atIndex:17];
            [e setBytes:&len length:4 atIndex:18]; [e setBytes:&s_scr length:4 atIndex:19];
            [e setBytes:&w.scale length:4 atIndex:20]; [e setBytes:&w.margin length:4 atIndex:21];
            [e setBytes:&exact_pivot length:4 atIndex:22];
            [e dispatchThreadgroups:MTLSizeMake(w.Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto encode_gather = ^(id<MTLComputeCommandEncoder> e, const V6Workload &w, uint32_t len, bool is_v6) {
            uint32_t maxS = choose_max_s(w.C), chkC = choose_chunk_c(w.C);
            float sc = w.scale * 1.4426950408889634f;
            id<MTLComputePipelineState> pG = is_v6 ? (w.mode == 0u ? pV6GBF16 : pV6GI4)
                                                   : (w.mode == 0u ? pV51GBF16 : pV51GI4);
            [e setComputePipelineState:pG];
            [e setBuffer:w.Qbuf offset:0 atIndex:0]; [e setBuffer:w.KbfBuf offset:0 atIndex:1];
            [e setBuffer:w.VbfBuf offset:0 atIndex:2]; [e setBuffer:w.Ki8Buf offset:0 atIndex:3];
            [e setBuffer:w.KSbuf offset:0 atIndex:4]; [e setBuffer:w.Vi4Buf offset:0 atIndex:5];
            [e setBuffer:w.VSbuf offset:0 atIndex:6]; [e setBuffer:w.VZbuf offset:0 atIndex:7];
            [e setBuffer:w.BMinMaxBuf offset:0 atIndex:8]; [e setBuffer:w.BScaleBuf offset:0 atIndex:9];
            [e setBuffer:w.MuV51Buf offset:0 atIndex:10]; [e setBuffer:PivOut offset:0 atIndex:11];
            [e setBuffer:HBlks offset:0 atIndex:12]; [e setBuffer:HCnt offset:0 atIndex:13];
            [e setBuffer:PartO offset:0 atIndex:14]; [e setBuffer:PartML offset:0 atIndex:15];
            [e setBytes:&w.Hq length:4 atIndex:16]; [e setBytes:&w.G length:4 atIndex:17];
            [e setBytes:&w.N length:4 atIndex:18]; [e setBytes:&w.C length:4 atIndex:19];
            [e setBytes:&len length:4 atIndex:20]; [e setBytes:&maxS length:4 atIndex:21];
            [e setBytes:&chkC length:4 atIndex:22]; [e setBytes:&sc length:4 atIndex:23];
            [e dispatchThreadgroups:MTLSizeMake(w.Hq, maxS, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto encode_reduce = ^(id<MTLComputeCommandEncoder> e, const V6Workload &w) {
            uint32_t maxS = choose_max_s(w.C), chkC = choose_chunk_c(w.C), dyn = 0u;
            [e setComputePipelineState:pReduce];
            [e setBuffer:PartO offset:0 atIndex:0]; [e setBuffer:PartML offset:0 atIndex:1];
            [e setBuffer:HCnt offset:0 atIndex:2]; [e setBuffer:FinO offset:0 atIndex:3];
            [e setBytes:&maxS length:4 atIndex:4]; [e setBytes:&chkC length:4 atIndex:5];
            [e setBytes:&dyn length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(w.Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto encode_v6_full = ^(id<MTLComputeCommandEncoder> e, const V6Workload &w, uint32_t len, uint32_t ep, bool joint_lag) {
            encode_v6_screen(e, w, len, joint_lag);
            encode_compact(e, w, len, ep);
            encode_gather(e, w, len, true);
            encode_reduce(e, w);
        };
        auto encode_v51_full = ^(id<MTLComputeCommandEncoder> e, const V6Workload &w, uint32_t len, uint32_t ma) {
            encode_v51_screen(e, w, len, ma);
            encode_compact(e, w, len, 0u);
            encode_gather(e, w, len, false);
            encode_reduce(e, w);
        };

        // Shared fixture evaluator (144/144 masks across bf16/i8k_i4v x ModeA/ModeB x 9 lengths x 4 heads)
        auto run_shared_fixture_parity = [&](bool write_json) -> bool {
            const uint32_t lens[9] = {0u, 31u, 32u, 511u, 512u, 513u, 1024u, 1025u, 1037u};
            int matched = 0, total = 0; uint64_t total_viols = 0; double worst_err = 0.0;
            for (uint32_t mode : {0u, 3u}) {
                V6Workload wf = build_k58_shared_fixture(dev, mode);
                if (!verify_v6_index_mac(wf)) return false;
                for (uint32_t ep : {0u, 1u}) {
                    for (uint32_t len : lens) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        encode_v6_full(e, wf, len, ep, false);
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        V6AuditResult ar = audit_v6_fp64_parallel(wf, len, (const float *)UBbuf.contents,
                                                                  (const float *)AncOut.contents, (const uint32_t *)PivOut.contents);
                        total_viols += ar.viol_ub + ar.viol_anchor + ar.viol_tail + ar.viol_box_enclosure;
                        std::vector<double> rk = compute_fp64_ref_all_heads(wf, len, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                        bool bad = false;
                        double ek = max_abs_err_checked((const float *)FinO.contents, rk.data(), 4u * 128u, bad);
                        if (bad) return false;
                        worst_err = std::max(worst_err, ek);

                        uint32_t n_vis = (len + 31u) / 32u;
                        const uint32_t *hblks = (const uint32_t *)HBlks.contents, *hcnt = (const uint32_t *)HCnt.contents;
                        for (uint32_t h = 0; h < 4u; ++h) {
                            std::vector<uint32_t> expected;
                            for (uint32_t c = 0; c < n_vis; ++c) if (c % 4u == h) expected.push_back(c);
                            if (expected.empty()) for (uint32_t c = 0; c < n_vis; ++c) expected.push_back(c);
                            std::vector<uint32_t> got;
                            if (hcnt[h] != 0xFFFFFFFFu) {
                                for (uint32_t bi = 0; bi < hcnt[h]; ++bi) got.push_back(hblks[(size_t)h * wf.C + bi]);
                            }
                            total++;
                            if (got == expected) matched++;
                        }
                    }
                }
            }
            if (write_json) {
                std::ofstream jf(outDir + "/wdcsd_v6_shared_fixture_parity.json");
                jf << "{\n"
                   << "  \"fixture_source\": \"Moissanite-Labs/kernels#58 studies/wd-csd-box-gate/shared_fixture.py\",\n"
                   << "  \"fixture_sha256\": \"ff5ecfa0a403ca1c55207782d325777aaedc3056c261660dc5644cc3bb46754c\",\n"
                   << "  \"modes_tested\": [\"bf16_mode_a\", \"bf16_exactpivot\", \"int8k_int4v_mode_a\", \"int8k_int4v_exactpivot\"],\n"
                   << "  \"lengths\": [0, 31, 32, 511, 512, 513, 1024, 1025, 1037],\n"
                   << "  \"masks_matched\": " << matched << ",\n"
                   << "  \"masks_total\": " << total << ",\n"
                   << "  \"audit_violations\": " << total_viols << ",\n"
                   << "  \"max_linf_vs_fp64\": " << std::scientific << std::setprecision(4) << worst_err << ",\n"
                   << "  \"status\": \"" << ((matched == total && total_viols == 0) ? "PASS" : "FAIL") << "\"\n"
                   << "}\n";
            }
            return (matched == total && total_viols == 0 && worst_err <= 1e-4);
        };

        // ==================== Portable Selftest (closes ALL W6_V08 counterexamples!) ====================
        if (stage == "selftest") {
            uint8_t q4[128], packed[64];
            for (uint32_t d = 0; d < 128u; ++d) q4[d] = (uint8_t)((d * 7u + 3u) & 15u);
            pack_v_i4_split_half_k54(q4, packed);
            bool wire_ok = true;
            for (uint32_t j = 0; j < 64u; ++j)
                if ((packed[j] & 15u) != q4[j] || ((packed[j] >> 4) & 15u) != q4[j + 64u]) wire_ok = false;

            // Exact FP64 BScale witness (Codex Finding 4: 1.0 -> 0x3c010205, strictly 127*bs >= 1.0!)
            float bs1 = fp32_scale_ceil_127_exact(1.0);
            uint32_t bs1_bits = 0; std::memcpy(&bs1_bits, &bs1, 4);
            bool bscale_exact_ok = (127.0 * (double)bs1 >= 1.0) && (bs1_bits == 0x3c010205u);

            // Exact certificate overflow guard (Codex Finding 2: V=2^127, N=32 -> +Inf bound!)
            OutputCertBounds ovf_b = certify_output_bound_v6(128u, 32u, 32u, 1u, 1u, 4u, 1.0f, 20.0,
                                                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, std::ldexp(1.0, 127), std::ldexp(1.0, 127));
            bool cert_ovf_ok = std::isinf(ovf_b.stored_kept_bound_ftz) && std::isinf(ovf_b.total_bound_ftz);

            // Codex Finding 1a: 32 keys cycling 2^49 in dims 0..2, Q=2^49, scale=32, V=1 -> MUST return 1.0 (NOT 0.0)!
            bool ok_large_logit = false;
            {
                V6Workload wl = build_k58_shared_fixture(dev, 0u);
                wl.N = 32u; wl.C = 1u; wl.scale = 32.0f;
                float *qp = (float *)wl.Qbuf.contents; std::memset(qp, 0, 4 * 128 * 4);
                float big = std::ldexp(1.0f, 49);
                for (uint32_t h = 0; h < 4u; ++h) { qp[h*128u+0] = big; qp[h*128u+1] = big; qp[h*128u+2] = big; }
                uint16_t *kb = (uint16_t *)wl.KbfBuf.contents, *vb = (uint16_t *)wl.VbfBuf.contents;
                std::memset(kb, 0, 32 * 128 * 2);
                uint16_t big_bf = f32_to_bf16(big), one_bf = f32_to_bf16(1.0f);
                for (uint32_t t = 0; t < 32u; ++t) {
                    kb[t * 128u + (t % 3u)] = big_bf;
                    for (uint32_t d = 0; d < 128u; ++d) vb[t * 128u + d] = one_bf;
                }
                float bsc = fp32_scale_ceil_127_exact((double)big);
                ((float *)wl.BScaleBuf.contents)[0] = bsc;
                uint16_t *bm = (uint16_t *)wl.BMinMaxBuf.contents; std::memset(bm, 0, 128 * 2);
                for (uint32_t d = 0; d < 3u; ++d) bm[d] = (uint16_t)((uint8_t)0) | ((uint16_t)((uint8_t)127) << 8);
                ((float *)wl.RMidBuf.contents)[0] = ceil_f32((double)big * 2.0);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                encode_v6_full(e, wl, 32u, 1u, false); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                float got0 = ((const float *)FinO.contents)[0];
                ok_large_logit = std::isfinite(got0) && std::fabs(got0 - 1.0f) < 1e-4f;
            }

            // Codex Finding 1b: scale=2^45, huge negative keys causing UB overflow/NaN -> MUST return NaN (NOT 0.0)!
            bool ok_ovf_nan = false;
            {
                V6Workload wo = build_k58_shared_fixture(dev, 0u);
                wo.N = 32u; wo.C = 1u; wo.scale = std::ldexp(1.0f, 45);
                float *qp = (float *)wo.Qbuf.contents;
                for (uint32_t i = 0; i < 4u * 128u; ++i) qp[i] = std::ldexp(1.0f, 45);
                float bsc = fp32_scale_ceil_127_exact(std::ldexp(1.0, 45));
                ((float *)wo.BScaleBuf.contents)[0] = bsc;
                uint16_t *bm = (uint16_t *)wo.BMinMaxBuf.contents;
                for (uint32_t d = 0; d < 128u; ++d) bm[d] = (uint16_t)((uint8_t)(int8_t)-127) | ((uint16_t)((uint8_t)(int8_t)-127) << 8);
                ((float *)wo.RMidBuf.contents)[0] = std::ldexp(1.0f, 45);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                encode_v6_full(e, wo, 32u, 0u, false); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                ok_ovf_nan = (((const uint32_t *)HCnt.contents)[0] == 0xFFFFFFFFu && std::isnan(((const float *)FinO.contents)[0]));
            }

            // Main skewed tail + MAC 6-buffer tamper + DAZ negative subnormal margin + gather scale poison!
            V6Workload w = build_v6_workload(dev, 3, nullptr, 8205u, 3u, false, 0x607E5701ULL);
            bool mac_tamper_ok = verify_v6_index_mac(w);
            auto test_tamper = [&](id<MTLBuffer> buf) {
                uint8_t *p = (uint8_t *)buf.contents; p[0] ^= 0x01u;
                if (verify_v6_index_mac(w)) mac_tamper_ok = false;
                p[0] ^= 0x01u;
                if (!verify_v6_index_mac(w)) mac_tamper_ok = false;
            };
            test_tamper(w.KSbuf); test_tamper(w.VSbuf); test_tamper(w.VZbuf);
            test_tamper(w.BMinMaxBuf); test_tamper(w.BScaleBuf); test_tamper(w.RMidBuf);

            auto check_len = [&](uint32_t len, bool jlag) -> bool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                encode_v6_full(e, w, len, 1u, jlag); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                V6AuditResult ar = audit_v6_fp64_parallel(w, len, (const float *)UBbuf.contents,
                                                          (const float *)AncOut.contents, (const uint32_t *)PivOut.contents);
                std::vector<double> rk = compute_fp64_ref_all_heads(w, len, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                bool bad = false;
                double ek = max_abs_err_checked((const float *)FinO.contents, rk.data(), (size_t)w.Hq * 128u, bad);
                if (bad) return false;
                if (len == 0u) return (ek == 0.0 && ar.viol_ub == 0 && ar.viol_anchor == 0);
                return (ar.viol_ub == 0 && ar.viol_anchor == 0 && ar.viol_tail == 0 && ar.viol_box_enclosure == 0 &&
                        ar.min_anchor_slack >= 0.0 && ek > 0.0 && ek <= 1e-4);
            };
            bool ok_tail = check_len(8205u, false) && check_len(8205u, true);
            bool ok_part = check_len(4077u, false);
            bool ok_zero = check_len(0u, false);

            // Poison checks: margin = -2^-149 (Codex Finding 3!), BScale=0, non-pivot retained K_scale=NaN, Q=NaN!
            auto check_poison_head0 = [&]() -> bool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                encode_v6_full(e, w, 8205u, 1u, false); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                return std::isnan(((const float *)FinO.contents)[0]);
            };
            float orig_m = w.margin, orig_s = w.scale;
            // Negative subnormal margin = -2^-149 (0x80000001)!
            uint32_t neg_sub_bits = 0x80000001u; float neg_sub = 0.0f; std::memcpy(&neg_sub, &neg_sub_bits, 4);
            w.margin = neg_sub; bool ok_daz_m = check_poison_head0();
            w.margin = std::numeric_limits<float>::quiet_NaN(); bool ok_mnan = check_poison_head0();
            w.margin = orig_m;
            w.scale = 0.0f; bool ok_sz = check_poison_head0();
            w.scale = std::numeric_limits<float>::quiet_NaN(); bool ok_sn = check_poison_head0();
            w.scale = orig_s;
            // BScale = 0.0f poison test!
            float orig_bs0 = ((float *)w.BScaleBuf.contents)[0];
            ((float *)w.BScaleBuf.contents)[0] = 0.0f; bool ok_bsz = check_poison_head0();
            ((float *)w.BScaleBuf.contents)[0] = orig_bs0;
            // Non-pivot retained cluster K_scale = NaN poison test (Codex Finding 3)!
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                encode_v6_full(e, w, 8205u, 1u, false); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            uint32_t piv0 = ((const uint32_t *)PivOut.contents)[0];
            uint32_t cnt0 = ((const uint32_t *)HCnt.contents)[0];
            uint32_t target_blk = ((const uint32_t *)HBlks.contents)[0];
            for (uint32_t bi = 0; bi < cnt0; ++bi) {
                uint32_t b = ((const uint32_t *)HBlks.contents)[bi];
                if (b != piv0) { target_blk = b; break; }
            }
            float orig_ks = ((float *)w.KSbuf.contents)[target_blk];
            ((float *)w.KSbuf.contents)[target_blk] = std::numeric_limits<float>::quiet_NaN();
            bool ok_gather_ks = check_poison_head0();
            ((float *)w.KSbuf.contents)[target_blk] = orig_ks;

            bool ok_poison_all = (ok_daz_m && ok_mnan && ok_sz && ok_sn && ok_bsz && ok_gather_ks);
            bool ok_k58 = run_shared_fixture_parity(false);

            // Opus 5.6 B1 live Apple7 FTZ witness: subnormal Q=0x007FFFFF, K_scale=scale=2^50, K=+/-127, V=+/-1 (N=64)
            bool ok_subq_ftz = false;
            {
                V6Workload ws = build_k58_shared_fixture(dev, 3u);
                ws.N = 64u; ws.C = 2u; ws.scale = std::ldexp(1.0f, 50); ws.margin = 20.0f;
                uint32_t subq_bits = 0x007FFFFFu; float subq = 0.0f; std::memcpy(&subq, &subq_bits, 4);
                float *qp = (float *)ws.Qbuf.contents;
                for (uint32_t i = 0; i < 4u * 128u; ++i) qp[i] = subq;
                int8_t *ki8 = (int8_t *)ws.Ki8Buf.contents;
                uint8_t *vi4 = (uint8_t *)ws.Vi4Buf.contents;
                float *ks = (float *)ws.KSbuf.contents, *vs = (float *)ws.VSbuf.contents, *vz = (float *)ws.VZbuf.contents;
                uint16_t *bm = (uint16_t *)ws.BMinMaxBuf.contents;
                float *bs = (float *)ws.BScaleBuf.contents, *rm = (float *)ws.RMidBuf.contents;
                float ks_val = std::ldexp(1.0f, 50);
                float bsc_val = fp32_scale_ceil_127_exact(127.0 * (double)ks_val);
                uint8_t q4_p1[128], q4_m1[128];
                std::memset(q4_p1, 15, 128); std::memset(q4_m1, 0, 128);
                for (uint32_t c = 0; c < 2u; ++c) {
                    int8_t kv = (c == 0u) ? (int8_t)127 : (int8_t)-127;
                    ks[c] = ks_val; vs[c] = 2.0f / 15.0f; vz[c] = -1.0f;
                    bs[c] = bsc_val; rm[c] = 0.0f;
                    uint16_t bpair = (uint16_t)((uint8_t)kv) | ((uint16_t)((uint8_t)kv) << 8);
                    for (uint32_t d = 0; d < 128u; ++d) bm[c * 128u + d] = bpair;
                    for (uint32_t t = 0; t < 32u; ++t) {
                        uint32_t tok = c * 32u + t;
                        std::memset(&ki8[tok * 128u], (int)kv, 128u);
                        pack_v_i4_split_half_k54(c == 0u ? q4_p1 : q4_m1, &vi4[tok * 64u]);
                    }
                }
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                encode_v6_full(e, ws, 64u, 1u, false); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                std::vector<double> rk = compute_fp64_ref_all_heads(ws, 64u, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                bool bad = false;
                double ek = max_abs_err_checked((const float *)FinO.contents, rk.data(), 4u * 128u, bad);
                double q2 = std::sqrt(128.0) * (double)subq, q1 = 128.0 * (double)subq;
                double kinf = 127.0 * (double)ks_val, minf = 127.0 * (double)bsc_val;
                double kspan_inf = kinf + minf, kspan2 = std::sqrt(128.0) * kspan_inf;
                OutputCertBounds sb = certify_output_bound_v6(128u, 32u, 64u, 2u, choose_max_s(2u), choose_chunk_c(2u),
                                                              ws.scale, ws.margin, q2, q1, 0.0, 0.0, 0.0,
                                                              kspan2, kspan_inf, 1.0, 1.0);
                ok_subq_ftz = (!bad && ek > 2.0e-4 && ek <= sb.stored_kept_bound_ftz && std::isfinite(sb.stored_kept_bound_ftz));
            }

            printf("[SELFTEST v6 HAVE_M1MAX_SENSE=%d] wire=%d bscale_fp64=%d cert_ovf=%d large_logit=%d ovf_nan=%d mac_6t=%d tail_jlag=%d part=%d len0=%d daz_gather_pois=%d k58_144=%d subq_ftz=%d\n",
                   (int)HAVE_M1MAX_SENSE, (int)wire_ok, (int)bscale_exact_ok, (int)cert_ovf_ok,
                   (int)ok_large_logit, (int)ok_ovf_nan, (int)mac_tamper_ok, (int)ok_tail,
                   (int)ok_part, (int)ok_zero, (int)ok_poison_all, (int)ok_k58, (int)ok_subq_ftz);
            m1max_sense_destroy(sense);
            return (wire_ok && bscale_exact_ok && cert_ovf_ok && ok_large_logit && ok_ovf_nan &&
                    mac_tamper_ok && ok_tail && ok_part && ok_zero && ok_poison_all && ok_k58 && ok_subq_ftz) ? 0 : 1;
        }

        // ==================== Benchmark & Certificate Engine ====================
        auto open_csv = [](const std::string &path, const char *hdr, bool trunc) -> std::ofstream {
            bool need = trunc;
            if (!trunc) { std::ifstream chk(path); need = (!chk.good() || chk.peek() == std::ifstream::traits_type::eof()); }
            std::ofstream ofs(path, trunc ? std::ios::trunc : std::ios::app);
            if (need) ofs << hdr;
            return ofs;
        };
        const char *hdr =
            "workload,N,C,Hq,Hkv,G,version,kv_mode,anchor_mode,meta_bytes_per_cluster,"
            "e2e_gpu_us,e2e_min_us,e2e_p95_us,eager_inclusive_us,screen_us,compact_us,gather_us,reduce_us,stage_sum_us,"
            "speedup_vs_dense_bf16,speedup_vs_v51_same_kv,pruned_pct,active_clusters_total,avg_ub_slack,"
            "gfx_dcs_rd_mb,group13_slc_hit_rate,gpu_mj_per_decode,gpu_tok_per_joule,"
            "e2e_soc_mj_per_decode,e2e_soc_tok_per_joule,smc_phpc_w,smc_pmvr_w,smc_soc_compute_w,"
            "gpuph_weighted_mhz,gpuph_p6_locked,smc_fallback,cert_violations,"
            "linf_vs_stored_kept_fp64,stored_kept_bound_ftz,linf_vs_orig_dense_fp64,total_bound_ftz\n";

        bool tall = (stage == "all");
        std::ofstream f_csv = open_csv(outDir + "/wdcsd_v6_cross_silicon.csv", hdr, tall || stage == "skewed_128k");

        struct CertEntry {
            std::string name, version, kv_mode, anchor_mode;
            uint32_t Hq, Hkv, G, N, C, length, heads_checked;
            uint64_t total_hc, viol_ub, viol_anchor, viol_tail, viol_box_enclosure;
            double min_anchor_slack, pruned_pct, linf_kept, bound_kept_ftz, linf_orig, bound_tot_ftz, bound_tot_sm86;
        };
        std::vector<CertEntry> certs;

        auto compute_q_norms_max_all = [](const V6Workload &w, double &q2_mx, double &q1_mx) {
            q2_mx = 0.0; q1_mx = 0.0;
            const float *qp = (const float *)w.Qbuf.contents;
            for (uint32_t qh = 0; qh < w.Hq; ++qh) {
                double n2 = 0.0, n1 = 0.0;
                for (uint32_t d = 0; d < w.D; ++d) { double v = (double)qp[(size_t)qh * w.D + d]; n2 += v*v; n1 += std::fabs(v); }
                q2_mx = std::max(q2_mx, std::sqrt(n2)); q1_mx = std::max(q1_mx, n1);
            }
        };

        auto lookup_dense_us = [&](const std::string &wl, uint32_t N) -> double {
            f_csv.flush();
            std::ifstream f(outDir + "/wdcsd_v6_cross_silicon.csv");
            std::string line;
            while (std::getline(f, line)) {
                if (line.rfind(wl + "," + std::to_string(N) + ",", 0) == 0 && line.find(",dense_bf16,") != std::string::npos) {
                    std::vector<std::string> cols; size_t pos = 0;
                    while (true) { size_t nxt = line.find(',', pos); if (nxt == std::string::npos) { cols.push_back(line.substr(pos)); break; } cols.push_back(line.substr(pos, nxt - pos)); pos = nxt + 1; }
                    if (cols.size() > 11) return std::stod(cols[10]);
                }
            }
            return 0.0;
        };

        auto eval_suite = [&](int kind, const std::string &wl, uint32_t N, uint64_t seed,
                              int phase_mask, bool include_mode_a, bool include_v51_bf16, double dense_override) {
            double dense_us = dense_override;

            if (phase_mask & 1) @autoreleasepool {
                V6Workload wbf = build_v6_workload(dev, kind, kind == 1 ? &dory : nullptr, N, 0u, include_v51_bf16, seed);
                if (!verify_v6_index_mac(wbf)) { fprintf(stderr, "FATAL: MAC fail bf16 %s N=%u\n", wl.c_str(), N); std::exit(5); }
                const V6Workload *wp = &wbf;
                double q2m = 0.0, q1m = 0.0; compute_q_norms_max_all(wbf, q2m, q1m);
                OutputCertBounds cbnd = certify_output_bound_v6(128u, 32u, N, wbf.C, choose_max_s(wbf.C), choose_chunk_c(wbf.C),
                                                                wbf.scale, wbf.margin, q2m, q1m, 0.0, 0.0, 0.0,
                                                                wbf.k_span2_global, wbf.k_span_inf_global, wbf.v_ref_inf, wbf.v_stored_inf);
                {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_dense(e, wbf, N); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                bool bad = false;
                double err_d = max_abs_err_checked((const float *)FinO.contents, wbf.ref_orig_all_fp64.data(), (size_t)wbf.Hq * 128u, bad);
                if (bad || err_d <= 0.0 || err_d > cbnd.stored_kept_bound_ftz) { fprintf(stderr, "FATAL: dense err %.2e\n", err_d); std::exit(4); }
                GpuBenchResult bd = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, ^(id<MTLComputeCommandEncoder> e) { encode_dense(e, *wp, N); });
                double t_egr = time_eager_single_cb_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_dense(e, *wp, N); });
                dense_us = bd.med_us;
                printf("  [V6] %-21s N=%6u dense_bf16          | %7.1fus (egr=%7.1f, 1.00x) | DCS=%6.1fMB GPU=%6.2fmJ SoC=%6.2fmJ P6=%d\n",
                       wl.c_str(), N, bd.med_us, t_egr, bd.gfx_dcs_rd_mb, bd.gpu_mj, bd.e2e_soc_mj, bd.gpuph_p6_locked);
                f_csv << wl << "," << N << "," << wbf.C << "," << wbf.Hq << "," << wbf.Hkv << "," << wbf.G
                      << ",dense_bf16,bf16,dense,0," << std::fixed << std::setprecision(2)
                      << bd.med_us << "," << bd.min_us << "," << bd.p95_us << "," << t_egr
                      << ",0.00,0.00," << bd.med_us << ",0.00," << bd.med_us << ",1.00,1.00,0.00," << (wbf.Hq * wbf.C) << ",0.0000,"
                      << std::setprecision(3) << bd.gfx_dcs_rd_mb << "," << std::setprecision(4) << bd.group13_slc_hit << ","
                      << bd.gpu_mj << "," << std::setprecision(1) << bd.gpu_tok_per_j << ","
                      << std::setprecision(4) << bd.e2e_soc_mj << "," << std::setprecision(1) << bd.e2e_soc_tpj << ","
                      << std::setprecision(2) << bd.smc_phpc_w << "," << bd.smc_pmvr_w << "," << bd.smc_soc_w << ","
                      << std::setprecision(1) << bd.gpuph_mhz << "," << bd.gpuph_p6_locked << "," << bd.smc_fallback << ",0,"
                      << std::scientific << std::setprecision(4) << err_d << "," << cbnd.stored_kept_bound_ftz << ","
                      << err_d << "," << cbnd.total_bound_ftz << "\n";
                f_csv.flush();

                double v51_bf_us = 0.0;
                if (include_v51_bf16) {
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        encode_v51_full(e, wbf, N, 1u); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    std::vector<double> rk = compute_fp64_ref_all_heads(wbf, N, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                    bool b1 = false, b2 = false;
                    double ek = max_abs_err_checked((const float *)FinO.contents, rk.data(), (size_t)wbf.Hq * 128u, b1);
                    double eo = max_abs_err_checked((const float *)FinO.contents, wbf.ref_orig_all_fp64.data(), (size_t)wbf.Hq * 128u, b2);
                    if (b1 || b2 || ek <= 0.0 || ek > cbnd.stored_kept_bound_ftz || eo > cbnd.total_bound_ftz) { fprintf(stderr, "FATAL: v51 bf16 err\n"); std::exit(3); }
                    uint64_t act = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                    for (uint32_t qh = 0; qh < wbf.Hq; ++qh) act += hcp[qh];
                    double prn = (1.0 - (double)act / (double)(wbf.Hq * wbf.C)) * 100.0;
                    GpuBenchResult bm = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, ^(id<MTLComputeCommandEncoder> e) { encode_v51_full(e, *wp, N, 1u); });
                    v51_bf_us = bm.med_us;
                    double te = time_eager_single_cb_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_full(e, *wp, N, 1u); });
                    double ts = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_screen(e, *wp, N, 1u); });
                    double tc = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_compact(e, *wp, N, 0u); });
                    double tg = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_gather(e, *wp, N, false); });
                    double tr = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_reduce(e, *wp); });
                    printf("  [V6] %-21s N=%6u v51_bf16_mode_b     | %7.1fus (%4.2fx d, 1.00x v51) prn=%5.1f%% | DCS=%6.1fMB GPU=%6.2fmJ SoC=%6.2fmJ P6=%d\n",
                           wl.c_str(), N, bm.med_us, dense_us / bm.med_us, prn, bm.gfx_dcs_rd_mb, bm.gpu_mj, bm.e2e_soc_mj, bm.gpuph_p6_locked);
                    f_csv << wl << "," << N << "," << wbf.C << "," << wbf.Hq << "," << wbf.Hkv << "," << wbf.G
                          << ",v51_metal,bf16,mode_b_lomean,260," << std::fixed << std::setprecision(2)
                          << bm.med_us << "," << bm.min_us << "," << bm.p95_us << "," << te << ","
                          << ts << "," << tc << "," << tg << "," << tr << "," << (ts+tc+tg+tr) << ","
                          << (dense_us / bm.med_us) << ",1.00," << prn << "," << act << ",0.0000,"
                          << std::setprecision(3) << bm.gfx_dcs_rd_mb << "," << std::setprecision(4) << bm.group13_slc_hit << ","
                          << bm.gpu_mj << "," << std::setprecision(1) << bm.gpu_tok_per_j << ","
                          << std::setprecision(4) << bm.e2e_soc_mj << "," << std::setprecision(1) << bm.e2e_soc_tpj << ","
                          << std::setprecision(2) << bm.smc_phpc_w << "," << bm.smc_pmvr_w << "," << bm.smc_soc_w << ","
                          << std::setprecision(1) << bm.gpuph_mhz << "," << bm.gpuph_p6_locked << "," << bm.smc_fallback << ",0,"
                          << std::scientific << std::setprecision(4) << ek << "," << cbnd.stored_kept_bound_ftz << ","
                          << eo << "," << cbnd.total_bound_ftz << "\n";
                    f_csv.flush();
                }

                {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_v6_full(e, wbf, N, 1u, false); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                V6AuditResult ar = audit_v6_fp64_parallel(wbf, N, (const float *)UBbuf.contents,
                                                          (const float *)AncOut.contents, (const uint32_t *)PivOut.contents);
                std::vector<double> rk = compute_fp64_ref_all_heads(wbf, N, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                bool b1 = false, b2 = false;
                double ek = max_abs_err_checked((const float *)FinO.contents, rk.data(), (size_t)wbf.Hq * 128u, b1);
                double eo = max_abs_err_checked((const float *)FinO.contents, wbf.ref_orig_all_fp64.data(), (size_t)wbf.Hq * 128u, b2);
                uint64_t act = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                for (uint32_t qh = 0; qh < wbf.Hq; ++qh) act += hcp[qh];
                double prn = (1.0 - (double)act / (double)(wbf.Hq * wbf.C)) * 100.0;
                if (b1 || b2 || ar.viol_ub || ar.viol_anchor || ar.viol_box_enclosure || ar.min_anchor_slack < 0.0 ||
                    ek <= 0.0 || ek > cbnd.stored_kept_bound_ftz || eo > cbnd.total_bound_ftz) {
                    fprintf(stderr, "FATAL: v6 bf16 audit fail %s N=%u v=(%llu,%llu,%llu) ek=%.2e eo=%.2e\n",
                            wl.c_str(), N, (unsigned long long)ar.viol_ub, (unsigned long long)ar.viol_anchor,
                            (unsigned long long)ar.viol_box_enclosure, ek, eo);
                    std::exit(3);
                }
                GpuBenchResult bm = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, ^(id<MTLComputeCommandEncoder> e) { encode_v6_full(e, *wp, N, 1u, false); });
                double te = time_eager_single_cb_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v6_full(e, *wp, N, 1u, false); });
                double ts = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v6_screen(e, *wp, N, false); });
                double tc = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_compact(e, *wp, N, 1u); });
                double tg = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_gather(e, *wp, N, true); });
                double tr = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_reduce(e, *wp); });
                double sp_v51 = (v51_bf_us > 0.0) ? (v51_bf_us / bm.med_us) : 1.0;
                printf("  [V6] %-21s N=%6u v6_bf16_exactpiv    | %7.1fus (%4.2fx d, %5.2fx v51) prn=%5.1f%% [s=%.0f c=%.0f g=%.0f r=%.0f] | DCS=%6.1fMB GPU=%5.2fmJ SoC=%6.2fmJ P6=%d\n",
                       wl.c_str(), N, bm.med_us, dense_us / bm.med_us, sp_v51, prn, ts, tc, tg, tr,
                       bm.gfx_dcs_rd_mb, bm.gpu_mj, bm.e2e_soc_mj, bm.gpuph_p6_locked);
                f_csv << wl << "," << N << "," << wbf.C << "," << wbf.Hq << "," << wbf.Hkv << "," << wbf.G
                      << ",v6_metal,bf16,mode_b_exactpivot,264," << std::fixed << std::setprecision(2)
                      << bm.med_us << "," << bm.min_us << "," << bm.p95_us << "," << te << ","
                      << ts << "," << tc << "," << tg << "," << tr << "," << (ts+tc+tg+tr) << ","
                      << (dense_us / bm.med_us) << "," << sp_v51 << "," << prn << "," << act << ","
                      << std::setprecision(4) << ar.avg_ub_slack << ","
                      << std::setprecision(3) << bm.gfx_dcs_rd_mb << "," << std::setprecision(4) << bm.group13_slc_hit << ","
                      << bm.gpu_mj << "," << std::setprecision(1) << bm.gpu_tok_per_j << ","
                      << std::setprecision(4) << bm.e2e_soc_mj << "," << std::setprecision(1) << bm.e2e_soc_tpj << ","
                      << std::setprecision(2) << bm.smc_phpc_w << "," << bm.smc_pmvr_w << "," << bm.smc_soc_w << ","
                      << std::setprecision(1) << bm.gpuph_mhz << "," << bm.gpuph_p6_locked << "," << bm.smc_fallback << ",0,"
                      << std::scientific << std::setprecision(4) << ek << "," << cbnd.stored_kept_bound_ftz << ","
                      << eo << "," << cbnd.total_bound_ftz << "\n";
                f_csv.flush();
                certs.push_back({wl + "_N" + std::to_string(N) + "_v6_bf16", "v6_metal", "bf16", "mode_b_exactpivot",
                                 wbf.Hq, wbf.Hkv, wbf.G, N, wbf.C, N, wbf.Hq, ar.total_hc, ar.viol_ub, ar.viol_anchor,
                                 ar.viol_tail, ar.viol_box_enclosure, ar.min_anchor_slack, prn,
                                 ek, cbnd.stored_kept_bound_ftz, eo, cbnd.total_bound_ftz, cbnd.total_bound_sm86});
            }

            if (phase_mask & 2) @autoreleasepool {
                V6Workload wq = build_v6_workload(dev, kind, kind == 1 ? &dory : nullptr, N, 3u, true, seed);
                if (!verify_v6_index_mac(wq)) { fprintf(stderr, "FATAL: MAC fail q %s N=%u\n", wl.c_str(), N); std::exit(5); }
                const V6Workload *wp = &wq;
                double q2m = 0.0, q1m = 0.0; compute_q_norms_max_all(wq, q2m, q1m);
                OutputCertBounds cbnd = certify_output_bound_v6(128u, 32u, N, wq.C, choose_max_s(wq.C), choose_chunk_c(wq.C),
                                                                wq.scale, wq.margin, q2m, q1m,
                                                                wq.delta_k2_max, wq.delta_kinf_max, wq.delta_v_max,
                                                                wq.k_span2_global, wq.k_span_inf_global, wq.v_ref_inf, wq.v_stored_inf);

                double v51_q_us = 0.0;
                {
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        encode_v51_full(e, wq, N, 1u); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    std::vector<double> rk = compute_fp64_ref_all_heads(wq, N, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                    bool b1 = false, b2 = false;
                    double ek = max_abs_err_checked((const float *)FinO.contents, rk.data(), (size_t)wq.Hq * 128u, b1);
                    double eo = max_abs_err_checked((const float *)FinO.contents, wq.ref_orig_all_fp64.data(), (size_t)wq.Hq * 128u, b2);
                    if (b1 || b2 || ek <= 0.0 || ek > cbnd.stored_kept_bound_ftz || eo > cbnd.total_bound_ftz) { fprintf(stderr, "FATAL: v51 q err\n"); std::exit(3); }
                    uint64_t act = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                    for (uint32_t qh = 0; qh < wq.Hq; ++qh) act += hcp[qh];
                    double prn = (1.0 - (double)act / (double)(wq.Hq * wq.C)) * 100.0;
                    GpuBenchResult bm = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, ^(id<MTLComputeCommandEncoder> e) { encode_v51_full(e, *wp, N, 1u); });
                    v51_q_us = bm.med_us;
                    double te = time_eager_single_cb_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_full(e, *wp, N, 1u); });
                    double ts = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_screen(e, *wp, N, 1u); });
                    double tc = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_compact(e, *wp, N, 0u); });
                    double tg = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_gather(e, *wp, N, false); });
                    double tr = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_reduce(e, *wp); });
                    printf("  [V6] %-21s N=%6u v51_i8k_i4v_mode_b  | %7.1fus (%4.2fx d, 1.00x v51) prn=%5.1f%% | DCS=%6.1fMB GPU=%5.2fmJ SoC=%6.2fmJ P6=%d\n",
                           wl.c_str(), N, bm.med_us, dense_us / bm.med_us, prn, bm.gfx_dcs_rd_mb, bm.gpu_mj, bm.e2e_soc_mj, bm.gpuph_p6_locked);
                    f_csv << wl << "," << N << "," << wq.C << "," << wq.Hq << "," << wq.Hkv << "," << wq.G
                          << ",v51_metal,int8k_int4v,mode_b_lomean,260," << std::fixed << std::setprecision(2)
                          << bm.med_us << "," << bm.min_us << "," << bm.p95_us << "," << te << ","
                          << ts << "," << tc << "," << tg << "," << tr << "," << (ts+tc+tg+tr) << ","
                          << (dense_us / bm.med_us) << ",1.00," << prn << "," << act << ",0.0000,"
                          << std::setprecision(3) << bm.gfx_dcs_rd_mb << "," << std::setprecision(4) << bm.group13_slc_hit << ","
                          << bm.gpu_mj << "," << std::setprecision(1) << bm.gpu_tok_per_j << ","
                          << std::setprecision(4) << bm.e2e_soc_mj << "," << std::setprecision(1) << bm.e2e_soc_tpj << ","
                          << std::setprecision(2) << bm.smc_phpc_w << "," << bm.smc_pmvr_w << "," << bm.smc_soc_w << ","
                          << std::setprecision(1) << bm.gpuph_mhz << "," << bm.gpuph_p6_locked << "," << bm.smc_fallback << ",0,"
                          << std::scientific << std::setprecision(4) << ek << "," << cbnd.stored_kept_bound_ftz << ","
                          << eo << "," << cbnd.total_bound_ftz << "\n";
                    f_csv.flush();
                }

                std::vector<uint32_t> eps = include_mode_a ? std::vector<uint32_t>{0u, 1u} : std::vector<uint32_t>{1u};
                for (uint32_t ep : eps) {
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        encode_v6_full(e, wq, N, ep, false); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    V6AuditResult ar = audit_v6_fp64_parallel(wq, N, (const float *)UBbuf.contents,
                                                              (const float *)AncOut.contents, (const uint32_t *)PivOut.contents);
                    std::vector<double> rk = compute_fp64_ref_all_heads(wq, N, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                    bool b1 = false, b2 = false;
                    double ek = max_abs_err_checked((const float *)FinO.contents, rk.data(), (size_t)wq.Hq * 128u, b1);
                    double eo = max_abs_err_checked((const float *)FinO.contents, wq.ref_orig_all_fp64.data(), (size_t)wq.Hq * 128u, b2);
                    uint64_t act = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                    for (uint32_t qh = 0; qh < wq.Hq; ++qh) act += hcp[qh];
                    double prn = (1.0 - (double)act / (double)(wq.Hq * wq.C)) * 100.0;
                    if (b1 || b2 || ar.viol_ub || ar.viol_anchor || ar.viol_box_enclosure || ar.min_anchor_slack < 0.0 ||
                        ek <= 0.0 || ek > cbnd.stored_kept_bound_ftz || eo > cbnd.total_bound_ftz) {
                        fprintf(stderr, "FATAL: v6 i8k_i4v audit fail %s N=%u ep=%u v=(%llu,%llu,%llu) ek=%.2e eo=%.2e\n",
                                wl.c_str(), N, ep, (unsigned long long)ar.viol_ub, (unsigned long long)ar.viol_anchor,
                                (unsigned long long)ar.viol_box_enclosure, ek, eo);
                        std::exit(3);
                    }
                    GpuBenchResult bm = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, ^(id<MTLComputeCommandEncoder> e) { encode_v6_full(e, *wp, N, ep, false); });
                    double te = time_eager_single_cb_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v6_full(e, *wp, N, ep, false); });
                    double ts = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v6_screen(e, *wp, N, false); });
                    double tc = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_compact(e, *wp, N, ep); });
                    double tg = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_gather(e, *wp, N, true); });
                    double tr = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_reduce(e, *wp); });
                    const char *am = ep ? "mode_b_exactpivot" : "mode_a_lomin";
                    printf("  [V6] %-21s N=%6u v6_i8k_i4v_%-8s | %7.1fus (%4.2fx d, %5.2fx v51) prn=%5.1f%% [s=%.0f c=%.0f g=%.0f r=%.0f] | DCS=%6.1fMB GPU=%5.2fmJ SoC=%6.2fmJ P6=%d\n",
                           wl.c_str(), N, ep ? "exactpiv" : "mode_a", bm.med_us, dense_us / bm.med_us, v51_q_us / bm.med_us,
                           prn, ts, tc, tg, tr, bm.gfx_dcs_rd_mb, bm.gpu_mj, bm.e2e_soc_mj, bm.gpuph_p6_locked);
                    f_csv << wl << "," << N << "," << wq.C << "," << wq.Hq << "," << wq.Hkv << "," << wq.G
                          << ",v6_metal,int8k_int4v," << am << ",264," << std::fixed << std::setprecision(2)
                          << bm.med_us << "," << bm.min_us << "," << bm.p95_us << "," << te << ","
                          << ts << "," << tc << "," << tg << "," << tr << "," << (ts+tc+tg+tr) << ","
                          << (dense_us / bm.med_us) << "," << (v51_q_us / bm.med_us) << "," << prn << "," << act << ","
                          << std::setprecision(4) << ar.avg_ub_slack << ","
                          << std::setprecision(3) << bm.gfx_dcs_rd_mb << "," << std::setprecision(4) << bm.group13_slc_hit << ","
                          << bm.gpu_mj << "," << std::setprecision(1) << bm.gpu_tok_per_j << ","
                          << std::setprecision(4) << bm.e2e_soc_mj << "," << std::setprecision(1) << bm.e2e_soc_tpj << ","
                          << std::setprecision(2) << bm.smc_phpc_w << "," << bm.smc_pmvr_w << "," << bm.smc_soc_w << ","
                          << std::setprecision(1) << bm.gpuph_mhz << "," << bm.gpuph_p6_locked << "," << bm.smc_fallback << ",0,"
                          << std::scientific << std::setprecision(4) << ek << "," << cbnd.stored_kept_bound_ftz << ","
                          << eo << "," << cbnd.total_bound_ftz << "\n";
                    f_csv.flush();
                    if (ep == 1u) {
                        certs.push_back({wl + "_N" + std::to_string(N) + "_v6_int8k_int4v", "v6_metal", "int8k_int4v", am,
                                         wq.Hq, wq.Hkv, wq.G, N, wq.C, N, wq.Hq, ar.total_hc, ar.viol_ub, ar.viol_anchor,
                                         ar.viol_tail, ar.viol_box_enclosure, ar.min_anchor_slack, prn,
                                         ek, cbnd.stored_kept_bound_ftz, eo, cbnd.total_bound_ftz, cbnd.total_bound_sm86});
                    }
                }
            }
        };

        // Astra Zero-Metadata Joint Ball-Box Lagrangian Ablation (0 B extra metadata!)
        auto run_joint_lagrangian_ablation = [&]() {
            std::ofstream fj(outDir + "/wdcsd_v6_joint_lagrangian_ablation.csv", std::ios::trunc);
            fj << "workload,N,bound_variant,pruned_pct,active_clusters_total,survivor_reduction_pct,"
               << "avg_ub_slack,screen_us,e2e_gpu_us,gpu_mj_per_decode,e2e_soc_mj_per_decode,"
               << "gpuph_p6_locked,cert_violations,linf_vs_stored_kept_fp64\n";
            struct RegSpec { int kind; const char *name; uint64_t seed; };
            RegSpec regs[4] = {
                {3, "onesided_skewed",     0x56010001ULL},
                {2, "anisotropic_outlier", 0x56020001ULL},
                {0, "isotropic_passkey",   0x56000004ULL},
                {1, "dory_l5_real",        0xD0610003ULL},
            };
            for (const auto &rs : regs) {
                @autoreleasepool {
                    V6Workload wq = build_v6_workload(dev, rs.kind, rs.kind == 1 ? &dory : nullptr, 131072u, 3u, false, rs.seed);
                    if (!verify_v6_index_mac(wq)) { fprintf(stderr, "FATAL: MAC fail joint %s\n", rs.name); std::exit(5); }
                    const V6Workload *wp = &wq;
                    uint64_t base_act = 0;
                    for (int jv = 0; jv <= 1; ++jv) {
                        bool jlag = (jv == 1);
                        {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                            encode_v6_full(e, wq, 131072u, 1u, jlag); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }
                        V6AuditResult ar = audit_v6_fp64_parallel(wq, 131072u, (const float *)UBbuf.contents,
                                                                  (const float *)AncOut.contents, (const uint32_t *)PivOut.contents);
                        std::vector<double> rk = compute_fp64_ref_all_heads(wq, 131072u, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                        bool bad = false;
                        double ek = max_abs_err_checked((const float *)FinO.contents, rk.data(), (size_t)wq.Hq * 128u, bad);
                        if (bad || ar.viol_ub || ar.viol_anchor || ar.viol_box_enclosure) {
                            fprintf(stderr, "FATAL: joint_lagrangian audit fail %s jv=%d\n", rs.name, jv);
                            std::exit(3);
                        }
                        uint64_t act = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                        for (uint32_t qh = 0; qh < wq.Hq; ++qh) act += hcp[qh];
                        if (jv == 0) base_act = act;
                        double red_pct = (base_act > 0) ? (100.0 * (double)((int64_t)base_act - (int64_t)act) / (double)base_act) : 0.0;
                        double prn = (1.0 - (double)act / (double)(wq.Hq * wq.C)) * 100.0;
                        GpuBenchResult bm = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf,
                                                             ^(id<MTLComputeCommandEncoder> e) { encode_v6_full(e, *wp, 131072u, 1u, jlag); });
                        double ts = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v6_screen(e, *wp, 131072u, jlag); });
                        printf("  [JLAG] %-20s %-18s | act=%6llu (%+5.2f%%) slack=%6.3f | scr=%5.1f e2e=%6.1fus | GPU=%5.2fmJ SoC=%6.2fmJ P6=%d\n",
                               rs.name, jlag ? "v6_joint_lagrangian" : "v6_min_ball_box",
                               (unsigned long long)act, -red_pct, ar.avg_ub_slack, ts, bm.med_us, bm.gpu_mj, bm.e2e_soc_mj, bm.gpuph_p6_locked);
                        fj << rs.name << ",131072," << (jlag ? "v6_joint_lagrangian" : "v6_min_ball_box") << ","
                           << std::fixed << std::setprecision(3) << prn << "," << act << ","
                           << std::setprecision(2) << red_pct << "," << std::setprecision(4) << ar.avg_ub_slack << ","
                           << std::setprecision(2) << ts << "," << bm.med_us << ","
                           << std::setprecision(4) << bm.gpu_mj << "," << bm.e2e_soc_mj << ","
                           << bm.gpuph_p6_locked << ",0," << std::scientific << std::setprecision(4) << ek << "\n";
                        fj.flush();
                    }
                }
            }
        };

        // ---- Stage Dispatcher ----
        if (tall || stage == "skewed_128k")    eval_suite(3, "onesided_skewed",     131072u, 0x56010001ULL, 3, true,  true,  0.0);
        if (tall || stage == "aniso_128k")     eval_suite(2, "anisotropic_outlier", 131072u, 0x56020001ULL, 3, true,  true,  0.0);
        if (tall || stage == "iso_8k")         eval_suite(0, "isotropic_passkey",     8192u, 0x56000001ULL, 3, false, false, 0.0);
        if (tall || stage == "iso_32k")        eval_suite(0, "isotropic_passkey",    32768u, 0x56000002ULL, 3, false, false, 0.0);
        if (tall || stage == "iso_128k")       eval_suite(0, "isotropic_passkey",   131072u, 0x56000004ULL, 3, false, true,  0.0);
        if (tall || stage == "iso_256k")       eval_suite(0, "isotropic_passkey",   262144u, 0x56000005ULL, 3, false, false, 0.0);
        if (tall || stage == "iso_512k_bf16")  eval_suite(0, "isotropic_passkey",   524288u, 0x56000006ULL, 1, false, false, 0.0);
        if (tall || stage == "iso_512k_q")     eval_suite(0, "isotropic_passkey",   524288u, 0x56000006ULL, 2, false, false, lookup_dense_us("isotropic_passkey", 524288u));

        if (tall || stage == "dory_8k")        eval_suite(1, "dory_l5_real",          8192u, 0xD0610001ULL, 3, false, true,  0.0);
        if (tall || stage == "dory_32k")       eval_suite(1, "dory_l5_real",         32768u, 0xD0610002ULL, 3, false, false, 0.0);
        if (tall || stage == "dory_128k")      eval_suite(1, "dory_l5_real",        131072u, 0xD0610003ULL, 3, false, false, 0.0);
        if (tall || stage == "dory_512k_bf16") eval_suite(1, "dory_l5_real",        524288u, 0xD0610004ULL, 1, false, false, 0.0);
        if (tall || stage == "dory_512k_q")    eval_suite(1, "dory_l5_real",        524288u, 0xD0610004ULL, 2, false, false, lookup_dense_us("dory_l5_real", 524288u));

        if (tall || stage == "shared_fixture") {
            if (!run_shared_fixture_parity(true)) { fprintf(stderr, "FATAL: shared_fixture 144/144 parity failed\n"); std::exit(8); }
            printf("  [K58] shared_fixture_parity: 144/144 masks exact, 0 violations\n");
        }
        if (tall || stage == "joint_ablation") {
            run_joint_lagrangian_ablation();
        }
        if (tall || stage == "tail_cert") {
            V6Workload wt = build_v6_workload(dev, 3, nullptr, 8205u, 3u, false, 0x607E5701ULL);
            V6Workload wt_bf = build_v6_workload(dev, 3, nullptr, 8205u, 0u, false, 0x607E5701ULL);
            if (!verify_v6_index_mac(wt) || !verify_v6_index_mac(wt_bf)) { fprintf(stderr, "FATAL: tail MAC fail\n"); std::exit(5); }
            for (uint32_t len : {8205u, 4077u}) {
                {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_v6_full(e, wt, len, 1u, false); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                V6AuditResult ar = audit_v6_fp64_parallel(wt, len, (const float *)UBbuf.contents,
                                                          (const float *)AncOut.contents, (const uint32_t *)PivOut.contents);
                std::vector<double> rk = compute_fp64_ref_all_heads(wt, len, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                std::vector<double> ro = compute_fp64_ref_all_heads(wt_bf, len, nullptr, nullptr);
                bool b1 = false, b2 = false;
                double ek = max_abs_err_checked((const float *)FinO.contents, rk.data(), (size_t)wt.Hq * 128u, b1);
                double eo = max_abs_err_checked((const float *)FinO.contents, ro.data(), (size_t)wt.Hq * 128u, b2);
                double q2m = 0.0, q1m = 0.0; compute_q_norms_max_all(wt, q2m, q1m);
                OutputCertBounds cbnd = certify_output_bound_v6(128u, 32u, len, wt.C, choose_max_s(wt.C), choose_chunk_c(wt.C),
                                                                wt.scale, wt.margin, q2m, q1m,
                                                                wt.delta_k2_max, wt.delta_kinf_max, wt.delta_v_max,
                                                                wt.k_span2_global, wt.k_span_inf_global, wt.v_ref_inf, wt.v_stored_inf);
                if (b1 || b2 || ar.viol_ub || ar.viol_anchor || ar.viol_tail || ar.viol_box_enclosure ||
                    ek <= 0.0 || ek > cbnd.stored_kept_bound_ftz || eo > cbnd.total_bound_ftz) {
                    fprintf(stderr, "FATAL: tail_cert fail len=%u\n", len); std::exit(3);
                }
                uint64_t act = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                for (uint32_t qh = 0; qh < wt.Hq; ++qh) act += hcp[qh];
                double prn = (1.0 - (double)act / (double)(wt.Hq * ((len + 31u) / 32u))) * 100.0;
                certs.push_back({std::string("tail_skewed_N8205_len") + std::to_string(len) + "_v6_int8k_int4v",
                                 "v6_metal", "int8k_int4v", "mode_b_exactpivot", wt.Hq, wt.Hkv, wt.G, 8205u, wt.C, len, wt.Hq,
                                 ar.total_hc, ar.viol_ub, ar.viol_anchor, ar.viol_tail, ar.viol_box_enclosure,
                                 ar.min_anchor_slack, prn, ek, cbnd.stored_kept_bound_ftz,
                                 eo, cbnd.total_bound_ftz, cbnd.total_bound_sm86});
            }
        }

        if (!certs.empty()) {
            std::sort(certs.begin(), certs.end(), [](const CertEntry &a, const CertEntry &b) { return a.name < b.name; });
            uint64_t tot_hc = 0, tot_v = 0;
            for (const auto &c : certs) {
                tot_hc += c.total_hc;
                tot_v += c.viol_ub + c.viol_anchor + c.viol_tail + c.viol_box_enclosure;
            }
            std::string certPath = tall ? (outDir + "/wdcsd_v6_certificates.json")
                                        : (outDir + "/.cert_v6_" + stage + ".json");
            std::ofstream jf(certPath);
            jf << "{\n"
               << "  \"study\": \"wdcsd_v6_metal_m1max_cross_silicon\",\n"
               << "  \"meta_bytes_per_cluster\": 264,\n"
               << "  \"bminmax_layout\": \"uint16_interleaved_bmin_i8_lo_bmax_i8_hi_zero_separate_mu\",\n"
               << "  \"wire_layout_int8k_int4v\": \"exact_kernels_54_56_split_half_vp_j_eq_q4_j_or_q4_j64_shl4\",\n"
               << "  \"mac_seal_scope\": \"parallel_hmac_sha256_all_sizes_8buf_i8k_i4v_5buf_bf16\",\n"
               << "  \"apple7_ftz_subnormal_floor\": " << std::scientific << std::setprecision(16) << std::ldexp(1.0, -126) << ",\n"
               << "  \"apple7_msl_exp2_step_bound\": " << std::ldexp(1.0, -15) << ",\n"
               << "  \"sm86_subnormal_floor\": " << std::ldexp(1.0, -149) << ",\n"
               << "  \"total_suites\": " << certs.size() << ",\n"
               << "  \"total_head_clusters\": " << tot_hc << ",\n"
               << "  \"total_violations\": " << tot_v << ",\n"
               << "  \"audits\": [\n";
            for (size_t i = 0; i < certs.size(); ++i) {
                const auto &c = certs[i];
                jf << "    {\n"
                   << "      \"name\": \"" << c.name << "\", \"version\": \"" << c.version
                   << "\", \"kv_mode\": \"" << c.kv_mode << "\", \"anchor_mode\": \"" << c.anchor_mode << "\",\n"
                   << "      \"Hq\": " << c.Hq << ", \"Hkv\": " << c.Hkv << ", \"G\": " << c.G
                   << ", \"N\": " << c.N << ", \"C\": " << c.C << ", \"length\": " << c.length
                   << ", \"heads_checked\": " << c.heads_checked << ",\n"
                   << "      \"total_head_clusters\": " << c.total_hc << ",\n"
                   << "      \"viol_ub\": " << c.viol_ub << ", \"viol_anchor\": " << c.viol_anchor
                   << ", \"viol_tail\": " << c.viol_tail << ", \"viol_box_enclosure\": " << c.viol_box_enclosure << ",\n"
                   << "      \"min_anchor_slack\": " << std::fixed << std::setprecision(9) << c.min_anchor_slack
                   << ", \"pruned_pct\": " << std::setprecision(4) << c.pruned_pct << ",\n"
                   << "      \"linf_vs_stored_kept_fp64\": " << std::scientific << std::setprecision(4) << c.linf_kept
                   << ", \"stored_kept_bound_ftz\": " << c.bound_kept_ftz << ",\n"
                   << "      \"linf_vs_orig_dense_fp64\": " << c.linf_orig
                   << ", \"total_bound_ftz\": " << c.bound_tot_ftz
                   << ", \"total_bound_sm86\": " << c.bound_tot_sm86 << "\n"
                   << "    }" << (i + 1 < certs.size() ? "," : "") << "\n";
            }
            jf << "  ]\n}\n";
        }

        m1max_sense_destroy(sense);
        printf("[DONE] WD-CSD v6 stage=%s complete\n", stage.c_str());
    }
    return 0;
}
