// wdcsd_v5_1_metal.mm
// Cross-Silicon WD-CSD v5.1 on Apple M1 Max (8K-512K) + Live Hybrid min(WD-CSD Ball, DC-Box)
// Direct response to Moissanite-Labs/kernels#54 (sm_86 Triton v5.1):
//
// 1. Exact v5.1 math & wire parity:
//    - lo_mean with inv_255 = binary32(1/255), bf16_sub_floor * (q_l1 * scale) FTZ fix,
//      and exact mean_valid partial-mask fallback: ((c + 1) * BC <= length) || (length == N).
//    - Exact kernels#54 split-half int8k_int4v (MODE=3) wire layout:
//      vp[..., j] = q4[..., j] | (q4[..., j + D/2] << 4) (uint8 [Hkv, N, D/2], asymmetric
//      per-cluster v_zero/v_scale, loaded ONCE via 64-bit uint2 directly updating lo/hi acc).
//    - Exact 3-term certify_output_bound with binary32 scale parity + Apple7 Metal DAZ/FTZ
//      2^-126 subnormal floor in delta_s_dot and eta_sub_out (plus sm_86 2^-149 reference).
//    - Full 64-bit ulong indexing up to N = 524,288 (512K on 64 GiB UMA).
// 2. 100% GPU-resident 4-kernel zero-host-sync Metal pipeline (screen -> compact -> X-major
//    split-K gather -> reduce) in a single MTLCommandBuffer, PLUS head-to-head vs
//    heterogeneous 8P->2P-AMX + Metal braided v5.1.
// 3. Live Hybrid min(WD-CSD ball, DC-Box) (BOXED=True, 130 B/cluster uint8 b_q + FP16 scale)
//    benchmarked across isotropic passkey, anisotropic outlier KV, and real Dory-2.0-4B L5.
// 4. Live hardware telemetry: 120 Hz IOReport GPU Energy, V020 DCS DRAM, V018 Group 13 SLC,
//    GPUPH P6 lock, and Tick-#2-synchronized AppleSMC PHPC+PMVR whole-SoC energy, with
//    portable -DHAVE_M1MAX_SENSE=0/1 build parity.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <pthread.h>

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

static NSString *kV51Shaders = @R"(
#include <metal_stdlib>
using namespace metal;

// V021 exact multiplier-free ushort shift-sub (23,31) swizzle (0/8192 exact bijection)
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

inline bool vec4_bad(float4 v, float limit) {
    uint4 bits = as_type<uint4>(v) & 0x7F800000u;
    return any(bits == 0x7F800000u) || any(abs(v) > limit);
}

inline bool scalar_bad(float x, float limit) {
    uint bits = as_type<uint>(x) & 0x7F800000u;
    return (bits == 0x7F800000u) || (x < 0.0f) || (x > limit);
}

// Non-contracted certified bound evaluator (exact v5.1 + #117 FTZ associativity fix)
#pragma clang fp contract(off)
inline void v51_eval_bounds(
    float mid, float abs_dot, float q_norm, float q_l1,
    float radius, float box_dot, float scale,
    uint box_mode /* 0=ball, 1=box_only, 2=hybrid_min */,
    uint mean_anchor, bool mean_valid,
    thread float &ub_out, thread float &lo_anc_out)
{
    const float inv_255 = 0.003921568859368563f;         // binary32(1/255) strictly outward
    const float bf16_sub_floor = 1.1754943508222875e-38f; // 2^-126
    const float pad_coeff = 2.44140625e-4f;               // 16 * 128 * (2 * 2^-24)

    float half_w = q_norm * radius;
    if (box_mode == 1u) {
        half_w = box_dot;
    } else if (box_mode == 2u) {
        half_w = min(half_w, box_dot);
    }
    float width = half_w * scale;
    float mag = abs_dot + width;
    float pad = pad_coeff * (1.0f + mag);

    ub_out = (mid + width) + pad;
    float lo_min = (mid - width) - pad;
    if (mean_anchor != 0u && mean_valid) {
        float mean_err = inv_255 * abs_dot + bf16_sub_floor * (q_l1 * scale);
        float lo_mean = (mid - mean_err) - pad;
        lo_anc_out = max(lo_min, lo_mean);
    } else {
        lo_anc_out = lo_min;
    }
}
#pragma clang fp contract(on)

// ---------------------------------------------------------------------------
// 0. Full-Bandwidth Dense BF16 Flash GQA Baseline (G in {3, 4}, 64-bit safe)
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
            float m_tg = -1e30f;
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
            uint outIdx = (kv_h * G + g) * nSplits + split_id;
            partO[outIdx * 32u + lane] = o_tg;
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
// 1. v5.1 GPU Screen Kernel (grid = (S_SCR, Hkv), G SIMDgroups/TG, cooperative TGEM)
//    Loads Mu_bf16 (and optional uint8 Box + FP16 scale) ONCE for all G query heads!
//    Hoists q_norm and q_l1 ONCE outside the C loop. Exact v5.1 lo_mean + poison defense.
// ---------------------------------------------------------------------------
template <uint G, uint BOX_MODE>
void v51_screen_split_impl(
    device const float4* Q,           // [Hq, 32]
    device const uint4* Mu_bf16_u4,   // [Hkv, C, 16] (8 BF16 per uint4)
    device const float* Radius,       // [Hkv, C]
    device const uint4* Box_u8_u4,    // [Hkv, C, 8] (16 uint8 per uint4, used if BOX_MODE > 0)
    device const half* Box_scale,     // [Hkv, C] (used if BOX_MODE > 0)
    device float* UB_out,             // [Hq, C]
    device float* PartAnchor,         // [Hq, S_SCR]
    device uint32_t* PartPivot,       // [Hq, S_SCR]
    device uint32_t* PartPoison,      // [Hq, S_SCR]
    uint Hkv, uint N, uint C, uint length, uint S_SCR, float scale, uint mean_anchor,
    uint2 tgid, uint simd_id, uint lane, uint ltid,
    threadgroup uint4* tg_mu,         // [16 * 16] = 4 KB (TILE_C = 16 clusters)
    threadgroup float* tg_rad,        // [16]
    threadgroup uint4* tg_box,        // [16 * 8] = 2 KB (used if BOX_MODE > 0)
    threadgroup half* tg_bscale)      // [16]
{
    uint kv_h = tgid.y, split_s = tgid.x;
    if (kv_h >= Hkv || split_s >= S_SCR) return;

    uint q_h = kv_h * G + simd_id;
    uint sub_id = lane >> 3;  // 0..3 (4 clusters processed in parallel per SIMDgroup)
    uint sl = lane & 7u;      // 0..7 (16 contiguous dims per lane!)
    uint nThreads = G * 32u;

    // Hoist Q and norms ONCE outside the cluster loop (0 inner-loop sqrt!)
    uint qoff = q_h * 32u + (sl << 2);
    float4 q0 = Q[qoff + 0u], q1 = Q[qoff + 1u], q2 = Q[qoff + 2u], q3 = Q[qoff + 3u];
    float4 aq0 = abs(q0), aq1 = abs(q1), aq2 = abs(q2), aq3 = abs(q3);

    const float limit = 1.125899906842624e15f; // 2^50
    bool pois = vec4_bad(q0, limit) || vec4_bad(q1, limit) || vec4_bad(q2, limit) || vec4_bad(q3, limit)
                || scalar_bad(scale, limit);
    pois = simd_any(pois);

    float q_sq = sub8_sum(dot(q0, q0) + dot(q1, q1) + dot(q2, q2) + dot(q3, q3));
    float q_norm = sqrt(q_sq + 1e-34f);
    float q_l1 = sub8_sum((aq0.x + aq0.y + aq0.z + aq0.w) + (aq1.x + aq1.y + aq1.z + aq1.w) +
                          (aq2.x + aq2.y + aq2.z + aq2.w) + (aq3.x + aq3.y + aq3.z + aq3.w));

    uint cPerSplit = (C + S_SCR - 1u) / S_SCR;
    uint cStart = split_s * cPerSplit;
    uint cEnd = min(cStart + cPerSplit, C);
    ulong kvBaseC = ulong(kv_h) * ulong(C);

    float best_anc = -INFINITY;
    uint best_piv = 0u;

    for (uint tc = cStart; tc < cEnd; tc += 16u) {
        uint tile_n = min(16u, cEnd - tc);
        // Cooperative 128-bit coalesced load of Mu_bf16 [tile_n, 16] uint4
        uint mu_u4s = tile_n << 4;
        for (uint idx = ltid; idx < mu_u4s; idx += nThreads) {
            uint c = tc + (idx >> 4);
            tg_mu[idx] = Mu_bf16_u4[(kvBaseC + ulong(c)) * 16ul + ulong(idx & 15u)];
        }
        if (ltid < tile_n) tg_rad[ltid] = Radius[kvBaseC + ulong(tc + ltid)];
        if (BOX_MODE > 0u) {
            uint box_u4s = tile_n << 3;
            for (uint idx = ltid; idx < box_u4s; idx += nThreads) {
                uint c = tc + (idx >> 3);
                tg_box[idx] = Box_u8_u4[(kvBaseC + ulong(c)) * 8ul + ulong(idx & 7u)];
            }
            if (ltid < tile_n) tg_bscale[ltid] = Box_scale[kvBaseC + ulong(tc + ltid)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint lc = sub_id; lc < tile_n; lc += 4u) {
            uint c = tc + lc;
            bool live = (c * 32u < length);
            uint4 m01 = tg_mu[(lc << 4) + (sl << 1) + 0u];
            uint4 m23 = tg_mu[(lc << 4) + (sl << 1) + 1u];
            // Unpack 16 contiguous BF16 values matching q0..q3
            float4 mu0 = float4(as_type<float>(m01.x << 16), as_type<float>(m01.x & 0xFFFF0000u),
                                as_type<float>(m01.y << 16), as_type<float>(m01.y & 0xFFFF0000u));
            float4 mu1 = float4(as_type<float>(m01.z << 16), as_type<float>(m01.z & 0xFFFF0000u),
                                as_type<float>(m01.w << 16), as_type<float>(m01.w & 0xFFFF0000u));
            float4 mu2 = float4(as_type<float>(m23.x << 16), as_type<float>(m23.x & 0xFFFF0000u),
                                as_type<float>(m23.y << 16), as_type<float>(m23.y & 0xFFFF0000u));
            float4 mu3 = float4(as_type<float>(m23.z << 16), as_type<float>(m23.z & 0xFFFF0000u),
                                as_type<float>(m23.w << 16), as_type<float>(m23.w & 0xFFFF0000u));
            float rad = tg_rad[lc];
            if (live && (vec4_bad(mu0, limit) || vec4_bad(mu1, limit) || vec4_bad(mu2, limit) ||
                         vec4_bad(mu3, limit) || scalar_bad(rad, limit))) {
                pois = true;
            }
            float4 p0 = mu0 * q0, p1 = mu1 * q1, p2 = mu2 * q2, p3 = mu3 * q3;
            float mid = sub8_sum((p0.x + p0.y + p0.z + p0.w) + (p1.x + p1.y + p1.z + p1.w) +
                                 (p2.x + p2.y + p2.z + p2.w) + (p3.x + p3.y + p3.z + p3.w)) * scale;
            float abs_dot = sub8_sum((abs(p0.x) + abs(p0.y) + abs(p0.z) + abs(p0.w)) +
                                     (abs(p1.x) + abs(p1.y) + abs(p1.z) + abs(p1.w)) +
                                     (abs(p2.x) + abs(p2.y) + abs(p2.z) + abs(p2.w)) +
                                     (abs(p3.x) + abs(p3.y) + abs(p3.z) + abs(p3.w))) * scale;
            float box_dot = 0.0f;
            if (BOX_MODE > 0u) {
                uint4 bq = tg_box[(lc << 3) + sl];
                float bs = float(tg_bscale[lc]);
                if (live && scalar_bad(bs, limit)) pois = true;
                float bd = dot(aq0, float4(as_type<uchar4>(bq.x))) + dot(aq1, float4(as_type<uchar4>(bq.y)))
                         + dot(aq2, float4(as_type<uchar4>(bq.z))) + dot(aq3, float4(as_type<uchar4>(bq.w)));
                box_dot = sub8_sum(bd) * bs;
            }

            if (sl == 0u) {
                if (live) {
                    bool mean_valid = (((c + 1u) * 32u) <= length) || (length == N);
                    float ub = 0.0f, lo_anc = 0.0f;
                    v51_eval_bounds(mid, abs_dot, q_norm, q_l1, rad, box_dot, scale,
                                    BOX_MODE, mean_anchor, mean_valid, ub, lo_anc);
                    UB_out[ulong(q_h) * ulong(C) + ulong(c)] = ub;
                    if (lo_anc > best_anc) { best_anc = lo_anc; best_piv = c; }
                } else {
                    UB_out[ulong(q_h) * ulong(C) + ulong(c)] = -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce poison & (best_anc, best_piv) across the 4 sub-warps of this SIMDgroup
    pois = simd_any(pois);
    #pragma unroll
    for (uint xr = 8u; xr <= 16u; xr <<= 1) {
        float oa = simd_shuffle_xor(best_anc, xr);
        uint op = simd_shuffle_xor(best_piv, xr);
        if (oa > best_anc) { best_anc = oa; best_piv = op; }
    }
    if (lane == 0u) {
        uint outIdx = q_h * S_SCR + split_s;
        PartAnchor[outIdx] = pois ? NAN : best_anc;
        PartPivot[outIdx] = best_piv;
        PartPoison[outIdx] = pois ? 1u : 0u;
    }
}

#define DEFINE_SCREEN_KERNEL(NAME, GVAL, BMODE) \
kernel void NAME( \
    device const float4* Q [[buffer(0)]], device const uint4* Mu [[buffer(1)]], \
    device const float* Rad [[buffer(2)]], device const uint4* Box [[buffer(3)]], \
    device const half* BSc [[buffer(4)]], device float* UB [[buffer(5)]], \
    device float* PAnc [[buffer(6)]], device uint32_t* PPiv [[buffer(7)]], \
    device uint32_t* PPois [[buffer(8)]], constant uint32_t& Hkv [[buffer(9)]], \
    constant uint32_t& N [[buffer(10)]], constant uint32_t& C [[buffer(11)]], \
    constant uint32_t& len [[buffer(12)]], constant uint32_t& S_SCR [[buffer(13)]], \
    constant float& sc [[buffer(14)]], constant uint32_t& ma [[buffer(15)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint ltid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup uint4 tg_mu[256]; threadgroup float tg_rad[16]; \
    threadgroup uint4 tg_box[BMODE > 0 ? 128 : 1]; threadgroup half tg_bscale[16]; \
    v51_screen_split_impl<GVAL, BMODE>(Q, Mu, Rad, Box, BSc, UB, PAnc, PPiv, PPois, \
                                       Hkv, N, C, len, S_SCR, sc, ma, tgid, simd_id, lane, ltid, \
                                       tg_mu, tg_rad, tg_box, tg_bscale); \
}

DEFINE_SCREEN_KERNEL(v51_screen_g4_ball,   4, 0)
DEFINE_SCREEN_KERNEL(v51_screen_g4_box,    4, 1)
DEFINE_SCREEN_KERNEL(v51_screen_g4_hybrid, 4, 2)
DEFINE_SCREEN_KERNEL(v51_screen_g3_ball,   3, 0)
DEFINE_SCREEN_KERNEL(v51_screen_g3_box,    3, 1)
DEFINE_SCREEN_KERNEL(v51_screen_g3_hybrid, 3, 2)

// ---------------------------------------------------------------------------
// 2. v5.1 GPU Ordered Compaction Kernel (grid = (Hq,), 128 threads, zero CPU sync!)
// ---------------------------------------------------------------------------
kernel void v51_compact_rows(
    device const float* UB [[buffer(0)]],
    device const float* PartAnchor [[buffer(1)]],
    device const uint32_t* PartPivot [[buffer(2)]],
    device const uint32_t* PartPoison [[buffer(3)]],
    device uint32_t* HeadBlks [[buffer(4)]],
    device uint32_t* HeadCnt [[buffer(5)]],
    device uint32_t* PivotOut [[buffer(6)]],
    device uint32_t* PoisonOut [[buffer(7)]],
    constant uint32_t& C [[buffer(8)]],
    constant uint32_t& length [[buffer(9)]],
    constant uint32_t& S_SCR [[buffer(10)]],
    constant float& margin [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint ltid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_anc;
    threadgroup uint tg_piv, tg_pois, tg_sg_tot[4], tg_sg_off[4], tg_base_out;
    uint q_h = tgid;

    if (simd_id == 0u) {
        float ma = -INFINITY; uint mp = 0u; bool pois = false;
        for (uint s = lane; s < S_SCR; s += 32u) {
            float a = PartAnchor[q_h * S_SCR + s];
            uint p = PartPivot[q_h * S_SCR + s];
            uint ps = PartPoison[q_h * S_SCR + s];
            if (ps != 0u || ((as_type<uint>(a) & 0x7FFFFFFFu) > 0x7F800000u)) pois = true;
            if (a > ma) { ma = a; mp = p; }
        }
        pois = simd_any(pois);
        #pragma unroll
        for (uint xr = 16u; xr >= 1u; xr >>= 1) {
            float oa = simd_shuffle_xor(ma, xr);
            uint op = simd_shuffle_xor(mp, xr);
            if (oa > ma) { ma = oa; mp = op; }
        }
        if (lane == 0u) {
            tg_anc = ma; tg_piv = mp; tg_pois = pois ? 1u : 0u; tg_base_out = 0u;
            PivotOut[q_h] = mp; PoisonOut[q_h] = pois ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_pois != 0u) {
        if (ltid == 0u) HeadCnt[q_h] = 0xFFFFFFFFu;
        return;
    }
    if (length == 0u) {
        if (ltid == 0u) HeadCnt[q_h] = 0u;
        return;
    }

    float tau = tg_anc - margin;
    ulong rowBase = ulong(q_h) * ulong(C);

    for (uint base = 0u; base < C; base += 128u) {
        uint c = base + ltid;
        bool keep = (c < C) && (c * 32u < length) && (UB[rowBase + ulong(c)] >= tau);
        uint k = keep ? 1u : 0u;
        uint loc = simd_prefix_exclusive_sum(k);
        if (lane == 31u) tg_sg_tot[simd_id] = loc + k;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ltid == 0u) {
            uint sum = 0u;
            for (uint s = 0u; s < 4u; ++s) { tg_sg_off[s] = sum; sum += tg_sg_tot[s]; }
            tg_sg_tot[0] = sum; // tile total
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (keep) {
            HeadBlks[rowBase + ulong(tg_base_out + tg_sg_off[simd_id] + loc)] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ltid == 0u) tg_base_out += tg_sg_tot[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ltid == 0u) HeadCnt[q_h] = tg_base_out;
}

// ---------------------------------------------------------------------------
// 3. v5.1 X-Major Split-K Gather Kernel (grid = (Hq, MAX_SPLITS=64))
//    Supports MODE=0 (bf16), MODE=1 (int8_kv), MODE=3 (EXACT kernels#54 split-half int8k_int4v!)
//    Hoists Q and pivot origin ONCE outside cluster loop (exact k - origin cancellation defense).
//    8-lane sub-warps (16 sub-warps/TG -> 1 unrolled pair per 32-token cluster, 64-bit ulong safe!).
// ---------------------------------------------------------------------------
template <uint MODE>
void v51_gather_xmajor_impl(
    device const float4* Q,           // [Hq, 32]
    device const uint4* K_bf16_u4,    // MODE=0: [Hkv, N, 16]
    device const uint4* V_bf16_u4,    // MODE=0: [Hkv, N, 16]
    device const uint2* K_i8_u2,      // MODE=1,3: [Hkv, N, 16] (8 int8 per uint2)
    device const float* K_scale,      // MODE=1,3: [Hkv, C]
    device const uint2* V_i8_u2,      // MODE=1: [Hkv, N, 16]
    device const uint2* V_i4_u2,      // MODE=3: [Hkv, N, 8] EXACT split-half (8 bytes = 16 int4 per uint2!)
    device const float* V_scale,      // MODE=1,3: [Hkv, C]
    device const float* V_zero,       // MODE=3: [Hkv, C]
    device const uint2* Mu_bf16,      // [Hkv, C, 32]
    device const uint32_t* PivotIdx,  // [Hq]
    device const uint32_t* HeadBlks,  // [Hq, C]
    device const uint32_t* HeadCnt,   // [Hq]
    device float4* partO,             // [Hq, maxSplits, 32]
    device float2* partML,            // [Hq, maxSplits]
    uint Hq, uint G, uint N, uint C, uint length, uint maxSplits, uint chunk_c, float scale_log2e,
    uint2 tgid, uint simd_id, uint lane,
    threadgroup float* tg_o, threadgroup float* tg_m, threadgroup float* tg_l)
{
    uint q_h = tgid.x;       // X-major: sibling query heads of same KV group co-scheduled in SLC!
    uint split_id = tgid.y;
    if (q_h >= Hq || split_id >= maxSplits) return;

    uint cnt = HeadCnt[q_h];
    if (cnt == 0u || cnt == 0xFFFFFFFFu) return;
    uint nSplits = min(maxSplits, max(1u, (cnt + chunk_c - 1u) / chunk_c));
    if (split_id >= nSplits) return;

    uint kv_h = q_h / G;
    uint sub_id = lane >> 3;              // 0..3
    uint sl = lane & 7u;                  // 0..7 (8 low dims [8*sl..8*sl+7] + 8 high dims [64+8*sl..64+8*sl+7])
    uint sw_id = (simd_id << 2) + sub_id; // 0..15

    // Hoist Q and pivot center origin ONCE outside loop (split-half lane mapping for MODE=3 parity!)
    uint lo_v4 = sl << 1;        // 0..14 (even)
    uint hi_v4 = 16u + (sl << 1); // 16..30 (even)
    float4 q_l0 = Q[q_h * 32u + lo_v4 + 0u], q_l1 = Q[q_h * 32u + lo_v4 + 1u];
    float4 q_h0 = Q[q_h * 32u + hi_v4 + 0u], q_h1 = Q[q_h * 32u + hi_v4 + 1u];

    uint piv = PivotIdx[q_h];
    ulong pivBase = (ulong(kv_h) * ulong(C) + ulong(piv)) * 32ul;
    float4 mp_l0 = unpack_bf16x4(Mu_bf16[pivBase + ulong(lo_v4 + 0u)]);
    float4 mp_l1 = unpack_bf16x4(Mu_bf16[pivBase + ulong(lo_v4 + 1u)]);
    float4 mp_h0 = unpack_bf16x4(Mu_bf16[pivBase + ulong(hi_v4 + 0u)]);
    float4 mp_h1 = unpack_bf16x4(Mu_bf16[pivBase + ulong(hi_v4 + 1u)]);

    float4 nmp_l0 = -mp_l0, nmp_l1 = -mp_l1, nmp_h0 = -mp_h0, nmp_h1 = -mp_h1;

    float4 o_l0 = float4(0.0f), o_l1 = float4(0.0f), o_h0 = float4(0.0f), o_h1 = float4(0.0f);
    float z_acc = 0.0f;
    float m_val = -INFINITY, l_val = 0.0f;

    uint blksPerSplit = (cnt + nSplits - 1u) / nSplits;
    uint blkStart = split_id * blksPerSplit;
    uint blkEnd = min(blkStart + blksPerSplit, cnt);
    uint liveN = min(N, length);
    ulong kvBaseTok = ulong(kv_h) * ulong(N);
    ulong kvBaseBlk = ulong(kv_h) * ulong(C);
    ulong actBase = ulong(q_h) * ulong(C);

    for (uint bi = blkStart; bi < blkEnd; ++bi) {
        uint blk = HeadBlks[actBase + ulong(bi)];
        float ks = (MODE > 0u) ? K_scale[kvBaseBlk + ulong(blk)] : 1.0f;
        float vs = (MODE > 0u) ? V_scale[kvBaseBlk + ulong(blk)] : 1.0f;
        float vz = (MODE == 3u) ? V_zero[kvBaseBlk + ulong(blk)] : 0.0f;

        uint t0 = (blk << 5) + sw_id;
        uint t1 = t0 + 16u;
        if (t0 >= liveN) continue;
        bool has1 = (t1 < liveN);
        ulong gt0 = kvBaseTok + ulong(t0);
        ulong gt1 = kvBaseTok + ulong(t1);

        float s0 = 0.0f, s1 = -1e30f;
        if (MODE == 0u) {
            uint4 kl0 = K_bf16_u4[gt0 * 16ul + ulong(sl)];
            uint4 kh0 = K_bf16_u4[gt0 * 16ul + 8ul + ulong(sl)];
            float4 k0_l0 = unpack_bf16x4(kl0.xy), k0_l1 = unpack_bf16x4(kl0.zw);
            float4 k0_h0 = unpack_bf16x4(kh0.xy), k0_h1 = unpack_bf16x4(kh0.zw);
            s0 = sub8_sum(dot(k0_l0 - mp_l0, q_l0) + dot(k0_l1 - mp_l1, q_l1) +
                          dot(k0_h0 - mp_h0, q_h0) + dot(k0_h1 - mp_h1, q_h1)) * scale_log2e;
            if (has1) {
                uint4 kl1 = K_bf16_u4[gt1 * 16ul + ulong(sl)];
                uint4 kh1 = K_bf16_u4[gt1 * 16ul + 8ul + ulong(sl)];
                float4 k1_l0 = unpack_bf16x4(kl1.xy), k1_l1 = unpack_bf16x4(kl1.zw);
                float4 k1_h0 = unpack_bf16x4(kh1.xy), k1_h1 = unpack_bf16x4(kh1.zw);
                s1 = sub8_sum(dot(k1_l0 - mp_l0, q_l0) + dot(k1_l1 - mp_l1, q_l1) +
                              dot(k1_h0 - mp_h0, q_h0) + dot(k1_h1 - mp_h1, q_h1)) * scale_log2e;
            }
        } else {
            uint2 kl0 = K_i8_u2[gt0 * 16ul + ulong(sl)];
            uint2 kh0 = K_i8_u2[gt0 * 16ul + 8ul + ulong(sl)];
            float4 k0_l0 = fma(float4(as_type<char4>(kl0.x)), ks, nmp_l0);
            float4 k0_l1 = fma(float4(as_type<char4>(kl0.y)), ks, nmp_l1);
            float4 k0_h0 = fma(float4(as_type<char4>(kh0.x)), ks, nmp_h0);
            float4 k0_h1 = fma(float4(as_type<char4>(kh0.y)), ks, nmp_h1);
            s0 = sub8_sum(dot(k0_l0, q_l0) + dot(k0_l1, q_l1) +
                          dot(k0_h0, q_h0) + dot(k0_h1, q_h1)) * scale_log2e;
            if (has1) {
                uint2 kl1 = K_i8_u2[gt1 * 16ul + ulong(sl)];
                uint2 kh1 = K_i8_u2[gt1 * 16ul + 8ul + ulong(sl)];
                float4 k1_l0 = fma(float4(as_type<char4>(kl1.x)), ks, nmp_l0);
                float4 k1_l1 = fma(float4(as_type<char4>(kl1.y)), ks, nmp_l1);
                float4 k1_h0 = fma(float4(as_type<char4>(kh1.x)), ks, nmp_h0);
                float4 k1_h1 = fma(float4(as_type<char4>(kh1.y)), ks, nmp_h1);
                s1 = sub8_sum(dot(k1_l0, q_l0) + dot(k1_l1, q_l1) +
                              dot(k1_h0, q_h0) + dot(k1_h1, q_h1)) * scale_log2e;
            }
        }

        float m_new = has1 ? max(m_val, max(s0, s1)) : max(m_val, s0);
        float alpha = (l_val > 0.0f) ? fast::exp2(m_val - m_new) : 0.0f;
        float w0 = fast::exp2(s0 - m_new);
        float w1 = has1 ? fast::exp2(s1 - m_new) : 0.0f;
        l_val = fma(l_val, alpha, w0 + w1);
        m_val = m_new;

        if (MODE == 0u) {
            uint4 vl0 = V_bf16_u4[gt0 * 16ul + ulong(sl)];
            uint4 vh0 = V_bf16_u4[gt0 * 16ul + 8ul + ulong(sl)];
            if (has1) {
                uint4 vl1 = V_bf16_u4[gt1 * 16ul + ulong(sl)];
                uint4 vh1 = V_bf16_u4[gt1 * 16ul + 8ul + ulong(sl)];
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
        } else if (MODE == 1u) {
            float w0v = w0 * vs, w1v = w1 * vs;
            uint2 vl0 = V_i8_u2[gt0 * 16ul + ulong(sl)];
            uint2 vh0 = V_i8_u2[gt0 * 16ul + 8ul + ulong(sl)];
            if (has1) {
                uint2 vl1 = V_i8_u2[gt1 * 16ul + ulong(sl)];
                uint2 vh1 = V_i8_u2[gt1 * 16ul + 8ul + ulong(sl)];
                o_l0 = fma(o_l0, alpha, fma(float4(as_type<char4>(vl0.x)), w0v, float4(as_type<char4>(vl1.x)) * w1v));
                o_l1 = fma(o_l1, alpha, fma(float4(as_type<char4>(vl0.y)), w0v, float4(as_type<char4>(vl1.y)) * w1v));
                o_h0 = fma(o_h0, alpha, fma(float4(as_type<char4>(vh0.x)), w0v, float4(as_type<char4>(vh1.x)) * w1v));
                o_h1 = fma(o_h1, alpha, fma(float4(as_type<char4>(vh0.y)), w0v, float4(as_type<char4>(vh1.y)) * w1v));
            } else {
                o_l0 = fma(o_l0, alpha, float4(as_type<char4>(vl0.x)) * w0v);
                o_l1 = fma(o_l1, alpha, float4(as_type<char4>(vl0.y)) * w0v);
                o_h0 = fma(o_h0, alpha, float4(as_type<char4>(vh0.x)) * w0v);
                o_h1 = fma(o_h1, alpha, float4(as_type<char4>(vh0.y)) * w0v);
            }
        } else {
            // MODE == 3: EXACT kernels#54 split-half uint4 V! Single 64-bit uint2 load per token!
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

    if (MODE == 3u) {
        o_l0 += float4(z_acc); o_l1 += float4(z_acc);
        o_h0 += float4(z_acc); o_h1 += float4(z_acc);
    }

    // Register-only 4-sub-warp merge inside SIMDgroup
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

    if (sub_id == 0u) {
        ushort lb = ushort((simd_id << 7) + (sl << 3));
        ushort hb = ushort((simd_id << 7) + 64u + (sl << 3));
        tg_o[map_ushort_23_31_sub(lb + ushort(0))] = o_l0.x; tg_o[map_ushort_23_31_sub(lb + ushort(1))] = o_l0.y;
        tg_o[map_ushort_23_31_sub(lb + ushort(2))] = o_l0.z; tg_o[map_ushort_23_31_sub(lb + ushort(3))] = o_l0.w;
        tg_o[map_ushort_23_31_sub(lb + ushort(4))] = o_l1.x; tg_o[map_ushort_23_31_sub(lb + ushort(5))] = o_l1.y;
        tg_o[map_ushort_23_31_sub(lb + ushort(6))] = o_l1.z; tg_o[map_ushort_23_31_sub(lb + ushort(7))] = o_l1.w;
        tg_o[map_ushort_23_31_sub(hb + ushort(0))] = o_h0.x; tg_o[map_ushort_23_31_sub(hb + ushort(1))] = o_h0.y;
        tg_o[map_ushort_23_31_sub(hb + ushort(2))] = o_h0.z; tg_o[map_ushort_23_31_sub(hb + ushort(3))] = o_h0.w;
        tg_o[map_ushort_23_31_sub(hb + ushort(4))] = o_h1.x; tg_o[map_ushort_23_31_sub(hb + ushort(5))] = o_h1.y;
        tg_o[map_ushort_23_31_sub(hb + ushort(6))] = o_h1.z; tg_o[map_ushort_23_31_sub(hb + ushort(7))] = o_h1.w;
        if (sl == 0u) { tg_m[simd_id] = m_val; tg_l[simd_id] = l_val; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float m_tg = -1e30f;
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
        uint outIdx = q_h * maxSplits + split_id;
        partO[outIdx * 32u + lane] = o_tg;
        if (lane == 0u) partML[outIdx] = float2(m_tg, l_tg);
    }
}

#define DEFINE_GATHER_KERNEL(NAME, MVAL) \
kernel void NAME( \
    device const float4* Q [[buffer(0)]], device const uint4* Kbf [[buffer(1)]], \
    device const uint4* Vbf [[buffer(2)]], device const uint2* Ki8 [[buffer(3)]], \
    device const float* KS [[buffer(4)]], device const uint2* Vi8 [[buffer(5)]], \
    device const uint2* Vi4 [[buffer(6)]], device const float* VS [[buffer(7)]], \
    device const float* VZ [[buffer(8)]], device const uint2* Mu [[buffer(9)]], \
    device const uint32_t* Piv [[buffer(10)]], device const uint32_t* HBlk [[buffer(11)]], \
    device const uint32_t* HCnt [[buffer(12)]], device float4* partO [[buffer(13)]], \
    device float2* partML [[buffer(14)]], constant uint32_t& Hq [[buffer(15)]], \
    constant uint32_t& G [[buffer(16)]], constant uint32_t& N [[buffer(17)]], \
    constant uint32_t& C [[buffer(18)]], constant uint32_t& len [[buffer(19)]], \
    constant uint32_t& maxS [[buffer(20)]], constant uint32_t& chkC [[buffer(21)]], \
    constant float& sc [[buffer(22)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_o[512], tg_m[4], tg_l[4]; \
    v51_gather_xmajor_impl<MVAL>(Q, Kbf, Vbf, Ki8, KS, Vi8, Vi4, VS, VZ, Mu, Piv, HBlk, HCnt, \
                                 partO, partML, Hq, G, N, C, len, maxS, chkC, sc, \
                                 tgid, simd_id, lane, tg_o, tg_m, tg_l); \
}

DEFINE_GATHER_KERNEL(v51_gather_bf16,        0)
DEFINE_GATHER_KERNEL(v51_gather_int8_kv,     1)
DEFINE_GATHER_KERNEL(v51_gather_int8k_int4v, 3)

// ---------------------------------------------------------------------------
// 4. v5.1 Dynamic-Split Stage-2 Reduce (handles poison -> NaN, length=0 -> 0.0)
// ---------------------------------------------------------------------------
kernel void v51_stage2_reduce(
    device const float4* partO [[buffer(0)]], device const float2* partML [[buffer(1)]],
    device const uint32_t* HeadCnt [[buffer(2)]], device float4* finalO [[buffer(3)]],
    constant uint32_t& maxSplits [[buffer(4)]], constant uint32_t& chunk_c [[buffer(5)]],
    constant uint32_t& forceStaticSplits [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 tg_o[128]; threadgroup float tg_m[4], tg_l[4];
    uint q_h = tgid;
    uint nSplits = forceStaticSplits;
    if (forceStaticSplits == 0u) {
        uint cnt = HeadCnt[q_h];
        if (cnt == 0xFFFFFFFFu) {
            if (simd_id == 0u) finalO[q_h * 32u + lane] = float4(NAN);
            return;
        }
        if (cnt == 0u) {
            if (simd_id == 0u) finalO[q_h * 32u + lane] = float4(0.0f);
            return;
        }
        nSplits = min(maxSplits, max(1u, (cnt + chunk_c - 1u) / chunk_c));
    }

    float m_loc = -1e30f;
    for (uint s = simd_id; s < nSplits; s += 4u) {
        float2 ml = partML[q_h * maxSplits + s];
        if (ml.y > 0.0f) m_loc = max(m_loc, ml.x);
    }
    float l_loc = 0.0f; float4 o_loc = float4(0.0f);
    for (uint s = simd_id; s < nSplits; s += 4u) {
        float2 ml = partML[q_h * maxSplits + s];
        if (ml.y > 0.0f) {
            float w = fast::exp2(ml.x - m_loc); l_loc += ml.y * w;
            o_loc = fma(partO[(q_h * maxSplits + s) * 32u + lane], w, o_loc);
        }
    }
    tg_o[simd_id * 32u + lane] = o_loc;
    if (lane == 0u) { tg_m[simd_id] = m_loc; tg_l[simd_id] = l_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float m_all = -1e30f;
        #pragma unroll
        for (uint sg = 0; sg < 4u; ++sg) if (tg_l[sg] > 0.0f) m_all = max(m_all, tg_m[sg]);
        float l_all = 0.0f; float4 o_all = float4(0.0f);
        #pragma unroll
        for (uint sg = 0; sg < 4u; ++sg) {
            if (tg_l[sg] > 0.0f) {
                float w = fast::exp2(tg_m[sg] - m_all); l_all += tg_l[sg] * w;
                o_all = fma(tg_o[sg * 32u + lane], w, o_all);
            }
        }
        finalO[q_h * 32u + lane] = (l_all > 0.0f) ? (o_all / l_all) : float4(0.0f);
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

// -------------------- Portable Exact Math & Packing Helpers --------------------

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
static inline __fp16 ceil_f16_outward(double x) {
    if (x <= 0.0) return (__fp16)0.0f;
    // Clamp upward to normal binary16 >= 2^-14 so FTZ never flushes b_scale, exact fp16_ru!
    double xmin = std::ldexp(1.0, -14);
    double v = std::max(x, xmin);
    __fp16 h = (__fp16)(float)v;
    while ((double)(float)h < x) {
        uint16_t bits = 0; std::memcpy(&bits, &h, 2);
        if (bits >= 0x7BFFu) break;
        bits++; std::memcpy(&h, &bits, 2);
    }
    return h;
}

// EXACT kernels#54 §1.3 split-half uint4 packing: vp[j] = q4[j] | (q4[j + 64] << 4)
static inline void pack_v_i4_split_half_k54(const uint8_t q4[128], uint8_t *dst) {
    for (uint32_t j = 0; j < 64u; ++j) {
        dst[j] = (uint8_t)((q4[j] & 15u) | ((q4[j + 64u] & 15u) << 4));
    }
}

#pragma clang fp contract(off)
static inline void eval_v51_bounds_cpu(
    float mid, float abs_dot, float q_norm, float q_l1,
    float radius, float box_dot, float scale,
    uint32_t box_mode, uint32_t mean_anchor, bool mean_valid,
    float &ub_out, float &lo_anc_out)
{
    const float inv_255 = 0.003921568859368563f;
    const float bf16_sub_floor = 1.1754943508222875e-38f;
    const float pad_coeff = 2.44140625e-4f;
    float half_w = q_norm * radius;
    if (box_mode == 1u) half_w = box_dot;
    else if (box_mode == 2u) half_w = std::min(half_w, box_dot);
    float width = half_w * scale;
    float mag = abs_dot + width;
    float pad = pad_coeff * (1.0f + mag);
    ub_out = (mid + width) + pad;
    float lo_min = (mid - width) - pad;
    if (mean_anchor != 0u && mean_valid) {
        float mean_err = inv_255 * abs_dot + bf16_sub_floor * (q_l1 * scale);
        float lo_mean = (mid - mean_err) - pad;
        lo_anc_out = std::max(lo_min, lo_mean);
    } else {
        lo_anc_out = lo_min;
    }
}
#pragma clang fp contract(on)

// -------------------- AppleSMC Tick-#2 Steady-State Power --------------------

struct SmcPowerReading {
    double phpc_w = 0.0, pmvr_w = 0.0, soc_compute_w = 0.0;
    int valid = 0;
};
struct SmcTickTracker {
    uint32_t last_raw = 0u;
    int ticks_seen = 0;
    SmcPowerReading reading;
};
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
                tr.reading = {(double)phpc, (double)pmvr, (double)phpc + (double)pmvr, 1};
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
        r = {(double)phpc, (double)pmvr, (double)phpc + (double)pmvr, 1};
    }
#else
    (void)sense;
#endif
    return r;
}

// -------------------- Exact 3-Term certify_output_bound (kernels#54 §1.2 + Apple7 FTZ) --------------------

struct OutputCertBounds {
    double stored_kept_bound_sm86 = 0.0;
    double total_bound_sm86 = 0.0;
    double stored_kept_bound_ftz = 0.0; // Apple7 Metal DAZ/FTZ floor (2^-126 per #117!)
    double total_bound_ftz = 0.0;
    double term_tv_ftz = 0.0, term_v = 0.0, term_fp32_ftz = 0.0;
};

static OutputCertBounds certify_output_bound_v51(
    uint32_t D, uint32_t Bc, uint32_t N_live, uint32_t C, uint32_t max_splits, uint32_t chunk_c,
    float scale_f32, double margin,
    double q_norm2, double q_norm1,
    double delta_k2_max, double delta_kinf_max, double delta_v_max,
    double k_span2, double k_span_inf,
    double v_ref_inf, double v_stored_inf)
{
    OutputCertBounds b;
    if (N_live == 0u) return b;
    double s = (double)scale_f32;
    double u = std::ldexp(1.0, -24);
    uint32_t c_tile = std::min(C, std::max(chunk_c, (C + max_splits - 1u) / max_splits));
    uint32_t s_tile = c_tile;
    uint32_t n_sp_max = std::min(max_splits, std::max(1u, (C + chunk_c - 1u) / chunk_c));

    double ds_k = s * std::min(q_norm2 * delta_k2_max, q_norm1 * delta_kinf_max);
    double tv_k = std::tanh(0.5 * ds_k);
    double p_drop = std::min(1.0, (double)N_live * std::exp(-margin));
    double gamma_dot = ((double)(D + 2u) * u) / (1.0 - (double)(D + 2u) * u);
    double dot_base = gamma_dot * s * std::min(q_norm1 * k_span_inf, q_norm2 * k_span2);

    double ds_exp = (double)(s_tile + 3u) * std::ldexp(1.0, -19);
    double l_acc = (double)(Bc + 2u * s_tile + n_sp_max + 8u);
    double gamma_acc = (l_acc * u) / (1.0 - l_acc * u);
    double rel_f32 = std::tanh(0.5 * ds_exp) + (2.0 * gamma_acc) / (1.0 - gamma_acc) + (double)N_live * std::ldexp(1.0, -126);

    auto eval_floor = [&](double sub_floor, double &sk_out, double &tot_out, double &tv_out, double &fp32_out) {
        double ds_dot = dot_base + (double)(D + 2u) * sub_floor * (1.0 + s);
        double tv_dot = std::tanh(0.5 * ds_dot);
        double tv_tot = std::min(1.0, tv_k + p_drop + tv_dot);
        double eta_sub = (double)(2u * N_live + 2u * s_tile + 2u * n_sp_max + 4u) * sub_floor;
        tv_out = 2.0 * v_ref_inf * tv_tot;
        fp32_out = 2.0 * v_stored_inf * rel_f32 + eta_sub;
        sk_out = 2.0 * v_stored_inf * tv_dot + fp32_out;
        tot_out = tv_out + delta_v_max + fp32_out;
    };

    double tv_sm = 0.0, fp_sm = 0.0;
    eval_floor(std::ldexp(1.0, -149), b.stored_kept_bound_sm86, b.total_bound_sm86, tv_sm, fp_sm);
    eval_floor(std::ldexp(1.0, -126), b.stored_kept_bound_ftz, b.total_bound_ftz, b.term_tv_ftz, b.term_fp32_ftz);
    b.term_v = delta_v_max;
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

// Workload kinds: 0 = synth_passkey (isotropic), 1 = real Dory L5, 2 = anisotropic outlier KV
struct V51Workload {
    uint32_t Hq = 0, Hkv = 0, G = 0, D = 128, Bc = 32, N = 0, C = 0, ldc = 0;
    float sigma = 12.0f, scale = 0.0f, margin = 20.0f;
    uint32_t mode = 3; // 0=bf16, 1=int8_kv, 3=int8k_int4v

    id<MTLBuffer> Qbuf = nil;
    id<MTLBuffer> KbfBuf = nil, VbfBuf = nil;
    id<MTLBuffer> Ki8Buf = nil, KSbuf = nil;
    id<MTLBuffer> Vi8Buf = nil, Vi4Buf = nil, VSbuf = nil, VZbuf = nil;
    id<MTLBuffer> MuBuf = nil, RadBuf = nil, BoxU8Buf = nil, BoxScBuf = nil;

    // Optional +128B-padded FP32 AMX tables (built only when need_amx=true)
    std::vector<float> MuT_pad, AbsMuT_pad, BoxT_pad;

    // Exact certificate statistics for certify_output_bound
    double delta_k2_max = 0.0, delta_kinf_max = 0.0, delta_v_max = 0.0;
    double k_span2 = 0.0, k_span_inf = 0.0, v_ref_inf = 0.0, v_stored_inf = 0.0;
    // Exact FP64 dense reference on original unquantized BF16 (k_raw, v_raw) for head group 0 (0..G-1)
    std::vector<double> ref_orig_g0_fp64;
};

static V51Workload build_v51_workload(
    id<MTLDevice> dev, int kind, const DoryRealBundle *dory,
    uint32_t N, uint32_t mode, bool build_box, bool need_amx, uint64_t seed)
{
    V51Workload w;
    w.mode = mode;
    if (kind == 1) {
        w.Hq = dory->Hq; w.Hkv = dory->Hkv; w.G = dory->G; w.sigma = 33.0f;
    } else {
        w.Hq = 32u; w.Hkv = 8u; w.G = 4u; w.sigma = 12.0f;
    }
    w.D = 128u; w.Bc = 32u; w.N = N; w.C = (N + 31u) / 32u; w.ldc = w.C + 32u;
    w.scale = (float)((double)w.sigma / std::sqrt((double)w.D));
    w.margin = 20.0f;

    w.Qbuf = [dev newBufferWithLength:(size_t)w.Hq * w.D * 4 options:MTLResourceStorageModeShared];
    w.MuBuf = [dev newBufferWithLength:(size_t)w.Hkv * w.C * w.D * 2 options:MTLResourceStorageModeShared];
    w.RadBuf = [dev newBufferWithLength:(size_t)w.Hkv * w.C * 4 options:MTLResourceStorageModeShared];
    // Always allocate tiny dummy buffers for unused bindings so Metal never sees nil
    w.BoxU8Buf = [dev newBufferWithLength:(build_box ? (size_t)w.Hkv * w.C * w.D : 16ul) options:MTLResourceStorageModeShared];
    w.BoxScBuf = [dev newBufferWithLength:(build_box ? (size_t)w.Hkv * w.C * 2 : 16ul) options:MTLResourceStorageModeShared];

    w.KbfBuf = [dev newBufferWithLength:(mode == 0u ? (size_t)w.Hkv * N * w.D * 2 : 16ul) options:MTLResourceStorageModeShared];
    w.VbfBuf = [dev newBufferWithLength:(mode == 0u ? (size_t)w.Hkv * N * w.D * 2 : 16ul) options:MTLResourceStorageModeShared];
    w.Ki8Buf = [dev newBufferWithLength:(mode != 0u ? (size_t)w.Hkv * N * w.D : 16ul) options:MTLResourceStorageModeShared];
    w.KSbuf  = [dev newBufferWithLength:(mode != 0u ? (size_t)w.Hkv * w.C * 4 : 16ul) options:MTLResourceStorageModeShared];
    w.Vi8Buf = [dev newBufferWithLength:(mode == 1u ? (size_t)w.Hkv * N * w.D : 16ul) options:MTLResourceStorageModeShared];
    w.Vi4Buf = [dev newBufferWithLength:(mode == 3u ? (size_t)w.Hkv * N * (w.D / 2) : 16ul) options:MTLResourceStorageModeShared];
    w.VSbuf  = [dev newBufferWithLength:(mode != 0u ? (size_t)w.Hkv * w.C * 4 : 16ul) options:MTLResourceStorageModeShared];
    w.VZbuf  = [dev newBufferWithLength:(mode == 3u ? (size_t)w.Hkv * w.C * 4 : 16ul) options:MTLResourceStorageModeShared];

    if (need_amx) {
        w.MuT_pad.assign((size_t)w.Hkv * w.D * w.ldc, 0.0f);
        w.AbsMuT_pad.assign((size_t)w.Hkv * w.D * w.ldc, 0.0f);
        if (build_box) w.BoxT_pad.assign((size_t)w.Hkv * w.D * w.ldc, 0.0f);
    }

    if (kind == 1) {
        uint32_t ci = 0u;
        for (uint32_t i = 0; i < dory->n_ctx; ++i) if (dory->ctx_list[i] <= N) ci = i;
        std::memcpy(w.Qbuf.contents, &dory->Q_by_ctx[(size_t)ci * w.Hq * w.D], (size_t)w.Hq * w.D * 4);
    }

    std::vector<double> gain(w.D), rho(w.G);
    for (uint32_t d = 0; d < w.D; ++d) gain[d] = 1.2 + (0.7 - 1.2) * ((double)d / (double)(w.D - 1u));
    for (uint32_t g = 0; g < w.G; ++g) rho[g] = 0.48 + (0.72 - 0.48) * ((double)g / (double)(w.G - 1u));

    struct HeadStats { double dk2=0, dkinf=0, dv=0, ks2=0, ksinf=0, vr=0, vs=0; };
    std::vector<HeadStats> hstats(w.Hkv);
    w.ref_orig_g0_fp64.assign((size_t)w.G * w.D, 0.0);
    double *ref_g0_p = w.ref_orig_g0_fp64.data();
    double scale_d = (double)w.scale;

    float *q_p = (float *)w.Qbuf.contents;
    uint16_t *kbf_p = (uint16_t *)w.KbfBuf.contents, *vbf_p = (uint16_t *)w.VbfBuf.contents;
    int8_t *ki8_p = (int8_t *)w.Ki8Buf.contents, *vi8_p = (int8_t *)w.Vi8Buf.contents;
    uint8_t *vi4_p = (uint8_t *)w.Vi4Buf.contents;
    float *ks_p = (float *)w.KSbuf.contents, *vs_p = (float *)w.VSbuf.contents, *vz_p = (float *)w.VZbuf.contents;
    uint16_t *mu_p = (uint16_t *)w.MuBuf.contents;
    float *rad_p = (float *)w.RadBuf.contents;
    uint8_t *bq_p = (uint8_t *)w.BoxU8Buf.contents;
    __fp16 *bs_p = (__fp16 *)w.BoxScBuf.contents;
    float *mut_p = need_amx ? w.MuT_pad.data() : nullptr;
    float *amut_p = need_amx ? w.AbsMuT_pad.data() : nullptr;
    float *boxt_p = (need_amx && build_box) ? w.BoxT_pad.data() : nullptr;
    HeadStats *hs_p = hstats.data();
    const double *gain_p = gain.data(), *rho_p = rho.data();
    uint32_t C = w.C, D = w.D, Bc = w.Bc, G = w.G, ldc = w.ldc;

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
            for (uint32_t c = 0; c < C; ++c) {
                uint32_t prev = (c == 0u) ? (C - 1u) : (c - 1u);
                for (uint32_t d = 0; d < D; ++d)
                    topics[(size_t)c * D + d] = 0.8f * z[(size_t)c * D + d] + 0.6f * z[(size_t)prev * D + d];
            }
            for (uint32_t g = 0; g < G; ++g) {
                uint32_t chosen = (uint32_t)(splitmix64_next(st) % C);
                double r = rho_p[g], s1 = std::sqrt(1.0 - r * r);
                uint32_t q_h = h * G + g;
                for (uint32_t d = 0; d < D; ++d) {
                    // 65x anisotropic outlier control (kind == 2, calibrated to WD-CSD v6):
                    // 4 high-variance key channels (sd = 7.8 vs 0.12 = 65.0x) with tiny query projection
                    double q_scale = (kind == 2 && d < 4u) ? 0.02 : gain_p[d];
                    double qv = (r * (double)topics[(size_t)chosen * D + d] + s1 * rand_normal(st)) * q_scale;
                    q_p[(size_t)q_h * D + d] = round_to_bf16_f32((float)qv);
                }
            }
        }

        // Track exact FP64 dense attention on original unquantized (k_raw, v_raw) for KV group 0 (q_h = 0..G-1)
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
                for (uint32_t t = 0; t < live; ++t) {
                    for (uint32_t d = 0; d < D; ++d) {
                        double noise_sd = (kind == 2 && d < 4u) ? 7.8 : 0.12; // exact 65.0x anisotropy
                        float kf = round_to_bf16_f32((float)(((double)topics[(size_t)c * D + d] + noise_sd * rand_normal(st)) * gain_p[d]));
                        float vf = round_to_bf16_f32((float)std::tanh(0.9 * rand_normal(st) + 0.4 * (double)kf));
                        k_raw[t * D + d] = kf; v_raw[t * D + d] = vf;
                    }
                }
            }

            if (h == 0u) {
                for (uint32_t t = 0; t < live; ++t) {
                    const float *kr = &k_raw[t * D], *vr = &v_raw[t * D];
                    for (uint32_t g = 0; g < G; ++g) {
                        const float *qv = q_p + (size_t)g * D;
                        double dot = 0.0;
                        for (uint32_t d = 0; d < D; ++d) dot += (double)qv[d] * (double)kr[d];
                        double s = scale_d * dot;
                        double mn = std::max(r_m[g], s), al = std::exp(r_m[g] - mn), wt = std::exp(s - mn);
                        r_l[g] = r_l[g] * al + wt; r_m[g] = mn;
                        double *oa = &r_o[(size_t)g * D];
                        for (uint32_t d = 0; d < D; ++d) oa[d] = oa[d] * al + (double)vr[d] * wt;
                    }
                }
            }

            // Compute scales, quantize, and track exact quantization residuals
            float max_abs_k = 0.0f, max_abs_v = 0.0f;
            double v_min = 1e300, v_max = -1e300;
            for (uint32_t t = 0; t < live; ++t) {
                for (uint32_t d = 0; d < D; ++d) {
                    float kf = k_raw[t * D + d], vf = v_raw[t * D + d];
                    max_abs_k = std::max(max_abs_k, std::fabs(kf));
                    max_abs_v = std::max(max_abs_v, std::fabs(vf));
                    v_min = std::min(v_min, (double)vf);
                    v_max = std::max(v_max, (double)vf);
                    hs.vr = std::max(hs.vr, (double)std::fabs(vf));
                }
            }
            float ks = std::max(max_abs_k / 127.0f, std::ldexp(1.0f, -120));
            float vs_i8 = std::max(max_abs_v / 127.0f, std::ldexp(1.0f, -120));
            float vz_i4 = (float)v_min;
            float vs_i4 = std::max((float)((v_max - v_min) / 15.0), std::ldexp(1.0f, -120));

            if (mode != 0u) {
                ks_p[(size_t)h * C + c] = ks;
                vs_p[(size_t)h * C + c] = (mode == 3u) ? vs_i4 : vs_i8;
                if (mode == 3u) vz_p[(size_t)h * C + c] = vz_i4;
            }

            std::fill(mu_fp64.begin(), mu_fp64.end(), 0.0);
            for (uint32_t t = 0; t < live; ++t) {
                size_t gtok = (size_t)h * N + tok0 + t;
                double dk2 = 0.0;
                uint8_t q4_tmp[128];
                for (uint32_t d = 0; d < D; ++d) {
                    float kf = k_raw[t * D + d], vf = v_raw[t * D + d];
                    float k_st = kf, v_st = vf;
                    if (mode == 0u) {
                        kbf_p[gtok * D + d] = f32_to_bf16(kf);
                        vbf_p[gtok * D + d] = f32_to_bf16(vf);
                    } else {
                        int kq = std::max(-127, std::min(127, (int)std::llround((double)kf / (double)ks)));
                        ki8_p[gtok * D + d] = (int8_t)kq;
                        k_st = (float)kq * ks;
                        if (mode == 1u) {
                            int vq = std::max(-127, std::min(127, (int)std::llround((double)vf / (double)vs_i8)));
                            vi8_p[gtok * D + d] = (int8_t)vq;
                            v_st = (float)vq * vs_i8;
                        } else {
                            int vq4 = std::max(0, std::min(15, (int)std::llround(((double)vf - (double)vz_i4) / (double)vs_i4)));
                            q4_tmp[d] = (uint8_t)vq4;
                            v_st = (float)vq4 * vs_i4 + vz_i4;
                        }
                    }
                    k_stored[t * D + d] = k_st;
                    mu_fp64[d] += (double)k_st;
                    double ek = std::fabs((double)k_st - (double)kf);
                    dk2 += ek * ek;
                    hs.dkinf = std::max(hs.dkinf, ek);
                    hs.dv = std::max(hs.dv, std::fabs((double)v_st - (double)vf));
                    hs.vs = std::max(hs.vs, (double)std::fabs(v_st));
                }
                hs.dk2 = std::max(hs.dk2, std::sqrt(dk2));
                if (mode == 3u) pack_v_i4_split_half_k54(q4_tmp, &vi4_p[gtok * (D / 2)]);
            }

            // Store BF16 centroid mu and exact outward-rounded ball radius + optional 130 B DC-Box
            uint16_t *mu_dst = &mu_p[((size_t)h * C + c) * D];
            double mu_st[128];
            for (uint32_t d = 0; d < D; ++d) {
                uint16_t bf = f32_to_bf16((float)(mu_fp64[d] / (double)live));
                float mf = bf16_to_f32(bf);
                mu_dst[d] = bf; mu_st[d] = (double)mf;
                if (need_amx) {
                    mut_p[((size_t)h * D + d) * ldc + c] = mf;
                    amut_p[((size_t)h * D + d) * ldc + c] = std::fabs(mf);
                }
            }

            double max_dist = 0.0, b_true[128] = {}, max_b = 0.0;
            for (uint32_t t = 0; t < live; ++t) {
                double d2 = 0.0, k2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    double kv = (double)k_stored[t * D + d];
                    double diff = kv - mu_st[d];
                    d2 += diff * diff;
                    k2 += kv * kv;
                    hs.ksinf = std::max(hs.ksinf, std::fabs(kv) + std::fabs(mu_st[d]));
                    if (build_box) {
                        double ad = std::fabs(diff);
                        if (ad > b_true[d]) b_true[d] = ad;
                    }
                }
                max_dist = std::max(max_dist, std::sqrt(d2));
                hs.ks2 = std::max(hs.ks2, std::sqrt(k2) + std::sqrt(d2));
            }
            rad_p[(size_t)h * C + c] = ceil_f32((1.0 + std::ldexp(1.0, -40)) * max_dist);

            if (build_box) {
                for (uint32_t d = 0; d < D; ++d) max_b = std::max(max_b, b_true[d]);
                __fp16 bsc_h = ceil_f16_outward(max_b / 255.0);
                while ((double)(255.0f * (float)bsc_h) < max_b) {
                    uint16_t bits = 0; std::memcpy(&bits, &bsc_h, 2);
                    if (bits >= 0x7BFFu) break;
                    bits++; std::memcpy(&bsc_h, &bits, 2);
                }
                double bsc = (double)(float)bsc_h;
                bs_p[(size_t)h * C + c] = bsc_h;
                uint8_t *bq_dst = &bq_p[((size_t)h * C + c) * D];
                for (uint32_t d = 0; d < D; ++d) {
                    uint32_t qv = (bsc > 0.0) ? (uint32_t)std::ceil(b_true[d] / bsc) : 0u;
                    if (qv > 255u) qv = 255u;
                    while ((double)((float)qv * (float)bsc_h) < b_true[d] && qv < 255u) qv++;
                    bq_dst[d] = (uint8_t)qv;
                    if (need_amx) boxt_p[((size_t)h * D + d) * ldc + c] = (float)qv * (float)bsc_h;
                }
            }
        }
        if (h == 0u) {
            for (uint32_t g = 0; g < G; ++g) {
                if (r_l[g] > 0.0) {
                    for (uint32_t d = 0; d < D; ++d) ref_g0_p[(size_t)g * D + d] = r_o[(size_t)g * D + d] / r_l[g];
                }
            }
        }
        hs_p[h] = hs;
        dispatch_semaphore_signal(conc_sem);
    });

    for (const auto &hs : hstats) {
        w.delta_k2_max = std::max(w.delta_k2_max, hs.dk2);
        w.delta_kinf_max = std::max(w.delta_kinf_max, hs.dkinf);
        w.delta_v_max = std::max(w.delta_v_max, hs.dv);
        w.k_span2 = std::max(w.k_span2, hs.ks2);
        w.k_span_inf = std::max(w.k_span_inf, hs.ksinf);
        w.v_ref_inf = std::max(w.v_ref_inf, hs.vr);
        w.v_stored_inf = std::max(w.v_stored_inf, hs.vs);
    }
    return w;
}

// -------------------- FP64 Reference & Full 100% Head-Cluster Auditor --------------------

struct V51AuditResult {
    uint64_t total_hc = 0, viol_ub = 0, viol_lo_min = 0, viol_lo_mean = 0, viol_tail = 0, viol_box = 0;
    double min_slack_a = 1e30, min_slack_b = 1e30, avg_slack_ratio = 0.0;
};

static V51AuditResult audit_v51_fp64_parallel(
    const V51Workload &w, uint32_t length, uint32_t box_mode, uint32_t mean_anchor,
    const float *gpu_ub, const uint32_t *gpu_piv)
{
    uint32_t Hkv = w.Hkv, G = w.G, D = w.D, C = w.C, Bc = w.Bc, N = w.N;
    std::vector<V51AuditResult> per_h(Hkv);

    const float *qp = (const float *)w.Qbuf.contents;
    const uint16_t *kbf = (w.mode == 0u) ? (const uint16_t *)w.KbfBuf.contents : nullptr;
    const int8_t *ki8 = (w.mode != 0u) ? (const int8_t *)w.Ki8Buf.contents : nullptr;
    const float *ks_p = (w.mode != 0u) ? (const float *)w.KSbuf.contents : nullptr;
    const uint16_t *mu_p = (const uint16_t *)w.MuBuf.contents;
    const float *rad_p = (const float *)w.RadBuf.contents;
    const uint8_t *bq_p = (box_mode > 0u) ? (const uint8_t *)w.BoxU8Buf.contents : nullptr;
    const __fp16 *bs_p = (box_mode > 0u) ? (const __fp16 *)w.BoxScBuf.contents : nullptr;
    V51AuditResult *out_p = per_h.data();
    double scale = (double)w.scale;
    uint32_t mode = w.mode;

    dispatch_apply(Hkv, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h_idx) {
        uint32_t h = (uint32_t)h_idx;
        V51AuditResult r;
        for (uint32_t g = 0; g < G; ++g) {
            uint32_t qh = h * G + g;
            const float *qv = qp + (size_t)qh * D;
            double n2 = 0.0, l1 = 0.0;
            for (uint32_t d = 0; d < D; ++d) { n2 += (double)qv[d] * (double)qv[d]; l1 += std::fabs((double)qv[d]); }
            float q_norm = std::sqrt((float)n2 + 1e-34f), q_l1 = (float)l1;
            double best_anc_a = -1e300, best_anc_b = -1e300, piv_mx = -1e300;
            uint32_t piv = gpu_piv[qh];

            for (uint32_t c = 0; c < C; ++c) {
                uint32_t tok0 = c * Bc;
                if (tok0 >= length) continue;
                r.total_hc++;
                uint32_t live = std::min(Bc, length - tok0);
                float ks = (mode != 0u) ? ks_p[(size_t)h * C + c] : 1.0f;
                double mn = 1e300, mx = -1e300, sum_x = 0.0;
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
                    double x = scale * dot;
                    mn = std::min(mn, x); mx = std::max(mx, x); sum_x += x;
                }
                double mean_x = sum_x / (double)live;

                // Check GPU-computed UB directly against true FP64 max logit!
                double g_ub = (double)gpu_ub[(size_t)qh * C + c];
                if (mx > g_ub) { r.viol_ub++; if (live < Bc) r.viol_tail++; if (box_mode > 0u) r.viol_box++; }

                // Also independently evaluate CPU v5.1 lo_min / lo_mean for anchor certification
                const uint16_t *mu_c = mu_p + ((size_t)h * C + c) * D;
                double mid_d = 0.0, abs_d = 0.0, box_d = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    float pr = bf16_to_f32(mu_c[d]) * qv[d];
                    mid_d += (double)pr; abs_d += std::fabs((double)pr);
                    if (box_mode > 0u) {
                        box_d += std::fabs((double)qv[d]) * ((double)bq_p[((size_t)h * C + c) * D + d] * (double)(float)bs_p[(size_t)h * C + c]);
                    }
                }
                bool mvalid = (((c + 1u) * Bc) <= length) || (length == N);
                float ub_cpu = 0.0f, lo_a = 0.0f, lo_b = 0.0f;
                eval_v51_bounds_cpu((float)mid_d * w.scale, (float)abs_d * w.scale, q_norm, q_l1,
                                    rad_p[(size_t)h * C + c], (float)box_d, w.scale, box_mode, 0u, mvalid, ub_cpu, lo_a);
                eval_v51_bounds_cpu((float)mid_d * w.scale, (float)abs_d * w.scale, q_norm, q_l1,
                                    rad_p[(size_t)h * C + c], (float)box_d, w.scale, box_mode, 1u, mvalid, ub_cpu, lo_b);

                if ((double)lo_a > mn) { r.viol_lo_min++; if (live < Bc) r.viol_tail++; }
                if (mvalid && ((double)lo_b > mean_x && (double)lo_b > mn)) {
                    r.viol_lo_mean++; if (live < Bc) r.viol_tail++;
                }
                if ((double)lo_a > best_anc_a) best_anc_a = (double)lo_a;
                if ((double)lo_b > best_anc_b) best_anc_b = (double)lo_b;
                if (c == piv) piv_mx = mx;
                r.avg_slack_ratio += (g_ub - mx);
            }
            double anc_used = (mean_anchor != 0u) ? best_anc_b : best_anc_a;
            if (length > 0u) {
                r.min_slack_a = std::min(r.min_slack_a, piv_mx - best_anc_a);
                r.min_slack_b = std::min(r.min_slack_b, piv_mx - anc_used);
            }
        }
        out_p[h] = r;
    });

    V51AuditResult tot;
    for (const auto &r : per_h) {
        tot.total_hc += r.total_hc; tot.viol_ub += r.viol_ub;
        tot.viol_lo_min += r.viol_lo_min; tot.viol_lo_mean += r.viol_lo_mean;
        tot.viol_tail += r.viol_tail; tot.viol_box += r.viol_box;
        tot.min_slack_a = std::min(tot.min_slack_a, r.min_slack_a);
        tot.min_slack_b = std::min(tot.min_slack_b, r.min_slack_b);
        tot.avg_slack_ratio += r.avg_slack_ratio;
    }
    if (tot.total_hc > 0) tot.avg_slack_ratio /= (double)tot.total_hc;
    return tot;
}

static std::vector<double> compute_fp64_ref_v51(
    const V51Workload &w, uint32_t length, uint32_t nCheckH,
    const uint32_t *keptBlks, const uint32_t *keptCnt)
{
    uint32_t Hc = std::min(w.Hq, nCheckH);
    std::vector<double> out((size_t)Hc * w.D, 0.0);
    if (length == 0u) return out;
    const float *qp = (const float *)w.Qbuf.contents;
    const uint16_t *kbf = (w.mode == 0u) ? (const uint16_t *)w.KbfBuf.contents : nullptr;
    const uint16_t *vbf = (w.mode == 0u) ? (const uint16_t *)w.VbfBuf.contents : nullptr;
    const int8_t *ki8 = (w.mode != 0u) ? (const int8_t *)w.Ki8Buf.contents : nullptr;
    const float *ks = (w.mode != 0u) ? (const float *)w.KSbuf.contents : nullptr;
    const int8_t *vi8 = (w.mode == 1u) ? (const int8_t *)w.Vi8Buf.contents : nullptr;
    const uint8_t *vi4 = (w.mode == 3u) ? (const uint8_t *)w.Vi4Buf.contents : nullptr;
    const float *vs = (w.mode != 0u) ? (const float *)w.VSbuf.contents : nullptr;
    const float *vz = (w.mode == 3u) ? (const float *)w.VZbuf.contents : nullptr;
    uint32_t liveN = std::min(w.N, length);

    for (uint32_t qh = 0; qh < Hc; ++qh) {
        uint32_t h = qh / w.G; const float *qv = qp + (size_t)qh * w.D;
        double m = -1e300, l = 0.0; std::vector<double> acc(w.D, 0.0);
        auto visit_blk = [&](uint32_t c) {
            uint32_t tok0 = c * w.Bc, live = std::min(w.Bc, liveN - tok0);
            float ksc = (w.mode != 0u) ? ks[(size_t)h * w.C + c] : 1.0f;
            float vsc = (w.mode != 0u) ? vs[(size_t)h * w.C + c] : 1.0f;
            float vzc = (w.mode == 3u) ? vz[(size_t)h * w.C + c] : 0.0f;
            for (uint32_t t = 0; t < live; ++t) {
                size_t gtok = (size_t)h * w.N + tok0 + t;
                double dot = 0.0;
                if (w.mode == 0u) {
                    const uint16_t *kb = kbf + gtok * w.D;
                    for (uint32_t d = 0; d < w.D; ++d) dot += (double)qv[d] * (double)bf16_to_f32(kb[d]);
                } else {
                    const int8_t *ki = ki8 + gtok * w.D;
                    for (uint32_t d = 0; d < w.D; ++d) dot += (double)qv[d] * (double)((float)ki[d] * ksc);
                }
                double s = (double)w.scale * dot;
                double mn = std::max(m, s), al = std::exp(m - mn), wt = std::exp(s - mn);
                l = l * al + wt; m = mn;
                if (w.mode == 0u) {
                    const uint16_t *vb = vbf + gtok * w.D;
                    for (uint32_t d = 0; d < w.D; ++d) acc[d] = acc[d] * al + (double)bf16_to_f32(vb[d]) * wt;
                } else if (w.mode == 1u) {
                    const int8_t *vi = vi8 + gtok * w.D;
                    for (uint32_t d = 0; d < w.D; ++d) acc[d] = acc[d] * al + (double)((float)vi[d] * vsc) * wt;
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
            for (uint32_t bi = 0; bi < cnt; ++bi) visit_blk(keptBlks[(size_t)qh * w.C + bi]);
        } else {
            for (uint32_t c = 0; c < w.C; ++c) if (c * w.Bc < liveN) visit_blk(c);
        }
        if (l > 0.0) for (uint32_t d = 0; d < w.D; ++d) out[(size_t)qh * w.D + d] = acc[d] / l;
    }
    return out;
}

// -------------------- 8P->2P-AMX Screener (for GPU vs AMX Comparison + BOXED AMX) --------------------

struct AmxScratch {
    std::vector<float> absQ, normQ, l1Q, mid_all, abs_all, box_all, ub_all;
};
static AmxScratch prep_amx_scratch(const V51Workload &w, bool has_box) {
    AmxScratch s;
    s.absQ.resize((size_t)w.Hq * w.D); s.normQ.resize(w.Hq); s.l1Q.resize(w.Hq);
    s.mid_all.assign((size_t)w.Hq * w.ldc, 0.0f);
    s.abs_all.assign((size_t)w.Hq * w.ldc, 0.0f);
    if (has_box) s.box_all.assign((size_t)w.Hq * w.ldc, 0.0f);
    s.ub_all.assign((size_t)w.Hq * w.C, 0.0f);
    const float *qp = (const float *)w.Qbuf.contents;
    for (uint32_t qh = 0; qh < w.Hq; ++qh) {
        double n2 = 0.0, l1 = 0.0;
        for (uint32_t d = 0; d < w.D; ++d) {
            float qv = qp[(size_t)qh * w.D + d];
            s.absQ[(size_t)qh * w.D + d] = std::fabs(qv);
            n2 += (double)qv * (double)qv; l1 += std::fabs((double)qv);
        }
        s.normQ[qh] = std::sqrt((float)n2 + 1e-34f); s.l1Q[qh] = (float)l1;
    }
    return s;
}

static void run_amx_screen_v51(
    const V51Workload &w, AmxScratch &sc, uint32_t box_mode, uint32_t mean_anchor,
    uint32_t *hblk_out, uint32_t *hcnt_out, uint32_t *piv_out)
{
    uint32_t Hkv = w.Hkv, G = w.G, D = w.D, C = w.C, ldc = w.ldc, N = w.N;
    const float *qp = (const float *)w.Qbuf.contents, *aqp = sc.absQ.data();
    const float *nqp = sc.normQ.data(), *l1p = sc.l1Q.data();
    const float *mutp = w.MuT_pad.data(), *amutp = w.AbsMuT_pad.data();
    const float *boxtp = (box_mode > 0u) ? w.BoxT_pad.data() : nullptr;
    const float *radp = (const float *)w.RadBuf.contents;
    float *midp = sc.mid_all.data(), *absp = sc.abs_all.data(), *boxp = (box_mode > 0u) ? sc.box_all.data() : nullptr;
    float *ubp = sc.ub_all.data();
    float scale = w.scale, margin = w.margin;

    dispatch_apply(Hkv, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t h_idx) {
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        uint32_t h = (uint32_t)h_idx;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)G, (int)C, (int)D,
                    scale, qp + (size_t)h * G * D, (int)D, mutp + (size_t)h * D * ldc, (int)ldc,
                    0.0f, midp + (size_t)h * G * ldc, (int)ldc);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)G, (int)C, (int)D,
                    scale, aqp + (size_t)h * G * D, (int)D, amutp + (size_t)h * D * ldc, (int)ldc,
                    0.0f, absp + (size_t)h * G * ldc, (int)ldc);
        if (box_mode > 0u) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)G, (int)C, (int)D,
                        1.0f, aqp + (size_t)h * G * D, (int)D, boxtp + (size_t)h * D * ldc, (int)ldc,
                        0.0f, boxp + (size_t)h * G * ldc, (int)ldc);
        }
        const float *rad_h = radp + (size_t)h * C;
        for (uint32_t g = 0; g < G; ++g) {
            uint32_t qh = h * G + g;
            const float *mrow = midp + (size_t)qh * ldc, *arow = absp + (size_t)qh * ldc;
            const float *brow = (box_mode > 0u) ? (boxp + (size_t)qh * ldc) : nullptr;
            float *ub_row = ubp + (size_t)qh * C;
            float ba = -1e30f; uint32_t bp = 0u;
            for (uint32_t c = 0; c < C; ++c) {
                float ub = 0.0f, lo = 0.0f;
                eval_v51_bounds_cpu(mrow[c], arow[c], nqp[qh], l1p[qh], rad_h[c],
                                    brow ? brow[c] : 0.0f, scale, box_mode, mean_anchor, true, ub, lo);
                ub_row[c] = ub;
                if (lo > ba) { ba = lo; bp = c; }
            }
            piv_out[qh] = bp;
            float tau = ba - margin;
            uint32_t cnt = 0u;
            uint32_t *dst = hblk_out + (size_t)qh * C;
            for (uint32_t c = 0; c < C; ++c) if (c * 32u < N && ub_row[c] >= tau) dst[cnt++] = c;
            hcnt_out[qh] = cnt;
        }
    });
}

// -------------------- Metal Timing + Tick-#2 Steady-State SMC Harness --------------------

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
    double gpuph_mhz = 0.0; int gpuph_p6_locked = 0;
};

static GpuBenchResult run_gpu_p6_bench(
    m1max_sense_ctx_t *sense, id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pWarm, id<MTLBuffer> scratchBuf,
    bool measure_smc_tick2, void (^encode_one)(id<MTLComputeCommandEncoder> e))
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

    for (int attempt = 0; attempt < 3; ++attempt) {
        warmup_p6(queue, pWarm, scratchBuf);
        NSMutableArray<id<MTLCommandBuffer>> *pre = [NSMutableArray arrayWithCapacity:6];
        for (int i = 0; i < 6; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int k = 0; k < decodes_per_cb; ++k) encode_one(e);
            [e endEncoding]; [cb commit]; [pre addObject:cb];
        }
        [pre[5] waitUntilCompleted];

        SmcTickTracker tr = smc_tracker_start(sense);
        m1max_ior_snapshot_t s0 = {}, s1 = {};
        m1max_ior_snapshot(sense, &s0);
        uint64_t t_start = m1max_read_cntvct(), t_poll = t_start;

        const int QDEPTH = 8;
        id<MTLCommandBuffer> ring[QDEPTH];
        for (int q = 0; q < QDEPTH; ++q) ring[q] = nil;
        us.clear(); int cbs_done = 0, total_decodes = 0;
        bool smc_ready = !measure_smc_tick2;

        for (int i = 0; i < 2000; ++i) {
            int slot = i % QDEPTH;
            if (ring[slot] != nil) {
                [ring[slot] waitUntilCompleted];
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
            bool time_ok = measure_smc_tick2 ? (smc_ready || elapsed_s >= 2.25) : (elapsed_s >= 0.16);
            if (time_ok && i >= 20) break;

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int k = 0; k < decodes_per_cb; ++k) encode_one(e);
            [e endEncoding]; [cb commit];
            ring[slot] = cb; total_decodes += decodes_per_cb;
        }
        for (int q = 0; q < QDEPTH; ++q) {
            if (ring[q] != nil) {
                [ring[q] waitUntilCompleted];
                double cb_us = (ring[q].GPUEndTime - ring[q].GPUStartTime) * 1e6;
                if (cbs_done >= 3 && cb_us > 0.0) us.push_back(cb_us / (double)decodes_per_cb);
                cbs_done++; ring[q] = nil;
            }
        }
        if (measure_smc_tick2 && !smc_steady.valid) smc_steady = smc_read_fallback(sense);
        m1max_ior_snapshot(sense, &s1);
        delta = {}; m1max_ior_compute_delta(&s0, &s1, total_decodes, &delta);
        total_decodes_final = total_decodes;
#if HAVE_M1MAX_SENSE
        if (delta.gpu_energy_nj > 0 && std::isfinite(delta.gpu_tok_per_joule) && delta.gpuph_p6_locked == 1) break;
#else
        break;
#endif
    }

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
    return r;
}

static double time_single_stage_us(id<MTLCommandQueue> queue, void (^enc)(id<MTLComputeCommandEncoder> e)) {
    // Quick P6-warmed median of 15 CBs (8 reps/CB for sub-100us stages)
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

int main(int argc, char **argv) {
    @autoreleasepool {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <dory_l5_real_inputs.bin> <out_data_dir> [stage]\n", argv[0]);
            fprintf(stderr, "  stages: selftest | all | s_8k | s_32k | s_64k | s_128k | s_256k | s_512k_bf16 | s_512k_q |\n"
                            "          d_8k | d_32k | d_128k | d_512k_bf16 | d_512k_q | boxed_iso_aniso | boxed_dory_8k_32k |\n"
                            "          boxed_dory_128k | boxed_dory_512k | gpu_vs_amx_s128 | gpu_vs_amx_d128 |\n"
                            "          gpu_vs_amx_s512 | gpu_vs_amx_d512\n");
            return 1;
        }
        std::string bundlePath = argv[1];
        std::string outDir = argv[2];
        std::string stage = (argc >= 4) ? argv[3] : "all";

        bool need_dory = (stage == "all" || stage == "selftest" || stage.rfind("d_", 0) == 0 ||
                          stage.find("dory") != std::string::npos || stage.find("_d128") != std::string::npos ||
                          stage.find("_d512") != std::string::npos);
        DoryRealBundle dory;
        if (need_dory) dory = load_dory_bundle(bundlePath);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        // Strict IEEE-754 safe math library for certified screen + compact kernels (0 FMA contraction, exact NaN/Inf!)
        MTLCompileOptions *coptsSafe = [MTLCompileOptions new];
        coptsSafe.mathMode = MTLMathModeSafe;
        id<MTLLibrary> libSafe = [dev newLibraryWithSource:kV51Shaders options:coptsSafe error:&err];
        if (!libSafe) { fprintf(stderr, "Metal safe compile err: %s\n", [[err localizedDescription] UTF8String]); return 1; }
        // Standard hardware-FMA library for bandwidth/SFU gather + reduce + dense (live-audited vs FP64 & FTZ bound!)
        id<MTLLibrary> libFast = [dev newLibraryWithSource:kV51Shaders options:nil error:&err];
        if (!libFast) { fprintf(stderr, "Metal fast compile err: %s\n", [[err localizedDescription] UTF8String]); return 1; }

        id<MTLComputePipelineState> pDenseG4   = makePSO(dev, libFast, @"dense_bf16_flash_gqa_g4");
        id<MTLComputePipelineState> pDenseG3   = makePSO(dev, libFast, @"dense_bf16_flash_gqa_g3");
        NSArray<id<MTLComputePipelineState>> *pScrG4 = @[ makePSO(dev, libSafe, @"v51_screen_g4_ball"),
                                                          makePSO(dev, libSafe, @"v51_screen_g4_box"),
                                                          makePSO(dev, libSafe, @"v51_screen_g4_hybrid") ];
        NSArray<id<MTLComputePipelineState>> *pScrG3 = @[ makePSO(dev, libSafe, @"v51_screen_g3_ball"),
                                                          makePSO(dev, libSafe, @"v51_screen_g3_box"),
                                                          makePSO(dev, libSafe, @"v51_screen_g3_hybrid") ];
        id<MTLComputePipelineState> pCompact   = makePSO(dev, libSafe, @"v51_compact_rows");
        id<MTLComputePipelineState> pGathBF16  = makePSO(dev, libFast, @"v51_gather_bf16");
        id<MTLComputePipelineState> pGathI8    = makePSO(dev, libFast, @"v51_gather_int8_kv");
        id<MTLComputePipelineState> pGathI4    = makePSO(dev, libFast, @"v51_gather_int8k_int4v");
        id<MTLComputePipelineState> pReduce    = makePSO(dev, libFast, @"v51_stage2_reduce");
        id<MTLComputePipelineState> pWarm      = makePSO(dev, libFast, @"p6_warmup_fma");

        m1max_sense_ctx_t *sense = m1max_sense_create();
        if (!sense) { fprintf(stderr, "Failed to init sense\n"); return 1; }

        const uint32_t MAX_C = 16384u, MAX_SPLITS = 64u, MAX_SSCR = 64u, DENSE_SPLITS = 128u;
        id<MTLBuffer> scratchBuf = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> UBbuf   = [dev newBufferWithLength:(size_t)32 * MAX_C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PAnc    = [dev newBufferWithLength:(size_t)32 * MAX_SSCR * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PPiv    = [dev newBufferWithLength:(size_t)32 * MAX_SSCR * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PPois   = [dev newBufferWithLength:(size_t)32 * MAX_SSCR * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> HBlks   = [dev newBufferWithLength:(size_t)32 * MAX_C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> HCnt    = [dev newBufferWithLength:(size_t)32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PivOut  = [dev newBufferWithLength:(size_t)32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PoisOut = [dev newBufferWithLength:(size_t)32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PartO   = [dev newBufferWithLength:(size_t)32 * DENSE_SPLITS * 128 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PartML  = [dev newBufferWithLength:(size_t)32 * DENSE_SPLITS * 8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> FinO    = [dev newBufferWithLength:(size_t)32 * 128 * 4 options:MTLResourceStorageModeShared];
        // Second compaction slot for 2-slot AMX braiding
        id<MTLBuffer> HBlks2  = [dev newBufferWithLength:(size_t)32 * MAX_C * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> HCnt2   = [dev newBufferWithLength:(size_t)32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PivOut2 = [dev newBufferWithLength:(size_t)32 * 4 options:MTLResourceStorageModeShared];

        auto choose_s_scr = [](uint32_t C) -> uint32_t { return (C <= 256u) ? 16u : ((C <= 4096u) ? 32u : 64u); };
        auto choose_chunk_c = [](uint32_t C) -> uint32_t { return (C <= 256u) ? 4u : ((C <= 4096u) ? 8u : 16u); };
        auto choose_max_s = [&](uint32_t C) -> uint32_t {
            uint32_t chk = choose_chunk_c(C);
            return std::min(MAX_SPLITS, std::max(1u, (C + chk - 1u) / chk));
        };

        auto encode_dense = ^(id<MTLComputeCommandEncoder> e, const V51Workload &w, uint32_t len, id<MTLBuffer> outBuf) {
            uint32_t nSp = (w.C > 1024u) ? 128u : 64u;
            nSp = std::max(1u, std::min(w.C, nSp));
            float sc = w.scale * 1.4426950408889634f;
            [e setComputePipelineState:(w.G == 4u ? pDenseG4 : pDenseG3)];
            [e setBuffer:w.Qbuf offset:0 atIndex:0]; [e setBuffer:w.KbfBuf offset:0 atIndex:1];
            [e setBuffer:w.VbfBuf offset:0 atIndex:2]; [e setBuffer:PartO offset:0 atIndex:3];
            [e setBuffer:PartML offset:0 atIndex:4]; [e setBytes:&w.Hkv length:4 atIndex:5];
            [e setBytes:&w.N length:4 atIndex:6]; [e setBytes:&len length:4 atIndex:7];
            [e setBytes:&nSp length:4 atIndex:8]; [e setBytes:&sc length:4 atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake(nSp, w.Hkv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            uint32_t zero_c = 1u;
            [e setComputePipelineState:pReduce];
            [e setBuffer:PartO offset:0 atIndex:0]; [e setBuffer:PartML offset:0 atIndex:1];
            [e setBuffer:HCnt offset:0 atIndex:2]; [e setBuffer:outBuf offset:0 atIndex:3];
            [e setBytes:&nSp length:4 atIndex:4]; [e setBytes:&zero_c length:4 atIndex:5];
            [e setBytes:&nSp length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(w.Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto encode_v51_screen = ^(id<MTLComputeCommandEncoder> e, const V51Workload &w, uint32_t len, uint32_t box_mode, uint32_t ma) {
            uint32_t s_scr = choose_s_scr(w.C);
            [e setComputePipelineState:(w.G == 4u ? pScrG4[box_mode] : pScrG3[box_mode])];
            [e setBuffer:w.Qbuf offset:0 atIndex:0]; [e setBuffer:w.MuBuf offset:0 atIndex:1];
            [e setBuffer:w.RadBuf offset:0 atIndex:2]; [e setBuffer:w.BoxU8Buf offset:0 atIndex:3];
            [e setBuffer:w.BoxScBuf offset:0 atIndex:4]; [e setBuffer:UBbuf offset:0 atIndex:5];
            [e setBuffer:PAnc offset:0 atIndex:6]; [e setBuffer:PPiv offset:0 atIndex:7];
            [e setBuffer:PPois offset:0 atIndex:8]; [e setBytes:&w.Hkv length:4 atIndex:9];
            [e setBytes:&w.N length:4 atIndex:10]; [e setBytes:&w.C length:4 atIndex:11];
            [e setBytes:&len length:4 atIndex:12]; [e setBytes:&s_scr length:4 atIndex:13];
            [e setBytes:&w.scale length:4 atIndex:14]; [e setBytes:&ma length:4 atIndex:15];
            [e dispatchThreadgroups:MTLSizeMake(s_scr, w.Hkv, 1) threadsPerThreadgroup:MTLSizeMake(w.G * 32u, 1, 1)];
        };

        auto encode_v51_compact = ^(id<MTLComputeCommandEncoder> e, const V51Workload &w, uint32_t len) {
            uint32_t s_scr = choose_s_scr(w.C);
            [e setComputePipelineState:pCompact];
            [e setBuffer:UBbuf offset:0 atIndex:0]; [e setBuffer:PAnc offset:0 atIndex:1];
            [e setBuffer:PPiv offset:0 atIndex:2]; [e setBuffer:PPois offset:0 atIndex:3];
            [e setBuffer:HBlks offset:0 atIndex:4]; [e setBuffer:HCnt offset:0 atIndex:5];
            [e setBuffer:PivOut offset:0 atIndex:6]; [e setBuffer:PoisOut offset:0 atIndex:7];
            [e setBytes:&w.C length:4 atIndex:8]; [e setBytes:&len length:4 atIndex:9];
            [e setBytes:&s_scr length:4 atIndex:10]; [e setBytes:&w.margin length:4 atIndex:11];
            [e dispatchThreadgroups:MTLSizeMake(w.Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto encode_v51_gather = ^(id<MTLComputeCommandEncoder> e, const V51Workload &w, uint32_t len,
                                   id<MTLBuffer> hblks, id<MTLBuffer> hcnt, id<MTLBuffer> pivb) {
            uint32_t maxS = choose_max_s(w.C), chkC = choose_chunk_c(w.C);
            float sc = w.scale * 1.4426950408889634f;
            id<MTLComputePipelineState> pG = (w.mode == 0u) ? pGathBF16 : ((w.mode == 1u) ? pGathI8 : pGathI4);
            [e setComputePipelineState:pG];
            [e setBuffer:w.Qbuf offset:0 atIndex:0]; [e setBuffer:w.KbfBuf offset:0 atIndex:1];
            [e setBuffer:w.VbfBuf offset:0 atIndex:2]; [e setBuffer:w.Ki8Buf offset:0 atIndex:3];
            [e setBuffer:w.KSbuf offset:0 atIndex:4]; [e setBuffer:w.Vi8Buf offset:0 atIndex:5];
            [e setBuffer:w.Vi4Buf offset:0 atIndex:6]; [e setBuffer:w.VSbuf offset:0 atIndex:7];
            [e setBuffer:w.VZbuf offset:0 atIndex:8]; [e setBuffer:w.MuBuf offset:0 atIndex:9];
            [e setBuffer:pivb offset:0 atIndex:10]; [e setBuffer:hblks offset:0 atIndex:11];
            [e setBuffer:hcnt offset:0 atIndex:12]; [e setBuffer:PartO offset:0 atIndex:13];
            [e setBuffer:PartML offset:0 atIndex:14]; [e setBytes:&w.Hq length:4 atIndex:15];
            [e setBytes:&w.G length:4 atIndex:16]; [e setBytes:&w.N length:4 atIndex:17];
            [e setBytes:&w.C length:4 atIndex:18]; [e setBytes:&len length:4 atIndex:19];
            [e setBytes:&maxS length:4 atIndex:20]; [e setBytes:&chkC length:4 atIndex:21];
            [e setBytes:&sc length:4 atIndex:22];
            [e dispatchThreadgroups:MTLSizeMake(w.Hq, maxS, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        auto encode_v51_reduce = ^(id<MTLComputeCommandEncoder> e, const V51Workload &w, id<MTLBuffer> hcnt, id<MTLBuffer> outBuf) {
            uint32_t maxS = choose_max_s(w.C), chkC = choose_chunk_c(w.C), dyn = 0u;
            [e setComputePipelineState:pReduce];
            [e setBuffer:PartO offset:0 atIndex:0]; [e setBuffer:PartML offset:0 atIndex:1];
            [e setBuffer:hcnt offset:0 atIndex:2]; [e setBuffer:outBuf offset:0 atIndex:3];
            [e setBytes:&maxS length:4 atIndex:4]; [e setBytes:&chkC length:4 atIndex:5];
            [e setBytes:&dyn length:4 atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(w.Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

        // Full zero-host-sync 4-kernel GPU-resident v5.1 pipeline inside ONE Metal command buffer!
        auto encode_v51_full = ^(id<MTLComputeCommandEncoder> e, const V51Workload &w, uint32_t len,
                                 uint32_t box_mode, uint32_t ma, id<MTLBuffer> outBuf) {
            encode_v51_screen(e, w, len, box_mode, ma);
            encode_v51_compact(e, w, len);
            encode_v51_gather(e, w, len, HBlks, HCnt, PivOut);
            encode_v51_reduce(e, w, HCnt, outBuf);
        };

        // ==================== Portable Selftest (passes under HAVE_M1MAX_SENSE=0/1!) ====================
        if (stage == "selftest") {
            // 1. Exact split-half int8k_int4v wire test (kernels#54 §1.3) + fp16_ru outward test (weft-loom#55)
            uint8_t q4[128], packed[64];
            for (uint32_t d = 0; d < 128u; ++d) q4[d] = (uint8_t)((d * 7u + 3u) & 15u);
            pack_v_i4_split_half_k54(q4, packed);
            bool wire_ok = true;
            for (uint32_t j = 0; j < 64u; ++j) {
                if ((packed[j] & 15u) != q4[j] || ((packed[j] >> 4) & 15u) != q4[j + 64u]) wire_ok = false;
            }
            __fp16 h_rne = (__fp16)0.126f;
            __fp16 h_ru  = ceil_f16_outward(0.126);
            bool fp16_ru_ok = ((double)(float)h_rne < 0.126) && ((double)(float)h_ru >= 0.126);
            // 2. Non-divisible tail N=8205 + partial mask length=4077 + length=0 + NaN poison + BOXED!
            V51Workload w = build_v51_workload(dev, 0, nullptr, 8205u, 3u, true, false, 0x517E5701ULL);
            auto run_one_check = [&](uint32_t len, uint32_t bmode, uint32_t ma) -> bool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                encode_v51_full(e, w, len, bmode, ma, FinO);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                V51AuditResult ar = audit_v51_fp64_parallel(w, len, bmode, ma, (const float *)UBbuf.contents, (const uint32_t *)PivOut.contents);
                std::vector<double> ref_kept = compute_fp64_ref_v51(w, len, 4u, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                double err_kept = 0.0; const float *got = (const float *)FinO.contents;
                for (uint32_t i = 0; i < 4u * 128u; ++i) err_kept = std::max(err_kept, std::fabs((double)got[i] - ref_kept[i]));
                if (len == 0u) return (err_kept == 0.0 && ar.viol_ub == 0);
                return (ar.viol_ub == 0 && ar.viol_lo_min == 0 && ar.viol_lo_mean == 0 && ar.viol_tail == 0 &&
                        ar.min_slack_b > 0.0 && err_kept > 0.0 && err_kept <= 1e-4);
            };
            bool ok_tail = run_one_check(8205u, 2u, 1u);
            bool ok_part = run_one_check(4077u, 2u, 1u);
            bool ok_zero = run_one_check(0u, 0u, 1u);
            // Poison NaN propagation test (no host crash, Out[0] == NaN)
            ((float *)w.Qbuf.contents)[0] = std::numeric_limits<float>::quiet_NaN();
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                encode_v51_full(e, w, 8205u, 0u, 1u, FinO);
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            bool ok_pois = (((const uint32_t *)HCnt.contents)[0] == 0xFFFFFFFFu && std::isnan(((const float *)FinO.contents)[0]));
            printf("[SELFTEST v5.1 HAVE_M1MAX_SENSE=%d] wire_k54=%d fp16_ru=%d tail8205_boxed=%d partial4077=%d len0=%d poison_nan=%d\n",
                   (int)HAVE_M1MAX_SENSE, (int)wire_ok, (int)fp16_ru_ok, (int)ok_tail, (int)ok_part, (int)ok_zero, (int)ok_pois);
            m1max_sense_destroy(sense);
            return (wire_ok && fp16_ru_ok && ok_tail && ok_part && ok_zero && ok_pois) ? 0 : 1;
        }

        // ==================== CSV / Certificate Output Setup ====================
        auto open_csv = [](const std::string &path, const char *hdr, bool trunc) -> std::ofstream {
            bool need = trunc;
            if (!trunc) { std::ifstream chk(path); need = (!chk.good() || chk.peek() == std::ifstream::traits_type::eof()); }
            std::ofstream ofs(path, trunc ? std::ios::trunc : std::ios::app);
            if (need) ofs << hdr;
            return ofs;
        };

        const char *hdr_xs =
            "workload,N,C,Hq,Hkv,G,arm,kv_mode,anchor_mode,box_mode,"
            "e2e_gpu_us,e2e_min_us,e2e_p95_us,eager_single_cb_us,screen_us,compact_us,gather_us,reduce_us,"
            "speedup_vs_dense_bf16,pruned_pct,active_clusters_total,gp_active_frac,"
            "gfx_dcs_rd_mb,group13_slc_hit_rate,gpu_mj_per_decode,gpu_tok_per_joule,"
            "e2e_soc_mj_per_decode,e2e_soc_tok_per_joule,smc_phpc_w,smc_pmvr_w,smc_soc_compute_w,"
            "gpuph_weighted_mhz,gpuph_p6_locked,cert_violations,"
            "linf_vs_stored_kept_fp64,stored_kept_bound_ftz,linf_vs_orig_dense_fp64,total_bound_ftz\n";

        const char *hdr_box =
            "regime,workload,N,Hq,Hkv,G,pipeline,box_mode,anchor_mode,"
            "pruned_pct,active_clusters_total,avg_ub_slack,"
            "screen_us,compact_us,gather_us,reduce_us,e2e_us,speedup_vs_ball_only,speedup_vs_dense_bf16,"
            "gfx_dcs_rd_mb,cpu_dcs_rd_mb,group13_slc_hit_rate,"
            "gpu_mj_per_decode,e2e_soc_mj_per_decode,smc_phpc_w,smc_pmvr_w,smc_soc_compute_w,"
            "gpuph_weighted_mhz,gpuph_p6_locked,cert_violations,linf_vs_stored_kept_fp64,braid_vs_solo_diff\n";

        bool tall = (stage == "all");
        std::ofstream f_xs  = open_csv(outDir + "/wdcsd_v5_1_cross_silicon.csv", hdr_xs, tall || stage == "s_8k");
        std::ofstream f_box = open_csv(outDir + "/wdcsd_v5_1_boxed_hybrid.csv",  hdr_box, tall || stage == "boxed_iso_aniso");

        struct CertEntry {
            std::string name, kv_mode, box_mode, anchor_mode;
            uint32_t Hq, Hkv, G, N, C, length;
            uint64_t total_hc, viol_ub, viol_lo_min, viol_lo_mean, viol_tail, viol_box;
            double min_slack_b, pruned_pct, linf_kept, bound_kept_ftz, linf_orig, bound_tot_ftz, bound_tot_sm86;
        };
        std::vector<CertEntry> certs;

        auto mode_name = [](uint32_t m) -> const char* { return (m == 0u) ? "bf16" : ((m == 1u) ? "int8_kv" : "int8k_int4v"); };
        auto bmode_name = [](uint32_t b) -> const char* { return (b == 0u) ? "ball_only" : ((b == 1u) ? "dc_box_only" : "hybrid_min"); };

        auto compute_q_norms_max = [](const V51Workload &w, uint32_t nH, double &q2_mx, double &q1_mx) {
            q2_mx = 0.0; q1_mx = 0.0;
            const float *qp = (const float *)w.Qbuf.contents;
            for (uint32_t qh = 0; qh < std::min(w.Hq, nH); ++qh) {
                double n2 = 0.0, n1 = 0.0;
                for (uint32_t d = 0; d < w.D; ++d) {
                    double v = (double)qp[(size_t)qh * w.D + d];
                    n2 += v * v; n1 += std::fabs(v);
                }
                q2_mx = std::max(q2_mx, std::sqrt(n2)); q1_mx = std::max(q1_mx, n1);
            }
        };

        // Evaluate cross-silicon context length: phase_mask bit 0 = bf16 (dense + v51 bf16), bit 1 = int8_kv + int8k_int4v
        auto eval_cross_silicon_ctx = [&](int kind, const std::string &wl, uint32_t N, uint64_t seed,
                                          int phase_mask, double dense_us_override) {
            double dense_us = dense_us_override;
            uint32_t nCheck = (kind == 1) ? 3u : 4u; // full KV group 0 (exact ref_orig_g0_fp64)

            // Phase 0: BF16 workload (dense_bf16 baseline + v5.1 bf16 Mode A & Mode B)
            if (phase_mask & 1) @autoreleasepool {
                V51Workload wbf = build_v51_workload(dev, kind, kind == 1 ? &dory : nullptr, N, 0u, false, false, seed);
                // Dense BF16 parity + benchmark
                {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_dense(e, wbf, N, FinO); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                double err_dense = 0.0; const float *got = (const float *)FinO.contents;
                for (uint32_t i = 0; i < nCheck * 128u; ++i) err_dense = std::max(err_dense, std::fabs((double)got[i] - wbf.ref_orig_g0_fp64[i]));
                if (err_dense <= 0.0 || err_dense > 1e-4) { fprintf(stderr, "FATAL: dense err %.3e\n", err_dense); std::exit(4); }

                const V51Workload *wp = &wbf;
                GpuBenchResult bd = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, true,
                                                     ^(id<MTLComputeCommandEncoder> e) { encode_dense(e, *wp, N, FinO); });
                double t_eager_d = time_eager_single_cb_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_dense(e, *wp, N, FinO); });
                dense_us = bd.med_us;
                double q2m = 0.0, q1m = 0.0; compute_q_norms_max(wbf, nCheck, q2m, q1m);
                OutputCertBounds cbnd = certify_output_bound_v51(128u, 32u, N, wbf.C, MAX_SPLITS, choose_chunk_c(wbf.C),
                                                                 wbf.scale, wbf.margin, q2m, q1m, 0.0, 0.0, 0.0,
                                                                 wbf.k_span2, wbf.k_span_inf, wbf.v_ref_inf, wbf.v_stored_inf);
                printf("  [XS] %-13s N=%6u %-21s | %7.1fus (egr=%7.1f, 1.00x) | DCS=%6.1fMB SLC=%5.1f%% | GPU=%6.2fmJ SoC=%6.2fmJ P6=%d err=%.2e\n",
                       wl.c_str(), N, "dense_bf16_flash_gqa", bd.med_us, t_eager_d, bd.gfx_dcs_rd_mb,
                       bd.group13_slc_hit * 100.0, bd.gpu_mj, bd.e2e_soc_mj, bd.gpuph_p6_locked, err_dense);
                f_xs << wl << "," << N << "," << wbf.C << "," << wbf.Hq << "," << wbf.Hkv << "," << wbf.G
                     << ",dense_bf16_flash_gqa,bf16,dense,none,"
                     << std::fixed << std::setprecision(2) << bd.med_us << "," << bd.min_us << "," << bd.p95_us << ","
                     << t_eager_d << ",0.00,0.00," << bd.med_us << ",0.00,1.00,0.00," << (wbf.Hq * wbf.C) << ",1.0000,"
                     << std::setprecision(3) << bd.gfx_dcs_rd_mb << "," << std::setprecision(4) << bd.group13_slc_hit << ","
                     << bd.gpu_mj << "," << std::setprecision(1) << bd.gpu_tok_per_j << ","
                     << std::setprecision(4) << bd.e2e_soc_mj << "," << std::setprecision(1) << bd.e2e_soc_tpj << ","
                     << std::setprecision(2) << bd.smc_phpc_w << "," << bd.smc_pmvr_w << "," << bd.smc_soc_w << ","
                     << std::setprecision(1) << bd.gpuph_mhz << "," << bd.gpuph_p6_locked << ",0,"
                     << std::scientific << std::setprecision(4) << err_dense << "," << cbnd.stored_kept_bound_ftz << ","
                     << err_dense << "," << cbnd.total_bound_ftz << "\n";

                // v5.1 BF16 Mode A & Mode B inside same BF16 autoreleasepool (saves rebuilding 2 GiB!)
                for (uint32_t ma = 0u; ma <= 1u; ++ma) {
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        encode_v51_full(e, wbf, N, 0u, ma, FinO); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    V51AuditResult ar = audit_v51_fp64_parallel(wbf, N, 0u, ma, (const float *)UBbuf.contents, (const uint32_t *)PivOut.contents);
                    std::vector<double> rk = compute_fp64_ref_v51(wbf, N, nCheck, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                    double ek = 0.0, eo = 0.0;
                    for (uint32_t i = 0; i < nCheck * 128u; ++i) {
                        ek = std::max(ek, std::fabs((double)got[i] - rk[i]));
                        eo = std::max(eo, std::fabs((double)got[i] - wbf.ref_orig_g0_fp64[i]));
                    }
                    uint64_t act_tot = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                    for (uint32_t qh = 0; qh < wbf.Hq; ++qh) act_tot += hcp[qh];
                    double p_head = (double)act_tot / (double)(wbf.Hq * wbf.C);
                    double pruned = (1.0 - p_head) * 100.0;
                    if (ar.viol_ub || ar.viol_lo_min || ar.viol_lo_mean || ar.min_slack_b <= 0.0 ||
                        ek <= 0.0 || ek > cbnd.stored_kept_bound_ftz || eo > cbnd.total_bound_ftz) {
                        fprintf(stderr, "FATAL: v5.1 bf16 audit/cert fail %s N=%u ma=%u ek=%.2e bnd=%.2e\n",
                                wl.c_str(), N, ma, ek, cbnd.stored_kept_bound_ftz);
                        std::exit(3);
                    }
                    GpuBenchResult bm = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, true,
                                                         ^(id<MTLComputeCommandEncoder> e) { encode_v51_full(e, *wp, N, 0u, ma, FinO); });
                    double t_egr = time_eager_single_cb_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_full(e, *wp, N, 0u, ma, FinO); });
                    double t_scr = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_screen(e, *wp, N, 0u, ma); });
                    double t_cmp = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_compact(e, *wp, N); });
                    double t_gth = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_gather(e, *wp, N, HBlks, HCnt, PivOut); });
                    double t_red = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_reduce(e, *wp, HCnt, FinO); });
                    const char *am = ma ? "mode_b" : "mode_a";
                    printf("  [XS] %-13s N=%6u v51_bf16_%-6s       | %7.1fus (egr=%6.1f, %4.2fx) prn=%5.1f%% [s=%.0f c=%.0f g=%.0f r=%.0f] | DCS=%6.1fMB GPU=%5.2fmJ SoC=%6.2fmJ P6=%d\n",
                           wl.c_str(), N, am, bm.med_us, t_egr, dense_us / bm.med_us, pruned, t_scr, t_cmp, t_gth, t_red,
                           bm.gfx_dcs_rd_mb, bm.gpu_mj, bm.e2e_soc_mj, bm.gpuph_p6_locked);
                    f_xs << wl << "," << N << "," << wbf.C << "," << wbf.Hq << "," << wbf.Hkv << "," << wbf.G
                         << ",v51_gpu_bf16,bf16," << am << ",ball_only,"
                         << std::fixed << std::setprecision(2) << bm.med_us << "," << bm.min_us << "," << bm.p95_us << ","
                         << t_egr << "," << t_scr << "," << t_cmp << "," << t_gth << "," << t_red << ","
                         << (dense_us / bm.med_us) << "," << pruned << "," << act_tot << ","
                         << std::setprecision(4) << ((double)wbf.G * p_head) << ","
                         << std::setprecision(3) << bm.gfx_dcs_rd_mb << "," << std::setprecision(4) << bm.group13_slc_hit << ","
                         << bm.gpu_mj << "," << std::setprecision(1) << bm.gpu_tok_per_j << ","
                         << std::setprecision(4) << bm.e2e_soc_mj << "," << std::setprecision(1) << bm.e2e_soc_tpj << ","
                         << std::setprecision(2) << bm.smc_phpc_w << "," << bm.smc_pmvr_w << "," << bm.smc_soc_w << ","
                         << std::setprecision(1) << bm.gpuph_mhz << "," << bm.gpuph_p6_locked << ",0,"
                         << std::scientific << std::setprecision(4) << ek << "," << cbnd.stored_kept_bound_ftz << ","
                         << eo << "," << cbnd.total_bound_ftz << "\n";
                    if (ma == 1u) {
                        certs.push_back({wl + "_N" + std::to_string(N) + "_bf16", "bf16", "ball_only", am,
                                         wbf.Hq, wbf.Hkv, wbf.G, N, wbf.C, N, ar.total_hc, ar.viol_ub, ar.viol_lo_min,
                                         ar.viol_lo_mean, ar.viol_tail, ar.viol_box, ar.min_slack_b, pruned,
                                         ek, cbnd.stored_kept_bound_ftz, eo, cbnd.total_bound_ftz, cbnd.total_bound_sm86});
                    }
                }
            } // BF16 2 GiB cleanly freed BEFORE int8_kv / int8k_int4v!

            // Phase 1 & 2: int8_kv (MODE=1) and EXACT kernels#54 split-half int8k_int4v (MODE=3)
            if (phase_mask & 2) for (uint32_t m : {1u, 3u}) {
                @autoreleasepool {
                    V51Workload wq = build_v51_workload(dev, kind, kind == 1 ? &dory : nullptr, N, m, false, false, seed);
                    const V51Workload *wp = &wq;
                    double q2m = 0.0, q1m = 0.0; compute_q_norms_max(wq, nCheck, q2m, q1m);
                    OutputCertBounds cbnd = certify_output_bound_v51(128u, 32u, N, wq.C, MAX_SPLITS, choose_chunk_c(wq.C),
                                                                     wq.scale, wq.margin, q2m, q1m,
                                                                     wq.delta_k2_max, wq.delta_kinf_max, wq.delta_v_max,
                                                                     wq.k_span2, wq.k_span_inf, wq.v_ref_inf, wq.v_stored_inf);
                    for (uint32_t ma = 0u; ma <= 1u; ++ma) {
                        {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                            encode_v51_full(e, wq, N, 0u, ma, FinO); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }
                        V51AuditResult ar = audit_v51_fp64_parallel(wq, N, 0u, ma, (const float *)UBbuf.contents, (const uint32_t *)PivOut.contents);
                        std::vector<double> rk = compute_fp64_ref_v51(wq, N, nCheck, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                        double ek = 0.0, eo = 0.0; const float *got = (const float *)FinO.contents;
                        for (uint32_t i = 0; i < nCheck * 128u; ++i) {
                            ek = std::max(ek, std::fabs((double)got[i] - rk[i]));
                            eo = std::max(eo, std::fabs((double)got[i] - wq.ref_orig_g0_fp64[i]));
                        }
                        uint64_t act_tot = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                        for (uint32_t qh = 0; qh < wq.Hq; ++qh) act_tot += hcp[qh];
                        double p_head = (double)act_tot / (double)(wq.Hq * wq.C);
                        double pruned = (1.0 - p_head) * 100.0;
                        if (ar.viol_ub || ar.viol_lo_min || ar.viol_lo_mean || ar.min_slack_b <= 0.0 ||
                            ek <= 0.0 || ek > cbnd.stored_kept_bound_ftz || eo > cbnd.total_bound_ftz) {
                            fprintf(stderr, "FATAL: v5.1 %s audit fail %s N=%u ma=%u ek=%.2e<=%.2e eo=%.2e<=%.2e\n",
                                    mode_name(m), wl.c_str(), N, ma, ek, cbnd.stored_kept_bound_ftz, eo, cbnd.total_bound_ftz);
                            std::exit(3);
                        }
                        GpuBenchResult bm = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, true,
                                                             ^(id<MTLComputeCommandEncoder> e) { encode_v51_full(e, *wp, N, 0u, ma, FinO); });
                        double t_egr = time_eager_single_cb_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_full(e, *wp, N, 0u, ma, FinO); });
                        double t_scr = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_screen(e, *wp, N, 0u, ma); });
                        double t_cmp = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_compact(e, *wp, N); });
                        double t_gth = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_gather(e, *wp, N, HBlks, HCnt, PivOut); });
                        double t_red = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_reduce(e, *wp, HCnt, FinO); });
                        const char *am = ma ? "mode_b" : "mode_a";
                        printf("  [XS] %-13s N=%6u v51_%-11s %-6s | %7.1fus (egr=%6.1f, %4.2fx) prn=%5.1f%% [s=%.0f c=%.0f g=%.0f r=%.0f] | DCS=%6.1fMB GPU=%5.2fmJ SoC=%6.2fmJ P6=%d\n",
                               wl.c_str(), N, mode_name(m), am, bm.med_us, t_egr, dense_us / bm.med_us, pruned,
                               t_scr, t_cmp, t_gth, t_red, bm.gfx_dcs_rd_mb, bm.gpu_mj, bm.e2e_soc_mj, bm.gpuph_p6_locked);
                        f_xs << wl << "," << N << "," << wq.C << "," << wq.Hq << "," << wq.Hkv << "," << wq.G
                             << ",v51_gpu_" << mode_name(m) << "," << mode_name(m) << "," << am << ",ball_only,"
                             << std::fixed << std::setprecision(2) << bm.med_us << "," << bm.min_us << "," << bm.p95_us << ","
                             << t_egr << "," << t_scr << "," << t_cmp << "," << t_gth << "," << t_red << ","
                             << (dense_us / bm.med_us) << "," << pruned << "," << act_tot << ","
                             << std::setprecision(4) << ((double)wq.G * p_head) << ","
                             << std::setprecision(3) << bm.gfx_dcs_rd_mb << "," << std::setprecision(4) << bm.group13_slc_hit << ","
                             << bm.gpu_mj << "," << std::setprecision(1) << bm.gpu_tok_per_j << ","
                             << std::setprecision(4) << bm.e2e_soc_mj << "," << std::setprecision(1) << bm.e2e_soc_tpj << ","
                             << std::setprecision(2) << bm.smc_phpc_w << "," << bm.smc_pmvr_w << "," << bm.smc_soc_w << ","
                             << std::setprecision(1) << bm.gpuph_mhz << "," << bm.gpuph_p6_locked << ",0,"
                             << std::scientific << std::setprecision(4) << ek << "," << cbnd.stored_kept_bound_ftz << ","
                             << eo << "," << cbnd.total_bound_ftz << "\n";
                        if (m == 3u && ma == 1u) {
                            certs.push_back({wl + "_N" + std::to_string(N) + "_int8k_int4v", "int8k_int4v", "ball_only", am,
                                             wq.Hq, wq.Hkv, wq.G, N, wq.C, N, ar.total_hc, ar.viol_ub, ar.viol_lo_min,
                                             ar.viol_lo_mean, ar.viol_tail, ar.viol_box, ar.min_slack_b, pruned,
                                             ek, cbnd.stored_kept_bound_ftz, eo, cbnd.total_bound_ftz, cbnd.total_bound_sm86});
                        }
                    }
                }
            }
        };

        // Evaluate Hybrid min(WD-CSD Ball, DC-Box) (BOXED=True) across ball_only / dc_box_only / hybrid_min!
        auto eval_boxed_regime = [&](const std::string &regime, int kind, const std::string &wl,
                                     uint32_t N, uint64_t seed, double ref_dense_us, bool also_amx_braid) {
            @autoreleasepool {
                V51Workload w = build_v51_workload(dev, kind, kind == 1 ? &dory : nullptr, N, 3u, true, also_amx_braid, seed);
                const V51Workload *wp = &w;
                uint32_t nCheck = w.G; // full KV group 0 matching w.ref_orig_g0_fp64
                double q2m = 0.0, q1m = 0.0; compute_q_norms_max(w, nCheck, q2m, q1m);
                OutputCertBounds cbnd = certify_output_bound_v51(128u, 32u, N, w.C, MAX_SPLITS, choose_chunk_c(w.C),
                                                                 w.scale, w.margin, q2m, q1m,
                                                                 w.delta_k2_max, w.delta_kinf_max, w.delta_v_max,
                                                                 w.k_span2, w.k_span_inf, w.v_ref_inf, w.v_stored_inf);
                double ball_us = 0.0;
                double dense_ref = ref_dense_us;
                if (dense_ref <= 0.0) {
                    V51Workload wbf = build_v51_workload(dev, kind, kind == 1 ? &dory : nullptr, N, 0u, false, false, seed);
                    const V51Workload *wbfp = &wbf;
                    dense_ref = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, false,
                                                 ^(id<MTLComputeCommandEncoder> e) { encode_dense(e, *wbfp, N, FinO); }).med_us;
                }

                std::vector<uint32_t> bmodes = also_amx_braid ? std::vector<uint32_t>{0u, 2u} : std::vector<uint32_t>{0u, 1u, 2u};
                for (uint32_t bmode : bmodes) {
                    {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        encode_v51_full(e, w, N, bmode, 1u, FinO); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    V51AuditResult ar = audit_v51_fp64_parallel(w, N, bmode, 1u, (const float *)UBbuf.contents, (const uint32_t *)PivOut.contents);
                    std::vector<double> rk = compute_fp64_ref_v51(w, N, nCheck, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                    double ek = 0.0, eo = 0.0; const float *got = (const float *)FinO.contents;
                    for (uint32_t i = 0; i < nCheck * 128u; ++i) {
                        ek = std::max(ek, std::fabs((double)got[i] - rk[i]));
                        eo = std::max(eo, std::fabs((double)got[i] - w.ref_orig_g0_fp64[i]));
                    }
                    uint64_t act_tot = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                    for (uint32_t qh = 0; qh < w.Hq; ++qh) act_tot += hcp[qh];
                    double pruned = (1.0 - (double)act_tot / (double)(w.Hq * w.C)) * 100.0;
                    if (ar.viol_ub || ar.viol_lo_min || ar.viol_lo_mean || ar.viol_box || ar.min_slack_b <= 0.0 ||
                        ek <= 0.0 || ek > cbnd.stored_kept_bound_ftz || eo > cbnd.total_bound_ftz) {
                        fprintf(stderr, "FATAL: BOXED audit fail %s %s bmode=%u viol=(%llu,%llu,%llu) ek=%.2e<=%.2e eo=%.2e<=%.2e\n",
                                regime.c_str(), wl.c_str(), bmode, (unsigned long long)ar.viol_ub,
                                (unsigned long long)ar.viol_lo_mean, (unsigned long long)ar.viol_box,
                                ek, cbnd.stored_kept_bound_ftz, eo, cbnd.total_bound_ftz);
                        std::exit(3);
                    }
                    GpuBenchResult bm = run_gpu_p6_bench(sense, queue, pWarm, scratchBuf, true,
                                                         ^(id<MTLComputeCommandEncoder> e) { encode_v51_full(e, *wp, N, bmode, 1u, FinO); });
                    if (bmode == 0u) ball_us = bm.med_us;
                    double t_scr = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_screen(e, *wp, N, bmode, 1u); });
                    double t_cmp = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_compact(e, *wp, N); });
                    double t_gth = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_gather(e, *wp, N, HBlks, HCnt, PivOut); });
                    double t_red = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_reduce(e, *wp, HCnt, FinO); });
                    printf("  [BOXED] %-12s %-12s N=%6u %-11s | prn=%5.2f%% act=%6llu slack=%5.3f | e2e=%7.1fus (%4.2fx ball, %4.2fx dense) | DCS=%6.1fMB GPU=%5.2fmJ SoC=%6.2fmJ P6=%d\n",
                           regime.c_str(), wl.c_str(), N, bmode_name(bmode), pruned, (unsigned long long)act_tot,
                           ar.avg_slack_ratio, bm.med_us, ball_us / bm.med_us, dense_ref / bm.med_us,
                           bm.gfx_dcs_rd_mb, bm.gpu_mj, bm.e2e_soc_mj, bm.gpuph_p6_locked);
                    f_box << regime << "," << wl << "," << N << "," << w.Hq << "," << w.Hkv << "," << w.G
                          << ",gpu_resident_v51," << bmode_name(bmode) << ",mode_b,"
                          << std::fixed << std::setprecision(3) << pruned << "," << act_tot << ","
                          << std::setprecision(4) << ar.avg_slack_ratio << ","
                          << std::setprecision(2) << t_scr << "," << t_cmp << "," << t_gth << "," << t_red << ","
                          << bm.med_us << "," << (ball_us / bm.med_us) << "," << (dense_ref / bm.med_us) << ","
                          << std::setprecision(3) << bm.gfx_dcs_rd_mb << ",0.000,"
                          << std::setprecision(4) << bm.group13_slc_hit << "," << bm.gpu_mj << "," << bm.e2e_soc_mj << ","
                          << std::setprecision(2) << bm.smc_phpc_w << "," << bm.smc_pmvr_w << "," << bm.smc_soc_w << ","
                          << std::setprecision(1) << bm.gpuph_mhz << "," << bm.gpuph_p6_locked << ",0,"
                          << std::scientific << std::setprecision(4) << ek << ",0.0000e+00\n";
                    if (bmode == 2u && !also_amx_braid) {
                        certs.push_back({regime + "_" + wl + "_N" + std::to_string(N) + "_hybrid_box",
                                         "int8k_int4v", "hybrid_min", "mode_b", w.Hq, w.Hkv, w.G, N, w.C, N,
                                         ar.total_hc, ar.viol_ub, ar.viol_lo_min, ar.viol_lo_mean, ar.viol_tail,
                                         ar.viol_box, ar.min_slack_b, pruned, ek, cbnd.stored_kept_bound_ftz,
                                         eo, cbnd.total_bound_ftz, cbnd.total_bound_sm86});
                    }
                }

                // Head-to-head: 2-slot braided 8P->2P-AMX screen + Metal gather vs 100% GPU-resident v5.1!
                if (also_amx_braid) {
                    AmxScratch sc = prep_amx_scratch(w, true);
                    for (uint32_t bmode : {0u, 2u}) {
                        id<MTLBuffer> hb[2] = {HBlks, HBlks2}, hc[2] = {HCnt, HCnt2}, pv[2] = {PivOut, PivOut2};
                        run_amx_screen_v51(w, sc, bmode, 1u, (uint32_t *)hb[0].contents, (uint32_t *)hc[0].contents, (uint32_t *)pv[0].contents);
                        // Solo gather reference for bit parity
                        {
                            id<MTLCommandBuffer> cb = [queue commandBuffer];
                            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                            encode_v51_gather(e, w, N, hb[0], hc[0], pv[0]);
                            encode_v51_reduce(e, w, hc[0], FinO);
                            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        }
                        std::vector<float> ref_solo(w.Hq * 128u);
                        std::memcpy(ref_solo.data(), FinO.contents, ref_solo.size() * 4);
                        std::vector<double> rk = compute_fp64_ref_v51(w, N, nCheck, (const uint32_t *)hb[0].contents, (const uint32_t *)hc[0].contents);
                        double ek = 0.0;
                        for (uint32_t i = 0; i < nCheck * 128u; ++i) ek = std::max(ek, std::fabs((double)ref_solo[i] - rk[i]));
                        uint64_t act_tot = 0; const uint32_t *hcp = (const uint32_t *)hc[0].contents;
                        for (uint32_t qh = 0; qh < w.Hq; ++qh) act_tot += hcp[qh];
                        double pruned = (1.0 - (double)act_tot / (double)(w.Hq * w.C)) * 100.0;

                        // Time AMX screen solo (15 reps)
                        double frq = (double)m1max_read_cntfrq();
                        std::vector<double> scr_us;
                        for (int r = 0; r < 15; ++r) {
                            uint64_t t0 = m1max_read_cntvct();
                            run_amx_screen_v51(w, sc, bmode, 1u, (uint32_t *)hb[0].contents, (uint32_t *)hc[0].contents, (uint32_t *)pv[0].contents);
                            uint64_t t1 = m1max_read_cntvct();
                            scr_us.push_back((double)(t1 - t0) * 1e6 / frq);
                        }
                        std::sort(scr_us.begin(), scr_us.end());
                        double t_amx = scr_us[scr_us.size() / 2];

                        // 64-layer 2-slot braided loop until Tick #2 SMC
                        const int L = 64;
                        warmup_p6(queue, pWarm, scratchBuf);
                        SmcTickTracker tr = smc_tracker_start(sense);
                        m1max_ior_snapshot_t s0 = {}, s1 = {}; m1max_ior_snapshot(sense, &s0);
                        uint64_t t0 = m1max_read_cntvct(), t_poll = t0;
                        int reps = 0; SmcPowerReading smc = {};
                        while (reps < 60) {
                            id<MTLCommandBuffer> inFl[2] = {nil, nil};
                            for (int l = 0; l < L; ++l) {
                                int si = l & 1;
                                if (inFl[si] != nil) { [inFl[si] waitUntilCompleted]; inFl[si] = nil; }
                                run_amx_screen_v51(w, sc, bmode, 1u, (uint32_t *)hb[si].contents, (uint32_t *)hc[si].contents, (uint32_t *)pv[si].contents);
                                id<MTLCommandBuffer> cb = [queue commandBuffer];
                                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                                encode_v51_gather(e, w, N, hb[si], hc[si], pv[si]);
                                encode_v51_reduce(e, w, hc[si], FinO);
                                [e endEncoding]; [cb commit]; inFl[si] = cb;
                            }
                            if (inFl[0] != nil) [inFl[0] waitUntilCompleted];
                            if (inFl[1] != nil) [inFl[1] waitUntilCompleted];
                            reps++;
                            uint64_t now = m1max_read_cntvct();
                            if (!smc.valid && (double)(now - t_poll) / frq >= 0.04) {
                                t_poll = now; if (smc_tracker_poll(sense, tr)) smc = tr.reading;
                            }
                            if (smc.valid || (double)(now - t0) / frq >= 2.25) break;
                        }
                        if (!smc.valid) smc = smc_read_fallback(sense);
                        uint64_t t1 = m1max_read_cntvct();
                        m1max_ior_snapshot(sense, &s1);
                        m1max_ior_delta_t d = {}; m1max_ior_compute_delta(&s0, &s1, L * reps, &d);
                        double us_L = ((double)(t1 - t0) * 1e6 / frq) / (double)(L * reps);
                        double brd_diff = 0.0; const float *got = (const float *)FinO.contents;
                        for (size_t i = 0; i < ref_solo.size(); ++i) brd_diff = std::max(brd_diff, std::fabs((double)got[i] - (double)ref_solo[i]));
                        double soc_mj = smc.soc_compute_w * (us_L * 1e-3);
                        double t_gth = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_gather(e, *wp, N, HBlks, HCnt, PivOut); });
                        double t_red = time_single_stage_us(queue, ^(id<MTLComputeCommandEncoder> e) { encode_v51_reduce(e, *wp, HCnt, FinO); });
                        printf("  [AMX-BRD] %-10s %-12s N=%6u %-11s | amx=%.1fus e2e=%.1fus/L (%4.2fx dense) | GFX=%.1fMB CPU=%.1fMB | GPU=%5.2fmJ SoC=%6.2fmJ P6=%d diff=%.1e\n",
                               regime.c_str(), wl.c_str(), N, bmode_name(bmode), t_amx, us_L, dense_ref / us_L,
                               ((double)d.gfx_dcs_rd_bytes / (L * reps)) / 1e6, ((double)d.cpu_dcs_rd_bytes / (L * reps)) / 1e6,
                               d.gpu_mj_per_decode, soc_mj, d.gpuph_p6_locked, brd_diff);
                        f_box << regime << "," << wl << "," << N << "," << w.Hq << "," << w.Hkv << "," << w.G
                              << ",amx_metal_braided_v51," << bmode_name(bmode) << ",mode_b,"
                              << std::fixed << std::setprecision(3) << pruned << "," << act_tot << ",0.0000,"
                              << std::setprecision(2) << t_amx << ",0.00," << t_gth << "," << t_red << ","
                              << us_L << "," << (ball_us / us_L) << "," << (dense_ref / us_L) << ","
                              << std::setprecision(3) << (((double)d.gfx_dcs_rd_bytes / (L * reps)) / 1e6) << ","
                              << (((double)d.cpu_dcs_rd_bytes / (L * reps)) / 1e6) << ","
                              << std::setprecision(4) << (std::isfinite(d.group13_slc_hit_rate) ? d.group13_slc_hit_rate : 0.0) << ","
                              << d.gpu_mj_per_decode << "," << soc_mj << ","
                              << std::setprecision(2) << smc.phpc_w << "," << smc.pmvr_w << "," << smc.soc_compute_w << ","
                              << std::setprecision(1) << d.gpuph_weighted_mhz << "," << d.gpuph_p6_locked << ",0,"
                              << std::scientific << std::setprecision(4) << ek << "," << brd_diff << "\n";
                    }
                }
            }
        };

        auto lookup_xs_dense_us = [&](const std::string &wl, uint32_t N) -> double {
            std::ifstream f(outDir + "/wdcsd_v5_1_cross_silicon.csv");
            std::string line;
            while (std::getline(f, line)) {
                if (line.rfind(wl + "," + std::to_string(N) + ",", 0) == 0 && line.find(",dense_bf16_flash_gqa,") != std::string::npos) {
                    std::vector<std::string> cols; size_t pos = 0;
                    while (true) { size_t nxt = line.find(',', pos); if (nxt == std::string::npos) { cols.push_back(line.substr(pos)); break; } cols.push_back(line.substr(pos, nxt - pos)); pos = nxt + 1; }
                    if (cols.size() > 11) return std::stod(cols[10]);
                }
            }
            return 0.0;
        };

        // ---- Stage Dispatcher (every locked burst cleanly <= 12-14s!) ----
        if (tall || stage == "s_8k")        eval_cross_silicon_ctx(0, "synth_passkey",   8192u, 0x54000001ULL, 3, 0.0);
        if (tall || stage == "s_32k")       eval_cross_silicon_ctx(0, "synth_passkey",  32768u, 0x54000002ULL, 3, 0.0);
        if (tall || stage == "s_64k")       eval_cross_silicon_ctx(0, "synth_passkey",  65536u, 0x54000003ULL, 3, 0.0);
        if (tall || stage == "s_128k")      eval_cross_silicon_ctx(0, "synth_passkey", 131072u, 0x54000004ULL, 3, 0.0);
        if (tall || stage == "s_256k")      eval_cross_silicon_ctx(0, "synth_passkey", 262144u, 0x54000005ULL, 3, 0.0);
        if (tall || stage == "s_512k_bf16") eval_cross_silicon_ctx(0, "synth_passkey", 524288u, 0x54000006ULL, 1, 0.0);
        if (tall || stage == "s_512k_q")    eval_cross_silicon_ctx(0, "synth_passkey", 524288u, 0x54000006ULL, 2, lookup_xs_dense_us("synth_passkey", 524288u));

        if (tall || stage == "d_8k")        eval_cross_silicon_ctx(1, "dory_l5_real",    8192u, 0xD0510001ULL, 3, 0.0);
        if (tall || stage == "d_32k")       eval_cross_silicon_ctx(1, "dory_l5_real",   32768u, 0xD0510002ULL, 3, 0.0);
        if (tall || stage == "d_128k")      eval_cross_silicon_ctx(1, "dory_l5_real",  131072u, 0xD0510003ULL, 3, 0.0);
        if (tall || stage == "d_512k_bf16") eval_cross_silicon_ctx(1, "dory_l5_real",  524288u, 0xD0510004ULL, 1, 0.0);
        if (tall || stage == "d_512k_q")    eval_cross_silicon_ctx(1, "dory_l5_real",  524288u, 0xD0510004ULL, 2, lookup_xs_dense_us("dory_l5_real", 524288u));

        if (tall || stage == "boxed_iso_aniso") {
            eval_boxed_regime("isotropic",     0, "synth_passkey",  131072u, 0x54000004ULL, lookup_xs_dense_us("synth_passkey", 131072u), false);
            eval_boxed_regime("anisotropic65", 2, "aniso65_outlier", 131072u, 0xA1500004ULL, lookup_xs_dense_us("synth_passkey", 131072u), false);
        }
        if (tall || stage == "boxed_dory_8k_32k") {
            eval_boxed_regime("real_dory", 1, "dory_l5_real",   8192u, 0xD0510001ULL, lookup_xs_dense_us("dory_l5_real",   8192u), false);
            eval_boxed_regime("real_dory", 1, "dory_l5_real",  32768u, 0xD0510002ULL, lookup_xs_dense_us("dory_l5_real",  32768u), false);
        }
        if (tall || stage == "boxed_dory_128k") {
            eval_boxed_regime("real_dory", 1, "dory_l5_real", 131072u, 0xD0510003ULL, lookup_xs_dense_us("dory_l5_real", 131072u), false);
        }
        if (tall || stage == "boxed_dory_512k") {
            eval_boxed_regime("real_dory", 1, "dory_l5_real", 524288u, 0xD0510004ULL, lookup_xs_dense_us("dory_l5_real", 524288u), false);
        }
        if (tall || stage == "gpu_vs_amx_s128") {
            eval_boxed_regime("gpu_vs_amx", 0, "synth_passkey", 131072u, 0x54000004ULL, lookup_xs_dense_us("synth_passkey", 131072u), true);
        }
        if (tall || stage == "gpu_vs_amx_d128") {
            eval_boxed_regime("gpu_vs_amx", 1, "dory_l5_real",  131072u, 0xD0510003ULL, lookup_xs_dense_us("dory_l5_real",  131072u), true);
        }
        if (tall || stage == "gpu_vs_amx_s512") {
            eval_boxed_regime("gpu_vs_amx", 0, "synth_passkey", 524288u, 0x54000006ULL, lookup_xs_dense_us("synth_passkey", 524288u), true);
        }
        if (tall || stage == "gpu_vs_amx_d512") {
            eval_boxed_regime("gpu_vs_amx", 1, "dory_l5_real",  524288u, 0xD0510004ULL, lookup_xs_dense_us("dory_l5_real",  524288u), true);
        }

        // Write tail + partial-mask cert audit in s_8k / tail_cert / all
        if (tall || stage == "s_8k" || stage == "tail_cert") {
            V51Workload wt = build_v51_workload(dev, 0, nullptr, 8205u, 3u, true, false, 0x517E5701ULL);
            V51Workload wt_bf = build_v51_workload(dev, 0, nullptr, 8205u, 0u, false, false, 0x517E5701ULL);
            for (uint32_t len : {8205u, 4077u}) {
                {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    encode_v51_full(e, wt, len, 2u, 1u, FinO); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                V51AuditResult ar = audit_v51_fp64_parallel(wt, len, 2u, 1u, (const float *)UBbuf.contents, (const uint32_t *)PivOut.contents);
                std::vector<double> rk = compute_fp64_ref_v51(wt, len, 4u, (const uint32_t *)HBlks.contents, (const uint32_t *)HCnt.contents);
                std::vector<double> ro = compute_fp64_ref_v51(wt_bf, len, 4u, nullptr, nullptr);
                double ek = 0.0, eo = 0.0; const float *got = (const float *)FinO.contents;
                for (uint32_t i = 0; i < 4u * 128u; ++i) {
                    ek = std::max(ek, std::fabs((double)got[i] - rk[i]));
                    eo = std::max(eo, std::fabs((double)got[i] - ro[i]));
                }
                double q2m = 0.0, q1m = 0.0; compute_q_norms_max(wt, 4u, q2m, q1m);
                OutputCertBounds cbnd = certify_output_bound_v51(128u, 32u, len, wt.C, MAX_SPLITS, choose_chunk_c(wt.C),
                                                                 wt.scale, wt.margin, q2m, q1m,
                                                                 wt.delta_k2_max, wt.delta_kinf_max, wt.delta_v_max,
                                                                 wt.k_span2, wt.k_span_inf, wt.v_ref_inf, wt.v_stored_inf);
                uint64_t act_tot = 0; const uint32_t *hcp = (const uint32_t *)HCnt.contents;
                for (uint32_t qh = 0; qh < wt.Hq; ++qh) act_tot += hcp[qh];
                double pruned = (1.0 - (double)act_tot / (double)(wt.Hq * ((len + 31u) / 32u))) * 100.0;
                certs.push_back({std::string("tail_N8205_len") + std::to_string(len) + "_hybrid_box",
                                 "int8k_int4v", "hybrid_min", "mode_b", wt.Hq, wt.Hkv, wt.G, 8205u, wt.C, len,
                                 ar.total_hc, ar.viol_ub, ar.viol_lo_min, ar.viol_lo_mean, ar.viol_tail,
                                 ar.viol_box, ar.min_slack_b, pruned, ek, cbnd.stored_kept_bound_ftz,
                                 eo, cbnd.total_bound_ftz, cbnd.total_bound_sm86});
            }
        }

        if (!certs.empty()) {
            std::string certPath = tall ? (outDir + "/wdcsd_v5_1_certificates.json")
                                        : (outDir + "/.cert_v51_" + stage + ".json");
            std::ofstream jf(certPath);
            jf << "{\n  \"study\": \"wdcsd_v5_1_metal_m1max_cross_silicon\",\n  \"audits\": [\n";
            for (size_t i = 0; i < certs.size(); ++i) {
                const auto &c = certs[i];
                jf << "    {\n"
                   << "      \"name\": \"" << c.name << "\", \"kv_mode\": \"" << c.kv_mode
                   << "\", \"box_mode\": \"" << c.box_mode << "\", \"anchor_mode\": \"" << c.anchor_mode << "\",\n"
                   << "      \"Hq\": " << c.Hq << ", \"Hkv\": " << c.Hkv << ", \"G\": " << c.G
                   << ", \"N\": " << c.N << ", \"C\": " << c.C << ", \"length\": " << c.length << ",\n"
                   << "      \"total_head_clusters\": " << c.total_hc << ",\n"
                   << "      \"viol_ub\": " << c.viol_ub << ", \"viol_lo_min\": " << c.viol_lo_min
                   << ", \"viol_lo_mean\": " << c.viol_lo_mean << ", \"viol_tail\": " << c.viol_tail
                   << ", \"viol_box\": " << c.viol_box << ",\n"
                   << "      \"min_anchor_slack_mode_b\": " << std::setprecision(9) << c.min_slack_b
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
        printf("[DONE] WD-CSD v5.1 stage=%s complete\n", stage.c_str());
    }
    return 0;
}
