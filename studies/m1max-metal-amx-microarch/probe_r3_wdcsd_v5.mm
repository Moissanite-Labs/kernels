// probe_r3_wdcsd_v5.mm
// Wave-5 Milestone 1A (Moissanite-Labs/kernels#51 review fixes + #52 foundation)
// Apple M1 Max (32-core Apple7 GPU + 8P->2P-AMX + 64 GB UMA):
//   1. Full-bandwidth (~345-355+ GB/s DRAM) pipelined Metal BF16 Flash GQA baseline:
//      - Zero inner-loop barriers, 16-lane sub-warp register-tiled Gx1 GQA, 128-bit uint4 BF16 loads,
//        Q staged once in 2 KB TGEM, V021 ushort (23,31) swizzled TGEM cross-subwarp reduction.
//   2. Full-bandwidth WD-CSD v5 Cooperative G-SIMDgroup TGEM-Staged Gx1 Union-Tile Gather:
//      - G SIMDgroups/TG (128 threads G=4, 96 threads G=3) -> ~40 regs (ZERO spills, maxT=896).
//      - Cooperative 128-bit uint4 single-read load of Bc=32 INT8-K (4 KB) + contiguous split-half
//        uint8 INT4-V (2 KB) into 6 KB TGEM (zero G-way KV read amplification!).
//      - Bank-conflict-free sub-warp pairing (sub_id=0 lo/hi vs sub_id=1 hi/lo -> 0 TGEM conflicts).
//      - Exact G-bit per-head bitmask (uniform per SIMDgroup -> zero divergence).
//      - Exact Stage 2 Pivot Shift cancellation defense ((k - mu_p) * q) + tail N%32!=0 guard.
//      - Register-only sub-warp merge via simd_shuffle_xor(16) (zero TGEM reduction overhead!).
//   3. Certified +128B-padded 8P->2P-AMX centroid screener (BLAS_THREADING_SINGLE_THREADED,
//      CblasNoTrans on [Hkv, D, C+32] avoiding V008 4096 B cliff, exact WAVE5_SPECS.md Mode A
//      min-anc & Mode B lo_mean bounds) + mandatory FP64 certificate auditor (0 violations,
//      min_anchor_slack > 0, non-divisible tail test N=8205).
//   4. Live unprivileged m1max_sense.h telemetry on every arm:
//      V020 GFX DCS RD physical DRAM bytes, V018 corrected Group 13 SLC hit rate,
//      GPU Energy (mJ/decode, tok/J, W), and GPUPH P6 (1296 MHz) lock verification.
//   5. Exact kernels#49 parity operating points (synth G=4 + Dory L5 G=3) + live screened 128K E2E.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <pthread.h>

#include "m1max_sense.h"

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

static NSString *kWdCsdV5FinalShaders = @R"(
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

inline float4 unpack_bf16x4(uint2 r) {
    return float4(
        as_type<float>(r.x << 16),
        as_type<float>(r.x & 0xFFFF0000u),
        as_type<float>(r.y << 16),
        as_type<float>(r.y & 0xFFFF0000u)
    );
}

// ---------------------------------------------------------------------------
// 1. Full-Bandwidth Pipelined Dense BF16 Flash GQA Baseline (G in {3, 4})
//    - 128 threads/TG = 8 sub-warps of 16 lanes (8 dims/lane).
//    - Q[0..G-1] in registers (ZERO TGEM reads inside loop), 128-bit uint4 BF16 loads.
//    - Register-first simd_shuffle_xor(16) merge shrinks TGEM from 4 KB -> 2 KB!
//    - Cross-SIMDgroup reduction via V021 ushort (23,31) swizzled TGEM [4][128].
// ---------------------------------------------------------------------------
template <uint G>
void dense_bf16_flash_gqa_impl(
    device const float* Q,            // [Hq, 128]
    device const uint4* K_bf16,       // [Hkv, N, 16] (8 BF16 per uint4)
    device const uint4* V_bf16,       // [Hkv, N, 16]
    device float4* partO,             // [Hq, nSplits, 32]
    device float2* partML,            // [Hq, nSplits]
    uint Hkv,
    uint N,
    uint nSplits,
    float scale_log2e,
    uint2 tgid,
    uint simd_id,
    uint lane,
    threadgroup float* tg_o,          // [4 * 128] = 2 KB (after in-register sub-warp merge!)
    threadgroup float* tg_m,
    threadgroup float* tg_l)
{
    uint kv_h = tgid.y;
    uint split_id = tgid.x;
    if (kv_h >= Hkv || split_id >= nSplits) return;

    uint sub_id = lane >> 4;
    uint sl = lane & 15u;
    uint sw_id = (simd_id << 1) + sub_id; // 0..7

    float4 q_lo[G], q_hi[G];
    float4 o_lo[G], o_hi[G];
    float m_val[G], l_val[G];
    uint base_d = sl << 3;
    #pragma unroll
    for (uint g = 0; g < G; ++g) {
        uint qoff = (kv_h * G + g) * 128u + base_d;
        q_lo[g] = float4(Q[qoff+0u], Q[qoff+2u], Q[qoff+4u], Q[qoff+6u]);
        q_hi[g] = float4(Q[qoff+1u], Q[qoff+3u], Q[qoff+5u], Q[qoff+7u]);
        o_lo[g] = float4(0.0f);
        o_hi[g] = float4(0.0f);
        m_val[g] = -1e30f;
        l_val[g] = 0.0f;
    }

    uint toksPerSplit = (N + nSplits - 1u) / nSplits;
    uint tokStart = split_id * toksPerSplit;
    uint tokEnd = min(tokStart + toksPerSplit, N);
    uint kvBase = kv_h * N;

    uint t = tokStart + sw_id;
    for (; t + 8u < tokEnd; t += 16u) {
        uint idx0 = (kvBase + t) * 16u + sl;
        uint idx1 = (kvBase + t + 8u) * 16u + sl;
        uint4 kr0 = K_bf16[idx0];
        uint4 kr1 = K_bf16[idx1];
        float4 k0_lo = as_type<float4>(kr0 << 16);
        float4 k0_hi = as_type<float4>(kr0 & 0xFFFF0000u);
        float4 k1_lo = as_type<float4>(kr1 << 16);
        float4 k1_hi = as_type<float4>(kr1 & 0xFFFF0000u);

        float s0[G], s1[G];
        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            s0[g] = sub16_sum(dot(q_lo[g], k0_lo) + dot(q_hi[g], k0_hi)) * scale_log2e;
            s1[g] = sub16_sum(dot(q_lo[g], k1_lo) + dot(q_hi[g], k1_hi)) * scale_log2e;
        }

        uint4 vr0 = V_bf16[idx0];
        uint4 vr1 = V_bf16[idx1];
        float4 v0_lo = as_type<float4>(vr0 << 16);
        float4 v0_hi = as_type<float4>(vr0 & 0xFFFF0000u);
        float4 v1_lo = as_type<float4>(vr1 << 16);
        float4 v1_hi = as_type<float4>(vr1 & 0xFFFF0000u);

        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            float m_new = max(m_val[g], max(s0[g], s1[g]));
            float alpha = fast::exp2(m_val[g] - m_new);
            float w0 = fast::exp2(s0[g] - m_new);
            float w1 = fast::exp2(s1[g] - m_new);
            l_val[g] = fma(l_val[g], alpha, w0 + w1);
            m_val[g] = m_new;
            o_lo[g] = fma(o_lo[g], alpha, fma(v0_lo, w0, v1_lo * w1));
            o_hi[g] = fma(o_hi[g], alpha, fma(v0_hi, w0, v1_hi * w1));
        }
    }

    if (t < tokEnd) {
        uint idx0 = (kvBase + t) * 16u + sl;
        uint4 kr0 = K_bf16[idx0];
        float4 k0_lo = as_type<float4>(kr0 << 16);
        float4 k0_hi = as_type<float4>(kr0 & 0xFFFF0000u);
        uint4 vr0 = V_bf16[idx0];
        float4 v0_lo = as_type<float4>(vr0 << 16);
        float4 v0_hi = as_type<float4>(vr0 & 0xFFFF0000u);

        #pragma unroll
        for (uint g = 0; g < G; ++g) {
            float s0 = sub16_sum(dot(q_lo[g], k0_lo) + dot(q_hi[g], k0_hi)) * scale_log2e;
            float m_new = max(m_val[g], s0);
            float alpha = fast::exp2(m_val[g] - m_new);
            float w0 = fast::exp2(s0 - m_new);
            l_val[g] = fma(l_val[g], alpha, w0);
            m_val[g] = m_new;
            o_lo[g] = fma(o_lo[g], alpha, v0_lo * w0);
            o_hi[g] = fma(o_hi[g], alpha, v0_hi * w0);
        }
    }

    // Register-first merge of sub_id=0 and sub_id=1 -> halves TGEM from 4 KB to 2 KB!
    for (uint g = 0; g < G; ++g) {
        float m_ot = simd_shuffle_xor(m_val[g], 16);
        float l_ot = simd_shuffle_xor(l_val[g], 16);
        float m_sg = max(m_val[g], m_ot);
        float w_me = (l_val[g] > 0.0f) ? fast::exp2(m_val[g] - m_sg) : 0.0f;
        float w_ot = (l_ot > 0.0f) ? fast::exp2(m_ot - m_sg) : 0.0f;
        float l_sg = l_val[g] * w_me + l_ot * w_ot;
        float4 ol = fma(o_lo[g], w_me, simd_shuffle_xor(o_lo[g], 16) * w_ot);
        float4 oh = fma(o_hi[g], w_me, simd_shuffle_xor(o_hi[g], 16) * w_ot);

        if (sub_id == 0u) {
            ushort row_base = ushort((simd_id << 7) + base_d);
            tg_o[map_ushort_23_31_sub(row_base + ushort(0))] = ol.x;
            tg_o[map_ushort_23_31_sub(row_base + ushort(1))] = oh.x;
            tg_o[map_ushort_23_31_sub(row_base + ushort(2))] = ol.y;
            tg_o[map_ushort_23_31_sub(row_base + ushort(3))] = oh.y;
            tg_o[map_ushort_23_31_sub(row_base + ushort(4))] = ol.z;
            tg_o[map_ushort_23_31_sub(row_base + ushort(5))] = oh.z;
            tg_o[map_ushort_23_31_sub(row_base + ushort(6))] = ol.w;
            tg_o[map_ushort_23_31_sub(row_base + ushort(7))] = oh.w;
            if (sl == 0u) {
                tg_m[simd_id] = m_sg;
                tg_l[simd_id] = l_sg;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            float m_tg = -1e30f;
            #pragma unroll
            for (uint sg = 0; sg < 4u; ++sg) {
                if (tg_l[sg] > 0.0f) m_tg = max(m_tg, tg_m[sg]);
            }
            float l_tg = 0.0f;
            float4 o_tg = float4(0.0f);
            ushort col_base = ushort(lane << 2);
            #pragma unroll
            for (uint sg = 0; sg < 4u; ++sg) {
                float ls = tg_l[sg];
                if (ls > 0.0f) {
                    float w = fast::exp2(tg_m[sg] - m_tg);
                    l_tg += ls * w;
                    ushort idx = ushort((sg << 7) + col_base);
                    float4 ovs = float4(
                        tg_o[map_ushort_23_31_sub(idx + ushort(0))],
                        tg_o[map_ushort_23_31_sub(idx + ushort(1))],
                        tg_o[map_ushort_23_31_sub(idx + ushort(2))],
                        tg_o[map_ushort_23_31_sub(idx + ushort(3))]
                    );
                    o_tg = fma(ovs, w, o_tg);
                }
            }
            uint q_h = kv_h * G + g;
            uint outIdx = q_h * nSplits + split_id;
            partO[outIdx * 32u + lane] = o_tg;
            if (lane == 0u) partML[outIdx] = float2(m_tg, l_tg);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dense_bf16_flash_gqa_g4(
    device const float* Q [[buffer(0)]],
    device const uint4* K_bf16 [[buffer(1)]],
    device const uint4* V_bf16 [[buffer(2)]],
    device float4* partO [[buffer(3)]],
    device float2* partML [[buffer(4)]],
    constant uint32_t& Hkv [[buffer(5)]],
    constant uint32_t& N [[buffer(6)]],
    constant uint32_t& nSplits [[buffer(7)]],
    constant float& scale_log2e [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_o[512];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    dense_bf16_flash_gqa_impl<4>(Q, K_bf16, V_bf16, partO, partML, Hkv, N, nSplits, scale_log2e,
                                 tgid, simd_id, lane, tg_o, tg_m, tg_l);
}

kernel void dense_bf16_flash_gqa_g3(
    device const float* Q [[buffer(0)]],
    device const uint4* K_bf16 [[buffer(1)]],
    device const uint4* V_bf16 [[buffer(2)]],
    device float4* partO [[buffer(3)]],
    device float2* partML [[buffer(4)]],
    constant uint32_t& Hkv [[buffer(5)]],
    constant uint32_t& N [[buffer(6)]],
    constant uint32_t& nSplits [[buffer(7)]],
    constant float& scale_log2e [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_o[512];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    dense_bf16_flash_gqa_impl<3>(Q, K_bf16, V_bf16, partO, partML, Hkv, N, nSplits, scale_log2e,
                                 tgid, simd_id, lane, tg_o, tg_m, tg_l);
}

// ---------------------------------------------------------------------------
// 2. Cooperative G-SIMDgroup TGEM-Staged WD-CSD v5 Gx1 Union-Tile (G in {3, 4})
//    - TG = G x 32 threads (128 for G=4, 96 for G=3). ~40 regs -> ZERO spills (maxT=896!).
//    - Cooperative 128-bit uint4 load stages Bc=32 INT8-K (4 KB) + contiguous split-half
//      INT4-V (2 KB) = 6 KB TGEM ONCE (exact 1.0x union KV bytes, zero G-way amplification!).
//    - Bank-conflict-free sub-warp pairing (sub_id=0 lo/hi vs sub_id=1 hi/lo -> 0 conflicts!).
//    - Uniform per-SIMDgroup G-bit head mask skip -> zero warp divergence.
//    - Exact Stage 2 Pivot Shift ((k - mu_p) * q) + non-divisible tail guard (live <= 32).
//    - Register-only sub-warp merge via simd_shuffle_xor(16) -> ZERO TGEM reduction overhead!
// ---------------------------------------------------------------------------
template <uint G>
void wdcsd_v5_union_gqa_impl(
    device const float4* Q,           // [Hq, 32]
    device const uint4* K_i8_u4,      // [Hkv, N, 8] (16 int8 per uint4 -> 128 B/tok)
    device const float* K_scale,      // [Hkv, C]
    device const uint4* V_i4_u4,      // [Hkv, N, 4] (16 split-half bytes per uint4 -> 64 B/tok)
    device const float* V_scale,      // [Hkv, C]
    device const uint2* Mu_bf16,      // [Hkv, C, 32]
    device const uint32_t* pivotIdx,  // [Hq]
    device const uint32_t* unionBlks, // [Hkv, maxUnionStride]
    device const uint8_t* headMasks,  // [Hkv, maxUnionStride]
    device const uint32_t* unionCnt,  // [Hkv]
    device float4* partO,             // [Hq, nSplits, 32]
    device float2* partML,            // [Hq, nSplits]
    uint Hkv, uint N, uint C, uint maxUnionStride, uint nSplits, float scale_log2e,
    uint2 tgid, uint simd_id, uint lane, uint ltid,
    threadgroup uint32_t* tg_k,       // [32 * 32] = 4 KB
    threadgroup uint32_t* tg_v)       // [32 * 16] = 2 KB
{
    uint kv_h = tgid.y;
    uint split_id = tgid.x;
    if (kv_h >= Hkv || split_id >= nSplits) return;

    uint q_h = kv_h * G + simd_id;
    uint myBit = 1u << simd_id;
    uint sub_id = lane >> 4;
    uint sl = lane & 15u;

    // Bank-conflict-free pairing: sub_id=0 accesses banks 0..15 while sub_id=1 accesses banks 16..31!
    uint off_a = (sub_id == 0u) ? sl : (16u + sl);
    uint off_b = (sub_id == 0u) ? (16u + sl) : sl;
    float4 q_a = Q[q_h * 32u + off_a];
    float4 q_b = Q[q_h * 32u + off_b];
    uint piv = pivotIdx[q_h];
    uint pivBase = (kv_h * C + piv) * 32u;
    float4 mp_a = unpack_bf16x4(Mu_bf16[pivBase + off_a]);
    float4 mp_b = unpack_bf16x4(Mu_bf16[pivBase + off_b]);
    float4 o_lo = float4(0.0f), o_hi = float4(0.0f);
    float m_val = -1e30f, l_val = 0.0f;

    uint nThreads = G * 32u;
    uint nU = unionCnt[kv_h];
    uint blksPerSplit = (nU + nSplits - 1u) / nSplits;
    uint blkStart = split_id * blksPerSplit;
    uint blkEnd = min(blkStart + blksPerSplit, nU);
    uint kvBaseTok = kv_h * N;
    uint kvBaseBlk = kv_h * C;
    uint actBase = kv_h * maxUnionStride;

    threadgroup uint4* tg_k_u4 = (threadgroup uint4*)tg_k;
    threadgroup uint4* tg_v_u4 = (threadgroup uint4*)tg_v;

    for (uint bi = blkStart; bi < blkEnd; ++bi) {
        uint blk = unionBlks[actBase + bi];
        uint mask = uint(headMasks[actBase + bi]);
        uint tokBase = blk << 5;
        uint live = min(32u, N - tokBase);

        // Cooperative 128-bit coalesced load of entire Bc=32 block ONCE into 6 KB TGEM!
        uint k_u4s = live << 3;
        for (uint idx = ltid; idx < k_u4s; idx += nThreads) {
            uint tok = tokBase + (idx >> 3);
            tg_k_u4[idx] = K_i8_u4[(kvBaseTok + tok) * 8u + (idx & 7u)];
        }
        uint v_u4s = live << 2;
        for (uint idx = ltid; idx < v_u4s; idx += nThreads) {
            uint tok = tokBase + (idx >> 2);
            tg_v_u4[idx] = V_i4_u4[(kvBaseTok + tok) * 4u + (idx & 3u)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((mask & myBit) != 0u) {
            float ks = K_scale[kvBaseBlk + blk];
            float vs = V_scale[kvBaseBlk + blk];

            for (uint t = sub_id; t < live; t += 4u) {
                uint t1 = t + 2u;
                if (t1 < live) {
                    float4 k0_a = float4(as_type<char4>(tg_k[(t << 5) + off_a])) * ks;
                    float4 k0_b = float4(as_type<char4>(tg_k[(t << 5) + off_b])) * ks;
                    float4 k1_a = float4(as_type<char4>(tg_k[(t1 << 5) + off_a])) * ks;
                    float4 k1_b = float4(as_type<char4>(tg_k[(t1 << 5) + off_b])) * ks;

                    float s0 = sub16_sum(dot(k0_a - mp_a, q_a) + dot(k0_b - mp_b, q_b)) * scale_log2e;
                    float s1 = sub16_sum(dot(k1_a - mp_a, q_a) + dot(k1_b - mp_b, q_b)) * scale_log2e;

                    uint vp0 = tg_v[(t << 4) + sl];
                    uint vp1 = tg_v[(t1 << 4) + sl];
                    float4 v0_lo = (float4(as_type<uchar4>(vp0 & 0x0F0F0F0Fu)) - 8.0f) * vs;
                    float4 v0_hi = (float4(as_type<uchar4>((vp0 >> 4) & 0x0F0F0F0Fu)) - 8.0f) * vs;
                    float4 v1_lo = (float4(as_type<uchar4>(vp1 & 0x0F0F0F0Fu)) - 8.0f) * vs;
                    float4 v1_hi = (float4(as_type<uchar4>((vp1 >> 4) & 0x0F0F0F0Fu)) - 8.0f) * vs;

                    float m_new = max(m_val, max(s0, s1));
                    float alpha = fast::exp2(m_val - m_new);
                    float w0 = fast::exp2(s0 - m_new);
                    float w1 = fast::exp2(s1 - m_new);
                    l_val = fma(l_val, alpha, w0 + w1);
                    m_val = m_new;
                    o_lo = fma(o_lo, alpha, fma(v0_lo, w0, v1_lo * w1));
                    o_hi = fma(o_hi, alpha, fma(v0_hi, w0, v1_hi * w1));
                } else {
                    float4 k0_a = float4(as_type<char4>(tg_k[(t << 5) + off_a])) * ks;
                    float4 k0_b = float4(as_type<char4>(tg_k[(t << 5) + off_b])) * ks;
                    float s0 = sub16_sum(dot(k0_a - mp_a, q_a) + dot(k0_b - mp_b, q_b)) * scale_log2e;
                    uint vp0 = tg_v[(t << 4) + sl];
                    float4 v0_lo = (float4(as_type<uchar4>(vp0 & 0x0F0F0F0Fu)) - 8.0f) * vs;
                    float4 v0_hi = (float4(as_type<uchar4>((vp0 >> 4) & 0x0F0F0F0Fu)) - 8.0f) * vs;
                    float m_new = max(m_val, s0);
                    float alpha = fast::exp2(m_val - m_new);
                    float w0 = fast::exp2(s0 - m_new);
                    l_val = fma(l_val, alpha, w0);
                    m_val = m_new;
                    o_lo = fma(o_lo, alpha, v0_lo * w0);
                    o_hi = fma(o_hi, alpha, v0_hi * w0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Register-only merge of sub_id=0 and sub_id=1 via simd_shuffle_xor(16)!
    float m_other = simd_shuffle_xor(m_val, 16);
    float l_other = simd_shuffle_xor(l_val, 16);
    float m_all = max(m_val, m_other);
    float w_me = (l_val > 0.0f) ? fast::exp2(m_val - m_all) : 0.0f;
    float w_ot = (l_other > 0.0f) ? fast::exp2(m_other - m_all) : 0.0f;
    float l_all = l_val * w_me + l_other * w_ot;
    o_lo = fma(o_lo, w_me, simd_shuffle_xor(o_lo, 16) * w_ot);
    o_hi = fma(o_hi, w_me, simd_shuffle_xor(o_hi, 16) * w_ot);

    if (sub_id == 0u) {
        uint outIdx = q_h * nSplits + split_id;
        partO[outIdx * 32u + sl] = o_lo;
        partO[outIdx * 32u + 16u + sl] = o_hi;
        if (sl == 0u) partML[outIdx] = float2(m_all, l_all);
    }
}

kernel void wdcsd_v5_union_gqa_g4(
    device const float4* Q [[buffer(0)]],
    device const uint4* K_i8 [[buffer(1)]],
    device const float* K_scale [[buffer(2)]],
    device const uint4* V_i4 [[buffer(3)]],
    device const float* V_scale [[buffer(4)]],
    device const uint2* Mu_bf16 [[buffer(5)]],
    device const uint32_t* pivotIdx [[buffer(6)]],
    device const uint32_t* unionBlks [[buffer(7)]],
    device const uint8_t* headMasks [[buffer(8)]],
    device const uint32_t* unionCnt [[buffer(9)]],
    device float4* partO [[buffer(10)]],
    device float2* partML [[buffer(11)]],
    constant uint32_t& Hkv [[buffer(12)]],
    constant uint32_t& N [[buffer(13)]],
    constant uint32_t& C [[buffer(14)]],
    constant uint32_t& maxUnionStride [[buffer(15)]],
    constant uint32_t& nSplits [[buffer(16)]],
    constant float& scale_log2e [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint ltid [[thread_index_in_threadgroup]])
{
    threadgroup uint32_t tg_k[1024];
    threadgroup uint32_t tg_v[512];
    wdcsd_v5_union_gqa_impl<4>(Q, K_i8, K_scale, V_i4, V_scale, Mu_bf16, pivotIdx,
                               unionBlks, headMasks, unionCnt, partO, partML,
                               Hkv, N, C, maxUnionStride, nSplits, scale_log2e,
                               tgid, simd_id, lane, ltid, tg_k, tg_v);
}

kernel void wdcsd_v5_union_gqa_g3(
    device const float4* Q [[buffer(0)]],
    device const uint4* K_i8 [[buffer(1)]],
    device const float* K_scale [[buffer(2)]],
    device const uint4* V_i4 [[buffer(3)]],
    device const float* V_scale [[buffer(4)]],
    device const uint2* Mu_bf16 [[buffer(5)]],
    device const uint32_t* pivotIdx [[buffer(6)]],
    device const uint32_t* unionBlks [[buffer(7)]],
    device const uint8_t* headMasks [[buffer(8)]],
    device const uint32_t* unionCnt [[buffer(9)]],
    device float4* partO [[buffer(10)]],
    device float2* partML [[buffer(11)]],
    constant uint32_t& Hkv [[buffer(12)]],
    constant uint32_t& N [[buffer(13)]],
    constant uint32_t& C [[buffer(14)]],
    constant uint32_t& maxUnionStride [[buffer(15)]],
    constant uint32_t& nSplits [[buffer(16)]],
    constant float& scale_log2e [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint ltid [[thread_index_in_threadgroup]])
{
    threadgroup uint32_t tg_k[1024];
    threadgroup uint32_t tg_v[512];
    wdcsd_v5_union_gqa_impl<3>(Q, K_i8, K_scale, V_i4, V_scale, Mu_bf16, pivotIdx,
                               unionBlks, headMasks, unionCnt, partO, partML,
                               Hkv, N, C, maxUnionStride, nSplits, scale_log2e,
                               tgid, simd_id, lane, ltid, tg_k, tg_v);
}

// ---------------------------------------------------------------------------
// 3. Per-Head Non-Union Gather (same 16-lane sub-warp engine, 1 head/TG ->
//    direct apples-to-apples isolation of Gx1 union KV savings vs G*p!)
// ---------------------------------------------------------------------------
kernel void wdcsd_v5_perhead_gqa(
    device const float4* Q [[buffer(0)]],
    device const uint32_t* K_i8 [[buffer(1)]],
    device const float* K_scale [[buffer(2)]],
    device const uint32_t* V_i4 [[buffer(3)]],
    device const float* V_scale [[buffer(4)]],
    device const uint2* Mu_bf16 [[buffer(5)]],
    device const uint32_t* pivotIdx [[buffer(6)]],
    device const uint32_t* headBlks [[buffer(7)]],
    device const uint32_t* headCnt [[buffer(8)]],
    device float4* partO [[buffer(9)]],
    device float2* partML [[buffer(10)]],
    constant uint32_t& Hq [[buffer(11)]],
    constant uint32_t& G [[buffer(12)]],
    constant uint32_t& N [[buffer(13)]],
    constant uint32_t& C [[buffer(14)]],
    constant uint32_t& maxHeadStride [[buffer(15)]],
    constant uint32_t& nSplits [[buffer(16)]],
    constant float& scale_log2e [[buffer(17)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_o[1024];
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];

    uint q_h = tgid.y;
    uint split_id = tgid.x;
    if (q_h >= Hq || split_id >= nSplits) return;
    uint kv_h = q_h / G;

    uint sub_id = lane >> 4;
    uint sl = lane & 15u;
    uint sw_id = (simd_id << 1) + sub_id;

    float4 q_lo = Q[q_h * 32u + sl];
    float4 q_hi = Q[q_h * 32u + 16u + sl];
    uint piv = pivotIdx[q_h];
    uint pivBase = (kv_h * C + piv) * 32u;
    float4 mp_lo = unpack_bf16x4(Mu_bf16[pivBase + sl]);
    float4 mp_hi = unpack_bf16x4(Mu_bf16[pivBase + 16u + sl]);
    float4 o_lo = float4(0.0f), o_hi = float4(0.0f);
    float m_val = -1e30f, l_val = 0.0f;

    uint nH = headCnt[q_h];
    uint blksPerSplit = (nH + nSplits - 1u) / nSplits;
    uint blkStart = split_id * blksPerSplit;
    uint blkEnd = min(blkStart + blksPerSplit, nH);
    uint kvBaseTok = kv_h * N;
    uint kvBaseBlk = kv_h * C;
    uint actBase = q_h * maxHeadStride;

    for (uint bi = blkStart; bi < blkEnd; ++bi) {
        uint blk = headBlks[actBase + bi];
        float ks = K_scale[kvBaseBlk + blk];
        float vs = V_scale[kvBaseBlk + blk];
        uint tokBase = blk << 5;

        #pragma unroll
        for (uint pair = 0; pair < 2u; ++pair) {
            uint t0 = tokBase + sw_id + (pair << 4);
            uint t1 = t0 + 8u;
            if (t0 >= N) break;

            if (t1 < N) {
                uint gt0 = kvBaseTok + t0;
                uint gt1 = kvBaseTok + t1;
                float4 k0_lo = float4(as_type<char4>(K_i8[gt0 * 32u + sl])) * ks;
                float4 k0_hi = float4(as_type<char4>(K_i8[gt0 * 32u + 16u + sl])) * ks;
                float4 k1_lo = float4(as_type<char4>(K_i8[gt1 * 32u + sl])) * ks;
                float4 k1_hi = float4(as_type<char4>(K_i8[gt1 * 32u + 16u + sl])) * ks;
                float s0 = sub16_sum(dot(k0_lo - mp_lo, q_lo) + dot(k0_hi - mp_hi, q_hi)) * scale_log2e;
                float s1 = sub16_sum(dot(k1_lo - mp_lo, q_lo) + dot(k1_hi - mp_hi, q_hi)) * scale_log2e;
                uint vp0 = V_i4[gt0 * 16u + sl];
                uint vp1 = V_i4[gt1 * 16u + sl];
                float4 v0_lo = (float4(as_type<uchar4>(vp0 & 0x0F0F0F0Fu)) - 8.0f) * vs;
                float4 v0_hi = (float4(as_type<uchar4>((vp0 >> 4) & 0x0F0F0F0Fu)) - 8.0f) * vs;
                float4 v1_lo = (float4(as_type<uchar4>(vp1 & 0x0F0F0F0Fu)) - 8.0f) * vs;
                float4 v1_hi = (float4(as_type<uchar4>((vp1 >> 4) & 0x0F0F0F0Fu)) - 8.0f) * vs;
                float m_new = max(m_val, max(s0, s1));
                float alpha = fast::exp2(m_val - m_new);
                float w0 = fast::exp2(s0 - m_new);
                float w1 = fast::exp2(s1 - m_new);
                l_val = fma(l_val, alpha, w0 + w1);
                m_val = m_new;
                o_lo = fma(o_lo, alpha, fma(v0_lo, w0, v1_lo * w1));
                o_hi = fma(o_hi, alpha, fma(v0_hi, w0, v1_hi * w1));
            } else {
                uint gt0 = kvBaseTok + t0;
                float4 k0_lo = float4(as_type<char4>(K_i8[gt0 * 32u + sl])) * ks;
                float4 k0_hi = float4(as_type<char4>(K_i8[gt0 * 32u + 16u + sl])) * ks;
                float s0 = sub16_sum(dot(k0_lo - mp_lo, q_lo) + dot(k0_hi - mp_hi, q_hi)) * scale_log2e;
                uint vp0 = V_i4[gt0 * 16u + sl];
                float4 v0_lo = (float4(as_type<uchar4>(vp0 & 0x0F0F0F0Fu)) - 8.0f) * vs;
                float4 v0_hi = (float4(as_type<uchar4>((vp0 >> 4) & 0x0F0F0F0Fu)) - 8.0f) * vs;
                float m_new = max(m_val, s0);
                float alpha = fast::exp2(m_val - m_new);
                float w0 = fast::exp2(s0 - m_new);
                l_val = fma(l_val, alpha, w0);
                m_val = m_new;
                o_lo = fma(o_lo, alpha, v0_lo * w0);
                o_hi = fma(o_hi, alpha, v0_hi * w0);
            }
        }
    }

    ushort lo_base = ushort((sw_id << 7) + (sl << 2));
    ushort hi_base = ushort((sw_id << 7) + 64u + (sl << 2));
    tg_o[map_ushort_23_31_sub(lo_base + ushort(0))] = o_lo.x;
    tg_o[map_ushort_23_31_sub(lo_base + ushort(1))] = o_lo.y;
    tg_o[map_ushort_23_31_sub(lo_base + ushort(2))] = o_lo.z;
    tg_o[map_ushort_23_31_sub(lo_base + ushort(3))] = o_lo.w;
    tg_o[map_ushort_23_31_sub(hi_base + ushort(0))] = o_hi.x;
    tg_o[map_ushort_23_31_sub(hi_base + ushort(1))] = o_hi.y;
    tg_o[map_ushort_23_31_sub(hi_base + ushort(2))] = o_hi.z;
    tg_o[map_ushort_23_31_sub(hi_base + ushort(3))] = o_hi.w;
    if (sl == 0u) { tg_m[sw_id] = m_val; tg_l[sw_id] = l_val; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float m_tg = -1e30f;
        #pragma unroll
        for (uint sw = 0; sw < 8u; ++sw) {
            if (tg_l[sw] > 0.0f) m_tg = max(m_tg, tg_m[sw]);
        }
        float l_tg = 0.0f;
        float4 o_tg = float4(0.0f);
        ushort col_base = ushort(lane << 2);
        #pragma unroll
        for (uint sw = 0; sw < 8u; ++sw) {
            float ls = tg_l[sw];
            if (ls > 0.0f) {
                float w = fast::exp2(tg_m[sw] - m_tg);
                l_tg += ls * w;
                ushort idx = ushort((sw << 7) + col_base);
                float4 ovs = float4(
                    tg_o[map_ushort_23_31_sub(idx + ushort(0))],
                    tg_o[map_ushort_23_31_sub(idx + ushort(1))],
                    tg_o[map_ushort_23_31_sub(idx + ushort(2))],
                    tg_o[map_ushort_23_31_sub(idx + ushort(3))]
                );
                o_tg = fma(ovs, w, o_tg);
            }
        }
        uint outIdx = q_h * nSplits + split_id;
        partO[outIdx * 32u + lane] = o_tg;
        if (lane == 0u) partML[outIdx] = float2(m_tg, l_tg);
    }
}

// ---------------------------------------------------------------------------
// 4. Parallel 4-SIMDgroup Stage 2 Split-K Reduction (< 6 us even at 128 splits!)
// ---------------------------------------------------------------------------
kernel void flash_gqa_stage2_reduce(
    device const float4* partO [[buffer(0)]],
    device const float2* partML [[buffer(1)]],
    device float4* finalO [[buffer(2)]],
    constant uint32_t& nSplits [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 tg_o[128]; // [4][32] float4
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    uint q_h = tgid;
    float m_loc = -1e30f;
    for (uint s = simd_id; s < nSplits; s += 4u) {
        float2 ml = partML[q_h * nSplits + s];
        if (ml.y > 0.0f) m_loc = max(m_loc, ml.x);
    }
    float l_loc = 0.0f;
    float4 o_loc = float4(0.0f);
    for (uint s = simd_id; s < nSplits; s += 4u) {
        float2 ml = partML[q_h * nSplits + s];
        if (ml.y > 0.0f) {
            float w = fast::exp2(ml.x - m_loc);
            l_loc += ml.y * w;
            o_loc = fma(partO[(q_h * nSplits + s) * 32u + lane], w, o_loc);
        }
    }
    tg_o[simd_id * 32u + lane] = o_loc;
    if (lane == 0u) { tg_m[simd_id] = m_loc; tg_l[simd_id] = l_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float m_all = -1e30f;
        #pragma unroll
        for (uint sg = 0; sg < 4u; ++sg) {
            if (tg_l[sg] > 0.0f) m_all = max(m_all, tg_m[sg]);
        }
        float l_all = 0.0f;
        float4 o_all = float4(0.0f);
        #pragma unroll
        for (uint sg = 0; sg < 4u; ++sg) {
            if (tg_l[sg] > 0.0f) {
                float w = fast::exp2(tg_m[sg] - m_all);
                l_all += tg_l[sg] * w;
                o_all = fma(tg_o[sg * 32u + lane], w, o_all);
            }
        }
        finalO[q_h * 32u + lane] = o_all / max(l_all, 1e-30f);
    }
}

// P6 warmup kernel (drives GPU cleanly through 16.7 ms DVFS ramp to 1296 MHz)
kernel void p6_warmup_fma(device float* out [[buffer(0)]],
                          constant uint32_t& iters [[buffer(1)]],
                          uint tid [[thread_position_in_grid]]) {
    float a = 1.0000001f + float(tid & 31u) * 1e-7f;
    float b = 0.9999999f;
    float c0 = 0.1f, c1 = 0.2f, c2 = 0.3f, c3 = 0.4f;
    for (uint i = 0; i < iters; ++i) {
        c0 = fma(c0, a, b); c1 = fma(c1, a, b);
        c2 = fma(c2, a, b); c3 = fma(c3, a, b);
    }
    if (tid < 256u) out[tid] = c0 + c1 + c2 + c3;
}
)";

// -------------------- Exact Portable Math & PRNG Helpers --------------------

static inline uint64_t splitmix64_next(uint64_t &state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double rand_u01(uint64_t &state) {
    uint64_t r = splitmix64_next(state) >> 11;
    return ((double)r + 0.5) * (1.0 / 9007199254740992.0);
}

static inline double rand_normal(uint64_t &state) {
    double u1 = rand_u01(state);
    double u2 = rand_u01(state);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) u |= 0x00400000u;
        return (uint16_t)(u >> 16);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float round_to_bf16_f32(float x) {
    return bf16_to_f32(f32_to_bf16(x));
}

static inline float ceil_f32(double x) {
    float f = (float)x;
    if ((double)f < x) f = std::nextafterf(f, std::numeric_limits<float>::infinity());
    return f;
}

#pragma clang fp contract(off)
static inline void eval_wdcsd_bounds_f32(
    float mid, float abs_dot, float norm_q, float radius, float scale, uint32_t D,
    float &ub_out, float &lb_a_out, float &lb_b_out)
{
    const float two_u = 1.1920928955078125e-7f; // 2 * 2^-24
    float half = norm_q * radius;
    float width = scale * half;
    float mag = abs_dot + width;
    float pad = (16.0f * (float)D * two_u) * (1.0f + mag);
    ub_out = (mid + width) + pad;
    lb_a_out = (mid - width) - pad;
    lb_b_out = (mid - (0.00390625f * abs_dot)) - pad; // 2^-8 exact
}
#pragma clang fp contract(on)

// -------------------- Workload Container & Certified Index --------------------

struct WdCsdWorkload {
    uint32_t Hq = 0, Hkv = 0, G = 0, D = 128, Bc = 32, N = 0, C = 0;
    uint32_t ld_col_pad = 0; // +128 B padded C stride (C + 32) avoiding V008 4096 B AMX cliff
    float sigma = 12.0f, scale = 0.0f, margin = 20.0f;

    std::vector<float> Q;              // [Hq, D]
    std::vector<uint16_t> K_bf16;      // [Hkv, N, D]
    std::vector<uint16_t> V_bf16;      // [Hkv, N, D]
    std::vector<int8_t> K_i8;          // [Hkv, N, D]
    std::vector<float> K_scale;        // [Hkv, C]
    std::vector<uint8_t> V_i4;         // [Hkv, N, D/2] contiguous split-half
    std::vector<float> V_scale;        // [Hkv, C]
    std::vector<uint16_t> Mu_bf16;     // [Hkv, C, D]
    std::vector<float> MuT_pad;        // [Hkv, D, ld_col_pad]
    std::vector<float> AbsMuT_pad;     // [Hkv, D, ld_col_pad]
    std::vector<float> Radius;         // [Hkv, C]
};

static WdCsdWorkload build_synthetic_passkey(
    uint32_t Hq, uint32_t Hkv, uint32_t N, float sigma, float margin, uint64_t seed)
{
    WdCsdWorkload w;
    w.Hq = Hq; w.Hkv = Hkv; w.G = Hq / Hkv; w.D = 128; w.Bc = 32;
    w.N = N; w.C = (N + w.Bc - 1u) / w.Bc;
    w.ld_col_pad = w.C + 32u;
    w.sigma = sigma;
    w.scale = sigma / std::sqrt((float)w.D);
    w.margin = ceil_f32((double)margin);

    w.Q.resize((size_t)Hq * w.D);
    w.K_bf16.resize((size_t)Hkv * N * w.D);
    w.V_bf16.resize((size_t)Hkv * N * w.D);
    w.K_i8.resize((size_t)Hkv * N * w.D);
    w.K_scale.resize((size_t)Hkv * w.C);
    w.V_i4.resize((size_t)Hkv * N * (w.D / 2));
    w.V_scale.resize((size_t)Hkv * w.C);
    w.Mu_bf16.resize((size_t)Hkv * w.C * w.D);
    w.MuT_pad.assign((size_t)Hkv * w.D * w.ld_col_pad, 0.0f);
    w.AbsMuT_pad.assign((size_t)Hkv * w.D * w.ld_col_pad, 0.0f);
    w.Radius.resize((size_t)Hkv * w.C);

    std::vector<double> gain(w.D);
    for (uint32_t d = 0; d < w.D; ++d) {
        gain[d] = 1.2 + (0.7 - 1.2) * ((double)d / (double)(w.D - 1u));
    }
    std::vector<double> rho(w.G);
    for (uint32_t g = 0; g < w.G; ++g) {
        rho[g] = (w.G == 1u) ? 0.60 : (0.48 + (0.72 - 0.48) * ((double)g / (double)(w.G - 1u)));
    }

    WdCsdWorkload *wp = &w;
    const double *gain_p = gain.data();
    const double *rho_p = rho.data();
    dispatch_apply(Hkv, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h_idx) {
        WdCsdWorkload &wr = *wp;
        uint32_t h = (uint32_t)h_idx;
        uint64_t st = seed ^ ((uint64_t)(h + 1u) * 0xD1B54A32D192ED03ULL);
        uint32_t C = wr.C, D = wr.D, Bc = wr.Bc, G = wr.G, ldc = wr.ld_col_pad;

        std::vector<double> z((size_t)C * D);
        for (size_t i = 0; i < z.size(); ++i) z[i] = rand_normal(st);

        std::vector<double> topics((size_t)C * D);
        for (uint32_t c = 0; c < C; ++c) {
            uint32_t prev = (c == 0u) ? (C - 1u) : (c - 1u);
            for (uint32_t d = 0; d < D; ++d) {
                topics[(size_t)c * D + d] = 0.8 * z[(size_t)c * D + d] + 0.6 * z[(size_t)prev * D + d];
            }
        }

        for (uint32_t g = 0; g < G; ++g) {
            uint32_t chosen = (uint32_t)(splitmix64_next(st) % C);
            double r = rho_p[g];
            double s1 = std::sqrt(1.0 - r * r);
            uint32_t q_h = h * G + g;
            for (uint32_t d = 0; d < D; ++d) {
                double qv = (r * topics[(size_t)chosen * D + d] + s1 * rand_normal(st)) * gain_p[d];
                wr.Q[(size_t)q_h * D + d] = round_to_bf16_f32((float)qv);
            }
        }

        std::vector<float> k_raw(Bc * D);
        std::vector<float> v_raw(Bc * D);
        std::vector<double> mu_fp64(D);

        for (uint32_t c = 0; c < C; ++c) {
            uint32_t tok0 = c * Bc;
            uint32_t live = std::min(Bc, N - tok0);
            float max_abs_k = 0.0f;
            float max_abs_v = 0.0f;

            for (uint32_t t = 0; t < live; ++t) {
                size_t gtok = (size_t)h * N + tok0 + t;
                for (uint32_t d = 0; d < D; ++d) {
                    double kv = (topics[(size_t)c * D + d] + 0.12 * rand_normal(st)) * gain_p[d];
                    float kf = round_to_bf16_f32((float)kv);
                    double vv = std::tanh(0.9 * rand_normal(st) + 0.4 * (double)kf);
                    float vf = round_to_bf16_f32((float)vv);
                    k_raw[t * D + d] = kf;
                    v_raw[t * D + d] = vf;
                    wr.K_bf16[gtok * D + d] = f32_to_bf16(kf);
                    wr.V_bf16[gtok * D + d] = f32_to_bf16(vf);
                    max_abs_k = std::max(max_abs_k, std::fabs(kf));
                    max_abs_v = std::max(max_abs_v, std::fabs(vf));
                }
            }

            float ks = std::max(max_abs_k / 127.0f, 1e-30f);
            float vs = std::max(max_abs_v / 7.0f, 1e-30f);
            wr.K_scale[(size_t)h * C + c] = ks;
            wr.V_scale[(size_t)h * C + c] = vs;

            std::fill(mu_fp64.begin(), mu_fp64.end(), 0.0);
            for (uint32_t t = 0; t < live; ++t) {
                size_t gtok = (size_t)h * N + tok0 + t;
                int8_t *k_dst = &wr.K_i8[gtok * D];
                uint8_t *v_dst = &wr.V_i4[gtok * (D / 2)];
                int vq_tmp[128];
                for (uint32_t d = 0; d < D; ++d) {
                    int kq = (int)std::llround((double)k_raw[t * D + d] / (double)ks);
                    kq = std::max(-127, std::min(127, kq));
                    k_dst[d] = (int8_t)kq;
                    float k_deq = (float)kq * ks;
                    mu_fp64[d] += (double)k_deq;

                    int vq = (int)std::llround((double)v_raw[t * D + d] / (double)vs);
                    vq = std::max(-7, std::min(7, vq));
                    vq_tmp[d] = vq;
                }
                for (uint32_t j = 0; j < D / 2; ++j) {
                    uint8_t lo = (uint8_t)(vq_tmp[j] + 8);
                    uint8_t hi = (uint8_t)(vq_tmp[j + (D / 2)] + 8);
                    v_dst[j] = (uint8_t)(lo | (hi << 4));
                }
            }

            uint16_t *mu_dst = &wr.Mu_bf16[((size_t)h * C + c) * D];
            double mu_stored[128];
            for (uint32_t d = 0; d < D; ++d) {
                uint16_t b = f32_to_bf16((float)(mu_fp64[d] / (double)live));
                float mf = bf16_to_f32(b);
                mu_dst[d] = b;
                wr.MuT_pad[((size_t)h * D + d) * ldc + c] = mf;
                wr.AbsMuT_pad[((size_t)h * D + d) * ldc + c] = std::fabs(mf);
                mu_stored[d] = (double)mf;
            }

            double max_dist = 0.0;
            for (uint32_t t = 0; t < live; ++t) {
                size_t gtok = (size_t)h * N + tok0 + t;
                const int8_t *k_src = &wr.K_i8[gtok * D];
                double dist2 = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    double kd = (double)((float)k_src[d] * ks);
                    double diff = kd - mu_stored[d];
                    dist2 += diff * diff;
                }
                max_dist = std::max(max_dist, std::sqrt(dist2));
            }
            double r_fp64 = (1.0 + std::ldexp(1.0, -40)) * max_dist;
            wr.Radius[(size_t)h * C + c] = ceil_f32(r_fp64);
        }
    });

    return w;
}

// -------------------- Fast Certified +128B-Padded 8P->2P-AMX Screener --------------------

struct ScreenResult {
    std::vector<uint32_t> unionBlks;
    std::vector<uint8_t> headMasks;
    std::vector<uint32_t> unionCnt;
    std::vector<uint32_t> headBlks;
    std::vector<uint32_t> headCnt;
    std::vector<uint32_t> pivotIdx;
    std::vector<float> anchorVal;
    std::vector<float> allUB;
    std::vector<float> allLBA;
    std::vector<float> allLBB;
    double p_per_head = 0.0;
    double p_union = 0.0;
    double avg_union_blks = 0.0;
    double avg_head_blks = 0.0;
    double screen_us = 0.0;
};

static ScreenResult run_8p_amx_screen(
    const WdCsdWorkload &w, int mode /* 0=Mode A, 1=Mode B */,
    bool save_bounds, int timed_reps)
{
    ScreenResult sr;
    uint32_t Hq = w.Hq, Hkv = w.Hkv, G = w.G, D = w.D, C = w.C, ldc = w.ld_col_pad;
    sr.unionBlks.assign((size_t)Hkv * C, 0u);
    sr.headMasks.assign((size_t)Hkv * C, 0u);
    sr.unionCnt.assign(Hkv, 0u);
    sr.headBlks.assign((size_t)Hq * C, 0u);
    sr.headCnt.assign(Hq, 0u);
    sr.pivotIdx.assign(Hq, 0u);
    sr.anchorVal.assign(Hq, -1e30f);
    if (save_bounds) {
        sr.allUB.assign((size_t)Hq * C, 0.0f);
        sr.allLBA.assign((size_t)Hq * C, 0.0f);
        sr.allLBB.assign((size_t)Hq * C, 0.0f);
    }

    std::vector<float> absQ((size_t)Hq * D);
    std::vector<float> normQ(Hq);
    const float q_limit = std::ldexp(1.0f, 50);
    for (uint32_t qh = 0; qh < Hq; ++qh) {
        double n2 = 0.0;
        for (uint32_t d = 0; d < D; ++d) {
            float qv = w.Q[(size_t)qh * D + d];
            if (!std::isfinite(qv) || std::fabs(qv) > q_limit) {
                fprintf(stderr, "FATAL: Q magnitude/finiteness guard tripped\n");
                std::exit(2);
            }
            absQ[(size_t)qh * D + d] = std::fabs(qv);
            n2 += (double)qv * (double)qv;
        }
        normQ[qh] = std::sqrt((float)n2 + 1e-34f);
    }

    // Per-KV-head buffers so all 8 Firestorm cores (1/KV head) drive 2P-AMX + scalar compact concurrently!
    std::vector<float> mid_all((size_t)Hq * ldc, 0.0f);
    std::vector<float> abs_all((size_t)Hq * ldc, 0.0f);
    std::vector<float> ub_all((size_t)Hq * C, 0.0f);

    const WdCsdWorkload *wp = &w;
    const float *absQ_p = absQ.data();
    const float *normQ_p = normQ.data();
    float *mid_p = mid_all.data();
    float *abs_p = abs_all.data();
    float *ub_p = ub_all.data();
    ScreenResult *srp = &sr;

    auto run_once = [&](bool do_save) {
        dispatch_apply(Hkv, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t h_idx) {
            BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
            uint32_t h = (uint32_t)h_idx;
            const WdCsdWorkload &wr = *wp;
            ScreenResult &srr = *srp;
            const float *q_h = &wr.Q[(size_t)h * G * D];
            const float *aq_h = &absQ_p[(size_t)h * G * D];
            const float *mut_h = &wr.MuT_pad[(size_t)h * D * ldc];
            const float *amut_h = &wr.AbsMuT_pad[(size_t)h * D * ldc];
            const float *rad_h = &wr.Radius[(size_t)h * C];
            float *mid_h = &mid_p[(size_t)h * G * ldc];
            float *abs_h = &abs_p[(size_t)h * G * ldc];
            float *ub_h = &ub_p[(size_t)h * G * C];

            // +128B-padded CblasNoTrans SGEMM avoiding V008 4096 B AMX aliasing cliff
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)G, (int)C, (int)D,
                        wr.scale, q_h, (int)D, mut_h, (int)ldc,
                        0.0f, mid_h, (int)ldc);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)G, (int)C, (int)D,
                        wr.scale, aq_h, (int)D, amut_h, (int)ldc,
                        0.0f, abs_h, (int)ldc);

            float best_a[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            uint32_t best_p[4] = {0u, 0u, 0u, 0u};

            for (uint32_t g = 0; g < G; ++g) {
                uint32_t q_h_idx = h * G + g;
                float nq = normQ_p[q_h_idx];
                const float *mrow = &mid_h[(size_t)g * ldc];
                const float *arow = &abs_h[(size_t)g * ldc];
                float *ub_dst = &ub_h[(size_t)g * C];
                float ba = -1e30f;
                uint32_t bp = 0u;
                for (uint32_t c = 0; c < C; ++c) {
                    float ub = 0.0f, lba = 0.0f, lbb = 0.0f;
                    eval_wdcsd_bounds_f32(mrow[c], arow[c], nq, rad_h[c], wr.scale, D, ub, lba, lbb);
                    ub_dst[c] = ub;
                    float lb_use = (mode == 0) ? lba : lbb;
                    if (lb_use > ba) {
                        ba = lb_use;
                        bp = c;
                    }
                    if (do_save) {
                        srr.allUB[(size_t)q_h_idx * C + c] = ub;
                        srr.allLBA[(size_t)q_h_idx * C + c] = lba;
                        srr.allLBB[(size_t)q_h_idx * C + c] = lbb;
                    }
                }
                best_a[g] = ba;
                best_p[g] = bp;
            }

            float thresh[4];
            for (uint32_t g = 0; g < G; ++g) {
                uint32_t q_h_idx = h * G + g;
                srr.pivotIdx[q_h_idx] = best_p[g];
                srr.anchorVal[q_h_idx] = best_a[g];
                thresh[g] = best_a[g] - wr.margin;
                srr.headCnt[q_h_idx] = 0u;
            }

            uint32_t ucnt = 0u;
            uint32_t *ub_out = &srr.unionBlks[(size_t)h * C];
            uint8_t *mk_out = &srr.headMasks[(size_t)h * C];
            for (uint32_t c = 0; c < C; ++c) {
                uint8_t mask = 0u;
                for (uint32_t g = 0; g < G; ++g) {
                    if (ub_h[(size_t)g * C + c] >= thresh[g]) {
                        mask |= (uint8_t)(1u << g);
                        uint32_t q_h_idx = h * G + g;
                        srr.headBlks[(size_t)q_h_idx * C + srr.headCnt[q_h_idx]++] = c;
                    }
                }
                if (mask != 0u) {
                    ub_out[ucnt] = c;
                    mk_out[ucnt] = mask;
                    ucnt++;
                }
            }
            srr.unionCnt[h] = ucnt;
        });
    };

    // Warmup + timed reps
    for (int r = 0; r < 5; ++r) run_once(false);
    double freq = (double)m1max_read_cntfrq();
    std::vector<double> us_list;
    us_list.reserve((size_t)timed_reps);
    for (int r = 0; r < timed_reps; ++r) {
        uint64_t t0 = m1max_read_cntvct();
        run_once(save_bounds && r == timed_reps - 1);
        uint64_t t1 = m1max_read_cntvct();
        us_list.push_back((double)(t1 - t0) * 1e6 / freq);
    }
    std::sort(us_list.begin(), us_list.end());
    sr.screen_us = us_list[us_list.size() / 2];

    uint64_t sum_u = 0, sum_h = 0;
    for (uint32_t h = 0; h < Hkv; ++h) sum_u += sr.unionCnt[h];
    for (uint32_t qh = 0; qh < Hq; ++qh) sum_h += sr.headCnt[qh];
    sr.avg_union_blks = (double)sum_u / (double)Hkv;
    sr.avg_head_blks = (double)sum_h / (double)Hq;
    sr.p_union = sr.avg_union_blks / (double)C;
    sr.p_per_head = sr.avg_head_blks / (double)C;
    return sr;
}

// -------------------- Mandatory FP64 Certificate Auditor --------------------

struct CertAuditReport {
    uint64_t total_head_clusters = 0;
    uint64_t viol_ub = 0;
    uint64_t viol_mode_a_lb = 0;
    uint64_t viol_mode_b_lomean = 0;
    uint64_t viol_tail_clusters = 0;
    double min_anchor_slack_a = 1e30;
    double min_anchor_slack_b = 1e30;
    double min_ub_slack = 1e30;
    double min_lomean_slack = 1e30;
};

static CertAuditReport audit_certificates_fp64(
    const WdCsdWorkload &w, const ScreenResult &sr_a, const ScreenResult &sr_b)
{
    CertAuditReport rep;
    uint32_t Hkv = w.Hkv, G = w.G, D = w.D, C = w.C, Bc = w.Bc, N = w.N;
    rep.total_head_clusters = (uint64_t)w.Hq * C;

    for (uint32_t h = 0; h < Hkv; ++h) {
        for (uint32_t g = 0; g < G; ++g) {
            uint32_t qh = h * G + g;
            const float *qv = &w.Q[(size_t)qh * D];
            double piv_max_a = -1e30, piv_max_b = -1e30;
            uint32_t piv_a = sr_a.pivotIdx[qh];
            uint32_t piv_b = sr_b.pivotIdx[qh];

            for (uint32_t c = 0; c < C; ++c) {
                uint32_t tok0 = c * Bc;
                uint32_t live = std::min(Bc, N - tok0);
                float ks = w.K_scale[(size_t)h * C + c];
                double mn = 1e30, mx = -1e30, sum_x = 0.0;
                for (uint32_t t = 0; t < live; ++t) {
                    const int8_t *k_src = &w.K_i8[((size_t)h * N + tok0 + t) * D];
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; ++d) {
                        double kd = (double)((float)k_src[d] * ks);
                        dot += (double)qv[d] * kd;
                    }
                    double x = (double)w.scale * dot;
                    mn = std::min(mn, x);
                    mx = std::max(mx, x);
                    sum_x += x;
                }
                double mean_x = sum_x / (double)live;
                double ub = (double)sr_a.allUB[(size_t)qh * C + c];
                double lba = (double)sr_a.allLBA[(size_t)qh * C + c];
                double lbb = (double)sr_b.allLBB[(size_t)qh * C + c];

                if (mx > ub) {
                    rep.viol_ub++;
                    if (live < Bc) rep.viol_tail_clusters++;
                }
                if (lba > mn) {
                    rep.viol_mode_a_lb++;
                    if (live < Bc) rep.viol_tail_clusters++;
                }
                if (lbb > mean_x || mean_x > mx + 1e-12) {
                    rep.viol_mode_b_lomean++;
                    if (live < Bc) rep.viol_tail_clusters++;
                }
                rep.min_ub_slack = std::min(rep.min_ub_slack, ub - mx);
                rep.min_lomean_slack = std::min(rep.min_lomean_slack, mean_x - lbb);

                if (c == piv_a) piv_max_a = mx;
                if (c == piv_b) piv_max_b = mx;
            }
            rep.min_anchor_slack_a = std::min(rep.min_anchor_slack_a, piv_max_a - (double)sr_a.anchorVal[qh]);
            rep.min_anchor_slack_b = std::min(rep.min_anchor_slack_b, piv_max_b - (double)sr_b.anchorVal[qh]);
        }
    }
    return rep;
}

static std::vector<double> compute_fp64_dense_ref(const WdCsdWorkload &w, bool quantized_kv, uint32_t max_qheads) {
    uint32_t Hcheck = std::min(w.Hq, max_qheads);
    std::vector<double> out((size_t)Hcheck * w.D, 0.0);
    for (uint32_t qh = 0; qh < Hcheck; ++qh) {
        uint32_t h = qh / w.G;
        const float *qv = &w.Q[(size_t)qh * w.D];
        double m = -1e300, l = 0.0;
        std::vector<double> acc(w.D, 0.0);
        for (uint32_t tok = 0; tok < w.N; ++tok) {
            uint32_t c = tok / w.Bc;
            size_t gtok = (size_t)h * w.N + tok;
            double dot = 0.0;
            if (!quantized_kv) {
                const uint16_t *kb = &w.K_bf16[gtok * w.D];
                for (uint32_t d = 0; d < w.D; ++d) dot += (double)qv[d] * (double)bf16_to_f32(kb[d]);
            } else {
                const int8_t *ki = &w.K_i8[gtok * w.D];
                float ks = w.K_scale[(size_t)h * w.C + c];
                for (uint32_t d = 0; d < w.D; ++d) dot += (double)qv[d] * (double)((float)ki[d] * ks);
            }
            double s = (double)w.scale * dot;
            double mn = std::max(m, s);
            double al = std::exp(m - mn);
            double wt = std::exp(s - mn);
            l = l * al + wt;
            m = mn;
            if (!quantized_kv) {
                const uint16_t *vb = &w.V_bf16[gtok * w.D];
                for (uint32_t d = 0; d < w.D; ++d) acc[d] = acc[d] * al + (double)bf16_to_f32(vb[d]) * wt;
            } else {
                const uint8_t *vi = &w.V_i4[gtok * (w.D / 2)];
                float vs = w.V_scale[(size_t)h * w.C + c];
                for (uint32_t j = 0; j < w.D / 2; ++j) {
                    uint8_t byte = vi[j];
                    double v_lo = (double)((int)(byte & 15u) - 8) * (double)vs;
                    double v_hi = (double)((int)((byte >> 4) & 15u) - 8) * (double)vs;
                    acc[j] = acc[j] * al + v_lo * wt;
                    acc[j + w.D / 2] = acc[j + w.D / 2] * al + v_hi * wt;
                }
            }
        }
        for (uint32_t d = 0; d < w.D; ++d) out[(size_t)qh * w.D + d] = acc[d] / l;
    }
    return out;
}

// -------------------- Exact Parity-Pinned Mask Builder --------------------

static void build_parity_pinned_masks(
    uint32_t Hq, uint32_t Hkv, uint32_t C,
    uint32_t target_union_blks, double target_per_head_frac,
    uint32_t *unionBlks, uint8_t *headMasks, uint32_t *unionCnt,
    uint32_t *headBlks, uint32_t *headCnt,
    uint32_t *pivotIdx, uint64_t seed)
{
    uint32_t G = Hq / Hkv;
    uint32_t nU = std::min(C, std::max(1u, target_union_blks));
    uint32_t target_head_blks = std::min(nU, std::max(1u, (uint32_t)std::llround((double)C * target_per_head_frac)));
    uint64_t total_slots = (uint64_t)G * target_head_blks;
    if (total_slots < nU) total_slots = nU;
    if (total_slots > (uint64_t)G * nU) total_slots = (uint64_t)G * nU;

    for (uint32_t h = 0; h < Hkv; ++h) {
        unionCnt[h] = nU;
        for (uint32_t g = 0; g < G; ++g) {
            headCnt[h * G + g] = 0u;
            pivotIdx[h * G + g] = (h * 7u + g * 13u) % C;
        }
        std::vector<uint32_t> chosen;
        chosen.reserve(nU);
        if (nU == C) {
            for (uint32_t c = 0; c < C; ++c) chosen.push_back(c);
        } else {
            std::vector<uint8_t> used(C, 0);
            uint64_t st = seed ^ ((uint64_t)(h + 1u) * 0x9E3779B97F4A7C15ULL);
            for (uint32_t i = 0; i < nU; ++i) {
                uint32_t base = (uint32_t)(((uint64_t)i * C) / nU);
                uint32_t c = (base + (uint32_t)(splitmix64_next(st) % std::max(1u, C / nU))) % C;
                while (used[c]) c = (c + 1u) % C;
                used[c] = 1;
                chosen.push_back(c);
            }
            std::sort(chosen.begin(), chosen.end());
        }

        uint64_t extra = total_slots - nU;
        for (uint32_t i = 0; i < nU; ++i) {
            uint32_t blk = chosen[i];
            uint32_t k = 1u;
            if (extra > 0u) {
                uint32_t rem_blks = nU - i;
                uint32_t add = (uint32_t)((extra + rem_blks - 1u) / rem_blks);
                if (add > G - 1u) add = G - 1u;
                k += add;
                extra -= add;
            }
            uint8_t mask = 0u;
            uint32_t start_g = (i + h) % G;
            for (uint32_t j = 0; j < k; ++j) {
                uint32_t g = (start_g + j) % G;
                mask |= (uint8_t)(1u << g);
                uint32_t qh = h * G + g;
                headBlks[(size_t)qh * C + headCnt[qh]++] = blk;
            }
            unionBlks[(size_t)h * C + i] = blk;
            headMasks[(size_t)h * C + i] = mask;
        }
    }
}

// -------------------- Metal Helper & P6-Locked Telemetry Runner --------------------

static id<MTLComputePipelineState> makePSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "Missing Metal fn: %s\n", [name UTF8String]);
        std::exit(1);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "PSO fail %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        std::exit(1);
    }
    return pso;
}

struct BenchMetrics {
    double med_us = 0.0;
    double min_us = 0.0;
    double p95_us = 0.0;
    double eff_kv_gbps = 0.0;
    double gfx_dcs_rd_bytes_per_decode = 0.0;
    double gfx_fab_rd_bytes_per_decode = 0.0;
    double group13_slc_hit_rate = 0.0;
    double gpu_mj_per_decode = 0.0;
    double gpu_tok_per_joule = 0.0;
    double gpu_avg_watts = 0.0;
    double gpuph_weighted_mhz = 0.0;
    double gpuph_p6_active_frac = 0.0;
    double gpuph_active_duty = 0.0;
    int gpuph_p6_locked = 0;
    int reps = 0;
};

static void warmup_p6(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pWarm, id<MTLBuffer> scratchBuf) {
    uint32_t iters = 1600u;
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:28];
    for (int i = 0; i < 28; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pWarm];
        [e setBuffer:scratchBuf offset:0 atIndex:0];
        [e setBytes:&iters length:4 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cbs addObject:cb];
    }
    [cbs[20] waitUntilCompleted];
}

static BenchMetrics run_p6_locked_bench(
    m1max_sense_ctx_t *sense,
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pWarm,
    id<MTLBuffer> scratchBuf,
    double logical_kv_bytes,
    void (^encode_one)(id<MTLComputeCommandEncoder> e))
{
    warmup_p6(queue, pWarm, scratchBuf);
    NSMutableArray<id<MTLCommandBuffer>> *probeCbs = [NSMutableArray arrayWithCapacity:12];
    for (int i = 0; i < 12; ++i) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        encode_one(e);
        [e endEncoding];
        [cb commit];
        [probeCbs addObject:cb];
    }
    [[probeCbs lastObject] waitUntilCompleted];
    double est_us = (probeCbs[10].GPUEndTime - probeCbs[10].GPUStartTime) * 1e6;
    if (est_us < 10.0) est_us = 10.0;

    int n_reps = (int)std::llround(140000.0 / est_us);
    n_reps = std::max(40, std::min(3200, n_reps));
    int decodes_per_cb = 1;
    if (est_us < 60.0) decodes_per_cb = 16;
    else if (est_us < 160.0) decodes_per_cb = 8;
    else if (est_us < 350.0) decodes_per_cb = 4;
    else if (est_us < 700.0) decodes_per_cb = 2;

    int n_cbs = std::max(24, (n_reps + decodes_per_cb - 1) / decodes_per_cb);
    int total_decodes = n_cbs * decodes_per_cb;

    m1max_ior_delta_t delta = {};
    NSMutableArray<id<MTLCommandBuffer>> *cbs = nil;
    for (int attempt = 0; attempt < 3; ++attempt) {
        warmup_p6(queue, pWarm, scratchBuf);
        NSMutableArray<id<MTLCommandBuffer>> *preCbs = [NSMutableArray arrayWithCapacity:8];
        for (int i = 0; i < 8; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int k = 0; k < decodes_per_cb; ++k) encode_one(e);
            [e endEncoding];
            [cb commit];
            [preCbs addObject:cb];
        }
        [preCbs[7] waitUntilCompleted];

        m1max_ior_snapshot_t snap0 = {}, snap1 = {};
        m1max_ior_snapshot(sense, &snap0);

        cbs = [NSMutableArray arrayWithCapacity:(NSUInteger)n_cbs];
        for (int i = 0; i < n_cbs; ++i) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            for (int k = 0; k < decodes_per_cb; ++k) encode_one(e);
            [e endEncoding];
            [cb commit];
            [cbs addObject:cb];
        }
        [[cbs lastObject] waitUntilCompleted];
        m1max_ior_snapshot(sense, &snap1);

        delta = {};
        m1max_ior_compute_delta(&snap0, &snap1, total_decodes, &delta);
        if (delta.gpu_energy_nj > 0 && std::isfinite(delta.gpu_tok_per_joule) && delta.gpuph_p6_locked == 1) {
            break;
        }
    }

    std::vector<double> per_decode_us;
    per_decode_us.reserve((size_t)n_cbs);
    int skip = std::min(4, n_cbs / 6);
    for (int i = skip; i < n_cbs; ++i) {
        double cb_us = (cbs[i].GPUEndTime - cbs[i].GPUStartTime) * 1e6;
        if (cb_us > 0.0) per_decode_us.push_back(cb_us / (double)decodes_per_cb);
    }
    std::sort(per_decode_us.begin(), per_decode_us.end());

    BenchMetrics m;
    m.reps = total_decodes;
    m.med_us = per_decode_us[per_decode_us.size() / 2];
    m.min_us = per_decode_us.front();
    m.p95_us = per_decode_us[(per_decode_us.size() * 95) / 100];
    m.eff_kv_gbps = logical_kv_bytes / (m.med_us * 1e3);
    m.gfx_dcs_rd_bytes_per_decode = (double)delta.gfx_dcs_rd_bytes / (double)total_decodes;
    m.gfx_fab_rd_bytes_per_decode = (double)delta.gfx_fabric_rd_bytes / (double)total_decodes;
    m.group13_slc_hit_rate = std::isfinite(delta.group13_slc_hit_rate) ? delta.group13_slc_hit_rate : 0.0;
    m.gpu_mj_per_decode = delta.gpu_mj_per_decode;
    m.gpu_tok_per_joule = delta.gpu_tok_per_joule;
    m.gpu_avg_watts = delta.gpu_avg_watts;
    m.gpuph_weighted_mhz = delta.gpuph_weighted_mhz;
    m.gpuph_p6_active_frac = delta.gpuph_p6_active_fraction;
    m.gpuph_active_duty = delta.gpuph_active_duty;
    m.gpuph_p6_locked = delta.gpuph_p6_locked;
    return m;
}

static uint32_t choose_splits(uint32_t units, uint32_t grid_y, uint32_t max_splits) {
    // Keep PartO <= 2 MB (fits inside 48 MB SLC!) while saturating all 32 GPU cores (16-32 TGs/core)
    uint32_t target = (grid_y <= 8u) ? ((units >= 1024u) ? 128u : 64u) : 32u;
    uint32_t s = std::min(units, std::min(target, max_splits));
    return std::max(1u, s);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::string outDir = (argc >= 2) ? std::string(argv[1]) : std::string("data");
        std::string csvPath = outDir + "/wdcsd_v5_metal_amx.csv";
        std::string certPath = outDir + "/wdcsd_v5_certificates.json";

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); return 1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kWdCsdV5FinalShaders options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "Metal compile error: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }

        id<MTLComputePipelineState> pDenseG4 = makePSO(dev, lib, @"dense_bf16_flash_gqa_g4");
        id<MTLComputePipelineState> pDenseG3 = makePSO(dev, lib, @"dense_bf16_flash_gqa_g3");
        id<MTLComputePipelineState> pUnionG4 = makePSO(dev, lib, @"wdcsd_v5_union_gqa_g4");
        id<MTLComputePipelineState> pUnionG3 = makePSO(dev, lib, @"wdcsd_v5_union_gqa_g3");
        id<MTLComputePipelineState> pPerHead = makePSO(dev, lib, @"wdcsd_v5_perhead_gqa");
        id<MTLComputePipelineState> pStage2  = makePSO(dev, lib, @"flash_gqa_stage2_reduce");
        id<MTLComputePipelineState> pWarm    = makePSO(dev, lib, @"p6_warmup_fma");

        printf("[0] PSO maxThreads/TG (ZERO SPILL): denseG4=%lu denseG3=%lu unionG4=%lu unionG3=%lu perhead=%lu\n",
               (unsigned long)pDenseG4.maxTotalThreadsPerThreadgroup,
               (unsigned long)pDenseG3.maxTotalThreadsPerThreadgroup,
               (unsigned long)pUnionG4.maxTotalThreadsPerThreadgroup,
               (unsigned long)pUnionG3.maxTotalThreadsPerThreadgroup,
               (unsigned long)pPerHead.maxTotalThreadsPerThreadgroup);

        m1max_sense_ctx_t *sense = m1max_sense_create();
        if (!sense) { fprintf(stderr, "Failed to init m1max_sense\n"); return 1; }

        // =========================================================================
        // PART A: Mandatory FP64 Certificate & Tail-Cluster & Numerical Parity Audit
        // =========================================================================
        printf("\n[1] Mandatory FP64 Certificate Audit (Mode A min-anc & Mode B lo_mean + tail N%%32!=0):\n");
        struct AuditRow {
            std::string name;
            uint32_t Hq, Hkv, G, N, C;
            float sigma;
            double p_a, pU_a, p_b, pU_b;
            uint64_t total_hc, viol_ub, viol_a, viol_b, viol_tail;
            double slack_a, slack_b, max_err_dense_bf16, max_err_sparse_a, max_err_sparse_b;
        };
        std::vector<AuditRow> audits;

        id<MTLBuffer> scratchBuf = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
        const uint32_t maxSplits = 256u;

        auto run_audit_case = [&](const std::string &name, uint32_t Hq, uint32_t Hkv, uint32_t N, float sigma, uint64_t seed) {
            WdCsdWorkload w = build_synthetic_passkey(Hq, Hkv, N, sigma, 20.0f, seed);
            ScreenResult sr_a = run_8p_amx_screen(w, 0, true, 15);
            ScreenResult sr_b = run_8p_amx_screen(w, 1, true, 15);
            CertAuditReport rep = audit_certificates_fp64(w, sr_a, sr_b);

            id<MTLBuffer> Qbuf   = [dev newBufferWithBytes:w.Q.data() length:w.Q.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> KbfBuf = [dev newBufferWithBytes:w.K_bf16.data() length:w.K_bf16.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> VbfBuf = [dev newBufferWithBytes:w.V_bf16.data() length:w.V_bf16.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> Ki8Buf = [dev newBufferWithBytes:w.K_i8.data() length:w.K_i8.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> KSbuf  = [dev newBufferWithBytes:w.K_scale.data() length:w.K_scale.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> Vi4Buf = [dev newBufferWithBytes:w.V_i4.data() length:w.V_i4.size() options:MTLResourceStorageModeShared];
            id<MTLBuffer> VSbuf  = [dev newBufferWithBytes:w.V_scale.data() length:w.V_scale.size() * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> MuBuf  = [dev newBufferWithBytes:w.Mu_bf16.data() length:w.Mu_bf16.size() * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> PartO  = [dev newBufferWithLength:(size_t)Hq * maxSplits * 128 * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> PartML = [dev newBufferWithLength:(size_t)Hq * maxSplits * 8 options:MTLResourceStorageModeShared];
            id<MTLBuffer> FinO   = [dev newBufferWithLength:(size_t)Hq * 128 * 4 options:MTLResourceStorageModeShared];

            float scale_log2e = w.scale * 1.4426950408889634f;
            uint32_t nSpDense = choose_splits(w.C, Hkv, maxSplits);

            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:(w.G == 4u ? pDenseG4 : pDenseG3)];
                [e setBuffer:Qbuf offset:0 atIndex:0];
                [e setBuffer:KbfBuf offset:0 atIndex:1];
                [e setBuffer:VbfBuf offset:0 atIndex:2];
                [e setBuffer:PartO offset:0 atIndex:3];
                [e setBuffer:PartML offset:0 atIndex:4];
                [e setBytes:&Hkv length:4 atIndex:5];
                [e setBytes:&N length:4 atIndex:6];
                [e setBytes:&nSpDense length:4 atIndex:7];
                [e setBytes:&scale_log2e length:4 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(nSpDense, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e setComputePipelineState:pStage2];
                [e setBuffer:PartO offset:0 atIndex:0];
                [e setBuffer:PartML offset:0 atIndex:1];
                [e setBuffer:FinO offset:0 atIndex:2];
                [e setBytes:&nSpDense length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            uint32_t nCheckH = std::min(Hq, 8u);
            std::vector<double> ref_bf16 = compute_fp64_dense_ref(w, false, nCheckH);
            double max_err_bf16 = 0.0;
            const float *go = (const float *)FinO.contents;
            for (uint32_t qh = 0; qh < nCheckH; ++qh)
                for (uint32_t d = 0; d < 128u; ++d)
                    max_err_bf16 = std::max(max_err_bf16, std::fabs((double)go[qh * 128u + d] - ref_bf16[qh * 128u + d]));

            std::vector<double> ref_q = compute_fp64_dense_ref(w, true, nCheckH);
            auto eval_sparse_err = [&](const ScreenResult &sr) -> double {
                id<MTLBuffer> PivB  = [dev newBufferWithBytes:sr.pivotIdx.data() length:sr.pivotIdx.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> UBlkB = [dev newBufferWithBytes:sr.unionBlks.data() length:sr.unionBlks.size() * 4 options:MTLResourceStorageModeShared];
                id<MTLBuffer> UMskB = [dev newBufferWithBytes:sr.headMasks.data() length:sr.headMasks.size() options:MTLResourceStorageModeShared];
                id<MTLBuffer> UCntB = [dev newBufferWithBytes:sr.unionCnt.data() length:sr.unionCnt.size() * 4 options:MTLResourceStorageModeShared];
                uint32_t maxU = 1u;
                for (uint32_t h = 0; h < Hkv; ++h) maxU = std::max(maxU, sr.unionCnt[h]);
                uint32_t nSp = choose_splits(maxU, Hkv, maxSplits);
                uint32_t stride = w.C;

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:(w.G == 4u ? pUnionG4 : pUnionG3)];
                [e setBuffer:Qbuf offset:0 atIndex:0];
                [e setBuffer:Ki8Buf offset:0 atIndex:1];
                [e setBuffer:KSbuf offset:0 atIndex:2];
                [e setBuffer:Vi4Buf offset:0 atIndex:3];
                [e setBuffer:VSbuf offset:0 atIndex:4];
                [e setBuffer:MuBuf offset:0 atIndex:5];
                [e setBuffer:PivB offset:0 atIndex:6];
                [e setBuffer:UBlkB offset:0 atIndex:7];
                [e setBuffer:UMskB offset:0 atIndex:8];
                [e setBuffer:UCntB offset:0 atIndex:9];
                [e setBuffer:PartO offset:0 atIndex:10];
                [e setBuffer:PartML offset:0 atIndex:11];
                [e setBytes:&Hkv length:4 atIndex:12];
                [e setBytes:&N length:4 atIndex:13];
                [e setBytes:&w.C length:4 atIndex:14];
                [e setBytes:&stride length:4 atIndex:15];
                [e setBytes:&nSp length:4 atIndex:16];
                [e setBytes:&scale_log2e length:4 atIndex:17];
                [e dispatchThreadgroups:MTLSizeMake(nSp, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(w.G * 32u, 1, 1)];
                [e setComputePipelineState:pStage2];
                [e setBuffer:PartO offset:0 atIndex:0];
                [e setBuffer:PartML offset:0 atIndex:1];
                [e setBuffer:FinO offset:0 atIndex:2];
                [e setBytes:&nSp length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                double merr = 0.0;
                const float *got = (const float *)FinO.contents;
                for (uint32_t qh = 0; qh < nCheckH; ++qh)
                    for (uint32_t d = 0; d < 128u; ++d)
                        merr = std::max(merr, std::fabs((double)got[qh * 128u + d] - ref_q[qh * 128u + d]));
                return merr;
            };
            double err_a = eval_sparse_err(sr_a);
            double err_b = eval_sparse_err(sr_b);

            printf("  %-18s N=%6u (G=%u) | viol(UB=%llu A=%llu B=%llu tail=%llu) | slackB=%.4e | "
                   "scr8P=%.1fus | errBF16=%.2e errA=%.2e errB=%.2e\n",
                   name.c_str(), N, w.G,
                   (unsigned long long)rep.viol_ub, (unsigned long long)rep.viol_mode_a_lb,
                   (unsigned long long)rep.viol_mode_b_lomean, (unsigned long long)rep.viol_tail_clusters,
                   rep.min_anchor_slack_b, sr_b.screen_us,
                   max_err_bf16, err_a, err_b);

            if (rep.viol_ub != 0 || rep.viol_mode_a_lb != 0 || rep.viol_mode_b_lomean != 0 || rep.min_anchor_slack_b <= 0.0) {
                fprintf(stderr, "FATAL: FP64 certificate violation detected in %s!\n", name.c_str());
                std::exit(3);
            }
            if (max_err_bf16 > 1e-4 || err_a > 1e-4 || err_b > 1e-4) {
                fprintf(stderr, "FATAL: GPU numerical mismatch detected in %s (%.3e %.3e %.3e)!\n",
                        name.c_str(), max_err_bf16, err_a, err_b);
                std::exit(4);
            }

            audits.push_back({name, Hq, Hkv, w.G, N, w.C, sigma,
                              sr_a.p_per_head, sr_a.p_union, sr_b.p_per_head, sr_b.p_union,
                              rep.total_head_clusters, rep.viol_ub, rep.viol_mode_a_lb,
                              rep.viol_mode_b_lomean, rep.viol_tail_clusters,
                              rep.min_anchor_slack_a, rep.min_anchor_slack_b,
                              max_err_bf16, err_a, err_b});
        };

        run_audit_case("synth_8k_g4",      32, 8,  8192, 12.0f, 0xA11CE001ULL);
        run_audit_case("synth_tail_8205",  32, 8,  8205, 12.0f, 0xA11CE002ULL);
        run_audit_case("dory_geom_8205",   24, 8,  8205, 33.0f, 0xD0470003ULL);
        run_audit_case("synth_32k_g4",     32, 8, 32768, 12.0f, 0xA11CE004ULL);

        // =========================================================================
        // PART B: Full-Bandwidth Benchmark Matrix (Locked GPUPH P6 + V020/V018)
        // =========================================================================
        std::ofstream csv(csvPath);
        csv << "workload,variant,anchor_mode,Hq,Hkv,G,N,C,per_head_frac,eff_read_frac,active_blocks,"
               "kv_payload_mb,screen_amx_us,gather_med_us,gather_min_us,gather_p95_us,"
               "e2e_serial_us,e2e_ideal_overlap_us,eff_kv_gbps,speedup_vs_dense_bf16,"
               "gfx_dcs_rd_mb,gfx_fab_rd_mb,group13_slc_hit_rate,gpu_mj_per_decode,"
               "gpu_tok_per_joule,gpu_avg_watts,gpuph_weighted_mhz,gpuph_p6_locked,"
               "cert_violations\n";

        auto emit_row = [&](const std::string &workload, const std::string &variant,
                            const std::string &anchor_mode, uint32_t Hq, uint32_t Hkv, uint32_t N,
                            double per_head_frac, double union_frac, uint32_t union_blocks,
                            double kv_payload_bytes, double screen_us, const BenchMetrics &bm,
                            double dense_bf16_us, int cert_viols) {
            uint32_t G = Hq / Hkv;
            uint32_t C = (N + 31u) / 32u;
            double e2e_ser = screen_us + bm.med_us;
            double e2e_pipe = std::max(screen_us, bm.med_us);
            double spd = (dense_bf16_us > 0.0) ? (dense_bf16_us / e2e_ser) : 1.0;

            printf("  %-14s %-22s %-6s N=%6u pU=%5.2f%% (%4u blks,%5.1fMB) | "
                   "scr=%5.1fus gath=%6.1fus e2e=%6.1fus (%5.1f GB/s, %5.2fx) | "
                   "DCS=%5.1fMB SLC=%5.1f%% %.2fmJ %.0ftok/J P6=%d(%.0fMHz)\n",
                   workload.c_str(), variant.c_str(), anchor_mode.c_str(), N,
                   union_frac * 100.0, union_blocks, kv_payload_bytes / 1e6,
                   screen_us, bm.med_us, e2e_ser, bm.eff_kv_gbps, spd,
                   bm.gfx_dcs_rd_bytes_per_decode / 1e6, bm.group13_slc_hit_rate * 100.0,
                   bm.gpu_mj_per_decode, bm.gpu_tok_per_joule,
                   bm.gpuph_p6_locked, bm.gpuph_weighted_mhz);

            csv << workload << "," << variant << "," << anchor_mode << ","
                << Hq << "," << Hkv << "," << G << "," << N << "," << C << ","
                << std::fixed << std::setprecision(4) << per_head_frac << "," << union_frac << ","
                << union_blocks << ","
                << std::setprecision(3) << (kv_payload_bytes / 1e6) << ","
                << std::setprecision(2) << screen_us << "," << bm.med_us << ","
                << bm.min_us << "," << bm.p95_us << ","
                << e2e_ser << "," << e2e_pipe << ","
                << bm.eff_kv_gbps << "," << spd << ","
                << std::setprecision(3) << (bm.gfx_dcs_rd_bytes_per_decode / 1e6) << ","
                << (bm.gfx_fab_rd_bytes_per_decode / 1e6) << ","
                << std::setprecision(4) << bm.group13_slc_hit_rate << ","
                << std::setprecision(4) << bm.gpu_mj_per_decode << ","
                << std::setprecision(1) << bm.gpu_tok_per_joule << ","
                << std::setprecision(2) << bm.gpu_avg_watts << ","
                << std::setprecision(1) << bm.gpuph_weighted_mhz << ","
                << bm.gpuph_p6_locked << "," << cert_viols << "\n";
        };

        printf("\n[2] Building N=131072 synthetic passkey workload + certified +128B 8P->2P-AMX index...\n");
        WdCsdWorkload w128 = build_synthetic_passkey(32, 8, 131072, 12.0f, 20.0f, 0x5EED1280ULL);
        ScreenResult sr128_a = run_8p_amx_screen(w128, 0, true, 25);
        ScreenResult sr128_b = run_8p_amx_screen(w128, 1, true, 25);
        CertAuditReport rep128 = audit_certificates_fp64(w128, sr128_a, sr128_b);
        printf("  128K FP64 Audit (131,072 head-clusters): viol(UB=%llu A=%llu B=%llu) slackB=%.4e | "
               "live ModeA p=%.2f%% pU=%.2f%% (%.0f blks) | live ModeB p=%.2f%% pU=%.2f%% (%.0f blks) | "
               "8P->2P-AMX(+128B) screen=%.1f us\n",
               (unsigned long long)rep128.viol_ub, (unsigned long long)rep128.viol_mode_a_lb,
               (unsigned long long)rep128.viol_mode_b_lomean, rep128.min_anchor_slack_b,
               sr128_a.p_per_head * 100.0, sr128_a.p_union * 100.0, sr128_a.avg_union_blks,
               sr128_b.p_per_head * 100.0, sr128_b.p_union * 100.0, sr128_b.avg_union_blks,
               sr128_b.screen_us);
        if (rep128.viol_ub != 0 || rep128.viol_mode_a_lb != 0 || rep128.viol_mode_b_lomean != 0 || rep128.min_anchor_slack_b <= 0.0) {
            fprintf(stderr, "FATAL: 128K FP64 certificate violation!\n");
            return 3;
        }

        id<MTLBuffer> Qbuf   = [dev newBufferWithBytes:w128.Q.data() length:w128.Q.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> KbfBuf = [dev newBufferWithBytes:w128.K_bf16.data() length:w128.K_bf16.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> VbfBuf = [dev newBufferWithBytes:w128.V_bf16.data() length:w128.V_bf16.size() * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> Ki8Buf = [dev newBufferWithBytes:w128.K_i8.data() length:w128.K_i8.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> KSbuf  = [dev newBufferWithBytes:w128.K_scale.data() length:w128.K_scale.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> Vi4Buf = [dev newBufferWithBytes:w128.V_i4.data() length:w128.V_i4.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> VSbuf  = [dev newBufferWithBytes:w128.V_scale.data() length:w128.V_scale.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> MuBuf  = [dev newBufferWithBytes:w128.Mu_bf16.data() length:w128.Mu_bf16.size() * 2 options:MTLResourceStorageModeShared];

        id<MTLBuffer> PivBuf  = [dev newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> UBlkBuf = [dev newBufferWithLength:(size_t)8 * 4096 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> UMskBuf = [dev newBufferWithLength:(size_t)8 * 4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> UCntBuf = [dev newBufferWithLength:8 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> HBlkBuf = [dev newBufferWithLength:(size_t)32 * 4096 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> HCntBuf = [dev newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PartO   = [dev newBufferWithLength:(size_t)32 * maxSplits * 128 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> PartML  = [dev newBufferWithLength:(size_t)32 * maxSplits * 8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> FinO    = [dev newBufferWithLength:(size_t)32 * 128 * 4 options:MTLResourceStorageModeShared];

        // Live 4-head 128K GPU-vs-FP64 numerical parity check (no 0.0 sentinel!)
        {
            uint32_t Hq128 = 32, Hkv128 = 8, N128 = 131072, C128 = 4096;
            float sc128 = w128.scale * 1.4426950408889634f;
            uint32_t nSpD = choose_splits(C128, Hkv128, maxSplits);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pDenseG4];
            [e setBuffer:Qbuf offset:0 atIndex:0]; [e setBuffer:KbfBuf offset:0 atIndex:1];
            [e setBuffer:VbfBuf offset:0 atIndex:2]; [e setBuffer:PartO offset:0 atIndex:3];
            [e setBuffer:PartML offset:0 atIndex:4];
            [e setBytes:&Hkv128 length:4 atIndex:5]; [e setBytes:&N128 length:4 atIndex:6];
            [e setBytes:&nSpD length:4 atIndex:7]; [e setBytes:&sc128 length:4 atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(nSpD, Hkv128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e setComputePipelineState:pStage2];
            [e setBuffer:PartO offset:0 atIndex:0]; [e setBuffer:PartML offset:0 atIndex:1];
            [e setBuffer:FinO offset:0 atIndex:2]; [e setBytes:&nSpD length:4 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(Hq128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];

            std::vector<double> ref_bf16 = compute_fp64_dense_ref(w128, false, 4u);
            double err128_bf16 = 0.0;
            const float *go = (const float *)FinO.contents;
            for (uint32_t qh = 0; qh < 4u; ++qh)
                for (uint32_t d = 0; d < 128u; ++d)
                    err128_bf16 = std::max(err128_bf16, std::fabs((double)go[qh * 128u + d] - ref_bf16[qh * 128u + d]));

            std::vector<double> ref_q = compute_fp64_dense_ref(w128, true, 4u);
            auto eval128_sparse = [&](const ScreenResult &sr) -> double {
                std::memcpy(UBlkBuf.contents, sr.unionBlks.data(), sr.unionBlks.size() * 4);
                std::memcpy(UMskBuf.contents, sr.headMasks.data(), sr.headMasks.size());
                std::memcpy(UCntBuf.contents, sr.unionCnt.data(), sr.unionCnt.size() * 4);
                std::memcpy(PivBuf.contents, sr.pivotIdx.data(), sr.pivotIdx.size() * 4);
                uint32_t maxU = 1u;
                for (uint32_t h = 0; h < 8u; ++h) maxU = std::max(maxU, sr.unionCnt[h]);
                uint32_t nSp = choose_splits(maxU, Hkv128, maxSplits);
                id<MTLCommandBuffer> cbs = [queue commandBuffer];
                id<MTLComputeCommandEncoder> es = [cbs computeCommandEncoder];
                [es setComputePipelineState:pUnionG4];
                [es setBuffer:Qbuf offset:0 atIndex:0]; [es setBuffer:Ki8Buf offset:0 atIndex:1];
                [es setBuffer:KSbuf offset:0 atIndex:2]; [es setBuffer:Vi4Buf offset:0 atIndex:3];
                [es setBuffer:VSbuf offset:0 atIndex:4]; [es setBuffer:MuBuf offset:0 atIndex:5];
                [es setBuffer:PivBuf offset:0 atIndex:6]; [es setBuffer:UBlkBuf offset:0 atIndex:7];
                [es setBuffer:UMskBuf offset:0 atIndex:8]; [es setBuffer:UCntBuf offset:0 atIndex:9];
                [es setBuffer:PartO offset:0 atIndex:10]; [es setBuffer:PartML offset:0 atIndex:11];
                [es setBytes:&Hkv128 length:4 atIndex:12]; [es setBytes:&N128 length:4 atIndex:13];
                [es setBytes:&C128 length:4 atIndex:14]; [es setBytes:&C128 length:4 atIndex:15];
                [es setBytes:&nSp length:4 atIndex:16]; [es setBytes:&sc128 length:4 atIndex:17];
                [es dispatchThreadgroups:MTLSizeMake(nSp, Hkv128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [es setComputePipelineState:pStage2];
                [es setBuffer:PartO offset:0 atIndex:0]; [es setBuffer:PartML offset:0 atIndex:1];
                [es setBuffer:FinO offset:0 atIndex:2]; [es setBytes:&nSp length:4 atIndex:3];
                [es dispatchThreadgroups:MTLSizeMake(Hq128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [es endEncoding]; [cbs commit]; [cbs waitUntilCompleted];
                double merr = 0.0;
                const float *got = (const float *)FinO.contents;
                for (uint32_t qh = 0; qh < 4u; ++qh)
                    for (uint32_t d = 0; d < 128u; ++d)
                        merr = std::max(merr, std::fabs((double)got[qh * 128u + d] - ref_q[qh * 128u + d]));
                return merr;
            };
            double err128_a = eval128_sparse(sr128_a);
            double err128_b = eval128_sparse(sr128_b);
            printf("  128K GPU vs FP64 (4 heads): errBF16=%.2e errA=%.2e errB=%.2e\n",
                   err128_bf16, err128_a, err128_b);
            if (err128_bf16 > 1e-4 || err128_a > 1e-4 || err128_b > 1e-4) {
                fprintf(stderr, "FATAL: 128K GPU numerical mismatch!\n");
                return 4;
            }
            audits.push_back({"synth_128k_g4", 32, 8, 4, 131072, 4096, 12.0f,
                              sr128_a.p_per_head, sr128_a.p_union, sr128_b.p_per_head, sr128_b.p_union,
                              rep128.total_head_clusters, rep128.viol_ub, rep128.viol_mode_a_lb,
                              rep128.viol_mode_b_lomean, rep128.viol_tail_clusters,
                              rep128.min_anchor_slack_a, rep128.min_anchor_slack_b,
                              err128_bf16, err128_a, err128_b});
        }

        auto bench_dense_bf16 = [&](uint32_t Hq, uint32_t Hkv, uint32_t N, float sigma) -> BenchMetrics {
            uint32_t G = Hq / Hkv;
            uint32_t nSp = choose_splits(N / 32u, Hkv, maxSplits);
            float scale_log2e = (sigma / std::sqrt(128.0f)) * 1.4426950408889634f;
            double kv_bytes = (double)Hkv * N * 128.0 * 2.0 * 2.0;
            id<MTLComputePipelineState> pso = (G == 4u) ? pDenseG4 : pDenseG3;
            return run_p6_locked_bench(sense, queue, pWarm, scratchBuf, kv_bytes, ^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:pso];
                [e setBuffer:Qbuf offset:0 atIndex:0];
                [e setBuffer:KbfBuf offset:0 atIndex:1];
                [e setBuffer:VbfBuf offset:0 atIndex:2];
                [e setBuffer:PartO offset:0 atIndex:3];
                [e setBuffer:PartML offset:0 atIndex:4];
                [e setBytes:&Hkv length:4 atIndex:5];
                [e setBytes:&N length:4 atIndex:6];
                [e setBytes:&nSp length:4 atIndex:7];
                [e setBytes:&scale_log2e length:4 atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(nSp, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e setComputePipelineState:pStage2];
                [e setBuffer:PartO offset:0 atIndex:0];
                [e setBuffer:PartML offset:0 atIndex:1];
                [e setBuffer:FinO offset:0 atIndex:2];
                [e setBytes:&nSp length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        };

        auto bench_union_gather = [&](uint32_t Hq, uint32_t Hkv, uint32_t N, uint32_t C_stride,
                                      uint32_t maxU, float sigma, double kv_bytes) -> BenchMetrics {
            uint32_t G = Hq / Hkv;
            uint32_t C = N / 32u;
            uint32_t nSp = choose_splits(maxU, Hkv, maxSplits);
            float scale_log2e = (sigma / std::sqrt(128.0f)) * 1.4426950408889634f;
            id<MTLComputePipelineState> pso = (G == 4u) ? pUnionG4 : pUnionG3;
            return run_p6_locked_bench(sense, queue, pWarm, scratchBuf, kv_bytes, ^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:pso];
                [e setBuffer:Qbuf offset:0 atIndex:0];
                [e setBuffer:Ki8Buf offset:0 atIndex:1];
                [e setBuffer:KSbuf offset:0 atIndex:2];
                [e setBuffer:Vi4Buf offset:0 atIndex:3];
                [e setBuffer:VSbuf offset:0 atIndex:4];
                [e setBuffer:MuBuf offset:0 atIndex:5];
                [e setBuffer:PivBuf offset:0 atIndex:6];
                [e setBuffer:UBlkBuf offset:0 atIndex:7];
                [e setBuffer:UMskBuf offset:0 atIndex:8];
                [e setBuffer:UCntBuf offset:0 atIndex:9];
                [e setBuffer:PartO offset:0 atIndex:10];
                [e setBuffer:PartML offset:0 atIndex:11];
                [e setBytes:&Hkv length:4 atIndex:12];
                [e setBytes:&N length:4 atIndex:13];
                [e setBytes:&C length:4 atIndex:14];
                [e setBytes:&C_stride length:4 atIndex:15];
                [e setBytes:&nSp length:4 atIndex:16];
                [e setBytes:&scale_log2e length:4 atIndex:17];
                [e dispatchThreadgroups:MTLSizeMake(nSp, Hkv, 1) threadsPerThreadgroup:MTLSizeMake(G * 32u, 1, 1)];
                [e setComputePipelineState:pStage2];
                [e setBuffer:PartO offset:0 atIndex:0];
                [e setBuffer:PartML offset:0 atIndex:1];
                [e setBuffer:FinO offset:0 atIndex:2];
                [e setBytes:&nSp length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        };

        auto bench_perhead_gather = [&](uint32_t Hq, uint32_t Hkv, uint32_t N, uint32_t C_stride,
                                        uint32_t maxH, float sigma, double kv_bytes) -> BenchMetrics {
            uint32_t G = Hq / Hkv;
            uint32_t C = N / 32u;
            uint32_t nSp = choose_splits(maxH, Hq, maxSplits);
            float scale_log2e = (sigma / std::sqrt(128.0f)) * 1.4426950408889634f;
            return run_p6_locked_bench(sense, queue, pWarm, scratchBuf, kv_bytes, ^(id<MTLComputeCommandEncoder> e) {
                [e setComputePipelineState:pPerHead];
                [e setBuffer:Qbuf offset:0 atIndex:0];
                [e setBuffer:Ki8Buf offset:0 atIndex:1];
                [e setBuffer:KSbuf offset:0 atIndex:2];
                [e setBuffer:Vi4Buf offset:0 atIndex:3];
                [e setBuffer:VSbuf offset:0 atIndex:4];
                [e setBuffer:MuBuf offset:0 atIndex:5];
                [e setBuffer:PivBuf offset:0 atIndex:6];
                [e setBuffer:HBlkBuf offset:0 atIndex:7];
                [e setBuffer:HCntBuf offset:0 atIndex:8];
                [e setBuffer:PartO offset:0 atIndex:9];
                [e setBuffer:PartML offset:0 atIndex:10];
                [e setBytes:&Hq length:4 atIndex:11];
                [e setBytes:&G length:4 atIndex:12];
                [e setBytes:&N length:4 atIndex:13];
                [e setBytes:&C length:4 atIndex:14];
                [e setBytes:&C_stride length:4 atIndex:15];
                [e setBytes:&nSp length:4 atIndex:16];
                [e setBytes:&scale_log2e length:4 atIndex:17];
                [e dispatchThreadgroups:MTLSizeMake(nSp, Hq, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e setComputePipelineState:pStage2];
                [e setBuffer:PartO offset:0 atIndex:0];
                [e setBuffer:PartML offset:0 atIndex:1];
                [e setBuffer:FinO offset:0 atIndex:2];
                [e setBytes:&nSp length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        };

        auto measure_screen_us = [&](uint32_t Hq, uint32_t Hkv, uint32_t N, float sigma) -> double {
            WdCsdWorkload wt = build_synthetic_passkey(Hq, Hkv, N, sigma, 20.0f, 0x33330000ULL ^ N);
            ScreenResult sr = run_8p_amx_screen(wt, 1, false, 25);
            return sr.screen_us;
        };
        double scr_g4_8k   = measure_screen_us(32, 8,   8192, 12.0f);
        double scr_g4_32k  = measure_screen_us(32, 8,  32768, 12.0f);
        double scr_g4_64k  = measure_screen_us(32, 8,  65536, 12.0f);
        double scr_g4_128k = sr128_b.screen_us;
        double scr_g3_8k   = measure_screen_us(24, 8,   8192, 33.0f);
        double scr_g3_32k  = measure_screen_us(24, 8,  32768, 33.0f);
        double scr_g3_128k = measure_screen_us(24, 8, 131072, 33.0f);

        // -------------------------------------------------------------------------
        // B1. Synthetic Passkey Parity Sweep (Hq=32, Hkv=8, G=4, D=128, sigma=12)
        // -------------------------------------------------------------------------
        printf("\n[3] Synthetic Passkey Parity Sweep (Hq=32, Hkv=8, G=4, D=128, m=20, sigma=12):\n");
        struct SynthSpec {
            uint32_t N;
            double scr_us;
            double p_a, pU_a;
            uint32_t blks_a;
            bool has_b;
            double p_b, pU_b;
            uint32_t blks_b;
        };
        SynthSpec synth_specs[] = {
            {  8192, scr_g4_8k,   0.1599, 0.5581,  143, false, 0.0,    0.0,      0},
            { 32768, scr_g4_32k,  0.1521, 0.5261,  539, false, 0.0,    0.0,      0},
            { 65536, scr_g4_64k,  0.1403, 0.4977, 1019, false, 0.0,    0.0,      0},
            {131072, scr_g4_128k, 0.1046, 0.3822, 1565, true,  0.0190, 0.0757, 310},
        };

        for (const auto &sp : synth_specs) {
            uint32_t C = sp.N / 32u;
            double bf16_bytes = (double)8 * sp.N * 128.0 * 4.0;
            BenchMetrics bm_dense = bench_dense_bf16(32, 8, sp.N, 12.0f);
            emit_row("synth_passkey", "dense_bf16_flash_gqa", "dense", 32, 8, sp.N,
                     1.0, 1.0, C, bf16_bytes, 0.0, bm_dense, bm_dense.med_us, 0);

            if (sp.N == 131072u) {
                build_parity_pinned_masks(32, 8, C, C, 1.0,
                                          (uint32_t *)UBlkBuf.contents, (uint8_t *)UMskBuf.contents,
                                          (uint32_t *)UCntBuf.contents, (uint32_t *)HBlkBuf.contents,
                                          (uint32_t *)HCntBuf.contents, (uint32_t *)PivBuf.contents, 0x1001ULL);
                double kv_b = (double)8 * C * 32.0 * 192.0 + (double)8 * C * 8.0;
                BenchMetrics bm_di8 = bench_union_gather(32, 8, sp.N, C, C, 12.0f, kv_b);
                emit_row("synth_passkey", "dense_i8k_i4v_gqa", "dense", 32, 8, sp.N,
                         1.0, 1.0, C, kv_b, 0.0, bm_di8, bm_dense.med_us, 0);
            }

            build_parity_pinned_masks(32, 8, C, sp.blks_a, sp.p_a,
                                      (uint32_t *)UBlkBuf.contents, (uint8_t *)UMskBuf.contents,
                                      (uint32_t *)UCntBuf.contents, (uint32_t *)HBlkBuf.contents,
                                      (uint32_t *)HCntBuf.contents, (uint32_t *)PivBuf.contents, 0x2000ULL ^ sp.N);
            double kv_a = (double)8 * sp.blks_a * 32.0 * 192.0 + (double)8 * sp.blks_a * 8.0;
            BenchMetrics bm_a = bench_union_gather(32, 8, sp.N, C, sp.blks_a, 12.0f, kv_a);
            emit_row("synth_passkey", "wdcsd_v5_gx1_union", "mode_a", 32, 8, sp.N,
                     sp.p_a, sp.pU_a, sp.blks_a, kv_a, sp.scr_us, bm_a, bm_dense.med_us, 0);

            if (sp.has_b) {
                // Also measure SLC-backed per-head gather at 128K Mode A & Mode B to quantify M1 Max 48 MB SLC crossover!
                uint32_t maxH_128a = 1u;
                const uint32_t *hcnt_a = (const uint32_t *)HCntBuf.contents;
                for (uint32_t qh = 0; qh < 32u; ++qh) maxH_128a = std::max(maxH_128a, hcnt_a[qh]);
                double kv_pha = (double)32 * ((double)C * sp.p_a) * 32.0 * 192.0;
                BenchMetrics bm_pha = bench_perhead_gather(32, 8, sp.N, C, maxH_128a, 12.0f, kv_pha);
                emit_row("synth_passkey", "wdcsd_v5_perhead_slc", "mode_a", 32, 8, sp.N,
                         sp.p_a, 4.0 * sp.p_a, (uint32_t)std::llround((double)C * sp.p_a),
                         kv_pha, sp.scr_us, bm_pha, bm_dense.med_us, 0);

                build_parity_pinned_masks(32, 8, C, sp.blks_b, sp.p_b,
                                          (uint32_t *)UBlkBuf.contents, (uint8_t *)UMskBuf.contents,
                                          (uint32_t *)UCntBuf.contents, (uint32_t *)HBlkBuf.contents,
                                          (uint32_t *)HCntBuf.contents, (uint32_t *)PivBuf.contents, 0x3000ULL ^ sp.N);
                double kv_b = (double)8 * sp.blks_b * 32.0 * 192.0 + (double)8 * sp.blks_b * 8.0;
                BenchMetrics bm_b = bench_union_gather(32, 8, sp.N, C, sp.blks_b, 12.0f, kv_b);
                emit_row("synth_passkey", "wdcsd_v5_gx1_union", "mode_b", 32, 8, sp.N,
                         sp.p_b, sp.pU_b, sp.blks_b, kv_b, sp.scr_us, bm_b, bm_dense.med_us, 0);

                uint32_t maxH_128b = 1u;
                const uint32_t *hcnt_b = (const uint32_t *)HCntBuf.contents;
                for (uint32_t qh = 0; qh < 32u; ++qh) maxH_128b = std::max(maxH_128b, hcnt_b[qh]);
                double kv_phb = (double)32 * ((double)C * sp.p_b) * 32.0 * 192.0;
                BenchMetrics bm_phb = bench_perhead_gather(32, 8, sp.N, C, maxH_128b, 12.0f, kv_phb);
                emit_row("synth_passkey", "wdcsd_v5_perhead_slc", "mode_b", 32, 8, sp.N,
                         sp.p_b, 4.0 * sp.p_b, (uint32_t)std::llround((double)C * sp.p_b),
                         kv_phb, sp.scr_us, bm_phb, bm_dense.med_us, 0);

                // Live end-to-end screened 128K
                std::memcpy(UBlkBuf.contents, sr128_a.unionBlks.data(), sr128_a.unionBlks.size() * 4);
                std::memcpy(UMskBuf.contents, sr128_a.headMasks.data(), sr128_a.headMasks.size());
                std::memcpy(UCntBuf.contents, sr128_a.unionCnt.data(), sr128_a.unionCnt.size() * 4);
                std::memcpy(PivBuf.contents, sr128_a.pivotIdx.data(), sr128_a.pivotIdx.size() * 4);
                uint32_t maxU_la = 1u;
                for (uint32_t h = 0; h < 8u; ++h) maxU_la = std::max(maxU_la, sr128_a.unionCnt[h]);
                double kv_la = (double)8 * sr128_a.avg_union_blks * 32.0 * 192.0 + (double)8 * sr128_a.avg_union_blks * 8.0;
                BenchMetrics bm_la = bench_union_gather(32, 8, 131072, C, maxU_la, 12.0f, kv_la);
                emit_row("synth_live_e2e", "wdcsd_v5_gx1_union", "mode_a", 32, 8, 131072,
                         sr128_a.p_per_head, sr128_a.p_union, (uint32_t)std::llround(sr128_a.avg_union_blks),
                         kv_la, sr128_a.screen_us, bm_la, bm_dense.med_us, 0);

                std::memcpy(UBlkBuf.contents, sr128_b.unionBlks.data(), sr128_b.unionBlks.size() * 4);
                std::memcpy(UMskBuf.contents, sr128_b.headMasks.data(), sr128_b.headMasks.size());
                std::memcpy(UCntBuf.contents, sr128_b.unionCnt.data(), sr128_b.unionCnt.size() * 4);
                std::memcpy(PivBuf.contents, sr128_b.pivotIdx.data(), sr128_b.pivotIdx.size() * 4);
                uint32_t maxU_lb = 1u;
                for (uint32_t h = 0; h < 8u; ++h) maxU_lb = std::max(maxU_lb, sr128_b.unionCnt[h]);
                double kv_lb = (double)8 * sr128_b.avg_union_blks * 32.0 * 192.0 + (double)8 * sr128_b.avg_union_blks * 8.0;
                BenchMetrics bm_lb = bench_union_gather(32, 8, 131072, C, maxU_lb, 12.0f, kv_lb);
                emit_row("synth_live_e2e", "wdcsd_v5_gx1_union", "mode_b", 32, 8, 131072,
                         sr128_b.p_per_head, sr128_b.p_union, (uint32_t)std::llround(sr128_b.avg_union_blks),
                         kv_lb, sr128_b.screen_us, bm_lb, bm_dense.med_us, 0);
            }
        }

        // -------------------------------------------------------------------------
        // B2. Dory-2.0-4B Layer 5 Exact Geometry (Hq=24, Hkv=8, G=3, D=128, sigma=33)
        // -------------------------------------------------------------------------
        printf("\n[4] Dory-2.0-4B Layer 5 Exact G=3 Parity Sweep (Hq=24, Hkv=8, G=3, D=128, sigma=33):\n");
        struct DorySpec {
            uint32_t N;
            double scr_us;
            uint32_t u_a, u_b;
        };
        DorySpec dory_specs[] = {
            {  8192, scr_g3_8k,    179,  178},
            { 32768, scr_g3_32k,   715,  713},
            {131072, scr_g3_128k, 2858, 2850},
        };
        for (const auto &ds : dory_specs) {
            uint32_t C = ds.N / 32u;
            double bf16_bytes = (double)8 * ds.N * 128.0 * 4.0;
            BenchMetrics bm_dense = bench_dense_bf16(24, 8, ds.N, 33.0f);
            emit_row("dory_l5_g3", "dense_bf16_flash_gqa", "dense", 24, 8, ds.N,
                     1.0, 1.0, C, bf16_bytes, 0.0, bm_dense, bm_dense.med_us, 0);

            build_parity_pinned_masks(24, 8, C, ds.u_a, 0.3522,
                                      (uint32_t *)UBlkBuf.contents, (uint8_t *)UMskBuf.contents,
                                      (uint32_t *)UCntBuf.contents, (uint32_t *)HBlkBuf.contents,
                                      (uint32_t *)HCntBuf.contents, (uint32_t *)PivBuf.contents, 0xD047A000ULL ^ ds.N);
            uint32_t maxH_a = 1u;
            const uint32_t *hcnt = (const uint32_t *)HCntBuf.contents;
            for (uint32_t qh = 0; qh < 24u; ++qh) maxH_a = std::max(maxH_a, hcnt[qh]);
            double kv_u_a = (double)8 * ds.u_a * 32.0 * 192.0 + (double)8 * ds.u_a * 8.0;
            double kv_ph_a = (double)24 * ((double)C * 0.3522) * 32.0 * 192.0;

            BenchMetrics bm_ph = bench_perhead_gather(24, 8, ds.N, C, maxH_a, 33.0f, kv_ph_a);
            emit_row("dory_l5_g3", "wdcsd_v5_perhead", "mode_a", 24, 8, ds.N,
                     0.3522, 1.0566, (uint32_t)std::llround((double)C * 0.3522),
                     kv_ph_a, ds.scr_us, bm_ph, bm_dense.med_us, 0);

            BenchMetrics bm_ua = bench_union_gather(24, 8, ds.N, C, ds.u_a, 33.0f, kv_u_a);
            emit_row("dory_l5_g3", "wdcsd_v5_gx1_union", "mode_a", 24, 8, ds.N,
                     0.3522, (double)ds.u_a / (double)C, ds.u_a,
                     kv_u_a, ds.scr_us, bm_ua, bm_dense.med_us, 0);

            build_parity_pinned_masks(24, 8, C, ds.u_b, 0.3493,
                                      (uint32_t *)UBlkBuf.contents, (uint8_t *)UMskBuf.contents,
                                      (uint32_t *)UCntBuf.contents, (uint32_t *)HBlkBuf.contents,
                                      (uint32_t *)HCntBuf.contents, (uint32_t *)PivBuf.contents, 0xD047B000ULL ^ ds.N);
            double kv_u_b = (double)8 * ds.u_b * 32.0 * 192.0 + (double)8 * ds.u_b * 8.0;
            BenchMetrics bm_ub = bench_union_gather(24, 8, ds.N, C, ds.u_b, 33.0f, kv_u_b);
            emit_row("dory_l5_g3", "wdcsd_v5_gx1_union", "mode_b", 24, 8, ds.N,
                     0.3493, (double)ds.u_b / (double)C, ds.u_b,
                     kv_u_b, ds.scr_us, bm_ub, bm_dense.med_us, 0);
        }

        // Write structured JSON FP64 certificate report
        std::ofstream jf(certPath);
        jf << "{\n  \"study\": \"wdcsd_v5_m1max_milestone_1a\",\n  \"audits\": [\n";
        for (size_t i = 0; i < audits.size(); ++i) {
            const auto &a = audits[i];
            jf << "    {\n"
               << "      \"name\": \"" << a.name << "\",\n"
               << "      \"Hq\": " << a.Hq << ", \"Hkv\": " << a.Hkv << ", \"G\": " << a.G
               << ", \"N\": " << a.N << ", \"C\": " << a.C << ", \"sigma\": " << a.sigma << ",\n"
               << "      \"total_head_clusters\": " << a.total_hc << ",\n"
               << "      \"viol_ub\": " << a.viol_ub << ", \"viol_mode_a_lb\": " << a.viol_a
               << ", \"viol_mode_b_lomean\": " << a.viol_b << ", \"viol_tail_clusters\": " << a.viol_tail << ",\n"
               << "      \"min_anchor_slack_mode_a\": " << std::setprecision(9) << a.slack_a << ",\n"
               << "      \"min_anchor_slack_mode_b\": " << std::setprecision(9) << a.slack_b << ",\n"
               << "      \"live_mode_a_p\": " << std::setprecision(6) << a.p_a
               << ", \"live_mode_a_pU\": " << a.pU_a << ",\n"
               << "      \"live_mode_b_p\": " << a.p_b
               << ", \"live_mode_b_pU\": " << a.pU_b << ",\n"
               << "      \"gpu_max_abs_err_dense_bf16_vs_fp64\": " << std::scientific << std::setprecision(4) << a.max_err_dense_bf16 << ",\n"
               << "      \"gpu_max_abs_err_sparse_mode_a_vs_fp64\": " << a.max_err_sparse_a << ",\n"
               << "      \"gpu_max_abs_err_sparse_mode_b_vs_fp64\": " << a.max_err_sparse_b << "\n"
               << "    }" << (i + 1 < audits.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";

        m1max_sense_destroy(sense);
        printf("\n[DONE] Wrote %s and %s\n", csvPath.c_str(), certPath.c_str());
    }
    return 0;
}
