// Warp-register fused CUDA kernels (F3 / F4) for E8 H128 + Conway-Sloane O(1)
// Shell-1 + Bitonic-16 Null-Code-240 codec (Moissanite-Labs/kernels#130).
//
// F3 (Encode):
//   16 threads (one half-warp) = 1 block of 128 floats (8 floats/thread).
//   - Two 128-bit float4 loads per thread -> ZERO shared memory, ZERO __syncthreads()!
//   - Exact 7-stage Sylvester H128 FWHT (3 in-register stages + 4 __shfl_xor_sync stages).
//   - Exact O(1) Conway-Sloane Shell-1 E8 argmax (indices 0..111 Type A, 112..239 Type B
//     via 1-cycle shift `112 + (neg_mask >> 1)` — ZERO 240-LUT table!).
//   - Exact 10-step half-warp bitonic sort + 4-step prefix sum + 4-step argmax for
//     top-k Null-Code-240 (16 uint8 codes in [0..240] + 1 fp16 scale = 18 B/128d!).
//
// F4 (Query-Fused Zero-LUT Attention Score Decode):
//   Pre-transforms query q_hat = H128 @ q ONCE (amortized across all B keys), then
//   scores all B compressed 18-byte keys in one warp-register pass with ZERO inverse
//   H128 and ZERO 240-entry LUT gather.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr float INV_SQRT128 = 0.08838834764831844296f;
static constexpr float INV_SQRT2   = 0.70710678118654752440f;
static constexpr float INV_SQRT8   = 0.35355339059327376220f;

// 28 canonical (lo, hi) pairs for Type A (56 bytes total in constant cache)
__constant__ uint8_t C_PAIR_LO[28] = {
    0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2,
    3, 3, 3, 3,
    4, 4, 4,
    5, 5,
    6
};
__constant__ uint8_t C_PAIR_HI[28] = {
    1, 2, 3, 4, 5, 6, 7,
    2, 3, 4, 5, 6, 7,
    3, 4, 5, 6, 7,
    4, 5, 6, 7,
    5, 6, 7,
    6, 7,
    7
};

__device__ __forceinline__ void bitonic_cmp_exch_desc(
    float& val, int& idx, int lane, int dist, int dir_bit
) {
    unsigned mask = 0xFFFFFFFFu;
    float o_val = __shfl_xor_sync(mask, val, dist, 16);
    int   o_idx = __shfl_xor_sync(mask, idx, dist, 16);
    bool is_hi = (lane & dist) != 0;
    // Want descending when dir_bit == 0 (low lane keeps larger; tie-break: smaller idx)
    bool want_larger = (dir_bit == 0) ? (!is_hi) : is_hi;
    bool o_is_greater = (o_val > val) || (o_val == val && o_idx < idx);
    bool take_other = want_larger ? o_is_greater : (!o_is_greater && !(o_val == val && o_idx == idx));
    if (take_other) {
        val = o_val;
        idx = o_idx;
    }
}

__global__ void e8_h128_conway_sloane_null240_encode_kernel(
    const float* __restrict__ X,         // [B, 128] contiguous FP32
    uint8_t* __restrict__ out_codes,     // [B, 16]  uint8 in [0..240]
    __half* __restrict__ out_scales_f16, // [B]      FP16 wire scale
    float* __restrict__ out_scales_f32,  // [B]      optional FP32 scale (may be nullptr)
    float* __restrict__ out_raw_scores,  // [B, 16]  optional raw CS scores (may be nullptr)
    uint8_t* __restrict__ out_raw_idx,   // [B, 16]  optional raw CS indices (may be nullptr)
    int B
) {
    // 16 threads (half-warp) per 128-dim block; 8 blocks per 128-thread CTA
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int blk = tid >> 4;
    if (blk >= B) return;
    int lane = threadIdx.x & 15;

    // 1. Coalesced 128-bit vectorized loads: 8 floats/thread
    const float4* row4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(blk) * 128);
    float4 f0 = row4[lane * 2];
    float4 f1 = row4[lane * 2 + 1];
    float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};

    // 2. Exact 7-stage Sylvester H128 FWHT (zero shared memory!)
    // Stage 1 (stride 1), Stage 2 (stride 2), Stage 3 (stride 4) in-register:
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        float a = v[k], b = v[k + 1];
        v[k] = a + b; v[k + 1] = a - b;
    }
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        float a0 = v[k], b0 = v[k + 2];
        float a1 = v[k + 1], b1 = v[k + 3];
        v[k] = a0 + b0; v[k + 2] = a0 - b0;
        v[k + 1] = a1 + b1; v[k + 3] = a1 - b1;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = v[k], b = v[k + 4];
        v[k] = a + b; v[k + 4] = a - b;
    }
    // Stage 4..7 (strides 8, 16, 32, 64) via half-warp __shfl_xor_sync:
    unsigned full_mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int delta = 1; delta <= 8; delta <<= 1) {
        bool upper = (lane & delta) != 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float o = __shfl_xor_sync(full_mask, v[k], delta, 16);
            v[k] = upper ? (o - v[k]) : (v[k] + o);
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] *= INV_SQRT128;
    }

    // 3. Exact O(1) Conway-Sloane Shell-1 E8 on thread's 8 floats (zero LUT!)
    float a1 = -1.0f, a2 = -1.0f;
    int i1 = 0, i2 = 1;
    float sum_a = 0.0f;
    float min_a = 1e38f;
    int min_k = 0;
    unsigned neg_mask = 0u;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float x = v[k];
        float ax = fabsf(x);
        sum_a += ax;
        if (x < 0.0f) {
            neg_mask |= (1u << k);
        }
        if (ax < min_a) {
            min_a = ax;
            min_k = k;
        }
        if (ax > a1) {
            a2 = a1; i2 = i1;
            a1 = ax; i1 = k;
        } else if (ax > a2) {
            a2 = ax; i2 = k;
        }
    }

    // Type A (112 roots, canonical indices 0..111)
    int lo = (i1 < i2) ? i1 : i2;
    int hi = (i1 < i2) ? i2 : i1;
    int s_lo = (v[lo] >= 0.0f) ? 1 : 0;
    int s_hi = (v[hi] >= 0.0f) ? 1 : 0;
    int pair_id = (lo * (15 - lo)) / 2 + (hi - lo - 1);
    uint8_t idx_a = static_cast<uint8_t>(pair_id * 4 + s_lo * 2 + s_hi);
    float score_a = (a1 + a2) * INV_SQRT2;

    // Type B (128 roots, canonical indices 112..239 via 1-cycle shift!)
    int odd_neg = __popc(neg_mask) & 1;
    unsigned even_mask = odd_neg ? (neg_mask ^ (1u << min_k)) : neg_mask;
    uint8_t idx_b = static_cast<uint8_t>(112u + (even_mask >> 1));
    float score_b = (sum_a - (odd_neg ? (2.0f * min_a) : 0.0f)) * INV_SQRT8;

    bool choose_a = (score_a >= score_b);
    float my_score = choose_a ? score_a : score_b;
    uint8_t my_idx = choose_a ? idx_a : idx_b;

    if (out_raw_scores != nullptr) {
        out_raw_scores[static_cast<size_t>(blk) * 16 + lane] = my_score;
    }
    if (out_raw_idx != nullptr) {
        out_raw_idx[static_cast<size_t>(blk) * 16 + lane] = my_idx;
    }

    // 4. Exact 16-element half-warp bitonic sort (descending) for Null-Code-240
    float sval = my_score;
    int orig_lane = lane;

    // Size 2
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 1, (lane & 2) != 0);
    // Size 4
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 2, (lane & 4) != 0);
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 1, (lane & 4) != 0);
    // Size 8
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 4, (lane & 8) != 0);
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 2, (lane & 8) != 0);
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 1, (lane & 8) != 0);
    // Size 16 (final merge: all descending, dir_bit = 0)
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 8, 0);
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 4, 0);
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 2, 0);
    bitonic_cmp_exch_desc(sval, orig_lane, lane, 1, 0);

    // 5. Inclusive prefix sum across the 16 sorted scores
    float csum = sval;
    #pragma unroll
    for (int off = 1; off <= 8; off <<= 1) {
        float prev = __shfl_up_sync(full_mask, csum, off, 16);
        if (lane >= off) csum += prev;
    }

    float k_f = static_cast<float>(lane + 1);
    float obj = (csum * csum) / k_f;
    float best_obj = obj;
    int best_k = lane + 1;
    float best_scale = csum / k_f;

    // 6. Half-warp argmax over k in 1..16
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        float o_obj = __shfl_xor_sync(full_mask, best_obj, off, 16);
        int   o_k   = __shfl_xor_sync(full_mask, best_k, off, 16);
        float o_sc  = __shfl_xor_sync(full_mask, best_scale, off, 16);
        if (o_obj > best_obj || (o_obj == best_obj && o_k < best_k)) {
            best_obj = o_obj;
            best_k = o_k;
            best_scale = o_sc;
        }
    }

    // 7. Build 16-bit active-chunk bitmask of the exact top-best_k original chunks
    unsigned active_bit = (lane < best_k) ? (1u << orig_lane) : 0u;
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        active_bit |= __shfl_xor_sync(full_mask, active_bit, off, 16);
    }

    // 8. Coalesced 16-byte + 2-byte output store (18 bytes / 128d)
    uint8_t final_code = ((active_bit >> lane) & 1u) ? my_idx : 240u;
    out_codes[static_cast<size_t>(blk) * 16 + lane] = final_code;
    if (lane == 0) {
        out_scales_f16[blk] = __float2half(best_scale);
        if (out_scales_f32 != nullptr) {
            out_scales_f32[blk] = best_scale;
        }
    }
}

// F4: Query-Fused Zero-LUT Attention Decode
// q_hat [128] is pre-transformed ONCE via H128 @ q.
// Each half-warp (16 threads) holds its 8 floats of q_hat in registers and scores
// KEYS_PER_HW consecutive compressed keys with ZERO 240-LUT gather & ZERO inverse H128!
template <typename ScaleT>
__global__ void e8_h128_query_fused_decode_kernel(
    const float* __restrict__ q_hat,   // [128] pre-transformed query
    const uint8_t* __restrict__ codes, // [B, 16] uint8 in [0..240]
    const ScaleT* __restrict__ scales, // [B] half or float
    float* __restrict__ out_dots,      // [B] exact <q, dequant(key_b)>
    int B
) {
    int hw_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int total_hw = (gridDim.x * blockDim.x) >> 4;
    int lane = threadIdx.x & 15;

    // Load lane's 8 floats of q_hat ONCE into registers!
    const float4* q4 = reinterpret_cast<const float4*>(q_hat);
    float4 qa = q4[lane * 2];
    float4 qb = q4[lane * 2 + 1];
    float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};

    unsigned full_mask = 0xFFFFFFFFu;
    for (int blk = hw_id; blk < B; blk += total_hw) {
        uint8_t code = codes[static_cast<size_t>(blk) * 16 + lane];
        float dot = 0.0f;
        if (code < 112u) {
            uint8_t pair_id = code >> 2;
            int lo = C_PAIR_LO[pair_id];
            int hi = C_PAIR_HI[pair_id];
            float s_lo = (code & 2u) ? 1.0f : -1.0f;
            float s_hi = (code & 1u) ? 1.0f : -1.0f;
            dot = (s_lo * qv[lo] + s_hi * qv[hi]) * INV_SQRT2;
        } else if (code < 240u) {
            unsigned hi7 = static_cast<unsigned>(code - 112u);
            unsigned neg_mask = (hi7 << 1) | (static_cast<unsigned>(__popc(hi7)) & 1u);
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc += ((neg_mask >> k) & 1u) ? (-qv[k]) : qv[k];
            }
            dot = acc * INV_SQRT8;
        }
        // code == 240 => exact null skip (dot = 0.0f)

        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            dot += __shfl_xor_sync(full_mask, dot, off, 16);
        }
        if (lane == 0) {
            float sc;
            if constexpr (sizeof(ScaleT) == 2) {
                sc = __half2float(scales[blk]);
            } else {
                sc = scales[blk];
            }
            out_dots[blk] = dot * sc;
        }
    }
}

extern "C" void launch_e8_h128_encode(
    const float* X,
    uint8_t* out_codes,
    __half* out_scales_f16,
    float* out_scales_f32,
    float* out_raw_scores,
    uint8_t* out_raw_idx,
    int B,
    cudaStream_t stream
) {
    // 128 threads/CTA = 8 blocks/CTA
    int threads = 128;
    int blocks = (B + 7) / 8;
    e8_h128_conway_sloane_null240_encode_kernel<<<blocks, threads, 0, stream>>>(
        X, out_codes, out_scales_f16, out_scales_f32, out_raw_scores, out_raw_idx, B
    );
}

extern "C" void launch_e8_h128_query_decode_f16(
    const float* q_hat,
    const uint8_t* codes,
    const __half* scales,
    float* out_dots,
    int B,
    cudaStream_t stream
) {
    // Grid-stride over half-warps so q_hat stays in registers across 4 keys/half-warp
    int threads = 128; // 8 half-warps per CTA
    int target_hw = (B + 3) / 4;
    int blocks = (target_hw + 7) / 8;
    if (blocks < 1) blocks = 1;
    e8_h128_query_fused_decode_kernel<__half><<<blocks, threads, 0, stream>>>(
        q_hat, codes, scales, out_dots, B
    );
}

extern "C" void launch_e8_h128_query_decode_f32(
    const float* q_hat,
    const uint8_t* codes,
    const float* scales,
    float* out_dots,
    int B,
    cudaStream_t stream
) {
    int threads = 128;
    int target_hw = (B + 3) / 4;
    int blocks = (target_hw + 7) / 8;
    if (blocks < 1) blocks = 1;
    e8_h128_query_fused_decode_kernel<float><<<blocks, threads, 0, stream>>>(
        q_hat, codes, scales, out_dots, B
    );
}
