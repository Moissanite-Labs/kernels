// SPDX-License-Identifier: Apache-2.0
// Blackwell sm_120a Batched Tensor-Core Dual-Projection (Joint1b x 4/6) GEMM
// & Fused GPU-Resident Hone-X 24B Strictly-Causal LM-Head Epilogue Benchmark.
//
// Core Batched Algebraic Identity (H_16^T = H_16):
//   For weight matrix W with per-block 1-bit domain gate g_{i,b} in {0, 1},
//     W X = Z^{(0)} X_raw + Z^{(1)} (H_16 X) + M^{(1)} (1_16^T X)
//   Precomputing (X_raw, X_fwht = H_16 X, X_sum = 1_16^T X) once in O(BK) removes
//   100% of Hadamard butterflies from the O(NBK) Tensor-Core MMA inner loop.
//
// Fused LM-Head + Top-2 + Hone-X 24B Epilogue:
//   Persistent Tensor-Core LM-Head (151936 x 4096) keeps top-2 logits in registers
//   (zero 19.4 MB global logit write), reduces across CTAs with deterministic
//   lowest-index tie-breaking and monotonic non-finite propagation, and updates
//   each sequence's 24-byte HoneX24State directly in 3 int64_t GPU registers
//   with zero host-device control sync and zero global ring buffer.

#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda/atomic>

#if defined(__has_include)
#if __has_include(<cuda_fp4.h>)
#include <cuda_fp4.h>
#define HAS_CUDA_FP4_H 1
#endif
#if __has_include(<cuda_fp8.h>)
#include <cuda_fp8.h>
#define HAS_CUDA_FP8_H 1
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

// ============================================================================
// Pure ISO C11 Hone-X 24B Host Oracle Interface (compiled separately with -std=c11)
// ============================================================================
struct HoneX24StateHost {
    int64_t tau_q32;
    int64_t debt_q32;
    int64_t drift_q32;
};
static_assert(sizeof(HoneX24StateHost) == 24, "HoneX24StateHost must be 24 bytes");

struct HoneX24ConfigHost {
    uint32_t p_star_q16;
    uint32_t kp_pos_shift;
    uint32_t kp_neg_shift;
    uint32_t beta_shift;
    uint32_t eta_slow;
    uint32_t eta_med;
    uint32_t eta_fast_down;
    uint32_t eta_fast_up;
    int64_t  d_hard_q32;
    int64_t  d_max_q32;
};

extern "C" {
    size_t honex24_c11_state_sizeof(void);
    HoneX24ConfigHost honex24_c11_default_config(uint32_t p_star_q16);
    int honex24_c11_validate_config(const HoneX24ConfigHost* cfg);
    void honex24_c11_init(HoneX24StateHost* st, int64_t tau0_q32);
    int honex24_c11_step(HoneX24StateHost* st, const HoneX24ConfigHost* cfg, int64_t margin_q32);
}

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess) {                                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                    \
                    cudaGetErrorString(_e));                                                 \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define CUBLAS_CHECK(call)                                                                   \
    do {                                                                                     \
        cublasStatus_t _s = (call);                                                          \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                   \
            fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s); \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

// ============================================================================
// Phase Tagging for 10 Hz NVML Logger
// ============================================================================
static std::string g_phase_file;
static void set_phase(const std::string& p) {
    if (g_phase_file.empty()) return;
    std::ofstream ofs(g_phase_file, std::ios::trunc);
    if (ofs) {
        ofs << p << "\n";
        ofs.flush();
    }
}

// ============================================================================
// Deterministic PRNG & Software Converters
// ============================================================================
__host__ __device__ __forceinline__ uint64_t splitmix64_step(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__host__ __device__ __forceinline__ float u64_to_unit_f32(uint64_t u) {
    return ((float)(u >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

__host__ __device__ __forceinline__ uint8_t sw_float_to_e2m1_nibble(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag = 0u;
    if (ax <= 0.25f) mag = 0u;
    else if (ax < 0.75f) mag = 1u;
    else if (ax <= 1.25f) mag = 2u;
    else if (ax < 1.75f) mag = 3u;
    else if (ax <= 2.5f) mag = 4u;
    else if (ax < 3.5f) mag = 5u;
    else if (ax <= 5.0f) mag = 6u;
    else mag = 7u;
    return (uint8_t)(sign | mag);
}

__host__ __device__ __forceinline__ float sw_e2m1_nibble_to_float(uint8_t nib) {
    static constexpr float LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = LUT[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__host__ __device__ __forceinline__ uint8_t sw_float_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    int exp_f32 = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t frac_f32 = bits & 0x7FFFFFu;
    int exp_e4 = exp_f32 + 7;
    if (exp_e4 <= 0) {
        double scaled = (double)x * 512.0;
        double fl = floor(scaled);
        double frac = scaled - fl;
        int q = (int)fl;
        if (frac > 0.5 || (frac == 0.5 && (q & 1))) q += 1;
        if (q <= 0) return 0u;
        if (q >= 8) return 0x08u;
        return (uint8_t)q;
    }
    uint32_t mant = frac_f32 >> 20;
    uint32_t rem = frac_f32 & 0xFFFFFu;
    uint32_t half = 0x80000u;
    if (rem > half || (rem == half && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            exp_e4 += 1;
        }
    }
    if (exp_e4 > 15 || (exp_e4 == 15 && mant >= 7u)) return 0x7Eu;
    return (uint8_t)((exp_e4 << 3) | (mant & 7u));
}

__host__ __device__ __forceinline__ float sw_ue4m3_to_float(uint8_t code) {
    uint8_t c = code & 0x7Fu;
    if (c == 0u) return 0.0f;
    if (c == 0x7Fu) return 448.0f;
    int exp_e4 = (int)(c >> 3);
    int mant = (int)(c & 7u);
    if (exp_e4 == 0) return ldexpf((float)mant, -9);
    return ldexpf((float)(8 + mant), exp_e4 - 10);
}

// ============================================================================
// Pure-Integer IEEE-754 Float -> Q32.32 Clamped Margin Converter
// Guaranteed bit-identical across x86-64 host and sm_120a GPU device.
// ============================================================================
__host__ __device__ __forceinline__ int64_t margin_f32_to_q32_clamped(float x) {
    uint32_t bits = 0u;
#ifdef __CUDA_ARCH__
    bits = __float_as_uint(x);
#else
    memcpy(&bits, &x, sizeof(bits));
#endif
    if ((bits & 0x80000000u) != 0u) return 0LL;
    uint32_t exp_bits = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp_bits == 0u) return 0LL;
    if (exp_bits == 0xFFu) return (256LL << 32);
    int e = (int)exp_bits - 127;
    if (e >= 8) return (256LL << 32);
    int shift = e + 9;
    uint64_t sig = (1ULL << 23) | (uint64_t)mant;
    uint64_t q = 0ULL;
    if (shift >= 0) {
        q = sig << shift;
    } else {
        int rshift = -shift;
        q = (rshift >= 64) ? 0ULL : (sig >> rshift);
    }
    constexpr uint64_t MAX_Q = (uint64_t)(256LL << 32);
    return (q >= MAX_Q) ? (int64_t)MAX_Q : (int64_t)q;
}

// ============================================================================
// GPU-Resident 24-Byte Hone-X Controller (Bit-Exact Mirror of honex_24b_ref.h)
// ============================================================================
struct alignas(8) HoneX24StateDev {
    int64_t tau_q32;
    int64_t debt_q32;
    int64_t drift_q32;
};
static_assert(sizeof(HoneX24StateDev) == 24, "HoneX24StateDev must be 24 bytes");

struct HoneX24ConfigDev {
    uint32_t p_star_q16;
    uint32_t kp_pos_shift;
    uint32_t kp_neg_shift;
    uint32_t beta_shift;
    uint32_t eta_slow;
    uint32_t eta_med;
    uint32_t eta_fast_down;
    uint32_t eta_fast_up;
    int64_t  d_hard_q32;
    int64_t  d_max_q32;
};

static constexpr int64_t DEV_HX_SCALE32     = (1LL << 32);
static constexpr int64_t DEV_HX_SCALE16     = (1LL << 16);
static constexpr int64_t DEV_HX_M_MAX_Q32   = (256LL << 32);
static constexpr int64_t DEV_HX_TAU_FLOOR   = (1LL << 30);
static constexpr int64_t DEV_HX_DRIFT_MAX   = DEV_HX_SCALE32;

__device__ __forceinline__ int64_t honex24_dev_fshr64(int64_t x, uint32_t k) {
    if (k == 0u) return x;
    if (x >= 0LL) return (int64_t)((uint64_t)x >> k);
    uint64_t inv = ~(uint64_t)x;
    uint64_t q = inv >> k;
    return -(int64_t)q - 1LL;
}

__device__ __forceinline__ int64_t honex24_dev_clamp64(int64_t x, int64_t lo, int64_t hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

__device__ __forceinline__ uint8_t honex24_dev_step(
    HoneX24StateDev& st,
    const HoneX24ConfigDev& cfg,
    int64_t margin_q32
) {
    const int64_t m = honex24_dev_clamp64(margin_q32, 0LL, DEV_HX_M_MAX_Q32);
    const int64_t p_star_q32 = ((int64_t)cfg.p_star_q16) << 16;

    const int64_t scale = (st.tau_q32 > DEV_HX_TAU_FLOOR) ? st.tau_q32 : DEV_HX_TAU_FLOOR;
    const int64_t scale_q16 = honex24_dev_fshr64(scale, 16u);
    const int64_t debt_q16 = honex24_dev_fshr64(st.debt_q32, 16u);
    const uint32_t kp_s = (st.debt_q32 > 0LL) ? cfg.kp_pos_shift : cfg.kp_neg_shift;
    const int64_t adj_q32 = honex24_dev_fshr64(scale_q16 * debt_q16, kp_s);
    const int64_t tau_eff = honex24_dev_clamp64(st.tau_q32 - adj_q32, 0LL, DEV_HX_M_MAX_Q32);

    const int esc = (st.debt_q32 >= cfg.d_hard_q32) ? 0 : ((m <= tau_eff) ? 1 : 0);
    const int q_ind = (m <= st.tau_q32) ? 1 : 0;

    const int64_t one_minus_p = DEV_HX_SCALE32 - p_star_q32;
    const int64_t hi_fast = honex24_dev_fshr64(one_minus_p, 3u);
    const int64_t hi_med = honex24_dev_fshr64(one_minus_p, 4u);
    const int64_t lo_fast = -honex24_dev_fshr64(p_star_q32 * 3LL, 2u);
    const int64_t lo_med = -honex24_dev_fshr64(p_star_q32, 1u);

    uint32_t eta_shift;
    if (st.drift_q32 >= hi_fast) {
        eta_shift = cfg.eta_fast_down;
    } else if (st.drift_q32 <= lo_fast) {
        eta_shift = cfg.eta_fast_up;
    } else if (st.drift_q32 >= hi_med || st.drift_q32 <= lo_med) {
        eta_shift = cfg.eta_med;
    } else {
        eta_shift = cfg.eta_slow;
    }

    const int64_t err_q16 = (q_ind ? DEV_HX_SCALE16 : 0LL) - (int64_t)cfg.p_star_q16;
    int64_t eta_q16 = honex24_dev_fshr64(scale, 16u + eta_shift);
    if (eta_q16 < 1LL) eta_q16 = 1LL;
    const int64_t delta_tau = eta_q16 * err_q16;
    st.tau_q32 = honex24_dev_clamp64(st.tau_q32 - delta_tau, 0LL, DEV_HX_M_MAX_Q32);

    const int64_t esc_q32 = esc ? DEV_HX_SCALE32 : 0LL;
    st.debt_q32 = honex24_dev_clamp64(
        st.debt_q32 + (esc_q32 - p_star_q32),
        -cfg.d_max_q32,
        cfg.d_max_q32
    );

    const int64_t q_err_q32 = (q_ind ? DEV_HX_SCALE32 : 0LL) - p_star_q32;
    const int64_t drift_step = honex24_dev_fshr64(q_err_q32 - st.drift_q32, cfg.beta_shift);
    st.drift_q32 = honex24_dev_clamp64(
        st.drift_q32 + drift_step,
        -DEV_HX_DRIFT_MAX,
        DEV_HX_DRIFT_MAX
    );

    return (uint8_t)esc;
}

__device__ __forceinline__ uint8_t honex24_epilogue_apply(
    HoneX24StateDev& st,
    const HoneX24ConfigDev& cfg,
    float z1,
    float z2,
    uint32_t bad_flag,
    float& out_margin,
    uint8_t& out_non_finite
) {
    float m_f = z1 - z2;
    bool ok = (bad_flag == 0u) && isfinite(z1) && isfinite(z2) && isfinite(m_f);
    if (!ok) {
        out_margin = nanf("");
        out_non_finite = 1u;
        return 1u; // Fail-closed: escalate unconditionally; freeze 24B state!
    }
    out_margin = m_f;
    out_non_finite = 0u;
    int64_t m_q32 = margin_f32_to_q32_clamped(m_f);
    return honex24_dev_step(st, cfg, m_q32);
}

// ============================================================================
// Native sm_120a Hardware FP4 / FP8 / FP16 Converters & PTX Primitives
// ============================================================================
__device__ __forceinline__ uint8_t dev_pack_e2m1x2(float a, float b) {
#if defined(HAS_CUDA_FP4_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    float2 v2 = make_float2(a, b);
    __nv_fp4x2_storage_t p = __nv_cvt_float2_to_fp4x2(v2, __NV_E2M1, cudaRoundNearest);
    return (uint8_t)p;
#else
    return (uint8_t)(sw_float_to_e2m1_nibble(a) | (sw_float_to_e2m1_nibble(b) << 4));
#endif
}

__device__ __forceinline__ __half2 dev_unpack_e2m1x2_h2(uint8_t packed) {
#if defined(HAS_CUDA_FP4_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)packed, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&h2);
#else
    return __floats2half2_rn(sw_e2m1_nibble_to_float(packed & 0xFu),
                             sw_e2m1_nibble_to_float((packed >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float2 dev_unpack_e2m1x2(uint8_t packed) {
    return __half22float2(dev_unpack_e2m1x2_h2(packed));
}

__device__ __forceinline__ uint2 dev_pack_f4_to_h2x2(float a0, float a1, float a2, float a3) {
    __half2 h01 = __floats2half2_rn(a0, a1);
    __half2 h23 = __floats2half2_rn(a2, a3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&h01);
    u.y = *reinterpret_cast<const uint32_t*>(&h23);
    return u;
}

__device__ __forceinline__ uint8_t dev_float_to_ue4m3(float x) {
    float cx = fminf(fmaxf(x, 0.0f), 448.0f);
#if defined(HAS_CUDA_FP8_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return (uint8_t)__nv_cvt_float_to_fp8(cx, __NV_SATFINITE, __NV_E4M3);
#else
    return sw_float_to_ue4m3(cx);
#endif
}

__device__ __forceinline__ float dev_ue4m3_to_float(uint8_t code) {
#if defined(HAS_CUDA_FP8_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
#else
    return sw_ue4m3_to_float(code);
#endif
}

__device__ __forceinline__ __half dev_ue4m3_to_half(uint8_t code) {
#if defined(HAS_CUDA_FP8_H) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3);
    return *reinterpret_cast<const __half*>(&hr);
#else
    return __float2half_rn(sw_ue4m3_to_float(code));
#endif
}

__device__ __forceinline__ uint16_t dev_float_to_fp16(float x) {
    float cx = fminf(fmaxf(x, -65504.0f), 65504.0f);
    return __half_as_ushort(__float2half_rn(cx));
}

__device__ __forceinline__ float dev_fp16_to_float(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// Register-Resident 4-Lane x 4-Float Block-16 FWHT & Reduction Primitives
// ============================================================================
__device__ __forceinline__ void warp4_fwht16_inplace(float& a0, float& a1, float& a2, float& a3, int sub) {
    float u0 = __fadd_rn(a0, a1);
    float u1 = __fsub_rn(a0, a1);
    float u2 = __fadd_rn(a2, a3);
    float u3 = __fsub_rn(a2, a3);

    float t0 = __fadd_rn(u0, u2);
    float t2 = __fsub_rn(u0, u2);
    float t1 = __fadd_rn(u1, u3);
    float t3 = __fsub_rn(u1, u3);

    float p0 = __shfl_xor_sync(0xffffffffu, t0, 1);
    float p1 = __shfl_xor_sync(0xffffffffu, t1, 1);
    float p2 = __shfl_xor_sync(0xffffffffu, t2, 1);
    float p3 = __shfl_xor_sync(0xffffffffu, t3, 1);
    bool hi1 = (sub & 1) != 0;
    t0 = hi1 ? __fsub_rn(p0, t0) : __fadd_rn(t0, p0);
    t1 = hi1 ? __fsub_rn(p1, t1) : __fadd_rn(t1, p1);
    t2 = hi1 ? __fsub_rn(p2, t2) : __fadd_rn(t2, p2);
    t3 = hi1 ? __fsub_rn(p3, t3) : __fadd_rn(t3, p3);

    p0 = __shfl_xor_sync(0xffffffffu, t0, 2);
    p1 = __shfl_xor_sync(0xffffffffu, t1, 2);
    p2 = __shfl_xor_sync(0xffffffffu, t2, 2);
    p3 = __shfl_xor_sync(0xffffffffu, t3, 2);
    bool hi2 = (sub & 2) != 0;
    a0 = __fmul_rn(hi2 ? __fsub_rn(p0, t0) : __fadd_rn(t0, p0), 0.25f);
    a1 = __fmul_rn(hi2 ? __fsub_rn(p1, t1) : __fadd_rn(t1, p1), 0.25f);
    a2 = __fmul_rn(hi2 ? __fsub_rn(p2, t2) : __fadd_rn(t2, p2), 0.25f);
    a3 = __fmul_rn(hi2 ? __fsub_rn(p3, t3) : __fadd_rn(t3, p3), 0.25f);
}

__device__ __forceinline__ float block16_reduce_sum4(float a0, float a1, float a2, float a3) {
    float s = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
    return s;
}

__device__ __forceinline__ float block16_reduce_amax4(float a0, float a1, float a2, float a3) {
    float m = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    return m;
}

__device__ __forceinline__ uint8_t pack_warp8_byte(uint32_t mask) {
    return (uint8_t)(((mask >> 0) & 1u) |
                     (((mask >> 4) & 1u) << 1) |
                     (((mask >> 8) & 1u) << 2) |
                     (((mask >> 12) & 1u) << 3) |
                     (((mask >> 16) & 1u) << 4) |
                     (((mask >> 20) & 1u) << 5) |
                     (((mask >> 24) & 1u) << 6) |
                     (((mask >> 28) & 1u) << 7));
}

// ============================================================================
// Realistic Mixed LLM Weight Synthesis & Quantizers (Exact Parity with PR #35)
// ============================================================================
__global__ void k_init_mixed_weights_and_bf16(float* __restrict__ W_fp32,
                                              __nv_bfloat16* __restrict__ W_bf16,
                                              int N, int K, uint64_t seed) {
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blocks = ((int64_t)N * (int64_t)K) >> 4;
    if (blk >= total_blocks) return;

    uint64_t st = seed ^ ((uint64_t)blk * 0x9e3779b97f4a7c15ULL);
    int regime = (int)(splitmix64_step(st) % 100ULL);
    float dc = 0.0f;
    float sigma = 0.035f;
    int spike_idx = -1;
    float spike_val = 0.0f;
    bool walsh_mode = false;

    if (regime < 35) {
        sigma = 0.040f;
    } else if (regime < 68) {
        float u = u64_to_unit_f32(splitmix64_step(st)) * 2.0f - 1.0f;
        dc = (u >= 0.0f ? 0.08f : -0.08f) + 0.14f * u;
        sigma = 0.025f;
    } else if (regime < 88) {
        sigma = 0.020f;
        spike_idx = (int)(splitmix64_step(st) & 15ULL);
        float sgn = (splitmix64_step(st) & 1ULL) ? 1.0f : -1.0f;
        spike_val = sgn * (0.28f + 0.18f * u64_to_unit_f32(splitmix64_step(st)));
    } else {
        walsh_mode = true;
        dc = 0.05f * (u64_to_unit_f32(splitmix64_step(st)) * 2.0f - 1.0f);
        sigma = 0.015f;
    }

    int64_t base = blk << 4;
    float vals[16];
    for (int i = 0; i < 16; i += 2) {
        float u1 = fmaxf(u64_to_unit_f32(splitmix64_step(st)), 1e-6f);
        float u2 = u64_to_unit_f32(splitmix64_step(st));
        float r = sqrtf(-2.0f * logf(u1));
        float ang = 6.2831853071795864f * u2;
        vals[i] = dc + sigma * r * cosf(ang);
        vals[i + 1] = dc + sigma * r * sinf(ang);
    }
    if (spike_idx >= 0) vals[spike_idx] += spike_val;
    if (walsh_mode) {
        float amp = 0.12f;
        for (int i = 0; i < 16; ++i) vals[i] += (__popc(i & 5) & 1) ? -amp : amp;
    }
    for (int i = 0; i < 16; ++i) {
        W_fp32[base + i] = vals[i];
        W_bf16[base + i] = __float2bfloat16_rn(vals[i]);
    }
}

__global__ void k_compute_block_amaxes(const float* __restrict__ W,
                                       float* __restrict__ out_raw_amax,
                                       float* __restrict__ out_mc_amax,
                                       int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);
    float4 v = valid ? reinterpret_cast<const float4*>(W)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float raw_a = block16_reduce_amax4(v.x, v.y, v.z, v.w);

    float mu_raw = __fmul_rn(block16_reduce_sum4(v.x, v.y, v.z, v.w), 0.0625f);
    float mu_f = dev_fp16_to_float(dev_float_to_fp16(mu_raw));
    float h0 = __fsub_rn(v.x, mu_f);
    float h1 = __fsub_rn(v.y, mu_f);
    float h2 = __fsub_rn(v.z, mu_f);
    float h3 = __fsub_rn(v.w, mu_f);
    warp4_fwht16_inplace(h0, h1, h2, h3, sub);
    if (sub == 0) h0 = 0.0f;
    float mc_a = block16_reduce_amax4(h0, h1, h2, h3);

    __shared__ float s_raw[256];
    __shared__ float s_mc[256];
    s_raw[threadIdx.x] = (valid && sub == 0) ? raw_a : 0.0f;
    s_mc[threadIdx.x] = (valid && sub == 0) ? mc_a : 0.0f;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_raw[threadIdx.x] = fmaxf(s_raw[threadIdx.x], s_raw[threadIdx.x + stride]);
            s_mc[threadIdx.x] = fmaxf(s_mc[threadIdx.x], s_mc[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMax(reinterpret_cast<unsigned int*>(out_raw_amax), __float_as_uint(s_raw[0]));
        atomicMax(reinterpret_cast<unsigned int*>(out_mc_amax), __float_as_uint(s_mc[0]));
    }
}

struct Quant46Result {
    uint16_t q16;
    uint8_t sc_u8;
    bool sel4;
    float sse;
};

__device__ __forceinline__ Quant46Result quant46_reg4(
    float a0, float a1, float a2, float a3, float global_scale_46
) {
    float amax = block16_reduce_amax4(a0, a1, a2, a3);
    float inv_g6 = (global_scale_46 > 0.0f) ? __fdiv_rn(1.0f, __fmul_rn(6.0f, global_scale_46)) : 0.0f;
    float raw_s6 = __fmul_rn(amax, inv_g6);
    float raw_s4 = __fmul_rn(raw_s6, 1.5f);

    uint8_t sc6_u8 = dev_float_to_ue4m3(raw_s6);
    uint8_t sc4_u8 = dev_float_to_ue4m3(raw_s4);

    float sc6 = __fmul_rn(dev_ue4m3_to_float(sc6_u8), global_scale_46);
    float sc4 = __fmul_rn(dev_ue4m3_to_float(sc4_u8), global_scale_46);
    float inv_sc6 = (sc6 > 0.0f) ? __fdiv_rn(1.0f, sc6) : 0.0f;
    float inv_sc4 = (sc4 > 0.0f) ? __fdiv_rn(1.0f, sc4) : 0.0f;

    uint8_t b6_0 = dev_pack_e2m1x2(__fmul_rn(a0, inv_sc6), __fmul_rn(a1, inv_sc6));
    uint8_t b6_1 = dev_pack_e2m1x2(__fmul_rn(a2, inv_sc6), __fmul_rn(a3, inv_sc6));
    float2 u6_01 = dev_unpack_e2m1x2(b6_0);
    float2 u6_23 = dev_unpack_e2m1x2(b6_1);
    float d6_0 = __fsub_rn(__fmul_rn(u6_01.x, sc6), a0);
    float d6_1 = __fsub_rn(__fmul_rn(u6_01.y, sc6), a1);
    float d6_2 = __fsub_rn(__fmul_rn(u6_23.x, sc6), a2);
    float d6_3 = __fsub_rn(__fmul_rn(u6_23.y, sc6), a3);
    float sse6 = block16_reduce_sum4(__fmul_rn(d6_0, d6_0), __fmul_rn(d6_1, d6_1),
                                     __fmul_rn(d6_2, d6_2), __fmul_rn(d6_3, d6_3));

    uint8_t b4_0 = dev_pack_e2m1x2(__fmul_rn(a0, inv_sc4), __fmul_rn(a1, inv_sc4));
    uint8_t b4_1 = dev_pack_e2m1x2(__fmul_rn(a2, inv_sc4), __fmul_rn(a3, inv_sc4));
    float2 u4_01 = dev_unpack_e2m1x2(b4_0);
    float2 u4_23 = dev_unpack_e2m1x2(b4_1);
    float d4_0 = __fsub_rn(__fmul_rn(u4_01.x, sc4), a0);
    float d4_1 = __fsub_rn(__fmul_rn(u4_01.y, sc4), a1);
    float d4_2 = __fsub_rn(__fmul_rn(u4_23.x, sc4), a2);
    float d4_3 = __fsub_rn(__fmul_rn(u4_23.y, sc4), a3);
    float sse4 = block16_reduce_sum4(__fmul_rn(d4_0, d4_0), __fmul_rn(d4_1, d4_1),
                                     __fmul_rn(d4_2, d4_2), __fmul_rn(d4_3, d4_3));

    bool sel4 = (sse4 < sse6);
    Quant46Result res;
    res.q16 = sel4 ? ((uint16_t)b4_0 | ((uint16_t)b4_1 << 8))
                   : ((uint16_t)b6_0 | ((uint16_t)b6_1 << 8));
    res.sc_u8 = sel4 ? sc4_u8 : sc6_u8;
    res.sel4 = sel4;
    res.sse = sel4 ? sse4 : sse6;
    return res;
}

__global__ void k_quant_plain_nvfp4(const float* __restrict__ W,
                                    uint8_t* __restrict__ Q,
                                    uint8_t* __restrict__ S,
                                    float gs_plain,
                                    int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);
    float4 v = valid ? reinterpret_cast<const float4*>(W)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    float amax = block16_reduce_amax4(v.x, v.y, v.z, v.w);
    float inv_g6 = (gs_plain > 0.0f) ? __fdiv_rn(1.0f, __fmul_rn(6.0f, gs_plain)) : 0.0f;
    uint8_t sc_u8 = dev_float_to_ue4m3(__fmul_rn(amax, inv_g6));
    float sc = __fmul_rn(dev_ue4m3_to_float(sc_u8), gs_plain);
    float inv_sc = (sc > 0.0f) ? __fdiv_rn(1.0f, sc) : 0.0f;
    uint8_t b0 = dev_pack_e2m1x2(__fmul_rn(v.x, inv_sc), __fmul_rn(v.y, inv_sc));
    uint8_t b1 = dev_pack_e2m1x2(__fmul_rn(v.z, inv_sc), __fmul_rn(v.w, inv_sc));
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = (uint16_t)b0 | ((uint16_t)b1 << 8);
        if (sub == 0) S[blk] = sc_u8;
    }
}

__global__ void k_quant_joint1b46_nvfp4(const float* __restrict__ W,
                                        uint8_t* __restrict__ Q,
                                        uint8_t* __restrict__ S,
                                        uint16_t* __restrict__ MU_FP16,
                                        uint8_t* __restrict__ GATE_BITS,
                                        unsigned long long* __restrict__ gate1_count,
                                        unsigned long long* __restrict__ sel4_count,
                                        float gs_raw_46,
                                        float gs_mc_46,
                                        int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int lane = threadIdx.x & 31;
    int sub = lane & 3;
    int64_t warp_global = tid >> 5;
    bool valid = (blk < n_blocks);

    float4 v = valid ? reinterpret_cast<const float4*>(W)[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
    Quant46Result r_raw = quant46_reg4(v.x, v.y, v.z, v.w, gs_raw_46);

    float mu_raw = __fmul_rn(block16_reduce_sum4(v.x, v.y, v.z, v.w), 0.0625f);
    uint16_t mu_h = dev_float_to_fp16(mu_raw);
    float mu_f = dev_fp16_to_float(mu_h);

    float h0 = __fsub_rn(v.x, mu_f);
    float h1 = __fsub_rn(v.y, mu_f);
    float h2 = __fsub_rn(v.z, mu_f);
    float h3 = __fsub_rn(v.w, mu_f);
    warp4_fwht16_inplace(h0, h1, h2, h3, sub);

    float h0_dc_sq = (sub == 0) ? __fmul_rn(h0, h0) : 0.0f;
    if (sub == 0) h0 = 0.0f;
    float dc_err = __shfl_sync(0xffffffffu, h0_dc_sq, lane & ~3);

    Quant46Result r_mc = quant46_reg4(h0, h1, h2, h3, gs_mc_46);
    bool gate = (__fadd_rn(r_mc.sse, dc_err) < r_raw.sse);
    uint16_t q_out = gate ? r_mc.q16 : r_raw.q16;
    uint8_t sc_out = gate ? r_mc.sc_u8 : r_raw.sc_u8;
    bool sel4_out = gate ? r_mc.sel4 : r_raw.sel4;

    uint32_t gmask = __ballot_sync(0xffffffffu, gate ? 1 : 0);
    if (valid) {
        reinterpret_cast<uint16_t*>(Q)[tid] = q_out;
        if (sub == 0) {
            S[blk] = sc_out;
            MU_FP16[blk] = gate ? mu_h : (uint16_t)0u;
            if (gate && gate1_count) atomicAdd(gate1_count, 1ULL);
            if (sel4_out && sel4_count) atomicAdd(sel4_count, 1ULL);
        }
        if (lane == 0) GATE_BITS[warp_global] = pack_warp8_byte(gmask);
    }
}

// Offline tile-coalesced packers ([N/64][K/64][64][...], pre-swizzled Q, 100% 128B coalesced)
__global__ void k_pack_plain_tc(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    uint8_t* __restrict__ Q_tc,
    uint8_t* __restrict__ S_tc,
    int N, int K
) {
    int n_b64 = N >> 6;
    int k_tiles = K >> 6;
    int K_b = K >> 4;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total_rows = (size_t)n_b64 * (size_t)k_tiles * 64u;
    if (idx >= total_rows) return;
    int r = (int)(idx & 63u);
    size_t tile_idx = idx >> 6;
    int b64 = (int)(tile_idx / (size_t)k_tiles);
    int tile = (int)(tile_idx - (size_t)b64 * (size_t)k_tiles);
    int grow = b64 * 64 + r;
    int sw = (r >> 2) & 1;
    const uint4* qsrc = reinterpret_cast<const uint4*>(Q + (size_t)grow * (size_t)(K >> 1) + (size_t)tile * 32u);
    uint4* qdst = reinterpret_cast<uint4*>(Q_tc + tile_idx * 2048u + (size_t)r * 32u);
    qdst[0 ^ sw] = qsrc[0];
    qdst[1 ^ sw] = qsrc[1];
    uint32_t s4 = *reinterpret_cast<const uint32_t*>(S + (size_t)grow * (size_t)K_b + (size_t)tile * 4u);
    *reinterpret_cast<uint32_t*>(S_tc + tile_idx * 256u + (size_t)r * 4u) = s4;
}

__global__ void k_pack_joint1b46_tc(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    uint8_t* __restrict__ Q_tc,
    uint8_t* __restrict__ S_tc,
    uint16_t* __restrict__ MU_tc,
    uint8_t* __restrict__ G_tc,
    int N, int K
) {
    int n_b64 = N >> 6;
    int k_tiles = K >> 6;
    int K_b = K >> 4;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total_rows = (size_t)n_b64 * (size_t)k_tiles * 64u;
    if (idx >= total_rows) return;
    int r = (int)(idx & 63u);
    size_t tile_idx = idx >> 6;
    int b64 = (int)(tile_idx / (size_t)k_tiles);
    int tile = (int)(tile_idx - (size_t)b64 * (size_t)k_tiles);
    int grow = b64 * 64 + r;
    int sw = (r >> 2) & 1;
    const uint4* qsrc = reinterpret_cast<const uint4*>(Q + (size_t)grow * (size_t)(K >> 1) + (size_t)tile * 32u);
    uint4* qdst = reinterpret_cast<uint4*>(Q_tc + tile_idx * 2048u + (size_t)r * 32u);
    qdst[0 ^ sw] = qsrc[0];
    qdst[1 ^ sw] = qsrc[1];
    uint32_t s4 = *reinterpret_cast<const uint32_t*>(S + (size_t)grow * (size_t)K_b + (size_t)tile * 4u);
    *reinterpret_cast<uint32_t*>(S_tc + tile_idx * 256u + (size_t)r * 4u) = s4;
    uint2 m4 = *reinterpret_cast<const uint2*>(MU_FP16 + (size_t)grow * (size_t)K_b + (size_t)tile * 4u);
    *reinterpret_cast<uint2*>(MU_tc + tile_idx * 256u + (size_t)r * 4u) = m4;
    if ((r & 1) == 0) {
        int64_t blk0 = (int64_t)grow * (int64_t)K_b + (int64_t)tile * 4;
        int64_t blk1 = (int64_t)(grow + 1) * (int64_t)K_b + (int64_t)tile * 4;
        uint8_t n0 = (GATE_BITS[blk0 >> 3] >> (blk0 & 7)) & 0xFu;
        uint8_t n1 = (GATE_BITS[blk1 >> 3] >> (blk1 & 7)) & 0xFu;
        G_tc[tile_idx * 32u + (size_t)(r >> 1)] = (uint8_t)(n0 | (n1 << 4));
    }
}

// ============================================================================
// Explicit Dequantizers & FP64 Reference GEMM (Zero-Shared-Code Oracle)
// ============================================================================
__global__ void k_dequant_plain_nvfp4(const uint8_t* __restrict__ Q,
                                      const uint8_t* __restrict__ S,
                                      float* __restrict__ OUT,
                                      float gs,
                                      int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    if (blk >= n_blocks) return;
    float sc = __fmul_rn(dev_ue4m3_to_float(S[blk]), gs);
    uint16_t p2 = reinterpret_cast<const uint16_t*>(Q)[tid];
    float2 v01 = dev_unpack_e2m1x2((uint8_t)(p2 & 0xFFu));
    float2 v23 = dev_unpack_e2m1x2((uint8_t)((p2 >> 8) & 0xFFu));
    reinterpret_cast<float4*>(OUT)[tid] = make_float4(
        __fmul_rn(v01.x, sc), __fmul_rn(v01.y, sc),
        __fmul_rn(v23.x, sc), __fmul_rn(v23.y, sc));
}

__global__ void k_dequant_joint1b46_nvfp4(const uint8_t* __restrict__ Q,
                                          const uint8_t* __restrict__ S,
                                          const uint16_t* __restrict__ MU_FP16,
                                          const uint8_t* __restrict__ GATE_BITS,
                                          float* __restrict__ OUT,
                                          float gs_raw_46,
                                          float gs_mc_46,
                                          int64_t n_blocks) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < n_blocks);

    bool gate = false;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, mu = 0.f;
    if (valid) {
        gate = (((GATE_BITS[blk >> 3] >> (blk & 7)) & 1u) != 0u);
        float sc = __fmul_rn(dev_ue4m3_to_float(S[blk]), gate ? gs_mc_46 : gs_raw_46);
        mu = gate ? dev_fp16_to_float(MU_FP16[blk]) : 0.0f;
        uint16_t p2 = reinterpret_cast<const uint16_t*>(Q)[tid];
        float2 v01 = dev_unpack_e2m1x2((uint8_t)(p2 & 0xFFu));
        float2 v23 = dev_unpack_e2m1x2((uint8_t)((p2 >> 8) & 0xFFu));
        r0 = __fmul_rn(v01.x, sc);
        r1 = __fmul_rn(v01.y, sc);
        r2 = __fmul_rn(v23.x, sc);
        r3 = __fmul_rn(v23.y, sc);
    }
    uint32_t gmask = __ballot_sync(0xffffffffu, gate ? 1 : 0);
    if (gmask != 0u) {
        float h0 = r0, h1 = r1, h2 = r2, h3 = r3;
        warp4_fwht16_inplace(h0, h1, h2, h3, sub);
        if (gate) {
            r0 = __fadd_rn(h0, mu);
            r1 = __fadd_rn(h1, mu);
            r2 = __fadd_rn(h2, mu);
            r3 = __fadd_rn(h3, mu);
        }
    }
    if (valid) reinterpret_cast<float4*>(OUT)[tid] = make_float4(r0, r1, r2, r3);
}

__global__ void k_gemm_fp64_ref(const float* __restrict__ W_deq,
                                const __nv_bfloat16* __restrict__ X_bf16,
                                double* __restrict__ Y_f64,
                                int N, int K, int B) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* wr = W_deq + (size_t)row * (size_t)K;
    for (int t = 0; t < B; ++t) {
        const __nv_bfloat16* xt = X_bf16 + (size_t)t * (size_t)K;
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            acc += (double)wr[k] * (double)__bfloat162float(xt[k]);
        }
        Y_f64[(size_t)t * (size_t)N + (size_t)row] = acc;
    }
}

// ============================================================================
// O(BK) Activation Pre-Transforms
//   1. SIMT block-major layout: [K_b][B][16 half] + [K_b][B] float (PR #35)
//   2. TC token-major layout:   [B][K half] + [K_b][B] float (128B cp.async coalesced)
// ============================================================================
__global__ void k_pretransform_x_dual_simt(const __nv_bfloat16* __restrict__ X_bf16,
                                           __half* __restrict__ X_raw_h2,
                                           __half* __restrict__ X_fwht_h2,
                                           float* __restrict__ X_sum,
                                           int B, int K) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int K_b = K >> 4;
    int total_blocks = B * K_b;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < total_blocks);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    size_t out_blk = 0;
    if (valid) {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X_bf16) + (size_t)tid * 2;
        float2 f01 = __bfloat1622float2(x2[0]);
        float2 f23 = __bfloat1622float2(x2[1]);
        a0 = f01.x; a1 = f01.y; a2 = f23.x; a3 = f23.y;
        int t = blk / K_b;
        int kb = blk - t * K_b;
        out_blk = (size_t)kb * (size_t)B + (size_t)t;
        reinterpret_cast<uint2*>(X_raw_h2)[out_blk * 4u + (size_t)sub] =
            dev_pack_f4_to_h2x2(a0, a1, a2, a3);
    }
    float s = block16_reduce_sum4(a0, a1, a2, a3);
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);
    if (valid) {
        reinterpret_cast<uint2*>(X_fwht_h2)[out_blk * 4u + (size_t)sub] =
            dev_pack_f4_to_h2x2(a0, a1, a2, a3);
        if (sub == 0) X_sum[out_blk] = s;
    }
}

__global__ void k_pack_x_h2_tc(const __nv_bfloat16* __restrict__ X_bf16,
                               __half* __restrict__ X_raw_tc,
                               int B, int K) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_f4 = (B * K) >> 2;
    if (tid >= total_f4) return;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X_bf16) + (size_t)tid * 2;
    float2 f01 = __bfloat1622float2(x2[0]);
    float2 f23 = __bfloat1622float2(x2[1]);
    reinterpret_cast<uint2*>(X_raw_tc)[tid] = dev_pack_f4_to_h2x2(f01.x, f01.y, f23.x, f23.y);
}

__global__ void k_pretransform_x_dual_tc(const __nv_bfloat16* __restrict__ X_bf16,
                                         __half* __restrict__ X_raw_tc,
                                         __half* __restrict__ X_fwht_tc,
                                         float* __restrict__ X_sum,
                                         float gs_raw_ratio,
                                         float gs_mc_ratio,
                                         float inv_gs_ref,
                                         int B, int K) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int K_b = K >> 4;
    int total_blocks = B * K_b;
    int blk = tid >> 2;
    int sub = threadIdx.x & 3;
    bool valid = (blk < total_blocks);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    size_t sum_idx = 0;
    if (valid) {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(X_bf16) + (size_t)tid * 2;
        float2 f01 = __bfloat1622float2(x2[0]);
        float2 f23 = __bfloat1622float2(x2[1]);
        a0 = f01.x; a1 = f01.y; a2 = f23.x; a3 = f23.y;
        reinterpret_cast<uint2*>(X_raw_tc)[tid] = dev_pack_f4_to_h2x2(
            a0 * gs_raw_ratio, a1 * gs_raw_ratio, a2 * gs_raw_ratio, a3 * gs_raw_ratio);
        int t = blk / K_b;
        int kb = blk - t * K_b;
        sum_idx = (size_t)kb * (size_t)B + (size_t)t;
    }
    float s = block16_reduce_sum4(a0, a1, a2, a3);
    warp4_fwht16_inplace(a0, a1, a2, a3, sub);
    if (valid) {
        reinterpret_cast<uint2*>(X_fwht_tc)[tid] = dev_pack_f4_to_h2x2(
            a0 * gs_mc_ratio, a1 * gs_mc_ratio, a2 * gs_mc_ratio, a3 * gs_mc_ratio);
        if (sub == 0) X_sum[sum_idx] = s * inv_gs_ref;
    }
}

// ============================================================================
// Arm 1: SIMT HFMA2 Dual-Projection Joint1b x 4/6 (Exact PR #35 for B<=8,
//        zero-spill L2-tiled B_TILE=8 across gridIdx.x for B in {16,32,64})
// ============================================================================
template <int B_TILE>
__device__ __forceinline__ void accum_block16_dualproj_tile(
    uint32_t q_lo, uint32_t q_hi, float sc, float mu, bool gate,
    const uint4* __restrict__ X_raw_u4,
    const uint4* __restrict__ X_fwht_u4,
    const float* __restrict__ X_sum,
    int blk_idx, int B_total, int t_base,
    float acc[B_TILE]
) {
    const uint4* x_src = gate ? X_fwht_u4 : X_raw_u4;
    const uint4* x_base = x_src + ((size_t)blk_idx * (size_t)B_total + (size_t)t_base) * 2u;
    const float* s_base = X_sum + (size_t)blk_idx * (size_t)B_total + (size_t)t_base;
    if constexpr (B_TILE == 1) {
        uint4 xlo = __ldg(x_base);
        __half2 d0 = __hmul2(dev_unpack_e2m1x2_h2((uint8_t)(q_lo & 0xFFu)), *reinterpret_cast<const __half2*>(&xlo.x));
        __half2 d1 = __hmul2(dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 8) & 0xFFu)), *reinterpret_cast<const __half2*>(&xlo.y));
        d0 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&xlo.z), d0);
        d1 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)(q_lo >> 24)), *reinterpret_cast<const __half2*>(&xlo.w), d1);
        uint4 xhi = __ldg(x_base + 1u);
        d0 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)(q_hi & 0xFFu)), *reinterpret_cast<const __half2*>(&xhi.x), d0);
        d1 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 8) & 0xFFu)), *reinterpret_cast<const __half2*>(&xhi.y), d1);
        d0 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 16) & 0xFFu)), *reinterpret_cast<const __half2*>(&xhi.z), d0);
        d1 = __hfma2(dev_unpack_e2m1x2_h2((uint8_t)(q_hi >> 24)), *reinterpret_cast<const __half2*>(&xhi.w), d1);
        float2 df = __half22float2(__hadd2(d0, d1));
        acc[0] = fmaf(mu, __ldg(s_base), fmaf(sc, df.x + df.y, acc[0]));
    } else {
        __half2 w0 = dev_unpack_e2m1x2_h2((uint8_t)(q_lo & 0xFFu));
        __half2 w1 = dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 8) & 0xFFu));
        __half2 w2 = dev_unpack_e2m1x2_h2((uint8_t)((q_lo >> 16) & 0xFFu));
        __half2 w3 = dev_unpack_e2m1x2_h2((uint8_t)(q_lo >> 24));
        __half2 w4 = dev_unpack_e2m1x2_h2((uint8_t)(q_hi & 0xFFu));
        __half2 w5 = dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 8) & 0xFFu));
        __half2 w6 = dev_unpack_e2m1x2_h2((uint8_t)((q_hi >> 16) & 0xFFu));
        __half2 w7 = dev_unpack_e2m1x2_h2((uint8_t)(q_hi >> 24));
        #pragma unroll
        for (int t = 0; t < B_TILE; ++t) {
            uint4 xlo = __ldg(x_base + (size_t)t * 2u);
            uint4 xhi = __ldg(x_base + (size_t)t * 2u + 1u);
            __half2 d0 = __hmul2(w0, *reinterpret_cast<const __half2*>(&xlo.x));
            __half2 d1 = __hmul2(w1, *reinterpret_cast<const __half2*>(&xlo.y));
            d0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&xlo.z), d0);
            d1 = __hfma2(w3, *reinterpret_cast<const __half2*>(&xlo.w), d1);
            d0 = __hfma2(w4, *reinterpret_cast<const __half2*>(&xhi.x), d0);
            d1 = __hfma2(w5, *reinterpret_cast<const __half2*>(&xhi.y), d1);
            d0 = __hfma2(w6, *reinterpret_cast<const __half2*>(&xhi.z), d0);
            d1 = __hfma2(w7, *reinterpret_cast<const __half2*>(&xhi.w), d1);
            float2 df = __half22float2(__hadd2(d0, d1));
            acc[t] = fmaf(mu, __ldg(s_base + t), fmaf(sc, df.x + df.y, acc[t]));
        }
    }
}

template <int B_TILE>
__device__ __forceinline__ void warp_reduce_sum_b(float acc[B_TILE]) {
    #pragma unroll
    for (int t = 0; t < B_TILE; ++t) {
        float v = acc[t];
        v += __shfl_down_sync(0xffffffffu, v, 16);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        acc[t] = v;
    }
}

template <int B_TILE>
__global__ void __launch_bounds__(128) k_gemv_simt_joint1b46(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    const __half* __restrict__ X_raw_h2,
    const __half* __restrict__ X_fwht_h2,
    const float* __restrict__ X_sum,
    float* __restrict__ Y,
    float gs_raw_46,
    float gs_mc_46,
    int N, int K, int B_total
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    // blockIdx.x = B chunk so concurrent SMs share W rows in L2 cache for B > 8!
    int t_base = (int)blockIdx.x * B_TILE;
    int row = (int)blockIdx.y * 4 + warp_id;
    if (row >= N || t_base >= B_total) return;

    int K_b = K >> 4;
    int n_pairs = K_b >> 1;
    const uint4* Q_row = reinterpret_cast<const uint4*>(Q + (size_t)row * (size_t)(K >> 1));
    const uint16_t* S_row = reinterpret_cast<const uint16_t*>(S + (size_t)row * (size_t)K_b);
    const uint32_t* MU_row = reinterpret_cast<const uint32_t*>(MU_FP16 + (size_t)row * (size_t)K_b);
    const uint64_t* GATE_row64 = reinterpret_cast<const uint64_t*>(GATE_BITS + (size_t)row * (size_t)(K_b >> 3));
    const uint4* X_raw_u4 = reinterpret_cast<const uint4*>(X_raw_h2);
    const uint4* X_fwht_u4 = reinterpret_cast<const uint4*>(X_fwht_h2);

    float acc[B_TILE];
    #pragma unroll
    for (int t = 0; t < B_TILE; ++t) acc[t] = 0.0f;

    #pragma unroll 1
    for (int pair = lane; pair < n_pairs; pair += 32) {
        uint4 qv = Q_row[pair];
        uint16_t sv = S_row[pair];
        uint32_t muv = MU_row[pair];
        uint64_t g64 = __ldg(GATE_row64 + (pair >> 5));
        bool gate0 = ((g64 >> (2 * lane)) & 1ULL) != 0ULL;
        bool gate1 = ((g64 >> (2 * lane + 1)) & 1ULL) != 0ULL;
        float sc0 = dev_ue4m3_to_float((uint8_t)(sv & 0xFFu)) * (gate0 ? gs_mc_46 : gs_raw_46);
        float sc1 = dev_ue4m3_to_float((uint8_t)(sv >> 8)) * (gate1 ? gs_mc_46 : gs_raw_46);
        float mu0 = gate0 ? dev_fp16_to_float((uint16_t)(muv & 0xFFFFu)) : 0.0f;
        float mu1 = gate1 ? dev_fp16_to_float((uint16_t)(muv >> 16)) : 0.0f;
        int b0 = pair << 1;
        accum_block16_dualproj_tile<B_TILE>(qv.x, qv.y, sc0, mu0, gate0, X_raw_u4, X_fwht_u4, X_sum, b0, B_total, t_base, acc);
        accum_block16_dualproj_tile<B_TILE>(qv.z, qv.w, sc1, mu1, gate1, X_raw_u4, X_fwht_u4, X_sum, b0 + 1, B_total, t_base, acc);
    }

    warp_reduce_sum_b<B_TILE>(acc);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TILE; ++t) {
            Y[(size_t)(t_base + t) * (size_t)N + (size_t)row] = acc[t];
        }
    }
}

// ============================================================================
// Deterministic Split-K Reduction Kernel (float4 vectorized, zero atomicAdd)
// ============================================================================
__global__ void k_reduce_splitk(
    const float* __restrict__ Y_part,
    float* __restrict__ Y_out,
    size_t plane_elems,
    int split_k
) {
    size_t idx4 = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total4 = plane_elems >> 2;
    if (idx4 >= total4) return;
    const float4* p4 = reinterpret_cast<const float4*>(Y_part);
    float4 acc = p4[idx4];
    for (int s = 1; s < split_k; ++s) {
        float4 v = p4[(size_t)s * total4 + idx4];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    reinterpret_cast<float4*>(Y_out)[idx4] = acc;
}

// ============================================================================
// Arm 2: Plain NVFP4 Blackwell sm_120a Tensor-Core MMA (W4A16 HMMA.16816)
//   - 3-stage (or 2-stage) true async cp.async ring buffer (1 __syncthreads/tile)
//   - XOR-swizzled Q_smem[STAGES][BM][32] & X_smem[STAGES][B_ALIGN][64]:
//     ZERO padding, ZERO bank conflicts, 0/0 register spills, 0 SHFLs
//   - Deterministic Split-K via blockIdx.y for full SM saturation on small-N shapes
// ============================================================================
template <int BM, int B_CONST, int NW_M, int NW_N, int STAGES>
__global__ void __launch_bounds__(NW_M * NW_N * 32) k_gemm_tc_plain_nvfp4(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const __half* __restrict__ X_raw_tc,
    float* __restrict__ Y_out,
    float gs_plain,
    int N, int K, int split_k
) {
    static constexpr int NTH = NW_M * NW_N * 32;
    static constexpr int B_ALIGN = (B_CONST < 8) ? 8 : B_CONST;
    static constexpr int B_PER_WARP = B_ALIGN / NW_N;
    static constexpr int N_TILES = B_PER_WARP / 8;
    static_assert(BM == NW_M * 16, "BM must equal NW_M * 16");
    static_assert(B_ALIGN == NW_N * B_PER_WARP && (B_PER_WARP % 8) == 0, "Invalid B tiling");

    __shared__ alignas(16) uint8_t Q_smem[STAGES][BM][32];
    __shared__ alignas(16) uint8_t S_smem[STAGES][BM][4];
    __shared__ alignas(16) __half  X_smem[STAGES][B_ALIGN][64];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int wm = warp_id / NW_N;
    const int wn = warp_id - wm * NW_N;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid4 = lane & 3;
    const int cta_row = (int)blockIdx.x * BM;
    if (cta_row >= N) return;

    const int split_id = (int)blockIdx.y;
    const int k_tiles = K >> 6;
    const int base_tiles = k_tiles / split_k;
    const int rem_tiles = k_tiles - base_tiles * split_k;
    const int tile_start = split_id * base_tiles + (split_id < rem_tiles ? split_id : rem_tiles);
    const int n_tiles = base_tiles + (split_id < rem_tiles ? 1 : 0);
    if (n_tiles <= 0) return;

    if constexpr (B_CONST < 8) {
        const int pad_cols = 8 - B_CONST;
        for (int idx = tid; idx < STAGES * pad_cols * 32; idx += NTH) {
            int rem = idx;
            int stg = rem / (pad_cols * 32);
            rem -= stg * (pad_cols * 32);
            int col = B_CONST + (rem >> 5);
            int h2 = rem & 31;
            reinterpret_cast<uint32_t*>(&X_smem[stg][col][0])[h2] = 0u;
        }
        __syncthreads();
    }

    const int b64_0 = cta_row >> 6;
    auto load_stage = [&](int tile, int stage) {
        if constexpr (BM == 64) {
            size_t t_idx = (size_t)b64_0 * (size_t)k_tiles + (size_t)tile;
            if (tid < 128) {
                cp_async_cg_16(&Q_smem[stage][0][0] + tid * 16, Q + t_idx * 2048u + (size_t)tid * 16u);
            }
            if (tid < 16) {
                cp_async_cg_16(&S_smem[stage][0][0] + tid * 16, S + t_idx * 256u + (size_t)tid * 16u);
            }
        } else {
            int sb_q = tid >> 7;
            int lt_q = tid & 127;
            size_t t_q = ((size_t)b64_0 + (size_t)sb_q) * (size_t)k_tiles + (size_t)tile;
            cp_async_cg_16(&Q_smem[stage][sb_q * 64][0] + lt_q * 16, Q + t_q * 2048u + (size_t)lt_q * 16u);
            if (tid < 32) {
                int sb_s = tid >> 4;
                int lt_s = tid & 15;
                size_t t_s = ((size_t)b64_0 + (size_t)sb_s) * (size_t)k_tiles + (size_t)tile;
                cp_async_cg_16(&S_smem[stage][sb_s * 64][0] + lt_s * 16, S + t_s * 256u + (size_t)lt_s * 16u);
            }
        }
        #pragma unroll
        for (int idx = tid; idx < B_CONST * 8; idx += NTH) {
            int col = idx >> 3;
            int ch = idx & 7;
            int ch_swiz = ch ^ (col & 7);
            const __half* xptr = X_raw_tc + (size_t)col * (size_t)K + (size_t)tile * 64u + (size_t)ch * 8u;
            cp_async_cg_16(&X_smem[stage][col][ch_swiz * 8], xptr);
        }
        cp_async_commit();
    };

    float d[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d[nt][0] = 0.f; d[nt][1] = 0.f; d[nt][2] = 0.f; d[nt][3] = 0.f;
    }

    const int r0 = wm * 16 + groupID;
    const int r1 = r0 + 8;
    const int r0_sw = (r0 >> 2) & 1;
    const int r1_sw = (r1 >> 2) & 1;
    const int col_base = wn * B_PER_WARP;
    const int ld_row = lane & 7;
    const int ld_mat = lane >> 3;

    // Prologue: prime (STAGES - 1) async tiles into the ring buffer
    load_stage(tile_start, 0);
    if constexpr (STAGES == 3) {
        if (n_tiles > 1) {
            load_stage(tile_start + 1, 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    for (int i = 0; i < n_tiles; ++i) {
        const int stage = (STAGES == 3) ? (i % 3) : (i & 1);
        if constexpr (STAGES == 3) {
            if (i + 2 < n_tiles) {
                load_stage(tile_start + i + 2, (i + 2) % 3);
            }
        } else {
            if (i + 1 < n_tiles) {
                load_stage(tile_start + i + 1, stage ^ 1);
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int c_log = s >> 1;
            const int in_off = ((s & 1) << 3) + tid4;
            const int qoff0 = ((c_log ^ r0_sw) << 4) + in_off;
            const int qoff1 = ((c_log ^ r1_sw) << 4) + in_off;

            __half2 sc0 = __half2half2(dev_ue4m3_to_half(S_smem[stage][r0][s]));
            __half2 sc1 = __half2half2(dev_ue4m3_to_half(S_smem[stage][r1][s]));

            __half2 w0_lo = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r0][qoff0]), sc0);
            __half2 w0_hi = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r0][qoff0 + 4]), sc0);
            __half2 w1_lo = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r1][qoff1]), sc1);
            __half2 w1_hi = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r1][qoff1 + 4]), sc1);

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0_lo);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1_lo);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0_hi);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1_hi);

            const int ch_l = (s << 1) + (ld_mat & 1);
            if constexpr (N_TILES == 1) {
                int col_l = col_base + ld_row;
                int ch_sw = ch_l ^ (col_l & 7);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &X_smem[stage][col_l][ch_sw * 8]);
                mma_m16n8k16_f32_f16(d[0][0], d[0][1], d[0][2], d[0][3], a0, a1, a2, a3, b0, b1);
            } else {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; nt += 2) {
                    int col_l = col_base + (nt + (ld_mat >> 1)) * 8 + ld_row;
                    int ch_sw = ch_l ^ (col_l & 7);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &X_smem[stage][col_l][ch_sw * 8]);
                    mma_m16n8k16_f32_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_f32_f16(d[nt + 1][0], d[nt + 1][1], d[nt + 1][2], d[nt + 1][3], a0, a1, a2, a3, b2, b3);
                }
            }
        }

        if (i + 1 < n_tiles) {
            if constexpr (STAGES == 3) {
                if (i + 2 < n_tiles) cp_async_wait<1>();
                else cp_async_wait<0>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    float* Y_dst = Y_out + (size_t)split_id * (size_t)B_CONST * (size_t)N;
    const int grow0 = cta_row + r0;
    const int grow1 = cta_row + r1;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int col0 = col_base + nt * 8 + 2 * tid4;
        int col1 = col0 + 1;
        if (grow0 < N) {
            if (col0 < B_CONST) Y_dst[(size_t)col0 * (size_t)N + (size_t)grow0] = d[nt][0] * gs_plain;
            if (col1 < B_CONST) Y_dst[(size_t)col1 * (size_t)N + (size_t)grow0] = d[nt][1] * gs_plain;
        }
        if (grow1 < N) {
            if (col0 < B_CONST) Y_dst[(size_t)col0 * (size_t)N + (size_t)grow1] = d[nt][2] * gs_plain;
            if (col1 < B_CONST) Y_dst[(size_t)col1 * (size_t)N + (size_t)grow1] = d[nt][3] * gs_plain;
        }
    }
}

// ============================================================================
// Arm 3: Dual-Projection Joint1b x 4/6 Blackwell sm_120a Tensor-Core MMA
//   - Exact batched identity: W X = Z^(0) X_raw + Z^(1) (H_16 X) + M^(1) (1^T X)
//   - Pre-scaled X_raw/X_fwht/X_sum (1-instruction F2FP scale decode inside inner loop!)
//   - 3-stage (or 2-stage) true async cp.async ring buffer (1 __syncthreads/tile)
//   - Register-cached 32-bit GATE words (1 __ldg per 512 K elements, 0 G_smem!)
//   - XOR-swizzled Q_smem & X_smem (0 padding, 0 bank conflicts, 0/0 spills, 0 SHFLs)
//   - Deterministic Split-K via blockIdx.y for full SM saturation across all shapes
// ============================================================================
template <int BM, int B_CONST, int NW_M, int NW_N, int STAGES>
__global__ void __launch_bounds__(NW_M * NW_N * 32) k_gemm_tc_joint1b46(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    const __half* __restrict__ X_raw_tc,
    const __half* __restrict__ X_fwht_tc,
    const float* __restrict__ X_sum,
    float* __restrict__ Y_out,
    float gs_ref,
    int N, int K, int split_k
) {
    static constexpr int NTH = NW_M * NW_N * 32;
    static constexpr int B_ALIGN = (B_CONST < 8) ? 8 : B_CONST;
    static constexpr int B_PER_WARP = B_ALIGN / NW_N;
    static constexpr int N_TILES = B_PER_WARP / 8;
    static_assert(BM == NW_M * 16, "BM must equal NW_M * 16");
    static_assert(B_ALIGN == NW_N * B_PER_WARP && (B_PER_WARP % 8) == 0, "Invalid B tiling");

    __shared__ alignas(16) uint8_t  Q_smem[STAGES][BM][32];
    __shared__ alignas(16) uint8_t  S_smem[STAGES][BM][4];
    __shared__ alignas(16) uint16_t MU_smem[STAGES][BM][4];
    __shared__ alignas(16) uint8_t  G_smem[STAGES][BM >> 1];
    __shared__ alignas(16) __half   X_raw_smem[STAGES][B_ALIGN][64];
    __shared__ alignas(16) __half   X_fwht_smem[STAGES][B_ALIGN][64];
    __shared__ alignas(16) float    X_sum_smem[STAGES][4][B_ALIGN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int wm = warp_id / NW_N;
    const int wn = warp_id - wm * NW_N;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid4 = lane & 3;
    const int cta_row = (int)blockIdx.x * BM;
    if (cta_row >= N) return;

    const int split_id = (int)blockIdx.y;
    const int k_tiles = K >> 6;
    const int base_tiles = k_tiles / split_k;
    const int rem_tiles = k_tiles - base_tiles * split_k;
    const int tile_start = split_id * base_tiles + (split_id < rem_tiles ? split_id : rem_tiles);
    const int n_tiles = base_tiles + (split_id < rem_tiles ? 1 : 0);
    if (n_tiles <= 0) return;

    if constexpr (B_CONST < 8) {
        const int pad_cols = 8 - B_CONST;
        for (int idx = tid; idx < STAGES * pad_cols * 32; idx += NTH) {
            int rem = idx;
            int stg = rem / (pad_cols * 32);
            rem -= stg * (pad_cols * 32);
            int col = B_CONST + (rem >> 5);
            int h2 = rem & 31;
            reinterpret_cast<uint32_t*>(&X_raw_smem[stg][col][0])[h2] = 0u;
            reinterpret_cast<uint32_t*>(&X_fwht_smem[stg][col][0])[h2] = 0u;
        }
        for (int idx = tid; idx < STAGES * 4 * pad_cols; idx += NTH) {
            int rem = idx;
            int stg = rem / (4 * pad_cols);
            rem -= stg * (4 * pad_cols);
            int s = rem / pad_cols;
            int col = B_CONST + (rem - s * pad_cols);
            X_sum_smem[stg][s][col] = 0.0f;
        }
        __syncthreads();
    }

    const int b64_0 = cta_row >> 6;
    auto load_stage = [&](int tile, int stage) {
        if constexpr (BM == 64) {
            size_t t_idx = (size_t)b64_0 * (size_t)k_tiles + (size_t)tile;
            if (tid < 128) {
                cp_async_cg_16(&Q_smem[stage][0][0] + tid * 16, Q + t_idx * 2048u + (size_t)tid * 16u);
            }
            if (tid < 16) {
                cp_async_cg_16(&S_smem[stage][0][0] + tid * 16, S + t_idx * 256u + (size_t)tid * 16u);
            }
            if (tid < 32) {
                cp_async_cg_16(reinterpret_cast<uint8_t*>(&MU_smem[stage][0][0]) + tid * 16,
                               reinterpret_cast<const uint8_t*>(MU_FP16) + t_idx * 512u + (size_t)tid * 16u);
            }
            if (tid < 2) {
                cp_async_ca_16(&G_smem[stage][tid * 16], GATE_BITS + t_idx * 32u + (size_t)tid * 16u);
            }
        } else {
            int sb_q = tid >> 7;
            int lt_q = tid & 127;
            size_t t_q = ((size_t)b64_0 + (size_t)sb_q) * (size_t)k_tiles + (size_t)tile;
            cp_async_cg_16(&Q_smem[stage][sb_q * 64][0] + lt_q * 16, Q + t_q * 2048u + (size_t)lt_q * 16u);
            if (tid < 32) {
                int sb_s = tid >> 4;
                int lt_s = tid & 15;
                size_t t_s = ((size_t)b64_0 + (size_t)sb_s) * (size_t)k_tiles + (size_t)tile;
                cp_async_cg_16(&S_smem[stage][sb_s * 64][0] + lt_s * 16, S + t_s * 256u + (size_t)lt_s * 16u);
            }
            if (tid < 64) {
                int sb_m = tid >> 5;
                int lt_m = tid & 31;
                size_t t_m = ((size_t)b64_0 + (size_t)sb_m) * (size_t)k_tiles + (size_t)tile;
                cp_async_cg_16(reinterpret_cast<uint8_t*>(&MU_smem[stage][sb_m * 64][0]) + lt_m * 16,
                               reinterpret_cast<const uint8_t*>(MU_FP16) + t_m * 512u + (size_t)lt_m * 16u);
            }
            if (tid < 4) {
                int sb_g = tid >> 1;
                int lt_g = tid & 1;
                size_t t_g = ((size_t)b64_0 + (size_t)sb_g) * (size_t)k_tiles + (size_t)tile;
                cp_async_ca_16(&G_smem[stage][sb_g * 32 + lt_g * 16], GATE_BITS + t_g * 32u + (size_t)lt_g * 16u);
            }
        }
        // X_raw & X_fwht: B_CONST rows x 64 halfs (16B XOR-swizzled)
        #pragma unroll
        for (int idx = tid; idx < B_CONST * 8; idx += NTH) {
            int col = idx >> 3;
            int ch = idx & 7;
            int ch_swiz = ch ^ (col & 7);
            size_t off = (size_t)col * (size_t)K + (size_t)tile * 64u + (size_t)ch * 8u;
            cp_async_cg_16(&X_raw_smem[stage][col][ch_swiz * 8], X_raw_tc + off);
            cp_async_cg_16(&X_fwht_smem[stage][col][ch_swiz * 8], X_fwht_tc + off);
        }
        // X_sum: 4 * B_CONST floats (true async 16B when B>=4, 4B when B<4)
        if constexpr (B_CONST >= 4) {
            constexpr int chunks_per_row = B_CONST >> 2;
            constexpr int total_chunks = 4 * chunks_per_row;
            #pragma unroll
            for (int idx = tid; idx < total_chunks; idx += NTH) {
                int s = idx / chunks_per_row;
                int ch = idx - s * chunks_per_row;
                const float* xs_ptr = X_sum + (size_t)(tile * 4 + s) * (size_t)B_CONST + (size_t)(ch << 2);
                cp_async_ca_16(&X_sum_smem[stage][s][ch << 2], xs_ptr);
            }
        } else {
            constexpr int total_xs = 4 * B_CONST;
            if (tid < total_xs) {
                int s = tid / B_CONST;
                int col = tid - s * B_CONST;
                cp_async_ca_4(&X_sum_smem[stage][s][col], X_sum + (size_t)(tile * 4 + s) * (size_t)B_CONST + (size_t)col);
            }
        }
        cp_async_commit();
    };

    float d[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d[nt][0] = 0.f; d[nt][1] = 0.f; d[nt][2] = 0.f; d[nt][3] = 0.f;
    }

    const int r0 = wm * 16 + groupID;
    const int r1 = r0 + 8;
    const int r0_sw = (r0 >> 2) & 1;
    const int r1_sw = (r1 >> 2) & 1;
    const int col_base = wn * B_PER_WARP;
    const int grow0 = cta_row + r0;
    const int grow1 = cta_row + r1;
    const int ld_row = lane & 7;
    const int ld_mat = lane >> 3;

    load_stage(tile_start, 0);
    if constexpr (STAGES == 3) {
        if (n_tiles > 1) {
            load_stage(tile_start + 1, 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    for (int i = 0; i < n_tiles; ++i) {
        const int tile = tile_start + i;
        const int stage = (STAGES == 3) ? (i % 3) : (i & 1);
        if constexpr (STAGES == 3) {
            if (i + 2 < n_tiles) {
                load_stage(tile + 2, (i + 2) % 3);
            }
        } else {
            if (i + 1 < n_tiles) {
                load_stage(tile + 1, stage ^ 1);
            }
        }

        const uint32_t g0_nib = (G_smem[stage][r0 >> 1] >> ((r0 & 1) << 2)) & 0xFu;
        const uint32_t g1_nib = (G_smem[stage][r1 >> 1] >> ((r1 & 1) << 2)) & 0xFu;

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const bool gate0 = ((g0_nib >> s) & 1u) != 0u;
            const bool gate1 = ((g1_nib >> s) & 1u) != 0u;

            const int c_log = s >> 1;
            const int in_off = ((s & 1) << 3) + tid4;
            const int qoff0 = ((c_log ^ r0_sw) << 4) + in_off;
            const int qoff1 = ((c_log ^ r1_sw) << 4) + in_off;

            __half2 sc0 = __half2half2(dev_ue4m3_to_half(S_smem[stage][r0][s]));
            __half2 sc1 = __half2half2(dev_ue4m3_to_half(S_smem[stage][r1][s]));

            __half2 w0_lo = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r0][qoff0]), sc0);
            __half2 w0_hi = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r0][qoff0 + 4]), sc0);
            __half2 w1_lo = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r1][qoff1]), sc1);
            __half2 w1_hi = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r1][qoff1 + 4]), sc1);

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0_lo);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1_lo);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0_hi);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1_hi);

            const int ch_l = (s << 1) + (ld_mat & 1);

            uint32_t any_raw = __any_sync(0xffffffffu, (!gate0) || (!gate1));
            uint32_t any_fwht = __any_sync(0xffffffffu, gate0 || gate1);

            if (any_raw) {
                uint32_t ar0 = gate0 ? 0u : a0;
                uint32_t ar1 = gate1 ? 0u : a1;
                uint32_t ar2 = gate0 ? 0u : a2;
                uint32_t ar3 = gate1 ? 0u : a3;
                if constexpr (N_TILES == 1) {
                    int col_l = col_base + ld_row;
                    int ch_sw = ch_l ^ (col_l & 7);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &X_raw_smem[stage][col_l][ch_sw * 8]);
                    mma_m16n8k16_f32_f16(d[0][0], d[0][1], d[0][2], d[0][3], ar0, ar1, ar2, ar3, b0, b1);
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; nt += 2) {
                        int col_l = col_base + (nt + (ld_mat >> 1)) * 8 + ld_row;
                        int ch_sw = ch_l ^ (col_l & 7);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &X_raw_smem[stage][col_l][ch_sw * 8]);
                        mma_m16n8k16_f32_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], ar0, ar1, ar2, ar3, b0, b1);
                        mma_m16n8k16_f32_f16(d[nt + 1][0], d[nt + 1][1], d[nt + 1][2], d[nt + 1][3], ar0, ar1, ar2, ar3, b2, b3);
                    }
                }
            }
            if (any_fwht) {
                uint32_t af0 = gate0 ? a0 : 0u;
                uint32_t af1 = gate1 ? a1 : 0u;
                uint32_t af2 = gate0 ? a2 : 0u;
                uint32_t af3 = gate1 ? a3 : 0u;
                float mu0 = gate0 ? dev_fp16_to_float(MU_smem[stage][r0][s]) : 0.0f;
                float mu1 = gate1 ? dev_fp16_to_float(MU_smem[stage][r1][s]) : 0.0f;
                if constexpr (N_TILES == 1) {
                    int col_l = col_base + ld_row;
                    int ch_sw = ch_l ^ (col_l & 7);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &X_fwht_smem[stage][col_l][ch_sw * 8]);
                    mma_m16n8k16_f32_f16(d[0][0], d[0][1], d[0][2], d[0][3], af0, af1, af2, af3, b0, b1);
                    int col0 = col_base + 2 * tid4;
                    float2 xs = *reinterpret_cast<const float2*>(&X_sum_smem[stage][s][col0]);
                    d[0][0] = fmaf(mu0, xs.x, d[0][0]);
                    d[0][1] = fmaf(mu0, xs.y, d[0][1]);
                    d[0][2] = fmaf(mu1, xs.x, d[0][2]);
                    d[0][3] = fmaf(mu1, xs.y, d[0][3]);
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; nt += 2) {
                        int col_l = col_base + (nt + (ld_mat >> 1)) * 8 + ld_row;
                        int ch_sw = ch_l ^ (col_l & 7);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, &X_fwht_smem[stage][col_l][ch_sw * 8]);
                        mma_m16n8k16_f32_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], af0, af1, af2, af3, b0, b1);
                        mma_m16n8k16_f32_f16(d[nt + 1][0], d[nt + 1][1], d[nt + 1][2], d[nt + 1][3], af0, af1, af2, af3, b2, b3);
                        int col0 = col_base + nt * 8 + 2 * tid4;
                        float2 xs0 = *reinterpret_cast<const float2*>(&X_sum_smem[stage][s][col0]);
                        d[nt][0] = fmaf(mu0, xs0.x, d[nt][0]);
                        d[nt][1] = fmaf(mu0, xs0.y, d[nt][1]);
                        d[nt][2] = fmaf(mu1, xs0.x, d[nt][2]);
                        d[nt][3] = fmaf(mu1, xs0.y, d[nt][3]);
                        float2 xs1 = *reinterpret_cast<const float2*>(&X_sum_smem[stage][s][col0 + 8]);
                        d[nt + 1][0] = fmaf(mu0, xs1.x, d[nt + 1][0]);
                        d[nt + 1][1] = fmaf(mu0, xs1.y, d[nt + 1][1]);
                        d[nt + 1][2] = fmaf(mu1, xs1.x, d[nt + 1][2]);
                        d[nt + 1][3] = fmaf(mu1, xs1.y, d[nt + 1][3]);
                    }
                }
            }
        }

        if (i + 1 < n_tiles) {
            if constexpr (STAGES == 3) {
                if (i + 2 < n_tiles) cp_async_wait<1>();
                else cp_async_wait<0>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    float* Y_dst = Y_out + (size_t)split_id * (size_t)B_CONST * (size_t)N;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int col0 = col_base + nt * 8 + 2 * tid4;
        int col1 = col0 + 1;
        if (grow0 < N) {
            if (col0 < B_CONST) Y_dst[(size_t)col0 * (size_t)N + (size_t)grow0] = d[nt][0] * gs_ref;
            if (col1 < B_CONST) Y_dst[(size_t)col1 * (size_t)N + (size_t)grow0] = d[nt][1] * gs_ref;
        }
        if (grow1 < N) {
            if (col0 < B_CONST) Y_dst[(size_t)col0 * (size_t)N + (size_t)grow1] = d[nt][2] * gs_ref;
            if (col1 < B_CONST) Y_dst[(size_t)col1 * (size_t)N + (size_t)grow1] = d[nt][3] * gs_ref;
        }
    }
}

// ============================================================================
// Arm 4: Persistent Fused LM-Head + Top-2 + GPU-Resident Hone-X 24B Epilogue
//   - Deterministic lowest-index tie-breaking (matches Lean `leEntry` & `mergeTop2`)
//   - Monotonic non-finite (NaN / +Inf / -Inf) corruption propagation
//   - SMEM-resident running Top-2 + unioned scratch -> ZERO extra K-loop regs!
//   - ZERO global logit writes, ZERO host-device sync, ZERO W=2048 ring buffer!
// ============================================================================
struct alignas(16) Top2Dev {
    float v1;
    int   i1;
    float v2;
    int   i2;
    uint32_t bad;
    uint32_t _pad[3];
};

__device__ __forceinline__ Top2Dev top2_empty() {
    Top2Dev t;
    t.v1 = -3.402823466e+38f;
    t.i1 = 0x7fffffff;
    t.v2 = -3.402823466e+38f;
    t.i2 = 0x7fffffff;
    t.bad = 0u;
    t._pad[0] = 0u; t._pad[1] = 0u; t._pad[2] = 0u;
    return t;
}

__device__ __forceinline__ bool top2_beats(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void top2_insert(Top2Dev& t, float v, int idx) {
    if (!isfinite(v)) {
        t.bad = 1u;
        return;
    }
    if (top2_beats(v, idx, t.v1, t.i1)) {
        t.v2 = t.v1; t.i2 = t.i1;
        t.v1 = v;    t.i1 = idx;
    } else if (top2_beats(v, idx, t.v2, t.i2)) {
        t.v2 = v;    t.i2 = idx;
    }
}

__device__ __forceinline__ Top2Dev top2_merge(Top2Dev a, Top2Dev b) {
    Top2Dev r;
    r.bad = a.bad | b.bad;
    r._pad[0] = 0u; r._pad[1] = 0u; r._pad[2] = 0u;
    if (top2_beats(a.v1, a.i1, b.v1, b.i1)) {
        r.v1 = a.v1; r.i1 = a.i1;
        if (top2_beats(a.v2, a.i2, b.v1, b.i1)) {
            r.v2 = a.v2; r.i2 = a.i2;
        } else {
            r.v2 = b.v1; r.i2 = b.i1;
        }
    } else {
        r.v1 = b.v1; r.i1 = b.i1;
        if (top2_beats(b.v2, b.i2, a.v1, a.i1)) {
            r.v2 = b.v2; r.i2 = b.i2;
        } else {
            r.v2 = a.v1; r.i2 = a.i1;
        }
    }
    return r;
}

__device__ __forceinline__ Top2Dev top2_ldcg(const Top2Dev* ptr) {
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    uint4 a = __ldcg(p4);
    uint4 b = __ldcg(p4 + 1);
    Top2Dev r;
    r.v1 = __uint_as_float(a.x);
    r.i1 = (int)a.y;
    r.v2 = __uint_as_float(a.z);
    r.i2 = (int)a.w;
    r.bad = b.x;
    r._pad[0] = b.y; r._pad[1] = b.z; r._pad[2] = b.w;
    return r;
}

__device__ __forceinline__ Top2Dev top2_shfl_xor(Top2Dev t, int offset) {
    Top2Dev o;
    o.v1  = __shfl_xor_sync(0xffffffffu, t.v1, offset);
    o.i1  = __shfl_xor_sync(0xffffffffu, t.i1, offset);
    o.v2  = __shfl_xor_sync(0xffffffffu, t.v2, offset);
    o.i2  = __shfl_xor_sync(0xffffffffu, t.i2, offset);
    o.bad = __shfl_xor_sync(0xffffffffu, t.bad, offset);
    o._pad[0] = 0u; o._pad[1] = 0u; o._pad[2] = 0u;
    return o;
}

// Arm 4 (B = 1): Persistent SIMT Dual-Projection LM-Head + Top-2 + Hone-X 24B Epilogue
__global__ void __launch_bounds__(128) k_lmhead_simt_top2_honex_b1(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    const __half* __restrict__ X_raw_h2,
    const __half* __restrict__ X_fwht_h2,
    const float* __restrict__ X_sum,
    Top2Dev* __restrict__ ws_top2,
    unsigned int* __restrict__ d_done_cnt,
    HoneX24StateDev* __restrict__ d_states,
    HoneX24ConfigDev cfg,
    uint8_t* __restrict__ d_esc,
    float* __restrict__ d_margin,
    int* __restrict__ d_top1_idx,
    int* __restrict__ d_top2_idx,
    uint8_t* __restrict__ d_nonfinite,
    float gs_raw_46,
    float gs_mc_46,
    int N, int K,
    int corrupt_row,
    float corrupt_val
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int K_b = K >> 4;
    int n_pairs = K_b >> 1;
    const uint4* X_raw_u4 = reinterpret_cast<const uint4*>(X_raw_h2);
    const uint4* X_fwht_u4 = reinterpret_cast<const uint4*>(X_fwht_h2);

    __shared__ Top2Dev s_warp[4];
    if (lane == 0) s_warp[warp_id] = top2_empty();
    __syncthreads();

    int total_warps = (int)gridDim.x * 4;
    for (int row = (int)blockIdx.x * 4 + warp_id; row < N; row += total_warps) {
        const uint4* Q_row = reinterpret_cast<const uint4*>(Q + (size_t)row * (size_t)(K >> 1));
        const uint16_t* S_row = reinterpret_cast<const uint16_t*>(S + (size_t)row * (size_t)K_b);
        const uint32_t* MU_row = reinterpret_cast<const uint32_t*>(MU_FP16 + (size_t)row * (size_t)K_b);
        const uint64_t* GATE_row64 = reinterpret_cast<const uint64_t*>(GATE_BITS + (size_t)row * (size_t)(K_b >> 3));

        float acc[1] = {0.0f};
        #pragma unroll 4
        for (int pair = lane; pair < n_pairs; pair += 32) {
            uint4 qv = Q_row[pair];
            uint16_t sv = S_row[pair];
            uint32_t muv = MU_row[pair];
            uint64_t g64 = __ldg(GATE_row64 + (pair >> 5));
            bool gate0 = ((g64 >> (2 * lane)) & 1ULL) != 0ULL;
            bool gate1 = ((g64 >> (2 * lane + 1)) & 1ULL) != 0ULL;
            float sc0 = dev_ue4m3_to_float((uint8_t)(sv & 0xFFu)) * (gate0 ? gs_mc_46 : gs_raw_46);
            float sc1 = dev_ue4m3_to_float((uint8_t)(sv >> 8)) * (gate1 ? gs_mc_46 : gs_raw_46);
            float mu0 = gate0 ? dev_fp16_to_float((uint16_t)(muv & 0xFFFFu)) : 0.0f;
            float mu1 = gate1 ? dev_fp16_to_float((uint16_t)(muv >> 16)) : 0.0f;
            int b0 = pair << 1;
            accum_block16_dualproj_tile<1>(qv.x, qv.y, sc0, mu0, gate0, X_raw_u4, X_fwht_u4, X_sum, b0, 1, 0, acc);
            accum_block16_dualproj_tile<1>(qv.z, qv.w, sc1, mu1, gate1, X_raw_u4, X_fwht_u4, X_sum, b0 + 1, 1, 0, acc);
        }
        warp_reduce_sum_b<1>(acc);
        if (lane == 0) {
            float logit = (row == corrupt_row) ? corrupt_val : acc[0];
            Top2Dev loc = s_warp[warp_id];
            top2_insert(loc, logit, row);
            s_warp[warp_id] = loc;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        Top2Dev cta = top2_merge(top2_merge(s_warp[0], s_warp[1]), top2_merge(s_warp[2], s_warp[3]));
        ws_top2[blockIdx.x] = cta;
        __threadfence();
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> done_ref(*d_done_cnt);
        unsigned int finished = done_ref.fetch_add(1u, cuda::memory_order_acq_rel) + 1u;
        if (finished == gridDim.x) {
            done_ref.store(0u, cuda::memory_order_relaxed);
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
            Top2Dev fin = top2_empty();
            for (unsigned int c = 0; c < gridDim.x; ++c) {
                fin = top2_merge(fin, top2_ldcg(&ws_top2[c]));
            }
            HoneX24StateDev st = d_states[0];
            float m_out = 0.0f;
            uint8_t nf_out = 0u;
            uint8_t esc = honex24_epilogue_apply(st, cfg, fin.v1, fin.v2, fin.bad, m_out, nf_out);
            d_states[0] = st;
            d_esc[0] = esc;
            d_margin[0] = m_out;
            d_top1_idx[0] = fin.i1;
            d_top2_idx[0] = fin.i2;
            d_nonfinite[0] = nf_out;
        }
    }
}

// Arm 4 (B in {8, 16, 32}): Persistent Tensor-Core Dual-Projection LM-Head + Top-2 + Hone-X 24B
//   - Exact same 3-stage BM=64/128 XOR-swizzled inner loop as bare Arm 3
//   - Persistent s_cta_top2[B_CONST] (<= 1 KB) + unioned warp_top2 -> ZERO extra K-loop regs!
template <int BM, int B_CONST, int STAGES>
__global__ void __launch_bounds__(BM * 2) k_lmhead_tc_top2_honex(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ S,
    const uint16_t* __restrict__ MU_FP16,
    const uint8_t* __restrict__ GATE_BITS,
    const __half* __restrict__ X_raw_tc,
    const __half* __restrict__ X_fwht_tc,
    const float* __restrict__ X_sum,
    Top2Dev* __restrict__ ws_top2,
    unsigned int* __restrict__ d_done_cnt,
    HoneX24StateDev* __restrict__ d_states,
    HoneX24ConfigDev cfg,
    uint8_t* __restrict__ d_esc,
    float* __restrict__ d_margin,
    int* __restrict__ d_top1_idx,
    int* __restrict__ d_top2_idx,
    uint8_t* __restrict__ d_nonfinite,
    float gs_ref,
    int N, int K,
    int corrupt_row,
    int corrupt_seq,
    float corrupt_val
) {
    static constexpr int NW = BM / 16;
    static constexpr int NTH = NW * 32;
    static constexpr int N_TILES = B_CONST / 8;

    __shared__ alignas(16) uint8_t  Q_smem[STAGES][BM][32];
    __shared__ alignas(16) uint8_t  S_smem[STAGES][BM][4];
    __shared__ alignas(16) uint16_t MU_smem[STAGES][BM][4];
    __shared__ alignas(16) uint8_t  G_smem[STAGES][BM >> 1];
    __shared__ alignas(16) __half   X_raw_smem[STAGES][B_CONST][64];
    __shared__ alignas(16) __half   X_fwht_smem[STAGES][B_CONST][64];
    __shared__ alignas(16) float    X_sum_smem[STAGES][4][B_CONST];
    __shared__ alignas(16) Top2Dev  s_warp_top2[NW][B_CONST];
    __shared__ unsigned int s_is_last_cta;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tid4 = lane & 3;
    const int k_tiles = K >> 6;
    const int num_row_tiles = (N + BM - 1) / BM;

    const int r0 = warp_id * 16 + groupID;
    const int r1 = r0 + 8;
    const int r0_sw = (r0 >> 2) & 1;
    const int r1_sw = (r1 >> 2) & 1;
    const int ld_row = lane & 7;
    const int ld_mat = lane >> 3;

    for (int idx = tid; idx < NW * B_CONST; idx += NTH) {
        int w = idx / B_CONST;
        int c = idx - w * B_CONST;
        s_warp_top2[w][c] = top2_empty();
    }
    __syncthreads();

    for (int rtile = (int)blockIdx.x; rtile < num_row_tiles; rtile += (int)gridDim.x) {
        if (rtile != (int)blockIdx.x) {
            __syncthreads();
        }
        const int cta_row = rtile * BM;
        const int b64_0 = cta_row >> 6;
        const int grow0 = cta_row + r0;
        const int grow1 = cta_row + r1;

        auto load_stage = [&](int tile, int stage) {
            if constexpr (BM == 64) {
                size_t t_idx = (size_t)b64_0 * (size_t)k_tiles + (size_t)tile;
                cp_async_cg_16(&Q_smem[stage][0][0] + tid * 16, Q + t_idx * 2048u + (size_t)tid * 16u);
                if (tid < 16) {
                    cp_async_cg_16(&S_smem[stage][0][0] + tid * 16, S + t_idx * 256u + (size_t)tid * 16u);
                }
                if (tid < 32) {
                    cp_async_cg_16(reinterpret_cast<uint8_t*>(&MU_smem[stage][0][0]) + tid * 16,
                                   reinterpret_cast<const uint8_t*>(MU_FP16) + t_idx * 512u + (size_t)tid * 16u);
                }
                if (tid < 2) {
                    cp_async_ca_16(&G_smem[stage][tid * 16], GATE_BITS + t_idx * 32u + (size_t)tid * 16u);
                }
            } else {
                int sb_q = tid >> 7;
                int lt_q = tid & 127;
                size_t t_q = ((size_t)b64_0 + (size_t)sb_q) * (size_t)k_tiles + (size_t)tile;
                cp_async_cg_16(&Q_smem[stage][sb_q * 64][0] + lt_q * 16, Q + t_q * 2048u + (size_t)lt_q * 16u);
                if (tid < 32) {
                    int sb_s = tid >> 4;
                    int lt_s = tid & 15;
                    size_t t_s = ((size_t)b64_0 + (size_t)sb_s) * (size_t)k_tiles + (size_t)tile;
                    cp_async_cg_16(&S_smem[stage][sb_s * 64][0] + lt_s * 16, S + t_s * 256u + (size_t)lt_s * 16u);
                }
                if (tid < 64) {
                    int sb_m = tid >> 5;
                    int lt_m = tid & 31;
                    size_t t_m = ((size_t)b64_0 + (size_t)sb_m) * (size_t)k_tiles + (size_t)tile;
                    cp_async_cg_16(reinterpret_cast<uint8_t*>(&MU_smem[stage][sb_m * 64][0]) + lt_m * 16,
                                   reinterpret_cast<const uint8_t*>(MU_FP16) + t_m * 512u + (size_t)lt_m * 16u);
                }
                if (tid < 4) {
                    int sb_g = tid >> 1;
                    int lt_g = tid & 1;
                    size_t t_g = ((size_t)b64_0 + (size_t)sb_g) * (size_t)k_tiles + (size_t)tile;
                    cp_async_ca_16(&G_smem[stage][sb_g * 32 + lt_g * 16], GATE_BITS + t_g * 32u + (size_t)lt_g * 16u);
                }
            }
            #pragma unroll
            for (int idx = tid; idx < B_CONST * 8; idx += NTH) {
                int col = idx >> 3;
                int ch = idx & 7;
                int ch_swiz = ch ^ (col & 7);
                size_t off = (size_t)col * (size_t)K + (size_t)tile * 64u + (size_t)ch * 8u;
                cp_async_cg_16(&X_raw_smem[stage][col][ch_swiz * 8], X_raw_tc + off);
                cp_async_cg_16(&X_fwht_smem[stage][col][ch_swiz * 8], X_fwht_tc + off);
            }
            {
                constexpr int chunks_per_row = B_CONST >> 2;
                constexpr int total_chunks = 4 * chunks_per_row;
                #pragma unroll
                for (int idx = tid; idx < total_chunks; idx += NTH) {
                    int s = idx / chunks_per_row;
                    int ch = idx - s * chunks_per_row;
                    const float* xs_ptr = X_sum + (size_t)(tile * 4 + s) * (size_t)B_CONST + (size_t)(ch << 2);
                    cp_async_ca_16(&X_sum_smem[stage][s][ch << 2], xs_ptr);
                }
            }
            cp_async_commit();
        };

        float d[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            d[nt][0] = 0.f; d[nt][1] = 0.f; d[nt][2] = 0.f; d[nt][3] = 0.f;
        }

        load_stage(0, 0);
        if constexpr (STAGES == 3) {
            if (k_tiles > 1) {
                load_stage(1, 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        for (int tile = 0; tile < k_tiles; ++tile) {
            const int stage = (STAGES == 3) ? (tile % 3) : (tile & 1);
            if constexpr (STAGES == 3) {
                if (tile + 2 < k_tiles) {
                    load_stage(tile + 2, (tile + 2) % 3);
                }
            } else {
                if (tile + 1 < k_tiles) {
                    load_stage(tile + 1, stage ^ 1);
                }
            }

            const uint32_t g0_nib = (G_smem[stage][r0 >> 1] >> ((r0 & 1) << 2)) & 0xFu;
            const uint32_t g1_nib = (G_smem[stage][r1 >> 1] >> ((r1 & 1) << 2)) & 0xFu;

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const bool gate0 = ((g0_nib >> s) & 1u) != 0u;
                const bool gate1 = ((g1_nib >> s) & 1u) != 0u;

                const int c_log = s >> 1;
                const int in_off = ((s & 1) << 3) + tid4;
                const int qoff0 = ((c_log ^ r0_sw) << 4) + in_off;
                const int qoff1 = ((c_log ^ r1_sw) << 4) + in_off;

                __half2 sc0 = __half2half2(dev_ue4m3_to_half(S_smem[stage][r0][s]));
                __half2 sc1 = __half2half2(dev_ue4m3_to_half(S_smem[stage][r1][s]));

                __half2 w0_lo = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r0][qoff0]), sc0);
                __half2 w0_hi = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r0][qoff0 + 4]), sc0);
                __half2 w1_lo = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r1][qoff1]), sc1);
                __half2 w1_hi = __hmul2(dev_unpack_e2m1x2_h2(Q_smem[stage][r1][qoff1 + 4]), sc1);

                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&w0_lo);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&w1_lo);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&w0_hi);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&w1_hi);

                const int ch_l = (s << 1) + (ld_mat & 1);

                uint32_t any_raw = __any_sync(0xffffffffu, (!gate0) || (!gate1));
                uint32_t any_fwht = __any_sync(0xffffffffu, gate0 || gate1);

                if (any_raw) {
                    uint32_t ar0 = gate0 ? 0u : a0;
                    uint32_t ar1 = gate1 ? 0u : a1;
                    uint32_t ar2 = gate0 ? 0u : a2;
                    uint32_t ar3 = gate1 ? 0u : a3;
                    if constexpr (N_TILES == 1) {
                        int col_l = ld_row;
                        int ch_sw = ch_l ^ (col_l & 7);
                        uint32_t b0, b1;
                        ldmatrix_x2(b0, b1, &X_raw_smem[stage][col_l][ch_sw * 8]);
                        mma_m16n8k16_f32_f16(d[0][0], d[0][1], d[0][2], d[0][3], ar0, ar1, ar2, ar3, b0, b1);
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; nt += 2) {
                            int col_l = (nt + (ld_mat >> 1)) * 8 + ld_row;
                            int ch_sw = ch_l ^ (col_l & 7);
                            uint32_t b0, b1, b2, b3;
                            ldmatrix_x4(b0, b1, b2, b3, &X_raw_smem[stage][col_l][ch_sw * 8]);
                            mma_m16n8k16_f32_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], ar0, ar1, ar2, ar3, b0, b1);
                            mma_m16n8k16_f32_f16(d[nt + 1][0], d[nt + 1][1], d[nt + 1][2], d[nt + 1][3], ar0, ar1, ar2, ar3, b2, b3);
                        }
                    }
                }
                if (any_fwht) {
                    uint32_t af0 = gate0 ? a0 : 0u;
                    uint32_t af1 = gate1 ? a1 : 0u;
                    uint32_t af2 = gate0 ? a2 : 0u;
                    uint32_t af3 = gate1 ? a3 : 0u;
                    float mu0 = gate0 ? dev_fp16_to_float(MU_smem[stage][r0][s]) : 0.0f;
                    float mu1 = gate1 ? dev_fp16_to_float(MU_smem[stage][r1][s]) : 0.0f;
                    if constexpr (N_TILES == 1) {
                        int col_l = ld_row;
                        int ch_sw = ch_l ^ (col_l & 7);
                        uint32_t b0, b1;
                        ldmatrix_x2(b0, b1, &X_fwht_smem[stage][col_l][ch_sw * 8]);
                        mma_m16n8k16_f32_f16(d[0][0], d[0][1], d[0][2], d[0][3], af0, af1, af2, af3, b0, b1);
                        int col0 = 2 * tid4;
                        float2 xs = *reinterpret_cast<const float2*>(&X_sum_smem[stage][s][col0]);
                        d[0][0] = fmaf(mu0, xs.x, d[0][0]);
                        d[0][1] = fmaf(mu0, xs.y, d[0][1]);
                        d[0][2] = fmaf(mu1, xs.x, d[0][2]);
                        d[0][3] = fmaf(mu1, xs.y, d[0][3]);
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; nt += 2) {
                            int col_l = (nt + (ld_mat >> 1)) * 8 + ld_row;
                            int ch_sw = ch_l ^ (col_l & 7);
                            uint32_t b0, b1, b2, b3;
                            ldmatrix_x4(b0, b1, b2, b3, &X_fwht_smem[stage][col_l][ch_sw * 8]);
                            mma_m16n8k16_f32_f16(d[nt][0], d[nt][1], d[nt][2], d[nt][3], af0, af1, af2, af3, b0, b1);
                            mma_m16n8k16_f32_f16(d[nt + 1][0], d[nt + 1][1], d[nt + 1][2], d[nt + 1][3], af0, af1, af2, af3, b2, b3);
                            int col0 = nt * 8 + 2 * tid4;
                            float2 xs0 = *reinterpret_cast<const float2*>(&X_sum_smem[stage][s][col0]);
                            d[nt][0] = fmaf(mu0, xs0.x, d[nt][0]);
                            d[nt][1] = fmaf(mu0, xs0.y, d[nt][1]);
                            d[nt][2] = fmaf(mu1, xs0.x, d[nt][2]);
                            d[nt][3] = fmaf(mu1, xs0.y, d[nt][3]);
                            float2 xs1 = *reinterpret_cast<const float2*>(&X_sum_smem[stage][s][col0 + 8]);
                            d[nt + 1][0] = fmaf(mu0, xs1.x, d[nt + 1][0]);
                            d[nt + 1][1] = fmaf(mu0, xs1.y, d[nt + 1][1]);
                            d[nt + 1][2] = fmaf(mu1, xs1.x, d[nt + 1][2]);
                            d[nt + 1][3] = fmaf(mu1, xs1.y, d[nt + 1][3]);
                        }
                    }
                }
            }

            if (tile + 1 < k_tiles) {
                if constexpr (STAGES == 3) {
                    if (tile + 2 < k_tiles) cp_async_wait<1>();
                    else cp_async_wait<0>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
            }
        }

        // Per-warp Top-2 merge directly into private s_warp_top2[warp_id][col]: ZERO extra syncs!
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int col0 = nt * 8 + 2 * tid4;
            int col1 = col0 + 1;
            {
                Top2Dev t = top2_empty();
                if (grow0 < N) {
                    float v0 = (grow0 == corrupt_row && col0 == corrupt_seq) ? corrupt_val : (d[nt][0] * gs_ref);
                    top2_insert(t, v0, grow0);
                }
                if (grow1 < N) {
                    float v2 = (grow1 == corrupt_row && col0 == corrupt_seq) ? corrupt_val : (d[nt][2] * gs_ref);
                    top2_insert(t, v2, grow1);
                }
                t = top2_merge(t, top2_shfl_xor(t, 16));
                t = top2_merge(t, top2_shfl_xor(t, 8));
                t = top2_merge(t, top2_shfl_xor(t, 4));
                if (groupID == 0) s_warp_top2[warp_id][col0] = top2_merge(s_warp_top2[warp_id][col0], t);
            }
            {
                Top2Dev t = top2_empty();
                if (grow0 < N) {
                    float v1 = (grow0 == corrupt_row && col1 == corrupt_seq) ? corrupt_val : (d[nt][1] * gs_ref);
                    top2_insert(t, v1, grow0);
                }
                if (grow1 < N) {
                    float v3 = (grow1 == corrupt_row && col1 == corrupt_seq) ? corrupt_val : (d[nt][3] * gs_ref);
                    top2_insert(t, v3, grow1);
                }
                t = top2_merge(t, top2_shfl_xor(t, 16));
                t = top2_merge(t, top2_shfl_xor(t, 8));
                t = top2_merge(t, top2_shfl_xor(t, 4));
                if (groupID == 0) s_warp_top2[warp_id][col1] = top2_merge(s_warp_top2[warp_id][col1], t);
            }
        }
    }

    // Merge all NW warps ONCE at end of kernel -> write CTA partial Top-2 to ws_top2!
    __syncthreads();
    if (tid < B_CONST) {
        Top2Dev acc = s_warp_top2[0][tid];
        #pragma unroll
        for (int w = 1; w < NW; ++w) {
            acc = top2_merge(acc, s_warp_top2[w][tid]);
        }
        ws_top2[(size_t)blockIdx.x * (size_t)B_CONST + (size_t)tid] = acc;
    }
    __threadfence();
    __syncthreads();

    // Single last-CTA barrier -> GPU-resident Hone-X 24B register update for all B sequences!
    if (tid == 0) {
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> done_ref(*d_done_cnt);
        unsigned int finished = done_ref.fetch_add(1u, cuda::memory_order_acq_rel) + 1u;
        if (finished == gridDim.x) {
            done_ref.store(0u, cuda::memory_order_relaxed);
            s_is_last_cta = 1u;
        } else {
            s_is_last_cta = 0u;
        }
    }
    __syncthreads();

    if (s_is_last_cta != 0u && tid < B_CONST) {
        cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
        Top2Dev fin = top2_empty();
        for (unsigned int c = 0; c < gridDim.x; ++c) {
            fin = top2_merge(fin, top2_ldcg(&ws_top2[(size_t)c * (size_t)B_CONST + (size_t)tid]));
        }
        HoneX24StateDev st = d_states[tid];
        float m_out = 0.0f;
        uint8_t nf_out = 0u;
        uint8_t esc = honex24_epilogue_apply(st, cfg, fin.v1, fin.v2, fin.bad, m_out, nf_out);
        d_states[tid] = st;
        d_esc[tid] = esc;
        d_margin[tid] = m_out;
        d_top1_idx[tid] = fin.i1;
        d_top2_idx[tid] = fin.i2;
        d_nonfinite[tid] = nf_out;
    }
}

// Standalone GPU streaming kernel for >= 10,000-token bit-for-bit Hone-X 24B parity audit
__global__ void k_honex_stream_parity(
    const float* __restrict__ d_z1,
    const float* __restrict__ d_z2,
    const uint32_t* __restrict__ d_bad,
    HoneX24StateDev* __restrict__ d_states,
    HoneX24ConfigDev cfg,
    uint8_t* __restrict__ d_esc_trace,
    uint8_t* __restrict__ d_nf_trace,
    int64_t* __restrict__ d_tau_trace,
    int64_t* __restrict__ d_debt_trace,
    int64_t* __restrict__ d_drift_trace,
    int B, int T
) {
    int seq = blockIdx.x * blockDim.x + threadIdx.x;
    if (seq >= B) return;
    HoneX24StateDev st = d_states[seq]; // Resident in 3 x int64_t GPU registers!
    for (int t = 0; t < T; ++t) {
        size_t idx = (size_t)t * (size_t)B + (size_t)seq;
        float m_out = 0.0f;
        uint8_t nf_out = 0u;
        uint8_t esc = honex24_epilogue_apply(st, cfg, d_z1[idx], d_z2[idx], d_bad[idx], m_out, nf_out);
        d_esc_trace[idx] = esc;
        d_nf_trace[idx] = nf_out;
        d_tau_trace[idx] = st.tau_q32;
        d_debt_trace[idx] = st.debt_q32;
        d_drift_trace[idx] = st.drift_q32;
    }
    d_states[seq] = st;
}

// ============================================================================
// Dispatchers
// ============================================================================
static void launch_simt_joint1b46(
    const uint8_t* Q, const uint8_t* S, const uint16_t* MU, const uint8_t* GATE,
    const __nv_bfloat16* X_bf16, __half* X_raw_h2, __half* X_fwht_h2, float* X_sum,
    float* Y, float gs_raw_46, float gs_mc_46, int N, int K, int B
) {
    int pre_threads = B * (K >> 2);
    k_pretransform_x_dual_simt<<<(pre_threads + 255) / 256, 256>>>(X_bf16, X_raw_h2, X_fwht_h2, X_sum, B, K);
    int row_blocks = (N + 3) / 4;
    if (B == 1) {
        k_gemv_simt_joint1b46<1><<<dim3(1, row_blocks), 128>>>(Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, Y, gs_raw_46, gs_mc_46, N, K, 1);
    } else if (B == 2) {
        k_gemv_simt_joint1b46<2><<<dim3(1, row_blocks), 128>>>(Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, Y, gs_raw_46, gs_mc_46, N, K, 2);
    } else if (B == 4) {
        k_gemv_simt_joint1b46<4><<<dim3(1, row_blocks), 128>>>(Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, Y, gs_raw_46, gs_mc_46, N, K, 4);
    } else {
        k_gemv_simt_joint1b46<8><<<dim3(B / 8, row_blocks), 128>>>(Q, S, MU, GATE, X_raw_h2, X_fwht_h2, X_sum, Y, gs_raw_46, gs_mc_46, N, K, B);
    }
}

static inline int choose_split_k(int N, int K, int BM) {
    if (N <= 4096) {
        if (K >= 8192) return (BM == 128) ? 8 : 4;
        return 4;
    }
    if (N <= 8192) {
        if (K >= 8192) return (BM == 128) ? 4 : 2;
        return 2;
    }
    if (N <= 14336) {
        return (BM == 128) ? 2 : 1;
    }
    return 1;
}

static void launch_tc_plain_nvfp4(
    const uint8_t* Q, const uint8_t* S,
    const __nv_bfloat16* X_bf16, __half* X_raw_tc,
    float* Y, float* d_Y_part, float gs_plain, int N, int K, int B
) {
    int pack_threads = (B * K) >> 2;
    k_pack_x_h2_tc<<<(pack_threads + 255) / 256, 256>>>(X_bf16, X_raw_tc, B, K);
    int BM = (B == 16 || B == 32) ? 128 : 64;
    int split_k = choose_split_k(N, K, BM);
    float* Y_dst = (split_k > 1) ? d_Y_part : Y;
    dim3 grid((N + BM - 1) / BM, split_k);
    if (B == 1) {
        k_gemm_tc_plain_nvfp4<64, 1, 4, 1, 3><<<grid, 128>>>(Q, S, X_raw_tc, Y_dst, gs_plain, N, K, split_k);
    } else if (B == 2) {
        k_gemm_tc_plain_nvfp4<64, 2, 4, 1, 3><<<grid, 128>>>(Q, S, X_raw_tc, Y_dst, gs_plain, N, K, split_k);
    } else if (B == 4) {
        k_gemm_tc_plain_nvfp4<64, 4, 4, 1, 3><<<grid, 128>>>(Q, S, X_raw_tc, Y_dst, gs_plain, N, K, split_k);
    } else if (B == 8) {
        k_gemm_tc_plain_nvfp4<64, 8, 4, 1, 3><<<grid, 128>>>(Q, S, X_raw_tc, Y_dst, gs_plain, N, K, split_k);
    } else if (B == 16) {
        k_gemm_tc_plain_nvfp4<128, 16, 8, 1, 2><<<grid, 256>>>(Q, S, X_raw_tc, Y_dst, gs_plain, N, K, split_k);
    } else if (B == 32) {
        k_gemm_tc_plain_nvfp4<128, 32, 8, 1, 2><<<grid, 256>>>(Q, S, X_raw_tc, Y_dst, gs_plain, N, K, split_k);
    } else if (B == 64) {
        k_gemm_tc_plain_nvfp4<64, 64, 4, 2, 2><<<grid, 256>>>(Q, S, X_raw_tc, Y_dst, gs_plain, N, K, split_k);
    }
    if (split_k > 1) {
        size_t plane_elems = (size_t)B * (size_t)N;
        size_t total4 = plane_elems >> 2;
        k_reduce_splitk<<<(int)((total4 + 255) / 256), 256>>>(d_Y_part, Y, plane_elems, split_k);
    }
}

static void launch_tc_joint1b46(
    const uint8_t* Q, const uint8_t* S, const uint16_t* MU, const uint8_t* GATE,
    const __nv_bfloat16* X_bf16, __half* X_raw_tc, __half* X_fwht_tc, float* X_sum,
    float* Y, float* d_Y_part, float gs_raw_46, float gs_mc_46, int N, int K, int B
) {
    float gs_ref = fmaxf(gs_raw_46, gs_mc_46);
    float inv_gs_ref = (gs_ref > 0.0f) ? (1.0f / gs_ref) : 0.0f;
    float gs_raw_ratio = gs_raw_46 * inv_gs_ref;
    float gs_mc_ratio = gs_mc_46 * inv_gs_ref;
    int pre_threads = B * (K >> 2);
    k_pretransform_x_dual_tc<<<(pre_threads + 255) / 256, 256>>>(
        X_bf16, X_raw_tc, X_fwht_tc, X_sum, gs_raw_ratio, gs_mc_ratio, inv_gs_ref, B, K);
    int BM = (B == 16 || B == 32) ? 128 : 64;
    int split_k = choose_split_k(N, K, BM);
    float* Y_dst = (split_k > 1) ? d_Y_part : Y;
    dim3 grid((N + BM - 1) / BM, split_k);
    if (B == 1) {
        k_gemm_tc_joint1b46<64, 1, 4, 1, 3><<<grid, 128>>>(Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum, Y_dst, gs_ref, N, K, split_k);
    } else if (B == 2) {
        k_gemm_tc_joint1b46<64, 2, 4, 1, 3><<<grid, 128>>>(Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum, Y_dst, gs_ref, N, K, split_k);
    } else if (B == 4) {
        k_gemm_tc_joint1b46<64, 4, 4, 1, 3><<<grid, 128>>>(Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum, Y_dst, gs_ref, N, K, split_k);
    } else if (B == 8) {
        k_gemm_tc_joint1b46<64, 8, 4, 1, 3><<<grid, 128>>>(Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum, Y_dst, gs_ref, N, K, split_k);
    } else if (B == 16) {
        k_gemm_tc_joint1b46<128, 16, 8, 1, 2><<<grid, 256>>>(Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum, Y_dst, gs_ref, N, K, split_k);
    } else if (B == 32) {
        k_gemm_tc_joint1b46<128, 32, 8, 1, 2><<<grid, 256>>>(Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum, Y_dst, gs_ref, N, K, split_k);
    } else if (B == 64) {
        k_gemm_tc_joint1b46<64, 64, 4, 2, 2><<<grid, 256>>>(Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum, Y_dst, gs_ref, N, K, split_k);
    }
    if (split_k > 1) {
        size_t plane_elems = (size_t)B * (size_t)N;
        size_t total4 = plane_elems >> 2;
        k_reduce_splitk<<<(int)((total4 + 255) / 256), 256>>>(d_Y_part, Y, plane_elems, split_k);
    }
}

static void launch_fused_lmhead_honex(
    const uint8_t* Q, const uint8_t* S, const uint16_t* MU, const uint8_t* GATE,
    const __nv_bfloat16* X_bf16,
    __half* X_raw_simt, __half* X_fwht_simt,
    __half* X_raw_tc, __half* X_fwht_tc,
    float* X_sum,
    Top2Dev* ws_top2, unsigned int* d_done_cnt,
    HoneX24StateDev* d_states, HoneX24ConfigDev cfg,
    uint8_t* d_esc, float* d_margin, int* d_top1_idx, int* d_top2_idx, uint8_t* d_nonfinite,
    float gs_raw_46, float gs_mc_46, int N, int K, int B, int sm_count,
    int corrupt_row = -1, int corrupt_seq = -1, float corrupt_val = 0.0f
) {
    int pre_threads = B * (K >> 2);
    if (B == 1) {
        k_pretransform_x_dual_simt<<<(pre_threads + 255) / 256, 256>>>(X_bf16, X_raw_simt, X_fwht_simt, X_sum, 1, K);
        int ctas = std::min((N + 3) / 4, sm_count * 12);
        k_lmhead_simt_top2_honex_b1<<<ctas, 128>>>(
            Q, S, MU, GATE, X_raw_simt, X_fwht_simt, X_sum,
            ws_top2, d_done_cnt, d_states, cfg, d_esc, d_margin, d_top1_idx, d_top2_idx, d_nonfinite,
            gs_raw_46, gs_mc_46, N, K, corrupt_row, corrupt_val);
    } else {
        float gs_ref = fmaxf(gs_raw_46, gs_mc_46);
        float inv_gs_ref = (gs_ref > 0.0f) ? (1.0f / gs_ref) : 0.0f;
        float gs_raw_ratio = gs_raw_46 * inv_gs_ref;
        float gs_mc_ratio = gs_mc_46 * inv_gs_ref;
        k_pretransform_x_dual_tc<<<(pre_threads + 255) / 256, 256>>>(
            X_bf16, X_raw_tc, X_fwht_tc, X_sum, gs_raw_ratio, gs_mc_ratio, inv_gs_ref, B, K);
        if (B == 8) {
            int ctas = std::min((N + 63) / 64, sm_count * 6);
            k_lmhead_tc_top2_honex<64, 8, 3><<<ctas, 128>>>(
                Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum,
                ws_top2, d_done_cnt, d_states, cfg, d_esc, d_margin, d_top1_idx, d_top2_idx, d_nonfinite,
                gs_ref, N, K, corrupt_row, corrupt_seq, corrupt_val);
        } else if (B == 16) {
            int ctas = std::min((N + 127) / 128, sm_count * 4);
            k_lmhead_tc_top2_honex<128, 16, 2><<<ctas, 256>>>(
                Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum,
                ws_top2, d_done_cnt, d_states, cfg, d_esc, d_margin, d_top1_idx, d_top2_idx, d_nonfinite,
                gs_ref, N, K, corrupt_row, corrupt_seq, corrupt_val);
        } else if (B == 32) {
            int ctas = std::min((N + 127) / 128, sm_count * 2);
            k_lmhead_tc_top2_honex<128, 32, 2><<<ctas, 256>>>(
                Q, S, MU, GATE, X_raw_tc, X_fwht_tc, X_sum,
                ws_top2, d_done_cnt, d_states, cfg, d_esc, d_margin, d_top1_idx, d_top2_idx, d_nonfinite,
                gs_ref, N, K, corrupt_row, corrupt_seq, corrupt_val);
        }
    }
}

// ============================================================================
// cuBLASLt BF16 Heuristic-Tuned Baseline (Arm 0)
// ============================================================================
struct CublasLtRunner {
    cublasHandle_t cb = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 32ULL * 1024ULL * 1024ULL;

    struct Plan {
        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatmulAlgo_t best_algo{};
        bool use_lt = false;
        int algo_idx = -1;
        int n_candidates = 0;
        void destroy() {
            if (op_desc) cublasLtMatmulDescDestroy(op_desc);
            if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
            if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
            if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
            op_desc = nullptr; a_desc = nullptr; b_desc = nullptr; c_desc = nullptr;
        }
    };

    void init() {
        CUBLAS_CHECK(cublasCreate(&cb));
        CUBLAS_CHECK(cublasLtCreate(&lt));
        CUDA_CHECK(cudaMalloc(&ws, ws_bytes));
    }
    void destroy() {
        if (ws) cudaFree(ws);
        if (lt) cublasLtDestroy(lt);
        if (cb) cublasDestroy(cb);
        ws = nullptr; lt = nullptr; cb = nullptr;
    }

    Plan tune(int N, int K, int B,
              const std::vector<__nv_bfloat16*>& W_ring,
              const __nv_bfloat16* d_X, float* d_Y) {
        Plan p;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, K, B, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_32F, N, B, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

        constexpr int MAX_ALGOS = 16;
        cublasLtMatmulHeuristicResult_t results[MAX_ALGOS];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            lt, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, MAX_ALGOS, results, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        p.n_candidates = (st == CUBLAS_STATUS_SUCCESS) ? returned : 0;

        float alpha = 1.0f, beta = 0.0f;
        int R = (int)W_ring.size();
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        float best_ms = 1e30f;
        p.use_lt = false;
        p.algo_idx = -1;
        {
            for (int i = 0; i < 4; ++i) {
                CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
                    &alpha, W_ring[i % R], CUDA_R_16BF, K,
                    d_X, CUDA_R_16BF, K, &beta, d_Y, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 12; ++i) {
                CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
                    &alpha, W_ring[i % R], CUDA_R_16BF, K,
                    d_X, CUDA_R_16BF, K, &beta, d_Y, CUDA_R_32F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            best_ms = ms / 12.0f;
        }
        for (int a = 0; a < p.n_candidates; ++a) {
            if (results[a].state != CUBLAS_STATUS_SUCCESS) continue;
            if (cublasLtMatmul(lt, p.op_desc, &alpha, W_ring[0], p.a_desc, d_X, p.b_desc,
                    &beta, d_Y, p.c_desc, d_Y, p.c_desc, &results[a].algo, ws, ws_bytes, 0) != CUBLAS_STATUS_SUCCESS) {
                continue;
            }
            for (int i = 0; i < 4; ++i) {
                cublasLtMatmul(lt, p.op_desc, &alpha, W_ring[i % R], p.a_desc, d_X, p.b_desc,
                    &beta, d_Y, p.c_desc, d_Y, p.c_desc, &results[a].algo, ws, ws_bytes, 0);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < 12; ++i) {
                cublasLtMatmul(lt, p.op_desc, &alpha, W_ring[i % R], p.a_desc, d_X, p.b_desc,
                    &beta, d_Y, p.c_desc, d_Y, p.c_desc, &results[a].algo, ws, ws_bytes, 0);
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= 12.0f;
            if (ms < best_ms) {
                best_ms = ms;
                p.use_lt = true;
                p.best_algo = results[a].algo;
                p.algo_idx = a;
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        return p;
    }

    void run(const Plan& p, int N, int K, int B,
             const __nv_bfloat16* d_W, const __nv_bfloat16* d_X, float* d_Y) {
        float alpha = 1.0f, beta = 0.0f;
        if (p.use_lt) {
            CUBLAS_CHECK(cublasLtMatmul(
                lt, p.op_desc, &alpha, d_W, p.a_desc, d_X, p.b_desc,
                &beta, d_Y, p.c_desc, d_Y, p.c_desc, &p.best_algo, ws, ws_bytes, 0));
        } else {
            CUBLAS_CHECK(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K,
                &alpha, d_W, CUDA_R_16BF, K,
                d_X, CUDA_R_16BF, K, &beta, d_Y, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }
};

// ============================================================================
// Shape Definitions & Cold L2 Ring Buffers
// ============================================================================
struct ShapeSpec {
    const char* name;
    int N;
    int K;
    int ring_slots;
    bool is_lmhead;
};

static const ShapeSpec SHAPES[5] = {
    {"4096x4096",    4096,   4096, 16, false},
    {"4096x14336",   4096,  14336,  8, false},
    {"14336x4096",  14336,   4096,  8, false},
    {"8192x8192",    8192,   8192,  6, false},
    {"151936x4096", 151936,  4096,  2, true},
};

struct ShapeBuffers {
    int N = 0, K = 0, R = 1;
    float gs_plain = 0.f, gs_raw_46 = 0.f, gs_mc_46 = 0.f;
    double gate1_frac = 0.0, sel4_j1b_frac = 0.0;

    std::vector<__nv_bfloat16*> W_bf16;
    std::vector<uint8_t*> Q_plain, S_plain;
    std::vector<uint8_t*> Q_j1b, S_j1b, GATE_j1b;
    std::vector<uint16_t*> MU_j1b;
    std::vector<uint8_t*> Q_plain_tc, S_plain_tc;
    std::vector<uint8_t*> Q_j1b_tc, S_j1b_tc, G_j1b_tc;
    std::vector<uint16_t*> MU_j1b_tc;

    void allocate_and_init(int n_in, int k_in, int ring_in, uint64_t seed) {
        N = n_in; K = k_in; R = ring_in;
        int64_t elems = (int64_t)N * (int64_t)K;
        int64_t n_blocks = elems >> 4;
        size_t bytes_bf16 = (size_t)elems * sizeof(__nv_bfloat16);
        size_t bytes_q = (size_t)(elems >> 1);
        size_t bytes_s = (size_t)n_blocks;
        size_t bytes_mu = (size_t)n_blocks * sizeof(uint16_t);
        size_t bytes_gate = (size_t)(n_blocks >> 3);

        float* d_W_fp32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W_fp32, (size_t)elems * sizeof(float)));
        float *d_raw_amax = nullptr, *d_mc_amax = nullptr;
        CUDA_CHECK(cudaMalloc(&d_raw_amax, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mc_amax, sizeof(float)));
        unsigned long long *d_g1 = nullptr, *d_s4 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_g1, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_s4, sizeof(unsigned long long)));

        W_bf16.resize(R);
        Q_plain.resize(R); S_plain.resize(R);
        Q_j1b.resize(R); S_j1b.resize(R); MU_j1b.resize(R); GATE_j1b.resize(R);
        Q_plain_tc.resize(R); S_plain_tc.resize(R);
        Q_j1b_tc.resize(R); S_j1b_tc.resize(R); MU_j1b_tc.resize(R); G_j1b_tc.resize(R);

        for (int r = 0; r < R; ++r) {
            CUDA_CHECK(cudaMalloc(&W_bf16[r], bytes_bf16));
            CUDA_CHECK(cudaMalloc(&Q_plain[r], bytes_q));
            CUDA_CHECK(cudaMalloc(&S_plain[r], bytes_s));
            CUDA_CHECK(cudaMalloc(&Q_j1b[r], bytes_q));
            CUDA_CHECK(cudaMalloc(&S_j1b[r], bytes_s));
            CUDA_CHECK(cudaMalloc(&MU_j1b[r], bytes_mu));
            CUDA_CHECK(cudaMalloc(&GATE_j1b[r], bytes_gate));
            CUDA_CHECK(cudaMalloc(&Q_plain_tc[r], bytes_q));
            CUDA_CHECK(cudaMalloc(&S_plain_tc[r], bytes_s));
            CUDA_CHECK(cudaMalloc(&Q_j1b_tc[r], bytes_q));
            CUDA_CHECK(cudaMalloc(&S_j1b_tc[r], bytes_s));
            CUDA_CHECK(cudaMalloc(&MU_j1b_tc[r], bytes_mu));
            CUDA_CHECK(cudaMalloc(&G_j1b_tc[r], bytes_gate));

            if (r == 0) {
                k_init_mixed_weights_and_bf16<<<(int)((n_blocks + 255) / 256), 256>>>(d_W_fp32, W_bf16[0], N, K, seed);
                CUDA_CHECK(cudaMemset(d_raw_amax, 0, sizeof(float)));
                CUDA_CHECK(cudaMemset(d_mc_amax, 0, sizeof(float)));
                int64_t qthreads = n_blocks << 2;
                k_compute_block_amaxes<<<(int)((qthreads + 255) / 256), 256>>>(d_W_fp32, d_raw_amax, d_mc_amax, n_blocks);
                float raw_amax = 0.f, mc_amax = 0.f;
                CUDA_CHECK(cudaMemcpy(&raw_amax, d_raw_amax, sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&mc_amax, d_mc_amax, sizeof(float), cudaMemcpyDeviceToHost));
                gs_plain = (raw_amax > 0.f) ? (raw_amax / (6.0f * 448.0f)) : 1.0f;
                gs_raw_46 = (raw_amax > 0.f) ? (raw_amax / (4.0f * 448.0f)) : 1.0f;
                gs_mc_46 = (mc_amax > 0.f) ? (mc_amax / (4.0f * 448.0f)) : 1.0f;

                k_quant_plain_nvfp4<<<(int)((qthreads + 255) / 256), 256>>>(d_W_fp32, Q_plain[0], S_plain[0], gs_plain, n_blocks);
                CUDA_CHECK(cudaMemset(d_g1, 0, sizeof(unsigned long long)));
                CUDA_CHECK(cudaMemset(d_s4, 0, sizeof(unsigned long long)));
                k_quant_joint1b46_nvfp4<<<(int)((qthreads + 255) / 256), 256>>>(
                    d_W_fp32, Q_j1b[0], S_j1b[0], MU_j1b[0], GATE_j1b[0], d_g1, d_s4, gs_raw_46, gs_mc_46, n_blocks);
                size_t pack_rows = (size_t)(N >> 6) * (size_t)(K >> 6) * 64u;
                k_pack_plain_tc<<<(int)((pack_rows + 255) / 256), 256>>>(
                    Q_plain[0], S_plain[0], Q_plain_tc[0], S_plain_tc[0], N, K);
                k_pack_joint1b46_tc<<<(int)((pack_rows + 255) / 256), 256>>>(
                    Q_j1b[0], S_j1b[0], MU_j1b[0], GATE_j1b[0],
                    Q_j1b_tc[0], S_j1b_tc[0], MU_j1b_tc[0], G_j1b_tc[0], N, K);
                CUDA_CHECK(cudaDeviceSynchronize());
                unsigned long long h_g1 = 0, h_s4 = 0;
                CUDA_CHECK(cudaMemcpy(&h_g1, d_g1, sizeof(h_g1), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(&h_s4, d_s4, sizeof(h_s4), cudaMemcpyDeviceToHost));
                gate1_frac = (double)h_g1 / (double)n_blocks;
                sel4_j1b_frac = (double)h_s4 / (double)n_blocks;
            } else {
                CUDA_CHECK(cudaMemcpy(W_bf16[r], W_bf16[0], bytes_bf16, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(Q_plain[r], Q_plain[0], bytes_q, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(S_plain[r], S_plain[0], bytes_s, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(Q_j1b[r], Q_j1b[0], bytes_q, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(S_j1b[r], S_j1b[0], bytes_s, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(MU_j1b[r], MU_j1b[0], bytes_mu, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(GATE_j1b[r], GATE_j1b[0], bytes_gate, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(Q_plain_tc[r], Q_plain_tc[0], bytes_q, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(S_plain_tc[r], S_plain_tc[0], bytes_s, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(Q_j1b_tc[r], Q_j1b_tc[0], bytes_q, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(S_j1b_tc[r], S_j1b_tc[0], bytes_s, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(MU_j1b_tc[r], MU_j1b_tc[0], bytes_mu, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(G_j1b_tc[r], G_j1b_tc[0], bytes_gate, cudaMemcpyDeviceToDevice));
            }
        }
        CUDA_CHECK(cudaFree(d_W_fp32));
        CUDA_CHECK(cudaFree(d_raw_amax));
        CUDA_CHECK(cudaFree(d_mc_amax));
        CUDA_CHECK(cudaFree(d_g1));
        CUDA_CHECK(cudaFree(d_s4));
    }

    void free_all() {
        for (int r = 0; r < R; ++r) {
            cudaFree(W_bf16[r]); cudaFree(Q_plain[r]); cudaFree(S_plain[r]);
            cudaFree(Q_j1b[r]); cudaFree(S_j1b[r]); cudaFree(MU_j1b[r]); cudaFree(GATE_j1b[r]);
            cudaFree(Q_plain_tc[r]); cudaFree(S_plain_tc[r]);
            cudaFree(Q_j1b_tc[r]); cudaFree(S_j1b_tc[r]); cudaFree(MU_j1b_tc[r]); cudaFree(G_j1b_tc[r]);
        }
        W_bf16.clear(); Q_plain.clear(); S_plain.clear();
        Q_j1b.clear(); S_j1b.clear(); MU_j1b.clear(); GATE_j1b.clear();
        Q_plain_tc.clear(); S_plain_tc.clear();
        Q_j1b_tc.clear(); S_j1b_tc.clear(); MU_j1b_tc.clear(); G_j1b_tc.clear();
    }
};

static std::vector<__nv_bfloat16> make_host_activations(int B, int K, uint64_t seed) {
    std::vector<__nv_bfloat16> h_X((size_t)B * (size_t)K);
    uint64_t st = seed;
    for (size_t i = 0; i < h_X.size(); i += 2) {
        float u1 = fmaxf(u64_to_unit_f32(splitmix64_step(st)), 1e-6f);
        float u2 = u64_to_unit_f32(splitmix64_step(st));
        float r = sqrtf(-2.0f * logf(u1));
        float ang = 6.2831853071795864f * u2;
        float v0 = 0.55f * r * cosf(ang);
        float v1 = 0.55f * r * sinf(ang);
        if ((i & 63u) == 0u) v0 *= 3.0f;
        h_X[i] = __float2bfloat16_rn(v0);
        if (i + 1 < h_X.size()) h_X[i + 1] = __float2bfloat16_rn(v1);
    }
    return h_X;
}

static HoneX24ConfigDev to_dev_cfg(const HoneX24ConfigHost& h) {
    HoneX24ConfigDev d;
    d.p_star_q16 = h.p_star_q16;
    d.kp_pos_shift = h.kp_pos_shift;
    d.kp_neg_shift = h.kp_neg_shift;
    d.beta_shift = h.beta_shift;
    d.eta_slow = h.eta_slow;
    d.eta_med = h.eta_med;
    d.eta_fast_down = h.eta_fast_down;
    d.eta_fast_up = h.eta_fast_up;
    d.d_hard_q32 = h.d_hard_q32;
    d.d_max_q32 = h.d_max_q32;
    return d;
}

static double rel_l2_error(const std::vector<float>& got, const std::vector<double>& ref, double& max_abs) {
    double num = 0.0, den = 0.0;
    max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double e = (double)got[i] - ref[i];
        num += e * e;
        den += ref[i] * ref[i];
        double ae = fabs(e);
        if (ae > max_abs) max_abs = ae;
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

static uint64_t fnv1a_update_u64(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= ((v >> (i * 8)) & 0xFFULL);
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// Mode 1: Numerical Verification + Arm 4 Fused LM-Head + NaN/Inf Fail-Closed
// ============================================================================
static int run_verify_mode(int sm_count, const std::string& out_json) {
    std::ofstream js(out_json);
    js << std::setprecision(10) << "{\n  \"mode\": \"verify\",\n  \"checks\": [\n";
    bool first = true;
    bool all_pass = true;

    const int verify_shapes[2][2] = {{4096, 4096}, {151936, 4096}};
    const int verify_batches[5] = {1, 8, 16, 32, 64};

    for (int si = 0; si < 2; ++si) {
        int N = verify_shapes[si][0];
        int K = verify_shapes[si][1];
        int64_t elems = (int64_t)N * (int64_t)K;
        int64_t n_blocks = elems >> 4;
        ShapeBuffers sb;
        sb.allocate_and_init(N, K, 1, 0x51a720261214ULL + (uint64_t)si * 1337ULL);

        float *d_W_plain_deq = nullptr, *d_W_j1b_deq = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W_plain_deq, (size_t)elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_W_j1b_deq, (size_t)elems * sizeof(float)));
        int64_t qthreads = n_blocks << 2;
        k_dequant_plain_nvfp4<<<(int)((qthreads + 255) / 256), 256>>>(sb.Q_plain[0], sb.S_plain[0], d_W_plain_deq, sb.gs_plain, n_blocks);
        k_dequant_joint1b46_nvfp4<<<(int)((qthreads + 255) / 256), 256>>>(
            sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0], d_W_j1b_deq, sb.gs_raw_46, sb.gs_mc_46, n_blocks);
        CUDA_CHECK(cudaDeviceSynchronize());

        for (int bi = 0; bi < 5; ++bi) {
            int B = verify_batches[bi];
            auto h_X = make_host_activations(B, K, 0xbeef0000ULL + (uint64_t)B * 71ULL + (uint64_t)si);
            __nv_bfloat16* d_X = nullptr;
            __half *d_X_raw_s = nullptr, *d_X_fwht_s = nullptr, *d_X_raw_tc = nullptr, *d_X_fwht_tc = nullptr;
            float *d_X_sum = nullptr, *d_Y = nullptr, *d_Y_part = nullptr;
            double* d_Y_ref = nullptr;
            CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_X_raw_s, (size_t)B * (size_t)K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_X_fwht_s, (size_t)B * (size_t)K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_X_raw_tc, (size_t)B * (size_t)K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_X_fwht_tc, (size_t)B * (size_t)K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_X_sum, (size_t)B * (size_t)(K >> 4) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_Y, (size_t)B * (size_t)N * sizeof(float)));
            size_t part_elems = (N <= 14336) ? ((size_t)8 * (size_t)B * (size_t)N) : (size_t)1;
            CUDA_CHECK(cudaMalloc(&d_Y_part, part_elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_Y_ref, (size_t)B * (size_t)N * sizeof(double)));

            // FP64 references
            std::vector<double> h_ref_plain((size_t)B * (size_t)N);
            std::vector<double> h_ref_j1b((size_t)B * (size_t)N);
            k_gemm_fp64_ref<<<(N + 255) / 256, 256>>>(d_W_plain_deq, d_X, d_Y_ref, N, K, B);
            CUDA_CHECK(cudaMemcpy(h_ref_plain.data(), d_Y_ref, h_ref_plain.size() * sizeof(double), cudaMemcpyDeviceToHost));
            k_gemm_fp64_ref<<<(N + 255) / 256, 256>>>(d_W_j1b_deq, d_X, d_Y_ref, N, K, B);
            CUDA_CHECK(cudaMemcpy(h_ref_j1b.data(), d_Y_ref, h_ref_j1b.size() * sizeof(double), cudaMemcpyDeviceToHost));

            std::vector<float> h_Y((size_t)B * (size_t)N);

            // Check Arm 1 (SIMT Joint1b46)
            launch_simt_joint1b46(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
                d_X, d_X_raw_s, d_X_fwht_s, d_X_sum, d_Y, sb.gs_raw_46, sb.gs_mc_46, N, K, B);
            CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double simt_max = 0.0;
            double simt_rel = rel_l2_error(h_Y, h_ref_j1b, simt_max);

            // Check Arm 2 (TC Plain NVFP4)
            launch_tc_plain_nvfp4(sb.Q_plain_tc[0], sb.S_plain_tc[0], d_X, d_X_raw_tc, d_Y, d_Y_part, sb.gs_plain, N, K, B);
            CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double tc_plain_max = 0.0;
            double tc_plain_rel = rel_l2_error(h_Y, h_ref_plain, tc_plain_max);

            // Check Arm 3 (TC Joint1b46)
            launch_tc_joint1b46(sb.Q_j1b_tc[0], sb.S_j1b_tc[0], sb.MU_j1b_tc[0], sb.G_j1b_tc[0],
                d_X, d_X_raw_tc, d_X_fwht_tc, d_X_sum, d_Y, d_Y_part, sb.gs_raw_46, sb.gs_mc_46, N, K, B);
            CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double tc_j1b_max = 0.0;
            double tc_j1b_rel = rel_l2_error(h_Y, h_ref_j1b, tc_j1b_max);

            bool pass = (simt_rel < 2e-3) && (tc_plain_rel < 2e-3) && (tc_j1b_rel < 2e-3);
            if (!pass) all_pass = false;

            if (!first) js << ",\n";
            first = false;
            js << "    {\"shape\": \"" << N << "x" << K << "\", \"B\": " << B
               << ", \"simt_j1b_rel_l2\": " << simt_rel << ", \"simt_j1b_max_abs\": " << simt_max
               << ", \"tc_plain_rel_l2\": " << tc_plain_rel << ", \"tc_plain_max_abs\": " << tc_plain_max
               << ", \"tc_j1b_rel_l2\": " << tc_j1b_rel << ", \"tc_j1b_max_abs\": " << tc_j1b_max
               << ", \"pass\": " << (pass ? "true" : "false") << "}";

            printf("[VERIFY] %dx%d B=%d: simt_rel=%.3e tc_plain_rel=%.3e tc_j1b_rel=%.3e (%s)\n",
                   N, K, B, simt_rel, tc_plain_rel, tc_j1b_rel, pass ? "PASS" : "FAIL");

            // Check Arm 4 Fused LM-Head + Top-2 + Hone-X 24B (clean + NaN/+Inf/-Inf fail-closed!)
            if (N == 151936 && B != 64) {
                Top2Dev* ws_top2 = nullptr;
                unsigned int* d_done = nullptr;
                HoneX24StateDev* d_states = nullptr;
                uint8_t *d_esc = nullptr, *d_nf = nullptr;
                float* d_margin = nullptr;
                int *d_t1 = nullptr, *d_t2 = nullptr;
                CUDA_CHECK(cudaMalloc(&ws_top2, (size_t)(sm_count * 12) * (size_t)B * sizeof(Top2Dev)));
                CUDA_CHECK(cudaMalloc(&d_done, sizeof(unsigned int)));
                CUDA_CHECK(cudaMemset(d_done, 0, sizeof(unsigned int)));
                CUDA_CHECK(cudaMalloc(&d_states, (size_t)B * sizeof(HoneX24StateDev)));
                CUDA_CHECK(cudaMalloc(&d_esc, (size_t)B));
                CUDA_CHECK(cudaMalloc(&d_nf, (size_t)B));
                CUDA_CHECK(cudaMalloc(&d_margin, (size_t)B * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_t1, (size_t)B * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_t2, (size_t)B * sizeof(int)));

                HoneX24ConfigHost h_cfg = honex24_c11_default_config(6553u);
                HoneX24ConfigDev d_cfg = to_dev_cfg(h_cfg);
                std::vector<HoneX24StateHost> h_ref_st(B);
                std::vector<HoneX24StateDev> h_dev_st(B);
                for (int t = 0; t < B; ++t) {
                    honex24_c11_init(&h_ref_st[t], (int64_t)(1LL << 32));
                    h_dev_st[t] = {h_ref_st[t].tau_q32, h_ref_st[t].debt_q32, h_ref_st[t].drift_q32};
                }
                CUDA_CHECK(cudaMemcpy(d_states, h_dev_st.data(), (size_t)B * sizeof(HoneX24StateDev), cudaMemcpyHostToDevice));

                // Clean pass: compare Arm 4 Top-2 + Hone-X state bit-for-bit against bare Arm 3/1 logits + C11 oracle!
                std::vector<float> bare_logits((size_t)B * (size_t)N);
                if (B == 1) {
                    launch_simt_joint1b46(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
                        d_X, d_X_raw_s, d_X_fwht_s, d_X_sum, d_Y, sb.gs_raw_46, sb.gs_mc_46, N, K, 1);
                } else {
                    launch_tc_joint1b46(sb.Q_j1b_tc[0], sb.S_j1b_tc[0], sb.MU_j1b_tc[0], sb.G_j1b_tc[0],
                        d_X, d_X_raw_tc, d_X_fwht_tc, d_X_sum, d_Y, d_Y_part, sb.gs_raw_46, sb.gs_mc_46, N, K, B);
                }
                CUDA_CHECK(cudaMemcpy(bare_logits.data(), d_Y, bare_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

                launch_fused_lmhead_honex(
                    (B == 1 ? sb.Q_j1b[0] : sb.Q_j1b_tc[0]),
                    (B == 1 ? sb.S_j1b[0] : sb.S_j1b_tc[0]),
                    (B == 1 ? sb.MU_j1b[0] : sb.MU_j1b_tc[0]),
                    (B == 1 ? sb.GATE_j1b[0] : sb.G_j1b_tc[0]),
                    d_X, d_X_raw_s, d_X_fwht_s, d_X_raw_tc, d_X_fwht_tc, d_X_sum,
                    ws_top2, d_done, d_states, d_cfg, d_esc, d_margin, d_t1, d_t2, d_nf,
                    sb.gs_raw_46, sb.gs_mc_46, N, K, B, sm_count);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<uint8_t> h_esc(B), h_nf(B);
                std::vector<float> h_margin(B);
                std::vector<int> h_t1(B), h_t2(B);
                CUDA_CHECK(cudaMemcpy(h_esc.data(), d_esc, B, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_nf.data(), d_nf, B, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_margin.data(), d_margin, B * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_t1.data(), d_t1, B * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_t2.data(), d_t2, B * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_dev_st.data(), d_states, B * sizeof(HoneX24StateDev), cudaMemcpyDeviceToHost));

                int clean_mismatches = 0;
                double max_margin_diff = 0.0;
                for (int t = 0; t < B; ++t) {
                    float v1 = -3.402823466e+38f, v2 = -3.402823466e+38f;
                    int i1 = 0x7fffffff, i2 = 0x7fffffff;
                    const float* rowp = bare_logits.data() + (size_t)t * (size_t)N;
                    for (int r = 0; r < N; ++r) {
                        float v = rowp[r];
                        if ((v > v1) || (v == v1 && r < i1)) { v2 = v1; i2 = i1; v1 = v; i1 = r; }
                        else if ((v > v2) || (v == v2 && r < i2)) { v2 = v; i2 = r; }
                    }
                    float ref_m = v1 - v2;
                    int ref_esc = honex24_c11_step(&h_ref_st[t], &h_cfg, margin_f32_to_q32_clamped(ref_m));
                    double md = fabs((double)h_margin[t] - (double)ref_m);
                    if (md > max_margin_diff) max_margin_diff = md;
                    if (h_t1[t] != i1 || h_t2[t] != i2 || h_nf[t] != 0u ||
                        (int)h_esc[t] != ref_esc ||
                        h_dev_st[t].tau_q32 != h_ref_st[t].tau_q32 ||
                        h_dev_st[t].debt_q32 != h_ref_st[t].debt_q32 ||
                        h_dev_st[t].drift_q32 != h_ref_st[t].drift_q32) {
                        clean_mismatches++;
                    }
                }

                // Adversarial NaN / +Inf / -Inf injection EVEN WHEN debt == d_hard_q32!
                int failclosed_mismatches = 0;
                const float bad_vals[3] = {
                    std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()
                };
                for (int ci = 0; ci < 3; ++ci) {
                    // Saturate debt to d_hard_q32 to prove fail-closed overrides hard debt cap!
                    std::vector<HoneX24StateDev> pre_st = h_dev_st;
                    pre_st[0].debt_q32 = h_cfg.d_hard_q32;
                    CUDA_CHECK(cudaMemcpy(d_states, pre_st.data(), B * sizeof(HoneX24StateDev), cudaMemcpyHostToDevice));
                    launch_fused_lmhead_honex(
                        (B == 1 ? sb.Q_j1b[0] : sb.Q_j1b_tc[0]),
                        (B == 1 ? sb.S_j1b[0] : sb.S_j1b_tc[0]),
                        (B == 1 ? sb.MU_j1b[0] : sb.MU_j1b_tc[0]),
                        (B == 1 ? sb.GATE_j1b[0] : sb.G_j1b_tc[0]),
                        d_X, d_X_raw_s, d_X_fwht_s, d_X_raw_tc, d_X_fwht_tc, d_X_sum,
                        ws_top2, d_done, d_states, d_cfg, d_esc, d_margin, d_t1, d_t2, d_nf,
                        sb.gs_raw_46, sb.gs_mc_46, N, K, B, sm_count,
                        77777, 0, bad_vals[ci]);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaMemcpy(h_esc.data(), d_esc, B, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_nf.data(), d_nf, B, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_margin.data(), d_margin, B * sizeof(float), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_dev_st.data(), d_states, B * sizeof(HoneX24StateDev), cudaMemcpyDeviceToHost));
                    // Sequence 0 MUST escalate (esc==1, nf==1, margin NaN) and freeze state!
                    if (h_esc[0] != 1u || h_nf[0] != 1u || !std::isnan(h_margin[0]) ||
                        h_dev_st[0].tau_q32 != pre_st[0].tau_q32 ||
                        h_dev_st[0].debt_q32 != pre_st[0].debt_q32 ||
                        h_dev_st[0].drift_q32 != pre_st[0].drift_q32) {
                        failclosed_mismatches++;
                    }
                    // Other sequences (t >= 1) MUST remain clean (nf==0)!
                    for (int t = 1; t < B; ++t) {
                        if (h_nf[t] != 0u) failclosed_mismatches++;
                    }
                }

                bool arm4_pass = (clean_mismatches == 0 && failclosed_mismatches == 0 && max_margin_diff == 0.0);
                if (!arm4_pass) all_pass = false;
                js << ",\n    {\"shape\": \"151936x4096_arm4_fused_honex\", \"B\": " << B
                   << ", \"clean_mismatches\": " << clean_mismatches
                   << ", \"failclosed_mismatches\": " << failclosed_mismatches
                   << ", \"max_margin_diff\": " << max_margin_diff
                   << ", \"pass\": " << (arm4_pass ? "true" : "false") << "}";
                printf("[VERIFY] Arm4 151936x4096 B=%d: clean_mis=%d failclosed_mis=%d max_md=%.3e (%s)\n",
                       B, clean_mismatches, failclosed_mismatches, max_margin_diff, arm4_pass ? "PASS" : "FAIL");

                cudaFree(ws_top2); cudaFree(d_done); cudaFree(d_states);
                cudaFree(d_esc); cudaFree(d_nf); cudaFree(d_margin); cudaFree(d_t1); cudaFree(d_t2);
            }

            cudaFree(d_X); cudaFree(d_X_raw_s); cudaFree(d_X_fwht_s);
            cudaFree(d_X_raw_tc); cudaFree(d_X_fwht_tc); cudaFree(d_X_sum);
            cudaFree(d_Y); cudaFree(d_Y_part); cudaFree(d_Y_ref);
        }
        cudaFree(d_W_plain_deq);
        cudaFree(d_W_j1b_deq);
        sb.free_all();
    }

    js << "\n  ],\n  \"all_pass\": " << (all_pass ? "true" : "false") << "\n}\n";
    js.close();
    return all_pass ? 0 : 1;
}

// ============================================================================
// Mode 2: >= 10,000-Token Bit-for-Bit Hone-X 24B Streaming Parity vs C11 Oracle
// ============================================================================
static int run_honex_parity_mode(const std::string& out_json) {
    if (honex24_c11_state_sizeof() != 24u || sizeof(HoneX24StateDev) != 24u) {
        fprintf(stderr, "HoneX24State size mismatch!\n");
        return 1;
    }
    const int batches[3] = {1, 8, 32};
    const char* regimes[3] = {"stationary", "drift", "bursty_phase_shift"};
    constexpr int TOKENS_PER_REGIME = 4096; // 3 * 4096 = 12,288 tokens/seq (>= 10,000!)
    constexpr int TOTAL_T = 3 * TOKENS_PER_REGIME;

    HoneX24ConfigHost h_cfg = honex24_c11_default_config(6553u);
    if (!honex24_c11_validate_config(&h_cfg)) {
        fprintf(stderr, "Invalid HoneX24Config!\n");
        return 1;
    }
    HoneX24ConfigDev d_cfg = to_dev_cfg(h_cfg);

    std::ofstream js(out_json);
    js << std::setprecision(10) << "{\n  \"mode\": \"honex_parity\",\n"
       << "  \"state_sizeof_bytes\": " << honex24_c11_state_sizeof() << ",\n"
       << "  \"p_star_q16\": " << h_cfg.p_star_q16 << ",\n"
       << "  \"tokens_per_seq_per_batch\": " << TOTAL_T << ",\n"
       << "  \"runs\": [\n";

    bool all_pass = true;
    bool first = true;

    for (int bi = 0; bi < 3; ++bi) {
        int B = batches[bi];
        size_t total_steps = (size_t)B * (size_t)TOTAL_T;
        std::vector<float> h_z1(total_steps), h_z2(total_steps);
        std::vector<uint32_t> h_bad(total_steps, 0u);

        uint64_t seed = 0x24b0012026ULL + (uint64_t)B * 997ULL;
        int injected_nonfinite = 0;

        for (int t = 0; t < TOTAL_T; ++t) {
            int reg = t / TOKENS_PER_REGIME;
            int local_t = t % TOKENS_PER_REGIME;
            for (int b = 0; b < B; ++b) {
                size_t idx = (size_t)t * (size_t)B + (size_t)b;
                uint64_t st = seed ^ ((uint64_t)idx * 0x9e3779b97f4a7c15ULL);
                float u1 = fmaxf(u64_to_unit_f32(splitmix64_step(st)), 1e-6f);
                float u2 = u64_to_unit_f32(splitmix64_step(st));
                float g = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853071795864f * u2);
                float margin = 0.0f;
                if (reg == 0) {
                    // Stationary lognormal-like positive margin around ~2.0
                    margin = expf(0.45f + 0.65f * g);
                } else if (reg == 1) {
                    // Smooth drift downward then upward
                    float phase = (float)local_t / (float)TOKENS_PER_REGIME;
                    float shift = (phase < 0.5f) ? (-1.2f * phase * 2.0f) : (-1.2f + 1.8f * (phase - 0.5f) * 2.0f);
                    margin = fmaxf(0.0f, expf(0.45f + shift + 0.55f * g));
                } else {
                    // Bursty phase shift (sudden hard-token bursts)
                    bool burst = ((local_t % 512) < 96);
                    margin = burst ? fmaxf(0.0f, 0.25f * expf(0.5f * g)) : expf(0.9f + 0.5f * g);
                }
                float base_z = 8.0f + 1.5f * u2;
                h_z1[idx] = base_z + margin;
                h_z2[idx] = base_z;
                // Deterministic NaN / +Inf / -Inf / bad-flag injections across regimes!
                if (((t == 511 || t == 4096 + 777 || t == 8192 + 333) && (b == (t % B))) ||
                    (t == 8192 + 999 && b == 0)) {
                    int kind = (t + b) % 4;
                    if (kind == 0) h_z1[idx] = std::numeric_limits<float>::quiet_NaN();
                    else if (kind == 1) h_z1[idx] = std::numeric_limits<float>::infinity();
                    else if (kind == 2) h_z2[idx] = -std::numeric_limits<float>::infinity();
                    else h_bad[idx] = 1u;
                    injected_nonfinite++;
                }
            }
        }

        // Run GPU stream kernel
        float *d_z1 = nullptr, *d_z2 = nullptr;
        uint32_t* d_bad = nullptr;
        HoneX24StateDev* d_states = nullptr;
        uint8_t *d_esc = nullptr, *d_nf = nullptr;
        int64_t *d_tau = nullptr, *d_debt = nullptr, *d_drift = nullptr;

        CUDA_CHECK(cudaMalloc(&d_z1, total_steps * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_z2, total_steps * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bad, total_steps * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_states, (size_t)B * sizeof(HoneX24StateDev)));
        CUDA_CHECK(cudaMalloc(&d_esc, total_steps));
        CUDA_CHECK(cudaMalloc(&d_nf, total_steps));
        CUDA_CHECK(cudaMalloc(&d_tau, total_steps * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_debt, total_steps * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_drift, total_steps * sizeof(int64_t)));

        CUDA_CHECK(cudaMemcpy(d_z1, h_z1.data(), total_steps * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_z2, h_z2.data(), total_steps * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bad, h_bad.data(), total_steps * sizeof(uint32_t), cudaMemcpyHostToDevice));

        std::vector<HoneX24StateHost> ref_st(B);
        std::vector<HoneX24StateDev> init_dev(B);
        for (int b = 0; b < B; ++b) {
            int64_t tau0 = (int64_t)(1LL << 32) + (int64_t)b * (1LL << 29);
            honex24_c11_init(&ref_st[b], tau0);
            init_dev[b] = {ref_st[b].tau_q32, ref_st[b].debt_q32, ref_st[b].drift_q32};
        }
        CUDA_CHECK(cudaMemcpy(d_states, init_dev.data(), (size_t)B * sizeof(HoneX24StateDev), cudaMemcpyHostToDevice));

        k_honex_stream_parity<<<1, std::max(32, B)>>>(
            d_z1, d_z2, d_bad, d_states, d_cfg, d_esc, d_nf, d_tau, d_debt, d_drift, B, TOTAL_T);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint8_t> gpu_esc(total_steps), gpu_nf(total_steps);
        std::vector<int64_t> gpu_tau(total_steps), gpu_debt(total_steps), gpu_drift(total_steps);
        CUDA_CHECK(cudaMemcpy(gpu_esc.data(), d_esc, total_steps, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_nf.data(), d_nf, total_steps, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_tau.data(), d_tau, total_steps * sizeof(int64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_debt.data(), d_debt, total_steps * sizeof(int64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_drift.data(), d_drift, total_steps * sizeof(int64_t), cudaMemcpyDeviceToHost));

        int64_t mismatches = 0;
        int64_t finite_steps = 0;
        int64_t finite_escalations = 0;
        int64_t nonfinite_escalations = 0;
        uint64_t trace_hash = 14695981039346656037ULL;

        for (int t = 0; t < TOTAL_T; ++t) {
            for (int b = 0; b < B; ++b) {
                size_t idx = (size_t)t * (size_t)B + (size_t)b;
                float z1 = h_z1[idx];
                float z2 = h_z2[idx];
                float mf = z1 - z2;
                bool ok = (h_bad[idx] == 0u) && std::isfinite(z1) && std::isfinite(z2) && std::isfinite(mf);
                uint8_t ref_esc = 0u;
                uint8_t ref_nf = 0u;
                if (!ok) {
                    ref_esc = 1u;
                    ref_nf = 1u;
                    nonfinite_escalations++;
                } else {
                    int64_t mq = margin_f32_to_q32_clamped(mf);
                    ref_esc = (uint8_t)honex24_c11_step(&ref_st[b], &h_cfg, mq);
                    finite_steps++;
                    finite_escalations += (int64_t)ref_esc;
                }
                if (gpu_esc[idx] != ref_esc || gpu_nf[idx] != ref_nf ||
                    gpu_tau[idx] != ref_st[b].tau_q32 ||
                    gpu_debt[idx] != ref_st[b].debt_q32 ||
                    gpu_drift[idx] != ref_st[b].drift_q32) {
                    mismatches++;
                }
                trace_hash = fnv1a_update_u64(trace_hash, (uint64_t)gpu_esc[idx] | ((uint64_t)gpu_nf[idx] << 8));
                trace_hash = fnv1a_update_u64(trace_hash, (uint64_t)gpu_tau[idx]);
                trace_hash = fnv1a_update_u64(trace_hash, (uint64_t)gpu_debt[idx]);
                trace_hash = fnv1a_update_u64(trace_hash, (uint64_t)gpu_drift[idx]);
            }
        }

        double esc_rate = (finite_steps > 0) ? ((double)finite_escalations / (double)finite_steps) : 0.0;
        bool pass = (mismatches == 0 && nonfinite_escalations == injected_nonfinite);
        if (!pass) all_pass = false;

        if (!first) js << ",\n";
        first = false;
        std::ostringstream hss;
        hss << std::hex << std::setfill('0') << std::setw(16) << trace_hash;
        js << "    {\"B\": " << B
           << ", \"tokens_per_seq\": " << TOTAL_T
           << ", \"total_token_steps\": " << total_steps
           << ", \"regimes\": [\"" << regimes[0] << "\", \"" << regimes[1] << "\", \"" << regimes[2] << "\"]"
           << ", \"injected_nonfinite\": " << injected_nonfinite
           << ", \"nonfinite_escalations\": " << nonfinite_escalations
           << ", \"finite_escalation_rate\": " << esc_rate
           << ", \"mismatches\": " << mismatches
           << ", \"final_seq0_tau_q32\": " << ref_st[0].tau_q32
           << ", \"final_seq0_debt_q32\": " << ref_st[0].debt_q32
           << ", \"final_seq0_drift_q32\": " << ref_st[0].drift_q32
           << ", \"trace_fnv1a_hex\": \"" << hss.str() << "\""
           << ", \"pass\": " << (pass ? "true" : "false") << "}";

        printf("[HONEX_PARITY] B=%d total_steps=%zu injected_nf=%d esc_rate=%.4f mismatches=%lld (%s)\n",
               B, total_steps, injected_nonfinite, esc_rate, (long long)mismatches, pass ? "PASS" : "FAIL");

        cudaFree(d_z1); cudaFree(d_z2); cudaFree(d_bad); cudaFree(d_states);
        cudaFree(d_esc); cudaFree(d_nf); cudaFree(d_tau); cudaFree(d_debt); cudaFree(d_drift);
    }

    js << "\n  ],\n  \"all_pass\": " << (all_pass ? "true" : "false") << "\n}\n";
    js.close();
    return all_pass ? 0 : 1;
}

// ============================================================================
// Mode 3: Full Sustained L2-Cold-Ring Benchmark (with 10 Hz NVML Phase Tagging)
// ============================================================================
template <typename LaunchFn>
static void time_arm_sustained(
    const std::string& phase_tag,
    int warmup_iters,
    int min_iters,
    double min_ms,
    LaunchFn&& fn,
    double& out_mean_us,
    double& out_p50_us,
    double& out_p95_us,
    int& out_iters,
    double& out_wall_s
) {
    for (int i = 0; i < warmup_iters; ++i) fn(i);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Quick probe to determine iteration count >= min_iters and >= min_ms
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < 10; ++i) fn(i);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float probe_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&probe_ms, ev0, ev1));
    double est_ms = std::max((double)probe_ms / 10.0, 0.005);
    int n_iters = std::max(min_iters, (int)ceil(min_ms / est_ms));
    n_iters = std::min(n_iters, 20000);

    std::vector<float> samples_us;
    samples_us.reserve(n_iters);

    set_phase(phase_tag);
    auto t_wall0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iters; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0));
        fn(i);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples_us.push_back(ms * 1000.0f);
    }
    auto t_wall1 = std::chrono::steady_clock::now();
    set_phase("IDLE");

    out_wall_s = std::chrono::duration<double>(t_wall1 - t_wall0).count();
    out_iters = n_iters;
    double sum = 0.0;
    for (float x : samples_us) sum += (double)x;
    out_mean_us = sum / (double)n_iters;
    std::sort(samples_us.begin(), samples_us.end());
    out_p50_us = (double)samples_us[n_iters / 2];
    out_p95_us = (double)samples_us[(int)((n_iters - 1) * 0.95)];

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
}

static int run_bench_mode(int sm_count, const std::string& out_json, double min_ms) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    CublasLtRunner cublas_runner;
    cublas_runner.init();

    const int batches[7] = {1, 2, 4, 8, 16, 32, 64};

    std::ofstream js(out_json);
    js << std::setprecision(10) << "{\n"
       << "  \"mode\": \"bench\",\n"
       << "  \"device_name\": \"" << prop.name << "\",\n"
       << "  \"sm_major\": " << prop.major << ",\n"
       << "  \"sm_minor\": " << prop.minor << ",\n"
       << "  \"sm_count\": " << prop.multiProcessorCount << ",\n"
       << "  \"l2_cache_bytes\": " << prop.l2CacheSize << ",\n"
       << "  \"global_mem_bytes\": " << prop.totalGlobalMem << ",\n"
       << "  \"shapes\": [\n";

    bool first_shape = true;
    for (int si = 0; si < 5; ++si) {
        const ShapeSpec& sp = SHAPES[si];
        ShapeBuffers sb;
        sb.allocate_and_init(sp.N, sp.K, sp.ring_slots, 0x120a5000ULL + (uint64_t)si * 991ULL);

        if (!first_shape) js << ",\n";
        first_shape = false;
        js << "    {\n"
           << "      \"name\": \"" << sp.name << "\",\n"
           << "      \"N\": " << sp.N << ", \"K\": " << sp.K << ", \"ring_slots\": " << sp.ring_slots << ",\n"
           << "      \"gate1_frac\": " << sb.gate1_frac << ", \"sel4_j1b_frac\": " << sb.sel4_j1b_frac << ",\n"
           << "      \"measurements\": [\n";

        bool first_m = true;
        for (int bi = 0; bi < 7; ++bi) {
            int B = batches[bi];
            auto h_X = make_host_activations(B, sp.K, 0xcafe0000ULL + (uint64_t)si * 37ULL + (uint64_t)B);

            __nv_bfloat16* d_X = nullptr;
            __half *d_X_raw_s = nullptr, *d_X_fwht_s = nullptr, *d_X_raw_tc = nullptr, *d_X_fwht_tc = nullptr;
            float *d_X_sum = nullptr, *d_Y = nullptr, *d_Y_part = nullptr;
            CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_X_raw_s, (size_t)B * (size_t)sp.K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_X_fwht_s, (size_t)B * (size_t)sp.K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_X_raw_tc, (size_t)B * (size_t)sp.K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_X_fwht_tc, (size_t)B * (size_t)sp.K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&d_X_sum, (size_t)B * (size_t)(sp.K >> 4) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_Y, (size_t)B * (size_t)sp.N * sizeof(float)));
            size_t part_elems = (sp.N <= 14336) ? ((size_t)8 * (size_t)B * (size_t)sp.N) : (size_t)1;
            CUDA_CHECK(cudaMalloc(&d_Y_part, part_elems * sizeof(float)));

            auto emit_row = [&](const char* arm, const std::string& ptag,
                                double mean_us, double p50_us, double p95_us,
                                int iters, double wall_s, int algo_idx) {
                if (!first_m) js << ",\n";
                first_m = false;
                js << "        {\"B\": " << B << ", \"arm\": \"" << arm << "\", \"phase\": \"" << ptag
                   << "\", \"mean_us\": " << mean_us << ", \"p50_us\": " << p50_us
                   << ", \"p95_us\": " << p95_us << ", \"iters\": " << iters
                   << ", \"wall_s\": " << wall_s << ", \"cublas_algo\": " << algo_idx << "}";
                printf("[BENCH] %-11s B=%2d %-20s p50=%8.2f us mean=%8.2f us iters=%d\n",
                       sp.name, B, arm, p50_us, mean_us, iters);
                fflush(stdout);
            };

            double mean_us, p50_us, p95_us, wall_s;
            int iters;

            // Arm 0: cuBLASLt BF16
            {
                auto plan = cublas_runner.tune(sp.N, sp.K, B, sb.W_bf16, d_X, d_Y);
                std::string ptag = std::string(sp.name) + "__B" + std::to_string(B) + "__cublas_bf16";
                time_arm_sustained(ptag, 16, 100, min_ms, [&](int i) {
                    cublas_runner.run(plan, sp.N, sp.K, B, sb.W_bf16[i % sb.R], d_X, d_Y);
                }, mean_us, p50_us, p95_us, iters, wall_s);
                emit_row("cublas_bf16", ptag, mean_us, p50_us, p95_us, iters, wall_s, plan.algo_idx);
                plan.destroy();
            }

            // Arm 1: SIMT HFMA2 Dual-Projection Joint1b x 4/6
            {
                std::string ptag = std::string(sp.name) + "__B" + std::to_string(B) + "__simt_joint1b46";
                time_arm_sustained(ptag, 16, 100, min_ms, [&](int i) {
                    int r = i % sb.R;
                    launch_simt_joint1b46(sb.Q_j1b[r], sb.S_j1b[r], sb.MU_j1b[r], sb.GATE_j1b[r],
                        d_X, d_X_raw_s, d_X_fwht_s, d_X_sum, d_Y, sb.gs_raw_46, sb.gs_mc_46, sp.N, sp.K, B);
                }, mean_us, p50_us, p95_us, iters, wall_s);
                emit_row("simt_joint1b46", ptag, mean_us, p50_us, p95_us, iters, wall_s, -1);
            }

            // Arm 2: Plain NVFP4 Tensor-Core MMA
            {
                std::string ptag = std::string(sp.name) + "__B" + std::to_string(B) + "__tc_plain_nvfp4";
                time_arm_sustained(ptag, 16, 100, min_ms, [&](int i) {
                    int r = i % sb.R;
                    launch_tc_plain_nvfp4(sb.Q_plain_tc[r], sb.S_plain_tc[r], d_X, d_X_raw_tc, d_Y, d_Y_part, sb.gs_plain, sp.N, sp.K, B);
                }, mean_us, p50_us, p95_us, iters, wall_s);
                emit_row("tc_plain_nvfp4", ptag, mean_us, p50_us, p95_us, iters, wall_s, -1);
            }

            // Arm 3: Dual-Projection Joint1b x 4/6 Tensor-Core MMA
            {
                std::string ptag = std::string(sp.name) + "__B" + std::to_string(B) + "__tc_joint1b46";
                time_arm_sustained(ptag, 16, 100, min_ms, [&](int i) {
                    int r = i % sb.R;
                    launch_tc_joint1b46(sb.Q_j1b_tc[r], sb.S_j1b_tc[r], sb.MU_j1b_tc[r], sb.G_j1b_tc[r],
                        d_X, d_X_raw_tc, d_X_fwht_tc, d_X_sum, d_Y, d_Y_part, sb.gs_raw_46, sb.gs_mc_46, sp.N, sp.K, B);
                }, mean_us, p50_us, p95_us, iters, wall_s);
                emit_row("tc_joint1b46", ptag, mean_us, p50_us, p95_us, iters, wall_s, -1);
            }

            // Arm 4: Fused LM-Head + Top-2 + GPU-Resident Hone-X 24B Epilogue (151936x4096, B in {1, 8, 16, 32})
            if (sp.is_lmhead && (B == 1 || B == 8 || B == 16 || B == 32)) {
                Top2Dev* ws_top2 = nullptr;
                unsigned int* d_done = nullptr;
                HoneX24StateDev* d_states = nullptr;
                uint8_t *d_esc = nullptr, *d_nf = nullptr;
                float* d_margin = nullptr;
                int *d_t1 = nullptr, *d_t2 = nullptr;
                CUDA_CHECK(cudaMalloc(&ws_top2, (size_t)(sm_count * 12) * (size_t)B * sizeof(Top2Dev)));
                CUDA_CHECK(cudaMalloc(&d_done, sizeof(unsigned int)));
                CUDA_CHECK(cudaMemset(d_done, 0, sizeof(unsigned int)));
                CUDA_CHECK(cudaMalloc(&d_states, (size_t)B * sizeof(HoneX24StateDev)));
                CUDA_CHECK(cudaMalloc(&d_esc, (size_t)B));
                CUDA_CHECK(cudaMalloc(&d_nf, (size_t)B));
                CUDA_CHECK(cudaMalloc(&d_margin, (size_t)B * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_t1, (size_t)B * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_t2, (size_t)B * sizeof(int)));

                HoneX24ConfigHost h_cfg = honex24_c11_default_config(6553u);
                HoneX24ConfigDev d_cfg = to_dev_cfg(h_cfg);
                std::vector<HoneX24StateDev> init_st(B, {(1LL << 32), 0LL, 0LL});
                CUDA_CHECK(cudaMemcpy(d_states, init_st.data(), (size_t)B * sizeof(HoneX24StateDev), cudaMemcpyHostToDevice));

                std::string ptag = std::string(sp.name) + "__B" + std::to_string(B) + "__fused_lmhead_honex";
                time_arm_sustained(ptag, 16, 100, min_ms, [&](int i) {
                    int r = i % sb.R;
                    launch_fused_lmhead_honex(
                        (B == 1 ? sb.Q_j1b[r] : sb.Q_j1b_tc[r]),
                        (B == 1 ? sb.S_j1b[r] : sb.S_j1b_tc[r]),
                        (B == 1 ? sb.MU_j1b[r] : sb.MU_j1b_tc[r]),
                        (B == 1 ? sb.GATE_j1b[r] : sb.G_j1b_tc[r]),
                        d_X, d_X_raw_s, d_X_fwht_s, d_X_raw_tc, d_X_fwht_tc, d_X_sum,
                        ws_top2, d_done, d_states, d_cfg, d_esc, d_margin, d_t1, d_t2, d_nf,
                        sb.gs_raw_46, sb.gs_mc_46, sp.N, sp.K, B, sm_count);
                }, mean_us, p50_us, p95_us, iters, wall_s);
                emit_row("fused_lmhead_honex", ptag, mean_us, p50_us, p95_us, iters, wall_s, -1);

                cudaFree(ws_top2); cudaFree(d_done); cudaFree(d_states);
                cudaFree(d_esc); cudaFree(d_nf); cudaFree(d_margin); cudaFree(d_t1); cudaFree(d_t2);
            }

            cudaFree(d_X); cudaFree(d_X_raw_s); cudaFree(d_X_fwht_s);
            cudaFree(d_X_raw_tc); cudaFree(d_X_fwht_tc); cudaFree(d_X_sum); cudaFree(d_Y); cudaFree(d_Y_part);
        }

        js << "\n      ]\n    }";
        sb.free_all();
    }

    js << "\n  ]\n}\n";
    js.close();
    cublas_runner.destroy();
    return 0;
}

// ============================================================================
// Mode 4: Single-Launch NCU / Memcheck Target Mode
// ============================================================================
static int run_single_mode(int sm_count, int N, int K, int B, const std::string& arm) {
    ShapeBuffers sb;
    sb.allocate_and_init(N, K, 1, 0x99990001ULL);
    auto h_X = make_host_activations(B, K, 0x88880002ULL);

    __nv_bfloat16* d_X = nullptr;
    __half *d_X_raw_s = nullptr, *d_X_fwht_s = nullptr, *d_X_raw_tc = nullptr, *d_X_fwht_tc = nullptr;
    float *d_X_sum = nullptr, *d_Y = nullptr, *d_Y_part = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_X_raw_s, (size_t)B * (size_t)K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_fwht_s, (size_t)B * (size_t)K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_raw_tc, (size_t)B * (size_t)K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_fwht_tc, (size_t)B * (size_t)K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_X_sum, (size_t)B * (size_t)(K >> 4) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, (size_t)B * (size_t)N * sizeof(float)));
    size_t part_elems = (N <= 14336) ? ((size_t)8 * (size_t)B * (size_t)N) : (size_t)1;
    CUDA_CHECK(cudaMalloc(&d_Y_part, part_elems * sizeof(float)));

    cudaProfilerStart();
    if (arm == "simt_joint1b46" || arm == "all") {
        launch_simt_joint1b46(sb.Q_j1b[0], sb.S_j1b[0], sb.MU_j1b[0], sb.GATE_j1b[0],
            d_X, d_X_raw_s, d_X_fwht_s, d_X_sum, d_Y, sb.gs_raw_46, sb.gs_mc_46, N, K, B);
    }
    if (arm == "tc_plain_nvfp4" || arm == "all") {
        launch_tc_plain_nvfp4(sb.Q_plain_tc[0], sb.S_plain_tc[0], d_X, d_X_raw_tc, d_Y, d_Y_part, sb.gs_plain, N, K, B);
    }
    if (arm == "tc_joint1b46" || arm == "all") {
        launch_tc_joint1b46(sb.Q_j1b_tc[0], sb.S_j1b_tc[0], sb.MU_j1b_tc[0], sb.G_j1b_tc[0],
            d_X, d_X_raw_tc, d_X_fwht_tc, d_X_sum, d_Y, d_Y_part, sb.gs_raw_46, sb.gs_mc_46, N, K, B);
    }
    if (arm == "fused_lmhead_honex" || arm == "all") {
        Top2Dev* ws_top2 = nullptr;
        unsigned int* d_done = nullptr;
        HoneX24StateDev* d_states = nullptr;
        uint8_t *d_esc = nullptr, *d_nf = nullptr;
        float* d_margin = nullptr;
        int *d_t1 = nullptr, *d_t2 = nullptr;
        CUDA_CHECK(cudaMalloc(&ws_top2, (size_t)(sm_count * 12) * (size_t)B * sizeof(Top2Dev)));
        CUDA_CHECK(cudaMalloc(&d_done, sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(d_done, 0, sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&d_states, (size_t)B * sizeof(HoneX24StateDev)));
        CUDA_CHECK(cudaMalloc(&d_esc, (size_t)B));
        CUDA_CHECK(cudaMalloc(&d_nf, (size_t)B));
        CUDA_CHECK(cudaMalloc(&d_margin, (size_t)B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_t1, (size_t)B * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_t2, (size_t)B * sizeof(int)));
        HoneX24ConfigDev d_cfg = to_dev_cfg(honex24_c11_default_config(6553u));
        std::vector<HoneX24StateDev> init_st(B, {(1LL << 32), 0LL, 0LL});
        CUDA_CHECK(cudaMemcpy(d_states, init_st.data(), (size_t)B * sizeof(HoneX24StateDev), cudaMemcpyHostToDevice));
        launch_fused_lmhead_honex(
            (B == 1 ? sb.Q_j1b[0] : sb.Q_j1b_tc[0]),
            (B == 1 ? sb.S_j1b[0] : sb.S_j1b_tc[0]),
            (B == 1 ? sb.MU_j1b[0] : sb.MU_j1b_tc[0]),
            (B == 1 ? sb.GATE_j1b[0] : sb.G_j1b_tc[0]),
            d_X, d_X_raw_s, d_X_fwht_s, d_X_raw_tc, d_X_fwht_tc, d_X_sum,
            ws_top2, d_done, d_states, d_cfg, d_esc, d_margin, d_t1, d_t2, d_nf,
            sb.gs_raw_46, sb.gs_mc_46, N, K, B, sm_count);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(ws_top2); cudaFree(d_done); cudaFree(d_states);
        cudaFree(d_esc); cudaFree(d_nf); cudaFree(d_margin); cudaFree(d_t1); cudaFree(d_t2);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaProfilerStop();

    cudaFree(d_X); cudaFree(d_X_raw_s); cudaFree(d_X_fwht_s);
    cudaFree(d_X_raw_tc); cudaFree(d_X_fwht_tc); cudaFree(d_X_sum); cudaFree(d_Y); cudaFree(d_Y_part);
    sb.free_all();
    printf("[SINGLE] %dx%d B=%d arm=%s OK\n", N, K, B, arm.c_str());
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = "verify";
    std::string out_json = "out.json";
    std::string arm = "all";
    double min_ms = 500.0;
    int single_N = 4096, single_K = 4096, single_B = 16;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--phase-file" && i + 1 < argc) g_phase_file = argv[++i];
        else if (a == "--min-ms" && i + 1 < argc) min_ms = atof(argv[++i]);
        else if (a == "--arm" && i + 1 < argc) arm = argv[++i];
        else if (a == "--N" && i + 1 < argc) single_N = atoi(argv[++i]);
        else if (a == "--K" && i + 1 < argc) single_K = atoi(argv[++i]);
        else if (a == "--B" && i + 1 < argc) single_B = atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (mode == "verify") return run_verify_mode(prop.multiProcessorCount, out_json);
    if (mode == "honex_parity") return run_honex_parity_mode(out_json);
    if (mode == "bench") return run_bench_mode(prop.multiProcessorCount, out_json, min_ms);
    if (mode == "single") return run_single_mode(prop.multiProcessorCount, single_N, single_K, single_B, arm);
    fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
    return 2;
}
