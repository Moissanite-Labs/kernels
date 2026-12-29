#ifndef HONEX_24B_H
#define HONEX_24B_H

#include <stddef.h>
#include <stdint.h>

/*
 * Hone-X 24-Byte Strictly-Causal Budget Controller (Portable ISO C11)
 *
 * State layout: exactly 3 x int64_t = 24 bytes (192 bits), zero floating-point
 * arithmetic, zero heap allocation, O(1) integer step complexity.
 *
 * Fixed-point convention: Q32.32 signed integers where 1.0 == (1LL << 32).
 * Target rate p* is specified as p_star_q16 in [1, 65535], representing the
 * exact dyadic rational p* = p_star_q16 / 65536 (so p_star_q32 = p_star_q16 << 16).
 */

#define HONEX24_SCALE32       (INT64_C(1) << 32)
#define HONEX24_SCALE16       (INT64_C(1) << 16)
#define HONEX24_M_MAX_Q32     (INT64_C(256) << 32)
#define HONEX24_TAU_FLOOR_Q32 (INT64_C(1) << 30) /* 0.25 in Q32.32 */
#define HONEX24_DRIFT_MAX_Q32 HONEX24_SCALE32

/* Default target rates (strictly <= nominal 10% / 5% by dyadic floor):
 *   6553 / 65536 = 0.0999908447265625
 *   3276 / 65536 = 0.04998779296875
 */
#define HONEX24_P10_Q16 UINT32_C(6553)
#define HONEX24_P05_Q16 UINT32_C(3276)

typedef struct {
    int64_t tau_q32;   /* Slot 0 (8 B): quantile threshold in [0, M_MAX_Q32] */
    int64_t debt_q32;  /* Slot 1 (8 B): cumulative budget debt in [-d_max_q32, +d_max_q32] */
    int64_t drift_q32; /* Slot 2 (8 B): regime-shift EWMA in [-SCALE32, +SCALE32] */
} HoneX24State;

_Static_assert(sizeof(HoneX24State) == 24, "HoneX24State must be exactly 24 bytes");
_Static_assert(offsetof(HoneX24State, tau_q32) == 0, "tau_q32 must be at offset 0");
_Static_assert(offsetof(HoneX24State, debt_q32) == 8, "debt_q32 must be at offset 8");
_Static_assert(offsetof(HoneX24State, drift_q32) == 16, "drift_q32 must be at offset 16");

typedef struct {
    uint32_t p_star_q16;    /* Target escalation rate in Q0.16, valid [1, 65535] */
    uint32_t kp_pos_shift;  /* Proportional shift when debt > 0 (default: 4) */
    uint32_t kp_neg_shift;  /* Proportional shift when debt <= 0 (default: 9) */
    uint32_t beta_shift;    /* Regime-shift EWMA decay shift (default: 9) */
    uint32_t eta_slow;      /* Stationary Robbins-Monro shift (default: 8) */
    uint32_t eta_med;       /* Moderate-drift shift (default: 6) */
    uint32_t eta_fast_down; /* Fast downward-shift gear (default: 4) */
    uint32_t eta_fast_up;   /* Fast upward-shift gear (default: 2) */
    int64_t  d_hard_q32;    /* Unconditional hard debt cap (default: 16 * SCALE32) */
    int64_t  d_max_q32;     /* Symmetric debt clamp >= d_hard + SCALE32 (default: 256 * SCALE32) */
} HoneX24Config;

/* Portable exact floor division by 2^k (0 <= k <= 62), zero signed-shift UB. */
static inline int64_t honex24_fshr64(int64_t x, uint32_t k) {
    if (k == 0U) {
        return x;
    }
    if (x >= 0) {
        return (int64_t)((uint64_t)x >> k);
    }
    /* Two's-complement exact floor identity for x < 0:
     * Let u = (uint64_t)x = 2^64 + x, so ~u = -1 - x >= 0.
     * floor(x / 2^k) = -1 - floor((-1 - x) / 2^k). */
    uint64_t inv = ~(uint64_t)x;
    uint64_t q = inv >> k;
    return -(int64_t)q - INT64_C(1);
}

static inline int64_t honex24_clamp64(int64_t x, int64_t lo, int64_t hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static inline HoneX24Config honex24_default_config(uint32_t p_star_q16) {
    HoneX24Config cfg;
    cfg.p_star_q16 = p_star_q16;
    cfg.kp_pos_shift = 4U;
    cfg.kp_neg_shift = 9U;
    cfg.beta_shift = 9U;
    cfg.eta_slow = 8U;
    cfg.eta_med = 6U;
    cfg.eta_fast_down = 4U;
    cfg.eta_fast_up = 2U;
    cfg.d_hard_q32 = INT64_C(16) * HONEX24_SCALE32;
    cfg.d_max_q32 = INT64_C(256) * HONEX24_SCALE32;
    return cfg;
}

static inline int honex24_validate_config(const HoneX24Config *cfg) {
    if (cfg == NULL) {
        return 0;
    }
    if (cfg->p_star_q16 < 1U || cfg->p_star_q16 > 65535U) {
        return 0;
    }
    if (cfg->kp_pos_shift > 20U || cfg->kp_neg_shift > 20U || cfg->beta_shift > 20U) {
        return 0;
    }
    if (cfg->eta_slow > 20U || cfg->eta_med > 20U ||
        cfg->eta_fast_down > 20U || cfg->eta_fast_up > 20U) {
        return 0;
    }
    if (cfg->d_hard_q32 < 0 || cfg->d_max_q32 > HONEX24_M_MAX_Q32) {
        return 0;
    }
    if (cfg->d_max_q32 < cfg->d_hard_q32 + HONEX24_SCALE32) {
        return 0;
    }
    return 1;
}

static inline void honex24_init(HoneX24State *st, int64_t tau0_q32) {
    st->tau_q32 = honex24_clamp64(tau0_q32, 0, HONEX24_M_MAX_Q32);
    st->debt_q32 = 0;
    st->drift_q32 = 0;
}

/*
 * Execute one strictly-causal token escalation decision and update the 24-byte
 * persistent state in O(1) pure int64_t arithmetic.
 *
 * Returns 1 to escalate this token, 0 otherwise.
 */
static inline int honex24_step(
    HoneX24State *st,
    const HoneX24Config *cfg,
    int64_t margin_q32
) {
    const int64_t m = honex24_clamp64(margin_q32, 0, HONEX24_M_MAX_Q32);
    const int64_t p_star_q32 = ((int64_t)cfg->p_star_q16) << 16;

    /* 1. Scale-proportional debt feedback (pure int64_t, |prod| <= 2^48). */
    const int64_t scale = (st->tau_q32 > HONEX24_TAU_FLOOR_Q32)
        ? st->tau_q32
        : HONEX24_TAU_FLOOR_Q32;
    const int64_t scale_q16 = honex24_fshr64(scale, 16U);
    const int64_t debt_q16 = honex24_fshr64(st->debt_q32, 16U);
    const uint32_t kp_s = (st->debt_q32 > 0) ? cfg->kp_pos_shift : cfg->kp_neg_shift;
    const int64_t adj_q32 = honex24_fshr64(scale_q16 * debt_q16, kp_s);
    const int64_t tau_eff = honex24_clamp64(st->tau_q32 - adj_q32, 0, HONEX24_M_MAX_Q32);

    /* 2. Strictly-causal escalation decision with unconditional hard debt cap. */
    const int esc = (st->debt_q32 >= cfg->d_hard_q32) ? 0 : ((m <= tau_eff) ? 1 : 0);

    /* 3. Anti-windup raw quantile indicator against tau_t (decoupled from debt cap). */
    const int q_ind = (m <= st->tau_q32) ? 1 : 0;

    /* 4. F_{t-1}-measurable adaptive step gear from persistent drift_q32. */
    const int64_t one_minus_p = HONEX24_SCALE32 - p_star_q32;
    const int64_t hi_fast = honex24_fshr64(one_minus_p, 3U);
    const int64_t hi_med = honex24_fshr64(one_minus_p, 4U);
    const int64_t lo_fast = -honex24_fshr64(p_star_q32 * INT64_C(3), 2U);
    const int64_t lo_med = -honex24_fshr64(p_star_q32, 1U);

    uint32_t eta_shift;
    if (st->drift_q32 >= hi_fast) {
        eta_shift = cfg->eta_fast_down;
    } else if (st->drift_q32 <= lo_fast) {
        eta_shift = cfg->eta_fast_up;
    } else if (st->drift_q32 >= hi_med || st->drift_q32 <= lo_med) {
        eta_shift = cfg->eta_med;
    } else {
        eta_shift = cfg->eta_slow;
    }

    /* 5. Robbins-Monro quantile threshold update (pure int64_t, |delta| <= 2^38). */
    const int64_t err_q16 = (q_ind ? HONEX24_SCALE16 : INT64_C(0)) - (int64_t)cfg->p_star_q16;
    int64_t eta_q16 = honex24_fshr64(scale, 16U + eta_shift);
    if (eta_q16 < INT64_C(1)) {
        eta_q16 = INT64_C(1);
    }
    const int64_t delta_tau = eta_q16 * err_q16;
    st->tau_q32 = honex24_clamp64(st->tau_q32 - delta_tau, 0, HONEX24_M_MAX_Q32);

    /* 6. Cumulative budget debt update (exact telescoping conservation). */
    const int64_t esc_q32 = esc ? HONEX24_SCALE32 : INT64_C(0);
    st->debt_q32 = honex24_clamp64(
        st->debt_q32 + (esc_q32 - p_star_q32),
        -cfg->d_max_q32,
        cfg->d_max_q32
    );

    /* 7. Regime-shift drift EWMA update (bounded in [-SCALE32, +SCALE32]). */
    const int64_t q_err_q32 = (q_ind ? HONEX24_SCALE32 : INT64_C(0)) - p_star_q32;
    const int64_t drift_step = honex24_fshr64(q_err_q32 - st->drift_q32, cfg->beta_shift);
    st->drift_q32 = honex24_clamp64(
        st->drift_q32 + drift_step,
        -HONEX24_DRIFT_MAX_Q32,
        HONEX24_DRIFT_MAX_Q32
    );

    return esc;
}

#endif /* HONEX_24B_H */
