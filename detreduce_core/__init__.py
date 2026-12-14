"""DetReduce-Core: Order-invariant int64 tree reduction, NVFP4/MUFU.EX2 parity, and RL TSD parity."""

from __future__ import annotations

from .detreduce_core import (
    E2M1_MAX,
    E2M1_POS_VALUES,
    FP8_E4M3_MAX,
    FP8_E4M3_POS_VALUES,
    INT64_MAX,
    INT64_SAFE_CAP,
    ceil_pow2,
    fix_a_sequence_global_scale,
    fix_a_split_kv_attention,
    fix_b2_split_k_gemm,
    int64_tree_sum_checked,
    max_ulp_diff_fp32,
    mufu_ex2_fp32,
    quantize_e2m1_rtn,
    quantize_fp8_e4m3_pos_rtn,
    quantize_nvfp4_blocks16,
    round_fp32,
    safe_radix_shift,
    sha256_fp32_bytes,
    simulate_detreduce_tsd_parity,
)

__all__ = [
    "E2M1_MAX",
    "E2M1_POS_VALUES",
    "FP8_E4M3_MAX",
    "FP8_E4M3_POS_VALUES",
    "INT64_MAX",
    "INT64_SAFE_CAP",
    "ceil_pow2",
    "fix_a_sequence_global_scale",
    "fix_a_split_kv_attention",
    "fix_b2_split_k_gemm",
    "int64_tree_sum_checked",
    "max_ulp_diff_fp32",
    "mufu_ex2_fp32",
    "quantize_e2m1_rtn",
    "quantize_fp8_e4m3_pos_rtn",
    "quantize_nvfp4_blocks16",
    "round_fp32",
    "safe_radix_shift",
    "sha256_fp32_bytes",
    "simulate_detreduce_tsd_parity",
]
