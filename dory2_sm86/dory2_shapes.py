# Copyright 2026 Clean-Room Inference Authors
# SPDX-License-Identifier: Apache-2.0
"""Exact Dory 2.0 4B matrix dimension registry extracted from safetensors headers.

Zero-dependency stdlib module. Supports live extraction from model safetensors
JSON headers (header_model-00001-of-00002.safetensors.json and shard 2) as well
as deterministic manifest verification of the 52-layer (I=14, R=24, O=14)
architecture with elastic recurrent loop depth k in {1, 2, 3, 4} (D_eff = 28 + 24k).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@dataclass(frozen=True)
class MatrixSpec:
    """Single linear projection shape specification (Y = X @ W^T, W is [N, K])."""

    name: str
    out_features: int  # N
    in_features: int   # K
    unique_count: int
    k1_calls: int
    k4_calls: int
    block_kind: str
    fused: bool = False

    def w4_weight_bytes(self, group_size: int = 128, asymmetric: bool = False) -> int:
        _require(self.in_features % group_size == 0, f"K={self.in_features} not divisible by G={group_size}")
        q_bytes = (self.out_features * self.in_features) // 2
        n_groups = self.out_features * (self.in_features // group_size)
        meta_bytes = n_groups * (4 if asymmetric else 2)  # FP16 scale (+ optional FP16 zero)
        return q_bytes + meta_bytes

    def fp16_weight_bytes(self) -> int:
        return self.out_features * self.in_features * 2

    def total_traffic_bytes(self, m: int, group_size: int = 128, asymmetric: bool = False) -> int:
        """Exact DRAM traffic (read W4 + read scales/zeros + read X + write Y) in bytes."""
        w_bytes = self.w4_weight_bytes(group_size=group_size, asymmetric=asymmetric)
        x_bytes = m * self.in_features * 2
        y_bytes = m * self.out_features * 2
        return w_bytes + x_bytes + y_bytes


# Exact Dory 2.0 4B architecture constants (verified from config.json & safetensors headers).
DORY2_HIDDEN_SIZE = 3072
DORY2_INTERMEDIATE_SIZE = 12288
DORY2_VOCAB_SIZE = 131072
DORY2_NUM_LAYERS = 52
DORY2_N_INPUT_LAYERS = 14
DORY2_N_RECURRENT_LAYERS = 24
DORY2_N_OUTPUT_LAYERS = 14
DORY2_NUM_MLP_LAYERS = 23
DORY2_NUM_GDP_LAYERS = 23
DORY2_NUM_ATTN_LAYERS = 6
DORY2_GROUP_SIZE = 128

# Exact unfused per-token runtime GEMV specs verified against both safetensors headers.
# Note: loop_conditioning FiLM heads (gamma_head, beta_head, gate_head, adapter_gate)
# depend only on the sinusoidal loop vector c_i and are precomputable per (i, k).
# Token-dependent runtime projections include all mixer projections, loop_conditioning
# low-rank residual adapter (down_proj 256x3072, up_proj 3072x256), state_update.proj, and lm_head.
DORY2_UNFUSED_SPECS: tuple[MatrixSpec, ...] = (
    MatrixSpec("mlp.up_proj", 12288, 3072, 23, 23, 53, "MLP"),
    MatrixSpec("mlp.down_proj", 3072, 12288, 23, 23, 53, "MLP"),
    MatrixSpec("gdp.v_proj", 9216, 3072, 23, 23, 56, "GDP"),
    MatrixSpec("gdp.out_proj", 3072, 3072, 23, 23, 56, "GDP"),
    MatrixSpec("gdp.z_proj", 3072, 3072, 23, 23, 56, "GDP"),
    MatrixSpec("gdp.k_proj", 1536, 3072, 23, 23, 56, "GDP"),
    MatrixSpec("gdp.q_proj", 512, 3072, 23, 23, 56, "GDP"),
    MatrixSpec("gdp.b_proj", 288, 3072, 23, 23, 56, "GDP"),
    MatrixSpec("gdp.a_proj", 96, 3072, 23, 23, 56, "GDP"),
    MatrixSpec("attn.q_proj", 3072, 3072, 6, 6, 15, "ATTN"),
    MatrixSpec("attn.o_proj", 3072, 3072, 6, 6, 15, "ATTN"),
    MatrixSpec("attn.k_proj", 1024, 3072, 6, 6, 15, "ATTN"),
    MatrixSpec("attn.v_proj", 1024, 3072, 6, 6, 15, "ATTN"),
    MatrixSpec("loop_cond.down_proj", 256, 3072, 38, 38, 110, "LOOP_ADAPTER"),
    MatrixSpec("loop_cond.up_proj", 3072, 256, 38, 38, 110, "LOOP_ADAPTER"),
    MatrixSpec("state_update.proj", 3072, 3072, 1, 1, 4, "STATE_UPDATE"),
    MatrixSpec("lm_head", 131072, 3072, 1, 1, 1, "LM_HEAD"),
)

# Fused drop-in projections (concatenating same-input projections along N):
# - gdp.fused_in_proj = concat(q=512, k=1536, v=9216, z=3072, a=96, b=288) -> N=14720, K=3072
# - attn.fused_qkv_proj = concat(q=3072, k=1024, v=1024) -> N=5120, K=3072
# Collapses k=4 GEMV launches from 783 -> 473 with identical weight bytes & exact outputs!
DORY2_FUSED_SPECS: tuple[MatrixSpec, ...] = (
    MatrixSpec("mlp.up_proj", 12288, 3072, 23, 23, 53, "MLP", fused=False),
    MatrixSpec("mlp.down_proj", 3072, 12288, 23, 23, 53, "MLP", fused=False),
    MatrixSpec("gdp.fused_in_proj", 14720, 3072, 23, 23, 56, "GDP", fused=True),
    MatrixSpec("gdp.out_proj", 3072, 3072, 23, 23, 56, "GDP", fused=False),
    MatrixSpec("attn.fused_qkv_proj", 5120, 3072, 6, 6, 15, "ATTN", fused=True),
    MatrixSpec("attn.o_proj", 3072, 3072, 6, 6, 15, "ATTN", fused=False),
    MatrixSpec("loop_cond.down_proj", 256, 3072, 38, 38, 110, "LOOP_ADAPTER", fused=False),
    MatrixSpec("loop_cond.up_proj", 3072, 256, 38, 38, 110, "LOOP_ADAPTER", fused=False),
    MatrixSpec("state_update.proj", 3072, 3072, 1, 1, 4, "STATE_UPDATE", fused=False),
    MatrixSpec("lm_head", 131072, 3072, 1, 1, 1, "LM_HEAD", fused=False),
)


def extract_shapes_from_headers(header_paths: list[Path]) -> dict[str, Any]:
    """Parse Dory 2.0 safetensors header JSON files and verify exact matrix counts."""
    _require(len(header_paths) > 0, "At least one header JSON path is required")
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    for p in header_paths:
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        for name, meta in raw.items():
            if name == "__metadata__":
                continue
            tensors[name] = (str(meta["dtype"]), tuple(int(d) for d in meta["shape"]))

    # Partition layers into I (0..13), R (14..37), O (38..51)
    layer_kind: dict[int, str] = {}
    layer_mats: dict[int, dict[str, tuple[int, int]]] = {}
    for name, (_, shape) in tensors.items():
        if name.startswith("model.layers.") and len(shape) == 2:
            parts = name.split(".")
            idx = int(parts[2])
            sub = ".".join(parts[3:])
            layer_mats.setdefault(idx, {})[sub] = (shape[0], shape[1])

    block_counts: dict[str, dict[str, int]] = {
        "I": {"GDP": 0, "MLP": 0, "ATTN": 0},
        "R": {"GDP": 0, "MLP": 0, "ATTN": 0},
        "O": {"GDP": 0, "MLP": 0, "ATTN": 0},
    }
    for idx in sorted(layer_mats):
        mats = layer_mats[idx]
        if "mixer.a_proj.weight" in mats:
            kind = "GDP"
        elif "mixer.o_proj.weight" in mats:
            kind = "ATTN"
        elif "mixer.up_proj.weight" in mats:
            kind = "MLP"
        else:
            raise ValueError(f"Unrecognized layer {idx} matrices: {sorted(mats)}")
        layer_kind[idx] = kind
        blk = "I" if idx < 14 else ("R" if idx < 38 else "O")
        block_counts[blk][kind] += 1

    # Count effective k=1 and k=4 calls per canonical spec name directly from headers
    observed: dict[str, dict[str, Any]] = {}

    def _add(spec_name: str, shape: tuple[int, int], k1: int, k4: int) -> None:
        if spec_name not in observed:
            observed[spec_name] = {"shape": shape, "unique": 0, "k1": 0, "k4": 0}
        _require(
            observed[spec_name]["shape"] == shape,
            f"Shape mismatch for {spec_name}: {observed[spec_name]['shape']} vs {shape}",
        )
        observed[spec_name]["unique"] += 1
        observed[spec_name]["k1"] += k1
        observed[spec_name]["k4"] += k4

    for idx, mats in sorted(layer_mats.items()):
        kind = layer_kind[idx]
        mult_k4 = 4 if 14 <= idx < 38 else 1
        prefix = kind.lower()
        for sub, sh in sorted(mats.items()):
            if sub.startswith("mixer.") and sub.endswith(".weight"):
                proj = sub[len("mixer.") : -len(".weight")]
                _add(f"{prefix}.{proj}", sh, 1, mult_k4)
            elif sub in ("loop_conditioning.down_proj.weight", "loop_conditioning.up_proj.weight"):
                proj = sub[len("loop_conditioning.") : -len(".weight")]
                _add(f"loop_cond.{proj}", sh, 1, mult_k4)

    _require("model.state_update.proj.weight" in tensors, "Missing model.state_update.proj.weight")
    _require("lm_head.weight" in tensors, "Missing lm_head.weight")
    su_sh = tensors["model.state_update.proj.weight"][1]
    lm_sh = tensors["lm_head.weight"][1]
    _add("state_update.proj", (su_sh[0], su_sh[1]), 1, 4)
    _add("lm_head", (lm_sh[0], lm_sh[1]), 1, 1)

    # Cross-check against DORY2_UNFUSED_SPECS
    _require(len(observed) == len(DORY2_UNFUSED_SPECS), f"Spec count mismatch: {len(observed)} vs {len(DORY2_UNFUSED_SPECS)}")
    for spec in DORY2_UNFUSED_SPECS:
        obs = observed[spec.name]
        _require(obs["shape"] == (spec.out_features, spec.in_features), f"{spec.name} shape mismatch")
        _require(obs["unique"] == spec.unique_count, f"{spec.name} unique count mismatch")
        _require(obs["k1"] == spec.k1_calls, f"{spec.name} k1 call count mismatch")
        _require(obs["k4"] == spec.k4_calls, f"{spec.name} k4 call count mismatch")

    return {
        "total_tensors": len(tensors),
        "num_layers": len(layer_mats),
        "block_counts": block_counts,
        "k1_effective_layers": 14 + 24 + 14,
        "k4_effective_layers": 14 + 4 * 24 + 14,
        "k1_unfused_gemvs": sum(s.k1_calls for s in DORY2_UNFUSED_SPECS),
        "k4_unfused_gemvs": sum(s.k4_calls for s in DORY2_UNFUSED_SPECS),
        "k4_fused_gemvs": sum(s.k4_calls for s in DORY2_FUSED_SPECS),
        "k4_w4_sym_bytes_body": sum(s.w4_weight_bytes(128, False) * s.k4_calls for s in DORY2_UNFUSED_SPECS if s.name != "lm_head"),
        "k4_w4_sym_bytes_total": sum(s.w4_weight_bytes(128, False) * s.k4_calls for s in DORY2_UNFUSED_SPECS),
        "k4_w4_asym_bytes_total": sum(s.w4_weight_bytes(128, True) * s.k4_calls for s in DORY2_UNFUSED_SPECS),
    }
