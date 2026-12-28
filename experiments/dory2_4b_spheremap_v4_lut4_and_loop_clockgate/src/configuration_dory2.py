# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# Standalone Hugging Face auto_map configuration derived cleanly under Apache-2.0
# from https://github.com/NVIDIA-NeMo/Automodel/pull/5448 and https://github.com/vllm-project/vllm/pull/69214.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone Hugging Face configuration for NVIDIA Nemotron Dory 2.0 4B."""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig

try:
    from huggingface_hub.dataclasses import strict as _hf_strict
except ImportError:  # pragma: no cover

    def _hf_strict(cls):
        return cls


LAYER_TYPES = ("linear_attention", "full_attention", "mlp")
KV_CACHE_MODES = ("per_loop", "last_loop")

# Released Dory 2.0 4B 52-layer pattern (14 input / 24 recurrent / 14 output):
# M = Gated DeltaProduct (23), * = NoPE full GQA (6), - = squared-ReLU MLP (23).
_RELEASED_PATTERN = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
_PATTERN_TYPES = {"M": "linear_attention", "*": "full_attention", "-": "mlp"}


@_hf_strict
class Dory2Config(PretrainedConfig):
    """Configuration class for Dory 2.0 looped GDP-hybrid causal language models.

    Supports ``num_loops`` (``k = 1..4`` or higher), ``recurrent_kv_cache_mode``
    in ``("per_loop", "last_loop")``, optional analytic per-loop KV gauge repair,
    and optional CrystalSpec W4A16/W8A16 quantized linear metadata.
    """

    model_type = "dory2"
    keys_to_ignore_at_inference = ["past_key_values"]

    vocab_size: int = 131072
    hidden_size: int = 3072
    num_hidden_layers: int = 52
    layer_types: list[str] | None = None
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    hidden_act: str = "relu2"
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    initializer_range: float = 0.0162
    recurrent_kv_cache_mode: str = "per_loop"
    use_analytic_kv_gauge_adapter: bool = False
    kv_gauge_adapter_mode: str = "affine_diag"
    kv_gauge_adapter_rank: int = 2
    precompute_loop_conditioning: bool = False
    crystalspec_quant_config: dict[str, Any] | None = None
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 11
    pad_token_id: int | None = 11
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs: Any) -> None:
        if self.layer_types is None:
            if self.num_hidden_layers == len(_RELEASED_PATTERN):
                self.layer_types = [_PATTERN_TYPES[ch] for ch in _RELEASED_PATTERN]
            else:
                raise ValueError("layer_types must be explicitly provided when num_hidden_layers != 52")
        else:
            self.layer_types = list(self.layer_types)
        super().__post_init__(**kwargs)

    @property
    def recurrent_attention_layer_indices(self) -> list[int]:
        """Layer indices of the NoPE GQA layers inside the shared recurrent block."""
        start = self.n_input_layers
        end = start + self.n_recurrent_layers
        return [idx for idx in range(start, end) if self.layer_types[idx] == "full_attention"]

    def validate_layer_type(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length {len(self.layer_types)} != num_hidden_layers {self.num_hidden_layers}"
            )
        unknown = sorted(set(self.layer_types) - set(LAYER_TYPES))
        if unknown:
            raise ValueError(f"Unsupported Dory2 layer types: {unknown}")

    def validate_architecture(self) -> None:
        partition = (self.n_input_layers, self.n_recurrent_layers, self.n_output_layers)
        if min(partition) < 0 or sum(partition) != self.num_hidden_layers:
            raise ValueError(
                "n_input_layers + n_recurrent_layers + n_output_layers must equal num_hidden_layers"
            )
        if self.n_recurrent_layers < 1 or self.n_recurrent_loops < 1 or self.loop_conditioning_max_loops < 1:
            raise ValueError("n_recurrent_layers, n_recurrent_loops, and loop_conditioning_max_loops must be >= 1")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
        if self.loop_conditioning_hidden_size % 2 != 0 or self.loop_adapter_rank < 0:
            raise ValueError("loop_conditioning_hidden_size must be even and loop_adapter_rank >= 0")
        if self.hidden_act != "relu2":
            raise ValueError(f"Dory2 only supports hidden_act='relu2', got {self.hidden_act!r}")
        if self.tie_word_embeddings:
            raise ValueError("Dory2 requires tie_word_embeddings=False")
        if self.recurrent_kv_cache_mode not in KV_CACHE_MODES:
            raise ValueError(
                f"recurrent_kv_cache_mode must be one of {KV_CACHE_MODES}, got {self.recurrent_kv_cache_mode!r}"
            )


__all__ = ["Dory2Config", "KV_CACHE_MODES", "LAYER_TYPES"]
