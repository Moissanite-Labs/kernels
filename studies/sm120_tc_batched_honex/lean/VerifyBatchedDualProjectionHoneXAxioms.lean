/-
SPDX-License-Identifier: Apache-2.0
Axiom audit for `BatchedDualProjectionHoneX`: verifies all 25 public theorems
depend only on standard Lean kernel axioms (`axioms ⊆ {propext}`, zero `sorryAx`,
zero `Lean.ofReduceBool`, zero `Classical.choice`, zero `Quot.sound`).
-/
import BatchedDualProjectionHoneX

open BatchedDualProjectionHoneX

#print axioms h16_symm
#print axioms h16_orthog_self
#print axioms h16_orthog_ne
#print axioms batched_block_dual_proj
#print axioms batched_dual_proj_gated_partition
#print axioms batched_dual_proj_multi_block
#print axioms scale_factor_commutes
#print axioms pretransform_amortization_strict
#print axioms exact_block_bit_widths
#print axioms joint1b46_vs_bf16_bw_bounds
#print axioms joint1b46_vs_plain_overhead_lt_24pct
#print axioms exceedsRidge_mono_B
#print axioms tc_dominates_simt_above_ridge
#print axioms sm120_concrete_ridge_witness
#print axioms clampInt_bounds
#print axioms fshrInt_eq_ediv
#print axioms honex_step_preserves_box
#print axioms honex_hard_debt_cap_blocks_finite
#print axioms gpu_epilogue_nonfinite_fail_closed
#print axioms gpu_epilogue_preserves_box
#print axioms batched_disjoint_seq_commute
#print axioms batched_fold_preserves_all_boxes
#print axioms mergeTop2_ordered_and_nonneg_margin
#print axioms mergeTop2_comm
#print axioms mergeTop2_assoc
