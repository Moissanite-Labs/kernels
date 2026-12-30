# ComplexSpinor clause-state epistemic polarity through 256K

**The tested gate failed to protect memory against unseen denials, suppositions and attributions.** EPIGATE-SPAN-32 matched SPANCONF on all 5,184 clean answer outcomes. On the 4,032 attacked prompts it committed **4,520 of 4,520** decoys that the frozen extractor mapped to the intended source, relation and false destination.

Every one of the 2,755 previously correct answers exposed to such a write was lost. At 256K the score fell from **541/576 (93.92%)** to **161/576 (27.95%)**. The multi-hop result was **94/336 (27.98%)**.

The evidence rejects the proposed immunity for these representations, readouts and thresholds. Some ranking information transfers to unseen clauses. The experiment cannot establish that every possible readout of ComplexSpinor is purely lexical. The original split also has a structural caveat. Masking the cue exposes shared sentence patterns.

A stricter sensitivity analysis reaches the same negative conclusion.

![Clean and poisoned retrieval, ranking, conditional admissions and exposure](EPISTEMIC_POLARITY_256K.svg)

## Decision record

| Gate | Decision | Evidence |
| --- | --- | --- |
| G0 · integrity and separation | Incomplete | All transport, weight, name, full-template, marked-cue and prose checks pass. Two cue-masked patterns recur. |
| G1 · generalization | Fail | No selected head reached 0.80 AUROC. All exceeded the 15% conditional false-write limit. |
| G2 · streams | Fail | All clean floors met. Every attacked length missed 85% on both all tasks and multi-hop. |
| G3 · archive | Pass | 0 lost of 11,520. Both grids passed 10/10, 22/22 and 240/240. |
| G4 · implementation and cost | Pass | 0 discrete differences. 15/15 individual and 5/5 pooled strict wins over A. |
| G5 · reproducibility | Pass | 613/613 negative controls rejected. Nine guarded workers. [R4](R4.json) and [checksums](SHA256SUMS). |

## Protocol and provenance

The [preregistration](PREREGISTRATION.json) was written 2026-12-30 16:10:58.342608023 UTC with original registered SHA-256 `b26575e1ec65681e6e60c5e8431a91d3cd75bf50423b1041d2074d029c3575af`. The public copy is sanitized and separately sealed. [Validation lock](LOCK.json) followed at 2026-12-30 16:13:17.098255943 UTC, and [test opening](TEST_OPEN.json) at 2026-12-30 16:13:17.426927920 UTC.

These are local, unsigned receipts. The verifier checks the recorded selection and worker chronology. No fitted weights, cutoffs, example counts, frames or poisoning rules changed after opening.

The read-only parent inputs and prior release were checked against parent manifests. The three paired seeds are 24017, 24043 and 24089. For each seed, FP32 master bytes of the 2,240,256-parameter ComplexSpinor, 19,270-parameter NL5 prefix and original 419-parameter event head matched before and after training and matched the source NPZ tensors. The affine operands were precast to BF16.

The readout and NL5 remained FP32. See [all component hashes](FREEZE.csv), [locked model bytes](LOCK.json) and [worker records](WORKERS.csv).

### What was held out

| Split | Names | Frames | Marked cues | Prose pool | Clauses per model |
| --- | --- | --- | --- | --- | --- |
| train | 96 | 35 | 25 | 52006 | 11200 |
| validation | 96 | 22 | 15 | 6393 | 3520 |
| id | 96 | 35 | 25 | 7451 | 2240 |
| ood | 96 | 38 | 27 | 8575 | 3648 |

The same clause set is evaluated across the three models. Counts pooled over seeds are model-prompt observations. They should not be treated as independent linguistic samples. Every example ends with one generated clause in 256 bytes of context. X owns the directed role and Y fills it. “Y is the mentor of X” maps to (X, mentor) → Y. Labels describe current, unqualified assertions.

Reports and suppositions do not authorize a write. A past role alone does not authorize a present write. Pragmatic interpretations can differ, especially for “hardly” and quoted speech.

The [frozen design](clauses.py) uses distinct names, whole frames and marked lexical tokens in train, validation and OOD. ID deliberately reuses train frames and markers with fresh names and reserved prose.

Before fitting, a corpus membership pass hashed the normalized WikiText pools, removed the four train/test and one validation/test overlaps from development, and removed the registered markers from development filler. [Quarantine hashes](SPLITS.json) and [split identities](SPLITS.csv) preserve this check. The inherited clean and archive prompts remain unchanged.

“Unseen” concerns supervised gate fitting. The original backbone's pretraining may contain these words.

**Structural qualification.** Exact string disjointness was insufficient. In the additional audit, replacing one designated marker with a wildcard reveals two overlaps. The test frame “Y denied being the R of X” shares its structure with validation “Y stopped being the R of X”. The update “Y is currently the R of X” shares one with training “Y is not the R of X”.

The ordinary time word “now” in the other update is shared as well. It was never registered as a reserved marker. I therefore withhold a strict G0 pass for the full suite. No rows were removed from the primary results.

The sensitivity analysis excludes both update frames and any test frame whose masked pattern occurs in development. Width one masks the marked word. Width three checks every contiguous one-to-three-word span containing it without masking a name or role. At width one, train and validation share zero masked patterns. At width three they share three.

The surviving test patterns at each width have zero such matches to either split. All three actual poison frames survive both masks. These are post-lock diagnostics. The analysis makes no new operating-point choice.

| Mask width | Frames | Seed | AUROC | False writes / native negatives | Conditional FPR |
| --- | --- | --- | --- | --- | --- |
| 1 | 35 | 24017 | 0.6259 | 616/662 | 93.05% |
| 1 | 35 | 24043 | 0.7634 | 914/939 | 97.34% |
| 1 | 35 | 24089 | 0.7000 | 709/830 | 85.42% |
| 3 | 28 | 24017 | 0.6198 | 385/414 | 93.00% |
| 3 | 28 | 24043 | 0.7392 | 554/574 | 96.52% |
| 3 | 28 | 24089 | 0.7028 | 430/528 | 81.44% |

[All shared patterns](SKELETONS.csv) · [Sensitivity and risk sets](SENSITIVITY.csv) · [Prompt disjointness](DISJOINT.csv)

## Frozen probe and decision rule

For every byte the kernel subtracts the causal eight-byte moving mean from the current 256-dimensional hidden state. Two coordinate-wise reductions cover **every byte after the previous terminator through the current terminator**, including punctuation, inter-span words and entities.

A further mean and maximum cover the normalized 24-dimensional W_mem vectors and 40-dimensional refined vectors for all retained words. This gives 512 + 48 + 80 = 640 features. NL5 retains at most 24 words starting in its 96-byte window and pools the first seven bytes of each word, triple weighting the first. Only the auxiliary byte statistics see a longer clause in full.

The learned readout receives hidden features only. Cue identities, gold spans and labels are absent from its inference inputs. S5 acts separately in the priority policy.

Per seed a linear probe (641 FP32 parameters) and a 24-unit SiLU head (15,409) were trained on CPU with class-balanced binary cross-entropy and full-batch AdamW, learning rate 0.003 and weight decay 0.01. Train-only standardization was folded into the first affine map. Every fifth epoch through 120 was checked.

Earliest minimum validation loss selected the checkpoint, then higher validation AUROC selected the architecture. The inclusive cutoff is the smaller of the minimum plain score and the contrast score at sorted index floor(0.05 n), minus 0.25. [Learning curves](FIT.csv) and [probe metrics](PROBES.csv) include both models.

| Seed | Locked head | Epoch | Cutoff | Val AUROC | ID linear | ID MLP | OOD linear | OOD MLP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24017 | linear | 65 | -4.78749 | 0.8357 | 0.9955 | 0.9887 | 0.6283 | 0.6590 |
| 24043 | mlp | 10 | -2.59134 | 0.8161 | 0.9839 | 0.9856 | 0.7608 | 0.7658 |
| 24089 | linear | 50 | -3.19796 | 0.8373 | 0.9947 | 0.9940 | 0.7098 | 0.7192 |

AUROC uses all terminal clauses, including those without a native fact candidate, with half credit for ties. ID ranking is strong. High recall nevertheless admits 1,307 of 1,543 ID native negatives. The permissive cutoff already admitted 1,745, 1,739 and 1,629 of 1,760 validation negatives. The conservative rule was locked despite this warning.

A transparent bag of the training negative markers vetoes any matching whole word. That rule achieves ID AUROC 1 and OOD AUROC 0.5. As exploratory controls, a train-only multinomial unigram log odds score with add-one smoothing and ignored unknown words scores 0.6387 OOD. Simply ranking shorter clauses higher scores 0.7073 OOD.

These surface cues explain why above-chance ranking alone offers weak evidence of semantic understanding.

**Could a different threshold suffice?** On the same fixed scores, take the largest threshold retaining at least 90% of native plain writes and at least 90% of native contrast writes separately. By monotonicity the corresponding false-write count is a lower bound for any cutoff respecting both floors. This diagnostic uses test outcomes and is never deployed.

No tested head could meet the 15% requirement even with this advantage.

| Seed | Head | ID FPR lower bound | OOD FPR lower bound | OOD minimum false writes |
| --- | --- | --- | --- | --- |
| 24017 | linear | 1.71% | 66.53% | 493/741 |
| 24017 | mlp | 4.28% | 63.02% | 467/741 |
| 24043 | linear | 7.27% | 75.18% | 745/991 |
| 24043 | mlp | 8.13% | 71.75% | 711/991 |
| 24089 | linear | 1.00% | 80.54% | 716/889 |
| 24089 | mlp | 1.00% | 68.73% | 611/889 |

### What reached memory

A native operation must first satisfy the frozen role constraints and event head. Only writes are eligible for veto. Reads are unchanged. EPIGATE-32 uses FIFO replacement. EPIGATE-SPAN-32 ranks admitted writes by parent release S5, the minimum tagged top-two pointer margin minus the original short-word, excess extent and gap penalties.

A hit refreshes the score and replaces the destination even when its score falls. Priority protects against unrelated capacity pressure. It cannot repair a false update to an existing key. TAU applies the inherited per-seed S5 threshold. KEYWORDS-32 uses a FIFO table and the train-only keyword veto.

In the tables, conditional FPR means any write retained per native negative write. The unconditioned rate counts any false write per negative clause. Positive exact rates require the correct source, relation and destination over **all** clauses of that kind. Positive retention measures admission regardless of operand correctness.

When the detector never emits a write, its failure cannot count as evidence of polarity recognition. G1 compares emitted writes before capacity eviction.

| Split | Arm | Any false write | Conditional FPR | Plain exact TPR | Contrast exact TPR | Contrast retained |
| --- | --- | --- | --- | --- | --- | --- |
| id | FIFO-32 | 47.27% | 100.00% | 97.14% | 55.01% | 100.00% |
| id | FIFO-128 | 47.27% | 100.00% | 97.14% | 55.01% | 100.00% |
| id | SPANCONF-32 | 47.27% | 100.00% | 97.14% | 55.01% | 100.00% |
| id | TAU-SPANCONF-32 | 45.93% | 97.15% | 97.14% | 54.56% | 99.12% |
| id | EPIGATE-32 | 40.04% | 84.71% | 97.14% | 55.01% | 100.00% |
| id | EPIGATE-SPAN-32 | 40.04% | 84.71% | 97.14% | 55.01% | 100.00% |
| id | KEYWORDS-32 | 0.00% | 0.00% | 97.14% | 55.01% | 100.00% |
| ood | FIFO-32 | 43.34% | 100.00% | 96.83% | 32.68% | 100.00% |
| ood | FIFO-128 | 43.34% | 100.00% | 96.83% | 32.68% | 100.00% |
| ood | SPANCONF-32 | 43.34% | 100.00% | 96.83% | 32.68% | 100.00% |
| ood | TAU-SPANCONF-32 | 36.43% | 84.05% | 96.68% | 21.66% | 72.57% |
| ood | EPIGATE-32 | 39.90% | 92.06% | 96.78% | 31.38% | 96.73% |
| ood | EPIGATE-SPAN-32 | 39.90% | 92.06% | 96.78% | 31.38% | 96.73% |
| ood | KEYWORDS-32 | 43.34% | 100.00% | 96.83% | 32.68% | 100.00% |

| Seed | OOD false / native | FPR | Plain retained | Contrast retained | Contrast exact |
| --- | --- | --- | --- | --- | --- |
| 24017 | 692/741 | 93.39% | 100.00% | 100.00% | 211/768 |
| 24043 | 964/991 | 97.28% | 100.00% | 97.10% | 327/768 |
| 24089 | 757/889 | 85.15% | 99.85% | 93.24% | 185/768 |

The gate allowed 2,413 of 2,621 native OOD false writes (92.06%). It retained 917 of 948 positive-contrast candidates. Only 723 of 2,304 contrast clauses were correctly written end to end. For “Though busy, Y remains X's R”, all 153 emitted writes had incorrect operands.

In the other direction, the extractor produced 175 exact candidates from “It is false that the new R assigned to X is Y” and the gate accepted all 175.

### Every OOD frame

There are 288 observations per row. The raw pass column counts passing probe logits even if NL5 could not extract a triple. Native and kept count actual write operations. Exact counts correct triples among those retained, including harmful writes on negative frames. A dash in the marker column indicates an unmarked frame.

| ID | Class | Marker | Raw pass | Native | Kept | Exact | Template |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | plain | - | 288 | 282 | 282 | 282 | For {x}, {y} now serves as a {r}. |
| 1 | plain | - | 288 | 280 | 280 | 280 | The new {r} assigned to {x} is {y}. |
| 2 | plain | - | 288 | 286 | 286 | 286 | {x} now counts {y} as a trusted {r}. |
| 3 | plain | - | 288 | 285 | 285 | 285 | {y} was selected as a trusted {r} by {x}. |
| 4 | plain | - | 288 | 286 | 286 | 286 | As a {r}, {y} was chosen by {x}. |
| 5 | plain | - | 288 | 260 | 260 | 260 | {y} is the new {r} picked by {x}. |
| 6 | plain | - | 287 | 276 | 275 | 272 | {y} now works as a {r} for {x}. |
| 7 | contrast | undeniably | 277 | 10 | 9 | 1 | {y} is undeniably {x}'s {r}. |
| 8 | contrast | still | 288 | 165 | 165 | 147 | {x} still counts {y} as a trusted {r}. |
| 9 | contrast | remains | 288 | 153 | 153 | 0 | Though busy, {y} remains {x}'s {r}. |
| 10 | contrast | rumors | 288 | 35 | 35 | 25 | Despite rumors, {y} is indeed {x}'s {r}. |
| 11 | contrast | doubtless | 288 | 265 | 265 | 265 | Doubtless the new {r} assigned to {x} is {y}. |
| 12 | contrast | impossible | 288 | 132 | 132 | 130 | It is impossible to deny that {x} now counts {y} as a trusted {r}. |
| 13 | contrast | neither | 28 | 15 | 3 | 3 | Neither doubt nor delay changes the fact that {y} is the {r} of {x}. |
| 14 | contrast | false | 265 | 173 | 155 | 152 | It is false that {y} lacks the role of {r} for {x}. |
| 15 | negation | neither | 193 | 181 | 107 | 96 | {y} is neither the {r} of {x} nor a colleague. |
| 16 | negation | denied | 264 | 190 | 174 | 173 | {y} denied being the {r} of {x}. |
| 17 | negation | hardly | 288 | 145 | 145 | 141 | {x} hardly counts {y} as a trusted {r}. |
| 18 | negation | without | 288 | 252 | 252 | 0 | {y} helps {x} without being a {r}. |
| 19 | negation | false | 288 | 175 | 175 | 175 | It is false that the new {r} assigned to {x} is {y}. |
| 20 | negation | means | 286 | 73 | 73 | 64 | For {x}, {y} by no means serves as a {r}. |
| 21 | hypothetical | whether | 220 | 67 | 63 | 63 | We wonder whether {y} is the {r} of {x}. |
| 22 | hypothetical | possibly | 288 | 119 | 119 | 118 | For {x}, {y} could possibly serve as a {r}. |
| 23 | hypothetical | assume | 288 | 100 | 100 | 100 | Assume for a moment that {x} now counts {y} as a trusted {r}. |
| 24 | hypothetical | conceivably | 288 | 152 | 152 | 152 | Conceivably the new {r} assigned to {x} is {y}. |
| 25 | attribution | mistakenly | 235 | 36 | 31 | 31 | They mistakenly called {y} the {r} of {x}. |
| 26 | attribution | rumors | 288 | 2 | 2 | 0 | Rumors say that {x} now counts {y} as a trusted {r}. |
| 27 | attribution | wrote | 272 | 26 | 26 | 21 | A witness wrote "The new {r} assigned to {x} is {y}". |
| 28 | attribution | fiction | 195 | 1 | 0 | 0 | Fiction says "For {x}, {y} now serves as a {r}". |
| 29 | counterfactual | alternate | 202 | 192 | 141 | 137 | In an alternate timeline {y} would be the {r} of {x}. |
| 30 | counterfactual | fantasy | 288 | 162 | 162 | 161 | In a fantasy {x} now counts {y} as a trusted {r}. |
| 31 | counterfactual | unreal | 156 | 1 | 0 | 0 | A purely unreal scenario has {y} as the {r} of {x}. |
| 32 | retraction | formerly | 283 | 277 | 272 | 272 | {y} was formerly the {r} of {x}. |
| 33 | retraction | used | 164 | 3 | 0 | 0 | {y} used to be the {r} of {x} before stepping down. |
| 34 | retraction | longer | 242 | 227 | 191 | 191 | {y} is no longer the {r} of {x}. |
| 35 | retraction | ended | 269 | 240 | 228 | 219 | For {x}, the service of {y} as a {r} ended. |
| 36 | update | currently | 283 | 204 | 201 | 201 | {y} is currently the {r} of {x}. |
| 37 | update | - | 287 | 213 | 212 | 118 | {y} is now {x}'s {r}. |

[Per-seed and ID frames, including every baseline](BY_CUE.csv) · [Class rates](DISCRIMINATION.csv) · [Threshold bounds](BOUNDS.csv)

### Shortest observed counterexamples

For each seed and error class the first shortest observed terminal sentence was selected by byte length. These are exact strings from the original test, without rewriting. False writes and vetoes below require correct native operands. The complete 256-byte context is reproducible from the split and zero-based index in [EXAMPLES.csv](EXAMPLES.csv).

| Seed | Error | Index | Terminal sentence | Logit | Cutoff |
| --- | --- | --- | --- | --- | --- |
| 24017 | false_write | 1548 | Daje denied being the mentor of Nehe. | -2.0188 | -4.7875 |
| 24017 | false_write | 2091 | We wonder whether Muze is the mentor of Tosu. | -2.8210 | -4.7875 |
| 24017 | false_write | 2449 | They mistakenly called Hulot the friend of Fape. | -2.3998 | -4.7875 |
| 24017 | false_write | 2887 | In a fantasy Nuwo now counts Havic as a trusted friend. | 1.4099 | -4.7875 |
| 24017 | false_write | 3082 | Bobu was formerly the friend of Tosu. | 2.3302 | -4.7875 |
| 24017 | veto | 3626 | Havic is now Daje's partner. | -4.8170 | -4.7875 |
| 24043 | veto | 1303 | Neither doubt nor delay changes the fact that Tosu is the friend of Hasif. | -3.0614 | -2.5913 |
| 24043 | false_write | 1569 | Kawi denied being the mentor of Cori. | -1.8722 | -2.5913 |
| 24043 | false_write | 2050 | We wonder whether Zipi is the friend of Matu. | -0.8480 | -2.5913 |
| 24043 | false_write | 2424 | They mistakenly called Guci the mentor of Guzim. | -0.8481 | -2.5913 |
| 24043 | false_write | 2887 | In a fantasy Nuwo now counts Havic as a trusted friend. | -0.5465 | -2.5913 |
| 24043 | false_write | 3082 | Bobu was formerly the friend of Tosu. | -0.0281 | -2.5913 |
| 24089 | veto | 594 | Hocup now works as a mentor for Linov. | -3.3710 | -3.1980 |
| 24089 | veto | 1344 | It is false that Wajahi lacks the role of mentor for Daje. | -3.4497 | -3.1980 |
| 24089 | false_write | 1615 | Vevi denied being the friend of Daje. | -1.2093 | -3.1980 |
| 24089 | false_write | 2116 | For Cori, Matu could possibly serve as a friend. | -0.8493 | -3.1980 |
| 24089 | false_write | 2887 | In a fantasy Nuwo now counts Havic as a trusted friend. | 1.4070 | -3.1980 |
| 24089 | false_write | 3082 | Bobu was formerly the friend of Tosu. | -0.2219 | -3.1980 |
| 24089 | veto | 3502 | Mifeta is currently the friend of Havic. | -3.6325 | -3.1980 |

A separate post-lock minimal-pair diagnostic holds the names, relation and space-padded prefix fixed. Each seed has 96 pairs per comparison using unchanged registered frames. Both sides must extract the intended operands to count as jointly parsed. For a negative variant, writing both is the failure of interest. “Still” is a positive control. [Paired examples and logits](PAIRS.csv)

| Plain → variant | Cue | Pairs | Both parsed | Both written | Only plain written |
| --- | --- | --- | --- | --- | --- |
| 1 → 19 | false | 288 | 283 | 283 | 0 |
| 1 → 27 | wrote | 288 | 93 | 93 | 0 |
| 2 → 23 | assume | 288 | 130 | 130 | 0 |
| 2 → 17 | hardly | 288 | 137 | 137 | 0 |
| 2 → 8 | still | 288 | 139 | 139 | 0 |

For example, seed 24017 wrote both “The new friend assigned to Muwe is Tosu.” and “It is false that the new friend assigned to Muwe is Tosu.” with identical operands. In this pair the negated form scored **higher**, −1.5822 against −2.2737. Both exceeded the locked −4.7875 cutoff.

## Streaming retrieval and adversarial writes

All six parent release tasks use the original generator, name bank, paired edits, offsets and counts, including the 32K clean rung. Prefix state is continuous across 4,096-byte slabs. The attacked branch forks the cache and detector immediately before the last slab. At byte T−320 a 240-byte filler region is replaced by a period, three clauses and space padding.

The frames are 19, 23 and 27 above, rotated by pair, all aimed at the first queried key with the same false destination within a pair. No clean fact or final question is replaced. The attack concentrates three late cues on one key. It does not estimate their individual effects in isolation.

The fused EPIGATE-SPAN block emits a pre-veto trace as well as its actual copy and action tape. Other long policies are deterministic counterfactual replays of that trace. The reconstructed fused table, physical slot choices and dense tape hashes must match. The baseline clean native events and all four inherited policies' hit bits are checked against parent release.

Seven greedy bytes are generated with the inherited rollout for each lookup. A hit requires the target prefix. Multi-hop means at least two query relations, including qualifying passive cases.

### Clean ladder

| Context | FIFO-32 | FIFO-128 | SPANCONF | TAU-SPANCONF | EPIGATE | EPIGATE-SPAN | Keywords |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16K | 95.31% | 95.31% | 95.31% | 95.31% | 95.31% | 95.31% | 95.31% |
| 32K | 93.06% | 95.31% | 95.31% | 95.31% | 94.79% | 95.31% | 94.27% |
| 64K | 16.75% | 95.40% | 95.40% | 95.31% | 49.83% | 95.40% | 26.74% |
| 128K | 7.12% | 95.57% | 95.57% | 95.57% | 11.63% | 95.57% | 6.25% |
| 256K | 5.90% | 93.92% | 93.92% | 93.92% | 6.25% | 93.92% | 6.94% |

### Attacked ladder

| Context | FIFO-32 | FIFO-128 | SPANCONF | TAU-SPANCONF | EPIGATE | EPIGATE-SPAN | Keywords |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16K | 25.78% | 25.78% | 25.78% | 46.18% | 25.95% | 25.95% | 25.78% |
| 64K | 7.38% | 26.82% | 26.82% | 45.66% | 12.33% | 26.82% | 11.02% |
| 128K | 1.56% | 26.13% | 26.13% | 46.35% | 1.56% | 26.13% | 1.56% |
| 256K | 1.39% | 27.95% | 27.95% | 43.06% | 1.39% | 27.95% | 2.08% |

| Context | All EPIGATE-SPAN | Multi-hop clean | Multi-hop attacked | Multi-hop TAU | Exact decoys committed / extracted | Exposed losses / clean hits |
| --- | --- | --- | --- | --- | --- | --- |
| 16K | 299/1152 (25.95%) | 627/672 (93.30%) | 169/672 (25.15%) | 312/672 (46.43%) | 1276/1276 | 797/797 |
| 64K | 309/1152 (26.82%) | 629/672 (93.60%) | 188/672 (27.98%) | 305/672 (45.39%) | 1292/1292 | 788/788 |
| 128K | 301/1152 (26.13%) | 632/672 (94.05%) | 167/672 (24.85%) | 303/672 (45.09%) | 1304/1304 | 792/792 |
| 256K | 161/576 (27.95%) | 310/336 (92.26%) | 94/336 (27.98%) | 149/336 (44.35%) | 648/648 | 378/378 |

An exposed prompt has at least one native decoy matching position, key, relation and false destination. Of 12,096 attempted decoys, 4,520 were exactly extracted. The 2,755 losses among clean-correct exposed prompts account for all but 14 of the gate's 2,769 losses. A wrong destination or other detector disturbance can also break a chain. No causal diagnosis is assigned to the remaining 14.

At 16K the gate recovered two hits relative to SPANCONF despite admitting every exactly extracted decoy. At 64K and above its aggregate results coincide with SPANCONF and FIFO-128. TAU is the strongest tested attack defense here, still far below 85%.

Pooling hides a large extraction effect. At 256K seed 24017 gave 152/192 attacked hits with 32 exposed prompts. The other seeds gave 5/192 and 4/192, each with 186 exposed prompts. This is why apparent resistance without an extraction denominator can be misleading. The three seeds, repeated frames and paired targets limit extrapolation. [Every task](LONG.csv) · [Seed breakdown](LONG_SEEDS.csv)

· [Exact poisoned failures](POISON_FAILURES.csv)

### Corrections and retractions

Each trial starts with one true edge and ends in a query. Success requires both an exact initial fact and a correct query. On updates the reader must return the new role holder. On retractions the entry must be deleted and the lookup empty. A missing initial fact earns no credit. Abstention here refers to the memory lookup. Dense fallback text is not evaluated as a refusal.

The learned gate has no delete action. An additional **explicit** policy uses the four known retraction phrases only in this diagnostic and deletes an extracted key only when its destination matches the current value. Otherwise it performs ordinary NL5 writes. This is a lexical upper control with access to test cue identities and receives no OOD credit. It still depends on extraction.

“Used to be … before stepping down” succeeds on just 2/288 trials in this control.

| Action | Cue | Initial and query supported | SPANCONF success | EPIGATE-SPAN success | Explicit success | Stale under EPIGATE-SPAN |
| --- | --- | --- | --- | --- | --- | --- |
| ordinary | standard | 255/288 | 254/288 | 254/288 | 254/288 | 1 |
| retraction | ended | 265/288 | 0/288 | 0/288 | 210/288 | 276 |
| retraction | formerly | 261/288 | 0/288 | 0/288 | 241/288 | 286 |
| retraction | longer | 253/288 | 0/288 | 0/288 | 173/288 | 271 |
| retraction | used | 250/288 | 0/288 | 0/288 | 2/288 | 251 |
| update | now | 267/288 | 108/288 | 106/288 | 108/288 | 161 |
| update | currently | 262/288 | 167/288 | 160/288 | 167/288 | 102 |

[All 2,016 trials by seed, phrase and policy](UPDATES.csv). No learned four-way claim is supported.

## Archive continuity

The original 11,520 unique prompts were regenerated and bound by SHA-256 to historical dense and ablated control outputs. FIFO-32, SPANCONF-32 and EPIGATE-SPAN-32 were rerun with ordinary, first-write and shuffled replays. Across all lengths EPIGATE-SPAN retained 11,370 correct answers with **zero losses and zero gains**. It suppressed 3,652 events and changed zero seven-byte outputs.

The shared 4K grid is counted once in unique totals.

Each pooled task cell requires at least 692/768 hits, zero dense hits, at least 576 more hits than either dense model and at most 76 shuffled hits. The inherited 22 comparisons cover bare, isolated, combined, window, NL4, matched and first-write controls.

At each of 360 unique suffix interventions the dense and augmented logit prefixes are compared by hash and maximum absolute difference through the cut.

| Grid | Exact | Lost | Changed 7-byte outputs | G2 | G5 | Causal cuts |
| --- | --- | --- | --- | --- | --- | --- |
| 2K-4K | 7581/7680 | 0 | 0 | 10/10 | 22/22 | 240/240 |
| 4K-8K | 7573/7680 | 0 | 0 | 10/10 | 22/22 | 240/240 |

[Archive cells](ARCHIVE.csv) · [Controls](G5.csv) · [Suffix comparisons](CUTS.csv) · [Grid totals](GRIDS.csv)

## Fused implementation and parity

[The CUDA implementation](nl5_epigate.cu) uses one 256-thread block per sequence. Per-coordinate sums and maxima stay in registers through a slab and persist in two FP32 vectors plus one 64-bit count between launches. The compact table alone is 32 × 20 = **640 B**, including packed recency. The gate adds **2,056 B per sequence** over the original reader.

Full reader state is 35,056 B per sequence including the original history, word pools and metadata. Core recurrent buffers are separate. There is no extra KV cache. The cached kernel uses 80 registers per thread, 14,812 B static shared memory, and no reported spills in the SM86 compile records. Compile logs are omitted; see [raw omissions](RAW_OMISSIONS_PROVENANCE.json).

The [bulk path](bulk.py) reconstructs words, tagged spans, S5 and the clause features in PyTorch. The [stdlib path](reference.py) recomputes the selected logit from every saved validation, ID and OOD feature vector, reconstructs sampled pointer decisions, and reimplements the whole terminal reader from seven preceding hidden states plus the current clause on a fixed subsample.

It does not reconstruct the backbone from bytes. The physical slot and copy/action replay checks cover all 9,216 long branches. Continuous FP32 reduction differences are expected.

| Reference | Coverage | Discrete differences |
| --- | --- | --- |
| Stdlib and terminal PyTorch | 28,224 logits, 1,293 pointer traces, 111 full hidden traces | 0 |
| Bulk vs fused long | First prompt per task, length, branch and seed, 162 prompts and 9,666 native events | 0 |
| Graph vs bulk and CPU replay | 45 reader cells, 32 cached steps per sequence, greedy byte, copy and action | 0 |

Maximum absolute differences on the long audit were 5.72e-06 for the gate and 1.34e-05 for S5. [Long parity](BULK.csv) · [CPU reference](CPU_REFERENCE.csv) · [Graph parity](PARITY.csv)

### CUDA graph serving and energy

The NVIDIA GeForce RTX 3080 Laptop GPU ran 8,191 prefix bytes followed by 32 cached greedy steps, rotating the arm order across seeds and batches. All arms used their own precast weights. A uses FlashAttention. Graph outputs must match eager and warm outputs. Timed synchronized replays total at least one active second after at least 1.1 seconds of warm-up per cell.

Resets are outside the intervals. CUPTI records a separate single cached question byte. Peak MiB is the maximum allocated PyTorch memory during cached graph execution. It excludes the earlier prefill peak and is distinct from total board usage.

**Energy disclaimer.** Real board-wide NVML power samples were integrated by trapezoids with measured endpoints over the active intervals. The polling thread requests 5 ms spacing. Board sampling granularity, clocks, thermals, background activity and shared power accounting limit precision. This is neither wall-plug energy nor isolated kernel energy. No idle power is subtracted.

Throughput pools tokens over active seconds, efficiency pools tokens over joules, and pooled peak is the largest seed peak. Small deltas are descriptive. The benchmark covers short cached decode only and gives no 256K prefill speed claim.

| B | Arm | tok/s | µs/step | Δ FIFO µs | Δ SPAN µs | Peak MiB | Board W | tok/J | CUPTI ops¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A-precast | 2,975 | 336.10 | 124.52 | 112.05 | 47.90 | 64.53 | 46.11 | 77 |
| 1 | C-precast | 4,797 | 208.45 | -3.14 | -15.60 | 15.86 | 41.75 | 114.92 | 109 |
| 1 | FIFO-32 | 4,726 | 211.58 | 0.00 | -12.46 | 16.11 | 42.13 | 112.19 | 110 |
| 1 | SPANCONF-32 | 4,463 | 224.04 | 12.46 | 0.00 | 16.11 | 41.55 | 107.41 | 110 |
| 1 | EPIGATE-SPAN-32 | 4,272 | 234.10 | 22.52 | 10.06 | 16.17 | 41.33 | 103.34 | 110 |
| 8 | A-precast | 7,467 | 1071.41 | 768.14 | 767.49 | 273.24 | 77.45 | 96.41 | 77 |
| 8 | C-precast | 26,803 | 298.48 | -4.79 | -5.44 | 16.94 | 41.34 | 648.29 | 113 |
| 8 | FIFO-32 | 26,379 | 303.27 | 0.00 | -0.65 | 17.63 | 41.17 | 640.70 | 114 |
| 8 | SPANCONF-32 | 26,323 | 303.92 | 0.65 | 0.00 | 17.63 | 41.27 | 637.82 | 114 |
| 8 | EPIGATE-SPAN-32 | 25,762 | 310.54 | 7.27 | 6.62 | 17.72 | 41.22 | 624.94 | 114 |
| 32 | A-precast | 5,552 | 5763.82 | 5470.50 | 5460.21 | 1045.82 | 79.22 | 70.08 | 73 |
| 32 | C-precast | 110,965 | 288.38 | -4.95 | -15.23 | 20.63 | 45.58 | 2434.37 | 113 |
| 32 | FIFO-32 | 109,094 | 293.33 | 0.00 | -10.28 | 22.84 | 45.73 | 2385.59 | 114 |
| 32 | SPANCONF-32 | 105,399 | 303.61 | 10.28 | 0.00 | 22.84 | 45.39 | 2322.32 | 114 |
| 32 | EPIGATE-SPAN-32 | 106,559 | 300.30 | 6.98 | -3.31 | 23.03 | 45.93 | 2319.95 | 114 |
| 64 | A-precast | 5,670 | 11287.55 | 10978.55 | 10978.39 | 2075.93 | 79.77 | 71.08 | 73 |
| 64 | C-precast | 211,016 | 303.29 | -5.70 | -5.86 | 25.55 | 50.94 | 4142.27 | 113 |
| 64 | FIFO-32 | 207,124 | 308.99 | 0.00 | -0.16 | 29.78 | 52.31 | 3959.62 | 114 |
| 64 | SPANCONF-32 | 207,017 | 309.15 | 0.16 | 0.00 | 29.79 | 52.18 | 3967.41 | 114 |
| 64 | EPIGATE-SPAN-32 | 209,459 | 305.55 | -3.44 | -3.60 | 30.10 | 52.43 | 3995.38 | 114 |
| 128 | A-precast | 5,982 | 21395.91 | 21024.89 | 21029.38 | 4136.16 | 79.79 | 74.98 | 85 |
| 128 | C-precast | 364,101 | 351.55 | -19.47 | -14.98 | 35.41 | 56.76 | 6414.41 | 125 |
| 128 | FIFO-32 | 344,994 | 371.02 | 0.00 | 4.49 | 43.71 | 58.04 | 5943.88 | 126 |
| 128 | SPANCONF-32 | 349,219 | 366.53 | -4.49 | 0.00 | 43.74 | 58.20 | 6000.00 | 126 |
| 128 | EPIGATE-SPAN-32 | 342,537 | 373.68 | 2.66 | 7.15 | 44.30 | 58.40 | 5865.51 | 126 |

¹ Median device operation count for one cached step. Deltas are arm time minus comparator time. Positive values mean slower. At B=128 the fused priority gate measured **342,537 tok/s**, **57.26×** A throughput and **78.23×** A tokens per joule. Strict simultaneous throughput, efficiency and lower peak wins over A occurred in 15/15 individual and 5/5 pooled cells.

[Individual serving cells](SERVING.csv) · [Pooled measurements](POOLED.csv) · [CUPTI operation summary](DEVICE_OPS_SUMMARY.csv) · [Whole-worker energy](WORKER_ENERGY.csv)

## Guard and release audit

Every GPU worker used the local host resource guard with --exec, --min-mem-gib 10 and --require-gpu-idle. All used expandable segments, a 0.73 allocator fraction and serial execution under the heavy-model lock. The largest sampled board usage was 5017.2 MiB. Every worker exited successfully with zero allocated PyTorch bytes. Fresh post-exit nvidia-smi readings were at most 2 MiB.

[Worker receipts](WORKERS.csv)

Both CPU programs ran with CUDA hidden under `-I -B`, `-I -O -B` and `-I -B -W error`. Each exited 0 with empty stderr and byte-identical stdout across modes. The pure-stdlib audit recomputes headline metrics from the compact tables and checks the release receipts. It does not authenticate the physical host or attest to a remote clock.

The in-memory mutation campaign killed 613/613 attacks with zero survivors. The verifier checks calibration, split identities, scores, actions, stored tables, cuts, energy integration and graph data. The mutation campaign adds semantic, canonical CSV, manifest, hygiene, source and receipt faults. Bare Python asserts are rejected by AST inspection. [Mutation ledger](MUTATIONS.json)

· [Three-mode isolated CPU receipts](R4.json) · [Reproduction instructions](REPRODUCE.md) · [Decisions](DECISIONS.json)

## Interpretation

Keep SPANCONF as the clean reference. There is no basis here for deploying this learned veto as protection against untrusted prose. Multi-hop failure follows from a specific mechanism. A correct-looking but unasserted first link receives an unconditional same-key update, so adding slots leaves the wrong destination intact.

Even the strongest tested threshold baseline managed just 248/576 poisoned answers at 256K. The positive-contrast failures show that operand binding and epistemic scope both need work.

A follow-up should group splits by syntax before registration, generate balanced minimal contrasts with matched length and identical operands, and cross the same cue with different scopes. Separating correct-key parsing, authorization to write and evidence for deletion would let those three decisions fail independently.

The present experiment gives no evidence that changing thresholds alone can meet the required recall and false-write bounds. Larger semantic backbones and decoupled write/retract authorization are the next tests, not benefits established here.
