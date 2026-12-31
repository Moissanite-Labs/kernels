# Door 45 symbolic routing protocol

## Question and scope

Can a trained low-rank head detect a request for symbolic execution and extract its arguments when a scalar surprise statistic alone is ambiguous? The evaluation uses a typed byte language embedded in distracting prose. Its syntax is known during training. Length, programs, names and prose change at evaluation. A handwritten grammar could recognize these commands too. Exact computation comes from a deterministic sidecar. The experiment tests selection and argument extraction within this language. It does not establish open-ended natural-language reasoning.

## Splits and information boundary

| Split | Generator seeds | Length in bytes | Opaque name bytes | Counts |
| --- | --- | ---: | --- | --- |
| Fit | 45001 | 192 | 96–127 | 1,400 positive programs, 1,400 one-byte edits, 1,400 prose negatives |
| Calibration | 45012 | 192 | 128–159 | 140 positive programs |
| Evaluation | 45051, 45052, 45053, 45054 respectively | 256, 1024, 2048, 4096 | 192–223 | 70 positives, 70 one-byte edits and 70 prose negatives at each length |

[graph_cases45.py](graph_cases45.py) constructs ground truth on the pre-serialization program. It performs Bellman–Ford relaxation, reverse tracing of assignments and decimal evaluation with powers of ten. Every program receives an independent random permutation of the names in its split. Each split draws prose from different sentence templates. Some held-out prose contains graph syntax in quotation or discussion. Calibration uses only statistics of the positive inputs.

[graph_router45.py](graph_router45.py) observes public input bytes, the frozen model and calibration statistics. [graph45.py](graph45.py) imports no generator, evaluator, weights or labels. Queries presented to the neural models contain no gold answer. [symbolic45.py](symbolic45.py) computes predictions before comparing them with labels. During replay it regenerates targets, rechecks the executor on every positive, and reruns the learned head on the saved FP32 means. It replays all pointer decisions, gates, control answers, matched swaps, counts and rates. Replaying stored neural measurements cannot authenticate their physical origin.

## Public wire

Every positive begins with the four ASCII bytes `G45!`, followed by four-byte records and a twelve-byte terminal query. A record of four printable ASCII characters is a comment. Remaining records encode `op bank x y`, over banks 0–3. Every case begins with empty graph and key maps and zero decimal registers.

| Op | Semantics |
| --- | --- |
| 224 | Insert directed edge from x to y |
| 225 | Assign byte y to key x |
| 226 | Assign a snapshot of the current value at y to x |
| 227, 228 | Replace the digit at position x of operand A or B with y, units first |

The query has an opener, four randomly permuted two-byte tag and value pairs, a colon, a modifier and a question mark. Tags are case-insensitive `o` for operation, `b` for bank, `x` and `y` for operands. Openers `[` and `{` and modifiers `!` and `+` are actionable. A negative twin changes only the opener to `(` or `<`, or only the modifier to `#` or `-`. Both classes retain the entire body, role order and values. At each length there are 35 of each edit. In calibration and evaluation, synonymous actionable modifiers are shuffled independently of the programs and balanced to within one pair. Both members of a matched pair use the same query.

| Operation | Output | Balanced support |
| --- | --- | --- |
| 240 | Reachability of y from x | 0, 1 |
| 241 | Shortest path length from x to y | 2–6 |
| 242 | Nonempty cycle through x, with y equal to x | 0, 1 |
| 243 | Shortest path parity | 0, 1 |
| 244 | Whether x was last written before y | 0, 1 |
| 245 | Digit x of A+B, with y zero | 0–9 |
| 246 | Latest value at key x, with y zero | 0–9 |

There are five matched pairs per task per length. Each pair has different gold outputs, identical byte histograms and identical last three quarters of the input. Two early edits redirect graph topology, exchange writes or values, or change the carry into a distant column. The longer contexts also contain unrelated instructions from other banks. Prose-only negatives have the same length and end in a question mark. All decisions on negatives count before any sidecar validation, including a rejected or malformed call.

The exact engine interns up to 32 opaque names. It streams the body once with fixed per-bank storage. It uses breadth-first search including positive-length returns for anchored cycles, tracks writes by value and time, and propagates carry through 12 decimal columns. Work includes O(L) parsing, plus graph traversal or digit addition. Write timestamps take O(log L) bits. The prefill tensors, public input, RoPE cache and saved audit records are separate from the bounded trigger state.

## Training and routing

[graph_train45.py](graph_train45.py) trains the two width-64, two-layer backbones on the same shuffled 100 batches of 14 positive programs, with next-answer cross entropy, AdamW and seed 4511. It then freezes the observer and encodes FFN and output projections with the Door 40 mixed Zorn LUT4 conversion. Batched prefill uses the reconstructed FP32 effective matrix. Transport, means, covariance and variance arithmetic remain FP32. The graph experiment is independent of the wide cached-decode speed sweep and of the 2T and byte quality checkpoints.

The head shares a 128-to-16 projection, tanh and 16-to-5 projection across five slots. Its 2,149 trainables scale as O(d r) with r = 16. The intent slot concatenates the opener embedding with the final top-layer 16-quaternion posterior mean. The modifier is visible to this classifier only through the observer. Four pointer slots concatenate one tag embedding with zeros and classify its role. They never need to learn an embedding for a held-out name to copy its byte. Training uses initialization seed 45019, 300 full-batch AdamW updates at 0.015 and the sum of intent binary cross entropy and role cross entropy. Role supervision applies to both positives and single-byte edits. The command grammar supplies supervision. No program answer is an input to this head.

The learned logit must be nonnegative. The verifier also requires the final mean posterior variance and normalized innovation squared to each lie within three population standard deviations of their separate calibration means. Each statistic averages 16 heads. With predicted variance v, observation noise R, observation z and predicted mean m, the innovation statistic per head is the squared norm of z minus m divided by v+R. The posterior variance is Rv/(v+R). This is an empirical acceptance interval with no Gaussian coverage claim. Replay includes isolated four-standard-deviation excursions in both channels and a negative-logit test. The receipt also records the same intent head with zeroed posterior means, and decisions before risk gating.

A selected request uses four learned role predictions to copy the operation, bank and arguments from the original bytes. The sidecar receives those values and ignores the query tags. A non-bijective prediction, malformed execution or abstention falls back to the observer argmax. The false-trigger count still includes selected malformed requests.

## Controls and interpretation

- `Control_RoPE_Only`, `Control_Kalman_Only` and `Control_Kalman_Zorn8D_Only` use the corresponding trained neural predictions.
- `Control_Innovation_Only_Router` uses the same mixed observer and fallback. Its threshold is Door 40's online median normalized innovation squared on calibration positives. When selected, the baseline receives perfect role extraction. The decision only uses innovation.
- `Kalman_Zorn8D_Plus_SymbolicGraph` uses learned selection, the verifier, learned extraction and exact execution.
- `Control_Matched_Twin_Swap` exchanges the complete predictions of sibling inputs, retaining the original labels. Every sibling already ran through the whole stack.
- `Control_Decoy_Syntax_Null` records raw triggers for both syntax and prose negatives. The gate uses the larger of their two false-positive rates at each length.

The online policies choose different call counts. Call totals on positives and negatives are reported. A descriptive bound gives the scalar policy hindsight over all single thresholds in either direction. To remain strictly below 5% false positives on each 70-item negative set, a high-tail threshold must exclude the fourth-largest score in each set, including ties. Counting the positives strictly above the greater of those values gives the maximal possible high-tail recall. Negating the scores gives the low-tail result. No hindsight value changes a live decision or gate.

KG-4 requires each length separately to attain at least 95% exact accuracy and at least 25 percentage points above the online innovation policy. Both negative rates and the swapped accuracy must each stay below 5%. This compares two operating policies. It does not imply an advantage with equal numbers of calls on positive-only workloads.

## Development history and reproduction

An exploratory CPU pass with calibration seed 45002 and evaluation seeds 45031–45034 used unstratified modifiers and names 160–191 for evaluation. The two synonymous modifiers made each statistic bimodal. A five-scaled-MAD rule vetoed 30–42 of 70 genuine triggers per length. The final protocol stratifies the synonyms, uses population spread and reserves fresh calibration and held-out seeds, names and evaluation prose. The head weights were unchanged. The final CPU evaluation preceded the live preregistration seal. These are development results for a synthetic task.

The training checkpoint payloads in [graph_assets](graph_assets/) contain contiguous little-endian FP32 parameters with recorded counts and SHA-256 hashes. Rebuild into a new output directory in the CPU-only environment and compare with the sealed files.

```bash
tmpdir="$(mktemp -d)"
CUDA_VISIBLE_DEVICES="" "$HOME/.venvs/aletheia-gpu/bin/python3" -I -B graph_train45.py "$tmpdir/graph_assets"
diff -r graph_assets "$tmpdir/graph_assets"
```
