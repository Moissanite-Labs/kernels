# Why exact state survives some reductions and fails in others

**SYMBOLIC_ALGORITHMIC_REFERENCE · NO_PROMOTION**

The [report](TRI_OPERATOR_FINAL_REPORT.md) starts from a discrepancy. A small register bank answers every retained path query, yet a single missing bit can break exact recall. The distinction is which future questions the representation must answer.

## Four levels of explanation

1. **L1 · Observation.** On the 65,536-event stream the packed layout agrees with a full graph at 63 boundaries. An eight-bit rounded pool merges two complementary inputs at length 8,178. These observations use different readers and questions.
2. **L2 · Mechanism.** Path differences telescope. A tile count removes within-tile position. Strict retrieval loses a unique maximum on a tie. Pooling can lose a value even with a unique maximum. Rounding a borrowed register may erase a deposit before the inverse sees it.
3. **L3 · Invariant.** Partition prefixes by the complete vector of required future answers, including any bits owed back. Within one observed cell, distinct classes need distinct surviving states. Reversible transport permutes its retained states. The identities used for cancellation require stable controls and the specified arithmetic.
4. **L4 · Limit.** After fixing the questions, count the classes. After fixing the evaluation schedule, count simultaneous operands and transfers. Changing either premise can change the answer. Neither calculation predicts a device time.

## T1 · Check the implementation and accounting

* **Precision.** The first saturated distractor is indexed from one. The five reported summaries are floors of two central order statistics. The separate pool uses half-up rounding on the output. A seed, tie convention or different observable can move a threshold.
* **Graph.** Carry the last token across each tile. At the largest length the final tile has 64 events. The 3,759 bits include 1,057 for the tile and carry, 1,071 for sums and parity, 1,071 for borrowed words and flags, 288 for indices and 272 for arithmetic and control. Explicit parents cost 756 more bits. Reducing a borrowed word modulo 65,521 without its flag merges 0 and 65,521. Check all words after each query.
* **Isolation.** Return the frozen value before evaluating the closed branch. The diagnostic path may run separately with no shared writes. Protect masks, caches, normalization and random draws. Keep scales, dictionaries, padding and reads local to the isolation unit.
* **Cost.** Count both frame layers, escapes, dimensions, row counters and terminal padding. Charge earlier keys and values, output stores, reservation increases on both workers and bytes copied on migration. Python objects, graph validation, arbitrary-precision arithmetic and temporary device buffers have separate costs.

## T2 · Change representation or metric

| Change | What survives | What changes |
|---|---|---|
| Replace a stored path by its tile counts | All declared boundary differences | Interior locations disappear |
| Encode counts in mixed radix | Exactly 629 persistent bits suffice at the stated geometry | This excludes scratch, integrity and borrowed storage |
| Replace two identical observer rows by independent modes | The nuisance cancels in the difference of the readings with coefficients -1 and 2 | The worst-case noise gain is three in the maximum norm |
| Switch half-up to nearest-even | A collision can still destroy an exact read | The affine restoration witness saturates at signed error -1, while the doubling read loses an exponentially amplified term |
| Compare a lossy frame with its corrected output | Independent modules do not interfere in either case | Only the corrected output is bit-exact, and the full correction expands the data |
| Replace a score matrix by per-query sums | Exact positive-weight outputs agree | Pair work persists in the direct graph, while transfers depend on tiling |

## T3 · Invert the claim and try to break it

* A growing exact lookup table evades the finite-reader witnesses. Conversely, preserving the final path sum cannot repair a misplaced write. The two balanced inputs below give first-boundary accuracy zero for either a substituted program or a swapped pair of labels. Their shared endpoint gives a ceiling of one half.
* At maximum noise one sixth, two clean states yield the same readings. Even an unbounded decoder must fail on one. With errors of opposite sign and magnitude one fifth the nearest decoder silently changes zero to one. A parity check on a freshly encoded wrong answer cannot detect the semantic error.
* A common quantization scale changes the first reconstructed word from 102 to zero when only its neighbor changes. An open unit write changes squared loss by three. A protected dot product can survive while normalization changes the subsequent readout.
* For a single endpoint a running residue and one previous bit suffice. For arbitrary independent late facts a distinguishing suffix forces linear storage. In the nonlinear circuit, recomputation can take four recursive visits per multiplication level. A free replay source or an uncharged traversal stack would change the space comparison.
* Repeated keys reduce 91 evaluations to 63 in the structured example. Distinct keys restore 91. Exact single-token probes distinguish all 64 tested three-value histories. Allowing approximation removes the premise of that lower bound. In dispatch a finishing quantum of one adds zero reservation even when a migrated cache must still move.

### Executable check of the storage bound and matched controls

Run the following Python block from the directory containing the [engine](tri_operator_inference.py). The inequalities bound all binary histories at the fixed geometry. The loop checks the constructive lower family for either incoming bit at each distinct tile width.

```python
from runpy import run_path

engine = run_path("tri_operator_inference.py")
def require(condition):
    if not condition:
        raise ArithmeticError("boundary certificate failed")

require(engine["geometry"](65536) == (17, 1056, 63))
require(62 * 1056 + 64 == 65536)
require(2**628 < 1055**62 * 63 < 1057**62 * 65 < 2**629)
for width in (1056, 64):
    for r in range(width - 1):
        tile = (0,) * (width - r - 1) + (1,) * (r + 1)
        for carry in (0, 1):
            require(sum(a * b for a, b in zip((carry,) + tile, tile)) == r)

for text, expected in (("11010100", 1), ("00101011", 0)):
    tokens = tuple(map(int, text))
    labels, parity = engine["summarize"](tokens, 8)
    tape = [65521, 65535]
    for target, answer in enumerate((expected, 1)):
        require(engine["borrow"](labels, parity, tape, target=target) == answer)
        require(tape == [65521, 65535])
    wrong = [0] + [int(text[i-1:i+1] == "00") for i in range(1, 8)]
    swapped = [word & 1 for _, _, _, word in engine["edges"](tokens)]
    swapped[1], swapped[7] = swapped[7], swapped[1]
    require(sum(tokens) == 4 and wrong == swapped)
    require((sum(wrong[:6]), sum(wrong)) == (1 - expected, 1))
print("PASS boundary bits 629, first-boundary nulls 0/2, endpoints 2/2")
```

## T4 · What the evidence establishes

| Verdict | Scope |
|---|---|
| **T4_CERTIFIED_BEDROCK** | The answer-class bound, 629-bit fixed summary optimum, strict channel radius, exact modular cancellation, isolated closed gate and frame independence under the stated hypotheses follow from explicit constructions or collisions. |
| **T4_CERTIFIED_BEDROCK** | The short-first query tiling attains the minimum key and value reads with no retention across tiles and the specified simultaneous layout. The static balanced dispatch attains half the additive pair work when arrivals are ignored. |
| **FALSE_BEDROCK_SUSPECT** | Universal failure lengths for floating-point attention, inevitable exponential error for every rounded operation, arbitrary online history in square-root space and a twelve-bit archive from this full correction each fail a control or a counting bound. |
| **OPEN_BOUNDARY** | Learned extraction, open-gate utility, approximate attention, runtime eligibility, deadline feasibility and accelerator performance require separate measurements. The 83 zero rewards include refusals and failed attempts. They cannot diagnose a kernel bottleneck. |

The [theory checks](tri_operator_theory.py), [path and codec checks](tri_operator_inference.py) and [schedule checks](frsi_long_seq_operator.py) exercise the finite examples. Their passing outputs do not establish performance outside the specified models.
