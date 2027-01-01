# Why the hybrid guarantees stop where they do

The [architecture](UNIFIED_HYBRID_INFERENCE_ARCHITECTURE.md) proves three
conditional results. The [exact checks](verify_unified_hybrid_inference.py)
exercise their assumptions and the failure cases below. The questions that
remain empirical are marked **Open empirical questions**. No timing or learned
quality claim follows from a proof about matrices or bit strings.

## T1 - Prototype, capacity and bug split

| Initial prediction | Exact discrepancy | Discriminating test and disposition |
|---|---|---|
| A finite Schur menu prevents a ratchet. | Two square-zero matrices give gain 4 per pair. The threshold-driven run crosses energy 2 at tick 2. | Freeze the bit only. The amplitude settles at $1/4$. The missing control was the matrix product. |
| Strict linear damping erases any rounded bit. | Nearest rounding fixes both grid units 0 and 1 at rate $3/4$. | Floor halving on the extreme pair loses the distinction at $b$. The precision rule and observable matter. |
| A reversible target gate returns borrowed data. | The dirty four-bit permutation corrupts 8 of 16 words with the right target on every input. | Change the loan protocol. The prefix translation restores arbitrary 16-bit loans. A swap followed by its inverse passes a final snapshot but fails the trace test. |
| A valid decoded answer guarantees a clean publication. | A single bad output bit can decode correctly and spend the next reader's correction budget. | Require zero syndrome and even parity on candidates. Reject all 640 one-flip candidates of the zero word. Correct received singles privately. |
| Two safe incoming edges can share the same old lane. | At numerator 32 each pair passes, yet the combined map gains energy on $(48,1,1)$. | Use the whole defect. Numerators 16 and 16 pass, and the active box stays within $13/8$. |
| A branch test exercises feedback. | With initial numerators $(128,-256,0)$ and the second sign from an unchanged even register alone, the swap can stay off. | Take the second sign from both register parities. Require both decisions, 42 swaps on the mixed stream, and different old trajectories when routing or shear is disabled. |
| Equal path widths imply equal indexing. | On all ones the inclusive 65,536-edge endpoint is 14. Omitting the last edge returns 13. | Fix the sentinel, stamp and end convention. Compare staged shells with the protected trajectory. Exercise rollback of all 1,056 provisional rows on the growth tick. |

These are implementation or hypothesis failures. In each case retest the
repaired version against the same input or a specified changed control.
A test that never takes the adverse branch cannot certify its guard.

## T2 - Basis, metric and representation swap

1. **Schur versus transient gain.** The two-lane controller has Euclidean defect
   determinant $-311/256$ but contracts exactly by $13/16$ in squared $P$-norm.
   Transform the state, drives and decisions together. Alternating the raw matrix
   and transpose provides the control for unaccounted basis changes.

   A common non-Euclidean contraction gives a finite Euclidean block length,
   which may exceed one.

2. **Nominal versus stored coefficients.** With identical reverse dwell, rounding
   at 3 to denominator 32 gives scaled determinant $-732$. At 4, denominator 128
   gives $554384$. Enforce both the intended policy and the actual integer gate.
   Interchanging the two damping rates supplies the all-positive-dwell control.

   Neither a scalar eigenvalue nor a monotone time rule measures the required
   gain.

3. **Records versus working memory.** Holding the stream fixed, the endpoint,
   boundary vector and all-position interfaces require 16, 629 and 53,174 intact
   bits respectively. A change of queries changes the quotient. The 640-bit
   protected record, 96-byte state image, temporary loan, and optional full shell
   table are different charges.

   No inferred cache or compression benefit is counted twice.

4. **Control versus representation.** Changing only C on clean data must preserve
   every decoded state. E must preserve all projected fields. Compare all 16
   masks with a direct rational update. Reassemble each wire report
   independently, including the swap flag. A correct prefix with an inverted
   trigger is a failed transaction.

## T3 - Dual, quotient and inversion tests

| Inverted question | Construction or falsifier |
|---|---|
| Could bounded forced response itself force contraction? | On any frozen legal word inject the normalized homogeneous trajectory at every step. The final vector adds coherently and bounds the $n$-step norm by $K^2/n$. This recovers a finite contracting block. |
| Where does the damped mode's loss go in a symplectic representation? | The inverse transpose on the dual lane amplifies $e_2$ by $4^k$. Restrict to zero dual state with no dual input or separately certify a changed map. |
| Which states must the decoder distinguish? | Difference the modular answers to recover ordinary counts. Track the set of possible exit bits per count prefix. Encode the resulting quotient with mixed radices. |
| Does the inverse certify a clean read? | Subtract $Fr$ from $F(r+d)$ and undo both sweeps. Hold controls fixed and compare intermediate writes across two answers. Selecting a permutation by its own bit can merge both inputs. |
| Can the new channel help while preserving the old one? | Project away the new state and require commutation of the hybrid step including vetoes. Eliminate the new block in the positive-definite test. Disjoint singular directions can admit couplings that a scalar bound rejects. |
| Does a schedule improvement survive swapping the rates? | The transfer sum is swap-symmetric. Increasing only the old retention at fixed shear and new retention can increase transfer while shrinking the allowed stability margin. A trigger can move the selected dwell from 3 to 4. |
| Does full-rank passive steering remove the input budget? | Invert the asymmetric contact map. The unit drop costs 540 by both the Schur quadratic form and edge dissipation. Equal columns annihilate the differential mode. |

The [interference matrix](UNIFIED_HYBRID_INFERENCE_ARCHITECTURE.md#7-destructive-interference-audit)
covers six pairs, four triples and the full transaction. Its controls
separate a changed task from a changed implementation. A direct prefix
with the same swap specifically isolates the borrowed computation.

## T4 - Tight obstruction certificates

**Robust gain.** On a bounded, factor-closed word family with independently
chosen additive disturbances, a common response bound exists exactly when some
product length contracts uniformly. The forward argument in T3 and the reverse
geometric sum in Theorem 1 prove both implications.

A finite one-dimensional Schur menu has a strict maximum modulus below one. A
single higher-dimensional Schur matrix has summable powers. This proves
minimality of the two-dimensional, two-mode switching failure within that
class. Neither argument forces a correlated single trajectory to excite every
unstable direction.

**Symplectic volume.** Preservation of a nondegenerate alternating form
implies absolute determinant one. Strict contraction in a fixed positive
metric forces absolute determinant below one after conjugation. The identity
attains the weak boundary. This excludes the full lift from the strict
contract even before imposing finite precision.

**Information and faults.** With only a fixed binary record and fixed queries,
two distinct answer classes cannot share a record. The count interval,
puncturing and disjoint radius-one balls in Theorem 2 force 629, 630, 639 and
640 bits for the four services. Explicit codes attain each bound.

A three-flip example decodes to another valid class. This settles the stated
channel and leaves transport, scratch and semantic errors outside that
channel. Arbitrary replay requires one bit per source bit for the unrestricted
binary family.

**Growth.** Completing the square proves necessity and sufficiency of the
matrix defect in Theorem 3. Aligned scalar directions attain the ceiling, with
a unit singular value at equality. A frozen old unit mode therefore rules out
strict contraction even with zero coupling.

Within the permitted range the projected transaction preserves the graph by
induction. Reading the new lane in a shared mean or control comparator
violates the hypothesis.

## Remaining falsifiable work

**NO_FORCED_LINK.** The finite investigation does not decide device
throughput, practical memory pressure, learned operand accuracy or perplexity.
The next device test is the frozen integer ABI against the same-route direct
prefix, no-shear and dormant-lane controls. Stop at the first state, report,
restoration or veto mismatch.

Only a clean comparison admits timing. A separate learned-reader test must
score stamped operands, abstentions and closed-latch equality before
interpreting any open-latch quality change. The checksums identify this
reference version and make no claim of a completed hardware experiment.