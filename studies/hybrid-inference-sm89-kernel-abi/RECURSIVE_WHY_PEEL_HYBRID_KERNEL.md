# Why the packed inference checks stop where they do

The [kernel specification](HYBRID_INFERENCE_KERNEL_SPEC.md) separates the physical channel, logical state, ownership protocol and future measurement. Each tier below changes one assumption and names the observation that would overturn the stronger claim.

## T1: Prototype, capacity and implementation errors

| Tempting conclusion | Discriminating control | Disposition |
|---|---|---|
| The endpoint proves the port layout. | On the all-ones stream the inclusive endpoint is 14. Dropping the last event gives 13. Resetting the incoming carry at every tile drops another 62 crossing edges relative to the full path. | Check each digit, every report byte and carry, and the full 63-step inverse. |
| A corrected answer is safe to publish. | Flip any one physical bit. An error-correcting read still returns the right answer. Reusing that dirty word spends the next read's correction budget. | Re-encode and require a clean candidate with the intended digits. Preserve the damaged input on rejection. |
| A preliminary graph update can always be rolled back. | Damage only the last undo record of a suffix, then request rollback. A loop that clears earlier slots as it validates can leave a partial history. | Vote on the entire range first. Test each of 160 bit positions and compare complete pre/post arenas. |
| An expansion test passed because the new lane had no effect. | Force an incoming signal, verify nonzero new state, then introduce an outgoing coefficient. It changes a rounded old coordinate in the ungated control. | Require actual activation and identical old traces, plus rejection of the changed connection. |
| A second timed success proves the kernel ran. | Leave the preceding successful output in place and skip the next launch. Comparing against the same answer can pass. | Poison result and status buffers before every trial. Verify rejection leaves the candidate poison intact. |

## T2: Change representation or metric

**Physical versus semantic codes.** The independent encoder enumerates data columns. The kernel uses bit masks, a lookup table and cross-lane XOR. A valid physical code for an impossible path, a nonzero unused digit or an inconsistent carry must still fail. A fixed reference digest covers 2,224 published reference images and reports.

The independent rational reconstruction covers all 16 mask combinations over 63 ticks. A shared bug in the batch adapter alone cannot explain those comparisons.

**Eigenvalues versus one-step gain.** The strictly triangular block with only entry M01=2 has both eigenvalues zero. Its output on the second unit vector has squared norm four. Even a positive defect determinant admits 2I. Use both diagonal signs and the full determinant.

For the stored two-pass examples, denominator 32 at dwell 3 gives scaled determinant −732, while denominator 128 at dwell 4 gives +554384. Both signs disagree with the corresponding exact nominal decisions. An external policy requiring both decisions must reject disagreement.

**Factor versus sign.** Testing only whether 4·det(S)>0 cannot detect deleting the factor four. Compare the exact numerator and use the strict floor one at M=I/2. Independently mutate the subtraction of the squared cross term. For numerators (4,3,0,3) over 5, 63−144<0 and 63+144>0. These controls exercise distinct mistakes.

**Storage versus throughput.** The 80-byte record answers designated boundaries. The full stamped profile retains every row, witness, ring entry and trusted event bit. A successful 480-byte logical tick can cause more or fewer physical DRAM bytes. Keep the same allocation in the paired read controls and measure actual traffic separately.

## T3: Invert, project and attack the trust boundary

1. **Undo the read.** Subtract the untranslated prefix, add the translated prefix and uncompute both sweeps. Substituting negative digits inverts the answer delta. Changing the initial answer from zero to nine leaves all 374 residue writes unchanged. Endpoints alone would also admit swapping a live value into the loan and swapping it back.

2. **Undo the write.** The witness carries the complete stamped row and prior clock. A valid inverse requires a matching suffix and an earlier all-zero vacancy. Simultaneously flipping the edge in the row, log and ring defeats agreement among replicas. The frozen source bitmap still contradicts it. If authority can change with the replicas, this check loses its premise.

3. **Remove the growth channel.** The frozen route, old-only state projection and identical rounding preserve the old transition. In the full loop the growth-on and growth-off projections agree at each step. A comparator reading the new lane would flip at (128,−129,2). Even zero outgoing matrix entries cannot repair that comparator.

4. **Reverse admission order.** At birth, inject a shell fault after preparing a valid boundary. The original clock, state, and all existing graph bytes must survive. Remove the fault and retry the same input. Throwing away the candidate requires no inverse of the rounded continuous transition.

5. **Challenge the shadow.** Three flips at 0,1,10 on zero decode as last count one. Adding bit 639 produces that clean alternative. The coupled receiver rejects both against an independent snapshot. The standalone decoder exposes the alias so the stronger claim cannot silently enter the contract.

## T4: Tight boundaries and false-bedrock sieve

| Claim | Evidence that survives | Boundary |
|---|---|---|
| SEC-DED | The 640 distinct columns make every two-column XOR nonzero. The parity bit separates single and double substitutions. The exhaustive packed replay tests the implementation. | Reliable decoder, fixed length, at most two substitutions. No independent corruption guarantee for metadata, addresses or semantic proposals. |
| Why 640 bits | At least 1056⁶²·64 distinct boundary vectors are possible by choosing each count below its width. Each such choice leaves a possible exit. Puncturing a length-639 distance-four code would give a length-638 distance-three code, yet 639·1056⁶²·64 exceeds 2⁶³⁸. | Fixed binary record and this query family. The shell profile has a larger contract. |
| Guarded expansion | For [[r,0],[s,t]] the defect determinant is (1−r²)(1−t²)−s². At t=3/5 and s=12/25 the positive ceiling r=4/5 has zero margin. The strict test excludes equality. | Norm contraction of the stored linear map. Rounded state and drives need separate bounds. At couplings 32 and 32 the joint arrow fails even though both isolated tests pass. |
| Undo width and lookup | Five disjoint 32-bit fields round-trip exactly. Full stamps recover the unique shell offset in the fixed universe. | A 160-bit witness is per event. Rollback of m writes takes m witnesses. Exhausting the ring requires a new frame or explicit reset. |
| Atomic publication | One owner, private staging, whole-range validation and completion before a locked reference swap prevent partial publication on a logical veto. | A failed device launch can leave writes indeterminate. Quarantine and reconstruct. No lock-free readers or durable transaction log are assumed. |

**NO_FORCED_LINK.** The CPU pass leaves device compilation, register allocation, synchronization on hardware, power and elapsed time open. The first measured run must replay the packed cases before collecting matched samples.

A learned-reader study would separately need labeled operands, rejection rates, closed-latch equality, held-out token likelihood and a fixed evaluation corpus. No GPU speedup or LLM quality conclusion follows from this verifier.
