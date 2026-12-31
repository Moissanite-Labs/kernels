# Deterministic graph layer with a clean-scratch reversible permutation gate

**Status** · `SYMBOLIC_ALGORITHMIC_REFERENCE` · `NO_PROMOTION` for learned extraction, device performance and benchmark improvement. Every claim below is exact finite algebra over stdlib `int`/`Fraction`; no GPU wall-clock, perplexity or leaderboard claim is made or implied (`NO_FORCED_LINK`). The companion script `graph_scratch_operator.py` is self-contained and verifies every numbered claim with non-vacuous two-path checks.

## 0. Scope and boundary

Probabilistic attention and state-space blocks dilute exact structured facts with distance (softmax mass decay, rounding collisions, argmax ties). This layer complements them; it does not replace them; it answers a **declared typed query family** (stamped graph differences and shell-indexed facts) with exact deterministic integer arithmetic. Arbitrary exact history queries still require linear storage somewhere; this layer answers only the declared family and says so.

The operator is `G = (V, E, S_scratch)`: a finite vertex set `V`, a stamped typed-edge log `E`, and a clean-scratch witness register `S_scratch` of `K` slots.

## 1. Clean-scratch reversible permutation gate

**Registers.** Each scratch slot holds one 16-bit word, split as `(residue mod 65521, overflow bit)`. All 65,536 patterns round-trip exactly; a plain reduction mod 65,521 would alias `0` and `65,521`; the overflow bit is what separates them (verified exhaustively). Gate arithmetic touches residues only; overflow flags ride in a separate bank, untouched.

**Rest-point semantics (fail-closed).** `words()` rejoins slots to 16-bit words and is valid **only at rest points** (before/after a gate). Mid-flight residue writes keep the slot's overflow flag, so a dirtied pair may be noncanonical; `words()` then **raises** (`joined word range`) instead of silently aliasing; it cannot merge `0` and `65,521`. Rest-point tape loads go through `load()`, which validates every word. This is the mechanical answer to residue/overflow cross-slot aliasing: noncanonical pairs fail loud, never silent.

**Elementary gates.** Row update (`x_i += c·x_j`), translation (`x += s`), answer update (`y += δ`). Each carries an explicit inverse (negate the increment; reverse the sweep direction) and a **3-bit control tag** (2-bit opcode + 1-bit operand-stability flag). The tag is **earned by enumeration, not assumed**: every row-update gate instance in a composite read is verified read/write-disjoint exactly (`j < i`, strictly lower triangular; 28 instances at `K = 8`), the translation reads the separate control register (stability verified), and the answer update is confined to the answer register (trace non-interference verified). The inverse is constructed, never searched.

**Read gate (borrowing identity).** For a strictly lower-triangular predecessor matrix `A` over `Z/MZ`, `F = (I−A)⁻¹` is applied by increasing-row additions and inverted by decreasing-row subtractions (on a path, `F` is the inclusive prefix sum). The read gate uses four sweeps, two translations and two answer updates:

1. sweep `x ↦ Fx`, subtract coordinate `j` from `y`, undo the sweep;
2. translate by `s`, sweep, add coordinate `j` to `y`, undo sweep and translation.

Net map: `(x, y) ↦ (x, y + [Fs]_j)`; by linearity `F(x+s) − Fx = Fs`, so the answer delta depends only on `s`, never on the borrowed tape. The scratch is restored **bit-identically, including overflow bits**. The inverse gate is the same construction with `s` negated; composition is exact: `R_{s1} ∘ R_{s2} = R_{s1+s2}`. Verified exhaustively on small finite domains: **76,519 net-map/inverse checks** at moduli 7 and 11 over the full declared `(x, y, s, j)` domains (the `s` iterator is materialized, so every combination executes), on 64 production-modulus stateful trials, on the noncanonical overflow-pattern tape, and on the full chain instantiation (section 5).

**Non-interference audit (reversibility alone is not enough).** A before/after comparison cannot see mid-flight contamination: a swap gate that writes answer data into a scratch slot and restores it **round-trips** (the before/after audit passes) while leaking live data mid-flight. The script demonstrates this concretely, then shows the trace audit has teeth: the full mid-flight residue trace of the clean read gate (6 vectors × `K` slots × 16 bits = `96K` bits; a separate, larger witness than the `16K+16` restore audit, see the ledger below) is **identical for two different answer values** (answer data never enters scratch), while the swap gate's trace differs. Answer-register disjointness, control-vector stability, and bit-identical restore are all verified separately.

**Write gate.** The edge log is append-only with globally unique strictly increasing stamps, over a **declared 32-bit universe**: at most `2^32−1` vertices, at most `2^30` relations, stamps in `[1, 2^32−1]`, one event = four unsigned 32-bit words (128 bits), clock = 32 bits. Field ranges are **enforced by validation** (7 out-of-universe patterns rejected exactly), not assumed. Write = append (valid iff `event.stamp == clock`); inverse = truncate-last (valid iff `log[-1].stamp == clock−1`). Verified as an exact bijection on all 6,175 log states up to length 3 over an 18-event alphabet. **Undo witness: exactly 160 bits** (128-bit event + 32-bit clock); independent of `|V|` and `|E|` **within the declared universe**.

**Zero cross-slot aliasing.** (a) The modular slot address `(⌊x+1/2⌋−1) mod S` collides; exactly 192 colliding key pairs on 128 keys into 32 slots (verified by enumeration); distinct keys overwrite each other. (b) This layer uses direct exact indexing, injective on the live address set (verified). (c) The answer register is disjoint from all scratch slots; only `y` moves, by exactly `[Fs]_j`, and the mid-flight trace proves no answer data enters scratch. (d) The control vector `s` lives in a separate clean register, verified unchanged. (e) Every borrowed slot is restored bit-identically at rest.

**Fixed-geometry verification ledger.** What is independent of `|V|`, `|E|` and the shell horizon `L` is the **per-gate witness at fixed deployed scratch geometry `K`**; not `K` itself:

| Witness | Exact bits | Depends on |
|---|---|---|
| Per-elementary-gate control tag | 3 | nothing (backed by exact operand-disjointness enumeration) |
| Write-gate undo (inside the 32-bit universe) | 160 | nothing within the universe |
| Read-gate restore audit | `16K + 16` | deployed scratch geometry `K` only |

**Derivation of `16K + 16`:** one before-snapshot of the `K` scratch words (16 bits each = `16K` bits) plus one 16-bit answer register, compared **streaming** after the gate (word by word, answer last); no full-state copy is needed. The mid-flight non-interference trace of section 1 is a **different, larger witness**; 6 residue vectors × `K` slots × 16 bits = `96K` bits (before overflow/metadata); used only for the answer-independence check and **explicitly excluded** from this `16K + 16` restore-audit line; the trace is not implied to be `16K + 16` bits.

`K` itself **grows with chain length `T`**: `K = 3, 8, 18, 63` at `T = 64, 512, 4096, 65536` (audit 64, 144, 304, 1024 bits respectively), and the shell table grows `2^S − 1 = O(L)` entries (15 at `L = 16`, 16,383 at `L = 16,384`). At fixed `K = 63` the per-gate audit is exactly 1,024 bits whether the horizon is `L = 16` or `L = 16,384`; the table grows, the per-gate audit does not.

## 2. Multi-scale shell addressing for long context

Dyadic shells: `shell(d) = ⌊log2 d⌋` holds distances `[2^s, 2^{s+1})`. Each shell `s` carries a direct-index table `T_s[offset]`, `offset = d − 2^s`; total entries `2^S − 1 = O(L)`. Retrieval is 3 exact integer ops + 1 index; **0 probabilistic decay, 0 softmax dilution**: the looked-up slot *is* the fact.

**Injectivity bounds over the declared horizon** (exact enumeration at every `L`): the `(shell, offset)` address map is injective; `L−1` distinct cells for `L−1` distances; while **shell-only** addressing (shell index alone, no offset) collides exactly `(L−1) − S` times (e.g. 16,369 collisions at `L = 16,384`). Shell-only addressing is therefore rejected as an addressing scheme; the offset is mandatory.

Verified at every horizon `L ∈ {16, 64, 256, 1024, 4096, 16384}` with `N = L−1` stored facts (up to 16,383):

| Null | Mechanism | Exact result |
|---|---|---|
| Exact shell lookup | direct `(shell, offset)` index | **0 errors at every L** |
| Scrambled address | per-shell offset rotation derangement | `L−2` mismatches (shell 0 survives) |
| Shell-only addressing | shell index alone | `(L−1)−S` **excess repeats** (each distance beyond the first in its shell) and colliding **pairs** enumerated separately; both printed per `L` (e.g. at `L = 16,384`: 16,369 excess repeats, 44,731,051 pairs) |
| Probabilistic decay | strict argmax on exact weights `w_d = 2^{−d}` with a co-matching distance-1 distractor | `L−1` failures (distance-1 tie fails strict argmax; every larger distance loses strictly; integer form `2 > 2^d` verified equivalent to the `Fraction` comparison on samples) |

Softmax dilution, exact `Fraction` masses of a target at distance `d*` among `D` co-matching distance-1 distractors: `d*=16, D=1 → 1/32769`; `D=16 → 1/524289`; `D=256 → 1/8388609`; `D=4096 → 1/134217729`; mass → 0 as distractors grow, while shell-lookup error stays exactly 0 as `N` grows to 16,383.

## 3. Interface seam with the non-normal state-space guard

Typed handoff record between the continuous block (guarded by the exact 3-scalar Sylvester test `I − MᵀM ≻ 0` for 2×2 `Fraction` blocks: `1−(a²+c²) > 0`, `1−(b²+d²) > 0`, `1−‖M‖²_F+(det M)² > 0`; the same scalars the ratchet guard exposes) and this discrete layer. Numeric fields are exact ints or exact `Fraction`s carried as numerator/denominator pairs; `gate_open` is a Boolean flag:

`(addr_hash, shell, offset, payload, h_num, h_den, q_num, q_den, r_num, r_den, inj_num, inj_den, gate_open, block)`

where `block = (ba, bb, bc, bd)` carries four exact `Fraction`s (the guarded 2×2 block) and `gate_open ∈ {False, True}` is Boolean.

**`gate_open` is consumed by the contract.** A closed record must carry a **zero injection delta** (`inj = 0`); an open record must carry **exactly the bounded residual** as its delta (`inj = r`, `|inj| ≤ 2^{−gb}`). Flipping the flag on any record with nonzero residual therefore changes acceptance; verified as a corruption mode with exact counts (3,570 trials, 3,564 rejections; the 6 accepts are flag flips on exactly-zero-residual records, where the injection is a no-op either way; 3 zero-residual records × 2 flag states, documented).

**Two independent code paths, fail-closed acceptance.** The continuous side packs addresses by shift/or, hashes, and quantizes with `math.floor`. The discrete side re-derives shell/offset **from the payload alone**, re-packs by multiplication, re-hashes, re-quantizes with pure integer arithmetic, recomputes the guard scalars from the carried block, and only then retrieves. Any cross-path mismatch rejects **before** retrieval. Verified evidence (each item below compares two independently computed paths or a pre/post snapshot, scoped as stated):

- **Conservation:** 510/510 clean handoffs (closed + open) accepted with retrieved payload == sent payload; 0 clean rejections.
- **Corruption null:** 3,570 corrupted records (payload scrambled, hash corrupted, offset scrambled, guard-failing block, residual corrupted, quantized value corrupted, gate flag flipped) → **3,564 rejections, 0 false accepts**; the 6 accepts are exactly the flag flips on zero-residual no-op records (`3,570 − 2×3 = 3,564`, checked exactly).
- **Hash-collision bound:** exact enumeration over all 16,383 declared addresses at the full modulus → **0 collisions, checked with `check(coll == 0)`**; this full-modulus injectivity is the actual collision-safety boundary. Reduced-modulus demo (mod 64), scoped honestly: payload re-derivation rejects a field/payload-**mismatched** record, but a **self-consistent** record carrying a colliding hash is **accepted even by full acceptance**; payload consistency cannot catch a fully consistent collision, so collision safety rests on full-modulus injectivity over the declared universe, not on the payload check.
- **Guard consumed fail-closed:** pass-block scalars `71/100, 119/144, 2591/4800` accepted; fail-block scalars `-129/100, …` rejected (every record carrying the fail block is rejected).
- **Bounded residual, two paths:** residual `r = h − q(h)` on the dyadic grid `2^{−gb}` (`gb = 8`, round-half-away-from-zero); `|r| ≤ 2^{−(gb+1)}` exactly; the discrete side's independent integer-only quantizer agrees with the continuous `math.floor` path on all 130 trajectory coordinates, and corrupted residual/quantized fields are rejected.
- **Closed/open gate:** the closed branch returns the pre-gate snapshot **before evaluating the side argument** (a poison delta that records any evaluation stays at 0 evaluations, 65/65), giving bit-identical downstream state; the open branch `h′ = h + γΔ` respects the cap `|γΔ|_∞ ≤ 2^{−gb}` and the downstream delta is bounded exactly by `cap × max-row-sum` (65/65).

## 4. Obstructions honored

- *Projection/transport/graph conflation* (relational spec section 5): this layer never projects away a distinction needed by a future declared query (typed keys, exact lookup); transport borrows scratch only through the reversible identity, with the non-interference trace audit proving no live data enters scratch mid-flight; graph writes are append-only stamped, so no overwrite aliasing exists to undo.
- *Joint capacity*: arbitrary exact history queries still need linear storage; the declared family here is boundary differences and shell-indexed facts. Every catalytic answer is cross-checked against direct telescoped sums; stamped-log replay additionally agrees on every chain with `T ≤ 4096` (`T = 65536` is telescoped-only, printed as `replay agrees = 0`).
- *Rounded uncomputation*: no rounding occurs inside the gate; all arithmetic is exact mod 65,521 on residues with overflow flags carried separately; rounding appears only at the typed seam, where it is bounded and two-path verified.

## 5. Chain instantiation (reference geometry)

Binary chain of `T` tokens `b_0..b_{T−1}` over positions `0..T−1`, emitting `LINK(i−1, i, b_{i−1}b_i)` for `i = 1..T−1` (`T−1` stamped edges, stamps `1..T−1`); `diff(0, end)` = sum of edge payloads with `v < end`, where `end = min(T, (j+1)B)` at boundary `j`. Block geometry `L = ⌈log2(T+1)⌉`, `B = ⌈√(TL)⌉`, `K = ⌈T/B⌉`; block labels `s_j` (the `i = 0` term is 0); catalytic read at every boundary `j` answers `[Fs]_j`. Verified at `T ∈ {64, 512, 4096, 65536}`; including the reference triple `(L,B,K) = (17, 1056, 63)` at `T = 65536`; with every answer equal to the direct telescoped sum, every scratch tape restored bit-identically, every inverse gate restoring the answer, and stamped-log replay agreeing on every chain with `T ≤ 4096` (independently re-verified from the spec text alone).

## 6. Verification and release checks

- `graph_scratch_operator.py`: self-contained, stdlib only, **0 float constants, 0 assert statements** (AST-verified), `check()` raises `ArithmeticError`.
- Three release modes `python3 -I -B`, `python3 -I -O -B`, `python3 -I -B -W error`: **byte-identical stdout** (SHA-256 `f923114fddf630cad37907a6cb445298e048cfba13396c59316e9ea182820e1b`), **0 B stderr**, **no bytecode cache** (`PYCACHE=0`), exit 0, ~1 s per run.
- Adversarial replay: six rounds of findings by the independent reviewer are all repaired and re-verified; residue/overflow join semantics; tautological seam checks; unbounded-universe 160-bit claim; printed-but-unverified tag/ledger/collision claims; unconsumed `gate_open`; doc-only field-type and audit-derivation precision; and the latest round: one-pass `product` generator burning out after the first `(x,y)` pair (now materialized; 76,519 exhaustive checks over the full declared domains), chain event-convention mismatch between code and spec text (now `T−1` edges `LINK(i−1,i,b_{i−1}b_i)` for `i = 1..T−1` with replay filter `v < end`, independently re-verified from the spec text), an overbroad reduced-modulus claim (now scoped: self-consistent colliding records are accepted even by full acceptance; safety rests on full-modulus injectivity), explicit shell collision metrics (excess repeats vs pairs), and a duplicate bad-event pattern (replaced). Independent 0-shared-code oracle replay: PASS (1,153,915 exact checks and 87 matched nulls; see the final receipt and manifest). File digests are cited in the board post; the sealer assembles `SHA256SUMS.txt`.
