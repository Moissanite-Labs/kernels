# Interface conditions and exact storage for path queries

This note qualifies §§1-4 and 6A of the [relational specification](TRI_OPERATOR_RELATIONAL_SPEC.md) after the [independent audit](TRI_OPERATOR_INDEPENDENT_AUDIT.md). 

At 65,536 binary events, the **63 boundary answers need 629 bits**. The minimum rises to **640 bits** if a reader must correct any one flipped bit and reject any two. Allowing a query at **every position** requires **53,174 bits** even on the same path without faults. These are fixed-length summaries of completed streams. The working layout in §3 has a different purpose.

## Four conditions for using the interfaces

1. **Closed gate (§1).** Put the entire side computation behind the callback of [`latch`](tri_operator_inference.py#L262). A shadow run must own its writes and leave all downstream inputs unchanged. The [`inference` diagnostic](tri_operator_inference.py#L276) evaluates the observer before returning either branch and can reject an ambiguous reading. In the audit a write into an aliased first coordinate changed squared loss by $2^2-1^2=3$ with the gate closed. Separate storage gave zero change.
2. **Observation range (§2).** The upper risk bound requires every unquantized scalar observation in $[-H,H]$ with no clipping, as in the observer derivation. The lower counting bound and cell-mean identity survive clipping. With the identity sensor, uniform inputs $2,4$ and two bins on $[-1,1]$, clipping merges the inputs. Risk is $1$ around mean $3$, exceeding $1/4$.
3. **Frame integrity (§4).** The identity $D(E(w))=w$ assumes intact frame bytes, lengths and boundaries. On 64 zero words with 32 columns, toggling the high bit of byte 57, counting from zero, changes decoded word zero to 8 while the parser accepts the frame. Require a separate integrity check when transport can alter bytes. Include its cost in the budget. The codes below cover a different object, the packed path answers.
4. **Retained rows (§6A).** [`mix`](frsi_long_seq_operator.py#L82) copies references into outer tuples. Keep each inner key and value row immutable or under exclusive ownership with no changes until its last read. For a scalar query and new key both equal to 1 and new value 0, the saved pair $(1,2)$ gives $4/(2+2)=1$. Overwriting it with $(2,20)$ gives $80/(4+2)=40/3$. A private copy of $n$ fresh rows of width $d$ needs $2nd$ payload slots and writes per head, plus $2nd$ reads for a separate copy pass. Include all backing storage kept alive by views in the peak memory check.

**If clipping is unavoidable**, let $\rho_{wi}$ be the range of the original, unquantized observation coordinate $i$ among points assigned to cell $w$. For a finite uniform codebook with $n_w$ points per occupied cell and $N$ points in total, a valid bound is
$$
E\le E_{\rm gauge}+\frac{\|A^+\|_F^2}{4N}
       \sum_w n_w\sum_i \rho_{wi}^2.
$$
Each conditional coordinate variance is at most its squared range divided by four. Summing yields the conditional trace and applying the squared Frobenius gain bounds the observable term. In range, $\rho_{wi}\le 2H/m$ gives the original bound. The clipped example reaches equality in this form.

## How the allowed queries set the minimum size

Consider every binary input of length $T=65{,}536$, with $b_0=0$ and edge $c_i=b_{i-1}b_i$. A query at $t$ asks for $\sum_{i=1}^t c_i\pmod{65521}$. Fix the query positions in advance. After ingestion the decoder receives only a fixed-length binary summary, the fixed geometry and the query. There is no replay, mutable side information or trace requirement. Different answer vectors require distinct summaries. Enumerating the vectors proves sufficiency as a storage bound, with computation charged separately.

| Allowed query positions | Minimum bits, intact summary | Reason |
|---|---:|---|
| Final position only | 16 | All 65,521 residues occur |
| Ends of 62 tiles of 1,056 and a last tile of 64 | 629 | Mixed-radix count below |
| Every position | 53,174 | Count of binary strings avoiding `101` below |

**Endpoint.** For $0\le r<65521$ take $r+1$ ones followed by zeros. The final answer is $r$.

**Tile ends.** Consecutive modular differences recover the ordinary counts because each width $w$ is below the modulus. For any incoming bit $x$ and desired count $0\le r<w$, fill the tile with $r+1-x$ ones and then zeros. This always fits and gives exactly $r$, even when the run reaches the next tile. Carry the actual last bit forward. The construction strengthens the lower bound in the [report](TRI_OPERATOR_FINAL_REPORT.md) enough to settle single-error correction. For the number $D$ of answer vectors,
$$
2^{628}<\frac{2^{638}}{639}<1056^{62}\cdot64\le D\le1057^{62}\cdot65<2^{629}.
$$
Starting at zero, append each count by $z\leftarrow(w+1)z+r$. Reverse the steps by quotient and remainder, then sum the requested counts modulo 65,521. All possible $z$ fit in 629 bits. Some unused words need no meaning on a clean channel.

**Every position.** First differences recover the entire edge string. The leading edge is zero. The remaining $T-1$ bits cannot contain `101` because both outer ones force the intervening edge to one. Conversely, set $c_1=c_{T+1}=0$ and choose $b_i=c_i\lor c_{i+1}$. Then $b_{i-1}b_i=c_i\lor(c_{i-1}c_{i+1})=c_i$ for $i\ge2$ whenever `101` is absent. Count allowed strings according to the longest suffix that is a proper prefix of `101`, namely the empty string, `1` or `10`. Start with $(u,v,w)=(1,0,0)$ and update once per bit by
$$
(u,v,w)\leftarrow(u+w,u+v,v).
$$
After 65,535 steps $2^{53173}<u+v+w<2^{53174}$. A rank in lexicographic order suffices. A decoder can count legal completions after each tentative zero by the same recurrence. Thus losing interior positions is a specific cost of the boundary interface even before considering arbitrary attention histories.

## Exact fault budgets for the 63 boundary answers

Assume bit substitutions after packing, reliable decoding and a fixed known record length. A decoder must accept every clean message. A double-error rejection must report a fault without returning a different answer.

| Required behavior | Minimum bits | Whole bytes, padded once |
|---|---:|---:|
| Clean read | 629 | 79 |
| Detect one flip | 630 | 79 |
| Correct one flip | 639 | 80 |
| Correct one flip and reject two | 640 | 80 |

* **Detection.** Deleting one coordinate must leave an injective code, since two codewords differing in only one bit make detection impossible. This requires 630 bits. Append one even-parity bit to the mixed-radix index.
* **Correction.** At length 638 the radius-one balls around valid codewords would each contain 639 words. They must be disjoint, but $639D>2^{638}$. A shorter code could be padded to 638, so it also fails. At length 639 use 10 independent check columns $1,2,4,\ldots,512$ and 629 other distinct nonzero 10-bit columns. XOR the selected data columns to obtain the ten check bits. The syndrome of one flip identifies its coordinate uniquely.
* **Correction with double-error rejection.** Two valid words at distance three would give a received word one flip from the first and two from the second. Thus distance at least four is necessary. Deleting one coordinate would still allow single-error correction, forcing length at least 640. An overall even-parity bit attains it. A single flip gives odd parity and its column, using column zero for the new bit. Any two flips give even parity and a nonzero syndrome.

The 640-bit option occupies exactly 80 bytes including checks. It can replace the **persistent answer representation** for this query family. It requires encoding, decoding and validation before use. It offers no protection for semantic mistakes, scratch faults or arbitrary multi-bit errors. The [reference working layout](tri_operator_inference.py#L46) reserves 3,759 bits for the implicit path or 4,515 with explicit predecessors, assuming supplied geometry and fixed bank-relative addresses. It includes 1,071 bits of labels and local parity. It does not implement this packed code. Neither peak allocation nor accelerator timing follows from these storage results.

## Reproducible integer checks

This block checks both entry bits for every count in the lower construction, the strict packing bounds and the all-position count. It packs the answers for an all-ones input, checks the wrapped endpoint and exercises every single and double error of the extended code. Linearity makes the error syndromes independent of the stored payload.

```python
from itertools import combinations

def require(ok):
    if not ok:
        raise ArithmeticError("path storage check failed")

widths = (1056,) * 62 + (64,)
require(sum(widths) == 65536)
for width in sorted(set(widths)):
    for x in (0, 1):
        for r in range(width):
            run = r + 1 - x
            tile = (1,) * run + (0,) * (width - run)
            require(sum(a * b for a, b in zip((x,) + tile, tile)) == r)
require(639 * 2**628 < 2**638 < 639 * 1056**62 * 64)
require(1057**62 * 65 < 2**629)
u, v, w = 1, 0, 0
for _ in range(sum(widths) - 1):
    u, v, w = u + w, u + v, v
require(2**53173 < u + v + w < 2**53174)

checks = [1 << i for i in range(10)]
data = [j for j in range(1, 1024) if j not in checks][:629]
cols = checks + data + [0]
where = {col: i for i, col in enumerate(cols)}
require(len(where) == len(cols) == 640)
masks = [sum(1 << i for i, col in enumerate(cols) if col & bit)
         for bit in checks]

def syndrome(word):
    return sum(bit for bit, mask in zip(checks, masks)
               if (word & mask).bit_count() & 1)

def decode(word):
    s = syndrome(word)
    if word.bit_count() & 1:
        if s not in where:
            return None
        word ^= 1 << where[s]
    elif s:
        return None
    return (word >> 10) & ((1 << 629) - 1)

counts = (1055,) + widths[1:]
z = 0
for width, count in zip(widths, counts):
    z = z * (width + 1) + count
word = z << 10
word |= syndrome(word)
word |= (word.bit_count() & 1) << 639
require(word < 2**640 and syndrome(word) == 0 and word.bit_count() % 2 == 0)
q = decode(word)
require(q == z)
for width, count in reversed(tuple(zip(widths, counts))):
    q, digit = divmod(q, width + 1)
    require(digit == count)
require(q == 0 and sum(counts) % 65521 == 14)
flips = [1 << i for i in range(640)]
for flip in flips:
    require(decode(word ^ flip) == z)
pairs = 0
for a, b in combinations(flips, 2):
    require(decode(word ^ a ^ b) is None)
    pairs += 1
require(pairs == 204480)
print("PASS bits 16 629 53174 | protected 630 639 640 | errors 640 204480")
```
