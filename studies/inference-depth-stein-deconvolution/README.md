# Uniform depth, medium-noise deconvolution and perturbation safety

This study states and checks exact results for finite dimensional coupled layers, conditional linear estimation and structured update errors. It gives readers the proof boundary and executable witnesses, with no hardware or model quality claim attached.

## Theorems and witnesses

| Question | Exact result | Evidence |
|---|---|---|
| Uniform depth and dwell | For every rational $0<q<1$, solve $P=I+qT^*PT$ and $Q=I+qTQT^*$. One finite $C$ must bound both $(1-q)P$ and $(1-q)Q$ across every stack and dwell. This is necessary and sufficient for uniform boundedness. Uniform settling also requires a transient ceiling and uniform decay. | Theorem A in [the theorem document](HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md) |
| Scalar chain | The unit ceiling holds iff $\lvert r\rvert+\lvert b\rvert\le1$, with strict inequality required for uniform settling. At $r=1/2$ and $b=2/3$, every adjacent pair contracts but depth three reaches squared energy $74/36>2$. | Section 1 and the matched negative controls |
| Symmetric lift | The induced tensor metric gives $\lVert\mathcal S_m(B)\rVert=\lVert B\rVert^m$. The stated ascending-rate example gives the adjacent comparison ratio $7/9$. | Section 2 and degrees 1 to 8 in the primary verifier |
| Medium-noise deconvolution | Conditional risk uses the exact cross moments. A proposed inverse must also pass the separate cap $\Gamma^2I-B^*K_1^*K_1B\succeq0$. At shear $3/2$, inversion ties raw at $\theta=1$ and graph alone at $\theta=17/8$, with cap $\Gamma\ge2$. | Theorem B and the finite probability checks |
| Reversible scratch and boundary correction | The controlled read restores every borrowed word and keeps its trace independent of the answer. The 640-bit word carries 629 data bits, corrects all 640 single flips and rejects all 204,480 double flips for the tested codeword. | Section 3.4 and both graph verifiers |
| Perturbation safety | The unrestricted contraction radius is $1-\sigma_{\max}(A)$. Exact output protection has radius zero when an allowed error direction leaks. The masked projector formula gives the sharp joint radius, with witnessed values $1/5$, $5/64$, $9/224$ and $1/100$. | Theorem C, exact contacts and matched overshoots |

## Files

- [Theorems](HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md) contains the proofs, scope conditions and explicit counterexamples.

- [Adversarial audit](INF_DEPTH_DECONV_ADVERSARIAL_AUDIT.md) checks hypotheses, matched controls and sharp contacts.

- [Recursive review](RECURSIVE_WHY_PEEL_INF_DEPTH_DECONV.md) applies the T1-T4 sieve to each claim.

- [Primary verifier](verify_inference_depth_deconv.py) and [independent verifier](verify_inference_depth_deconv_independent.py) use integer and exact fraction arithmetic. The independent implementation does not import or read the primary implementation.

- [Verification receipt](INF_DEPTH_DECONV_RECEIPT.md) records the output digests and fault counts. [SHA256SUMS.txt](SHA256SUMS.txt) covers every other staged file.

## Verification

Both verifiers passed `-I -B`, `-I -O -B` and `-I -B -W error`. All six runs exited 0 with 0 B stderr and `PYCACHE=0`. Stdout was byte-identical within each three-mode set.

Primary stdout is 395 B with SHA-256 `657e5d4c3204c4067e444a4e55419e7aef36b95632fd11230444a735bf8f92b7`. Independent stdout is 680 B with SHA-256 `4edb00ccbd9995f5e42193fa29273e856002e8d344923c901f97e966c2cfe7f2`.

The exact checks include 272 bilinear matrix-unit pairs in the primary verifier, all 64 scalar multiplication coefficients and 4,096 dimension-four coefficients in the independent verifier, 640 single corrections, 204,480 double rejections and 63 restored boundary reads.

Negative controls include a silent triple fault, a valid encoding of a wrong label, adjacent-pair contraction with depth growth, and perturbation contact plus overshoot.

## Scope

**NO_FORCED_LINK.** The exact finite dimensional algebra and deconvolution results are separate from unmeasured hardware throughput, latency, memory traffic and model perplexity. They do not establish learned signal extraction, nonlinear model quality or end-to-end inference quality. Those claims require separate measurements.
