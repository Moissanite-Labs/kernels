# Hybrid inference verification receipt

- [Theorems](HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md) and [T1-T4 sieve](RECURSIVE_WHY_PEEL_INF_DEPTH_DECONV.md) cover uniform gain, conditional risk and masked perturbations.

- [Independent audit](INF_DEPTH_DECONV_ADVERSARIAL_AUDIT.md) checks the hypotheses, matched controls and sharp contacts.

- [Primary verifier](verify_inference_depth_deconv.py) stdout SHA-256 `657e5d4c3204c4067e444a4e55419e7aef36b95632fd11230444a735bf8f92b7` (395 B).

- [Independent verifier](verify_inference_depth_deconv_independent.py) stdout SHA-256 `4edb00ccbd9995f5e42193fa29273e856002e8d344923c901f97e966c2cfe7f2` (680 B).

- Both passed `-I -B`, `-I -O -B` and `-I -B -W error` with byte-identical stdout per script, exit 0, stderr 0 B and `PYCACHE=0`.

- Exact integer and fraction checks include all 640 single corrections, 204,480 double rejections and 63 restored boundary reads.

- The scalar chain has unit ceiling iff $\lvert r\rvert+\lvert b\rvert\le1$. In the specified shear experiment the inverse ties raw at $1$ and graph alone at $17/8$.

- Shock protection needs a structural constraint. For the stated frozen-row example the sharp radius is $5/64$.

- [SHA-256 manifest](SHA256SUMS.txt) covers every other staged file.

- **NO_FORCED_LINK** to unmeasured GPU performance, latency or perplexity.
