# Study Audit | 2026-12-29 UTC

The preregistration digest is in [the seal](../PREREGISTRATION.sha256). All thresholds refer to [the fixed plan](../PREREGISTRATION.json). N0, local. See [the report](../README.md) for the per-seed measurements.

| Hypothesis | Scope | Disposition |
| --- | --- | --- |
| Rational compensation for an arbitrary linear RMS gate | exact | FALSIFIED at 48 to 64. A squared-RMS pulse or a squared gain representation repairs the algebra. |
| Active inputs guarantee a positive first gradient for all batches | exact | FALSIFIED by equal features with opposite errors. Outgoing activation needs residual correlation. |
| Fresh cosine supplies more exposure at half time | exact | PASS under the sealed global half-cosine and fresh quarter-wave schedules. |
| A universal percolation certificate from rates and penalty alone | exact | FALSIFIED by an unobserved direction with zero gradient. A local positive-curvature certificate and forcing floor are given in the appendix. |
| Linear width scaling preserves df for all features | exact | FALSIFIED by a rank change. The proportional-Gram result and trace calibration survive. |
| Zero-shock birth and wake-up on the byte probe | sampled | Gate 1 instrumented on all 18 births. Claims exclude shock in the auxiliary loss. |
| Fresh schedule resolves the byte loss gap | sampled | FALSIFIED for Gate 2. Seed 101 lost to the global schedule. |
| Only differential rates permit +4 success at L32 | sampled | FALSIFIED for Gate 3. Global cosine achieved perfect accuracy at L32 for every seed. |
| Width regularization restores recall and perfect needles | sampled | FALSIFIED for Gate 4. Both candidates missed 32K needles in seed 101 at D1024. |
| Trace matching implies retrieval generalization | exact and sampled | FALSIFIED. The eigenvectors and query margins remain unconstrained. |

The first aggregate audit rejected two irrelevant empty columns in the A/B CSV and one in the C CSV. The exporter now selects the fields present in each regime. The raw measurements, preregistration and decision rules were unchanged. Both the raw and final three-mode audits passed after regeneration.
