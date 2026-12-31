# R1 · What the ridge trades away

The 24 fits cross six **absolute** ridges with two escape budgets and two centering choices. Each uses all 210 projections. The suffixes `1e5`, `1e4` and `1e3` mean 10⁻⁵, 10⁻⁴ and 10⁻³. The remaining values are 0.01, 0.05 and 0.15. Plain `e15c` and `e15w` mean uncentered 0.15. The `cent` prefix on a suffix requests calibration centering. Only the optimization target changes. Inference always operates on the original inputs without a new bias.

[ridge_fit.json](results/ridge_fit.json) marks six byte-verified the unrotated baseline packs and 18 new fits. The initial E15 codes, FP32 row scales and fixed COO positions and values come from SHA-256 checked the unrotated baseline streams. Cost uses 2,580 COO entries and weight uses 91,200. Refits call the same 16-column masked Schur solver and 240-root sweep. Every fit within a budget has the same byte count. The fitter can only see calibration Grams. Both captures match the original digests. Full-Gram diagnostics use binary64 arithmetic on those stored FP32 teacher moments.

## A directly testable identity

For one projection write \(E=W-Q\), \(C=E^\top E\), \(F=\|E\|_F^2\), and \(G_s=X_s^\top X_s/N\), with mean \(\mu_s\) on split \(s\). Use \(c=0\) or \(c=\mu_{cal}\), including on the test split. Then

\[
G_s(c)=G_s-\mu_s c^\top-c\mu_s^\top+cc^\top,\qquad H_a=G_{cal}(c)+aI.
\]

Let \(P\) retain only the 16-column principal blocks used by the fitter. With the Frobenius inner product, define

\[
J_{16,a}=\langle C,P H_a\rangle,\quad
R=\langle C,H_a-P H_a\rangle,\quad
S=\langle C,G_{test}(c)-G_{cal}(c)\rangle,\quad
B=2(E\mu_{test})^\top(Ec)-\|Ec\|^2.
\]

The uncentered held-out error on fixed teacher inputs satisfies

\[
L_{test}=\langle E G_{test}, E\rangle=J_{16,a}+R-aF+S+B.
\]

This follows by inserting and subtracting \(H_a\). The omitted coupling \(R\) measures the cross-block terms. The mean term \(B\) restores the bias-free test objective. To test the identity, the left side multiplies the error by the **test** Gram directly. The right side forms \(C\), contracts it with the damped calibration Gram and the independently constructed moment shift, and applies the mean correction using matrix-vector products. This is a numerical identity on finite captures. It does not imply that a single sweep globally minimizes the fitted quadratic.

For each adjacent pair \(a<b\), define \(\Delta f=f(E_b)-f(E_a)\). Holding the comparator ridge at **a** gives

\[
\Delta L_{test}=\Delta J_{16,a}-a\,\Delta F+\Delta R+\Delta S+\Delta B.
\]

To compute \(J_{16,a}(E_b)\), subtract \((b-a)F_b\) from the logged \(J_{16,b}(E_b)\). This avoids charging an algorithm for a change in the objective alone. A falling \(F\) implies a positive \(-a\Delta F\) for \(a>0\). All five terms together determine the sign. PPL uses each compressed model's own states and lies outside this identity.

[ridge_layers.csv](results/ridge_layers.csv) records raw projection sums. [ridge.json](results/ridge.json) sums across matrices, dividing F-MSE by 106,168,320 weights and every output term by 155,520 rows. The `differences` entries give the five terms above in output units. The `*_center_mse` columns always use the calibration mean, even for fits performed without centering.

## Sensitivity to the 32 test contexts

The uncentered FP32-activation minima differ by escape budget. Centering worsens PPL at **all 12 matched settings**. Both centered minima occur at 0.001, reaching 5,648.03 for cost and 739.00 for weight. The [paired comparisons](results/ridge_paired.json) resample 32 whole contexts with replacement, 20,000 draws using seed 20261211. Ratios exponentiate paired mean NLL differences. The brackets give 2.5th and 97.5th percentiles, conditional on these already selected arms. Selection on the same sample, pretraining overlap, corpus dependence and repeated comparisons preclude a general optimal-ridge claim.

| Budget | Observed best ridge | PPL | Ratio to runner-up [95%] | Contexts won | Ratio to 0.15 [95%] | Contexts won |
|---|---:|---:|---|---:|---|---:|
| Cost | 0.01 | 2319.895 | 0.9082 [0.7513, 1.0694] vs 10⁻⁵ | 14/32 | 0.5840 [0.5134, 0.6635] | 30/32 |
| Weight | 10⁻⁵ | 391.293 | 0.9713 [0.9610, 0.9816] vs 10⁻⁴ | 26/32 | 0.5759 [0.4828, 0.6641] | 30/32 |

The cost winner loses a majority of contexts to the runner-up. The magnitude of its wins drives the aggregate. For weight, the best point lies at the lower end of the measured grid.

## How the inversion occurs

All four arms reduce F-MSE at each increase in ridge. Uncentered OOD MSE bottoms at **0.01** in each arm, including both centered fits. For weight, decreasing the ridge further to 10⁻⁵ raises OOD MSE from 0.305798 to 0.306521 while improving FP32-activation PPL from 405.525 to 391.293. The calibration-to-test shift shrinks as the ridge rises, but changes in the calibration loss can outweigh this gain.

For the step 0.01 → 0.05 without centering, the measured contributions are

| Cap | ΔJ₁₆ at 0.01 | −0.01 ΔF | ΔR | ΔS | ΔB | ΔOOD MSE |
|---|---:|---:|---:|---:|---:|---:|
| Cost | +0.000364741 | +0.001319966 | +0.000191376 | −0.001252357 | 0 | +0.000623726 |
| Weight | +0.000423973 | +0.001288247 | +0.000067698 | −0.001427238 | 0 | +0.000352681 |

The largest absolute residual among 5,040 full-Gram held-out identities is 2.55 × 10⁻¹¹ in projection SSE. The 20 adjacent-pair equations close within 3.26 × 10⁻¹⁶ in output MSE. Four mutations each fail the numerical identity on the first layer's query projection. These reverse the ridge sign, skip centering, omit mean restoration or reverse the split shift.
