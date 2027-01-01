# Why the local checks need the full operator

The [theorems](HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md) give the proofs. The [main verifier](verify_inference_depth_deconv.py) tests finite certificates and the [independent verifier](verify_inference_depth_deconv_independent.py) reconstructs the decisions separately. Each question below passes through the same T1-T4 sieve.

A positive test has to survive a change of representation, a matched attempt to falsify it and a review of its hypotheses.

## 1. Why can strict layers still transmit a growing transient?

**T1 · Vocabulary and prototype.** A layer is the diagonal update $A_i$ in §1. Its separately charged incoming maps are $B_{ij}$. In a serial product with no extra map, submultiplicativity already resolves the question. In a simultaneous chain a unit input can remain in one layer and also be injected into its neighbor.

With retention $1/2$ and one link of size one, the output energy is $5/4$.

**T2 · Exact representation.** Ordered paths through $rI+bN_L$ give the binomial column. Its absolute sum at dwell $L-1$ is $(|r|+|b|)^{L-1}$. For a general stack the forward and transpose Stein equations count discounted energy from both ends of each path. Splitting at every intermediate time recovers the full product by Cauchy-Schwarz.

The tests use rational elimination, including a zero-pivot row test at a closed cap.

**T3 · Matched falsification.** Hold $r=1/2$ and change only $b$ from $1/2$ to $2/3$. Every adjacent pair stays strict. The three-layer input $(1,1,0)$ now gives energy $74/36$ from two units. At the same stack, discount $2/3$ misses the gain detected by $1/3$. Keep the two retention rates $3/5,2/5$ and incoming shear $1/5$ fixed instead.

Changing only the cross-layer link from $I/5$ to $I/2$ also crosses the uniform threshold. The new-to-old route remains zero.

**T4 · Stopping condition.** A single common bound for both normalized solutions over all discounts and stacks is necessary and sufficient. Finite grids do not discharge those quantifiers. For one stable finite stack the first nonexpansive positive power closes the dwell search.

Bare tail convergence leaves a gap at short times, as $L E_{21}$ vanishes at step two and grows without bound at step one. Uniform exponential settling requires a transient ceiling as well as decay.

## 2. Why does the planar threshold survive some lifts?

**T1 · Vocabulary and prototype.** A symmetric lift is the action of a tensor power on permutation-invariant vectors. Its dimension $L=m+1$ counts tensor orbits. It is a specific model of a cascade.

**T2 · Exact representation.** The sum of the words with $j$ second coordinates has squared norm $\binom mj$. Using that diagonal metric removes all normalization radicals. A pure tensor of a maximizing input attains the product norm bound. Differentiation gives squared link weights $(j+1)(m-j)/m$ when the outermost link has unit weight.

**T3 · Matched falsification.** At equal retention $3/5$, move the planar incoming link from $15/25$ to $16/25$ to $17/25$. The lifted defect passes from strict through contact to gain for every positive order. Dropping the orbit metric changes the question. The independent check includes a false alarm from that substitution.

Comparing the same outer-link normalization at rates $(64,81,98)$ gives squared thresholds $(224/17)^2$ and $(288/17)^2$.

**T4 · Stopping condition.** The all-order criterion for a fixed base is a planar unit cap at every permitted dwell. Degree-dependent planar gains require bounded powers $g_m^m$. The $7/9$ ratio is a continuous ascending-rate example. A different sampling lattice, gap pattern or generator calls for a new calculation.

## 3. Why can inversion improve the raw observation yet lose to graph-only inference?

**T1 · Vocabulary and prototype.** The observer estimates a specified linear target after conditioning on an accepted graph state. The graph baseline returns the conditional mean. A stored exact fact has zero residual variance. A missing component can have positive variance. These two cases have different loss budgets.

**T2 · Exact representation.** Subtract the graph mean. The Schur complement is the affine minimum error covariance. Each fixed estimator adds a positive semidefinite excess, and the trace difference reduces to $\theta(a_J-a_K)>b_K-b_J$ for fixed covariance shapes. Check the worst disturbance by a separate squared-norm defect on the entire downstream error map.

The verifier also evaluates all sixteen equally weighted sign pairs of two signal and two noise coordinates at variance ratio four.

**T3 · Matched falsification.** For shear $3/2$, inverse risk is $17/4$. Compare with raw at $99/100,1,101/100$ and with graph alone at $2,17/8,9/4$. At $\theta=2$ raw loses to inversion, which loses to graph alone. A phase rotation preserves both singular values but moves the raw tie to $9/25$.

An inverse with gain two passes a unit-input cap of two exactly and fails at $199/100$. Fitting the wrong shear reverses the nominal risk decision.

**T4 · Stopping condition.** Accept the proposed inverse only on the strict side of every required comparison and inside the cap. Bounded noise does not supply the missing probabilities. Dispersive phase, scale, covariance orientation, downstream coupling and model error can all change the decision. The Wiener result concerns affine estimators.

A general nonlinear estimator requires a different optimality argument.

## 4. Why does a clean read survive channel faults only within the declared budget?

**T1 · Vocabulary and prototype.** The stored payload specifies 63 boundary answers. The forward and inverse sweeps borrow the residue of each 16-bit word. A separate bit keeps 0 and 65,521 distinguishable.

**T2 · Exact representation.** The reversible answer delta is $[F(x+s)-Fx]_j=[Fs]_j$ modulo 65,521. The persistent representation uses 629 mixed-radix bits, ten syndrome bits and an overall parity bit. The summary width excludes working tape, stamps and scratch. Correction can discard information about a received fault.

Only the retained update and controlled read are reversible.

**T3 · Matched falsification.** For the same payload the decoder corrects every single flip and rejects every pair. On the all-zero word flip columns 1, 2 and the overall bit. The resulting syndrome mimics column 3 and the repair changes the last count to one. Separately, a new valid encoding of a wrong count passes all parity checks.

Changing the initial answer leaves the complete borrowed read trace unchanged at the recorded sweep boundaries.

**T4 · Stopping condition.** Gate use on successful decoding within the fault model and on trusted labels, control storage and arithmetic. Double rejection gives an erasure. An accepted exact endpoint needs no continuous inversion. There is no guarantee for unrecorded positions or arbitrary channel errors.

## 5. Why can a tiny factor error break an exact invariant?

**T1 · Vocabulary and prototype.** Formal polynomial equality suffices for an exact bilinear replacement. Quantized factors define another matrix. Its residual includes the product of the two factor errors. Strict contraction is an open inequality. Exact zero shock is a readout equality.

**T2 · Exact representation.** Test all matrix-unit pairs for the bilinear identity. For a deployed error space, project the supporting singular directions onto that space. The nearest norm boundary gives the radius if every allowed direction protects the output. For a frozen row the boundary is an ellipse.

The endpoint multiplier can give two nearest rows, as the squared distance $3321/15625$ illustrates.

**T3 · Matched falsification.** Add $2^{-40}$ in the upper-right coordinate or the lower-left coordinate. Both can keep contraction, only one leaks the new input. Changing the old diagonal also preserves the zero block but changes the old output. Move along each sharp witness by its radius plus or minus $2^{-40}$ and test contact separately.

Rounding $47/100$ to $1/2$ crosses $12/25$. An asymmetric lower-left perturbation breaks the conformal identity even while preserving the old row and strict contraction.

**T4 · Stopping condition.** Unrestricted exact shock protection has radius zero whenever a leaking direction exists. With the old output frozen the new-row radius can be positive. Exact symplectic volume forbids simultaneous strict Euclidean contraction. Conformal damping changes the invariant and requires its own equality test.

## Decision boundary

* **T4_CERTIFIED_BEDROCK** covers the conditional equivalences, algebraic contacts, reversible controlled reads and the declared single-correction and double-rejection code.

* **FALSE_BEDROCK_SUSPECT** applies to any conclusion based only on local spectra, one discount, condition number alone, parity of an untrusted label, or a positive unstructured radius for an exact readout equality.

* **OPEN_BOUNDARY · NO_FORCED_LINK** applies to learned extraction, semantic fidelity, hardware throughput, GPU memory or latency, perplexity and end-to-end inference quality. No such measurements enter these certificates.
