# What the circuits prove

## Cost and equality

A straight-line program is an ordered list of instructions. The files under `circuits/` give three linear programs around one layer of ordered products. Header fields are `m k n symmetric characteristic products inputScale outputDivisor`.

A stage gives a gate count, lines `x y d` and one line of output wire numbers. Wire indices start at one. A negative index negates that wire. A gate appends `(x+y)/d` using the two referenced values.

The left and right stages each select one value per product. The last stage starts with those products and selects the row-major output. Each division inside a stage is exact on every scaled input basis vector. Linearity then gives exactness for every integer input. F₂ reduces each gate modulo two. The Lean program carries the final divisor to the target side of the equality.

For a pair of basis indices i,j, coefficient z is the sum of U[t,i] V[t,j] W[t,z] over products t. The required value counts the inner indices that link i and j to z, multiplied by the final divisor. Every coefficient is checked. This proves the polynomial identity by bilinearity. The passage from basis identities to the polynomial identity is the argument here. Lean checks the formal basis identities themselves.

For `q444`, divide the two scaled input maps by two to read the rational factors. The third map is integral. At product index 3, the coefficients at input indices 9 and 0 and output index 1 are −1/2, 1/2 and 1. That term contains −1/4. Redistributing scalars within that term cannot make all three factors integral. Common factor denominator two is minimal for this particular list of rank-one tensors.

No lower bound here excludes a different 48-term integer decomposition. Clearing denominators gives a scheme for four times the product. Exact final division is still necessary in that representation.

## Short sums

For a binary linear map let D be its distinct requested vectors other than input units. Every member of D costs at least one gate. Close the available set under pairwise XOR whenever the result belongs to D. This gives every possible requested vector available without spending a helper gate. An unrequested vector that needs its own gate is a helper.

If closure stops early, try every pairwise XOR of the closed set as the first helper, then close again. This exhausts solutions with at most one helper. Any gates from D preceding that helper can be moved into the initial closure. If no choice works, at least two helpers are necessary. Reduction modulo two carries these lower bounds to signed integer circuits.

For the output, reverse the graph of additions. Each wire collects contributions from its uses, including output taps. Prune dead wires first. With r live inputs, g gates and c taps there are 2g+c uses of r+g wires. Summing each fanout costs its size minus one. The transpose therefore costs g+c−r. Apply the same argument backwards for equality. All the maps used here have live inputs and nonzero outputs modulo two.

| Fixed maps | Distinct requirements U,V,Wᵀ | Extra gates required at least | r−c | Lower bound | Attained |
|---|---|---|---:|---:|---:|
| m333 | 12,13,13 | 1,1,1 | 14 | 55 | 55 |
| m244 | 18,21,18 | 0,2,0 | 18 | 77 | 81 |
| m344 | 32,26,30 | 0,2,0 | 26 | 116 | 122 |
| m444 | 39,39,40 | 1,2,1 | 33 | 155 | 155 |

The [C++ search](src/xor.cpp) and [Python closure](src/oracle.py) calculate these bounds independently. The selected integer circuits attain the endpoint counts of 55 and 155. Their reductions work over F₂. The middle rows leave gaps of four and six. Neither the multiplication search nor this table proves unrestricted minima for the rectangular, symmetric or 4×4 problems.

The lookup circuit materializes 2x through 8x with seven additions given x and zero. These seven distinct magnitudes force seven gates when the complete table is required, signs are free and shifts cost a doubling. Each independent four-term sum needs three additions in that evaluation pattern. Indexing is an extra operation. Other table designs can have different costs.

## Scope of the search

A binary flip uses two product terms with one common factor. Suppressing that factor, the replacement is (v,w), (y,z) to (v+y,w), (y,z+w). The two extra copies of y⊗w cancel. The released 47-product factors have no shared vector within any mode. The lift search therefore inserts a term before trying flips.

For terms u⊗v⊗w and x⊗y⊗z, a binary plus move forms u⊗(v+y)⊗w, (x+u)⊗y⊗z and u⊗y⊗(w+z). The [log](results/lift.txt) covers 512 trials with 2,739 flips and 511 distinct ordered outputs. Each failed modulo four. The obstruction below also covers arbitrary rewrites inside the specified spans, independent of the walk.

The [basis search](src/orbit.cpp) represents each invertible 4×4 binary matrix by its four columns. Sorting the columns removes an external coordinate permutation. There are 840 choices per axis. They act by substituting X A Y⁻¹ and Y B Z⁻¹, then multiplying the output by X⁻¹ and Z. Each linear map depends on only two choices.

All 592,704,000 triples receive a bound from the three pair tables per seed. The score also uses the number of unmet requests after closure. Only 1,200 shortlisted triples per seed enter greedy synthesis. This search returned [169](results/atgl.txt) for AlphaTensor and retained [166](results/orbit.txt) for C3.

The graph exchange step separately saved one XOR in each of the fixed AlphaTensor and symmetric output stages.

The [integer optimizer](src/signed.cpp) groups repeated signed pairs in both orientations, then reverses the better graph where applicable. Its 128 starts per stage count repeated units as additions. For two symmetric integer inputs the 32-product circuit cuts 358 independent sums to 152. The binary search uses flips as well as shared sums. The 30-product symmetric formula clears a denominator four in its first map.

## A local obstruction to lifting

Write T for the target, S for the integer sum using the zero-one seed, and J for the derivative of the sum in all factor coordinates, reduced modulo two. At precision q, adding q times binary corrections changes the next bit by J times those corrections. Higher-order changes are multiples of 2q. The required system is

```text
J delta = (T - S) / q   mod 2
```

The [solver](src/lift.cpp) uses elimination over F₂. At q=2, all 2,256 coefficient positions of the seed can change. The [520 selected equations](results/mod4.rows) have zero XOR on the left and odd total on the right. Rows use index 256i+16j+z. No integer or mod-four lift exists for that seed.

The solver also lifts the supports of the four integer controls through q=256 and verifies their balanced reconstructions over the integers.

[Parity.lean](Parity.lean) packs the three derivative masks per term into 48 bits and checks the left sum and the two unscaled right totals modulo four. It proves that an even total correction cannot close a gap of two. The interpretation of the packed derivative and the first-order expansion are given above. The broader family argument below uses C++ and Python.

### Replacement theorem

Choose any three terms of the released AlphaTensor seed. Let U,V,W be the spans of their respective factors over F₂. Replace those terms by any finite number of terms from U×V×W preserving their binary tensor sum. Keep the other terms unchanged. Every such decomposition still fails to lift modulo four.

For this triple, enlarge the original derivative image by the three spaces

```text
F₂¹⁶ ⊗ V ⊗ W     U ⊗ F₂¹⁶ ⊗ W     U ⊗ V ⊗ F₂¹⁶.
```

They contain every derivative direction of every allowed replacement. They also contain the change in the divided residual. To see this, choose a binary basis in each span, lift the basis vectors to integers and represent each old and new factor by an integer sum of those vectors. Changing a lift by an even vector changes the divided residual only by a derivative direction modulo two.

In these lifted bases the difference of the two sums has even coefficients, because the products of the binary basis vectors are independent. Dividing by two and reducing yields a tensor in U⊗V⊗W. A functional killing the enlarged image and pairing to one with the old residual therefore obstructs the new system as well. Subsets of one or two terms follow by leaving the other chosen terms in place.

A second test allows one term to split along any single mode. For instance replace u by any list summing to u while holding v,w fixed. Use the same argument with U the full space and V,W the two fixed lines. This includes arbitrary vectors outside the seed span on the split axis. The argument does not cover arbitrary rewrites mixing unrelated terms outside those conditions.

### Certificate format

[The generator](src/envelope.cpp) finds the seed Jacobian rank 2,117. It groups compatible tests before extracting separating functionals. Each of the 2,418 lines in [envelope.bits.gz](results/envelope.bits.gz) is one 4,096-bit functional with coordinate zero on the right.

The Python checker transposes this bit matrix. It verifies every functional against all seed derivatives and the divided residual. It then intersects the sets of functionals killing the mixed directions for each triple and for each split. All 16,215 triples and 141 split families have a witness. Coverage is recomputed without trusting a saved assignment.
