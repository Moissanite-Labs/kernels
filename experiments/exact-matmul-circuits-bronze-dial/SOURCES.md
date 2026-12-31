# Sources and scope of comparison

The comparison uses flat circuits in ordinary coordinates. A saving refers to the stated implementation and cost model. The search did not establish priority.

## General products

[Strassen, 1969](https://doi.org/10.1007/BF02165411) gives the seven-product 2×2 construction. Applying it twice gives 49 products at 4×4. [Laderman, 1976](https://doi.org/10.1090/S0002-9904-1976-13988-2) gives 23 at 3×3. These are historical baselines.

[Tomar, Rousseau and Rudich, December 2026](https://arxiv.org/abs/2612.19539) report rank 23 over F₂ and hence over the integers. They give an additive lower bound of 50 with sharing. Their external proof has not been replayed here. [Sidebottom](https://arxiv.org/abs/2610.27451) and [Karunaratne and Idamekorala](https://arxiv.org/abs/2607.28676) describe the 55-addition result.

[Perminov's addition table](https://github.com/dronperminov/FastMatrixMultiplication/blob/acc86862eef69fc63df4fdbf93be3dc3d5bf0b0c/docs/additions.md) supplies the integer records used here. The table includes [Lane Clark's schemes](https://github.com/lclarko/smrt-fmm-schemes) for 3×4×4 and 4×4×4.

Clark also gives a fixed-map optimality certificate at 155. See the MIT notices for [Perminov](seeds/LICENSE.perminov) and [Clark](seeds/LICENSE.clark).

The following JSON files were converted to signed wire numbers and row-major output order. Input gates with more than two terms were split into binary sums. The binary variants at the same rectangular ranks and at 3×3 were synthesized locally from the reduced factors.

| Stored file | Table entry and original SHA-256 |
|---|---|
| m244 | [26/81](https://github.com/dronperminov/FastMatrixMultiplication/blob/acc86862eef69fc63df4fdbf93be3dc3d5bf0b0c/schemes/results/addition_reduced_ZT/2x4x4_m26_cr81_cn158_ZT_reduced.json) `bc534ba5b864e84b40586bcda4f19ee03352a101cdb10102c9ce385d133981c5` |
| m333 | [23/55](https://github.com/dronperminov/FastMatrixMultiplication/blob/acc86862eef69fc63df4fdbf93be3dc3d5bf0b0c/schemes/results/addition_reduced_ZT/3x3x3_m23_cr55_cn122_ZT_reduced.json) `574980350dc243cdcd139f5c6780073a529a63f8c36503c313726341feaed1a9` |
| m344 | [38/122](https://github.com/dronperminov/FastMatrixMultiplication/blob/acc86862eef69fc63df4fdbf93be3dc3d5bf0b0c/schemes/known/smrt-fmm-schemes/3x4x4_m38_cr122_cn284_ZT_reduced.json) `a02720ec885cb905f114692ca93b143a631b259e441666794a391cb1f6df4a9d` |
| m444 | [49/155](https://github.com/dronperminov/FastMatrixMultiplication/blob/acc86862eef69fc63df4fdbf93be3dc3d5bf0b0c/schemes/known/smrt-fmm-schemes/4x4x4_m49_cr155_cn458_ZT_reduced.json) `ad957c094f8e02bc5c04c1c21e4de88dddad92d8444b6405113127ffed8cfbe0` |

[AlphaEvolve, 2025](https://arxiv.org/abs/2506.13131) reports 48 complex products. [Dumas, Pernet and Sedoglavic](https://arxiv.org/abs/2506.13242) give a rational construction. The numerical gates of q444 follow Listings 1 to 4 of [Dumas, Pernet, Sedoglavic, Stapleton and Tichavský, version 2](https://arxiv.org/abs/2609.12027v2), with scaled integer evaluation added here.

## Binary and symmetric data

[Fawzi et al., 2022](https://doi.org/10.1038/s41586-022-05172-4) give the binary 47-product result. The input [factor archive](https://github.com/google-deepmind/alphatensor/blob/main/algorithms/factorizations_f2.npz) had SHA-256 `70f09f349d8d2874ef0e0e089459c7320f5aa3eef277df5ffa67f573709db2da`. The file at47.fac transposes the output coordinates and writes one line per term.

The underlying data are copyright 2022 DeepMind Technologies Limited, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived AlphaTensor binary circuits, changes of basis and lift witnesses were computed locally. [Kauers and Moosbauer](https://arxiv.org/abs/2212.01175) describe flip graphs and a separate 47-term result. No lift inference here applies automatically to their other seed.

The fixed-map comparison is [AlphaTensor issue 21](https://github.com/google-deepmind/alphatensor/issues/21). The c3 gate indices were converted from the [166-XOR data posted by viftode4](https://github.com/google-deepmind/alphatensor/issues/21#issuecomment-7689893702). That post starts from C3 in [Tomar's local optimality study](https://hexagonmath.org/pdf/2611.00375v2). The local search retained the 166-gate input.

[Khoruzhii, Gelß and Pokutta, Table 3](https://arxiv.org/abs/2511.10786) give the full symmetric ranks used here.

The numerical factors come from [32 products](https://github.com/khoruzhii/flip-cpd/blob/9eeb17f487f14103d7128cf290ae61535d8983b1/data/schemes_paper/ss-444-rank32-rec-0-0-0-z.txt) and [30 products](https://github.com/khoruzhii/flip-cpd/blob/9eeb17f487f14103d7128cf290ae61535d8983b1/data/schemes_paper/ss-444-rank30-rec-0-1-0-q.txt).

The converted factors use upper triangle input order, with the rational left side multiplied by four. [Khoruzhii's license](seeds/LICENSE.kgp) accompanies the data. The sum counts in this package come from the local optimizer.

## Engineering references

The timing reference is an internal study on braille raster Pisano clocks and waiting duality. The return grid, memory stride trap and five-beat copy sequence inform the model. The address formula, integer phase projection and selected latency examples are engineering choices here.

The device model follows NVIDIA's shared memory guide (CUDA C best practices guide, shared memory and memory banks section) and PTX matrix fragments (parallel thread execution guide, matrix fragments for mma.m16n8k32). NVIDIA's bank rules are only a proposed model for Metal.

| Read-only local reference | Snapshot | Use |
|---|---|---|
| SiliKernels `cuda/sm86/aletheion_sm86_ptx_foundry.cu` | `9ce31a26ef9e23c345f77f5ec069b504962714b2` | Warp copy and integer MMA conventions |
| Weft `src/weft/quant.py` | `5d7eac03696c2ff07ec70308b23b86a1d4088c1e` | INT4 encoding and codec test |
| OptiFab `docs/PROPOSALS.md`, section 2 | `782d9a8fbbae138fd2f81e6c82bc035c4c1cea26` | Independent job deferral |
