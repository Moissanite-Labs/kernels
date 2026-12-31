# Preregistration of Law S2, written 2026-12-26T11:18:02-06:00 before any S2 residual on H, F, W was computed

frozen_s2.json sha256 `c31b91af80ad2d764ceed4ae05f245229d2b5099f59cfe4b75c3aa8d6af62db9` (it pins both law implementations, the loader and the fitter).

**Primary.** Law S2, three constants (lds, lat, pd) fitted on the 36 training rows (N in {1,16,64}, 35 kernels). occ = 4 cycles is
512 B at the published 128 B/clk; gap = 16 cycles is 512 B at 32 B/clk (v2 measured 31.93).
**Secondary, 36 + 1.** The same constants plus w, fitted on v2's N=64 depth arm (31 full-drain kernels). Not a 36-row model.

| Set | Rows | Status |
|---|---|---|
| H | 186 static probes, N in {24,40,56,80,96,120} | Not used in any fit. Not blind: v2's residual summaries and both G2 failures were read first. |
| W | 843 sweep rows, N != 64, kernels outside v2's training and H | Not used. v2's medians by order family were read first. |
| F | 186 fence rows | As H. Descriptive, no gate. |
| D64 | N=64 depth arm | Seen while choosing the form of w. The primary was fitted before this and not changed after. |

**Gates, each scored for primary and secondary.** Definitions as in v2: error is |pred/meas - 1|, a reversal is a strict prediction
overturned by more than 3 % inside one (N,B) cell. G1: H median < 2 %. G2: 0 reversals on H. G3: W median < 2 % and 0 reversals.
**G3b, stricter, new.** Median < 2 % on the full-drain (batched) rows of W alone, because the W median can pass while those rows fail.
**Null.** 2,000 label permutations within N, and within (N,B), seed 20261226. **Leave one N out.** Refit on the other N of the 222 static rows.
**Decision rule.** "Solved from 36 rows" needs the primary to pass G1, G2, G3 and G3b. Otherwise report the obstruction and the value of w.
**Expected.** The primary should fail G3b: w acts on an event that occurs in no training row, so those rows cannot inform it.
No refit after opening.
