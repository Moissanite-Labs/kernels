# Selection protocol

Each group of four calibration windows has three spaced WikiText train excerpts and one code excerpt. Use 48 windows in four balanced folds for ridge cross-validation and refit on those 48. Compute the norm proposals on these same 48 windows.

Choose the rounded diagonal penalty, step and positive hinge coefficient by mean KL + 0.05 NLL on the next eight windows in two balanced folds. Reserve the last eight, also two balanced folds, for choosing the lowest mean KL across B1, B2, B3 and B2+B3 in that tie order. Freeze all gains before any test score. No refit on these last two sets.

A chunk pools projections with a common input, so Q/K/V and gate/up each share a grid choice in B1. Other projections stand alone. B2 selects independently within each chunk. Both score clipped held-out projection SSE. Use the reference grid with the larger down-projection penalties for the 160-group MLP contractions.

B3 applies a positive hinge to B1. Also measure B2+B3. The hinge asks the student's teacher-top-two gap to reach the teacher gap capped at one nat. Use gamma in {0.01, 0.05}. Keep the chosen norm in N. Reflect or permute the actual rounded scale differences within each tensor subject to FP16 representability and the same bounds.

WikiText uses BOS 2, positions 0 through 16383 for the benchmark and the next 2048 for the short test. For each other test use 2048 targets starting a quarter of the way through the split and the first eight raw questions for greedy comparison, including ARC choices.

Decode 16 greedy tokens without early stopping. Use three pairs of 128 cached steps in fresh processes, alternating order. Require both WikiText perplexities to pass.
