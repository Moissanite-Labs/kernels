# Typed spans improved binding, but the reader still overwrote negated facts

**kernels #103, Stage 1**

**Verdict: PARTIAL_DIAGNOSTIC_WIN. Stop at Stage 1.** The typed shallow pointer (1) scored **69 answers and 63 intact paths in 648 fresh cases**, against 11 and 10 for the byte pointer (0). Holding 0’s decisions and priorities constant, substituting 1’s operands and questions gave 96 answers and 84 intact paths. That is evidence for a binding gain on these matched cases. It did not transfer to the historical bank, where 1 scored 0/360. Adding clause attention to typed spans reduced fresh intact paths to 31. Graph feedback recovered none of the 144 delayed cases.

No candidate passed policy in even one of the 12 seed by bank-length groups. All four missed each 80% write, correction and deletion gate in every group. The absence of whole-system energy also blocks promotion independently. **No longer stage was launched.**

[All gate cells](#appendix-a-all-decision-cells) | [Failure analysis](#failure-analysis-by-arm) | [Raw results](stage1_gpu_run/results.json) | [Run inventory](stage1_gpu_run/README.md)

## The online comparison

Each score is **correct answers / strict intact chains**. Wins and losses count paired differences against 0, omitting ties. Arms A, B and whole-word pooling are controls. B has string matches only, all on empty targets. Time, peak, board power and energy are descriptive totals or weighted means across both banks. J/hit for an arm with no hits is undefined.
