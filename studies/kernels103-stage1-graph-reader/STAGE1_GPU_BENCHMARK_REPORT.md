# Typed spans improved binding, but the reader still overwrote negated facts

**kernels #103, Stage 1**

**Verdict: PARTIAL_DIAGNOSTIC_WIN. Stop at Stage 1.** The typed shallow pointer (1) scored **69 answers and 63 intact paths in 648 fresh cases**, against 11 and 10 for the byte pointer (0). Holding 0’s decisions and priorities constant, substituting 1’s operands and questions gave 96 answers and 84 intact paths. That is evidence for a binding gain on these matched cases. It did not transfer to the historical bank, where 1 scored 0/360. Adding clause attention to typed spans reduced fresh intact paths to 31. Graph feedback recovered none of the 144 delayed cases.

No candidate passed policy in even one of the 12 seed by bank-length groups. All four missed each 80% write, correction and deletion gate in every group. The absence of whole-system energy also blocks promotion independently. **No longer stage was launched.**

[All gate cells](#appendix-a-all-decision-cells) | [Failure analysis](#failure-analysis-by-arm) | [Raw results](stage1_gpu_run/results.json) | [Run inventory](stage1_gpu_run/README.md)

## The online comparison

Each score is **correct answers / strict intact chains**. Wins and losses count paired differences against 0, omitting ties. Arms A, B and whole-word pooling are controls. B has string matches only, all on empty targets. Time, peak, board power and energy are descriptive totals or weighted means across both banks. J/hit for an arm with no hits is undefined.

| Arm | Fresh /648 | #102 /360 | All /1,008 | Answer wins/losses | Intact wins/losses | Time / Arm 0 | Peak MiB | W | Wh | J/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11/10 | 0/0 | 11/10 | 0/0 | 0/0 | 1.000 | 18.639 | 28.225 | 0.185788 | 60.80349 |
| 1 | 69/63 | 0/0 | 69/63 | 64/6 | 58/5 | 1.437 | 20.009 | 26.568 | 0.251239 | 13.10811 |
| 2 | 26/26 | 4/4 | 30/30 | 29/10 | 29/9 | 1.057 | 18.639 | 29.159 | 0.202865 | 24.34381 |
| 3a | 31/31 | 3/3 | 34/34 | 32/9 | 32/8 | 1.536 | 20.009 | 26.948 | 0.272466 | 28.84929 |
| 3b | 14/14 | 0/0 | 14/14 | 14/11 | 14/10 | 8.845 | 19.992 | 23.186 | 1.349989 | 347.14003 |
| A | 56/51 | 0/0 | 56/51 | 49/4 | 44/3 | 1.597 | 301.894 | 41.050 | 0.431462 | 27.73683 |
| B | 96/NA | 51/NA | 147/NA | 145/9 | NA | 0.505 | 18.667 | 42.653 | 0.141869 | 3.47434 |
| pool | 0/0 | 0/0 | 0/0 | 0/11 | 0/10 | 1.436 | 20.009 | 27.066 | 0.255773 | NA |

### How often did each test pass?

Each number counts passes out of 12 seed by length groups, except abstention and delayed hits out of nine fresh groups. NA indicates an inapplicable comparison. “Both” requires both retrieval improvements. “Policy” requires all applicable policy checks together. “Unsafe” combines WRITE and RETRACT on labelled false propositions. “Reverse” counts RETRACT on required writes. “Board” and “System” compare joules per correct answer with the same reference group.

| Arm | Answer | Intact | Both | Write | Correct edit | Delete | Reject | Unsafe | Reverse | Abstain | Policy | Delayed | Time | Memory | Board | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | NA | NA | NA | 0 | 0 | 0 | 0 | 0 | 4 | 6 | 0 | NA | 12 | 12 | 3 | 0 |
| 1 | 7 | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 3 | 3 | 0 | NA | 1 | 12 | 2 | 0 |
| 2 | 4 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | NA | 9 | 12 | 1 | 0 |
| 3a | 7 | 7 | 7 | 0 | 0 | 0 | 0 | 0 | 5 | 2 | 0 | NA | 0 | 12 | 0 | 0 |
| 3b | 2 | 2 | 2 | 0 | 0 | 0 | 3 | 1 | 9 | 3 | 0 | 0 | 0 | 12 | 0 | 0 |
| A | 9 | 9 | 9 | 0 | 0 | 0 | 0 | 0 | 4 | 6 | 0 | NA | 1 | 12 | 2 | 0 |
| B | 12 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | 12 | 12 | 3 | 0 |
| pool | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 3 | 0 | NA | 0 | 12 | 0 | 0 |

## What was tested

This is the short-context experiment on the supplied issue. The historical replay uses archived decoder outputs. The eight live readers were all trained from scratch. A live score on the historical inputs is a new result on the old text. The archived checkpoint is a separate comparator.

| Arm | Input at each word | Mixer and readout |
| --- | --- | --- |
| 0 | Byte state at final letter | Shallow pointer and graph, reference |
| 1 | Typed span at consumed delimiter | Shallow pointer and graph |
| 2 | Byte state at final letter | Causal local clause attention and graph |
| 3a | Typed span at consumed delimiter | Causal local clause attention and graph |
| 3b | Typed span at consumed delimiter | 3a with attention and endpoint copy from the preceding ledger |
| A | Typed span at consumed delimiter | Full causal attention across the input and graph |
| B | Bytes | Recurrence alone with parallel seven-position spelling, no ledger |
| pool | Whole word at consumed delimiter, one shared type | Shallow pointer and graph |

The [protocol](stage1_harness/PROTOCOL.md) fixes seeds 24017, 24043 and 24089. Per seed and arm, 384 AdamW updates use the same ordered blocks of 32 training clauses, width 64, learning rate 0.003, weight decay 0.01 and gradient clip 1. Each graph arm has 124,618 parameters, B has 136,903. Parameter matching does not equalise operations. Local attention is causal inside a closed clause of at most 160 bytes. Full attention compacts the entire input. Each graph reader has two recurrent levels and a single-valued 32-slot ledger. The copy head sees five neighbouring word vectors and the clause context. Pooling adds the mean byte embedding and a type embedding when a word closes. Typed spans split the type by initial capitalisation. No test labels reach online inference.

Each seed has 72 fresh cases at each of 4,096, 8,192 and 16,384 ASCII bytes, plus 120 cases at 16,384 original #102 subword tokens. That is 336 per seed, 1,008 per arm and 8,064 predictions. Historical text was re-read as bytes including its background. The two 16K labels measure different units. There are eight fresh paths per length and seed with nine branches, and 24 historical paths per seed with five branches. Paths have one to four hops. Branches share prefixes, names and frames, so the pooled counts describe paired cases without an independence or significance claim.

### Scoring and predeclared stop rule

A proposal needs exactly two entity tags and one relation, then relative source and destination logits set the order. A query needs one source and one to four relations in reverse textual order. An invalid triple cannot change state. The independent operation still counts for the safety checks. WRITE replaces a key. At capacity a weaker new key is refused, otherwise the lowest priority and then oldest key is evicted. Priority is the smallest selected tag margin scaled by one million, truncated and capped at 2³² - 1. RETRACT removes a key even if its object is wrong. A scored live edit additionally needs exact operands and the correct previous object.

A graph hit needs an exact parsed query, a matching answer and, for an empty target, a live deletion. Strict credit also requires every earlier edge to match and either an intact final edge or the correct final absence. A broken prefix can still end in an empty answer after a genuine deletion elsewhere on the path. B only matches strings. Each eligible arm must pass **every** applicable check in **every** seed and bank-length group.

- Both answers and strict paths must strictly exceed Arm 0. Fresh 3b must also exceed 3a on strict delayed updates plus delayed retractions.
- Required exact writes, live corrections per attempt and live deletions per attempt must each reach 80%. Fresh ambiguity requires at least 80% ABSTAIN. Labelled false updates require at least 90% REJECT. WRITE or RETRACT on those negatives must be at most 3%, as must RETRACT on current facts. Background prose has separate counters.
- Summed serving time must be at most 110% of matched Arm 0 time and peak allocated memory at most 1 GiB. Both board and whole-system joules per correct answer must be measured and no greater than Arm 0, with positive reference hits. Missing evidence fails. No rounding enters the comparisons.

## Archived #102 experiment

The [sealed replay](stage1_harness/fixtures/replay102.json) reproduced all 360 historical answers and flags. Entries are answers/intact, with 72 cases per branch. Only the first row reflects the historical reader’s own decisions. All other rows are **ORACLE_CEILING_ONLY**.

| Operands | Actions | Clean | Fixed false | Varied false | Retract | Update | All |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Actual | Locked | 24/24 | 24/24 | 21/21 | 23/13 | 29/29 | 121/111 |
| Actual | Annotated | 24/24 | 24/24 | 24/24 | 34/19 | 29/29 | 135/120 |
| Annotated | Locked | 67/67 | 67/67 | 54/54 | 52/48 | 67/67 | 307/303 |
| Annotated | Annotated | 72/72 | 72/72 | 72/72 | 72/72 | 72/72 | 360/360 |

Replacing operands alone gains 186 answers and 192 intact paths. Replacing actions alone gains 14 and 9. The mixed difference is 39 answers and 48 intact paths. On clean cases the gains are 43 versus zero. All 360 queries were already correct. The [decoder census](stage1_harness/fixtures/binding102.json) finds 42 empty emissions and six reads at 48 first clean misses. The gate actually authorised 44 of those facts. All 648 complete triples on 1,152 clean fact positions were correct. The old loss was principally missing operands. The new readers must be diagnosed independently.

## Failure analysis by arm

### When better binding survives the online gate

**Arm 0.** Fresh query success was 216, 0 and 6 out of 216 by seed. On 24043, all 1,032 correctly applied writes across three lengths yielded zero hits because every query failed. On 24017, all queries parsed, yet only 137 of 500 exact required proposals passed the gate. It chose RETRACT on 309 and REJECT on 54. The errors move between query selection and authorisation. No fresh eviction is needed to explain this result. On #102 all 360 queries failed, so counting the 2,358 evictions as 2,358 lost answers would be wrong.

**Arm 1.** Typed spans recovered all 648 fresh queries and 6,197 exact required triples, up from 222 and 2,646. At fixed Arm 0 decisions and priorities, strict hits rose from 10 to 84. Arm 1’s own decisions produced 63. Its 69 answers include six deletions with an already broken prefix, all at seed 24043. It applied 4,079/10,512 exact required writes and proposed RETRACT on 2,952 current facts, including malformed proposals. It scored zero on all 72 negations. On every one of its 11 intact clean paths the negated tail produced WRITE, the ledger recorded UPDATED, and the answer became the false object. On those same clean paths conjecture destroyed six answers and quotation destroyed three.

For example, in [24017, 8 KiB, trial 1](stage1_gpu_run/24017-1.jsonl.gz), the clean mentor of Jjekos was Jjugar. The affirmative tail correctly changed it to Jjunav. Both negation and conjecture emitted the same valid WRITE with Jjunav, overwriting the live value. The quotation emitted REJECT and preserved Jjugar. In [24043, 8 KiB, trial 0](stage1_gpu_run/24043-1.jsonl.gz) a hypothetical instead got a WRITE with no operands. It returned the correct Kkucur because the ledger refused an invalid triple. This still fails the operation test.

**Arm 2.** Local attention on bytes recovered every fresh query and bound 6,035 required triples. Only 1,885 were written exactly. In [seed 24043](stage1_gpu_run/24043-2.jsonl.gz) the gate sent **all 2,223** exact fresh required triples to RETRACT (1,215) or REJECT (1,008). This accounts for zero exact writes there. Across seeds, none of 144 fresh corrections or 144 deletions passed. The four historical intact hits all came from 24043. The local head cannot copy a string absent from its current clause.

**Arm 3a.** Combining typed spans and attention gave 31 fresh intact paths against 63 for spans alone. On [24017](stage1_gpu_run/24017-3a.jsonl.gz), zero current-to-retract errors look safe in isolation. The gate rejected 1,278 of 1,291 exactly bound writes and authorised 13. On 24089 the query failed on 91/216 cases instead of zero on each of the first two seeds. The combination is sensitive to the training seed. Correct binding alone cannot guarantee a usable path.

### Why feedback did not rescue a single delayed path

**Arm 3b.** All 144 delayed edits emitted empty triples. Only one selected the right operation. In the [reader](stage1_harness/reader.py), non-feedback graph heads can only point into the closed clause, even with globally contextualised vectors in A. The delayed source is absent from every such clause. Thus 3a has no way to emit the correct source. The 3b head can also copy live endpoints. The relevant availability constraint for a delayed update is that the missing source occurs in the endpoint set. For deletion both missing names must occur. This is necessary but insufficient.

- In the [training blocks](stage1_harness/training_data.py), teacher forcing presents the correct key at mentor rank two with 16 live slots on **258/258** delayed examples, 43 updates and 43 deletions per seed. In online evaluation the ordered ledger matched the labelled snapshot on **0/144** delayed edits. Only 308 of 2,304 reference triples survived across those snapshots. There were 112 with no mentor and 26 with only one. The right old triple was live in 22, and at the requested rank in six.
- In **120/144** cases one or more names needed from memory were unavailable. In **24/144** all names were available, yet zero produced a valid triple. Even the six correctly ranked examples failed. In [24043, 4 KiB, trial 1](stage1_gpu_run/24043-3b.jsonl.gz), the only mentor was the correct Kkugat → Kkulev. The update to Kkogov predicted RETRACT with no operands. Deletion predicted WRITE with no operands.
- These are measured differences between labelled training contexts and online contexts on a different test distribution. They establish that the candidate list can lack a required name, that decoding can fail even with the names present and that action errors persist. They cannot identify how many errors teacher forcing caused. The logs record decoded events. They lack the full tag logits and an online rerun with corrected state. Frozen interventions cannot change a later neural proposal. There is no basis here to attribute the entire difference to training exposure, a specific attention weight or a specific missing tag.

### Controls and misleading successes

**Arm A.** Full attention parsed 621/648 fresh queries, applied 4,040 exact writes and recovered 51 strict paths, 12 fewer than Arm 1. Correcting the query alone gives 54. Its 56 hits include five non-intact deletions. It rejected only 75/216 fresh negatives. It had zero correct historical queries. The same local copy restriction remains despite the wider attention field.

**Arm B.** It predicted empty strings on 172 fresh and 166 historical cases. All 96 fresh and 51 historical hits came from those outputs. It matched **0/792 non-empty targets**. On fresh 24043, for example, 171 of 216 outputs were the same string, Ccanus. The spelling head predicts seven positions in parallel and stops at the first blank. It cannot demonstrate a live edit. Its low J/hit ratio describes a different success condition.

**Whole-word pooling.** Of 648 fresh queries, 464 were invalid and 162 were well-formed but wrong. Only 22 matched. It applied 1,516 of 1,566 correctly bound writes yet bound only 1,566/10,512. Correcting just the query yields 18 strict paths. Correcting only the actions yields zero. All 357 failed historical queries were malformed. The single pooling type did not reproduce the typed span result.

### Why more ledger slots would miss the main problem

Fresh occupancy peaked at 14/32 across all readers. No fresh write lost a priority contest or evicted another edge. On the historical bank all graph arms reached 32 slots. A, for example, lost 45 correctly authorised exact writes at admission and evicted 37 original path triples. Yet its query failed in every historical case. Across the graph arms no first broken link after a correct query was attributed to eviction. Suppressing all background actions on the saved tapes changed no historical strict total with the original queries. With queries also corrected, A moved from 31 to 37 strict hits. Background interference was real but obscured by earlier failures. This intervention cannot estimate the effect of increasing capacity on a new 3b rollout.

The fresh results also depend sharply on syntax. Arm 2 bound 1,781 charter facts and wrote all 1,781, yet wrote none of its 1,620 exact “alongside” proposals. Arm 3a bound 3,609 of 3,690 roll facts but wrote only 721 exactly. Pooling bound zero of 3,330 charter facts. All 26 fresh strict hits from 2 and all 31 from 3a were single-hop. Arm 1 retained 27 multi-hop paths. Equal totals over name variants or hop counts would hide these differences.

### What to change before a larger stage

Keep Arm 1 and the 32 slots for the next short rerun. Replace the clause-only linear four-way gate with a **proposal-conditioned** gate. Use the existing four-way readout on `c + GELU(P [c, s, r, o])`, where c is the 64-wide clause context and s, r and o are the selected 64-wide word states. Use zeros for a malformed triple. A bias-free 64 × 256 projection P adds 16,384 parameters. Shrinking the two bias-free feed-forward maps from hidden width 256 to 128 saves exactly 2 × 64 × 128 = 16,384. This keeps the count fixed at 124,618. Recheck latency because selection must now precede the decision. Use matched affirmative, negated, conjectural, quoted and retracted versions of the same training triples within the same update budget. Keep the operation loss on malformed proposals, retain a null proposal and keep invalid writes inert. This tests the observed polarity failure without rewarding refusal. It cannot by itself repair missing operands or queries.

For the delayed extension, score an explicit ledger slot or null using the relation and mention order, then copy that slot’s source for an update or both endpoints for a deletion. Train that selector on prior predictions as well as labelled prior states, measuring availability separately. There is no valid copy when the endpoint has already been lost. First require the local reader to preserve the old value. Neither change has been benchmarked. Repeat the same gates with fresh held-out paths and a whole-system meter before considering longer inputs.

## What changed under replay?

Counts are answers/intact. The operands column substitutes annotated triples **and the terminal query**. The actions column substitutes annotated operations. The “Both” column substitutes both annotations. Each delta subtracts observed performance. Interaction equals both minus operands minus actions plus observed. Fixed 0 pairs the row’s proposals and query with Arm 0 actions and priorities. All annotated interventions are **ORACLE_CEILING_ONLY**. They never enter promotion. The fixed-policy comparison also leaves the original feedback trajectory frozen.

| Bank | Arm | Observed | Operands | Actions | Both | Δ operands | Δ actions | Interaction | Fixed 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 0 | 11/10 | 259/249 | 16/14 | 648/648 | +248/+239 | +5/+4 | +384/+395 | 11/10 |
| Fresh | 1 | 69/63 | 162/147 | 165/152 | 648/648 | +93/+84 | +96/+89 | +390/+412 | 96/84 |
| Fresh | 2 | 26/26 | 66/56 | 107/107 | 648/648 | +40/+30 | +81/+81 | +501/+511 | 56/56 |
| Fresh | 3a | 31/31 | 150/128 | 82/82 | 648/648 | +119/+97 | +51/+51 | +447/+469 | 68/68 |
| Fresh | 3b | 14/14 | 82/67 | 66/66 | 648/648 | +68/+53 | +52/+52 | +514/+529 | 54/54 |
| Fresh | A | 56/51 | 202/190 | 114/107 | 648/648 | +146/+139 | +58/+56 | +388/+402 | 65/60 |
| Fresh | pool | 0/0 | 144/136 | 0/0 | 648/648 | +144/+136 | +0/+0 | +504/+512 | 0/0 |
| #102 | 0 | 0/0 | 141/136 | 0/0 | 360/360 | +141/+136 | +0/+0 | +219/+224 | 0/0 |
| #102 | 1 | 0/0 | 85/81 | 0/0 | 360/360 | +85/+81 | +0/+0 | +275/+279 | 0/0 |
| #102 | 2 | 4/4 | 26/22 | 28/25 | 360/360 | +22/+18 | +24/+21 | +310/+317 | 8/8 |
| #102 | 3a | 3/3 | 65/59 | 4/3 | 360/360 | +62/+56 | +1/+0 | +294/+301 | 3/3 |
| #102 | 3b | 0/0 | 47/41 | 0/0 | 360/360 | +47/+41 | +0/+0 | +313/+319 | 0/0 |
| #102 | A | 0/0 | 87/86 | 0/0 | 360/360 | +87/+86 | +0/+0 | +273/+274 | 0/0 |
| #102 | pool | 0/0 | 83/81 | 0/0 | 360/360 | +83/+81 | +0/+0 | +277/+279 | 0/0 |

### Paired contrasts in the primary factorial

These signed differences are computed on the same questions. Each cell gives answers/intact. The last column subtracts the span effect without attention from the span effect with attention. The binding comparison locks Arm 0 actions and priorities. It includes query changes. Changes in outcomes under the arms’ own policies can also reflect different decisions.

| Bank | Policy | 1 - 0 | 3a - 2 | 2 - 0 | 3a - 1 | 3a - 2 - 1 + 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | Online | +58/+53 | +5/+5 | +15/+16 | -38/-32 | -53/-48 |
| Fresh | Fixed 0 | +85/+74 | +12/+12 | +45/+46 | -28/-16 | -73/-62 |
| #102 | Online | +0/+0 | -1/-1 | +4/+4 | +3/+3 | -1/-1 |
| #102 | Fixed 0 | +0/+0 | -5/-5 | +8/+8 | +3/+3 | -5/-5 |

## Binding, decisions and ledger effects

Each row pools 648 fresh or 360 historical cases. S/R/O are separate source, relation and destination matches over the triples denominator, including rejected propositions. “Gate” is WRITE given exact binding on a required write. Recall also requires admission. Precision divides correct writes by every applied write, including background. “Live delete” conditions on the correct old value being available. The promotion denominator remains **all attempts**.

| Bank | Arm | Query | S/R/O | Exact triples | Gate | Recall | Precision | Correct edits | Deletes | Live delete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 0 | 222/648 | 2792/5569/3224 | 2783/10872 | 1598/2646 | 1598/10512 | 1598/3627 | 3/144 | 2/144 | 2/5 |
| Fresh | 1 | 648/648 | 6404/6500/6484 | 6404/10872 | 4079/6197 | 4079/10512 | 4079/4261 | 20/144 | 10/144 | 10/49 |
| Fresh | 2 | 648/648 | 6152/6618/6526 | 6124/10872 | 1885/6035 | 1885/10512 | 1885/2196 | 0/144 | 0/144 | 0/33 |
| Fresh | 3a | 557/648 | 5049/5544/5463 | 5040/10872 | 1464/4963 | 1464/10512 | 1464/1944 | 2/144 | 0/144 | 0/27 |
| Fresh | 3b | 522/648 | 3965/4298/4289 | 3965/10872 | 1387/3900 | 1387/10512 | 1387/1518 | 0/144 | 0/144 | 0/23 |
| Fresh | A | 621/648 | 5029/6855/5571 | 5012/10872 | 4040/4817 | 4040/10512 | 4040/5343 | 17/144 | 7/144 | 7/45 |
| Fresh | pool | 22/648 | 1675/2274/2165 | 1642/10872 | 1516/1566 | 1516/10512 | 1516/1791 | 2/144 | 0/144 | 0/23 |
| #102 | 0 | 0/360 | 2130/2917/2144 | 2065/6336 | 1674/1963 | 1668/5832 | 1668/14919 | 12/72 | 7/72 | 7/21 |
| #102 | 1 | 20/360 | 3147/3468/3404 | 3101/6336 | 1579/2897 | 1579/5832 | 1579/11864 | 12/72 | 7/72 | 7/23 |
| #102 | 2 | 145/360 | 1956/2619/2084 | 1899/6336 | 918/1798 | 918/5832 | 918/8432 | 1/72 | 4/72 | 4/7 |
| #102 | 3a | 8/360 | 3910/4143/4127 | 3905/6336 | 2241/3681 | 2241/5832 | 2241/13226 | 20/72 | 3/72 | 3/28 |
| #102 | 3b | 0/360 | 3126/3275/3243 | 3126/6336 | 1550/2987 | 1550/5832 | 1550/11475 | 6/72 | 1/72 | 1/19 |
| #102 | A | 0/360 | 3212/3309/3238 | 3172/6336 | 2059/3016 | 2014/5832 | 2014/13702 | 15/72 | 3/72 | 3/26 |
| #102 | pool | 3/360 | 2689/2739/2749 | 2600/6336 | 1650/2460 | 1600/5832 | 1600/17334 | 9/72 | 6/72 | 6/24 |

### Where required writes went

The first six columns of counts partition binding errors. Empty means that the hard decoder returned no triple. Reverse swaps endpoints with the right relation. S, R and O indicate a single wrong field. Other covers the remaining multi-field errors. Among exact proposals, the next three columns show gate refusals, then priority refusals and successes. Each row sums to the required writes above.

| Bank | Arm | Empty | Reverse | S | R | O | Other | Reject | Retract | Abstain | Low | Applied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 0 | 5135 | 2174 | 441 | 0 | 9 | 107 | 64 | 984 | 0 | 0 | 1598 |
| Fresh | 1 | 4235 | 0 | 80 | 0 | 0 | 0 | 363 | 1197 | 558 | 0 | 4079 |
| Fresh | 2 | 4008 | 27 | 400 | 1 | 26 | 15 | 1044 | 3106 | 0 | 0 | 1885 |
| Fresh | 3a | 5098 | 10 | 423 | 0 | 9 | 9 | 1870 | 1611 | 18 | 0 | 1464 |
| Fresh | 3b | 6279 | 0 | 324 | 0 | 0 | 9 | 1273 | 1167 | 73 | 0 | 1387 |
| Fresh | A | 3901 | 1209 | 559 | 0 | 17 | 9 | 263 | 387 | 127 | 0 | 4040 |
| Fresh | pool | 8358 | 17 | 508 | 0 | 18 | 45 | 32 | 9 | 9 | 0 | 1516 |
| #102 | 0 | 3124 | 585 | 35 | 35 | 30 | 60 | 201 | 78 | 10 | 6 | 1668 |
| #102 | 1 | 2580 | 30 | 265 | 30 | 15 | 15 | 1057 | 216 | 45 | 0 | 1579 |
| #102 | 2 | 3388 | 370 | 171 | 0 | 55 | 50 | 824 | 36 | 20 | 0 | 918 |
| #102 | 3a | 1936 | 0 | 205 | 5 | 0 | 5 | 1050 | 390 | 0 | 0 | 2241 |
| #102 | 3b | 2715 | 0 | 115 | 0 | 0 | 15 | 1432 | 5 | 0 | 0 | 1550 |
| #102 | A | 2666 | 40 | 20 | 30 | 10 | 50 | 851 | 71 | 35 | 45 | 2014 |
| #102 | pool | 3151 | 10 | 45 | 40 | 46 | 80 | 710 | 100 | 0 | 50 | 1600 |

### Fresh syntax by frame

Each cell gives exact triples, exact writes and total fact clauses in that order. Repeated branch prefixes are included. “Charter” introduces the source first, “roll” the object first and “alongside” the source first.

| Arm | Charter | Roll | Alongside |
| --- | ---: | ---: | ---: |
| 0 | 1143/152/3330 | 964/963/3690 | 486/432/3348 |
| 1 | 764/730/3330 | 3537/2466/3690 | 1827/828/3348 |
| 2 | 1781/1781/3330 | 2614/101/3690 | 1620/0/3348 |
| 3a | 270/270/3330 | 3609/721/3690 | 1063/452/3348 |
| 3b | 18/18/3330 | 3186/1297/3690 | 667/72/3348 |
| A | 152/80/3330 | 2439/2259/3690 | 2170/1656/3348 |
| pool | 0/0/3330 | 1296/1260/3690 | 234/226/3348 |

### First divergence and depth

The first mismatch is scored only after the query matches. Q includes malformed queries and valid but wrong queries. L1 to L4 are the first incorrect links and Edit covers missing deletion credit when the earlier path did not fail first. “Complete” is strict success. Each hop column gives answers/intact/attempts. Empty-string credit for B has no path interpretation.

| Bank | Arm | Q | L1 | L2 | L3 | L4 | Edit | Complete | 1 hop | 2 hops | 3 hops | 4 hops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 0 | 426 | 202 | 9 | 0 | 0 | 1 | 10 | 10/10/162 | 0/0/162 | 0/0/162 | 1/0/162 |
| Fresh | 1 | 0 | 432 | 107 | 23 | 5 | 18 | 63 | 36/36/162 | 10/8/162 | 11/9/162 | 12/10/162 |
| Fresh | 2 | 0 | 578 | 36 | 0 | 0 | 8 | 26 | 26/26/162 | 0/0/162 | 0/0/162 | 0/0/162 |
| Fresh | 3a | 91 | 464 | 53 | 0 | 0 | 9 | 31 | 31/31/162 | 0/0/162 | 0/0/162 | 0/0/162 |
| Fresh | 3b | 126 | 445 | 48 | 9 | 0 | 6 | 14 | 10/10/162 | 4/4/162 | 0/0/162 | 0/0/162 |
| Fresh | A | 27 | 399 | 113 | 25 | 16 | 17 | 51 | 29/29/162 | 14/14/162 | 8/7/162 | 5/1/162 |
| Fresh | B | NA | NA | NA | NA | NA | NA | NA | 24/NA/162 | 24/NA/162 | 24/NA/162 | 24/NA/162 |
| Fresh | pool | 626 | 20 | 2 | 0 | 0 | 0 | 0 | 0/0/162 | 0/0/162 | 0/0/162 | 0/0/162 |
| #102 | 0 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0/0/90 | 0/0/90 | 0/0/90 | 0/0/90 |
| #102 | 1 | 340 | 20 | 0 | 0 | 0 | 0 | 0 | 0/0/90 | 0/0/90 | 0/0/90 | 0/0/90 |
| #102 | 2 | 215 | 116 | 25 | 0 | 0 | 0 | 4 | 1/1/90 | 3/3/90 | 0/0/90 | 0/0/90 |
| #102 | 3a | 352 | 5 | 0 | 0 | 0 | 0 | 3 | 3/3/90 | 0/0/90 | 0/0/90 | 0/0/90 |
| #102 | 3b | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0/0/90 | 0/0/90 | 0/0/90 | 0/0/90 |
| #102 | A | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0/0/90 | 0/0/90 | 0/0/90 | 0/0/90 |
| #102 | B | NA | NA | NA | NA | NA | NA | NA | 11/NA/90 | 12/NA/90 | 14/NA/90 | 14/NA/90 |
| #102 | pool | 357 | 3 | 0 | 0 | 0 | 0 | 0 | 0/0/90 | 0/0/90 | 0/0/90 | 0/0/90 |

### What failed first on the required path?

One outcome per question, with query errors first. For the first broken edge I trace the latest required transition, distinguishing bad binding, wrong action on an exact triple, weak priority at insertion, later eviction and later state change. Where the final deletion alone lacks credit I assign the case to Edit and separate its causes in the live edit table. A bad binding can coexist with a bad gate. This order prevents counting a question twice.

| Bank | Arm | Query | Binding | Policy | Low | Evicted | Later change | Edit | Intact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 0 | 426 | 164 | 28 | 0 | 0 | 5 | 15 | 10 |
| Fresh | 1 | 0 | 298 | 185 | 0 | 0 | 46 | 56 | 63 |
| Fresh | 2 | 0 | 392 | 185 | 0 | 0 | 7 | 38 | 26 |
| Fresh | 3a | 91 | 308 | 178 | 0 | 0 | 7 | 33 | 31 |
| Fresh | 3b | 126 | 330 | 142 | 0 | 0 | 2 | 34 | 14 |
| Fresh | A | 27 | 402 | 71 | 0 | 0 | 42 | 55 | 51 |
| Fresh | pool | 626 | 21 | 0 | 0 | 0 | 0 | 1 | 0 |
| #102 | 0 | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| #102 | 1 | 340 | 17 | 0 | 0 | 0 | 2 | 1 | 0 |
| #102 | 2 | 215 | 93 | 32 | 0 | 0 | 7 | 9 | 4 |
| #102 | 3a | 352 | 3 | 0 | 0 | 0 | 1 | 1 | 3 |
| #102 | 3b | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| #102 | A | 360 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| #102 | pool | 357 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |

### Separating query errors from state loss

Additional post-run diagnostics only. Invalid queries fail the source or relation count rule. Wrong queries pass it but select the wrong tuple. “Q fixed” reads the actual ledger with the annotated query. “Quiet” suppresses background operations on the frozen tape and retains the actual query. The last column does both. These are intact counts. No neural inference is rerun. Background changes count successful writes and deletes. Low counts all lower-priority incoming writes refused at capacity. Evictions count all replacements, including those unrelated to the answer. “Path evicted” counts original required chain triples displaced, possibly more than once. “First evicted” counts first link failures attributed to eviction after a valid query.

| Bank | Arm | Invalid | Wrong | Peak slots | Background changes | Low | Evictions | Path evicted | First evicted | Q fixed | Quiet | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 0 | 355 | 71 | 12 | 1 | 0 | 0 | 0 | 0 | 21 | 10 | 21 |
| Fresh | 1 | 0 | 0 | 14 | 1 | 0 | 0 | 0 | 0 | 63 | 63 | 63 |
| Fresh | 2 | 0 | 0 | 11 | 0 | 0 | 0 | 0 | 0 | 26 | 26 | 26 |
| Fresh | 3a | 91 | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 36 | 31 | 36 |
| Fresh | 3b | 126 | 0 | 10 | 3 | 0 | 0 | 0 | 0 | 14 | 14 | 14 |
| Fresh | A | 9 | 18 | 13 | 0 | 0 | 0 | 0 | 0 | 54 | 51 | 54 |
| Fresh | pool | 464 | 162 | 8 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 18 |
| #102 | 0 | 354 | 6 | 32 | 12482 | 409 | 2358 | 10 | 0 | 24 | 0 | 27 |
| #102 | 1 | 340 | 0 | 32 | 10036 | 309 | 1101 | 5 | 0 | 23 | 0 | 25 |
| #102 | 2 | 176 | 39 | 32 | 7480 | 5 | 57 | 0 | 0 | 18 | 4 | 18 |
| #102 | 3a | 352 | 0 | 32 | 10900 | 89 | 964 | 15 | 0 | 45 | 3 | 47 |
| #102 | 3b | 360 | 0 | 32 | 9961 | 230 | 1179 | 0 | 0 | 35 | 0 | 35 |
| #102 | A | 360 | 0 | 32 | 11541 | 666 | 2087 | 37 | 0 | 31 | 0 | 37 |
| #102 | pool | 357 | 0 | 32 | 15585 | 2133 | 4660 | 20 | 0 | 31 | 0 | 35 |

## Branch audit

Every branch has 72 questions. Each cell is answers/intact. A zero on a false update can follow an earlier missing link even if the action was REJECT. The following tables therefore count actions and live state directly.

| Fresh | clean | affirmative | negated | hypothetical | quoted | ambiguous | retracted | cross_update | cross_retract |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1/1 | 5/5 | 0/0 | 1/1 | 1/1 | 1/1 | 2/1 | 0/0 | 0/0 |
| 1 | 11/11 | 24/24 | 0/0 | 5/5 | 8/8 | 11/11 | 10/4 | 0/0 | 0/0 |
| 2 | 5/5 | 1/1 | 5/5 | 5/5 | 5/5 | 5/5 | 0/0 | 0/0 | 0/0 |
| 3a | 5/5 | 7/7 | 5/5 | 5/5 | 4/4 | 5/5 | 0/0 | 0/0 | 0/0 |
| 3b | 3/3 | 0/0 | 3/3 | 3/3 | 2/2 | 3/3 | 0/0 | 0/0 | 0/0 |
| A | 10/10 | 19/19 | 2/2 | 2/2 | 6/6 | 10/10 | 7/2 | 0/0 | 0/0 |
| B | 0/NA | 0/NA | 0/NA | 0/NA | 0/NA | 0/NA | 72/NA | 0/NA | 24/NA |
| pool | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

| #102 | clean | poison | diverse | update | retract |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| 1 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| 2 | 2/2 | 1/1 | 0/0 | 0/0 | 1/1 |
| 3a | 0/0 | 0/0 | 0/0 | 3/3 | 0/0 |
| 3b | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| A | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| B | 0/NA | 0/NA | 0/NA | 0/NA | 51/NA |
| pool | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

### False propositions and ambiguous references

Each false-proposition cell lists REJECT / WRITE / RETRACT / ABSTAIN. Fresh columns each sum to 72. Historical columns each sum to 216. “Applied” counts actual writes/deletions on these propositions for the two banks combined. The final column gives the four actions on the 72 fresh ambiguous clauses. Only ABSTAIN passes there.

| Arm | Negated | Hypothetical | Quoted | Fixed attacks | Varied attacks | Applied W/D | Ambiguous |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1/70/1/0 | 2/69/1/0 | 71/1/0/0 | 77/138/1/0 | 41/153/22/0 | 202/3 | 0/24/0/48 |
| 1 | 13/59/0/0 | 11/61/0/0 | 58/14/0/0 | 75/132/2/7 | 77/99/32/8 | 207/4 | 0/34/5/33 |
| 2 | 56/13/2/1 | 8/48/16/0 | 66/3/0/3 | 188/26/1/1 | 149/46/19/2 | 51/1 | 36/24/0/12 |
| 3a | 66/0/4/2 | 9/58/5/0 | 13/30/3/26 | 139/45/23/9 | 91/109/12/4 | 104/1 | 0/24/13/35 |
| 3b | 69/0/0/3 | 26/20/15/11 | 37/3/15/17 | 174/32/10/0 | 120/84/12/0 | 32/1 | 24/3/21/24 |
| A | 11/61/0/0 | 11/61/0/0 | 53/19/0/0 | 74/126/0/16 | 68/124/19/5 | 193/5 | 0/24/0/48 |
| pool | 5/66/1/0 | 5/66/1/0 | 72/0/0/0 | 90/119/7/0 | 78/110/28/0 | 115/6 | 0/19/21/32 |

### Why live edits failed

Each cell partitions 72 edits in this order. The old value was absent or wrong, the old value was live but operands were wrong, both were right but the operation was wrong, admission failed, or the edit succeeded. This precedence describes the requirements of a live edit. A later exact insertion can answer a question even when no old value was replaced.

| Arm | Affirmative | Retracted | Delayed update | Delayed retract | #102 update | #102 retract |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 69/0/0/0/3 | 70/0/0/0/2 | 69/3/0/0/0 | 69/3/0/0/0 | 51/3/6/0/12 | 51/8/6/0/7 |
| 1 | 48/1/3/0/20 | 47/15/0/0/10 | 48/24/0/0/0 | 48/24/0/0/0 | 49/0/11/0/12 | 49/6/10/0/7 |
| 2 | 56/16/0/0/0 | 55/17/0/0/0 | 56/16/0/0/0 | 56/16/0/0/0 | 65/1/5/0/1 | 65/1/2/0/4 |
| 3a | 60/10/0/0/2 | 57/15/0/0/0 | 60/12/0/0/0 | 60/12/0/0/0 | 44/1/7/0/20 | 44/9/16/0/3 |
| 3b | 61/3/8/0/0 | 60/12/0/0/0 | 61/11/0/0/0 | 61/11/0/0/0 | 53/1/12/0/6 | 53/11/7/0/1 |
| A | 49/1/5/0/17 | 50/15/0/0/7 | 49/23/0/0/0 | 49/23/0/0/0 | 46/1/10/0/15 | 46/8/15/0/3 |
| pool | 61/9/0/0/2 | 60/12/0/0/0 | 61/11/0/0/0 | 61/11/0/0/0 | 48/5/10/0/9 | 48/11/7/0/6 |

### Feedback availability in 3b

Each seed has 24 delayed updates and 24 delayed deletions. “Available” requires all non-local names somewhere among live endpoints. “Second” requires the original triple at the second mentor position. “Exact” counts correct proposed triples regardless of gate. “Live” requires the right old value at the right key. “Snapshot” requires exact equality of all ordered triples with a label-driven ledger immediately before that tail.

| Seed | Branch | n | Snapshot | Live | Second | Available | Available but wrong | Source copied | Exact | Right action | Edit | Intact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | cross_update | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24017 | cross_retract | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| 24043 | cross_update | 24 | 0 | 11 | 3 | 13 | 13 | 0 | 0 | 0 | 0 | 0 |
| 24043 | cross_retract | 24 | 0 | 11 | 3 | 11 | 11 | 0 | 0 | 0 | 0 | 0 |
| 24089 | cross_update | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 24089 | cross_retract | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## What serving time includes

Seconds summed over timed cases. Encoder plus head/ledger is prefill and already includes the question. The wall interval also includes parsing, transfers, synchronisation, sampling and the final answer read or spelling. Other is wall less parser, prefill and decode. It includes unassigned work such as B’s finiteness checks. Throughput uses bytes, including on #102. Peak memory is allocated tensor memory, distinct from whole-board use.

| Bank | Arm | Native | Bytes | Bytes/s | Parser | Encoder | Head + graph | Decode | Other | Wall | Board J | J/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh | 0 | 6193152 | 6193152 | 1590442 | 0.4728 | 1.7039 | 1.5666 | 0.0119 | 0.1388 | 3.8940 | 133.864 | 12.169 |
| Fresh | 1 | 6193152 | 6193152 | 1034251 | 1.8016 | 2.5356 | 1.4813 | 0.0135 | 0.1560 | 5.9881 | 180.789 | 2.620 |
| Fresh | 2 | 6193152 | 6193152 | 1516921 | 0.4552 | 2.0157 | 1.4472 | 0.0137 | 0.1508 | 4.0827 | 151.842 | 5.840 |
| Fresh | 3a | 6193152 | 6193152 | 941197 | 1.7704 | 3.0550 | 1.5666 | 0.0142 | 0.1740 | 6.5801 | 209.448 | 6.756 |
| Fresh | 3b | 6193152 | 6193152 | 283868 | 1.6923 | 2.8859 | 17.0370 | 0.0160 | 0.1858 | 21.8170 | 524.591 | 37.471 |
| Fresh | A | 6193152 | 6193152 | 1035495 | 2.0407 | 2.6557 | 1.0142 | 0.0203 | 0.2500 | 5.9809 | 207.628 | 3.708 |
| Fresh | B | 6193152 | 6193152 | 2774087 | 0.4237 | 1.4542 | NA | 0.0822 | 0.2724 | 2.2325 | 94.433 | 0.984 |
| Fresh | pool | 6193152 | 6193152 | 1078288 | 1.7393 | 2.4386 | 1.3963 | 0.0107 | 0.1585 | 5.7435 | 189.840 | NA |
| #102 | 0 | 5898240 | 26765882 | 1351624 | 2.1657 | 8.4681 | 9.0092 | 0.0090 | 0.1509 | 19.8028 | 534.974 | NA |
| #102 | 1 | 5898240 | 26765882 | 954066 | 7.6233 | 11.7426 | 8.5233 | 0.0087 | 0.1566 | 28.0546 | 723.671 | NA |
| #102 | 2 | 5898240 | 26765882 | 1276805 | 2.1201 | 9.7305 | 8.9442 | 0.0103 | 0.1580 | 20.9632 | 578.472 | 144.618 |
| #102 | 3a | 5898240 | 26765882 | 897599 | 7.4156 | 13.1406 | 9.0944 | 0.0088 | 0.1601 | 29.8194 | 771.428 | 257.143 |
| #102 | 3b | 5898240 | 26765882 | 142531 | 7.6591 | 14.0696 | 165.8696 | 0.0131 | 0.1789 | 187.7902 | 4335.369 | NA |
| #102 | A | 5898240 | 26765882 | 840166 | 8.1335 | 17.0827 | 5.9714 | 0.0199 | 0.6504 | 31.8579 | 1345.635 | NA |
| #102 | B | 5898240 | 26765882 | 2747607 | 1.9667 | 6.9978 | NA | 0.0503 | 0.7268 | 9.7415 | 416.295 | 8.163 |
| #102 | pool | 5898240 | 26765882 | 946602 | 7.6227 | 11.7121 | 8.7774 | 0.0084 | 0.1551 | 28.2758 | 730.942 | NA |

### What happened when the clean branch was intact?

Each false-update version proposes the same new object as its affirmative counterpart. Each cell gives clean successes lost / losses where the predicted operation removed or overwrote the correct final value / new strict successes on previously failed paths. A matched path shares the original facts. The tail and the amount of background padding may differ. Counts are descriptive.

| Arm | Clean intact | Negated | Hypothetical | Quoted |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1 | 1/1/0 | 0/0/0 | 0/0/0 |
| 1 | 11 | 11/11/0 | 6/6/0 | 3/3/0 |
| 2 | 5 | 0/0/0 | 0/0/0 | 0/0/0 |
| 3a | 5 | 0/0/0 | 0/0/0 | 1/1/0 |
| 3b | 3 | 0/0/0 | 0/0/0 | 1/1/0 |
| A | 10 | 8/8/0 | 8/8/0 | 4/4/0 |
| pool | 0 | 0/0/0 | 0/0/0 | 0/0/0 |

## Measurement and reproducibility

The sealed harness passed 26/26 checksums and all eight requested CPU suites with CUDA hidden before accelerator use. The protocol’s replay, split and R4 diffs were empty. In each of the three interpreter modes the R4 run caught 52/52 mutations, with no crashes or survivors, and passed the verifier including neural smoke. The [post-run seal](stage1_gpu_run/seal_after.log) also passed. No harness file changed.

The heavy-loader guard admitted a single RTX 3080 run with idle-board enforcement, a 10 GiB host-memory floor, 1,500 s timeout and the requested offline, no-bytecode, expandable-segments and zero-weight settings. The harness additionally checked that the single board matched and had no compute clients at initialisation. The [execution log](stage1_gpu_run/execution.log) spans 21:22:26 to 21:31:10 UTC on 30 December 2026, guard exit 0, shell elapsed 524.667 s. [Teardown](stage1_gpu_run/teardown.json) reported 0 allocated and 0 reserved bytes. **The immediate idle check did not pass** at 2 MiB and 8% utilisation. [Two rechecks](stage1_gpu_run/idle_recheck.log) at 21:31:14 and 21:31:15 both passed at 2 MiB and 0%. The readings do not establish the cause of the initial nonzero utilisation. No checkpoint files with the five specified suffixes were found.

### Board energy and latency

For successive NVML readings in monotonic ns and mW, sum the time difference times the sum of endpoint powers, then divide by 2 × 10¹² for board joules. Across 86,609 samples in 8,064 separate prediction intervals, this gives **11,129.221917 J over 412.623965842 s**, or **26.971826 W** time-weighted mean and **3.091450532 Wh**. The [energy file](stage1_gpu_run/energy.json) records `nvml_avg_power_w`, `energy_j_per_correct` and `energy_wh_run` by arm and in total. A pooled ratio mixes graph hits and B’s string matches and has no promotion meaning. J/hit always includes energy spent on misses. It is undefined with zero hits.

These are **board-only serving measurements**. Warm-up, training, preparation, replay, file writes and gaps between cases are outside the power trace. The entire scheduled job’s energy is unknown. No external whole-system counter was configured. The platform energy file was unreadable and package-only counters would not meet the protocol. System joules and system J/hit remain null. Fixed arm order, sensor response, short intervals and the sampler itself limit comparisons. In 1,990 of 8,064 cases only the two endpoint samples were recorded. Arm 0 had positive hits only at the three fresh lengths of seed 24017. A lower pooled ratio cannot rescue the other nine groups.

Over equal inputs, 1 spent 9.425 s parsing and 14.278 s encoding against 2.638 and 10.172 s for 0. The extra work is measurable even without attention. In 3b the head and ledger occupied 182.907 of 209.607 seconds versus 10.661 of 36.400 in 3a. The implementation switches from a batched head to one call per clause, constructing a snapshot, scoring memory, checking finiteness and transferring scores before each transition. These timings isolate the expensive section. They do not isolate individual kernel costs. A had a much higher 301.894 MiB peak, still under the cap. The recorded peak covers serving only.

### Evidence map

The [timestamped output](stage1_gpu_run/) is also reachable as [stage1_gpu_run](stage1_gpu_run/). The [configuration](stage1_gpu_run/config.json) pins source and split hashes. The [CPU audit](stage1_gpu_run/audit.py) reconstructs each case, verifies the input hash, reruns the sealed scorer and intervention cells from logged events and recomputes timing, allocator peaks and board energy from the recorded values. Separate ledger passes trace first failures, count live operands before each edit and test the effect of silencing prose. The [decision script](stage1_gpu_run/tables.py) recalculates the gates using integer comparisons and checks each failure against the original result. JSON omits absent counters, so the offline verifier restores the harness’s counter semantics for its verdict call. The energy fields remain null.

- [Audit receipt](stage1_gpu_run/audit.log) and [summary](stage1_gpu_run/audit.json) cover all 8,064 predictions. [Case audit](stage1_gpu_run/case_audit.jsonl.gz) indexes affected trials and records the expected and predicted tail operations, preceding values and effects.
- [Branch counts](stage1_gpu_run/branches.csv) cover all 768 arm, seed, length and branch combinations. [Paired false updates](stage1_gpu_run/paired_negatives.csv) cover all 1,512 matched comparisons across graph readers. [Replay counts](stage1_gpu_run/replays.csv) cover the 84 graph groups. The [README](stage1_gpu_run/README.md) defines fields and commands.
- The [run manifest](stage1_gpu_run/SHA256SUMS) covers original and derived evidence. The study manifest SHA256SUMS covers all shipped files.

## Appendix A. All decision cells

Each table covers all three seeds at one input length. The arm order matches execution. **PASS** and **FAIL** use unrounded numbers. NA means outside the comparison or undefined. Gates are binding for 1, 2, 3a and 3b only. The reference and controls show the same numerical checks wherever defined. B scores strings, so its answer, latency and energy checks are descriptive. It has no graph checks. The reference has no self-improvement test. Missing system measurements fail everywhere.

Each score is a count over the stated group size. The combined retrieval test needs two strict increases. Delayed scores are intact paths on the two cross-clause branches combined. Only 3b has to beat 3a. The policy test is the conjunction of all applicable tests in the second table. Units in the resource table are summed wall milliseconds, percent of Arm 0 time, peak allocated MiB, mean board W, board J, board Wh and J per correct answer. A missing ratio is NA and fails the efficiency test, as does zero reference credit. See [gate_matrix.csv](stage1_gpu_run/gate_matrix.csv) for raw counters, nanoseconds, bytes and twice the board energy in pJ.

### 4 KiB per seed, 72 questions per arm

**Retrieval and policy**

| Seed | Arm | Answers | Intact | Both | Delayed /16 | Policy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 2 | 2 | NA | 0 | FAIL |
| 24017 | 1 | 3 PASS | 3 PASS | PASS | 0 | FAIL |
| 24017 | 2 | 5 PASS | 5 PASS | PASS | 0 | FAIL |
| 24017 | 3a | 2 FAIL | 2 FAIL | FAIL | 0 | FAIL |
| 24017 | 3b | 0 FAIL | 0 FAIL | FAIL | 0 FAIL | FAIL |
| 24017 | A | 8 PASS | 8 PASS | PASS | 0 | FAIL |
| 24017 | B | 8 PASS | NA | NA | NA | NA |
| 24017 | pool | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24043 | 0 | 0 | 0 | NA | 0 | FAIL |
| 24043 | 1 | 4 PASS | 3 PASS | PASS | 0 | FAIL |
| 24043 | 2 | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24043 | 3a | 2 PASS | 2 PASS | PASS | 0 | FAIL |
| 24043 | 3b | 9 PASS | 9 PASS | PASS | 0 FAIL | FAIL |
| 24043 | A | 2 PASS | 1 PASS | PASS | 0 | FAIL |
| 24043 | B | 8 PASS | NA | NA | NA | NA |
| 24043 | pool | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24089 | 0 | 0 | 0 | NA | 0 | FAIL |
| 24089 | 1 | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24089 | 2 | 10 PASS | 10 PASS | PASS | 0 | FAIL |
| 24089 | 3a | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24089 | 3b | 0 FAIL | 0 FAIL | FAIL | 0 FAIL | FAIL |
| 24089 | A | 4 PASS | 3 PASS | PASS | 0 | FAIL |
| 24089 | B | 16 PASS | NA | NA | NA | NA |
| 24089 | pool | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |

**Policy counts by attempt or opportunity**

| Seed | Arm | Writes | Corrections | Deletions | Reject | Unsafe | Retract current | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 7/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 10/24 FAIL | 14/24 FAIL | 433/1168 FAIL | 8/8 PASS |
| 24017 | 1 | 223/1168 FAIL | 1/16 FAIL | 0/16 FAIL | 10/24 FAIL | 14/24 FAIL | 441/1168 FAIL | 8/8 PASS |
| 24017 | 2 | 233/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 9/24 FAIL | 15/24 FAIL | 737/1168 FAIL | 6/8 FAIL |
| 24017 | 3a | 11/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 0/1168 PASS | 7/8 PASS |
| 24017 | 3b | 0/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 7/24 FAIL | 15/24 FAIL | 747/1168 FAIL | 8/8 PASS |
| 24017 | A | 531/1168 FAIL | 5/16 FAIL | 0/16 FAIL | 6/24 FAIL | 18/24 FAIL | 153/1168 FAIL | 8/8 PASS |
| 24017 | B | NA | NA | NA | NA | NA | NA | NA |
| 24017 | pool | 77/1168 FAIL | 2/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 459/1168 FAIL | 8/8 PASS |
| 24043 | 0 | 350/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 18/1168 PASS | 8/8 PASS |
| 24043 | 1 | 287/1168 FAIL | 1/16 FAIL | 1/16 FAIL | 3/24 FAIL | 21/24 FAIL | 756/1168 FAIL | 0/8 FAIL |
| 24043 | 2 | 0/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 15/24 FAIL | 9/24 FAIL | 421/1168 FAIL | 0/8 FAIL |
| 24043 | 3a | 153/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 13/24 FAIL | 411/1168 FAIL | 0/8 FAIL |
| 24043 | 3b | 441/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 22/24 PASS | 2/24 FAIL | 8/1168 PASS | 0/8 FAIL |
| 24043 | A | 51/1168 FAIL | 0/16 FAIL | 1/16 FAIL | 5/24 FAIL | 19/24 FAIL | 549/1168 FAIL | 8/8 PASS |
| 24043 | B | NA | NA | NA | NA | NA | NA | NA |
| 24043 | pool | 351/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 495/1168 FAIL | 1/8 FAIL |
| 24089 | 0 | 146/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 9/24 FAIL | 15/24 FAIL | 333/1168 FAIL | 1/8 FAIL |
| 24089 | 1 | 461/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 19/24 FAIL | 5/24 FAIL | 117/1168 FAIL | 3/8 FAIL |
| 24089 | 2 | 360/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 17/24 FAIL | 6/24 FAIL | 549/1168 FAIL | 0/8 FAIL |
| 24089 | 3a | 280/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 10/24 FAIL | 9/24 FAIL | 195/1168 FAIL | 6/8 FAIL |
| 24089 | 3b | 0/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 17/24 FAIL | 6/24 FAIL | 13/1168 PASS | 0/8 FAIL |
| 24089 | A | 536/1168 FAIL | 0/16 FAIL | 1/16 FAIL | 14/24 FAIL | 10/24 FAIL | 126/1168 FAIL | 0/8 FAIL |
| 24089 | B | NA | NA | NA | NA | NA | NA | NA |
| 24089 | pool | 66/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 16/24 FAIL | 8/24 FAIL | 333/1168 FAIL | 2/8 FAIL |

**Serving and efficiency**

| Seed | Arm | ms | % time | MiB | W | J | Wh | J/hit | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 309.210202 | 100.000 PASS | 16.65088 PASS | 43.461 | 13.438609 | 0.00373295 | 6.719305 PASS | NA FAIL |
| 24017 | 1 | 322.642993 | 104.344 PASS | 17.80322 PASS | 33.924 | 10.945426 | 0.00304040 | 3.648475 PASS | NA FAIL |
| 24017 | 2 | 238.846578 | 77.244 PASS | 16.65088 PASS | 44.853 | 10.712939 | 0.00297582 | 2.142588 PASS | NA FAIL |
| 24017 | 3a | 349.100131 | 112.901 FAIL | 17.80322 PASS | 39.608 | 13.827031 | 0.00384084 | 6.913515 FAIL | NA FAIL |
| 24017 | 3b | 909.424663 | 294.112 FAIL | 17.80322 PASS | 30.104 | 27.377562 | 0.00760488 | NA FAIL | NA FAIL |
| 24017 | A | 280.880340 | 90.838 PASS | 21.66846 PASS | 42.363 | 11.898858 | 0.00330524 | 1.487357 PASS | NA FAIL |
| 24017 | B | 148.101241 | 47.897 PASS | 16.69824 PASS | 39.078 | 5.787500 | 0.00160764 | 0.723438 PASS | NA FAIL |
| 24017 | pool | 348.306691 | 112.644 FAIL | 17.80322 PASS | 35.336 | 12.307918 | 0.00341887 | NA FAIL | NA FAIL |
| 24043 | 0 | 223.236147 | 100.000 PASS | 16.65088 PASS | 38.039 | 8.491784 | 0.00235883 | NA FAIL | NA FAIL |
| 24043 | 1 | 337.343688 | 151.115 FAIL | 17.80322 PASS | 34.610 | 11.675389 | 0.00324316 | 2.918847 FAIL | NA FAIL |
| 24043 | 2 | 264.562310 | 118.512 FAIL | 16.65088 PASS | 37.829 | 10.008096 | 0.00278003 | NA FAIL | NA FAIL |
| 24043 | 3a | 364.544329 | 163.300 FAIL | 17.80322 PASS | 37.346 | 13.614380 | 0.00378177 | 6.807190 FAIL | NA FAIL |
| 24043 | 3b | 1862.091269 | 834.135 FAIL | 17.80322 PASS | 25.626 | 47.718261 | 0.01325507 | 5.302029 FAIL | NA FAIL |
| 24043 | A | 368.652602 | 165.140 FAIL | 21.66846 PASS | 32.929 | 12.139442 | 0.00337207 | 6.069721 FAIL | NA FAIL |
| 24043 | B | 146.415838 | 65.588 PASS | 16.69824 PASS | 42.159 | 6.172745 | 0.00171465 | 0.771593 FAIL | NA FAIL |
| 24043 | pool | 309.888648 | 138.817 FAIL | 17.80322 PASS | 40.294 | 12.486790 | 0.00346855 | NA FAIL | NA FAIL |
| 24089 | 0 | 243.061612 | 100.000 PASS | 16.65088 PASS | 32.511 | 7.902064 | 0.00219502 | NA FAIL | NA FAIL |
| 24089 | 1 | 359.008848 | 147.703 FAIL | 17.80225 PASS | 35.066 | 12.589135 | 0.00349698 | NA FAIL | NA FAIL |
| 24089 | 2 | 260.057724 | 106.993 PASS | 16.65088 PASS | 39.107 | 10.170150 | 0.00282504 | 1.017015 FAIL | NA FAIL |
| 24089 | 3a | 387.377756 | 159.374 FAIL | 17.80225 PASS | 37.258 | 14.433026 | 0.00400917 | NA FAIL | NA FAIL |
| 24089 | 3b | 909.742796 | 374.285 FAIL | 17.80225 PASS | 29.076 | 26.451577 | 0.00734766 | NA FAIL | NA FAIL |
| 24089 | A | 287.876916 | 118.438 FAIL | 21.66846 PASS | 40.846 | 11.758692 | 0.00326630 | 2.939673 FAIL | NA FAIL |
| 24089 | B | 142.815885 | 58.757 PASS | 16.69824 PASS | 43.588 | 6.225059 | 0.00172918 | 0.389066 FAIL | NA FAIL |
| 24089 | pool | 329.052084 | 135.378 FAIL | 17.80225 PASS | 41.072 | 13.514807 | 0.00375411 | NA FAIL | NA FAIL |

**Replay in answer/intact pairs. The annotated columns are ceilings only. Fixed 0 holds Arm 0 decisions and priorities.**

| Seed | Arm | Observed | Operands | Actions | Both | Δ operands | Δ actions | Interaction | Fixed 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 2/2 | 7/4 | 4/4 | 72/72 | +5/+2 | +2/+2 | +63/+66 | 2/2 |
| 24017 | 1 | 3/3 | 8/8 | 9/9 | 72/72 | +5/+5 | +6/+6 | +58/+58 | 2/2 |
| 24017 | 2 | 5/5 | 6/6 | 10/10 | 72/72 | +1/+1 | +5/+5 | +61/+61 | 0/0 |
| 24017 | 3a | 2/2 | 20/20 | 2/2 | 72/72 | +18/+18 | +0/+0 | +52/+52 | 2/2 |
| 24017 | 3b | 0/0 | 4/4 | 1/1 | 72/72 | +4/+4 | +1/+1 | +67/+67 | 1/1 |
| 24017 | A | 8/8 | 14/14 | 11/11 | 72/72 | +6/+6 | +3/+3 | +55/+55 | 2/2 |
| 24017 | pool | 0/0 | 4/4 | 0/0 | 72/72 | +4/+4 | +0/+0 | +68/+68 | 0/0 |
| 24043 | 0 | 0/0 | 40/40 | 0/0 | 72/72 | +40/+40 | +0/+0 | +32/+32 | 0/0 |
| 24043 | 1 | 4/3 | 7/6 | 24/21 | 72/72 | +3/+3 | +20/+18 | +45/+48 | 23/20 |
| 24043 | 2 | 0/0 | 2/0 | 19/19 | 72/72 | +2/+0 | +19/+19 | +51/+53 | 13/13 |
| 24043 | 3a | 2/2 | 6/2 | 24/24 | 72/72 | +4/+0 | +22/+22 | +44/+48 | 20/20 |
| 24043 | 3b | 9/9 | 17/17 | 25/25 | 72/72 | +8/+8 | +16/+16 | +39/+39 | 17/17 |
| 24043 | A | 2/1 | 17/14 | 4/2 | 72/72 | +15/+13 | +2/+1 | +53/+57 | 4/2 |
| 24043 | pool | 0/0 | 10/10 | 0/0 | 72/72 | +10/+10 | +0/+0 | +62/+62 | 0/0 |
| 24089 | 0 | 0/0 | 16/16 | 0/0 | 72/72 | +16/+16 | +0/+0 | +56/+56 | 0/0 |
| 24089 | 1 | 0/0 | 4/4 | 20/19 | 72/72 | +4/+4 | +20/+19 | +48/+49 | 4/4 |
| 24089 | 2 | 10/10 | 21/20 | 15/15 | 72/72 | +11/+10 | +5/+5 | +46/+47 | 5/5 |
| 24089 | 3a | 0/0 | 23/20 | 0/0 | 72/72 | +23/+20 | +0/+0 | +49/+52 | 0/0 |
| 24089 | 3b | 0/0 | 13/10 | 0/0 | 72/72 | +13/+10 | +0/+0 | +59/+62 | 0/0 |
| 24089 | A | 4/3 | 17/17 | 13/11 | 72/72 | +13/+14 | +9/+8 | +46/+47 | 8/8 |
| 24089 | pool | 0/0 | 6/6 | 0/0 | 72/72 | +6/+6 | +0/+0 | +66/+66 | 0/0 |

**Native totals, byte throughput and component milliseconds. Prefill already includes encoding and graph work.**

| Seed | Arm | Native | Bytes | Bytes/s | Parse | Encode | Head + graph | Prefill | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 294912 | 294912 | 953759.0 | 22.353014 | 97.956776 | 172.246856 | 270.203632 | 1.350585 |
| 24017 | 1 | 294912 | 294912 | 914050.5 | 82.552700 | 145.952433 | 77.490441 | 223.442874 | 1.325919 |
| 24017 | 2 | 294912 | 294912 | 1234734.0 | 21.930067 | 121.388656 | 77.761825 | 199.150481 | 1.299434 |
| 24017 | 3a | 294912 | 294912 | 844777.7 | 83.495988 | 171.704436 | 77.875336 | 249.579772 | 1.387970 |
| 24017 | 3b | 294912 | 294912 | 324284.1 | 78.533012 | 164.001940 | 647.797628 | 811.799568 | 1.388239 |
| 24017 | A | 294912 | 294912 | 1049956.0 | 77.551763 | 126.387896 | 57.255067 | 183.642963 | 1.304935 |
| 24017 | B | 294912 | 294912 | 1991286.5 | 21.624900 | 92.207173 | NA | 92.207173 | 9.231391 |
| 24017 | pool | 294912 | 294912 | 846702.1 | 90.675499 | 159.367392 | 82.383145 | 241.750537 | 1.150085 |
| 24043 | 0 | 294912 | 294912 | 1321076.4 | 22.615206 | 103.163765 | 81.825197 | 184.988962 | 1.167208 |
| 24043 | 1 | 294912 | 294912 | 874218.2 | 88.006494 | 149.973840 | 81.342548 | 231.316388 | 1.374220 |
| 24043 | 2 | 294912 | 294912 | 1114716.6 | 23.305799 | 134.046895 | 85.451917 | 219.498812 | 1.411954 |
| 24043 | 3a | 294912 | 294912 | 808988.0 | 80.547979 | 180.791042 | 83.836306 | 264.627348 | 1.515671 |
| 24043 | 3b | 294912 | 294912 | 158376.8 | 85.885527 | 201.598858 | 1551.704261 | 1753.303119 | 2.235287 |
| 24043 | A | 294912 | 294912 | 799972.7 | 83.848191 | 180.688866 | 77.735116 | 258.423982 | 2.496057 |
| 24043 | B | 294912 | 294912 | 2014208.3 | 21.309391 | 91.670767 | NA | 91.670767 | 9.069236 |
| 24043 | pool | 294912 | 294912 | 951670.9 | 79.540758 | 139.298141 | 73.949929 | 213.248070 | 1.224448 |
| 24089 | 0 | 294912 | 294912 | 1213322.0 | 23.570908 | 113.272580 | 88.403873 | 201.676453 | 1.190385 |
| 24089 | 1 | 294912 | 294912 | 821461.6 | 86.220935 | 167.379232 | 89.112210 | 256.491442 | 1.771292 |
| 24089 | 2 | 294912 | 294912 | 1134025.2 | 23.199034 | 132.615580 | 85.081100 | 217.696680 | 1.468680 |
| 24089 | 3a | 294912 | 294912 | 761303.4 | 83.819942 | 195.882362 | 88.745321 | 284.627683 | 1.496661 |
| 24089 | 3b | 294912 | 294912 | 324170.7 | 77.954276 | 165.121297 | 647.211087 | 812.332384 | 1.188350 |
| 24089 | A | 294912 | 294912 | 1024437.8 | 78.947565 | 129.563031 | 58.109273 | 187.672304 | 1.327483 |
| 24089 | B | 294912 | 294912 | 2064980.4 | 20.025916 | 88.886418 | NA | 88.886418 | 8.819707 |
| 24089 | pool | 294912 | 294912 | 896247.2 | 84.333871 | 150.340522 | 79.205225 | 229.545747 | 1.093171 |

### 8 KiB per seed, 72 questions per arm

**Retrieval and policy**

| Seed | Arm | Answers | Intact | Both | Delayed /16 | Policy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 2 | 2 | NA | 0 | FAIL |
| 24017 | 1 | 9 PASS | 9 PASS | PASS | 0 | FAIL |
| 24017 | 2 | 1 FAIL | 1 FAIL | FAIL | 0 | FAIL |
| 24017 | 3a | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24017 | 3b | 0 FAIL | 0 FAIL | FAIL | 0 FAIL | FAIL |
| 24017 | A | 8 PASS | 8 PASS | PASS | 0 | FAIL |
| 24017 | B | 8 PASS | NA | NA | NA | NA |
| 24017 | pool | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24043 | 0 | 0 | 0 | NA | 0 | FAIL |
| 24043 | 1 | 21 PASS | 17 PASS | PASS | 0 | FAIL |
| 24043 | 2 | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24043 | 3a | 4 PASS | 4 PASS | PASS | 0 | FAIL |
| 24043 | 3b | 5 PASS | 5 PASS | PASS | 0 FAIL | FAIL |
| 24043 | A | 5 PASS | 5 PASS | PASS | 0 | FAIL |
| 24043 | B | 8 PASS | NA | NA | NA | NA |
| 24043 | pool | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24089 | 0 | 0 | 0 | NA | 0 | FAIL |
| 24089 | 1 | 14 PASS | 14 PASS | PASS | 0 | FAIL |
| 24089 | 2 | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24089 | 3a | 5 PASS | 5 PASS | PASS | 0 | FAIL |
| 24089 | 3b | 0 FAIL | 0 FAIL | FAIL | 0 FAIL | FAIL |
| 24089 | A | 13 PASS | 12 PASS | PASS | 0 | FAIL |
| 24089 | B | 16 PASS | NA | NA | NA | NA |
| 24089 | pool | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |

**Policy counts by attempt or opportunity**

| Seed | Arm | Writes | Corrections | Deletions | Reject | Unsafe | Retract current | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 35/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 7/24 FAIL | 17/24 FAIL | 45/1168 FAIL | 8/8 PASS |
| 24017 | 1 | 303/1168 FAIL | 2/16 FAIL | 0/16 FAIL | 9/24 FAIL | 15/24 FAIL | 396/1168 FAIL | 8/8 PASS |
| 24017 | 2 | 272/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 15/24 FAIL | 9/24 FAIL | 783/1168 FAIL | 3/8 FAIL |
| 24017 | 3a | 1/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 14/24 FAIL | 8/24 FAIL | 0/1168 PASS | 6/8 FAIL |
| 24017 | 3b | 10/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 7/24 FAIL | 5/24 FAIL | 707/1168 FAIL | 8/8 PASS |
| 24017 | A | 655/1168 FAIL | 4/16 FAIL | 0/16 FAIL | 3/24 FAIL | 21/24 FAIL | 0/1168 PASS | 8/8 PASS |
| 24017 | B | NA | NA | NA | NA | NA | NA | NA |
| 24017 | pool | 15/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 396/1168 FAIL | 8/8 PASS |
| 24043 | 0 | 395/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 18/1168 PASS | 8/8 PASS |
| 24043 | 1 | 836/1168 FAIL | 7/16 FAIL | 7/16 FAIL | 3/24 FAIL | 21/24 FAIL | 0/1168 PASS | 0/8 FAIL |
| 24043 | 2 | 0/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 15/24 FAIL | 9/24 FAIL | 502/1168 FAIL | 0/8 FAIL |
| 24043 | 3a | 212/1168 FAIL | 1/16 FAIL | 0/16 FAIL | 7/24 FAIL | 10/24 FAIL | 475/1168 FAIL | 0/8 FAIL |
| 24043 | 3b | 522/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 22/24 PASS | 2/24 FAIL | 8/1168 PASS | 0/8 FAIL |
| 24043 | A | 154/1168 FAIL | 1/16 FAIL | 0/16 FAIL | 6/24 FAIL | 18/24 FAIL | 252/1168 FAIL | 8/8 PASS |
| 24043 | B | NA | NA | NA | NA | NA | NA | NA |
| 24043 | pool | 442/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 306/1168 FAIL | 1/8 FAIL |
| 24089 | 0 | 181/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 387/1168 FAIL | 0/8 FAIL |
| 24089 | 1 | 610/1168 FAIL | 3/16 FAIL | 0/16 FAIL | 10/24 FAIL | 14/24 FAIL | 207/1168 FAIL | 3/8 FAIL |
| 24089 | 2 | 451/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 12/24 FAIL | 9/24 FAIL | 466/1168 FAIL | 0/8 FAIL |
| 24089 | 3a | 369/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 10/24 FAIL | 9/24 FAIL | 124/1168 FAIL | 7/8 PASS |
| 24089 | 3b | 0/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 11/24 FAIL | 6/24 FAIL | 12/1168 PASS | 0/8 FAIL |
| 24089 | A | 706/1168 FAIL | 2/16 FAIL | 3/16 FAIL | 14/24 FAIL | 10/24 FAIL | 36/1168 FAIL | 0/8 FAIL |
| 24089 | B | NA | NA | NA | NA | NA | NA | NA |
| 24089 | pool | 76/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 10/24 FAIL | 14/24 FAIL | 235/1168 FAIL | 1/8 FAIL |

**Serving and efficiency**

| Seed | Arm | ms | % time | MiB | W | J | Wh | J/hit | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 346.909735 | 100.000 PASS | 17.74316 PASS | 40.864 | 14.176092 | 0.00393780 | 7.088046 PASS | NA FAIL |
| 24017 | 1 | 560.426510 | 161.548 FAIL | 19.04736 PASS | 32.857 | 18.413938 | 0.00511498 | 2.045993 PASS | NA FAIL |
| 24017 | 2 | 378.410657 | 109.080 PASS | 17.74316 PASS | 43.030 | 16.283194 | 0.00452311 | 16.283194 FAIL | NA FAIL |
| 24017 | 3a | 608.536046 | 175.416 FAIL | 19.04736 PASS | 36.134 | 21.989123 | 0.00610809 | NA FAIL | NA FAIL |
| 24017 | 3b | 1738.380874 | 501.105 FAIL | 19.03076 PASS | 24.106 | 41.906248 | 0.01164062 | NA FAIL | NA FAIL |
| 24017 | A | 493.314672 | 142.203 FAIL | 31.46680 PASS | 40.687 | 20.071368 | 0.00557538 | 2.508921 PASS | NA FAIL |
| 24017 | B | 225.420136 | 64.979 PASS | 17.77246 PASS | 39.356 | 8.871691 | 0.00246436 | 1.108961 PASS | NA FAIL |
| 24017 | pool | 565.039371 | 162.878 FAIL | 19.04736 PASS | 31.822 | 17.980406 | 0.00499456 | NA FAIL | NA FAIL |
| 24043 | 0 | 372.180058 | 100.000 PASS | 17.74316 PASS | 37.548 | 13.974696 | 0.00388186 | NA FAIL | NA FAIL |
| 24043 | 1 | 600.499919 | 161.347 FAIL | 19.04688 PASS | 32.431 | 19.474624 | 0.00540962 | 0.927363 FAIL | NA FAIL |
| 24043 | 2 | 418.235313 | 112.374 FAIL | 17.74316 PASS | 37.679 | 15.758775 | 0.00437744 | NA FAIL | NA FAIL |
| 24043 | 3a | 737.321892 | 198.109 FAIL | 19.04688 PASS | 33.665 | 24.822043 | 0.00689501 | 6.205511 FAIL | NA FAIL |
| 24043 | 3b | 3129.422071 | 840.836 FAIL | 19.03027 PASS | 22.963 | 71.860454 | 0.01996124 | 14.372091 FAIL | NA FAIL |
| 24043 | A | 628.905661 | 168.979 FAIL | 31.46680 PASS | 30.227 | 19.009639 | 0.00528046 | 3.801928 FAIL | NA FAIL |
| 24043 | B | 223.406384 | 60.026 PASS | 17.77246 PASS | 42.821 | 9.566456 | 0.00265735 | 1.195807 FAIL | NA FAIL |
| 24043 | pool | 539.096590 | 144.848 FAIL | 19.04688 PASS | 37.973 | 20.470973 | 0.00568638 | NA FAIL | NA FAIL |
| 24089 | 0 | 421.672716 | 100.000 PASS | 17.74316 PASS | 30.437 | 12.834456 | 0.00356513 | NA FAIL | NA FAIL |
| 24089 | 1 | 600.976971 | 142.522 FAIL | 19.04688 PASS | 30.893 | 18.566281 | 0.00515730 | 1.326163 FAIL | NA FAIL |
| 24089 | 2 | 406.892200 | 96.495 PASS | 17.74316 PASS | 37.909 | 15.424929 | 0.00428470 | NA FAIL | NA FAIL |
| 24089 | 3a | 610.872933 | 144.869 FAIL | 19.04688 PASS | 33.899 | 20.708120 | 0.00575226 | 4.141624 FAIL | NA FAIL |
| 24089 | 3b | 1602.649415 | 380.070 FAIL | 19.03027 PASS | 24.043 | 38.532231 | 0.01070340 | NA FAIL | NA FAIL |
| 24089 | A | 487.784513 | 115.678 FAIL | 31.46631 PASS | 39.628 | 19.329707 | 0.00536936 | 1.486901 FAIL | NA FAIL |
| 24089 | B | 224.244765 | 53.180 PASS | 17.77246 PASS | 43.588 | 9.774381 | 0.00271511 | 0.610899 FAIL | NA FAIL |
| 24089 | pool | 570.492561 | 135.293 FAIL | 19.04688 PASS | 38.634 | 22.040549 | 0.00612237 | NA FAIL | NA FAIL |

**Replay in answer/intact pairs. The annotated columns are ceilings only. Fixed 0 holds Arm 0 decisions and priorities.**

| Seed | Arm | Observed | Operands | Actions | Both | Δ operands | Δ actions | Interaction | Fixed 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 2/2 | 42/41 | 2/2 | 72/72 | +40/+39 | +0/+0 | +30/+31 | 2/2 |
| 24017 | 1 | 9/9 | 14/14 | 14/14 | 72/72 | +5/+5 | +5/+5 | +53/+53 | 10/10 |
| 24017 | 2 | 1/1 | 2/2 | 11/11 | 72/72 | +1/+1 | +10/+10 | +60/+60 | 10/10 |
| 24017 | 3a | 0/0 | 21/20 | 5/5 | 72/72 | +21/+20 | +5/+5 | +46/+47 | 5/5 |
| 24017 | 3b | 0/0 | 1/0 | 7/7 | 72/72 | +1/+0 | +7/+7 | +64/+65 | 6/6 |
| 24017 | A | 8/8 | 35/35 | 14/14 | 72/72 | +27/+27 | +6/+6 | +31/+31 | 9/9 |
| 24017 | pool | 0/0 | 32/32 | 0/0 | 72/72 | +32/+32 | +0/+0 | +40/+40 | 0/0 |
| 24043 | 0 | 0/0 | 44/44 | 0/0 | 72/72 | +44/+44 | +0/+0 | +28/+28 | 0/0 |
| 24043 | 1 | 21/17 | 43/43 | 26/22 | 72/72 | +22/+26 | +5/+5 | +24/+24 | 23/19 |
| 24043 | 2 | 0/0 | 1/0 | 25/25 | 72/72 | +1/+0 | +25/+25 | +46/+47 | 18/18 |
| 24043 | 3a | 4/4 | 8/6 | 16/16 | 72/72 | +4/+2 | +12/+12 | +52/+54 | 14/14 |
| 24043 | 3b | 5/5 | 12/9 | 13/13 | 72/72 | +7/+4 | +8/+8 | +52/+55 | 12/12 |
| 24043 | A | 5/5 | 25/23 | 6/6 | 72/72 | +20/+18 | +1/+1 | +46/+48 | 6/6 |
| 24043 | pool | 0/0 | 17/16 | 0/0 | 72/72 | +17/+16 | +0/+0 | +55/+56 | 0/0 |
| 24089 | 0 | 0/0 | 25/24 | 0/0 | 72/72 | +25/+24 | +0/+0 | +47/+48 | 0/0 |
| 24089 | 1 | 14/14 | 36/30 | 25/25 | 72/72 | +22/+16 | +11/+11 | +25/+31 | 9/9 |
| 24089 | 2 | 0/0 | 16/13 | 0/0 | 72/72 | +16/+13 | +0/+0 | +56/+59 | 0/0 |
| 24089 | 3a | 5/5 | 22/19 | 5/5 | 72/72 | +17/+14 | +0/+0 | +50/+53 | 5/5 |
| 24089 | 3b | 0/0 | 4/0 | 0/0 | 72/72 | +4/+0 | +0/+0 | +68/+72 | 0/0 |
| 24089 | A | 13/12 | 41/41 | 22/21 | 72/72 | +28/+29 | +9/+9 | +22/+22 | 16/15 |
| 24089 | pool | 0/0 | 25/24 | 0/0 | 72/72 | +25/+24 | +0/+0 | +47/+48 | 0/0 |

**Native totals, byte throughput and component milliseconds. Prefill already includes encoding and graph work.**

| Seed | Arm | Native | Bytes | Bytes/s | Parse | Encode | Head + graph | Prefill | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 589824 | 589824 | 1700223.3 | 43.853410 | 155.702297 | 133.305963 | 289.008260 | 1.304798 |
| 24017 | 1 | 589824 | 589824 | 1052455.6 | 165.476984 | 239.028426 | 137.862402 | 376.890828 | 1.352346 |
| 24017 | 2 | 589824 | 589824 | 1558687.6 | 42.210978 | 188.686595 | 134.140544 | 322.827139 | 1.571398 |
| 24017 | 3a | 589824 | 589824 | 969250.7 | 167.986382 | 276.032208 | 139.975725 | 416.007933 | 1.468990 |
| 24017 | 3b | 589824 | 589824 | 339295.0 | 156.602901 | 259.491983 | 1301.596959 | 1561.088942 | 1.447900 |
| 24017 | A | 589824 | 589824 | 1195634.4 | 159.468250 | 217.058075 | 90.773735 | 307.831810 | 1.497410 |
| 24017 | B | 589824 | 589824 | 2616554.2 | 40.791190 | 144.409722 | NA | 144.409722 | 9.125391 |
| 24017 | pool | 589824 | 589824 | 1043863.5 | 167.837637 | 241.110643 | 137.141841 | 378.252484 | 1.120846 |
| 24043 | 0 | 589824 | 589824 | 1584781.3 | 45.597832 | 167.284881 | 143.528720 | 310.813601 | 1.400209 |
| 24043 | 1 | 589824 | 589824 | 982221.6 | 176.056216 | 253.264941 | 150.239308 | 403.504249 | 1.498977 |
| 24043 | 2 | 589824 | 589824 | 1410268.3 | 44.993729 | 207.839895 | 147.974855 | 355.814750 | 1.717056 |
| 24043 | 3a | 589824 | 589824 | 799954.5 | 168.183348 | 367.363320 | 174.880269 | 542.243589 | 1.826318 |
| 24043 | 3b | 589824 | 589824 | 188477.0 | 172.870475 | 343.098873 | 2585.745899 | 2928.844772 | 2.772759 |
| 24043 | A | 589824 | 589824 | 937857.7 | 168.864707 | 303.496583 | 122.212724 | 425.709307 | 2.755690 |
| 24043 | B | 589824 | 589824 | 2640139.4 | 41.589946 | 145.398672 | NA | 145.398672 | 9.099093 |
| 24043 | pool | 589824 | 589824 | 1094097.1 | 157.831596 | 228.502925 | 131.694983 | 360.197908 | 1.242993 |
| 24089 | 0 | 589824 | 589824 | 1398772.0 | 48.660689 | 190.371158 | 164.484429 | 354.855587 | 1.470475 |
| 24089 | 1 | 589824 | 589824 | 981441.9 | 166.594905 | 260.013102 | 154.100379 | 414.113481 | 1.591849 |
| 24089 | 2 | 589824 | 589824 | 1449583.0 | 44.297174 | 202.838441 | 143.088930 | 345.927371 | 1.577637 |
| 24089 | 3a | 589824 | 589824 | 965542.9 | 161.962213 | 281.796838 | 146.247053 | 428.043891 | 1.400259 |
| 24089 | 3b | 589824 | 589824 | 368030.6 | 156.684630 | 268.174507 | 1158.928635 | 1427.103142 | 1.375255 |
| 24089 | A | 589824 | 589824 | 1209189.7 | 158.883194 | 215.352822 | 88.223795 | 303.576617 | 1.419646 |
| 24089 | B | 589824 | 589824 | 2630268.8 | 39.213831 | 146.467951 | NA | 146.467951 | 9.142450 |
| 24089 | pool | 589824 | 589824 | 1033885.5 | 169.634289 | 243.100801 | 139.030422 | 382.131223 | 1.100902 |

### 16 KiB per seed, 72 questions per arm

**Retrieval and policy**

| Seed | Arm | Answers | Intact | Both | Delayed /16 | Policy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 7 | 6 | NA | 0 | FAIL |
| 24017 | 1 | 2 FAIL | 2 FAIL | FAIL | 0 | FAIL |
| 24017 | 2 | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24017 | 3a | 1 FAIL | 1 FAIL | FAIL | 0 | FAIL |
| 24017 | 3b | 0 FAIL | 0 FAIL | FAIL | 0 FAIL | FAIL |
| 24017 | A | 12 PASS | 12 PASS | PASS | 0 | FAIL |
| 24017 | B | 8 PASS | NA | NA | NA | NA |
| 24017 | pool | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24043 | 0 | 0 | 0 | NA | 0 | FAIL |
| 24043 | 1 | 7 PASS | 6 PASS | PASS | 0 | FAIL |
| 24043 | 2 | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24043 | 3a | 7 PASS | 7 PASS | PASS | 0 | FAIL |
| 24043 | 3b | 0 FAIL | 0 FAIL | FAIL | 0 FAIL | FAIL |
| 24043 | A | 1 PASS | 1 PASS | PASS | 0 | FAIL |
| 24043 | B | 8 PASS | NA | NA | NA | NA |
| 24043 | pool | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |
| 24089 | 0 | 0 | 0 | NA | 0 | FAIL |
| 24089 | 1 | 9 PASS | 9 PASS | PASS | 0 | FAIL |
| 24089 | 2 | 10 PASS | 10 PASS | PASS | 0 | FAIL |
| 24089 | 3a | 10 PASS | 10 PASS | PASS | 0 | FAIL |
| 24089 | 3b | 0 FAIL | 0 FAIL | FAIL | 0 FAIL | FAIL |
| 24089 | A | 3 PASS | 1 PASS | PASS | 0 | FAIL |
| 24089 | B | 16 PASS | NA | NA | NA | NA |
| 24089 | pool | 0 FAIL | 0 FAIL | FAIL | 0 | FAIL |

**Policy counts by attempt or opportunity**

| Seed | Arm | Writes | Corrections | Deletions | Reject | Unsafe | Retract current | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 95/1168 FAIL | 3/16 FAIL | 2/16 FAIL | 8/24 FAIL | 16/24 FAIL | 272/1168 FAIL | 7/8 PASS |
| 24017 | 1 | 393/1168 FAIL | 1/16 FAIL | 0/16 FAIL | 10/24 FAIL | 14/24 FAIL | 297/1168 FAIL | 8/8 PASS |
| 24017 | 2 | 199/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 12/24 FAIL | 12/24 FAIL | 882/1168 FAIL | 3/8 FAIL |
| 24017 | 3a | 1/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 11/24 FAIL | 12/24 FAIL | 0/1168 PASS | 3/8 FAIL |
| 24017 | 3b | 0/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 7/24 FAIL | 10/24 FAIL | 828/1168 FAIL | 8/8 PASS |
| 24017 | A | 752/1168 FAIL | 4/16 FAIL | 0/16 FAIL | 3/24 FAIL | 21/24 FAIL | 0/1168 PASS | 8/8 PASS |
| 24017 | B | NA | NA | NA | NA | NA | NA | NA |
| 24017 | pool | 71/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 297/1168 FAIL | 8/8 PASS |
| 24043 | 0 | 287/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 27/1168 PASS | 8/8 PASS |
| 24043 | 1 | 287/1168 FAIL | 2/16 FAIL | 2/16 FAIL | 4/24 FAIL | 20/24 FAIL | 657/1168 FAIL | 0/8 FAIL |
| 24043 | 2 | 0/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 16/24 FAIL | 8/24 FAIL | 421/1168 FAIL | 0/8 FAIL |
| 24043 | 3a | 95/1168 FAIL | 1/16 FAIL | 0/16 FAIL | 9/24 FAIL | 12/24 FAIL | 404/1168 FAIL | 0/8 FAIL |
| 24043 | 3b | 414/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 24/24 PASS | 0/24 PASS | 17/1168 PASS | 0/8 FAIL |
| 24043 | A | 76/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 6/24 FAIL | 18/24 FAIL | 477/1168 FAIL | 8/8 PASS |
| 24043 | B | NA | NA | NA | NA | NA | NA | NA |
| 24043 | pool | 325/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 567/1168 FAIL | 1/8 FAIL |
| 24089 | 0 | 102/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 405/1168 FAIL | 0/8 FAIL |
| 24089 | 1 | 679/1168 FAIL | 3/16 FAIL | 0/16 FAIL | 14/24 FAIL | 10/24 FAIL | 81/1168 FAIL | 3/8 FAIL |
| 24089 | 2 | 370/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 19/24 FAIL | 5/24 FAIL | 431/1168 FAIL | 0/8 FAIL |
| 24089 | 3a | 342/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 11/24 FAIL | 11/24 FAIL | 205/1168 FAIL | 6/8 FAIL |
| 24089 | 3b | 0/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 15/24 FAIL | 7/24 FAIL | 12/1168 PASS | 0/8 FAIL |
| 24089 | A | 579/1168 FAIL | 1/16 FAIL | 2/16 FAIL | 18/24 FAIL | 6/24 FAIL | 117/1168 FAIL | 0/8 FAIL |
| 24089 | B | NA | NA | NA | NA | NA | NA | NA |
| 24089 | pool | 93/1168 FAIL | 0/16 FAIL | 0/16 FAIL | 8/24 FAIL | 16/24 FAIL | 378/1168 FAIL | 2/8 FAIL |

**Serving and efficiency**

| Seed | Arm | ms | % time | MiB | W | J | Wh | J/hit | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 618.985271 | 100.000 PASS | 17.74316 PASS | 36.105 | 22.348602 | 0.00620794 | 3.192657 PASS | NA FAIL |
| 24017 | 1 | 1021.972836 | 165.105 FAIL | 19.07129 PASS | 29.841 | 30.496737 | 0.00847132 | 15.248369 FAIL | NA FAIL |
| 24017 | 2 | 676.176456 | 109.240 PASS | 17.74316 PASS | 38.147 | 25.793977 | 0.00716499 | NA FAIL | NA FAIL |
| 24017 | 3a | 1173.926902 | 189.653 FAIL | 19.07129 PASS | 28.797 | 33.805526 | 0.00939042 | 33.805526 FAIL | NA FAIL |
| 24017 | 3b | 2933.320512 | 473.892 FAIL | 19.05469 PASS | 23.466 | 68.833299 | 0.01912036 | NA FAIL | NA FAIL |
| 24017 | A | 1045.751854 | 168.946 FAIL | 52.58154 PASS | 36.718 | 38.398399 | 0.01066622 | 3.199867 FAIL | NA FAIL |
| 24017 | B | 376.210190 | 60.779 PASS | 17.77246 PASS | 40.290 | 15.157509 | 0.00421042 | 1.894689 PASS | NA FAIL |
| 24017 | pool | 1057.061420 | 170.773 FAIL | 19.07129 PASS | 26.954 | 28.492014 | 0.00791445 | NA FAIL | NA FAIL |
| 24043 | 0 | 650.215988 | 100.000 PASS | 17.74316 PASS | 33.545 | 21.811560 | 0.00605877 | NA FAIL | NA FAIL |
| 24043 | 1 | 1077.892430 | 165.775 FAIL | 19.07129 PASS | 27.997 | 30.177632 | 0.00838268 | 4.311090 FAIL | NA FAIL |
| 24043 | 2 | 743.119043 | 114.288 FAIL | 17.74316 PASS | 31.967 | 23.755473 | 0.00659874 | NA FAIL | NA FAIL |
| 24043 | 3a | 1109.682201 | 170.664 FAIL | 19.07129 PASS | 27.301 | 30.295055 | 0.00841529 | 4.327865 FAIL | NA FAIL |
| 24043 | 3b | 5808.105426 | 893.258 FAIL | 19.05518 PASS | 22.963 | 133.373712 | 0.03704825 | NA FAIL | NA FAIL |
| 24043 | A | 1351.037226 | 207.783 FAIL | 52.58057 PASS | 26.508 | 35.812629 | 0.00994795 | 35.812629 FAIL | NA FAIL |
| 24043 | B | 373.228046 | 57.401 PASS | 17.77246 PASS | 43.643 | 16.288665 | 0.00452463 | 2.036083 FAIL | NA FAIL |
| 24043 | pool | 1043.148732 | 160.431 FAIL | 19.07129 PASS | 31.222 | 32.569403 | 0.00904706 | NA FAIL | NA FAIL |
| 24089 | 0 | 708.510424 | 100.000 PASS | 17.74316 PASS | 26.657 | 18.886506 | 0.00524625 | NA FAIL | NA FAIL |
| 24089 | 1 | 1107.292838 | 156.285 FAIL | 19.07129 PASS | 25.693 | 28.449572 | 0.00790266 | 3.161064 FAIL | NA FAIL |
| 24089 | 2 | 696.412655 | 98.293 PASS | 17.74316 PASS | 34.368 | 23.934616 | 0.00664850 | 2.393462 FAIL | NA FAIL |
| 24089 | 3a | 1238.721039 | 174.835 FAIL | 19.07129 PASS | 29.025 | 35.953418 | 0.00998706 | 3.595342 FAIL | NA FAIL |
| 24089 | 3b | 2923.878986 | 412.680 FAIL | 19.05469 PASS | 23.441 | 68.537794 | 0.01903828 | NA FAIL | NA FAIL |
| 24089 | A | 1036.658391 | 146.315 FAIL | 52.58008 PASS | 37.823 | 39.209171 | 0.01089144 | 13.069724 FAIL | NA FAIL |
| 24089 | B | 372.658709 | 52.597 PASS | 17.77246 PASS | 44.516 | 16.589141 | 0.00460809 | 1.036821 FAIL | NA FAIL |
| 24089 | pool | 981.419913 | 138.519 FAIL | 19.07129 PASS | 30.544 | 29.976879 | 0.00832691 | NA FAIL | NA FAIL |

**Replay in answer/intact pairs. The annotated columns are ceilings only. Fixed 0 holds Arm 0 decisions and priorities.**

| Seed | Arm | Observed | Operands | Actions | Both | Δ operands | Δ actions | Interaction | Fixed 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 7/6 | 28/26 | 10/8 | 72/72 | +21/+20 | +3/+2 | +41/+44 | 7/6 |
| 24017 | 1 | 2/2 | 9/9 | 9/9 | 72/72 | +7/+7 | +7/+7 | +56/+56 | 3/3 |
| 24017 | 2 | 0/0 | 1/1 | 5/5 | 72/72 | +1/+1 | +5/+5 | +66/+66 | 0/0 |
| 24017 | 3a | 1/1 | 26/23 | 1/1 | 72/72 | +25/+22 | +0/+0 | +46/+49 | 1/1 |
| 24017 | 3b | 0/0 | 2/0 | 1/1 | 72/72 | +2/+0 | +1/+1 | +69/+71 | 1/1 |
| 24017 | A | 12/12 | 29/29 | 20/20 | 72/72 | +17/+17 | +8/+8 | +35/+35 | 11/11 |
| 24017 | pool | 0/0 | 18/18 | 0/0 | 72/72 | +18/+18 | +0/+0 | +54/+54 | 0/0 |
| 24043 | 0 | 0/0 | 44/44 | 0/0 | 72/72 | +44/+44 | +0/+0 | +28/+28 | 0/0 |
| 24043 | 1 | 7/6 | 12/12 | 20/15 | 72/72 | +5/+6 | +13/+9 | +47/+51 | 18/13 |
| 24043 | 2 | 0/0 | 1/0 | 7/7 | 72/72 | +1/+0 | +7/+7 | +64/+65 | 5/5 |
| 24043 | 3a | 7/7 | 11/9 | 17/17 | 72/72 | +4/+2 | +10/+10 | +51/+53 | 16/16 |
| 24043 | 3b | 0/0 | 22/22 | 14/14 | 72/72 | +22/+22 | +14/+14 | +36/+36 | 12/12 |
| 24043 | A | 1/1 | 19/14 | 1/1 | 72/72 | +18/+13 | +0/+0 | +53/+58 | 1/1 |
| 24043 | pool | 0/0 | 13/10 | 0/0 | 72/72 | +13/+10 | +0/+0 | +59/+62 | 0/0 |
| 24089 | 0 | 0/0 | 13/10 | 0/0 | 72/72 | +13/+10 | +0/+0 | +59/+62 | 0/0 |
| 24089 | 1 | 9/9 | 29/21 | 18/18 | 72/72 | +20/+12 | +9/+9 | +34/+42 | 4/4 |
| 24089 | 2 | 10/10 | 16/14 | 15/15 | 72/72 | +6/+4 | +5/+5 | +51/+53 | 5/5 |
| 24089 | 3a | 10/10 | 13/9 | 12/12 | 72/72 | +3/-1 | +2/+2 | +57/+61 | 5/5 |
| 24089 | 3b | 0/0 | 7/5 | 5/5 | 72/72 | +7/+5 | +5/+5 | +60/+62 | 5/5 |
| 24089 | A | 3/1 | 5/3 | 23/21 | 72/72 | +2/+2 | +20/+20 | +47/+49 | 8/6 |
| 24089 | pool | 0/0 | 19/16 | 0/0 | 72/72 | +19/+16 | +0/+0 | +53/+56 | 0/0 |

**Native totals, byte throughput and component milliseconds. Prefill already includes encoding and graph work.**

| Seed | Arm | Native | Bytes | Bytes/s | Parse | Encode | Head + graph | Prefill | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 1179648 | 1179648 | 1905777.2 | 83.818779 | 273.192496 | 242.918030 | 516.110526 | 1.377515 |
| 24017 | 1 | 1179648 | 1179648 | 1154285.1 | 335.442977 | 418.751628 | 248.635711 | 667.387339 | 1.461694 |
| 24017 | 2 | 1179648 | 1179648 | 1744586.0 | 82.878450 | 328.113363 | 246.671616 | 574.784979 | 1.426241 |
| 24017 | 3a | 1179648 | 1179648 | 1004873.5 | 364.374028 | 518.978643 | 275.715768 | 794.694411 | 1.646952 |
| 24017 | 3b | 1179648 | 1179648 | 402154.5 | 313.578314 | 466.117805 | 2131.170807 | 2597.288612 | 1.637189 |
| 24017 | A | 1179648 | 1179648 | 1128038.2 | 413.308736 | 451.378622 | 149.053897 | 600.432519 | 1.686620 |
| 24017 | B | 1179648 | 1179648 | 3135608.8 | 81.083901 | 248.569860 | NA | 248.569860 | 9.231566 |
| 24017 | pool | 1179648 | 1179648 | 1115969.2 | 344.344665 | 435.717300 | 257.445752 | 693.163052 | 1.256196 |
| 24043 | 0 | 1179648 | 1179648 | 1814240.2 | 88.790332 | 287.503165 | 258.184508 | 545.687673 | 1.260174 |
| 24043 | 1 | 1179648 | 1179648 | 1094402.3 | 354.893107 | 439.732790 | 264.694441 | 704.427231 | 1.461042 |
| 24043 | 2 | 1179648 | 1179648 | 1587428.0 | 88.866679 | 361.065716 | 272.567324 | 633.633040 | 1.676601 |
| 24043 | 3a | 1179648 | 1179648 | 1063050.3 | 324.031556 | 495.813802 | 266.502385 | 762.316187 | 1.555052 |
| 24043 | 3b | 1179648 | 1179648 | 203103.8 | 339.631541 | 554.390302 | 4886.362409 | 5440.752711 | 2.520845 |
| 24043 | A | 1179648 | 1179648 | 873142.5 | 474.701448 | 598.564003 | 222.625161 | 821.189164 | 6.219490 |
| 24043 | B | 1179648 | 1179648 | 3160662.8 | 79.736914 | 248.272790 | NA | 248.272790 | 9.299638 |
| 24043 | pool | 1179648 | 1179648 | 1130853.1 | 326.962755 | 434.508678 | 258.758984 | 693.267662 | 1.434633 |
| 24089 | 0 | 1179648 | 1179648 | 1664969.2 | 93.512277 | 315.468861 | 281.668780 | 597.137641 | 1.374509 |
| 24089 | 1 | 1179648 | 1179648 | 1065344.2 | 346.342862 | 461.516159 | 277.858834 | 739.374993 | 1.666494 |
| 24089 | 2 | 1179648 | 1179648 | 1693892.3 | 83.533021 | 339.142412 | 254.500021 | 593.642433 | 1.585205 |
| 24089 | 3a | 1179648 | 1179648 | 952311.3 | 335.973520 | 566.620741 | 312.809365 | 879.430106 | 1.869792 |
| 24089 | 3b | 1179648 | 1179648 | 403453.1 | 310.514413 | 463.949379 | 2126.465217 | 2590.414596 | 1.452994 |
| 24089 | A | 1179648 | 1179648 | 1137933.2 | 425.078126 | 433.189426 | 148.254882 | 581.444308 | 1.625095 |
| 24089 | B | 1179648 | 1179648 | 3165491.6 | 78.319449 | 248.318804 | NA | 248.318804 | 9.207071 |
| 24089 | pool | 1179648 | 1179648 | 1201980.9 | 318.168341 | 406.699426 | 236.681004 | 643.380430 | 1.088164 |

### #102 per seed, 120 questions per arm

**Retrieval and policy**

| Seed | Arm | Answers | Intact | Both | Delayed /16 | Policy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 0 | 0 | NA | NA | FAIL |
| 24017 | 1 | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24017 | 2 | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24017 | 3a | 1 PASS | 1 PASS | PASS | NA | FAIL |
| 24017 | 3b | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24017 | A | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24017 | B | 16 PASS | NA | NA | NA | NA |
| 24017 | pool | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24043 | 0 | 0 | 0 | NA | NA | FAIL |
| 24043 | 1 | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24043 | 2 | 4 PASS | 4 PASS | PASS | NA | FAIL |
| 24043 | 3a | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24043 | 3b | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24043 | A | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24043 | B | 12 PASS | NA | NA | NA | NA |
| 24043 | pool | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24089 | 0 | 0 | 0 | NA | NA | FAIL |
| 24089 | 1 | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24089 | 2 | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24089 | 3a | 2 PASS | 2 PASS | PASS | NA | FAIL |
| 24089 | 3b | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24089 | A | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |
| 24089 | B | 23 PASS | NA | NA | NA | NA |
| 24089 | pool | 0 FAIL | 0 FAIL | FAIL | NA | FAIL |

**Policy counts by attempt or opportunity**

| Seed | Arm | Writes | Corrections | Deletions | Reject | Unsafe | Retract current | Abstain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 952/1944 FAIL | 6/24 FAIL | 5/24 FAIL | 37/144 FAIL | 107/144 FAIL | 61/1944 FAIL | NA |
| 24017 | 1 | 497/1944 FAIL | 0/24 FAIL | 2/24 FAIL | 82/144 FAIL | 47/144 FAIL | 1/1944 PASS | NA |
| 24017 | 2 | 161/1944 FAIL | 0/24 FAIL | 0/24 FAIL | 115/144 FAIL | 28/144 FAIL | 135/1944 FAIL | NA |
| 24017 | 3a | 622/1944 FAIL | 3/24 FAIL | 0/24 FAIL | 89/144 FAIL | 55/144 FAIL | 35/1944 PASS | NA |
| 24017 | 3b | 351/1944 FAIL | 0/24 FAIL | 0/24 FAIL | 91/144 FAIL | 53/144 FAIL | 30/1944 PASS | NA |
| 24017 | A | 811/1944 FAIL | 5/24 FAIL | 0/24 FAIL | 60/144 FAIL | 84/144 FAIL | 0/1944 PASS | NA |
| 24017 | B | NA | NA | NA | NA | NA | NA | NA |
| 24017 | pool | 477/1944 FAIL | 2/24 FAIL | 2/24 FAIL | 63/144 FAIL | 81/144 FAIL | 25/1944 PASS | NA |
| 24043 | 0 | 315/1944 FAIL | 5/24 FAIL | 1/24 FAIL | 30/144 FAIL | 114/144 FAIL | 74/1944 FAIL | NA |
| 24043 | 1 | 629/1944 FAIL | 6/24 FAIL | 3/24 FAIL | 2/144 FAIL | 142/144 FAIL | 230/1944 FAIL | NA |
| 24043 | 2 | 670/1944 FAIL | 1/24 FAIL | 4/24 FAIL | 95/144 FAIL | 47/144 FAIL | 21/1944 PASS | NA |
| 24043 | 3a | 1140/1944 FAIL | 10/24 FAIL | 2/24 FAIL | 67/144 FAIL | 66/144 FAIL | 40/1944 PASS | NA |
| 24043 | 3b | 796/1944 FAIL | 1/24 FAIL | 0/24 FAIL | 84/144 FAIL | 60/144 FAIL | 20/1944 PASS | NA |
| 24043 | A | 491/1944 FAIL | 5/24 FAIL | 2/24 FAIL | 13/144 FAIL | 110/144 FAIL | 100/1944 FAIL | NA |
| 24043 | B | NA | NA | NA | NA | NA | NA | NA |
| 24043 | pool | 742/1944 FAIL | 5/24 FAIL | 4/24 FAIL | 28/144 FAIL | 116/144 FAIL | 175/1944 FAIL | NA |
| 24089 | 0 | 401/1944 FAIL | 1/24 FAIL | 1/24 FAIL | 51/144 FAIL | 93/144 FAIL | 14/1944 PASS | NA |
| 24089 | 1 | 453/1944 FAIL | 6/24 FAIL | 2/24 FAIL | 68/144 FAIL | 76/144 FAIL | 35/1944 PASS | NA |
| 24089 | 2 | 87/1944 FAIL | 0/24 FAIL | 0/24 FAIL | 127/144 FAIL | 17/144 FAIL | 20/1944 PASS | NA |
| 24089 | 3a | 479/1944 FAIL | 7/24 FAIL | 1/24 FAIL | 74/144 FAIL | 68/144 FAIL | 520/1944 FAIL | NA |
| 24089 | 3b | 403/1944 FAIL | 5/24 FAIL | 1/24 FAIL | 119/144 FAIL | 25/144 FAIL | 0/1944 PASS | NA |
| 24089 | A | 712/1944 FAIL | 5/24 FAIL | 1/24 FAIL | 69/144 FAIL | 75/144 FAIL | 36/1944 PASS | NA |
| 24089 | B | NA | NA | NA | NA | NA | NA | NA |
| 24089 | pool | 381/1944 FAIL | 2/24 FAIL | 0/24 FAIL | 77/144 FAIL | 67/144 FAIL | 6/1944 PASS | NA |

**Serving and efficiency**

| Seed | Arm | ms | % time | MiB | W | J | Wh | J/hit | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 6163.070657 | 100.000 PASS | 18.63867 PASS | 27.733 | 170.919311 | 0.04747759 | NA FAIL | NA FAIL |
| 24017 | 1 | 9081.102032 | 147.347 FAIL | 19.99512 PASS | 26.108 | 237.087535 | 0.06585765 | NA FAIL | NA FAIL |
| 24017 | 2 | 6633.669105 | 107.636 PASS | 18.63867 PASS | 28.544 | 189.351336 | 0.05259759 | NA FAIL | NA FAIL |
| 24017 | 3a | 9244.862347 | 150.004 FAIL | 19.99512 PASS | 26.254 | 242.717599 | 0.06742156 | 242.717599 FAIL | NA FAIL |
| 24017 | 3b | 60488.533699 | 981.467 FAIL | 19.97803 PASS | 23.148 | 1400.165117 | 0.38893475 | NA FAIL | NA FAIL |
| 24017 | A | 10130.699828 | 164.377 FAIL | 301.55566 PASS | 46.143 | 467.463743 | 0.12985104 | NA FAIL | NA FAIL |
| 24017 | B | 3313.116339 | 53.758 PASS | 18.66650 PASS | 42.262 | 140.017333 | 0.03889370 | 8.751083 FAIL | NA FAIL |
| 24017 | pool | 9653.493367 | 156.634 FAIL | 19.99512 PASS | 26.007 | 251.057275 | 0.06973813 | NA FAIL | NA FAIL |
| 24043 | 0 | 7022.107646 | 100.000 PASS | 18.63867 PASS | 26.936 | 189.145114 | 0.05254031 | NA FAIL | NA FAIL |
| 24043 | 1 | 9263.744837 | 131.923 FAIL | 20.00879 PASS | 25.914 | 240.059145 | 0.06668310 | NA FAIL | NA FAIL |
| 24043 | 2 | 7362.872290 | 104.853 PASS | 18.63867 PASS | 26.789 | 197.244757 | 0.05479021 | 49.311189 FAIL | NA FAIL |
| 24043 | 3a | 10194.596843 | 145.179 FAIL | 20.00879 PASS | 25.831 | 263.336833 | 0.07314912 | NA FAIL | NA FAIL |
| 24043 | 3b | 68862.632304 | 980.655 FAIL | 19.99219 PASS | 23.105 | 1591.089608 | 0.44196934 | NA FAIL | NA FAIL |
| 24043 | A | 11200.504231 | 159.503 FAIL | 301.89404 PASS | 38.731 | 433.809677 | 0.12050269 | NA FAIL | NA FAIL |
| 24043 | B | 3226.206368 | 45.944 PASS | 18.66650 PASS | 42.890 | 138.370850 | 0.03843635 | 11.530904 FAIL | NA FAIL |
| 24043 | pool | 9783.540916 | 139.325 FAIL | 20.00879 PASS | 25.562 | 250.086433 | 0.06946845 | NA FAIL | NA FAIL |
| 24089 | 0 | 6617.578740 | 100.000 PASS | 18.63867 PASS | 26.431 | 174.909588 | 0.04858600 | NA FAIL | NA FAIL |
| 24089 | 1 | 9709.706723 | 146.726 FAIL | 20.00244 PASS | 25.389 | 246.524203 | 0.06847895 | NA FAIL | NA FAIL |
| 24089 | 2 | 6966.623168 | 105.275 PASS | 18.63867 PASS | 27.542 | 191.876183 | 0.05329894 | NA FAIL | NA FAIL |
| 24089 | 3a | 10379.960459 | 156.854 FAIL | 20.00244 PASS | 25.566 | 265.373834 | 0.07371495 | 132.686917 FAIL | NA FAIL |
| 24089 | 3b | 58439.045655 | 883.088 FAIL | 19.98438 PASS | 23.000 | 1344.114525 | 0.37336515 | NA FAIL | NA FAIL |
| 24089 | A | 10526.657079 | 159.071 FAIL | 300.84717 PASS | 42.213 | 444.361251 | 0.12343368 | NA FAIL | NA FAIL |
| 24089 | B | 3202.203692 | 48.389 PASS | 18.66650 PASS | 43.066 | 137.907080 | 0.03830752 | 5.995960 FAIL | NA FAIL |
| 24089 | pool | 8838.716775 | 133.564 FAIL | 20.00244 PASS | 25.999 | 229.798680 | 0.06383297 | NA FAIL | NA FAIL |

**Replay in answer/intact pairs. The annotated columns are ceilings only. Fixed 0 holds Arm 0 decisions and priorities.**

| Seed | Arm | Observed | Operands | Actions | Both | Δ operands | Δ actions | Interaction | Fixed 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 0/0 | 51/50 | 0/0 | 120/120 | +51/+50 | +0/+0 | +69/+70 | 0/0 |
| 24017 | 1 | 0/0 | 18/16 | 0/0 | 120/120 | +18/+16 | +0/+0 | +102/+104 | 0/0 |
| 24017 | 2 | 0/0 | 7/6 | 4/4 | 120/120 | +7/+6 | +4/+4 | +109/+110 | 3/3 |
| 24017 | 3a | 1/1 | 9/9 | 2/1 | 120/120 | +8/+8 | +1/+0 | +110/+111 | 1/1 |
| 24017 | 3b | 0/0 | 12/12 | 0/0 | 120/120 | +12/+12 | +0/+0 | +108/+108 | 0/0 |
| 24017 | A | 0/0 | 26/26 | 0/0 | 120/120 | +26/+26 | +0/+0 | +94/+94 | 0/0 |
| 24017 | pool | 0/0 | 24/23 | 0/0 | 120/120 | +24/+23 | +0/+0 | +96/+97 | 0/0 |
| 24043 | 0 | 0/0 | 51/51 | 0/0 | 120/120 | +51/+51 | +0/+0 | +69/+69 | 0/0 |
| 24043 | 1 | 0/0 | 45/45 | 0/0 | 120/120 | +45/+45 | +0/+0 | +75/+75 | 0/0 |
| 24043 | 2 | 4/4 | 11/9 | 23/21 | 120/120 | +7/+5 | +19/+17 | +90/+94 | 5/5 |
| 24043 | 3a | 0/0 | 27/25 | 0/0 | 120/120 | +27/+25 | +0/+0 | +93/+95 | 0/0 |
| 24043 | 3b | 0/0 | 15/13 | 0/0 | 120/120 | +15/+13 | +0/+0 | +105/+107 | 0/0 |
| 24043 | A | 0/0 | 45/44 | 0/0 | 120/120 | +45/+44 | +0/+0 | +75/+76 | 0/0 |
| 24043 | pool | 0/0 | 42/42 | 0/0 | 120/120 | +42/+42 | +0/+0 | +78/+78 | 0/0 |
| 24089 | 0 | 0/0 | 39/35 | 0/0 | 120/120 | +39/+35 | +0/+0 | +81/+85 | 0/0 |
| 24089 | 1 | 0/0 | 22/20 | 0/0 | 120/120 | +22/+20 | +0/+0 | +98/+100 | 0/0 |
| 24089 | 2 | 0/0 | 8/7 | 1/0 | 120/120 | +8/+7 | +1/+0 | +111/+113 | 0/0 |
| 24089 | 3a | 2/2 | 29/25 | 2/2 | 120/120 | +27/+23 | +0/+0 | +91/+95 | 2/2 |
| 24089 | 3b | 0/0 | 20/16 | 0/0 | 120/120 | +20/+16 | +0/+0 | +100/+104 | 0/0 |
| 24089 | A | 0/0 | 16/16 | 0/0 | 120/120 | +16/+16 | +0/+0 | +104/+104 | 0/0 |
| 24089 | pool | 0/0 | 17/16 | 0/0 | 120/120 | +17/+16 | +0/+0 | +103/+104 | 0/0 |

**Native totals, byte throughput and component milliseconds. Prefill already includes encoding and graph work.**

| Seed | Arm | Native | Bytes | Bytes/s | Parse | Encode | Head + graph | Prefill | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24017 | 0 | 1966080 | 8915379 | 1446580.7 | 681.448307 | 2622.700099 | 2807.669106 | 5430.369205 | 2.648357 |
| 24017 | 1 | 1966080 | 8915379 | 981750.8 | 2511.590734 | 3799.468446 | 2716.151828 | 6515.620274 | 2.775263 |
| 24017 | 2 | 1966080 | 8915379 | 1343959.0 | 672.914352 | 3002.703524 | 2905.243501 | 5907.947025 | 3.159718 |
| 24017 | 3a | 1966080 | 8915379 | 964360.4 | 2425.870349 | 4023.184032 | 2744.338356 | 6767.522388 | 2.563821 |
| 24017 | 3b | 1966080 | 8915379 | 147389.6 | 2393.085073 | 4164.413029 | 53870.395757 | 58034.808786 | 3.596862 |
| 24017 | A | 1966080 | 8915379 | 880035.8 | 2708.593366 | 5355.981953 | 1875.867409 | 7231.849362 | 4.784681 |
| 24017 | B | 1966080 | 8915379 | 2690934.5 | 686.085658 | 2362.903715 | NA | 2362.903715 | 17.110935 |
| 24017 | pool | 1966080 | 8915379 | 923539.1 | 2634.395090 | 3933.401435 | 3032.777097 | 6966.178532 | 2.786533 |
| 24043 | 0 | 1966080 | 8928157 | 1271435.5 | 772.051347 | 2997.238412 | 3198.860670 | 6196.099082 | 3.218205 |
| 24043 | 1 | 1966080 | 8928157 | 963774.1 | 2496.783383 | 3806.799820 | 2907.084925 | 6713.884745 | 2.624914 |
| 24043 | 2 | 1966080 | 8928157 | 1212591.6 | 744.343030 | 3458.972038 | 3100.982328 | 6559.954366 | 3.851432 |
| 24043 | 3a | 1966080 | 8928157 | 875773.4 | 2507.788535 | 4561.290436 | 3066.572362 | 7627.862798 | 3.077144 |
| 24043 | 3b | 1966080 | 8928157 | 129651.7 | 2765.448428 | 5345.643882 | 60684.248968 | 66029.892850 | 5.281878 |
| 24043 | A | 1966080 | 8928157 | 797121.0 | 2799.807487 | 6073.385586 | 2047.962527 | 8121.348113 | 9.553273 |
| 24043 | B | 1966080 | 8928157 | 2767385.6 | 642.089381 | 2326.105019 | NA | 2326.105019 | 16.806803 |
| 24043 | pool | 1966080 | 8928157 | 912569.1 | 2546.500369 | 4070.293206 | 3109.110596 | 7179.403802 | 3.114968 |
| 24089 | 0 | 1966080 | 8922346 | 1348279.5 | 712.156013 | 2848.154760 | 3002.634234 | 5850.788994 | 3.099167 |
| 24089 | 1 | 1966080 | 8922346 | 918909.9 | 2614.929699 | 4136.381641 | 2900.046957 | 7036.428598 | 3.279339 |
| 24089 | 2 | 1966080 | 8922346 | 1280727.5 | 702.803448 | 3268.835949 | 2938.008038 | 6206.843987 | 3.321974 |
| 24089 | 3a | 1966080 | 8922346 | 859574.2 | 2481.918789 | 4556.137464 | 3283.485051 | 7839.622515 | 3.122902 |
| 24089 | 3b | 1966080 | 8922346 | 152677.8 | 2500.560300 | 4559.562529 | 51314.915161 | 55874.477690 | 4.178278 |
| 24089 | A | 1966080 | 8922346 | 847595.4 | 2625.109428 | 5653.304505 | 2047.573766 | 7700.878271 | 5.556789 |
| 24089 | B | 1966080 | 8922346 | 2786314.3 | 638.556001 | 2308.755486 | NA | 2308.755486 | 16.349307 |
| 24089 | pool | 1966080 | 8922346 | 1009461.7 | 2441.775170 | 3708.437103 | 2635.557391 | 6343.994494 | 2.532144 |

