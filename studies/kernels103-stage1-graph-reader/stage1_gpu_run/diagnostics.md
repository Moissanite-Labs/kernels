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
