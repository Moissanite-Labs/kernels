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
