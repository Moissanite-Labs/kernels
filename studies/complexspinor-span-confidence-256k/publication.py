"""Render the report from verified release tables using the standard library."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json,statistics
from dataio import records
from storage import filehash,check
from design import SEEDS,BATCHES,LONG,TASKS
F='FIFO-32';H='FIFO-128';S='SPANCONF-32';T='TAU-SPANCONF-32';G='CONTGATE-32';A='A-precast';C='C-precast'
def table(headers,rows):
    lines=['| '+' | '.join(map(str,r))+' |' for r in [headers,['---']*len(headers),*rows]]
    return '\n'.join(lines)
def load(name):return json.loads(Path(name).read_bytes())
def rate(v,n):return f'{v:,}/{n:,} ({100*v/n:.2f}%)'
def verdict(x):return 'Pass' if x else 'Fail'
def utc(n):return datetime.fromtimestamp(n/1e9,timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
def total(data,col,**where):
    return sum(int(r[col]) for r in data if all(str(v)==r[k] for k,v in where.items()))
def render():
    p=load('PREREGISTRATION.json');lock=load('LOCK.json');opened=load('TEST_OPEN.json')
    d=load('DECISIONS.json');mut=load('MUTATIONS.json')
    arms=p['arms'];readers=arms[2:]
    long={(int(r['T']),r['task'],r['arm']):r for r in records('LONG')}
    def row(n,k,tag='all'):return long[n,tag,k]
    def result(n,k,tag='all'):
        z=row(n,k,tag)
        return rate(int(z['hits']),int(z['total']))
    def length(n):return f'{n//1024}K'
    def lengths(keys,tag):
        return table(['Reader',*map(length,LONG)],[[k,*[result(n,k,tag) for n in LONG]] for k in keys])
    dec=d['arms']
    grid=records('GRIDS')
    occ={(int(r['T']),r['arm']):r for r in records('OCCUPANCY')}
    score=records('SCORES')
    validation=records('VALIDATION')
    pairs=records('LONG_SEEDS')
    pooled={(int(r['B']),r['arm']):r for r in records('POOLED')}
    hours=records('WORKER_ENERGY');workers=records('WORKERS')
    pref={(int(r['T']),r['arm']):r for r in records('PREFILL')}
    stress=records('DISTRACTORS')
    def one(b,k,f):return float(pooled[b,k][f])
    def cells(keys):
        return [[k,verdict(dec[k]['G2_32']) if k.endswith('-32') else 'outside 32 slots',
              verdict(dec[k]['G4']),f"{dec[k]['paired_wins']}/15",f"{dec[k]['pooled_wins']}/5",
              dec[k]['online_diffs'],dec[k]['serving_diffs']] for k in keys]
    def pr(rows):
        return table(['Seed','Score','Exact / prose','Unique¹','AUROC','AP','Min fact','Max prose','Cross','Kept prose'],[
           [r['seed'],r['name'],r['exact']+' / '+r['prose'],r['support'],f"{float(r['auc']):.9f}",f"{float(r['ap']):.9f}",
            f"{float(r['min_fact']):.6f}",f"{float(r['max_prose']):.6f}",'yes' if int(r['cross']) else 'no',r['admitted']] for r in rows])
    lines=[]
    add=lines.append
    add(f"""# SPANCONF-256K · Continuous write confidence through 256K

**The frozen 32-slot reader and unlimited NL5 got the same prompts right and wrong across all 5,184 long tests.** SPANCONF-32 scored **1,099/1,152 at 64K, 1,101/1,152 at 128K and 541/576 at 256K**. Priority preserved the facts even when the table filled. The best policy for suppressing prose used the same score with an admission threshold. At 256K this cut 53,152 prose writes to 98, with 541 answers correct. It did lose one answer at 64K. The trained gate scored 537/576 at 256K and admitted 502 prose writes.

**Track 2 failed zero archive regression.** Both gate sizes lost 19 answers on the 2K-4K grid and 21 on 4K-8K. The lost sets include ten shared 4K examples. All 30 distinct losses were missing required writes. The untrained span policies preserved every archived answer. Neither method reliably rejects negated statements.

**The forecast of a FIFO-128 cliff was falsified on the registered sample.** At 256K the observed range was 67-113 distinct native keys per prompt. All 576 streams exceeded 32 keys, none exceeded 128. FIFO-128 stayed at the unlimited ceiling. The 95% aspiration was missed even by the native unlimited reader at 256K. Four-hop and passive performance remain important limits.

![Exact retrieval, confidence distributions and serving](SPAN_CONFIDENCE_256K.svg)

## Decisions

{table(['Bounded arm','G2 recovery','G4 archive','G6 paired','G6 pooled','Long diffs','Graph diffs'],cells(readers))}

G1 **{verdict(d['G1'])}**. Every seed has at least 100 distinct scores at every length for both new methods. G2 uses the registered six-suite aggregate separately at 64K, 128K and 256K. Both primary 32-slot arms also clear 90% on the strict multi-hop subset. G4 requires zero lost archive answers as well as the old accuracy, control and suffix tests. G6 counts only simultaneous strict wins in rate, board efficiency and live memory. G7 **{verdict(d['G7'])}** for discrete parity. The resource and mutation checks are documented below. G3 and G5 are quantitative diagnostics with no invented success cutoff.

[Decisions](DECISIONS.json) · [Preregistration](PREREGISTRATION.json) · [Validation lock](LOCK.json) · [Test opening](TEST_OPEN.json) · [Reproduction](REPRODUCE.md)

## What changed

The original NL5 action head sees five hard role counts and four terminator flags. A legal period-ended write fixes every count except the relation identity. That leaves three possible action margins per seed. Earlier in the reader, `pointer` emits **one six-way FP32 logit vector per pooled alphabetic word**. The backbone has a byte clock. The pointer pools up to seven detrended byte states with triple weight on the first. Each tagged byte shares its word's margin. There is no independently measured within-word variance. Top-two differences use the logits before hard classification, including when paired entity roles are reassigned. No future bytes or annotation fields enter scoring.

**Track 1.** S1 uses the minimum winner-runner-up gap, S2 the byte-weighted mean, S3 the equal-weight mean of the three role margins, and S4 the byte mean minus the population standard deviation. Validation selected **S5**. Write $m$ for S1, $L$ for the byte extent from the first retained word through the terminator, $l_i$ for tagged lengths, $g_i$ for the two ordered gaps and $[x]_+ = \\max(x,0)$. Then

$$S5 = m - 0.5[L-48]_+ - 3\\sum_i[4-l_i]_+ - 0.5\\sum_i[g_i-24]_+.$$

This score encodes the benchmark's short-clause and name-length regularities. Its success cannot be attributed to logit margins alone. Geometry-free S1 admits far more prose at the same validation recall. There is no language-model surprise term. On a hit, the latest destination, priority and recency replace the old ones, even at lower confidence. On a miss with no free slot, the incoming score must equal or exceed the lowest resident score. Ties evict the oldest last-write rank. TAU applies the locked cutoff before this transition. FIFO uses the prior insertion order.

**Track 2.** The shipped 9 → 32 → 3 event layer has **419 parameters**, including 96 second-layer weights omitted from the brief's 323 count. The replacement has **1,923 FP32 parameters** in a 26 → 64 → 3 SiLU network. The frozen 2,240,256-parameter ComplexSpinor and 19,270-parameter NL5 prefix comprise 99.915% of the new model. Track 1 retains the entire 19,689-parameter NL5. FP32 master tensors are verified before and after fitting. Frozen backbone linear operands are pre-cast to BF16. The gate alone receives gradients. Its per-seed checkpoint contains 7,692 bytes. The 19,270 frozen reader parameters are 6,144 in W_mem, 4,840 in local, 8,040 in refine and 246 in pointer.

The 26 inputs are the original nine features, three role margins, three role lengths, tagged minimum, mean and standard deviation, visible extent, unassigned fraction, two gaps, word count, untagged leading and trailing lengths and the fraction of tagged bytes with margin below 1. A valid write has one word per role, so its role-wise minimum and mean coincide and role-wise standard deviation is zero. The gate handles all structurally eligible candidates. It compares write minus the larger of no-event and read logits to the fixed threshold. Reads require a winning read logit and valid operands. Gate priorities use that same continuous margin. See [CUDA](nl5_spanconf.cu), [bulk PyTorch](bulk.py), [scalar CPU](reference.py) and [table replay](replay.py).

### Data boundaries and timing

The registration was written at {utc(p['registered_ns'])}, the lock at {utc(lock['locked_ns'])}, and the test-open receipt at {utc(opened['opened_ns'])}. Metadata and code came from the pinned prior studies. Development transport was checked before fitting. Full verification of the two parent manifests followed test opening, covering 282 the prior 64K study and 177 the prior 128K study entries. The identical generator, test prose, 64 held-out long names, grammar 1, six suites, seed offset 580000, and paired destination edits were retained. Each stream has 16 facts and a final query. The first fact ends at byte index 191. Each length uses its own seeded streams. At 256K only the first 16 pairs per seed and suite were registered, compared with 32 elsewhere. There are 288 pairs at 256K. Two variants of a pair are dependent.

Each seed uses 4,096 training and 1,536 validation prompts, **all 4,096 bytes**. Each contains four facts, one query and normalized prose. The RNG offsets are 1420000 and 2420000. Training uses the 48 TRAIN names, the first nine active and reverse grammar-0 templates and first four query templates. Validation uses 96 reserved development names per seed and the remaining grammar-0 templates. Train and validation prose pools are disjoint. Name, template and full prompt hashes have zero train/validation/test intersections at their respective split boundaries. The audit checks all 16,704 long and archive prompts against the development prompts. See [split evidence](SPLITS.csv), [set digests](DISJOINT.csv) and [generator](devdata.py).

**Duplicate-source caveat.** Separate WikiText files contain four normalized sentences shared between the training and test pools and one between validation and test. There were 12 training occurrences and zero validation occurrences. Two eligible negative examples from one repeated sentence reached training, one each for seeds 24017 and 24043. No test stream or label was used to fit or choose the models. A stronger claim of zero shared sentence text would be false. A post-lock sensitivity check excluded every long prompt containing any of those five strings, with no refit or threshold changes. At 256K this leaves **275/292 for SPANCONF and 271/292 for CONTGATE**. The main results retain every registered prompt.

### Validation and lock

Single-threaded deterministic CPU PyTorch used seed + 42000, full-batch inverse-frequency weighted cross-entropy, AdamW at 0.01 with weight decay 0.01, and at most 240 epochs. Eligible fact and query offsets supplied the class labels. Checks every five epochs selected the earliest minimum balanced validation loss, with patience eight checks. All three selected epoch 25. [Fit curves](FIT.csv) and [frozen tensor hashes](FREEZE.csv) document the fit. The [scalar gate audit](VALIDATION_GATE.csv) independently recomputed all 32,782 held-out margins from the three FP32 checkpoints. No threshold decision changed, with a maximum absolute error of {max(float(r['max_abs']) for r in records('VALIDATION_GATE')):.9g}. No checkpoint from a prior study was edited.

An exact write matches the offset, source, relation and destination. Negatives are prose writes away from annotations. Wrong operands at annotated offsets are counted separately. For each seed and score, the inclusive threshold is the minimum exact validation score minus 0.0001 in FP32. Every candidate kept 100% of detected exact validation writes. S5 admitted 8 of 5,559 native prose writes, while the new gate admitted 10 of 5,576 eligible prose candidates. Both kept 17,987 exact writes. S5 minimized total remaining prose, with mean AUROC and index as tie-breaks. Both the single winning functional and per-seed cutoffs were locked before test. Track 1 scores native writes. Track 2 scores all structurally valid write candidates, including those it later suppresses.

{pr(validation)}

¹ Unique scores in the two evaluated classes. AUROC counts ties as one half, AP groups ties before accumulating precision times recall increments. Cross means the maximum negative strictly exceeds the minimum positive. The threshold need not reject every negative when AUROC is close to one. The tables preserve full-precision scores and integer double concordance counts. [Validation](VALIDATION.csv) · [All precision-recall points](PR.csv)

{table(['Seed','S5 threshold','Gate threshold','Locked FP32 gate SHA-256'],[[s,lock['settings'][str(s)]['tau'],lock['settings'][str(s)]['gate_tau'],'`'+lock['files'][f'raw/gate{s}.f32']+'`'] for s in SEEDS])}""")
    def capacity(n):
        z=occ[n,H]
        return [length(n),z['min']+'-'+z['max'],f"{float(z['mean']):.2f}",z['over32'],z['over128'],occ[n,T]['max'],occ[n,G]['max']]
    add(f"""## Long streams

The fused 256-thread reader and ComplexSpinor carry state across 4,096-byte slabs. Each bounded arm generates seven greedy bytes. A hit requires the complete target name at the start of that output. The two unlimited rows use final lookup in independent, unbounded latest-write replay of the corresponding detector. They measure the ceiling conditional on the emitted operands. The two FIFO readers reproduced all earlier the prior 128K study prompt hashes, action/copy traces, final tables and seven-byte answers through 128K. [Continuity](CONTINUITY.csv)

{lengths([*readers,'Unlimited NL5','Unlimited CONTGATE'],'all')}

**Strict multi-hop subset.** This counts only queries requiring at least two hops, including the two-hop passive variants. The registered gate is pooled. It does not promise 90% in every task or seed.

{lengths([F,H,S,T,G],'multi')}

{table(['256K suite','FIFO-32','Unlimited NL5','SPANCONF-32','TAU-SPANCONF-32','CONTGATE-32'],[[q,*[result(262144,k,q) for k in [F,'Unlimited NL5',S,T,G]]] for q in TASKS])}

{table(['256K seed','FIFO-32','FIFO-128','SPANCONF-32','TAU-SPANCONF-32','CONTGATE-32','Span pairs both correct'],[[s,*[rate(total(pairs,'hits',T=262144,arm=k,seed=s),192) for k in [F,H,S,T,G]],rate(total(pairs,'both',T=262144,arm=S,seed=s),96)] for s in SEEDS])}

At a matched count of 16 pairs per seed and suite, the 128K SPANCONF result is {result(131072,S,'paired16')}. The 256K set has different sampled facts and distractors. The difference between lengths therefore mixes stream and sample variation. The 256K limit is upstream. Of 35 native unlimited misses, 35 are missing required writes. For CONTGATE-32, the first failed link gives 20 missing, 15 wrong actions or operands and 4 suppressed exact writes. Neither a larger gate table nor unlimited gate replay recovered those answers. [All tasks](LONG.csv) · [Seed and pair counts](LONG_SEEDS.csv) · [First failure by prompt](DECOMPOSITION.csv)

### G1 · Scores and extreme tails

{table(['256K seed','Score','Unique all / period','AUROC','AP','Min exact','Max prose','Crossing prompts'],[[r['seed'],r['name'],r['all_support']+' / '+r['period_support'],f"{float(r['auc']):.9f}",f"{float(r['ap']):.9f}",f"{float(r['min_fact']):.6f}",f"{float(r['max_prose']):.6f}",r['higher']+' / '+r['prompts']] for r in score if r['T']=='262144' and r['seed']!='all'])}

The period support count verifies the prior three-spike result. Other punctuation adds a fourth native score for seed 24043. The two continuous methods have global tail overlap at 256K. Within individual prompts, the highest prose score exceeded the weakest fact in 20/576 for S5 and 10/576 for the gate. All those crossings occurred on seed 24043. A single crossing need not remove a required link when only 16 facts compete for 32 slots. Pooled AUROC is descriptive because calibration is seed-specific. [All lengths and exact AUROC numerators](SCORES.csv) · [Histograms](HISTOGRAM.csv)

### G2 and G3 · What filled the table

{table(['Length','Native key range','Mean keys','Over 32','Over 128','Max TAU keys','Max gate keys'],[capacity(n) for n in LONG])}

Counts below are off-position prose writes. **Emitted** means the detector and optional threshold passed. **Admitted** means a slot was inserted, replaced or updated, even if subsequently evicted. Fold reduction divides native emissions for the same prompts by that arm's admissions.

{table(['Length','Reader','Native','Emitted','Admitted','Reduction','Exact writes kept at admission'],[[length(n),k,row(n,F)['off'],row(n,k)['off'],row(n,k)['admitted_off'],f"{int(row(n,F)['off'])/int(row(n,k)['admitted_off']):.2f}×",row(n,k)['admitted_exact']] for n in LONG[2:] for k in readers])}

The 256K cohort is half the size of the 128K cohort. Native prose writes per prompt rose from **46.60 to 92.28**. Repeated keys and the smaller sample explain why total writes alone cannot predict the maximum distinct count. At 256K, FIFO-32 evicted 6,216 exact entries. SPANCONF-32 evicted **zero** exact entries in 19,318 replacements and rejected 19,794 arriving prose writes. This is a priority result. It still emitted every native prose write. The threshold cut admissions by 542.37× and the gate by 105.88×. Their validation recall did not transfer perfectly. At 256K, TAU removed four of 9,007 exact native writes and the gate emitted 8,965 exact writes.

[Occupancy](OCCUPANCY.csv) · [Exact counts and suppression factors](SUPPRESSION.csv)""")
    failures=[k for k in readers if not dec[k]['G4']]
    affected=', '.join(failures) if failures else 'none'
    add(f"""## G4 · Archive and suffix causality

Both grids have ten pooled cells of 768. The overlapping 4K prompts were run once, giving 11,520 unique examples. Original dense and ablated predictions were bound by prompt SHA-256. Every bounded reader was rerun with its own first-write and shuffle replays. For each suffix test, bytes after a cut changed and the entire dense and augmented FP32 logit prefixes through the cut were compared by hash and maximum absolute difference.

{table(['Arm','Grid','Correct / 7,680','Lost','Gained','Span changes','Old G2 / 10','Old G5 / 22','Exact cuts / 240'],[[r['arm'],'2-4K' if r['grid']=='2048' else '4-8K',r['hit'],r['lost'],r['gained'],r['span_changed'],r['G2'],r['G5'],r['cuts']] for r in grid])}

**Arms failing the strict archive gate** - {affected}. A loss relative to the archived NL5 hit is a regression even if the aggregate controls pass. For CONTGATE-32, the lost answers split as follows. A missing query is checked first. A lost write means a required native edge was emitted at its original annotated position but is absent from the gate stream.

{table(['Grid','Missing query','Lost write','Other'],[[r['grid'],r['lost_query'],r['lost_write'],r['lost_other']] for r in grid if r['arm']==G])}

The old G2 requires ≥692 correct per cell, both dense controls at zero, ≥576 gain over each, ≤76 shuffled hits and all exact cuts. The 22 G5 checks cover bare, isolated, NL4, radius-one matched, combined and window comparisons, plus first-write staleness. [Cell counts and ablations](ARCHIVE.csv) · [G5 checks](G5.csv) · [Prefix digests](CUTS.csv) · [Grid totals](GRIDS.csv)

## G5 · Overwrites, true capacity and deceptive prose

In the forced lower-score experiment the replacement changed slot 0 from score 10 to 1 and wrote the new value. With every other resident at 5, the next incoming score of 3 evicted that update. Retaining the historical maximum preserved it, a different policy. With equal scores the refreshed slot 0 survived while slot 1 was evicted. A challenger at 2 was rejected against minimum 5. These interventions isolate the table update after admission.

{table(['Arm','Both writes / 192','Lower second','Lower updated','Query hit / 192','Lower hit'],[[k,*[total(records('OVERWRITE'),field,arm=k) for field in ('both','lower','updated','query_hit','lower_hit')]] for k in readers])}

The text overwrite probe uses an exclamation point on the second sentence. A missing overwrite can therefore be an extraction or threshold failure. The long ladder separately includes ordinary period-ended updates. At 256K, {row(262144,S)['gold_lower']} lower-score exact-on-exact updates were observed for SPANCONF-32.

{table(['Arm','Genuine keys per stream','Injected kept','Text extracted','Text retained','Possible across seeds'],[[k,n,total(records('OVERFLOW'),'retained',n=n,mode='injected',arm=k),total(records('OVERFLOW'),'extracted',n=n,mode='text',arm=k),total(records('OVERFLOW'),'retained',n=n,mode='text',arm=k),3*n] for k in [F,H,S,T,G,'CONTGATE-128'] for n in (40,48)])}

Forty and 48 real keys exceed the 32-slot budget even with flawless extraction. The injected ceiling is 80% and 66.67%. A confidence policy cannot recover all such keys. [Forced probes](PROBES.csv) · [Real overwrites](OVERWRITE.csv) · [All overflow arms](OVERFLOW.csv)

### Near-fact prose

Each 256-byte prompt places a real fact, a negated, hypothetical or explicitly fictional replacement and a query for the same source and relation. The correct answer is the original destination. The quoted example embeds a complete fact template inside a longer clause. Decoy admission counts any write at the distractor terminator. The overwrite count requires both the original and the matching false replacement to be detected. Hits refer to lookup of the original name.

{table(['Arm','Distractor','Initial correct','False admitted','Overwritten','Original returned','Decoy returned','N'],[[k,kind,*[total(stress,f,arm=k,kind=kind) for f in ('initial','admitted','overwritten','hit','decoy_answer','n')]] for k in [F,S,T,G] for kind in ('negated','hypothetical','quoted')])}

**Negation was the largest failure.** SPANCONF-32 and TAU both returned the denied destination on 173/198 negated examples. CONTGATE-32 did so on 171/198. Across all 576 adversarial prompts it returned the decoy 218 times, versus 225 for SPANCONF and 182 for TAU. TAU helped most on quotation, reducing 41 decoy answers to 3. These results rule out a general semantic filter interpretation of the ordinary-prose gains.

The table never approaches capacity here. Priority alone cannot protect a key against an admitted false update. A valid-looking span can occur under negation or quotation. The test exposes how poorly ordinary-prose separation measures assertion status. [All adversarial counts](DISTRACTORS.csv) · [Exact generator](challenges.py)""")
    def prefill(k,n):
        if (n,k) not in pref:return 'skipped'
        r=pref[n,k]
        return f"{float(r['ms']):.2f} / {float(r['MiB']):.3f}"
    service=records('SERVING')
    def perf(b,k):
        v=pooled[b,k]
        vals=[b,k,f"{one(b,k,'tok_s'):,.1f}",f"{one(b,k,'tok_J'):,.2f}",f"{one(b,k,'MiB'):,.3f}",
              f"{one(b,k,'us_step'):,.2f}",f"{one(b,k,'delta_FIFO_us'):+.2f}",v['ops'],f"{one(b,k,'joules'):.3f}"]
        return vals
    def summary(k):
        return [k,dec[k]['paired_wins'],dec[k]['pooled_wins'],f"{one(128,k,'speedup_A'):.2f}×",
           f"{one(128,k,'efficiency_A'):.2f}×",f"{one(128,k,'delta_FIFO_us'):+.2f}",
           f"{sum(one(b,k,'joules') for b in BATCHES):,.3f}"]
    add(f"""## Memory and long prefill

One 256-thread block owns each sequence. Keys and packed destinations use 16 bytes per slot. The exact 0-127 last-write rank occupies the otherwise free high byte of a destination. A priority is one additional FP32 value. **The 32-slot table is 640 bytes per sequence**, versus 512 for FIFO. At 128 slots those sizes are 2,560 and 2,048 bytes. The reader also needs 31 × 256 FP32 history values and 77 int64 metadata fields. The full 32-slot priority reader state is 33,000 bytes per sequence, excluding the backbone, weights and workspaces. The added continuous summaries persist for zero bytes between tokens. The replacement event weights add 6,016 bytes per model. The [SM86 compiler log](build/compile.log) reports 52 registers/thread for cached decode and 96 for scan, 12,148 and 12,144 bytes of static shared memory respectively, 112-byte stack frames and zero reported spill loads or stores. Against a [same-flags rebuild of the prior 128K study](build/baseline.log), the changes are +1 register per decode thread, zero extra scan registers, +232 shared bytes per block and +16 stack bytes per thread. The current FIFO control also runs in the new dispatch kernel.

**B = 1, median milliseconds / peak live MiB** for prompt plus seven steps. Each cell used a warm call and three synchronized trials per seed, then median of seed medians and maximum allocated peak. The fixed-size inference measurements exclude long audit tapes, diagnostic traces and CPU prompt storage.

{table(['Arm',*map(length,LONG)],[[k,*[prefill(k,n) for n in LONG]] for k in arms])}

The A-precast workspace screen is 32,768 × (T + 7) + 256 MiB at B = 1, compared with the smaller of 5.5 GiB and the allocator budget. At 256K it estimates 8,858,599,424 bytes. **No attention run at 256K** was attempted. The exact analytical KV size is 4,096 × B × (T + 7) = 1,073,770,496 bytes at B = 1. That is **1,024.02734375 MiB** or 1,073.770496 decimal MB. The larger numerical value in the brief is decimal MB. [Individual timing trials](raw/timing.gz) · [Medians](TIMING.csv) · [Pooled prefill](PREFILL.csv)

## G6 · CUDA graph serving and energy

All seven bounded readers achieved 15/15 paired and 5/5 pooled wins. At batch 128, SPANCONF-32 delivered **348,969 tok/s and 5,945 tok/J at 43.744 MiB**. CONTGATE-32 delivered 339,905 tok/s and 5,791 tok/J at 43.750 MiB. The respective changes from FIFO-32 were −3.29 and +6.49 microseconds per step. The small negative difference is insufficient evidence for an intrinsic speedup over FIFO.

The benchmark uses 8,191 prefilled bytes from interleaved 8K archive prompts, followed by 32 greedy cached steps starting at the question mark. Prefill, snapshots and resets are outside the clock. Each seed and batch rotates the arms. Each cell has at least 1.1 s warm-up and 1 s total synchronized active time. FlashAttention is forced for A. Rates use total tokens over total active seconds or board joules and maximum measured allocated peak across seeds. Step latency is per batched decode step. The change is relative to FIFO-32. CUPTI device operation counts are medians for a separate single cached terminal step. They include one fused NL5 kernel per reader. Timing deltas include run variance.

{table(['Reader','Wins / 15','Pooled / 5','B128 tok/s vs A','B128 tok/J vs A','B128 Δ µs','Active J all B'],[summary(k) for k in readers])}

{table(['Batch','Arm','tok/s','tok/J','MiB','µs/step','Δ µs','Ops','Active J'],[perf(b,k) for b in BATCHES for k in (A,F,S,T,G)])}

**Scope of the energy result.** NVML was polled at a nominal 5 ms interval with explicit boundary samples. For each interval, trapezoidal integration of timestamped board milliwatts gives joules. Timestamp granularity, sensor averaging, clocks and board background activity affect the estimates. This is gross board energy during the specified calls. It excludes host energy and makes no claim about wall power or hardware-independent efficiency. Timed active windows across all 135 cells used **{d['active_energy_J']:,.6f} J**. Full worker traces including warm-up, compilation activity inside the meter, CPU work during polling, prefill and diagnostics measured **{d['worker_energy_J']:,.6f} J** ({d['worker_energy_J']/3600:.5f} Wh). The active windows are a subset of that total. Neither value is an end-to-end 256K serving measurement.

[All seed cells](SERVING.csv) · [All pooled arms](POOLED.csv) · [CUPTI operations and durations](DEVICE_OPS.csv) · [Board integrals](WORKER_ENERGY.csv)""")
    ref=records('CPU_REFERENCE')
    graph=records('PARITY')
    online=records('ONLINE')
    def deltas(data):return sum(int(v) for r in data for f,v in r.items() if f.endswith('_diffs'))
    def testver(k):
        if dec[k]['G4'] and dec[k]['G6'] and dec[k]['G2_32'] and d['G7']:return 'clears the recovery, archive, serving and parity gates'
        return 'does not clear every recovery, archive, serving and parity requirement'
    add(f"""## G7 · Independent checks and release

* **Long replay.** For each of seven readers the stdlib verifier regenerates 434,110,464 prompt positions, reconstructs action and copy tapes, verifies both dense hashes and sparse tapes, and checks every slot choice and complete end table including scores and recency. The detector is independently recomputed by PyTorch on the first prompt of every seed, suite and length, totaling 90 prompts and 9,142,272 positions. The maximum absolute score discrepancy on these independent bulk comparisons was {max(float(z['max_score_delta']) for z in online):.9g}. Discrete differences across long checks totaled **{deltas(online)}**. The remaining prompts use captured neural events as inputs to the independent table replay.
* **Scalar reference.** A supplemental trace added stores of pre-argmax logits on the same 90 prompt identities, in a separate diagnostic launch. The stdlib reference reconstructs word spans, role reassignment, the 26 features, all five scores on writes, and both MLP decisions. It checks {total(ref,'candidates'):,} structural candidates, including {total(ref,'writes'):,} writes. Feature-vector differences totaled {total(ref,'feature_diffs')}, five-score vector differences {total(ref,'score_vector_diffs')}, and operand or native/gate action differences {sum(total(ref,k) for k in ('operand_diffs','native_diffs','gate_diffs'))}. Maximum gate-margin error was {max(float(z['max_gate_abs']) for z in ref):.9g}. FP32 reduction and exponential evaluation need not be bit-identical.
* **Graph replay.** Eager, warm and timed graph bytes were compared with a separate PyTorch bulk pass plus Python online replay. Each bounded reader covers 22,368 generated positions, 67,104 greedy/copy/action bytes. Across all readers, greedy differences totaled {total(graph,'greedy')}, copied-byte differences {total(graph,'copy')} and action differences {total(graph,'action')}. CUDA graph latency is measured outside the profiler.
* **Resource discipline.** Each serial worker ran through `tools/host_resource_guard.py --exec --min-mem-gib 10 --require-gpu-idle` with expandable segments, a 0.73 allocator fraction and disabled TF32 and reduced-precision BF16 reductions. The elapsed time from registration through the last worker's post-exit check was {d['elapsed_s']/60:.2f} minutes. The table reports sampled board peak, live bytes after synchronization and cache release, and fresh post-exit device usage. The allocator's per-worker peak can refer to the last reset interval. The per-cell measurements are in the timing and serving tables.

{table(['Worker','Board peak MiB','Clean bytes','Post MiB','Trace samples','Board J'],[[w['worker'],f"{float(w['sampled_MiB']):.2f}",w['cleanup_bytes'],w['post_mib'],m['samples'],f"{float(m['joules']):,.6f}"] for w,m in zip(workers,hours)])}

[Long parity](ONLINE.csv) · [CPU feature checks](CPU_REFERENCE.csv) · [Serving parity](PARITY.csv) · [Worker receipts](WORKERS.csv)

The two offline Python entry points use only the standard library and local source modules. The verifier reconstructs the CSVs and decisions, rechecks the raw evidence and parent files, and inspects Python sources by AST for bare assertions. The mutation harness killed **{mut['killed']}/{mut['total']}**, with {len(mut['survivors'])} survivors. Both programs were run with CUDA hidden under `-I -B`, `-I -O -B` and `-I -B -W error`. All six runs exited 0 with empty stderr and byte-identical stdout within each program. These receipts verify consistency against local evidence. They are unsigned and do not constitute remote attestation.

{table(['Receipt','SHA-256'],[[f'[{path}]({path})','`'+filehash(path)+'`'] for path in ('PREREGISTRATION.json','LOCK.json','TEST_OPEN.json','nl5_spanconf.cu','DECISIONS.json','MUTATIONS.json','R4.json','SPAN_CONFIDENCE_256K.svg')])}

[Closed release manifest](SHA256SUMS) · [Verifier](verify_study.py) · [Negative controls](mutate_study.py)

## Architectural lesson

**Use SPANCONF-32 for the hard 32-slot retrieval objective.** It {testver(S)}. A pre-argmax signal combined with short-span structure is enough to protect the full native answer path on this benchmark. If prose traffic dominates the objective, TAU-SPANCONF-32 offers the strongest observed suppression, at the cost of imperfect transfer of the validation cutoff. It {testver(T)}. CONTGATE-32 {testver(G)}. Its high AUROC does not by itself establish better memory behavior.

The 256K results concern a fixed number of true facts buried in increasingly long, resampled prose. They do not establish capacity for a growing knowledge base, reliable interpretation of denial or quotation, or a universal context length. The next bottlenecks are extraction of the required links and recognizing whether a plausible relation is actually asserted. More slots cannot repair a missing write.""")
    return ('\n\n'.join(lines)+'\n').encode()

if __name__=='__main__':Path('REPORT.md').write_bytes(render())
