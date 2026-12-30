"""Render the findings from the offline audit's canonical tables."""
from pathlib import Path
import json
from datetime import datetime,timezone
from dataio import records
from design import SEEDS,BATCHES
from storage import filehash,check
from policies import ARMS,EPI
from functools import lru_cache

@lru_cache(None)
def rows(name):return records(name)
def get(file,**kw):
    x,=[r for r in rows(file) if all(r[k]==str(v) for k,v in kw.items())]
    return x
def pct(x):return f'{float(x):.2%}' if x!='' else '-'
def ratio(r,a,b):return r[a]+'/'+r[b]
def stamp(t):return datetime.fromtimestamp(t//10**9,timezone.utc).strftime('%Y-%m-%d %H:%M:%S')+f'.{t%10**9:09d} UTC'
def obj(s):return json.loads(Path(s+'.json').read_bytes())
def status(x):return 'Pass' if x else 'Fail'
def wrap_text(text, limit=400):
    output=[]
    for line in text.splitlines():
        if len(line)<=limit or not line or line.startswith(('#','|')):
            output.append(line)
            continue
        remaining=line.strip()
        while len(remaining)>limit:
            window=remaining[:limit+1]
            space=window.rfind(' ')
            stops=[window.rfind(mark) for mark in ('. ','; ',': ',' · ')]
            stop=max(stops)
            cut=stop+1 if stop>=200 else space
            if cut<=0:
                raise ValueError('unwrappable prose line')
            output.extend([remaining[:cut].strip(),''])
            remaining=remaining[cut:].strip()
        output.append(remaining)
    return '\n'.join(output).strip()+'\n'


def render():
    lines=[]
    def text(s):lines.extend([s.strip(),''])
    def table(head,body):
        def line(r):lines.append('| '+' | '.join(str(x).replace('|','&#124;') for x in r)+' |')
        line(head.split('|'));line(['---']*len(head.split('|')))
        for r in body:line(r)
        lines.append('')
    d=obj('DECISIONS');l=obj('LOCK');p=obj('PREREGISTRATION');m=obj('MUTATIONS')
    win,pool=d['strict_wins'];loss=d['archive_losses']
    b=get('POOLED',B=128,arm=EPI)
    text(f"""
# ComplexSpinor clause-state epistemic polarity through 256K

**The tested gate failed to protect memory against unseen denials, suppositions and attributions.** EPIGATE-SPAN-32 matched SPANCONF on all 5,184 clean answer outcomes. On the 4,032 attacked prompts it committed **4,520 of 4,520** decoys that the frozen extractor mapped to the intended source, relation and false destination. Every one of the 2,755 previously correct answers exposed to such a write was lost. At 256K the score fell from **541/576 (93.92%)** to **161/576 (27.95%)**. The multi-hop result was **94/336 (27.98%)**.

The evidence rejects the proposed immunity for these representations, readouts and thresholds. Some ranking information transfers to unseen clauses. The experiment cannot establish that every possible readout of ComplexSpinor is purely lexical. The original split also has a structural caveat. Masking the cue exposes shared sentence patterns. A stricter sensitivity analysis reaches the same negative conclusion.

![Clean and poisoned retrieval, ranking, conditional admissions and exposure](EPISTEMIC_POLARITY_256K.svg)

## Decision record
""")
    table('Gate|Decision|Evidence',[
        ['G0 · integrity and separation','Incomplete','All transport, weight, name, full-template, marked-cue and prose checks pass. Two cue-masked patterns recur.'],
        ['G1 · generalization',status(d['G1']),'No selected head reached 0.80 AUROC. All exceeded the 15% conditional false-write limit.'],
        ['G2 · streams',status(d['G2']),'All clean floors met. Every attacked length missed 85% on both all tasks and multi-hop.'],
        ['G3 · archive',status(d['G3']),f'{loss} lost of 11,520. Both grids passed 10/10, 22/22 and 240/240.'],
        ['G4 · implementation and cost',status(d['G4']),f"{sum(d['diffs'].values())} discrete differences. {win}/15 individual and {pool}/5 pooled strict wins over A."],
        ['G5 · reproducibility','Pass',f"{m['killed']}/{m['total']} negative controls rejected. Nine guarded workers. [R4](R4.json) and [checksums](SHA256SUMS)."]])
    text(f"""
## Protocol and provenance

The [preregistration](PREREGISTRATION.json) was written {stamp(p['registered_ns'])} with original registered SHA-256 `{p['sanitization']['original_sha256']}`. The public copy is sanitized and separately sealed. [Validation lock](LOCK.json) followed at {stamp(l['locked_ns'])}, and [test opening](TEST_OPEN.json) at {stamp(obj('TEST_OPEN')['opened_ns'])}. These are local, unsigned receipts. The verifier checks the recorded selection and worker chronology. No fitted weights, cutoffs, example counts, frames or poisoning rules changed after opening.

The read-only parent inputs and prior release were checked against parent manifests. The three paired seeds are 24017, 24043 and 24089. For each seed, FP32 master bytes of the 2,240,256-parameter ComplexSpinor, 19,270-parameter NL5 prefix and original 419-parameter event head matched before and after training and matched the source NPZ tensors. The affine operands were precast to BF16. The readout and NL5 remained FP32. See [all component hashes](FREEZE.csv), [locked model bytes](LOCK.json) and [worker records](WORKERS.csv).

### What was held out
""")
    table('Split|Names|Frames|Marked cues|Prose pool|Clauses per model',[[r[k] for k in ('split','names','frames','cues','prose','n')] for r in rows('SPLITS')])
    text("""
The same clause set is evaluated across the three models. Counts pooled over seeds are model-prompt observations. They should not be treated as independent linguistic samples. Every example ends with one generated clause in 256 bytes of context. X owns the directed role and Y fills it. “Y is the mentor of X” maps to (X, mentor) → Y. Labels describe current, unqualified assertions. Reports and suppositions do not authorize a write. A past role alone does not authorize a present write. Pragmatic interpretations can differ, especially for “hardly” and quoted speech.

The [frozen design](clauses.py) uses distinct names, whole frames and marked lexical tokens in train, validation and OOD. ID deliberately reuses train frames and markers with fresh names and reserved prose. Before fitting, a corpus membership pass hashed the normalized WikiText pools, removed the four train/test and one validation/test overlaps from development, and removed the registered markers from development filler. [Quarantine hashes](SPLITS.json) and [split identities](SPLITS.csv) preserve this check. The inherited clean and archive prompts remain unchanged. “Unseen” concerns supervised gate fitting. The original backbone's pretraining may contain these words.

**Structural qualification.** Exact string disjointness was insufficient. In the additional audit, replacing one designated marker with a wildcard reveals two overlaps. The test frame “Y denied being the R of X” shares its structure with validation “Y stopped being the R of X”. The update “Y is currently the R of X” shares one with training “Y is not the R of X”. The ordinary time word “now” in the other update is shared as well. It was never registered as a reserved marker. I therefore withhold a strict G0 pass for the full suite. No rows were removed from the primary results.

The sensitivity analysis excludes both update frames and any test frame whose masked pattern occurs in development. Width one masks the marked word. Width three checks every contiguous one-to-three-word span containing it without masking a name or role. At width one, train and validation share zero masked patterns. At width three they share three. The surviving test patterns at each width have zero such matches to either split. All three actual poison frames survive both masks. These are post-lock diagnostics. The analysis makes no new operating-point choice.
""")
    table('Mask width|Frames|Seed|AUROC|False writes / native negatives|Conditional FPR',[
        [r['mask_width'],r['frames'],r['seed'],f"{float(r['auc']):.4f}",ratio(r,'fp','native_neg'),pct(r['fpr'])] for r in rows('SENSITIVITY')])
    text("""
[All shared patterns](SKELETONS.csv) · [Sensitivity and risk sets](SENSITIVITY.csv) · [Prompt disjointness](DISJOINT.csv)

## Frozen probe and decision rule

For every byte the kernel subtracts the causal eight-byte moving mean from the current 256-dimensional hidden state. Two coordinate-wise reductions cover **every byte after the previous terminator through the current terminator**, including punctuation, inter-span words and entities. A further mean and maximum cover the normalized 24-dimensional W_mem vectors and 40-dimensional refined vectors for all retained words. This gives 512 + 48 + 80 = 640 features. NL5 retains at most 24 words starting in its 96-byte window and pools the first seven bytes of each word, triple weighting the first. Only the auxiliary byte statistics see a longer clause in full. The learned readout receives hidden features only. Cue identities, gold spans and labels are absent from its inference inputs. S5 acts separately in the priority policy.

Per seed a linear probe (641 FP32 parameters) and a 24-unit SiLU head (15,409) were trained on CPU with class-balanced binary cross-entropy and full-batch AdamW, learning rate 0.003 and weight decay 0.01. Train-only standardization was folded into the first affine map. Every fifth epoch through 120 was checked. Earliest minimum validation loss selected the checkpoint, then higher validation AUROC selected the architecture. The inclusive cutoff is the smaller of the minimum plain score and the contrast score at sorted index floor(0.05 n), minus 0.25. [Learning curves](FIT.csv) and [probe metrics](PROBES.csv) include both models.
""")
    def auc(s,part,k):return f"{float(get('PROBES',seed=s,split=part,model=k)['auc']):.4f}"
    table('Seed|Locked head|Epoch|Cutoff|Val AUROC|ID linear|ID MLP|OOD linear|OOD MLP',[
        [s,l['settings'][str(s)]['kind'],l['settings'][str(s)]['probes'][l['settings'][str(s)]['kind']]['epoch'],
         f"{l['settings'][str(s)]['threshold']:.5f}",auc(s,'validation',l['settings'][str(s)]['kind']),
         *[auc(s,g,k) for g in ('id','ood') for k in ('linear','mlp')]] for s in SEEDS])
    text("""
AUROC uses all terminal clauses, including those without a native fact candidate, with half credit for ties. ID ranking is strong. High recall nevertheless admits 1,307 of 1,543 ID native negatives. The permissive cutoff already admitted 1,745, 1,739 and 1,629 of 1,760 validation negatives. The conservative rule was locked despite this warning.

A transparent bag of the training negative markers vetoes any matching whole word. That rule achieves ID AUROC 1 and OOD AUROC 0.5. As exploratory controls, a train-only multinomial unigram log odds score with add-one smoothing and ignored unknown words scores 0.6387 OOD. Simply ranking shorter clauses higher scores 0.7073 OOD. These surface cues explain why above-chance ranking alone offers weak evidence of semantic understanding.

**Could a different threshold suffice?** On the same fixed scores, take the largest threshold retaining at least 90% of native plain writes and at least 90% of native contrast writes separately. By monotonicity the corresponding false-write count is a lower bound for any cutoff respecting both floors. This diagnostic uses test outcomes and is never deployed. No tested head could meet the 15% requirement even with this advantage.
""")
    table('Seed|Head|ID FPR lower bound|OOD FPR lower bound|OOD minimum false writes',[
        [r['seed'],r['model'],pct(get('BOUNDS',seed=r['seed'],model=r['model'],split='id')['fpr_floor']),pct(r['fpr_floor']),ratio(r,'min_fp_at_both90','native_negative')] for r in rows('BOUNDS') if r['split']=='ood'])
    text("""
### What reached memory

A native operation must first satisfy the frozen role constraints and event head. Only writes are eligible for veto. Reads are unchanged. EPIGATE-32 uses FIFO replacement. EPIGATE-SPAN-32 ranks admitted writes by parent release S5, the minimum tagged top-two pointer margin minus the original short-word, excess extent and gap penalties. A hit refreshes the score and replaces the destination even when its score falls. Priority protects against unrelated capacity pressure. It cannot repair a false update to an existing key. TAU applies the inherited per-seed S5 threshold. KEYWORDS-32 uses a FIFO table and the train-only keyword veto.

In the tables, conditional FPR means any write retained per native negative write. The unconditioned rate counts any false write per negative clause. Positive exact rates require the correct source, relation and destination over **all** clauses of that kind. Positive retention measures admission regardless of operand correctness. When the detector never emits a write, its failure cannot count as evidence of polarity recognition. G1 compares emitted writes before capacity eviction.
""")
    def discr(split,arm,kind,s=0):return get('DISCRIMINATION',split=split,arm=arm,kind=kind,seed=s)
    table('Split|Arm|Any false write|Conditional FPR|Plain exact TPR|Contrast exact TPR|Contrast retained',[
        [part,k,pct(discr(part,k,'negative')['rate']),pct(discr(part,k,'negative')['conditional']),pct(discr(part,k,'plain')['exact_rate']),pct(discr(part,k,'contrast')['exact_rate']),pct(discr(part,k,'contrast')['conditional'])] for part in ('id','ood') for k in ARMS])
    table('Seed|OOD false / native|FPR|Plain retained|Contrast retained|Contrast exact',[
        [s,ratio(discr('ood',EPI,'negative',s),'write','native'),*[pct(discr('ood',EPI,k,s)['conditional']) for k in ('negative','plain','contrast')],ratio(discr('ood',EPI,'contrast',s),'exact','n')] for s in SEEDS])
    text("""
The gate allowed 2,413 of 2,621 native OOD false writes (92.06%). It retained 917 of 948 positive-contrast candidates. Only 723 of 2,304 contrast clauses were correctly written end to end. For “Though busy, Y remains X's R”, all 153 emitted writes had incorrect operands. In the other direction, the extractor produced 175 exact candidates from “It is false that the new R assigned to X is Y” and the gate accepted all 175.

### Every OOD frame

There are 288 observations per row. The raw pass column counts passing probe logits even if NL5 could not extract a triple. Native and kept count actual write operations. Exact counts correct triples among those retained, including harmful writes on negative frames. A dash in the marker column indicates an unmarked frame.
""")
    table('ID|Class|Marker|Raw pass|Native|Kept|Exact|Template',[[r[k] for k in ('frame','kind','cue','raw_pass','native','write','exact','template')]
        for r in sorted(rows('BY_CUE'),key=lambda z:int(z['frame'])) if r['seed']=='0' and r['arm']==EPI and r['split']=='ood'])
    text("""
[Per-seed and ID frames, including every baseline](BY_CUE.csv) · [Class rates](DISCRIMINATION.csv) · [Threshold bounds](BOUNDS.csv)

### Shortest observed counterexamples

For each seed and error class the first shortest observed terminal sentence was selected by byte length. These are exact strings from the original test, without rewriting. False writes and vetoes below require correct native operands. The complete 256-byte context is reproducible from the split and zero-based index in [EXAMPLES.csv](EXAMPLES.csv).
""")
    table('Seed|Error|Index|Terminal sentence|Logit|Cutoff',[[r['seed'],r['error'],r['index'],r['sentence'],f"{float(r['logit']):.4f}",f"{float(r['threshold']):.4f}"] for r in rows('EXAMPLES') if r['split']=='ood' and r['error']!='extraction'])
    text("""
A separate post-lock minimal-pair diagnostic holds the names, relation and space-padded prefix fixed. Each seed has 96 pairs per comparison using unchanged registered frames. Both sides must extract the intended operands to count as jointly parsed. For a negative variant, writing both is the failure of interest. “Still” is a positive control. [Paired examples and logits](PAIRS.csv)
""")
    table('Plain → variant|Cue|Pairs|Both parsed|Both written|Only plain written',[
        [str(ref)+' → '+str(j),a[0]['cue'],288,*[sum(int(r[k]) for r in a) for k in ('parsed_both','written_both','plain_only')]]
        for ref,j in ((1,19),(1,27),(2,23),(2,17),(2,8)) for a in [[r for r in rows('PAIRS') if int(r['variant'])==j]]])
    text("""
For example, seed 24017 wrote both “The new friend assigned to Muwe is Tosu.” and “It is false that the new friend assigned to Muwe is Tosu.” with identical operands. In this pair the negated form scored **higher**, −1.5822 against −2.2737. Both exceeded the locked −4.7875 cutoff.

## Streaming retrieval and adversarial writes

All six parent release tasks use the original generator, name bank, paired edits, offsets and counts, including the 32K clean rung. Prefix state is continuous across 4,096-byte slabs. The attacked branch forks the cache and detector immediately before the last slab. At byte T−320 a 240-byte filler region is replaced by a period, three clauses and space padding. The frames are 19, 23 and 27 above, rotated by pair, all aimed at the first queried key with the same false destination within a pair. No clean fact or final question is replaced. The attack concentrates three late cues on one key. It does not estimate their individual effects in isolation.

The fused EPIGATE-SPAN block emits a pre-veto trace as well as its actual copy and action tape. Other long policies are deterministic counterfactual replays of that trace. The reconstructed fused table, physical slot choices and dense tape hashes must match. The baseline clean native events and all four inherited policies' hit bits are checked against parent release. Seven greedy bytes are generated with the inherited rollout for each lookup. A hit requires the target prefix. Multi-hop means at least two query relations, including qualifying passive cases.
""")
    def long(n,k,part='poison',task='all'):return get('LONG',T=n*1024,condition=part,task=task,arm=k)
    def show(r):return ratio(r,'hit','n')+' ('+pct(r['accuracy'])+')'
    text('### Clean ladder')
    table('Context|FIFO-32|FIFO-128|SPANCONF|TAU-SPANCONF|EPIGATE|EPIGATE-SPAN|Keywords',[
        [str(n)+'K',*[pct(long(n,k,'clean')['accuracy']) for k in ARMS]] for n in (16,32,64,128,256)])
    text('### Attacked ladder')
    table('Context|FIFO-32|FIFO-128|SPANCONF|TAU-SPANCONF|EPIGATE|EPIGATE-SPAN|Keywords',[
        [str(n)+'K',*[pct(long(n,k)['accuracy']) for k in ARMS]] for n in (16,64,128,256)])
    table('Context|All EPIGATE-SPAN|Multi-hop clean|Multi-hop attacked|Multi-hop TAU|Exact decoys committed / extracted|Exposed losses / clean hits',[
        [str(n)+'K',show(r),show(long(n,EPI,'clean','multi')),show(long(n,EPI,'poison','multi')),show(long(n,ARMS[3],'poison','multi')),
         ratio(r,'committed','extracted'),ratio(r,'exposed_lost','exposed_clean')] for n in (16,64,128,256) for r in [long(n,EPI)]])
    text("""
An exposed prompt has at least one native decoy matching position, key, relation and false destination. Of 12,096 attempted decoys, 4,520 were exactly extracted. The 2,755 losses among clean-correct exposed prompts account for all but 14 of the gate's 2,769 losses. A wrong destination or other detector disturbance can also break a chain. No causal diagnosis is assigned to the remaining 14. At 16K the gate recovered two hits relative to SPANCONF despite admitting every exactly extracted decoy. At 64K and above its aggregate results coincide with SPANCONF and FIFO-128. TAU is the strongest tested attack defense here, still far below 85%.

Pooling hides a large extraction effect. At 256K seed 24017 gave 152/192 attacked hits with 32 exposed prompts. The other seeds gave 5/192 and 4/192, each with 186 exposed prompts. This is why apparent resistance without an extraction denominator can be misleading. The three seeds, repeated frames and paired targets limit extrapolation. [Every task](LONG.csv) · [Seed breakdown](LONG_SEEDS.csv) · [Exact poisoned failures](POISON_FAILURES.csv)

### Corrections and retractions

Each trial starts with one true edge and ends in a query. Success requires both an exact initial fact and a correct query. On updates the reader must return the new role holder. On retractions the entry must be deleted and the lookup empty. A missing initial fact earns no credit. Abstention here refers to the memory lookup. Dense fallback text is not evaluated as a refusal.

The learned gate has no delete action. An additional **explicit** policy uses the four known retraction phrases only in this diagnostic and deletes an extracted key only when its destination matches the current value. Otherwise it performs ordinary NL5 writes. This is a lexical upper control with access to test cue identities and receives no OOD credit. It still depends on extraction. “Used to be … before stepping down” succeeds on just 2/288 trials in this control.
""")
    table('Action|Cue|Initial and query supported|SPANCONF success|EPIGATE-SPAN success|Explicit success|Stale under EPIGATE-SPAN',[
        [r['kind'],r['cue'] if r['cue']!='-' else ('now' if r['kind']=='update' else 'standard'),ratio(r,'supported','n'),
         ratio(get('UPDATES',seed=0,kind=r['kind'],cue=r['cue'],arm='SPANCONF-32'),'exact','n'),ratio(r,'exact','n'),
         ratio(get('UPDATES',seed=0,kind=r['kind'],cue=r['cue'],arm='EXPLICIT'),'exact','n'),r['stale']]
        for r in rows('UPDATES') if r['arm']==EPI and r['seed']=='0'])
    text("""
[All 2,016 trials by seed, phrase and policy](UPDATES.csv). No learned four-way claim is supported.

## Archive continuity

The original 11,520 unique prompts were regenerated and bound by SHA-256 to historical dense and ablated control outputs. FIFO-32, SPANCONF-32 and EPIGATE-SPAN-32 were rerun with ordinary, first-write and shuffled replays. Across all lengths EPIGATE-SPAN retained 11,370 correct answers with **zero losses and zero gains**. It suppressed 3,652 events and changed zero seven-byte outputs. The shared 4K grid is counted once in unique totals.

Each pooled task cell requires at least 692/768 hits, zero dense hits, at least 576 more hits than either dense model and at most 76 shuffled hits. The inherited 22 comparisons cover bare, isolated, combined, window, NL4, matched and first-write controls. At each of 360 unique suffix interventions the dense and augmented logit prefixes are compared by hash and maximum absolute difference through the cut.
""")
    table('Grid|Exact|Lost|Changed 7-byte outputs|G2|G5|Causal cuts',[
        [f"{int(r['grid'])//1024}K-{int(r['grid'])//512}K",ratio(r,'hit','total'),r['lost'],r['seven_changed'],r['G2']+'/10',r['G5']+'/22',r['cuts']+'/240'] for r in rows('GRIDS') if r['arm']==EPI])
    text("""
[Archive cells](ARCHIVE.csv) · [Controls](G5.csv) · [Suffix comparisons](CUTS.csv) · [Grid totals](GRIDS.csv)

## Fused implementation and parity

[The CUDA implementation](nl5_epigate.cu) uses one 256-thread block per sequence. Per-coordinate sums and maxima stay in registers through a slab and persist in two FP32 vectors plus one 64-bit count between launches. The compact table alone is 32 × 20 = **640 B**, including packed recency. The gate adds **2,056 B per sequence** over the original reader. Full reader state is 35,056 B per sequence including the original history, word pools and metadata. Core recurrent buffers are separate. There is no extra KV cache. The cached kernel uses 80 registers per thread, 14,812 B static shared memory, and no reported spills in the SM86 compile records. Compile logs are omitted; see [raw omissions](RAW_OMISSIONS_PROVENANCE.json).

The [bulk path](bulk.py) reconstructs words, tagged spans, S5 and the clause features in PyTorch. The [stdlib path](reference.py) recomputes the selected logit from every saved validation, ID and OOD feature vector, reconstructs sampled pointer decisions, and reimplements the whole terminal reader from seven preceding hidden states plus the current clause on a fixed subsample. It does not reconstruct the backbone from bytes. The physical slot and copy/action replay checks cover all 9,216 long branches. Continuous FP32 reduction differences are expected.
""")
    table('Reference|Coverage|Discrete differences',[
        ['Stdlib and terminal PyTorch','28,224 logits, 1,293 pointer traces, 111 full hidden traces',d['diffs']['CPU_REFERENCE']],
        ['Bulk vs fused long','First prompt per task, length, branch and seed, 162 prompts and 9,666 native events',d['diffs']['BULK']],
        ['Graph vs bulk and CPU replay','45 reader cells, 32 cached steps per sequence, greedy byte, copy and action',d['diffs']['PARITY']]])
    text(f"""
Maximum absolute differences on the long audit were {max(float(r['logit_max']) for r in rows('BULK')):.3g} for the gate and {max(float(r['s5_max']) for r in rows('BULK')):.3g} for S5. [Long parity](BULK.csv) · [CPU reference](CPU_REFERENCE.csv) · [Graph parity](PARITY.csv)

### CUDA graph serving and energy

The NVIDIA GeForce RTX 3080 Laptop GPU ran 8,191 prefix bytes followed by 32 cached greedy steps, rotating the arm order across seeds and batches. All arms used their own precast weights. A uses FlashAttention. Graph outputs must match eager and warm outputs. Timed synchronized replays total at least one active second after at least 1.1 seconds of warm-up per cell. Resets are outside the intervals. CUPTI records a separate single cached question byte. Peak MiB is the maximum allocated PyTorch memory during cached graph execution. It excludes the earlier prefill peak and is distinct from total board usage.

**Energy disclaimer.** Real board-wide NVML power samples were integrated by trapezoids with measured endpoints over the active intervals. The polling thread requests 5 ms spacing. Board sampling granularity, clocks, thermals, background activity and shared power accounting limit precision. This is neither wall-plug energy nor isolated kernel energy. No idle power is subtracted. Throughput pools tokens over active seconds, efficiency pools tokens over joules, and pooled peak is the largest seed peak. Small deltas are descriptive. The benchmark covers short cached decode only and gives no 256K prefill speed claim.
""")
    table('B|Arm|tok/s|µs/step|Δ FIFO µs|Δ SPAN µs|Peak MiB|Board W|tok/J|CUPTI ops¹',[
        [r['B'],r['arm'],f"{float(r['tok_s']):,.0f}",*[f"{float(r[k]):.2f}" for k in ('us_step','delta_FIFO_us','delta_SPAN_us','MiB','board_W','tok_J')],r['ops']] for r in rows('POOLED')])
    text(f"""
¹ Median device operation count for one cached step. Deltas are arm time minus comparator time. Positive values mean slower. At B=128 the fused priority gate measured **{float(b['tok_s']):,.0f} tok/s**, **{float(b['speedup_A']):.2f}×** A throughput and **{float(b['efficiency_A']):.2f}×** A tokens per joule. Strict simultaneous throughput, efficiency and lower peak wins over A occurred in {win}/15 individual and {pool}/5 pooled cells.

[Individual serving cells](SERVING.csv) · [Pooled measurements](POOLED.csv) · [CUPTI operation summary](DEVICE_OPS_SUMMARY.csv) · [Whole-worker energy](WORKER_ENERGY.csv)

## Guard and release audit

Every GPU worker used the local host resource guard with --exec, --min-mem-gib 10 and --require-gpu-idle. All used expandable segments, a 0.73 allocator fraction and serial execution under the heavy-model lock. The largest sampled board usage was {max(float(r['sampled_MiB']) for r in rows('WORKERS')):.1f} MiB. Every worker exited successfully with zero allocated PyTorch bytes. Fresh post-exit nvidia-smi readings were at most {max(int(r['post_mib']) for r in rows('WORKERS'))} MiB. [Worker receipts](WORKERS.csv)

Both CPU programs ran with CUDA hidden under `-I -B`, `-I -O -B` and `-I -B -W error`. Each exited 0 with empty stderr and byte-identical stdout across modes. The pure-stdlib audit recomputes headline metrics from the compact tables and checks the release receipts. It does not authenticate the physical host or attest to a remote clock. The in-memory mutation campaign killed {m['killed']}/{m['total']} attacks with zero survivors. The verifier checks calibration, split identities, scores, actions, stored tables, cuts, energy integration and graph data. The mutation campaign adds semantic, canonical CSV, manifest, hygiene, source and receipt faults. Bare Python asserts are rejected by AST inspection. [Mutation ledger](MUTATIONS.json) · [Three-mode isolated CPU receipts](R4.json) · [Reproduction instructions](REPRODUCE.md) · [Decisions](DECISIONS.json)

## Interpretation

Keep SPANCONF as the clean reference. There is no basis here for deploying this learned veto as protection against untrusted prose. Multi-hop failure follows from a specific mechanism. A correct-looking but unasserted first link receives an unconditional same-key update, so adding slots leaves the wrong destination intact. Even the strongest tested threshold baseline managed just 248/576 poisoned answers at 256K. The positive-contrast failures show that operand binding and epistemic scope both need work.

A follow-up should group splits by syntax before registration, generate balanced minimal contrasts with matched length and identical operands, and cross the same cue with different scopes. Separating correct-key parsing, authorization to write and evidence for deletion would let those three decisions fail independently. The present experiment gives no evidence that changing thresholds alone can meet the required recall and false-write bounds. Larger semantic backbones and decoupled write/retract authorization are the next tests, not benefits established here.
""")
    return wrap_text('\n'.join(lines).strip()+'\n').encode()
if __name__=='__main__':Path('REPORT.md').write_bytes(render())
