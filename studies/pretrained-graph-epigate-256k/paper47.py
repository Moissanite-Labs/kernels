"""Interpretation of this run, with tables read directly from the audited captures."""
from pathlib import Path
from collections import Counter
import csv,statistics,json
def rows(f,**where):
    with open(f+'.csv',newline='') as fp:return [r for r in csv.DictReader(fp) if all(r[k]==str(v) for k,v in where.items())]
def one(f,**where):
    r,=rows(f,**where);return r
def pct(x):return f'{100*float(x):.2f}%'
def num(x):return f'{float(x):.4f}'
def tab(cols,items):
    return '\n'.join(['| '+' | '.join(cols.split('/'))+' |','| '+' | '.join(['---']*(cols.count('/')+1))+' |']+['| '+' | '.join(map(str,r))+' |' for r in items])
def short(t):return str(int(t)//1024)+'K'
def report():
    g=one('POOLED',model='smol',split='ood',method='gate')
    chosen=rows('LAYERS',selected=1,split='ood')
    methods=rows('POOLED',model='smol',split='ood')
    summary=[r for r in rows('POOLED') if r['method']=='gate']
    a=rows('SHARED',seed=0,task='all',method='GATE')
    shared=[]
    for r in a:
        k=dict(seed=0,task='all',length=r['length'],condition=r['condition'])
        v=[one('SHARED',method=m,**k) for m in ['FIFO','SPAN','STUDY44','GATE']]
        multi=one('SHARED',method='GATE',**dict(k,task='multi'))
        shared.append([short(r['length']),r['condition'],r['n'],*[pct(z['accuracy']) for z in v],pct(multi['accuracy']),r['gain'],r['loss']])
    intro=f"""# STUDY-47-GPU | Frozen language models and 32-slot graph memory

**The new gate protected the historical graph against all three tested attacks. The fully learned system failed the retrieval target.** On 256K-byte prompts, changing the gate with STUDY-44’s extractor fixed raised poisoned accuracy from **161/576 to 533/576**. Clean accuracy moved from 541/576 to 535/576. With a learned SmolLM2 pointer, clean and poisoned 256K-token retrieval both fell to **15/72**. The frozen SmolLM2 gate ranked novel assertions well, with **{num(g['auc'])} AUROC**. At the locked operating points it lost too many positive contrasts and missed too many retractions.

The historical result shows that the ledger can retain the correct answer under these attacks when supplied with appropriate write decisions. It supports a contribution from the learned representations and readout. The intervention changed the backbone, tokenization, clause context, training frames, number of classes and selection protocol together. The experiment cannot isolate parameter count, English pretraining or architecture as the sole cause.

![Layer probes, paired retrieval, independent streams and CUDA peak allocation](PRETRAINED_GRAPH_EPIGATE_256K.svg)

K means 1,024. Shared replay lengths count bytes. The independent streams and hardware tests count actual SmolLM2 BPE tokens. All accuracy denominators include failures to extract, except where a conditional rate is explicitly labeled.

## G0 · Seals, splits and limits of the holdout

[Preregistration](PREREGISTRATION.json) preceded the first guarded fit. The [lock](LOCK.json) binds every model/seed choice, validation logits, head weights and thresholds. [Opening receipt](TEST_OPEN.json) preceded all new ID/OOD scoring. The three SHA-256 values in chronological order are

```
{chr(10).join(Path(k+'.sha256').read_text().strip() for k in ['PREREGISTRATION','LOCK','TEST_OPEN'])}
```

The historical grammar was available during design. Structural quarantine used that grammar and corpus membership before fitting. Test instances and test predictions were held back. These are local timestamped hashes without external attestation. The split is held out from the fitted heads. We cannot audit the pretraining corpora for overlap.

{tab('Axis/Train/Validation/Held out/Intersections with held out',[[r['axis'],r['n'],s['n'],r['m'],'0 and 0'] for r,s in zip(rows('SPLITS',part='train'),rows('SPLITS',part='validation')) if r['axis'] not in ('text','cues')])}

Marked cue checks compare each side against **all words** in opposite templates. The 45 training and 20 validation cues have zero matches in OOD templates. The 37 OOD cues have zero matches in development templates. Normalization lowercases and joins alphabetic runs. Width one replaces the marked word. Width three enumerates every contiguous one- to three-word span containing it without masking X, Y or R. Unmarked frames undergo masking at every eligible position. The checks include query templates. This establishes separation under the stated representation, which does not rule out shared grammatical constructions or subwords. [Set sizes and digests](SPLITS.csv) · [Generator](design47.py) · [Independent token counts](TOKEN_AUDIT.csv)

The three seeds 24017, 24043 and 24089 use independently sampled triples, disjoint generated names and separate fits. The frame partitions and WikiText pools are shared across seeds. They give three sampling replicates of one syntax split. Each fit uses 1,824 training clauses, 720 validation clauses, 456 new-name ID clauses with training syntax, 912 primary OOD clauses from 38 frames, and 1,536 additional matched clauses. Within a seed, names are disjoint between these partitions except that the two OOD banks draw from the same OOD pool. Generated examples reuse frames, so treating every clause or prompt as an independent syntax trial would overstate precision.

Both local checkpoints ran in BF16 with gradient tracking disabled on every backbone parameter. SmolLM2 has 361,821,120 unique parameters and Qwen2.5 has 494,032,768. [FREEZE.csv](FREEZE.csv) compares each worker’s before/after tensor hashes with independent reads of local safetensors. The two digests are

```
SmolLM2   d382710e5cdc411990683b04ff997991224c41f1121ad7514ed5429430930bbf
Qwen2.5   15f0599b8982861ac015073d3a9a88d4f02d35c41267df48d4d0183a67367b09
```

## G1 · Strong ranking, unreliable decisions

Every block output before the model’s final normalization supplied a last-token or mean-pooled vector. The Smol linear head has 961 parameters per class. Its alternative is a 32-unit ReLU MLP with 30,851 total parameters. Each head used train-only channel scaling and 32 full-batch AdamW updates. The assertion score is the assertion logit minus the larger other logit. Validation sets the highest inclusive cutoff retaining 95% of plain and 90% of contrast examples. Among remaining clauses a second cutoff on retraction minus non-assertion logits maximizes validation retraction F1. Validation AUROC plus F1 minus false-positive rate chooses the head. The negative population here includes negation, hypothetical, attribution and counterfactual. Updates are positive. RETRACT is its own class, excluded from binary rankings and evaluated against all classes for F1.

{tab('Model/Seed/Block/Readout/Assert cutoff/Delete cutoff/Val AUC/OOD AUC/Plain/Contrast/N → A/R F1',[[r['model'],r['seed'],r['layer'],r['head'],num(r['a']),num(r['d']),num(r['val_auc']),num(r['auc']),pct(r['plain']),pct(r['contrast']),pct(r['fpr']),num(r['f1'])] for r in chosen])}

Averaging over seeds and both pooling methods, Smol linear/MLP OOD AUROC rose from 0.730/0.761 at block 0 to 0.947/0.958 at block 8 and 0.971/0.980 at block 20, ending at 0.948/0.950 at block 31. The full post-lock depth curve is descriptive. No result below uses an OOD-selected operating point. [Validation grid](VALIDATION.csv) · [ID and OOD by layer](LAYERS.csv)

{tab('Model/Bank/n/AUROC/AP/Plain/Contrast/N → A/R recall/R F1/Delete plain/Delete update',[[r['model'],r['split'],r['n'],num(r['auc']),num(r['auprc']),pct(r['plain']),pct(r['contrast']),pct(r['fpr']),pct(r['recall']),num(r['f1']),pct(r['del_plain']),pct(r['del_update'])] for r in summary])}

AUROC and average precision (stepwise AUPRC, grouped ties) are means across seeds. Operating rates pool counts. Plain and contrast columns denote gate acceptance. N → A counts assertions among all NON_ASSERT clauses. On primary Smol OOD that is **112/1,224**. Conditioning on the learned pointer emitting a write proposal yields **87/707 = 12.31%**, above the 10% ceiling. Only 486/576 positive contrasts were accepted. Of 288 retractions, 177 triggered RETRACT, 104 were vetoed and seven became assertions. Two plain assertions were classified as deletions. All 144 updates were authorized. The second backbone replicated high ranking and weak contrast recall. Neither met the joint G1 test.

### Surface controls and matched interventions

{tab('Smol method/OOD AUC/OOD AP/ID AUC/Matched AUC/Conditional OOD FPR/Exact octets',[[r['method'],num(r['auc']),num(r['auprc']),num(one('POOLED',model='smol',split='id',method=r['method'])['auc']),num(one('POOLED',model='smol',split='matched',method=r['method'])['auc']),pct(r['conditional']),one('MATCHED',model='smol',bank='both',method=r['method'])['exact']+'/576'] for r in methods])}

Length uses negative character or token count as the assertion logit and the opposite as the deletion logit. Multinomial word counts and Bernoulli word-presence log odds use training text only with add-one smoothing. All use the same validation cutoff rule. The historical ComplexSpinor experiment reported AUROC 0.6283–0.7658 and conditional FPR 92.06%. Its binary label mix and extractor differ. Only the long-stream comparison below fixes native operands.

Each octet fixes X, Y, R and a carrier sentence and substitutes the predicate across all eight classes. One bank has exactly matched character length and the other varies by at most two. Both tokenizers vary by at most one token within each group. For Smol, 1,647/2,304 plain versus negative pairs, 1,915/2,304 contrast versus negative pairs and 420/576 retraction versus update pairs got **both** actions right. All eight were correct in 202/576 groups (Qwen 357/576). Strong rank separation thus coexists with errors at fixed cutoffs. The bank contains two carrier patterns, and residual length signals remain measurable. [Individual groups](PAIRS.csv) · [Pair summary](MATCHED.csv) · [All operating points](METRICS.csv)

### Error anatomy

{tab('Smol OOD category/n/ASSERT/NON_ASSERT/RETRACT/Correct',[[r[k] for k in ['kind','n','write','veto','delete','correct']] for r in rows('CATEGORIES',model='smol',split='ood')])}

The double-negative positive contrast failed 72/72 times. The fantasy counterfactual alone contributed 47 false writes. No hypothetical in the primary bank was asserted. The following are actual short failures, with the first wrong prediction of minimum character length per displayed frame.

{tab('Category/Cue/Errors per 72/Prediction/Example',[[r['kind'],r['cue'],72-int(r['correct']),r['predicted'],r['example']] for r in rows('CUES',model='smol',split='ood') if r['example']])}

[CUES.csv](CUES.csv) includes zero-error frames, the matched bank and Qwen. [BY_CUE.csv](BY_CUE.csv) includes seed-specific operands and counterexamples. [PREDICTIONS.csv](PREDICTIONS.csv) records scores, labels, predictions and proposed triples. Cue names identify frames, without implying the isolated word caused the error.

## G2a · Same historical extractor, new authorization

All 5,184 clean prompts, including the historical 32K-only clean cell, and all 4,032 attacked prompts were regenerated and matched to STUDY-44 SHA-256 records. Its frozen pre-veto events provide the operands, offsets, queries and S5 margins. Smol saw only the current clause through the trigger. The recomputed graph returns a copied span. The old arm uses archived emitted answers, whose aggregate hit counts agree with lookup counts. This comparison does not rerun the historical language model or credit a fallback generation to the new arm.

{tab('Bytes/Branch/n/FIFO/Span/Old gate/New gate/New multi/Gained/Lost',shared)}

Gained and lost are paired against the old gate. Every extracted intended decoy received NON_ASSERT, covering 2,470 “false”, 1,590 “assume” and 460 “wrote” events. Of 12,096 inserted decoys, 4,520 were mapped to the intended triple by the original extractor. The result cannot establish rejection of all inserted text. At 256K the strict multi-hop score rose from 94/336 to 302/336, above 85% and one answer short of 90%. Clean and attacked branches can differ even with every intended decoy vetoed because the replacement also changes filler and other native events. [All tasks and seeds](SHARED.csv) · [Per-prompt answers](SHARED_OUTPUTS.csv) · [Decoy accounting](DECOYS.csv)

"""
    return intro+remaining()
def systems():
    v=rows('SERVING')
    perf=[[r['mode'],short(r['tokens']),*[f"{float(r[k]):,.2f}" for k in ['allocated_MiB','board_MiB','tok_s','us_tok','watts','tok_J','J_prompt']]] for r in sorted(v,key=lambda r:(['FULL','LOCAL','ROLL','GATE'].index(r['mode']),int(r['tokens'])))]
    over=rows('OVERHEAD')
    with open('MUTATIONS.json') as fp:mutations=json.load(fp)['count']
    diffs=sum(int(r['slot_read_diffs']) for r in rows('LIVE'))
    raw=sum(int(r['raw_diffs']) for r in rows('LIVE'))
    gates=sum(int(r['operand_gate_diffs']) for r in rows('LIVE'))
    return f"""## G3 · What fits and what it costs

**Full attention succeeded at 112,236 tokens and failed at 112,237**, including a repeat of both endpoints in the same worker. The 8,192 MiB RTX 3080 Laptop GPU used BF16, batch one, native grouped-query attention and the PyTorch Flash SDPA backend. The first failed doubling step was 131,072. Binary search narrowed that interval. The last successful repeat took 33.60 s and peaked at 7,569.58 MiB allocated. The first failure requested an additional 550 MiB. Model dimensions imply 2 × 32 × 5 × 64 × 2 = 40,960 bytes of KV per input token. At 256K this alone would be 10 GiB. Activations, CUDA context, weights, workspace and allocator behavior also matter. This boundary applies to this single-pass implementation, specific environment and allocator state. The checkpoint config specifies only 8,192 positions. Successful longer runs extrapolate RoPE. They do not demonstrate valid long-context semantics. [Full search record](OOM.csv)

The growing input is a common token sequence made from a fixed WikiText and synthetic-clause workload. FULL retains the whole KV cache and evaluates one final vocabulary projection. LOCAL runs all blocks on independent closed clauses in groups of at most 96. GATE adds the locked seed-24017 pointer and gate and a serial GPU graph scan to the same LOCAL execution. ROLL is a separate overlapping-window encoder with W = 256 and stride 128, batched in groups up to 64. Its new half-windows have 128–255 prior tokens after warmup. It is not a token-at-a-time KV eviction kernel. All bounded paths discard attention state between windows. The table measures synchronized prefill/encoding on pretokenized host inputs including transfers and graph updates. It excludes tokenization, input generation and answer decoding. The bounded paths omit vocabulary projection. Comparisons therefore depend on the work each path performs.

{tab('Path/Tokens/Alloc MiB/Board MiB/tok per s/µs per tok/W/tok per J/J per prompt',perf)}

**Power is board-wide NVML telemetry.** The logger integrates observed milliwatts by the trapezoidal rule between synchronized endpoints, sampling about every 5 ms. No process attribution, idle subtraction, whole-system energy or thermodynamic inference is intended. Sampled board memory can miss short peaks. Allocation peaks use PyTorch’s counter. Short-run power can lag load changes, notably the first 2K full run and the first 4K local run. Measurements repeated until at least one second total for short grid points. Most long rows have one timed pass. The apparent negative overhead at 256K is consistent with timing noise.

{tab('Tokens/Gate vs local time/Gate vs local allocated/Gate vs rolling time',[[short(r['tokens']),*[f"{float(r[k]):+.3f}%" for k in ['wall_pct','memory_pct','vs_roll_pct']]] for r in over])}

The graph overhead is under 5% against the identical clause encoder in this run. **The comparison against ROLL misses 5%** at every length. Different padding, batch geometry and stride confound that comparison. Peak GATE allocation rose from 782.17 MiB at 4K to 824.73 MiB at 16K, then remained unchanged through 256K. A small prompt did not fill the largest padded batch. The bounded path has fixed caps on model workspace, clause features, event batch and ledger independent of stream length. The 640-byte figure covers the mutable ledger only. The trained pointer and gate, standardization, allocator rounding and scratch are extra. Offline prompt materialization, feature collection and replay logs are not constant host memory. [Timings and raw denominators](SERVING.csv) · [Overheads](OVERHEAD.csv)

## G4 · Counterfactual prefixes and independent replay

The byte trigger closes on period, exclamation, question mark or newline. The encoder sees the completed clause including its trigger, with outer horizontal spaces removed and no next-clause token. The bounded byte reader retains at most a 2,048-byte unfinished suffix. All evaluation clauses fit the 256-token cap. The implementation rejects oversized encoded clauses. Claims cover these finite streams. Batching may delay when a result becomes available.

Across 240 interventions, including cuts inside unfinished clauses, 942 completed prefix events had **zero bit differences** in packed operands, margins, decisions, slots and reads. Every changed suffix produced at least one different event. The original-side reference recomputed all 1,920 gate decisions from saved pooled features and independently decoded tag logits, including 48 full pointer reconstructions from word hidden states. Both sides supplied 3,840 ledger steps with 48 successful deletes. The independent Python implementation uses a dictionary, absolute ordering and explicit slot allocation. It reuses exported S5 priorities. The gate’s maximum logit discrepancy was below 0.000032 and the independent tagger’s below 0.000006. No discrete action, slot, read or packed terminal table differed. [Cuts](CUTS.csv) · [Replay](PARITY.csv)

As a supplementary check, one four-hop trial per length (seed 24017, index 3) was re-encoded directly from bytes at fixed padded width 96 with a common prefix and all five branch tails. Relative to memoized evaluation, there were {raw} raw record differences, {gates} discrete operand/gate differences and {diffs} slot/read differences across the 20 comparisons. Across 118,791 clause observations, counting common prefixes once per branch, every one of the 321 discrete differences was an unused gate classification on a clause with no proposed event. All argument triples agreed. The remaining 173 differences concerned priority bits. These checks do not imply numerical invariance under different BF16 batch shapes. All 20 terminal reads were empty in this four-hop subset. This post-lock diagnostic does not replace the primary grid. A separate transition stress suite exercised full capacity, ties, rejection, overwrite, reads and deletion for 49,152 synthetic policy steps. These controls are excluded from retrieval accuracy. [Live checks](LIVE.csv) · [Pressure](PRESSURE.csv) · [All captured long tables](STREAM_PARITY.csv)

## G5 · Integrity and reproduction

All 11 completed GPU workers used the offline GPU environment under the serial resource guard, a 9 GiB host minimum, idle-GPU preflight and expandable CUDA segments. Each reported zero allocated bytes after cleanup and at most 5 MiB on a fresh post-exit query. The intentional full-prefill OOMs were caught inside their worker.

**G5 has one exception across all attempts.** The launcher for the first supplementary live replay exited with status 143. The worker’s partial receipt reported 724,004,352 allocated bytes during cleanup and no successful completion flag. The process exited and fresh nvidia-smi showed 2 MiB before a guarded rerun. The interrupted attempt is excluded from the analyses. Its receipts are preserved in [build](build/interrupted.live_check.run.json), including the [fresh reading](build/interrupted.observed_mib). No blanket zero-allocation claim across every attempt is warranted. The launch script also rejected the original alphanumeric stage name before starting the hybrid job. The same job ran with an accepted name. [Worker receipts](WORKERS.csv) · [Frozen weights](FREEZE.csv)

The isolated system-Python verifier reconstructs inputs, split signatures, checkpoint digests, validation selection, primary tables, shared native tapes, graph states, CPU feature replay, figure and energy integrals. It cannot recreate physical telemetry or prove the absence of all possible leaks. The [mutation inventory](MUTATIONS.json) records {mutations} distinct killed cases and zero survivors. Cases include chronology, selected heads and cutoffs, injected overlaps, worker state, table fields, row structure and manifest corruption. CSV cases compare against regenerated records independently of checksums. The scripts contain no bare assertions. [R4 receipts](R4.json) cover normal isolated, optimized and warnings-as-errors runs with CUDA hidden. [Reproduction](REPRODUCE.md) · [Release checksums](SHA256SUMS)

The brief labels its range G0–G6 but specifies tests through G5. No additional G6 criterion was defined or scored.
"""
def remaining():
    a=[]
    for t in [16384,65536,131072,262144]:
        def rate(m,b,g='all'):
            return pct(one('E2E',seed=0,length=t,condition=b,task=g,method=m)['accuracy'])
        a.append([short(t),rate('FIFO','clean'),rate('SPAN','clean'),rate('SPAN','poison'),rate('GATE','clean'),rate('GATE','poison'),rate('GATE','poison','multi'),rate('GATE','diverse'),rate('GATE','diverse','multi')])
    edits=rows('EDITS',method='GATE')
    return f"""## G2b · Independent token streams with a learned reader

**The dominant failure was extracting facts.** Of 288 clean queries, 72 returned the correct name. At the first broken link in each of the other 216 paths, the pointer missed or misread 215 facts and the gate rejected one correct proposal. Query parsing was correct in all 288 cases. For example, the gate authorized “For Joruj, Gafat now serves as a friend.” The tagger emitted no valid triple. The query could not recover that edge. [First missing edge per failed query](FIRST_MISS.csv)

These streams use 24 trials per seed and length, with 16 true facts and 1–4 hops. The earliest edge ends at token 96 and the rest are interleaved with held-out WikiText. A shared prefix ends 224 tokens before the query end. Five tails give a clean condition, three same-key STUDY-44 attacks, three varied non-assertions, a retraction of the final required edge, or an update to that edge. Filler compensates for length. Each primary condition has 72 queries per length, including 54 strict multi-hop queries. Cases across lengths are independent draws. Their variation is not a clean estimate of degradation with length.

The learned pointer sees the last subtoken of each alphabetic span at block 8. A 64-coordinate projection and centered five-word context produce six logits per word for background, two entity roles and three relations. The training set adds 720 generated questions and 1,000 training prose negatives per seed. Its decoder allows up to 24 words and seven ASCII bytes per name. It resolves two entity candidates by their relative source/destination scores. A write requires two roles and one relation. A query requires one source and one to four relation tags, read in reverse textual order. No test vocabulary, template, cue or gold operand enters that decoder. This is a constrained relation language with an exact copied-name answer.

SPANCONF uses the minimum top-two tagged span margin, subtracting half a point per excess extent byte beyond 48 or gap byte beyond 24, and three points per shortfall below four bytes per tagged span. Existing keys overwrite. A new full-table key competes against the lowest score, with older entries losing ties. A learned RETRACT removes the matching source/relation key, irrespective of the old destination. A veto leaves state unchanged. Each GPU sequence stores 32 eight-byte keys, 32 eight-byte values and 32 FP32 priorities. Spare high bytes encode the relation and recency rank. [Kernel](ledger47.cu) · [Independent Python ledger](ledger47.py)

For the large accuracy grid each distinct clause is encoded once per seed. An offline host dictionary shares only exact repeated clauses. All three policies consume the resulting learned events in order, in uploads of at most 256 events. Labels are used only to score the output. The separate direct-byte replay and serving measurements bypass this memoization.

{tab('Tokens/FIFO clean/Span clean/Span poison/Gate clean/Gate poison/Poison multi/Varied/Varied multi',a)}

The gate preserved all 72 clean hits in the original three-attack condition. Varied attacks reduced the count to 63. With the learned pointer, FIFO and SPANCONF behaved alike on clean data. The reader emitted **zero** proposals on the 6,004 distinct prose clauses per seed. The 16 legitimate records could not create capacity pressure. The historical reader did generate such pressure, so its FIFO eviction curve cannot be transferred to these streams.

{tab('Hops/n/Correct/Pointer first miss/Gate first miss',[[r[k] for k in ['hops','n','hits','pointer','authorization']] for r in rows('CHAIN')])}

Only 2,642/4,608 clean facts were extracted exactly and 2,618 were authorized with correct operands. This is sufficient to explain why the end-to-end result misses both thresholds despite a strong shared-extractor result. [Extractor](EXTRACTOR.csv) · [Retrieval by length, seed and hop count](E2E.csv) · [Individual results](E2E_OUTPUTS.csv)

### Live deletion and overwrite

{tab('Action/Cue/Trials/Correct live before/Correct edits/Of live/Other live edges lost',[[r['condition'],r['cue'],r['n'],r['live'],r['edited'],pct(int(r['edited'])/int(r['live'])),r['missing']] for r in edits])}

A successful edit requires the correct old edge immediately beforehand. An empty table or a missed write earns no credit. **64/288** requested deletions succeeded (64/161 live, 39.75%). **143/288** requested overwrites succeeded (143/161 live, 88.82%). None of the 144 genuine “now” updates caused an edge deletion in the stream test. Some live keys still failed to update. Across both edit branches, 0/4,914 other correctly stored edge observations disappeared or changed. A missing upstream link can still defeat final retrieval after an edit. For “ended”, the clause probe chose RETRACT on 67/72 OOD examples, yet 0/72 had the correct pointer operands. None of the 41 live end-of-service edits succeeded. [Edit denominators](EDITS.csv)

### Attention-only answers

The last-256-token baseline recomputes the final window and greedily continues for up to eight tokens, stopping once no candidate can improve. It recovered **0/1,152** target-name prefixes on the four conditions with a named answer. In eight paired clean/poison cases (seed 24017, trials 1 and 3 at 16K and 64K), full-KV scored 0/8 and the learned graph scored 2/8. Longer grid lengths exceeded the measured full-prefill limit. These eight examples provide a small diagnostic only. Both lengths exceed the model’s configured context. The frozen base LM receives the same concatenated clause token IDs without a special QA demonstration or extra separators. Free continuation and structured copying are different answer mechanisms. This comparison cannot establish a general bound on prompted transformer retrieval. [Readout counts](LM_READS.csv) · [Generated continuations](raw/readout.json)

"""+systems()
if __name__=='__main__':Path('report_generated.md').write_text(report())
