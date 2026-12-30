"""Pure stdlib renderer, read-only until seal.py writes returned bytes."""
import csv
from decimal import Decimal as D
from pathlib import Path
from auditlib import pin,read,check,packed
from design import SEEDS,BATCHES,LONG,TASKS
from chart import draw
from service_audit import ARMS,EXTRA

NAME={'A':'A','Ap':'A-precast','C':'C','Cp':'C-precast','unfused':'NL5-unfused','fused':'NL5-fused',
      'np':'NL5-precast','cal':'cal2-fused','cp2':'cal2-precast','nl5':'NL5'}
SCALE={'A':'A-precast','C':'C-precast','nl5':'NL5-precast','cal':'cal2-precast'}
def rows(name):
    with Path(name+'.csv').open(newline='') as f:
        return list(csv.DictReader(f))

def fmt(x,n=2):
    return f'{D(x):,.{n}f}'

def rate(h,n):
    return f'{int(h):,}/{int(n):,} ({fmt(D(h)*100/D(n))}%)'

def total(name,k,**where):
    return sum(int(r[k]) for r in rows(name) if all(r[a]==str(b) for a,b in where.items()))

def report(arena,scale):
    d=read('DECISIONS.json')
    lock=read('LOCK.json')['decision']
    p=read('PREREGISTRATION.json')
    txt=[]
    def say(s):
        txt.append(s.strip()+'\n')
    def table(heading,data):
        grid=[heading,['---']*len(heading),*data]
        check(all(len(x)==len(heading) for x in grid),'table layout')
        say('\n'.join('| '+' | '.join(map(str,r))+' |' for r in grid))
    def wins(k,ref,field):
        return sum((D(arena[k,b][field])<D(arena[ref,b][field])) if field=='peak' else
                   (D(arena[k,b][field])>D(arena[ref,b][field])) for b in BATCHES)
    def both(k):
        return sum(all((D(arena[k,b][f])<D(arena[a,b][f])) if f=='peak' else
                  (D(arena[k,b][f])>D(arena[a,b][f])) for a in ('A','Ap')) for b in BATCHES for f in ('tok_s','peak','energy_tok_per_j'))
    def count(k,t):
        r=scale[k,t]
        return rate(r['hits'],r['total'])
    def ver(k):
        return 'pass' if k else 'fail'
    archived=d['quality']
    say('# ComplexSpinor precast BF16 · Fair serving, controlled calibration and 64K retrieval')
    say(f"""**Serving.** Original fused C+G-NL5 with cached BF16 operands won **{both('np')}/15** pooled metric-by-batch comparisons against both Attention implementations. It delivered {fmt(arena['np',1]['tok_s'],1)} tok/s at B = 1 and {fmt(arena['np',128]['tok_s'],1)} tok/s at B = 128. At 64K its exact retrieval score was **{count('nl5',64)}**.""")
    winner=lock['winner']
    chosen=lock['stats'][winner]
    check(not d['selection'] and not lock['qualified'] and winner=='w15d1','unexpected selection for this release')
    say(f"""**No recipe qualified.** The preregistered validation rule locked **NL5-cal2** (`{winner}`, λ = 0.15, title diversification ON) for diagnostics only. It scored {rate(chosen['passive'],384)} passive and {rate(chosen['multi'],1152)} multi-hop, {1118-chosen['multi']} multi-hop hits short of the required 1,118. The test data played no role in selection. Wiki test writes fell from {total('WIKI','writes',arm='nl5')} to {total('WIKI','writes',arm='cal')}, but cal2 passed **0/10** cells on each archive grid. Original NL5 passed **10/10** on both and remains the qualified head.""")
    say(f"""**The 64K reversal.** NL5 led at 16K and 32K. At 64K, unlimited replay of its detected events rescued {total('LONG','fifo_miss',arm='nl5',T=65536,task='all')} misses. The diagnostic had zero evictions and scored **{count('cal',64)}**. It missed more annotated writes than NL5 at all three lengths. Long-context accuracy was descriptive and did not affect selection.""")
    say(f"""**Precision boundary.** Matched standard and pre-cast BF16 serving outputs agreed. Equality to full FP32 arithmetic **failed**. NL5 differed on {total('FP32','greedy',arm='np'):,} greedy bytes and cal2 on {total('FP32','greedy',arm='cp2'):,}, each out of 22,368. The BF16 decision gate below applies only to matched compute. In the data, `np` means NL5-precast, `cal` denotes the locked cal2 head and `cp2` its pre-cast serving arm.""")
    say('![Serving and continuous retrieval curves](SERVING_AND_64K_SCALING.svg)')
    say('## Gate ledger')
    table(['Head','G1 serving','G2 2K/4K','G2 4K/8K','G3 Wiki + phase','G4 BF16 decisions','G5 2K/4K','G5 4K/8K'],
          [[NAME[k] if k=='nl5' else 'cal2 diagnostic',ver(v['G1']),*[str(archived[f'{k}/{t}']['cells'])+'/10' for t in (2048,4096)],
            ver(v['G3']),ver(v['G4']),*[str(sum(archived[f'{k}/{t}']['controls'].values()))+'/22' for t in (2048,4096)]]
           for k in ('nl5','cal') for v in [d['verdicts'][k]]])
    say('G1 applies to the original head. The cal2 comparison is descriptive. G4 tests discrete equivalence under the common compute policy. A separate FP32 arithmetic test appears below. Throughout, K means 1,024 bytes and one byte is one token. [Boolean decisions and every control](DECISIONS.json) · [preregistration](PREREGISTRATION.json) · [selection record](LOCK.json)')
    say('## 1. Symmetric cached serving')
    say(f"""A is dense Attention. C is the bare ComplexSpinor backbone. NL5 adds the learned graph reader to C. We used three paired seeds ({', '.join(map(str,SEEDS))}) on one RTX 3080 Laptop. Every arm retained the frozen 2,240,256-parameter FP32 backbone. Precasting cached all 17 core Linear weights and biases once, adding {EXTRA:,} bytes per model. Standard arms cast the same operands with BF16 autocast. Embeddings, normalization, recurrent state and the 19,689-parameter reader use their original precision. No TF32 or BF16 reduced-precision reductions. At 128 × 1 every QKV map uses two 64-row calls. The CUDA reader uses one 256-thread block per sequence and one launch per cached byte.""")
    say("""The prefix contains the first 8,191 bytes of the archived 8K inputs interleaved across five tasks. A CUDA graph consumes the query byte and generates 32 greedy bytes. Prefill, state restoration, eager reference, at least 1.1 s warm-up and profiling are outside timed replay. Order rotates by seed and batch. Rates pool total tokens over active synchronized seconds or joules across seeds. The wall-clock step is per batch and Δ is relative to C-precast. Peak is maximum live allocator bytes from capture through replay including weights, caches and reset buffers. NVML board power uses trapezoids over active intervals with approximately 5 ms polling and endpoint samples for at least one active second per cell. Short intervals and board sensor smoothing limit precision. Device ops count CUPTI activities including copies in one terminal step at seed 24017 over three replays.""")
    ops={(r['arm'],int(r['b'])):r['operations'] for r in rows('PROFILE')}
    table(['B','Arm','tok/s','µs/step','Δ µs','Peak MiB','W','tok/J','J/tok','Ops'],
        [[b,NAME[k],fmt(r['tok_s'],1),fmt(r['us']),fmt(r['overhead_us']),fmt(r['peak_MiB'],3),
          fmt(r['nvml_avg_power_w']),fmt(r['energy_tok_per_j'],2),f"{D(r['energy_j_per_tok']):.7f}",ops[k,b]]
         for b in BATCHES for k in ARMS for r in [arena[k,b]]])
    say('### Gains from the cache and strict comparisons')
    table(['B','A gain','C gain','NL5 gain','cal2 gain','vs A tok/s','vs A tok/J','vs A-precast tok/s','vs A-precast tok/J','NL5 seeds winning all'],
        [[b,*[fmt(arena[k,b]['speedup'],3)+'×' for k in ('Ap','Cp','np','cp2')],
          *[fmt(D(arena['np',b][f])/D(arena[ref,b][f]),3)+'×' for ref in ('A','Ap') for f in ('tok_s','energy_tok_per_j')],
          arena['np',b]['wins']+'/3'] for b in BATCHES])
    say('Gains compare each pre-cast arm with its own standard implementation by throughput. The two NL5 cache gains use fused standard baselines. The four ratio columns use NL5-precast as numerator. The last column requires wins over both A arms on throughput, peak allocation and efficiency within the same seed.')
    table(['Candidate','Reference','Higher tok/s','Less memory','Higher tok/J','Total'],
        [[NAME[k],NAME[a],*[f'{n}/5' for n in w],f'{sum(w)}/15'] for k in ('np','cp2') for a in ('A','Ap')
         for w in [[wins(k,a,f) for f in ('tok_s','peak','energy_tok_per_j')]]])
    say(f"""At B = 1 the A cache improved throughput by {fmt((D(arena['Ap',1]['speedup'])-1)*100)}% and the fused NL5 cache by {fmt((D(arena['np',1]['speedup'])-1)*100)}%. At B = 128 the respective gains were {fmt((D(arena['Ap',128]['speedup'])-1)*100)}% and {fmt((D(arena['np',128]['speedup'])-1)*100)}%. Precasting raised peak memory relative to each standard arm. The original fused reader added one device operation above the corresponding C core in each batch.""")
    say(f"""Bare C-precast was faster than NL5-precast at all five batches. The fused reader added {fmt(arena['np',1]['overhead_us'])} µs per step at B = 1 and {fmt(arena['np',128]['overhead_us'])} µs at B = 128. The small A throughput gains at B ≥ 32 did not always improve efficiency. At B = 32 it changed from {fmt(arena['A',32]['energy_tok_per_j'])} to {fmt(arena['Ap',32]['energy_tok_per_j'])} tok/J. All ratios use unrounded totals. [Per-seed metering](SERVING.csv) · [pooled rates](POOLED.csv) · [CUPTI](PROFILE.csv) · [device operations](DEVICE_OPS.csv) · [eager ATen](ATEN.csv)""")
    service={(int(r['seed']),int(r['B']),r['arm']):r for r in rows('SERVING')}
    table(['Seed','B','NL5 vs C µs','NL5-precast vs C-precast µs','cal2-precast vs C-precast µs','NL5-precast wins both','cal2-precast wins both'],
          [[s,b,fmt(D(service[s,b,'fused']['us'])-D(service[s,b,'C']['us'])),
            *[fmt(service[s,b,k]['overhead_us']) for k in ('np','cp2')],
            *[ver(int(service[s,b,k]['both'])) for k in ('np','cp2')]] for s in SEEDS for b in BATCHES])
    say('### Discrete parity and precision')
    table(['Arm','Greedy /22,368','Copy /22,368','Action /22,368','Span /699','Probes /7,680','Shared /315','vs unfused bytes /67,104'],
        [[NAME[k],*[n[z] for z in ('greedy','copy','action','initial','probes','cross','reference')]]
        for k in ('fused','np','cal','cp2') for n in [d['serving'][k]['mismatch']]])
    say('Counts are differences. Bulk recomputes the prefix with the first 31 generated bytes. Initial copy payloads are checked against independent archive retrieval. Probes exercise 16 sequences × 160 steps × three seeds with overwrites. Shared rows compare adjacent batch sizes. Probe counts sum copy and action deviations against bulk and the unfused loop. The last column compares concatenated greedy, copy and action streams. For cal2 the unfused reference uses pre-cast weights. [Deltas and comparisons](PARITY.csv) · [probes](PROBES.csv)')
    parity=rows('PARITY')
    say(f"""Discrete agreement did not imply identical logits. Comparing cached decoding with bulk recomputation, {total('PARITY','changed_vectors',arm='np'):,}/22,368 NL5 and {total('PARITY','changed_vectors',arm='cp2'):,}/22,368 cal2 pre-override logit vectors differed. The largest absolute component difference was {max(D(r['max_abs']) for r in parity)}. This comparison is separate from the matched cache test below.""")
    table(['Standard → pre-cast','Stream bytes compared','Byte diffs','Hidden mismatches /15','Logit mismatches /15','Final cache mismatches /15'],
        [[NAME[k],*[total('PRECAST',f,arm=k) for f in ('bytes','differences','hidden','logits','terminal')]]
        for k in ('Ap','Cp','np','cp2')])
    say('The standard and pre-cast implementations retain FP32 checkpoints and run the core affine maps in BF16. They match on the recorded outputs and eager hidden, logit and terminal-state hashes. Each dense stream contains greedy bytes only. Each augmented stream also contains copy and action bytes. [Pre-cast checks](PRECAST.csv)')
    say('### Arithmetic sensitivity outside G4')
    say('In `sensitivity_all`, C runs without autocast or a BF16 cache. The core affine maps, including its output head, use FP32. The same FP32 fused reader, tiling policy and prompts are used. Each path feeds back its own greedy bytes for 32 steps. The FP32 run is eager and the serving stream matched its BF16 eager run. This tests full rollouts, so later changes can reflect divergent histories.')
    fp=rows('FP32_ROWS')
    table(['BF16 vs full FP32 C','Greedy /22,368','Copy /22,368','Action /22,368','Initial span /699','Rows with any greedy change /699'],
          [[NAME[k],*[total('FP32',f,arm=k) for f in ('greedy','copy','action')],
            total('FP32_ROWS','initial_span_diff',arm=k),sum(bool(r['greedy_steps']) for r in fp if r['arm']==k)]
           for k in ('np','cp2')])
    table(['B','Positions per head','NL5 greedy','Copy','Action','cal2 greedy','Copy','Action'],
          [[b,32*b*len(SEEDS),*[total('FP32',f,B=b,arm=k) for k in ('np','cp2')
                               for f in ('greedy','copy','action')]] for b in BATCHES])
    say('Every copy or action disagreement is listed below. Rows and steps are zero-based. Repeated prefixes at different batch sizes count separately. The NL5 copy differences cover one five-byte span seen twice, starting on the first prediction. All three cal2 action differences occur after greedy feedback had diverged. [Per seed and batch](FP32.csv) · [step offsets for all 1,398 rollouts](FP32_ROWS.csv)')
    table(['Head','Seed','B','Row','First differing greedy step','Copy steps','Action steps'],
          [[NAME[r['arm']],r['seed'],r['B'],r['row'],(r['greedy_steps'].split() or ['-'])[0],
            r['copy_steps'] or '-',r['action_steps'] or '-'] for r in fp if r['action_steps'] or r['copy_steps']])
    say('## 2. Controlled calibration and selection')
    say(f"""The plan hash is `{pin('PREREGISTRATION.json')}`. The validation decision hash is `{pin('LOCK.json')}`. The evaluation inputs were transferred after the lock. See [test-open receipt](TEST_OPEN.json) and [worker chronology](WORKERS.csv). The backbone files and heads came from the two prior studies in this repository, which also supplied the starting code and pin metadata. All verification inputs are local.""")
    table(['WikiText-2 raw UTF-8','Bytes','SHA-256'],[[r['split'],r['bytes'],'`'+r['sha256']+'`'] for r in rows('SPLITS')])
    jobs={r['worker']:r for r in rows('WORKERS')}
    table(['Recorded milestone','Unix time (ns)'],[
        ['Plan registered',p['registered_ns']],['Fit began',jobs['fit_all']['start']],
        ['Validation worker released',jobs['validate_all']['release']],
        ['Selection locked',read('LOCK.json')['locked_ns']],
        ['Test and archive transfer began',read('TEST_OPEN.json')['start_ns']],
        ['First evaluation worker began',jobs['attention_all']['start']]])
    say('The original plan carried inherited corpus and grid fingerprints. Fit loaded train only. Validation loaded validation only. The CPU selector read the three validation records, ranked the six eligible recipes and pinned all three checkpoints before the local test split and archived predictions were mounted. The verifier replays that choice. These source and timestamp checks document the workflow within this release. They cannot independently certify activity outside it.')
    say("""The 2 × 3 sweep crossed ordinary-negative loss weights 0.15, 0.35 and 0.70 with title diversification OFF/ON. Two auxiliary zero-weight controls isolate the introduction of ordinary negative supervision. Every fit used the original NL5 head, 4,096 fresh balanced synthetic episodes and the same normalized train-prose gaps. ON replaces names on odd episodes with sampled 4-7 letter title-case train words. Ordinary negatives came from a separate identical train-only pool. The frozen C hashes match before and after. Per-seed sample indices, dropout RNG and optimizer settings are matched. Every step uses 24 active, 48 reversed, 24 query and 8 synthetic negative clauses plus 32 ordinary negatives. The loss adds weighted ordinary role and event CE to the supervised CE and a 0.25 rank term. FP32 AdamW, weight decay 0.01, cosine 0.0004 to 0.00002 over 768 updates. Only the final iterate is evaluated. [Training receipts](TRAIN.csv)""")
    say("""Validation used the whole validation file in nonoverlapping 8,192-byte windows including the tail, with 3,440,124 byte exposures over three models. Synthetic validation used seeds +480000, fresh names, validation prose, training grammar and 32 edit pairs per seed, length and task. A missing or wrong retrieved span fails. The thresholds are pooled passive ≥96% and pooled 2-4 hop ≥97%. Eligible recipes would minimize validation writes, then maximize passive and multi-hop hits, prefer smaller weight and OFF. With zero qualifying rows the registered fallback minimizes summed fractional shortfalls first. Neither zero-weight control was eligible. Training used seeds +380000 for synthetic episodes. [All validation cells](VALIDATION.csv)""")
    def label(k):
        if k=='nl5':
            return 'Original'
        return f"{int(k[1:-2])/100:.2f} · "+('ON' if k[-1]=='1' else 'OFF')+(' †' if k==lock['winner'] else '')
    fac={r['arm']:r for r in rows('FACTORIAL')}
    order=['nl5']+[f'w{w}d{j}' for w in (0,15,35,70) for j in (0,1)]
    val={r['arm']:r for r in rows('VALIDATION')}
    candidates=[k for k in order if int(val[k]['eligible'])]
    def objectives(k):
        v=val[k]
        return (-int(v['writes']),int(v['passive']),int(v['multi']))
    def dominates(j,k):
        return objectives(j)!=objectives(k) and all(a>=b for a,b in zip(objectives(j),objectives(k)))
    def frontier(k):
        return 'yes' if not any(dominates(j,k) for j in candidates) else 'no'
    def gap(k):
        _,p_hits,m_hits=objectives(k)
        return max(0,D(96)-D(100)*p_hits/384)+max(0,D(97)-D(100)*m_hits/1152)
    say('### Validation only · 2 × 3 candidate set')
    say('The hit thresholds round up to 369/384 and 1,118/1,152. Gap is the sum of the two positive shortfalls in percentage points, calculated before rounding. A recipe is on the descriptive Pareto frontier when no other candidate has at most as many writes and at least as many hits on both tasks with one strict improvement. Only the preregistered threshold and fallback rule determined the lock. † marks the locked row.')
    table(['λ · names','Writes','Writes per million','Passive','2-4 hops','Gap (pp)','Frontier','Qualified'],
          [[label(k),v['writes'],fmt(D(v['writes'])*10**6/D(v['positions']),3),rate(v['passive'],384),
            rate(v['multi'],1152),fmt(gap(k),4),frontier(k),ver(int(v['passes']))] for k in candidates for v in [val[k]]])
    say('The zero-weight ON control reached both accuracy thresholds with 1,066 validation writes. Both zero-weight controls and original NL5 were excluded from selection by design. Each entry below gives 4K / 8K hits, out of 192 at each length.')
    table(['λ · names','Passive','2 hops','3 hops','4 hops'],
          [[label(k),*[val[k][task+'4096']+' / '+val[k][task+'8192'] for task in ('passive','two','three','four')]] for k in order])
    say('### Matched effects and post-lock attribution')
    table(['λ · names','Val writes','Val queries','Val passive /384','Val multi /1,152','Test writes','Test queries','Test overrides','Passive 2K /768','4K /768','8K /768'],
        [[label(k),*[fac[k][f] for f in ('val_writes','val_queries','val_passive','val_multi','writes','queries','overrides','passive2048','passive4096','passive8192')]] for k in order])
    say('† Locked diagnostic. The right-hand test columns were evaluated only after locking. Other fitted heads have only attribution runs on Wiki and passive cells. No test-driven reselection. The shared 4K cells count once. [Factorial evidence](FACTORIAL.csv)')
    def contrast(x,y):
        return [int(fac[y][f])-int(fac[x][f]) for f in ('val_writes','val_passive','val_multi','writes','passive8192')]
    table(['Single change','Δ val writes','Δ val passive','Δ val multi','Δ test writes','Δ 8K passive'],
          [[label(x)+' → '+label(y),*contrast(x,y)] for x,y in
          [(f'w0d{j}',f'w{w}d{j}') for j in (0,1) for w in (15,35,70)]+[(f'w{w}d0',f'w{w}d1') for w in (0,15,35,70)]])
    say(f"""At fixed names OFF, introducing λ = 0.15 changed test writes from {fac['w0d0']['writes']} to {fac['w15d0']['writes']}. With names ON the same intervention moved them from {fac['w0d1']['writes']} to {fac['w15d1']['writes']}. At λ = 0.15, diversification alone changed 8K passive by {contrast('w15d0','w15d1')[-1]:+d} hits. In these matched runs ordinary negative supervision accounts for the large write reduction.""")
    say(f"""At λ = 0.15 with names ON, validation passive at 8K was {rate(val[winner]['passive8192'],192)}. Held-out 8K passive was {rate(fac[winner]['passive8192'],768)}, **{692-int(fac[winner]['passive8192'])} hits below the floor**. Even the two λ = 0 controls lost {int(fac['nl5']['passive8192'])-int(fac['w0d0']['passive8192'])} and {int(fac['nl5']['passive8192'])-int(fac['w0d1']['passive8192'])} hits relative to original NL5. The matched zero-weight runs show a substantial loss even before ordinary-negative supervision. Diversification recovered some hits at positive weights. Validation shares the training grammar, while the archive uses held-out forms. These matched differences cannot uniquely decompose the different schedule and samples used in the prior study.""")
    say('## 3. Single-shot archive and WikiText-2 test')
    say(f"""Each cell contains 128 matched pairs × three seeds. A hit requires the seven generated bytes to start with the entire target name (4-7 bytes). Bytes after a shorter target do not affect the score. A passing cell needs at least 692 hits, both dense controls at zero, a lead of at least 576 hits, at most 76 shuffled hits and all 24 suffix cuts exact. Distances are 1,952, 4,000 and 8,000 bytes. The 4K/8K concatenation hash is `{p['nl']['corpus_sha256']}`. The 2K extension hash is `{p['short_sha256']}`. The verifier matched every prompt hash, target and historical hit indicator. It did not require identical trailing bytes. No inference path receives gold labels, lexical lists, template matching or gold offsets. Synthetic generation and CPU scoring are separate.""")
    grid={(r['arm'],int(r['T']),r['task']):r for r in sorted(rows('ARCHIVE'),key=lambda x:int(x['T']))}
    table(['T','Suite','NL5 /768','cal2 /768','Δ hits','A / C','Shuffled NL5 / cal2','Off-gold writes NL5 / cal2','G2 NL5 / cal2'],
       [[t,k,n['hit'],c['hit'],int(c['hit'])-int(n['hit']),n['A']+' / '+n['C'],*[n[f]+' / '+c[f] for f in ('shuffle','off','G2')]]
       for (arm,t,k),n in grid.items() if arm=='nl5' for c in [grid['cal',t,k]]])
    table(['Grid','Head','Pooled','Off-gold writes','Exact facts /122,880','Exact queries /7,680','Below floor /10'],
       [[f'{t//1024}K/{t//512}K',k,rate(g['hit'],g['total']),g['off'],g['parsed'],g['queries'],
         sum(int(r['hit'])<692 for (a,u,s),r in grid.items() if a==k and u in (t,2*t))]
       for t in (2048,4096) for k in ('nl5','cal') for g in [archived[f'{k}/{t}']]])
    say('Off-gold counts writes at positions other than the 16 annotated fact endpoints. The shared 4K condition contributes to each grid. NL5 and cal2 passed '+ ' and '.join(str(total('CAUSAL','exact',arm=k))+'/360' for k in ('nl5','cal'))+' distinct suffix cuts respectively. Each compares both dense and augmented logits through the cut using full hashes and maximum absolute difference. [Archive and ablation counts](ARCHIVE.csv) · [causal results](CAUSAL.csv)')
    say('G5 comprises ten wins over the bare embedding control, six margins ≥77 over isolated words on two-hop, three-hop and passive cells, two overwrite tests with first-write correct ≤115 and stale ≥653, and four pooled comparisons. The latter require wins over NL4, matched RF3 and combined features, and at least a tie with window overall or a strict multihop win. RF5 is descriptive.')
    say('### G5 ablations')
    say('All cell counts are hits out of 768. RF3 and RF5 denote the three-word and five-word receptive fields. For overwrite cells, the last two columns give correct / stale counts when later writes to the same key are ignored.')
    table(['T','Suite','Bare','Isolated','NL4','Window','RF3','RF5','Combined','First NL5','First cal2'],
          [[t,k,*[n[f] for f in ('bare','isolated','nl4','window','matched','local','combined')],
            *[r['first']+' / '+r['stale'] if k=='overwrite' else '-' for r in (n,grid['cal',t,k])]]
           for (arm,t,k),n in grid.items() if arm=='nl5'])
    def grid_hits(t,arm,key,hops=False):
        return sum(int(r[key]) for (a,n,task),r in grid.items()
                   if a==arm and n in (t,2*t) and (not hops or task in ('two','three')))
    def controls(t,k,group):
        flags=archived[f'{k}/{t}']['controls']
        return sum(v for key,v in flags.items() if key.split('/')[0] in group)
    table(['Grid','Head','Bare /10','Isolated /6','First /2','Pooled /4','NL4','RF3','RF5','Combined','Window','2+3 hops head / window'],
          [[f'{t//1024}K/{t//512}K',k,*[controls(t,k,g) for g in [('bare',),('isolated',),('first',),('nl4','matched','combined','window')]],
            *[grid_hits(t,k,x) for x in ('nl4','matched','local','combined','window')],
            ' / '.join(str(grid_hits(t,k,x,True)) for x in ('hit','window'))]
           for t in (2048,4096) for k in ('nl5','cal')])
    say('The first four numeric columns count passed checks. The next five are reference hits out of 7,680. The two multi-hop counts each use 3,072 prompts. The only missed isolated-word margin for cal2 was at 8K passive (482 − 420 = 62). On 4K/8K it reduced off-gold writes from 12,654 to 34, alongside a drop in correctly extracted facts from 121,942 to 98,347. Both heads extracted all 7,680 final queries.')
    say('### WikiText-2 and phase trajectories')
    say('The Wiki test uses the pinned 64 windows of 8,192 next-byte positions per seed, with repetitions possible. Every accepted event here is counted as spurious. A query need not yield a copy. The separate phase test autoregresses each mod-32 start and odd stride through position 4,096. A still-exact trajectory contains only byte values below 32 and cannot trigger a reader override. The worker therefore derives augmented phase accuracy from the C rollout. Both augmented phase scores use this same rollout.')
    table(['Seed','Head','A nats/B','C nats/B','Augmented nats/B','Writes','Queries','Overrides','Phases /256','A phases /256','G3'],
        [[r['seed'],r['arm'],*[fmt(r[f],8) for f in ('A','C','nll')],*[r[f] for f in ('writes','queries','overrides','phase','A_phase','G3')]] for r in rows('WIKI') if r['arm'] in ('nl5','cal')])
    say(f"""Across 1,572,864 byte exposures the original → diagnostic change was **{fac['nl5']['writes']} → {fac[lock['winner']]['writes']} writes**, {fac['nl5']['queries']} → {fac[lock['winner']]['queries']} queries and {fac['nl5']['overrides']} → {fac[lock['winner']]['overrides']} override bytes. NL5 and cal2 each preserved all {total('WIKI','phase',arm='nl5')}/768 phase trajectories. Augmented NLL equaled C on every seed. G3 also requires lower NLL than A with absolute change from C ≤0.005 nats/byte per seed, perfect augmented phases and zero exact A phases. [Wiki and phase results](WIKI.csv)""")
    say('## 4. Uninterrupted long contexts')
    say(f"""All four arms use cached BF16 operands. The long test uses seeds +580000, 64 generated names, 16 directed writes per prompt, Wiki test prose, a final question and 32 matched pairs per seed per suite. The first fact ends at byte index 191. The passive suite alternates one and two hops. A new prompt is generated for each length. The SHA-256 of the concatenated long prompts is `{d['long_sha256']}`. The four-hop traversal is enabled for both readers without extra training. Dense A uses Flash Attention over the whole prefix with analytic RoPE extension verified on the original range. C processes 4,096-byte slabs aligned with every delay chain, carrying the exact predecessor per residue. The fused kernel iterates sequentially inside each slab with the same byte transition as serving. No reset at slab boundaries. Both readers share the same C prefix states for accuracy and receive separate cloned state for their own greedy feedback. Each timed arm runs alone.""")
    long={(r['arm'],int(r['T'])//1024,r['task']):r for r in rows('LONG')}
    table(['T','Arm','Pooled','1 hop','2 hops','3 hops','4 hops','Overwrite','Passive'],
          [[f'{t}K',SCALE[k],count(k,t),*[long[k,t,s]['hits']+'/192' for s in TASKS]] for t in (16,32,64) for k in SCALE])
    say('### FIFO attribution')
    table(['T','Head','Off-gold writes','Exact facts /18,432','Exact questions /1,152','Evictions','Prompts with evictions','FIFO misses','Strict misses','Gained / lost vs NL5'],
         [[f'{t}K',k,*[r[f] for f in ('off','gold_edges','queries','evictions','evicted_rows','fifo_miss','strict_miss')],
           r['gained']+' / '+r['lost'] if k=='cal' else '-'] for t in (16,32,64) for k in ('nl5','cal') for r in [long[k,t,'all']]])
    say("""A new key at the 32-entry capacity evicts the oldest key. Updating a present key preserves insertion order. One prompt can evict many keys. A FIFO miss is a wrong response rescued by unlimited replay of exactly the same accepted events. Strict misses also require rescue when non-fact writes are removed. These are offline counterfactuals. Dense arms have no table. [Suite counts](LONG.csv) · [seed counts](LONG_SEEDS.csv)""")
    say('### Fact extraction by seed')
    table(['T','Seed','Head','Hits /384','Exact facts /6,144','Missing writes','Swapped','Other wrong','Evictions','FIFO misses'],
        [[f'{t}K',r['seed'],r['arm'],*[sum(int(q[f]) for q in group) for f in ('hits','gold_edges','no_write','swapped','other_wrong','evictions','fifo_miss')]]
        for t in (16,32,64) for seed in SEEDS for k in ('nl5','cal')
        for group in [[q for q in rows('LONG_SEEDS') if int(q['seed'])==seed and q['arm']==k and int(q['T'])==t*1024]]
        for r in [group[0]]])
    base=long['nl5',64,'all']
    other=long['cal',64,'all']
    say(f"""At 64K, unlimited replay recovers **{base['fifo_miss']} of {1152-int(base['hits'])}** original misses. For the diagnostic it recovers **{other['fifo_miss']} of {1152-int(other['hits'])}**. At annotated fact endpoints, {int(other['no_write']):,} writes are missing in cal2 versus {int(base['no_write']):,} for NL5. Of the {base['fifo_miss']} NL5 misses rescued by unlimited replay, cal2 actually answered {other['fifo_rescued']} correctly. It gained {other['gained']} answers and lost {other['lost']} relative to NL5 on the paired 64K set. Swapped means source and destination are reversed with the correct relation. These counts are descriptive and include distractors. Several fact errors can affect one answer. The test covers finite-capacity retrieval and extraction on synthetic prose. General long-context comprehension remains untested.""")
    say('### End-to-end prefill and seven generated bytes, batch 1')
    table(['T','Arm','Median ms','tok/s','Peak bytes','Peak MiB'],
          [[f'{t}K',SCALE[k],fmt(r['ms'],3),fmt(r['tok_s'],1),r['peak'],fmt(r['MiB'],4)] for t in (2,4,8,16,32,64) for k in SCALE for r in [scale[k,t]]])
    say(f"""The timing statistic is the median of three per-seed medians, each over five warm synchronized runs on the first one-hop example. Rates count (T + 7) bytes per run, including prefill. The workload includes input transfer, cache allocation, feedback and copying the answer to the host. These are single-example timings, independent of correctness. At 2K-8K the chart combines pre-cast archive accuracy from bulk parsing with separate timing and memory measurements on the streaming path. The archive uses five suites. The long portion adds four-hop and uses fresh seeds and names, so the change across the boundary also reflects a different task distribution. [Full timing](TIMING.csv) · [scaling](SCALING.csv)

The C streaming working set reaches a fixed slab size at 4K. The fixed 32-key table and carried state make streaming GPU space O(1) in prompt length at fixed batch and slab size. NL5 uses {int(scale['nl5',64]['peak']):,} live bytes at 64K. Dense A completed 64K without OOM, peaking at {int(scale['A',64]['peak']):,} bytes. Its flash kernel avoids a quadratic score allocation. KV storage and the observed allocation curve grow approximately linearly with T, while attention work grows quadratically. The full-prefix reference, debug traces, CPU prompts and larger batches are excluded from the bounded batch-1 claim. The maximum recorded batched A allocation across the long evaluation was {max(c['peak'] for s in SEEDS for t in LONG for c in packed(f'A{s}-{t}')['cells']):,} bytes.""")
    say(f"""For batch-1 prefill plus decode, A-precast finished ahead of NL5-precast at 16K. NL5-precast finished ahead at 32K and 64K. At 64K the ratio of median times was {fmt(D(scale['A',64]['ms'])/D(scale['nl5',64]['ms']))}× and the peak allocation ratio was {fmt(D(scale['A',64]['peak'])/D(scale['nl5',64]['peak']))}×. Bare C was the fastest of the four at all three long horizons and retrieved zero exact answers.""")
    say('### Batched dense evaluation')
    say('A-precast completed all long suites without an allocation or context failure. The timings below sum the six prediction loops for 384 prompts per seed, excluding prompt generation. Batch size decreases as the prompt grows. The peaks apply to these batched loops, separate from the batch-1 measurements above.')
    table(['T','Batch','Seconds · 24017','Seconds · 24043','Seconds · 24089','Peak bytes','Peak MiB'],
          [[f'{t//1024}K',131072//t,*[fmt(D(sum(c['ns'] for c in cells))/10**9,6) for cells in by_seed],
            peak,fmt(D(peak)/2**20,4)] for t in LONG
           for by_seed in [[packed(f'A{s}-{t}')['cells'] for s in SEEDS]]
           for peak in [max(c['peak'] for cells in by_seed for c in cells)]])
    say('### Decision evidence')
    table(['T','Head','All prompt positions','Copy diffs','Action diffs','Event rows differing','Hidden hash rows differing','Online incl. drain','Online copy / action diffs','Drain-set bulk copy / action diffs'],
        [[f'{t}K',k,*[r[f] for f in ('positions','copy','action','operand_rows','hidden_rows')],
          total('ONLINE','positions',arm=k,T=t*1024),*[str(total('ONLINE',f+'copy',arm=k,T=t*1024))+' / '+str(total('ONLINE',f+'action',arm=k,T=t*1024)) for f in ('','bulk_')]]
          for t in (16,32,64) for k in ('nl5','cal') for r in [long[k,t,'all']]])
    say('Every prompt position was compared with full-sequence C plus the unfused bulk parser and an independent FIFO replay. Sparse evidence stores every nonzero copy or action and a digest over the dense tape. Event comparison includes operands. The separate PyTorch Online loop used the first prompt per suite and seed, 18 prompts per length, each initialized once and followed by seven spaces to drain pending copies. It shared full-prefix hidden states with the fused and bulk readers. At 64K this checked 1,179,774 positions per head independently of the 75,497,472-position fused versus bulk comparison. This coverage concerns prompt decisions. Generated feedback was scored for retrieval. [Independent online checks](ONLINE.csv)')
    say('## 5. Resource and audit receipts')
    say('Every GPU worker ran serially through the pinned host guard under isolated Python, with offline data, expandable segments, a 10 GiB host preflight, idle GPU check and a 73% PyTorch allocator cap. The sampled board maximum includes runtime overhead and audit work and can miss brief spikes. Per-workload allocator peaks are separate. The final column comes from a fresh post-exit nvidia-smi query.')
    energy={r['label']:r for r in rows('WORKER_ENERGY')}
    table(['Worker','Available GiB','Before MiB','Trace s','Board J','Sampled board max MiB','Live bytes at exit','After MiB'],
        [[r['worker'],fmt(D(r['host_kib'])/2**20),r['pre_mib'],fmt(D(e['ns'])/10**9),fmt(e['joules']),
          fmt(r['sampled_MiB']),r['cleanup_bytes'],r['post_mib']] for r in rows('WORKERS') for e in [energy[r['worker']]]])
    say('Worker traces include setup, reference checks and warm-up within each sampling interval. The serving tables use only the active replay intervals. [Integrated board energy by worker](WORKER_ENERGY.csv)')
    mut=read('MUTATIONS.json')
    say(f"""The CPU audit regenerated input hashes, replayed pointers, queries, FIFO decisions and controls, checked parameter digests and guard chronology, and integrated raw power samples. It rejected **{mut['killed']:,}/{mut['attempted']:,}** declared mutations ({fmt(D(100)*mut['killed']/mut['attempted'])}%), with {len(mut['survivors'])} survivors. This covers the listed faults. It cannot establish neural correctness or authenticate an unsigned measurement independently. PyTorch {jobs['fit_all']['torch']} and Triton {jobs['fit_all']['triton']} ran on a single device. Repeated timings share hardware and synthetic edit pairs share context.""")
    say('The audit checks every shipped Python source for bare `assert` statements using the syntax tree and found zero. The three R4 modes are `-I -B`, `-I -O -B` and `-I -B -W error`. The launcher requires exit status zero, empty stderr and byte-identical stdout for each entry point. Collection uses the core verifier before publication. The full sealed pass also checks the inventory and regenerates both the report and SVG in memory against the same stdout digests.')
    table(['Stdlib entry point','Runs','Bytes/run','stderr bytes','Identical stdout SHA-256'],
           [[k+'.py',len(v),v[0]['bytes'],sum(x['stderr_bytes'] for x in v),'`'+v[0]['sha256']+'`'] for k,v in read('R4.json').items()])
    say('[Reproduction](REPRODUCE.md) · [worker receipts](WORKERS.csv) · [R4 modes](R4.json) · [mutation families](MUTATIONS.json) · [SHA-256 inventory](SHA256SUMS)')
    return ('\n'.join(txt)).encode()

def render():
    arena={(r['arm'],int(r['B'])):r for r in rows('POOLED')}
    scale={(r['arm'],int(r['T'])//1024):r for r in rows('SCALING')}
    return {'SOURCE_REPORT.md':report(arena,scale),'SERVING_AND_64K_SCALING.svg':draw(arena,scale)}
