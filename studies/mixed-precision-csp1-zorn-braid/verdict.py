"""Conjunctive, fixed-candidate gates. A broken grid is INVALID."""
import math
import statistics
from hashlib import sha256
from data import require
from runtime import ALLOC_LIMIT, LIMIT, replay, rates, energy
from braid import (ADJ, ROPE, DIAG, ONLY, RANK, RANKQ, HEAD, MIX, GATE, FULL, TRANS,
                     BASES, OPEN, WORD_MODES)
from performance import DECODE, WIDE, CONTEXT, composition, comparison
from quality import WORD_GRID, LM_GRID, LENGTHS, LM_SEEDS, WORD_SEEDS, CURRICULUM
from graph_trial import GRAPH_L, KG, QG, RG, TG, GRAPH_ARMS, SIGNAL, assess, shuffled

GATES = tuple(f'KG-{i}' for i in range(1,7))


def exact(grid, keys):
    require(set(grid) == set(keys), f'incomplete grid {list(grid)} vs {list(keys)}')


def budget(row, stages, batch):
    require(row['steps'] == sum(k for _,k in stages) and row['batch'] == batch and
            row['tokens'] == batch*sum(n*k for n,k in stages), 'training budget')
    for s,(n,k) in zip(row['stages'], stages, strict=True):
        require((s['length'],s['steps'],s['batch'],s['tokens']) == (n,k,batch,n*k*batch),
                'missing training stage')


def validate(d):
    live = not d['smoke']
    exact(d['lm'], map(str, LM_SEEDS if live else LM_SEEDS[:1]))
    exact(d['words'], map(str, WORD_SEEDS if live else WORD_SEEDS[:1]))
    for cells in d['lm'].values():
        exact(cells, LM_GRID)
        for a,r in cells.items():
            exact(r['bpb'], map(str,LENGTHS))
            require(r['targets'] == 1024*(60 if live else 2) and
                    all(0 < x < math.inf for x in r['bpb'].values()) and
                    r['drift'] == max(0.,r['bpb']['1024']-r['bpb']['128']), 'bpb grid')
            if a in (*BASES, OPEN, RANK):
                budget(r['train'], [(128,192 if live else 2)], 16 if live else 2)
            else:
                require(r['conversion'] and r['delta_bpb'] ==
                        r['bpb']['1024']-cells[r['source']]['bpb']['1024'], 'conversion')
    for cells in d['words'].values():
        exact(cells, WORD_GRID)
        for a,r in cells.items():
            if a in BASES:
                budget(r['train'], [(n,k if live else 1) for n,k in CURRICULUM], 64 if live else 2)
            for key in (('scores','local_scores') if a == ADJ else ('scores',)):
                exact(r[key], ('256','1024'))
                for v in r[key].values():
                    require(v['examples'] == (576 if live else 4), '2T count')
                    for p in ('', 'null_'):
                        require(0 <= v[p+'accuracy'] == v[p+'correct']/v['examples'] <= 1, '2T score')
    exact(d["cached_quality"], map(str, CONTEXT))
    for row in d["cached_quality"].values():
        exact(row["bpb"], set(DECODE)-{DIAG})
        require((row["batch"],row["steps"]) == ((16,32) if live else (1,3)) and
                all(0<v<math.inf for v in row["bpb"].values()), "cached bpb")
    exact(d['micro'], ('m1','m16','train'))
    for k,m,depth in [('m1',1,8),('m16',16,1),('train',1024,1)]:
        row = d['micro'][k]
        require(row['m'] == m and row['k'] == row['n'] == (4096 if live else 512)
                and row['depth'] == depth and row['rounds'] == (21 if live else 0), 'micro shape')
        if live:
            times = row['wall_us']
            ratios = [x/y for x,y in zip(times[row['baseline']],times[row['candidate']],strict=True)]
            require(len(ratios)==21 and row['paired_ratios']==ratios and
                    row['median_paired_speedup']==statistics.median(ratios) and
                    row['wins']==sum(v>1 for v in ratios), 'micro replay')
    samples = d['resources'].get('raw_s_w_bytes', [])
    def timing(row, arms, units, paired=True):
        exact(row['windows'], arms)
        require(row['tokens_per_call'] == units and row['rates']==rates(row['windows']), 'rate replay')
        if live:
            replay(row['windows'], samples, units)
        else:
            require(not any(row['windows'].values()), 'fake CPU window')
        if paired:
            exact(row['wall_us'], arms)
            for times in row['wall_us'].values():
                require(len(times) == (21 if live else 0) and all(0 < v < math.inf for v in times),
                        'paired samples')
    timing(d['training'], (ADJ,RANK,ROPE), 1024)
    require(d['training']['rank_vs_free']==comparison(d['training']['wall_us'],ADJ,RANK),
            'rank timing replay')
    require(d['wide']['width'] == (4096 if live else 512), 'wrong width')
    for table, arms in ((d['decode'], DECODE), (d['wide']['grid'], WIDE)):
        exact(table, map(str,CONTEXT))
        for n,row in table.items():
            exact(row['probes'], arms)
            require(all(len(p['generated'])==8 and 0<=p['step_vs_reprefill_rel']<.025
                        for p in row['probes'].values()), 'cache check')
            require(row['probes'][ADJ]['cache_bytes'] == 640, 'unbounded observer cache')
            for key,units in (('combined',int(n)+1), ('cached',1), ('prefill',int(n))):
                if key == 'prefill' and arms == WIDE:
                    continue
                timing(row[key], arms, units)
                if live:
                    for arm in ((FULL,) if arms == WIDE else (MIX,FULL,RANKQ)):
                        require(row[key]['composition'][arm] == composition(row[key]['rates'],arm),
                                'composition replay')
                        refs = (ROPE, ADJ, 'rank_expanded') if arm == RANKQ else (ROPE, ADJ)
                        require(row[key]['paired'][arm] ==
                                {r:comparison(row[key]['wall_us'],r,arm) for r in refs}, 'paired replay')
    exact(d['graph']['grid'], map(str,GRAPH_L))
    for arm in (*BASES, RANK):
        budget(d['graph']['train'][arm], [(128,100 if live else 2)], 14)
    for k,v in d['graph']['signals'].items():
        require(len(v) == 70 and statistics.median(v)==d['graph']['calibration'][k], 'threshold')
    for n,g in d['graph']['grid'].items():
        timing(g, [a+s for a in (KG,RG,QG,TG) for s in ('','_strict')], 14*int(n), False)
        cases = shuffled(403001, int(n), 5 if live else 1)
        require(sha256(b''.join(c.tokens for c in cases)).hexdigest()==g['sha256'], 'graph digest')
        require([c.label for c in cases] == g['labels'] and
                [c.kind for c in cases] == g['kinds'], 'changed evaluation labels')
        size = g['examples']
        require(size == len(g['labels']) == len(g['kinds']) == (70 if live else 14), 'graph size')
        for k,side in GRAPH_ARMS.items():
            row = g['rows'][side]
            require(row == assess([c.tokens for c in cases],row['raw'],SIGNAL[k],
                                  row['threshold'],g['labels'],g['kinds']), 'route replay')
            require(row['plain']==g['rows'][ONLY if k == ADJ else k] and
                    row['signal']==SIGNAL[k] and row['threshold']==d['graph']['calibration'][k],
                    'changed sidecar control')
            for v in (row['plain'],row['strict'],row['online'],*row['budget'].values()):
                hits = sum(a==b for a,b in zip(v['answers'],g['labels'],strict=True))
                require(hits==v['correct']==sum(v['by_kind'].values()) and
                        v['accuracy']==hits/size, 'label replay')
            require(all(x['calls']==size//2 for x in row['budget'].values()) and
                    row['plain']['calls']==0 and row['strict']['correct']==size, 'quota or oracle')


def speed(row, base, key, threshold):
    p = row['paired'][key][base]
    ratios = [x/y for x,y in zip(row['wall_us'][base],row['wall_us'][key],strict=True)]
    require(p['ratios']==ratios and p['median']==statistics.median(ratios) and
            p['wins']==sum(x>1 for x in ratios), 'invalid pair comparison')
    return (p['median'] >= threshold and p['wins'] >= 16 and
            all(row['rates'][key][unit] >= threshold*row['rates'][base][unit]
                for unit in ('tok_s','tok_j')))


def graph_effect(g):
    rows = g['rows']
    effect = {}
    for name in (KG, QG):
        branch, rope = rows[name], rows[RG]
        n = g['examples']
        hit = branch['budget']['nis']['correct']
        delta = dict(vs_rope=hit-rope['budget']['entropy']['correct'],
                     vs_random=hit-branch['budget']['random']['correct'],
                     vs_only=hit-rows[ONLY]['correct'],
                     online_vs_rope=branch['online']['correct']-rope['online']['correct'])
        matched = abs(branch['online']['calls']-rope['online']['calls']) <= .05*n
        rate_win = all(g['rates'][name+s][u] >= 1.05*g['rates'][RG+s][u]
                       for u in ('tok_s','tok_j') for s in ('','_strict'))
        ok = (min(delta['vs_rope'],delta['vs_random']) >= .02*n and delta['vs_only'] >= .2*n
              and matched and delta['online_vs_rope'] >= 0 and rate_win)
        effect[name] = dict(hit_margins=delta, matched_calls=matched, rate_win=rate_win, passed=ok)
    return effect


def decide(d):
    validate(d)
    if d['smoke']:
        d.update(verdict='CPU_SMOKE_ONLY', gates=dict.fromkeys(GATES,'UNMEASURED_CPU'))
        return
    r = d['resources']
    samples = r['raw_s_w_bytes']
    total = energy(samples, samples[0][0], samples[-1][0], 1)
    require(total['energy_j_per_tok'] == r['suite_joules'] and r['power_source']=='NVML'
            and all(0<b<LIMIT for _,_,b in samples), 'suite telemetry')
    clean = (d['oracle']['result']=='PASS' and d['live_checks']['parity']['maxima']['leak']==0
             and d['gpu']=='NVIDIA GeForce RTX 3080 Laptop GPU'
             and 0 < r['suite_wall_s'] <= d['wall_s'] <= 340
             and r['exit_allocated_bytes']==0 and 0<r['peak_allocated_bytes']<=r['peak_reserved_bytes']
             <=r['allocator_cap_bytes']<=ALLOC_LIMIT and 0<d['peak_host_rss_kib']<2**21
             and r['power_samples']==len(samples)
             and r['peak_sampled_board_bytes']==max(s[2] for s in samples)<LIMIT)
    core = conversion = safe = True
    effects = {}
    for seed, c in d['lm'].items():
        core &= c[ADJ]['drift']==0 and c[ADJ]['bpb']['1024'] <= c[DIAG]['bpb']['1024']-.10
        conversion &= (c[RANKQ]['pre_lut_logit_rel']<.02 and c[RANKQ]['delta_bpb']<=.05
                       and c[RANKQ]['drift']==0 and
                       max(x['relative_frobenius'] for x in c[RANKQ]['conversion'].values())<=.15)
        safe &= (c[MIX]['drift']==0 and c[MIX]['delta_bpb']<=.03 and
                 all(c[HEAD]['delta'][k]['max_abs']==0 and
                     c[MIX]['delta'][k]['by_layer_max_abs'][0]==0 and
                     c[MIX]['delta'][k]['max_abs'] <= .05 for k in ('p','beta')))
    for seed,c in d['words'].items():
        effects[seed] = {}
        for n in ('256','1024'):
            hits = {k:v['scores'][n]['correct'] for k,v in c.items()}
            core &= (hits[ADJ] == c[ADJ]['local_scores'][n]['correct'] == 576 and
                     max(hits[ROPE],hits[DIAG]) <= 57 and c[ADJ]['scores'][n]['null_correct']<=57)
            safe &= (hits[MIX] == hits[HEAD] == 576 and c[MIX]['scores'][n]['null_correct']<=57
                     and all(c[TRANS]['delta'][k]['max_abs']==c[HEAD]['delta'][k]['max_abs']==0
                             and c[MIX]['delta'][k]['max_abs']<=.01 for k in ('p','beta')))
            effects[seed][n] = {k:dict(lost_hits=hits[ADJ]-hits[k], destructive=hits[k]<hits[ADJ])
                                for k in WORD_MODES}
    for row in d["cached_quality"].values():
        b = row["bpb"]
        safe &= b[MIX] <= b[ADJ]+.10
        conversion &= b[RANKQ] <= b["rank_expanded"]+.10
    micro = all(x['wins']>=16 and x['median_paired_speedup']>(1.05 if k=='train' else 1.10)
                for k,x in d['micro'].items())
    joint_train = d['training']['rank_vs_free']
    conversion &= micro and joint_train['median']>1 and joint_train['wins']>=16
    gains = {n:{k:{b:speed(row[k],b,MIX,1.05) for b in (ROPE,ADJ)}
                for k in ('cached','combined')} for n,row in d['decode'].items()}
    joint = all(x for row in gains.values() for cell in row.values() for x in cell.values())
    graph = {n:graph_effect(g) for n,g in d['graph']['grid'].items()}
    routing = all(v['passed'] for n in ('1024','2048','4096') for v in graph[n].values())
    d['effects'] = dict(Control_Destructive_Interference_Check=effects, matched_graph=graph,
                        speed=gains, micro_survived=micro)
    ok = (clean,core,conversion,safe,joint,routing)
    d['gates'] = {k:'PASS' if v else 'KILL' for k,v in zip(GATES,ok,strict=True)}
    d['verdict'] = 'PASS' if all(ok) else 'KILL'
