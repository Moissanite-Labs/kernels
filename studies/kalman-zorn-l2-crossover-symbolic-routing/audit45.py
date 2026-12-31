"""CPU replay of the frozen verdict. Device access is never needed here."""
import copy
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1')
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from spec45 import (ROOT, ARMS, ROPE, KALMAN, ZORN, CELLS, GATES, STEPS, GPU,
                    CPU_RSS_KIB, GPU_RSS_KIB, ALLOC_LIMIT, MUTATIONS, require, seal, key)
from verdict45 import (decide, digest, replay_decode, hardware, check_rss, graph_pass,
                       scale_pass, replay_quality, replay_graph, crossover)
from runtime45 import energy, orders
from symbolic45 import SWAP, NULL, CANDIDATE
from braid40 import MIX


def authenticate(d):
    return digest({k:v for k,v in d.items() if k != 'receipt_sha256'})


def replay(d, sealed):
    result = decide(d, sealed)
    require(all(d[k] == v for k,v in result.items()), 'verdict replay')
    require(d['receipt_sha256'] == authenticate(d), 'receipt digest')


def fixture():
    """Positive unit test for live-only branches, never written as measurements."""
    from decode45 import layout
    trace = [[i/100, 100., 256*2**20] for i in range(1, 22001)]
    r = dict(hardware=dict(name=GPU, sm=[8,6], memory_bytes=8*2**30, l2_bytes=4*2**20),
             power_source='NVML', uuid='GPU-test', raw_s_w_bytes=trace, power_samples=len(trace),
             peak_sampled_board_bytes=trace[0][2], peak_allocated_bytes=2200*2**20,
             peak_reserved_bytes=2300*2**20, before_workspace_clear_bytes=0,
             exit_allocated_bytes=0, allocator_cap_bytes=ALLOC_LIMIT, suite_wall_s=221.,
             suite_joules=energy(trace, trace[0][0], trace[-1][0], 1)['energy_j_per_tok'])
    d = dict(device='cuda', decode={}, resources=r, wall_s=222.)
    start = 2.
    for i, (width, depth, length) in enumerate(CELLS):
        cell = layout(width, depth, length)
        cell.update(matched_input_max_relative=0., windows={a:[] for a in ARMS},
                    peak_allocated_bytes=r['peak_allocated_bytes'], peak_reserved_bytes=r['peak_reserved_bytes'],
                    probes={a:dict(graph=True, generated=[0]*STEPS, first=0,
                                   replay_max_relative=0.) for a in ARMS})
        if length == 256:
            cell['step_vs_reprefill'] = dict.fromkeys(ARMS, 0.)
        count = {ROPE:512, KALMAN:1600, ZORN:{256:1280,1024:1680,2048:2000,4096:2800}[width]}
        for order in orders(i):
            for arm in order:
                n = count[arm]*STEPS
                cell['windows'][arm].append(dict(**energy(trace, start, start+1.25, n),
                                                  warm_start_s=start-1., tok_s=n/1.25, replays=count[arm]))
                start += 2.5
        d['decode'][key(width,depth,length)] = cell
    rates, ratios = replay_decode(d)
    fit = crossover(rates, 4*2**20)
    require(fit['monotone'] and fit['d_star_bracket'] == [256,1024] and
            256 < fit['log_interpolated_d_star'] < 1024 and fit['fit']['us_per_MiB'] > 0,
            'crossover unit test')
    require(scale_pass(ratios,'tok_s',1.25) and scale_pass(ratios,'tok_j',1.20),
            'threshold equality')
    ratios[key(2048,4,256)]['incremental']['tok_s'] = 1.24999
    ratios[key(256,4,2048)]['joint']['tok_j'] = 1.99999
    require(not scale_pass(ratios,'tok_s',1.25) and not scale_pass(ratios,'tok_j',1.20),
            'threshold misses')
    graph = dict(accuracy=.95, innovation=.70, false_trigger=.04999, swap=0.)
    require(graph_pass({'L':graph}) and not any(graph_pass({'L':dict(graph, **{k:.05})})
            for k in ('swap','false_trigger')), 'graph threshold equality')
    check_rss(True, CPU_RSS_KIB+1)
    return d


def mutations(d, sealed):
    rejected = []
    def reject(name, fn, *args):
        try:
            fn(*args)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
            rejected.append(name)
            return
        raise ValueError('accepted mutation '+name)

    reject('seal', decide, d, 'bad')
    first = key(*CELLS[0])
    for name in ('missing_arm', 'missing_width', 'cache_growth', 'wrong_logits'):
        mutant = dict(d, decode=d['decode'].copy())
        item = mutant['decode'][first] = copy.deepcopy(d['decode'][first])
        if name == 'missing_arm':
            del item['probes'][ZORN]
        elif name == 'missing_width':
            del mutant['decode'][first]
        elif name == 'cache_growth':
            item['cache_bytes'][KALMAN] += 4
        else:
            item['matched_input_max_relative'] = .04
        reject(name, replay_decode, mutant)

    # Update local hashes as well so semantic checks have to find these changes.
    for name in ('word_hit', 'byte_drift'):
        obj = copy.deepcopy(d['quality'])
        if name == 'word_hit':
            obj['words']['811'][MIX]['1024']['correct'] -= 1
        else:
            obj['lm']['2303'][MIX]['drift'] += .1
        obj.pop('sha256')
        obj['sha256'] = digest(obj)
        reject(name, replay_quality, obj)
    for name in ('graph_label', 'pointer', 'matched_swap', 'decoy'):
        obj = copy.deepcopy(d['graph'])
        grid = obj['grid']['256']
        if name == 'graph_label':
            grid['meta']['labels'][0] ^= 1
        elif name == 'pointer':
            grid['raw']['positive'][0]['roles'][0] += 1.
        elif name == 'matched_swap':
            grid['arms'][SWAP]['answers'][0] ^= 1
        else:
            grid['arms'][NULL]['syntax']['calls'] += 1
        obj.pop('sha256')
        obj['sha256'] = digest(obj)
        reject(name, replay_graph, obj)

    sim = fixture()
    r = sim['resources']
    r['raw_s_w_bytes'][200][1] = 101.
    reject('energy_sample', hardware, r, 222.)
    r['raw_s_w_bytes'][200][1] = 100.
    sim['decode'][first]['windows'][ZORN][0]['energy_tok_per_j'] *= 2
    reject('energy_window', replay_decode, sim)
    reject('rss', check_rss, True, GPU_RSS_KIB)
    mutant = dict(d, gates={**d['gates'], 'KG-1':'INVALIDATED'})
    mutant['receipt_sha256'] = authenticate(mutant)
    reject('gate', replay, mutant, sealed)
    r['exit_allocated_bytes'] = 1
    reject('exit_allocation', hardware, r, 222.)
    r['exit_allocated_bytes'] = 0
    stamp = r['raw_s_w_bytes'][4][0]
    r['raw_s_w_bytes'][4][0] = 300.
    reject('trace_order', hardware, r, 222.)
    r['raw_s_w_bytes'][4][0] = stamp
    item = sim['decode'][first]['windows'][ZORN][0]
    count = item['replays']+1
    item.update(energy(r['raw_s_w_bytes'], item['start_s'], item['end_s'], count*STEPS),
                tok_s=count*STEPS/1.25, replays=count)
    reject('batch_count', replay_decode, sim)
    require(rejected == list(MUTATIONS), 'incomplete mutation suite')
    return dict(replay=True, rejected=rejected)


def read_receipt(path):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), 'duplicate JSON key')
        return result
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def audit(path):
    sealed = seal()
    d = read_receipt(path)
    replay(d, sealed)
    tests = mutations(d, sealed)
    require(tests == d['audit'], 'inconsistent audit summary')
    return dict(**tests, result='PASS', mutation_count=len(tests['rejected']),
                receipt_sha256=d['receipt_sha256'], prereg_sha256=sealed,
                verdict=d['verdict'], gates=d['gates'])


if __name__ == '__main__':
    import torch
    torch.set_num_threads(1)
    require(len(sys.argv) <= 2, 'usage: audit45.py [receipt.json]')
    result = audit(Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT/'verification/CPU_SMOKE.json')
    require(not torch.cuda.is_initialized(), 'unexpected CUDA')
    print(json.dumps(dict(**result, cuda_initialized=False), sort_keys=True, indent=2))
