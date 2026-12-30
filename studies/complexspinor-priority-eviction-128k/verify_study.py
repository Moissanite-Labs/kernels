"""CPU-only verifier for the ComplexSpinor priority-eviction 128K study.

Pure standard library. Recomputes every claimed metric directly from the
staged CSV and JSON artifacts: the pooled CUDA-graph serving rates and
strict win counts, the 16K/32K/64K/128K exact hit rates and write
accounting, the discrete write-margin collapse, relation retention, the
adversarial overwrite/overflow/no-drift tests, the archived grid
regression, prefill timing, device operation counts, serving and long
replay parity, worker teardown and board energy, the validation lock
selection, and the decision record. Full mode also verifies the sealed
SHA256SUMS inventory, the preregistration and lock seals, WEIGHTS=0
hygiene, zero bare asserts, and the R4 receipts. It never calls CUDA and
never performs neural inference. Full GPU re-execution requires an
NVIDIA GPU and artifacts that are not distributed, as documented in
REPRODUCE.md.
"""
import ast
import csv
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from decimal import Decimal as D
from decimal import ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEX64 = re.compile(r'^[0-9a-f]{64}$')
FLAGS = (('-I', '-B'), ('-I', '-O', '-B'), ('-I', '-B', '-W', 'error'))
TOOLS = ('verify_study', 'mutate_study')
SEEDS = ('24017', '24043', '24089')
BATCHES = (1, 8, 32, 64, 128)
ARMS = ('A-precast', 'C-precast', 'FIFO-32', 'MINMARG-32', 'FIFO-128',
        'MINMARG-128', 'TAU-MINMARG-32')
READERS = ('FIFO-32', 'MINMARG-32', 'FIFO-128', 'MINMARG-128', 'TAU-MINMARG-32')
LENGTHS = (16384, 32768, 65536, 131072)
TASKS = ('one', 'two', 'three', 'four', 'overwrite', 'passive')
GRID_T = {'2048': (2048, 4096), '4096': (4096, 8192)}
FORBIDDEN_SUFFIXES = ('.npz', '.npy', '.pt', '.pth', '.bin', '.safetensors',
                      '.onnx', '.so', '.o', '.a', '.cubin', '.ptx', '.ttir',
                      '.ttgir', '.llir', '.gz', '.log', '.pyc')
FORBIDDEN_DIRS = {'build', 'inputs', 'raw', 'snapshots', 'weights',
                  '__pycache__', '.cache'}
MAX_TOTAL_BYTES = 2 * 1024 * 1024
LOCAL_MODULES = {'verify_study', 'mutate_study', 'run_r4'}
REL_TOL = D('1e-12')
STAT_TOL = D('1e-9')
DEVICE_OPS_RAW_ROWS = 11544
DEVICE_OPS_RAW_SHA256 = '1dc7a49864b1e127e6670a67ec7f471bed174bc7d6a485824da6966a02c07507'
ORIGINAL_PREREG_SHA256 = 'aa6128fbd39051997eb639d2ff093db08ebc69d60e09d6937b93c85ef9962013'

# Claimed exact hit counts out of 1,152 per length, from the report.
CLAIMED_HITS = {
    'FIFO-32': (1098, 1072, 193, 82),
    'MINMARG-32': (1098, 1086, 669, 229),
    'FIFO-128': (1098, 1098, 1099, 1101),
    'MINMARG-128': (1098, 1098, 1099, 1101),
    'TAU-MINMARG-32': (1098, 1086, 669, 229),
}
CLAIMED_UNLIMITED = (1098, 1098, 1099, 1101)


class Failure(Exception):
    pass


def check(cond, msg):
    if not cond:
        raise Failure(msg)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n').encode()


def read_csv(name):
    with open(ROOT / name, newline='') as handle:
        return list(csv.DictReader(handle))


def load_json(name):
    return json.loads((ROOT / name).read_text())


def close(a, b, tol=REL_TOL):
    a, b = D(a), D(b)
    if b == 0:
        return abs(a) <= tol
    return abs(a - b) / abs(b) <= tol


def quantized(value, places):
    return str(D(value).quantize(D(1).scaleb(-places), rounding=ROUND_HALF_UP))


def pct(hits, total, places=2):
    return quantized(D(100) * D(hits) / D(total), places)


def by(rows, *keys):
    out = {}
    for row in rows:
        out[tuple(row[k] for k in keys)] = row
    return out


def strict_win(row, ref):
    """Strict simultaneous win: throughput up, tok/J up, peak down."""
    return (D(row['tok_s']) > D(ref['tok_s'])
            and D(row['tok_J']) > D(ref['tok_J'])
            and int(row['peak']) < int(ref['peak']))


# ---------------------------------------------------------------- serving

def check_serving_rows(serving):
    """Every per-seed derived column recomputes from the raw fields."""
    check(len(serving) == len(SEEDS) * len(BATCHES) * len(ARMS), 'serving row count')
    idx = by(serving, 'seed', 'arm', 'B')
    check(set(idx) == {(s, a, str(b)) for s in SEEDS for a in ARMS for b in BATCHES},
          'serving key set')
    for (s, arm, b), r in idx.items():
        ns, toks = D(r['ns']), D(r['tokens'])
        peak, jou = D(r['peak']), D(r['joules'])
        check(close(jou, D(r['twice_mW_ns']) / D(2) / D(10) ** 12), f'joules {s}/{arm}/{b}')
        check(close(D(r['us_step']), D(b) * ns / toks / 1000), f'us_step {s}/{arm}/{b}')
        check(close(D(r['tok_s']), toks / (ns / D(10) ** 9)), f'tok_s {s}/{arm}/{b}')
        check(close(D(r['MiB']), peak / D(2) ** 20), f'MiB {s}/{arm}/{b}')
        check(close(D(r['J_tok']), jou / toks), f'J_tok {s}/{arm}/{b}')
        check(close(D(r['tok_J']), toks / jou), f'tok_J {s}/{arm}/{b}')
        check(close(D(r['board_W']), jou / (ns / D(10) ** 9)), f'board_W {s}/{arm}/{b}')
        ref_c = idx[(s, 'C-precast', b)]
        ref_f = idx[(s, 'FIFO-32', b)]
        ref_a = idx[(s, 'A-precast', b)]
        check(close(D(r['delta_C_us']), D(r['us_step']) - D(ref_c['us_step'])),
              f'delta_C_us {s}/{arm}/{b}')
        check(close(D(r['delta_FIFO_us']), D(r['us_step']) - D(ref_f['us_step'])),
              f'delta_FIFO_us {s}/{arm}/{b}')
        check(close(D(r['speedup_A']), D(r['tok_s']) / D(ref_a['tok_s'])),
              f'speedup_A {s}/{arm}/{b}')
        check(close(D(r['efficiency_A']), D(r['tok_J']) / D(ref_a['tok_J'])),
              f'efficiency_A {s}/{arm}/{b}')
        check(int(r['win']) == (1 if strict_win(r, ref_a) else 0),
              f'win flag {s}/{arm}/{b}')
    return idx


def check_pooled(serving_idx, pooled):
    """Recompute every pooled rate from the per-seed rows and verify wins."""
    check(len(pooled) == len(BATCHES) * len(ARMS), 'pooled row count')
    pool = by(pooled, 'arm', 'B')
    check(set(pool) == {(a, str(b)) for a in ARMS for b in BATCHES}, 'pooled key set')
    for (arm, b), p in pool.items():
        rows = [serving_idx[(s, arm, b)] for s in SEEDS]
        check(sum(int(r['tokens']) for r in rows) == int(p['tokens']), f'pooled tokens {arm}/{b}')
        check(sum(int(r['ns']) for r in rows) == int(p['ns']), f'pooled ns {arm}/{b}')
        check(sum(int(r['twice_mW_ns']) for r in rows) == int(p['twice_mW_ns']),
              f'pooled twice_mW_ns {arm}/{b}')
        check(sum(int(r['samples']) for r in rows) == int(p['samples']), f'pooled samples {arm}/{b}')
        check(max(int(r['peak']) for r in rows) == int(p['peak']), f'pooled peak {arm}/{b}')
        check(statistics.median(int(r['ops']) for r in rows) == int(p['ops']),
              f'pooled ops {arm}/{b}')
        tokens, ns = D(p['tokens']), D(p['ns'])
        joules = sum(D(r['joules']) for r in rows)
        check(close(D(p['joules']), joules), f'pooled joules {arm}/{b}')
        check(close(D(p['us_step']), D(b) * ns / tokens / 1000), f'pooled us_step {arm}/{b}')
        check(close(D(p['tok_s']), tokens / (ns / D(10) ** 9)), f'pooled tok_s {arm}/{b}')
        check(close(D(p['MiB']), D(p['peak']) / D(2) ** 20), f'pooled MiB {arm}/{b}')
        check(close(D(p['J_tok']), joules / tokens), f'pooled J_tok {arm}/{b}')
        check(close(D(p['tok_J']), tokens / joules), f'pooled tok_J {arm}/{b}')
        check(close(D(p['board_W']), joules / (ns / D(10) ** 9)), f'pooled board_W {arm}/{b}')
        pc, pf, pa = pool[('C-precast', b)], pool[('FIFO-32', b)], pool[('A-precast', b)]
        check(close(D(p['delta_C_us']), D(p['us_step']) - D(pc['us_step'])),
              f'pooled delta_C_us {arm}/{b}')
        check(close(D(p['delta_FIFO_us']), D(p['us_step']) - D(pf['us_step'])),
              f'pooled delta_FIFO_us {arm}/{b}')
        check(close(D(p['speedup_A']), D(p['tok_s']) / D(pa['tok_s'])),
              f'pooled speedup_A {arm}/{b}')
        check(close(D(p['efficiency_A']), D(p['tok_J']) / D(pa['tok_J'])),
              f'pooled efficiency_A {arm}/{b}')
        wins = sum(1 for r in rows
                   if strict_win(r, serving_idx[(r['seed'], 'A-precast', b)]))
        check(int(p['wins']) == wins, f'pooled wins {arm}/{b}')
        check(int(p['win']) == (1 if strict_win(p, pa) else 0), f'pooled win flag {arm}/{b}')
    # Strict simultaneous wins against A-precast for all five readers.
    seed_wins = pooled_wins = 0
    for arm in READERS:
        for b in BATCHES:
            bs = str(b)
            for s in SEEDS:
                seed_wins += strict_win(serving_idx[(s, arm, bs)],
                                        serving_idx[(s, 'A-precast', bs)])
            pooled_wins += strict_win(pool[(arm, bs)], pool[('A-precast', bs)])
    check(seed_wins == len(READERS) * len(SEEDS) * len(BATCHES), '15/15 seed-batch wins per reader')
    check(pooled_wins == len(READERS) * len(BATCHES), '5/5 pooled wins per reader')
    # Headline rates at B=128.
    f128, a128, m32 = pool[('FIFO-128', '128')], pool[('A-precast', '128')], pool[('MINMARG-32', '128')]
    check(quantized(f128['tok_s'], 1) == '316737.7', 'FIFO-128 B=128 tok/s')
    check(quantized(f128['tok_J'], 2) == '5761.56', 'FIFO-128 B=128 tok/J')
    check(quantized(f128['MiB'], 3) == '44.087', 'FIFO-128 B=128 MiB')
    check(quantized(a128['tok_s'], 1) == '5996.5', 'A-precast B=128 tok/s')
    check(quantized(a128['tok_J'], 2) == '75.15', 'A-precast B=128 tok/J')
    check(quantized(a128['MiB'], 3) == '4136.161', 'A-precast B=128 MiB')
    check(quantized(D(m32['tok_s']) / D(a128['tok_s']), 2) == '51.98', 'MINMARG-32 tok/s ratio')
    check(quantized(D(m32['tok_J']) / D(a128['tok_J']), 2) == '75.60', 'MINMARG-32 tok/J ratio')
    return {'seed_batch_strict_wins': seed_wins, 'pooled_strict_wins': pooled_wins,
            'b128_fifo128_tok_s': quantized(f128['tok_s'], 1),
            'b128_fifo128_tok_j': quantized(f128['tok_J'], 2),
            'b128_minmarg32_tok_s_ratio': quantized(D(m32['tok_s']) / D(a128['tok_s']), 2),
            'b128_minmarg32_tok_j_ratio': quantized(D(m32['tok_J']) / D(a128['tok_J']), 2)}


# ------------------------------------------------------------- long context

LONG_FIELDS = ('total', 'hits', 'exact', 'off', 'queries', 'unlimited', 'rescued',
               'gained', 'lost', 'evictions', 'true_evicted')


def check_long(long_rows, long_seeds):
    """16K/32K/64K/128K exact hit rates, write accounting and attribution."""
    check(len(long_rows) == 189, 'long row count')
    idx = by(long_rows, 'T', 'task', 'arm')
    for t in LENGTHS:
        for arm in ARMS:
            if arm == 'A-precast' and t == 131072:
                check((str(t), 'all', arm) not in idx, 'A-precast timed only at 128K')
                continue
            keys = {(str(t), task, arm) for task in TASKS + ('all',)}
            check(keys <= set(idx), f'long keys {t}/{arm}')
    all_rows = {k: v for k, v in idx.items() if k[1] == 'all'}
    # Claimed hit rates and unlimited replay.
    for arm, claimed in CLAIMED_HITS.items():
        for t, hits in zip(LENGTHS, claimed):
            r = all_rows[(str(t), 'all', arm)]
            check(int(r['hits']) == hits and int(r['total']) == 1152, f'{arm} {t} hits')
            check(close(D(r['accuracy']), D(hits) / D(1152)), f'{arm} {t} accuracy')
            check(int(r['unlimited']) == CLAIMED_UNLIMITED[LENGTHS.index(t)],
                  f'{arm} {t} unlimited replay')
            check(int(r['queries']) == 1152, f'{arm} {t} questions detected')
    for t in LENGTHS:
        for arm in ('A-precast', 'C-precast'):
            if (str(t), 'all', arm) in all_rows:
                check(int(all_rows[(str(t), 'all', arm)]['hits']) == 0, f'{arm} {t} zero')
    # Write accounting claims at 64K and 128K.
    accounting = {
        (65536, 'FIFO-32'): dict(exact=17990, off=26462, evictions=6302, true_evicted=2697,
                                 rescued=906, reject_off=0, reject_true=0),
        (65536, 'MINMARG-32'): dict(exact=17990, off=26462, evictions=6176, true_evicted=2914,
                                    rescued=430, reject_off=80, reject_true=44),
        (65536, 'FIFO-128'): dict(exact=17990, off=26462, evictions=0, true_evicted=0,
                                  rescued=0, reject_off=0, reject_true=0),
        (65536, 'MINMARG-128'): dict(exact=17990, off=26462, evictions=0, true_evicted=0,
                                     rescued=0, reject_off=0, reject_true=0),
        (65536, 'TAU-MINMARG-32'): dict(exact=17990, off=26386, evictions=6120, true_evicted=2914,
                                        rescued=430, reject_off=74, reject_true=44),
        (131072, 'FIFO-32'): dict(exact=18047, off=53678, evictions=30456, true_evicted=8232,
                                  rescued=1019, reject_off=0, reject_true=0),
        (131072, 'MINMARG-32'): dict(exact=18047, off=53678, evictions=25090, true_evicted=7956,
                                     rescued=872, reject_off=3574, reject_true=1677),
        (131072, 'FIFO-128'): dict(exact=18047, off=53678, evictions=0, true_evicted=0,
                                   rescued=0, reject_off=0, reject_true=0),
        (131072, 'MINMARG-128'): dict(exact=18047, off=53678, evictions=0, true_evicted=0,
                                      rescued=0, reject_off=0, reject_true=0),
        (131072, 'TAU-MINMARG-32'): dict(exact=18047, off=53480, evictions=25008, true_evicted=7956,
                                         rescued=872, reject_off=3476, reject_true=1677),
    }
    for (t, arm), fields in accounting.items():
        r = all_rows[(str(t), 'all', arm)]
        for f, v in fields.items():
            check(int(r[f]) == v, f'write accounting {arm} {t} {f}')
    # 64K FIFO-32 attribution: 193 + 906 = 1,099 recoverable of 959 misses.
    f64 = all_rows[('65536', 'all', 'FIFO-32')]
    check(int(f64['hits']) + int(f64['rescued']) == int(f64['unlimited']) == 1099,
          '64K recoverable answers')
    check(1152 - int(f64['hits']) == 959, '64K misses')
    check(pct(1099, 1152) == '95.40', '64K recoverable rate')
    # Paired gains and losses.
    check(int(all_rows[('65536', 'all', 'MINMARG-32')]['gained']) == 484, '64K gained')
    check(int(all_rows[('65536', 'all', 'MINMARG-32')]['lost']) == 8, '64K lost')
    check(int(all_rows[('131072', 'all', 'MINMARG-32')]['gained']) == 171, '128K gained')
    check(int(all_rows[('131072', 'all', 'MINMARG-32')]['lost']) == 24, '128K lost')
    # First-missing-link attribution for MINMARG-32 misses.
    attribution = {
        65536: dict(loss_prose_higher=182, loss_prose_tie=59, loss_fact_higher=131,
                    loss_fact_tie=58, loss_gate=0, absent_link=51, wrong_link=2, misses=483),
        131072: dict(loss_prose_higher=377, loss_prose_tie=252, loss_fact_higher=122,
                     loss_fact_tie=87, loss_gate=34, absent_link=51, wrong_link=0, misses=923),
    }
    for t, fields in attribution.items():
        r = all_rows[(str(t), 'all', 'MINMARG-32')]
        for f, v in fields.items():
            if f == 'misses':
                check(1152 - int(r['hits']) == v, f'{t} total misses')
            else:
                check(int(r[f]) == v, f'{t} attribution {f}')
        check(int(r['rescued_clean']) == int(r['rescued']), f'{t} clean rescues')
    # Suite rows sum to the pooled row; per-seed rows sum to the suite rows.
    for t in LENGTHS:
        for arm in ARMS:
            if arm == 'A-precast' and t == 131072:
                continue
            total = all_rows[(str(t), 'all', arm)]
            for f in LONG_FIELDS:
                check(sum(int(idx[(str(t), task, arm)][f]) for task in TASKS) == int(total[f]),
                      f'suite sum {arm} {t} {f}')
    check(len(long_seeds) == 486, 'long seed row count')
    seed_idx = by(long_seeds, 'seed', 'T', 'task', 'arm')
    check(len(seed_idx) == 486, 'long seed keys')
    agg = defaultdict(lambda: defaultdict(int))
    for (s, t, task, arm), r in seed_idx.items():
        for f in LONG_FIELDS:
            agg[(t, task, arm)][f] += int(r[f])
    for k, fields in agg.items():
        r = idx[k]
        for f in LONG_FIELDS:
            check(int(r[f]) == fields[f], f'seed sum {k} {f}')
    return {'hits_128k_fifo128': 1101, 'hits_128k_fifo32': 82,
            'hits_128k_minmarg32': 229, 'evictions_128k_fifo32': 30456,
            'evictions_128k_fifo128': 0, 'exact_facts_128k': 18047,
            'prose_writes_128k': 53678, 'recoverable_64k': 1099}


# ------------------------------------------------------- margins and tails

def type7_quantile(values, q):
    """Type-7 empirical quantile of an expanded sorted value list."""
    n = len(values)
    check(n > 0, 'empty quantile input')
    if n == 1:
        return values[0]
    pos = D(q) * (n - 1)
    lo = int(pos)
    frac = pos - lo
    if lo + 1 >= n:
        return values[-1]
    return values[lo] + (values[lo + 1] - values[lo]) * frac


def check_margins(histogram, margins, tail):
    """The discrete margin collapse, distribution statistics and crossovers."""
    hist = defaultdict(list)
    for r in histogram:
        hist[(r['T'], r['seed'], r['kind'])].append((D(r['margin']), int(r['count'])))
    check(len(histogram) == 152, 'histogram row count')
    # Pooled 'all' rows equal the sum over the three seeds.
    agg = defaultdict(Counter)
    for r in histogram:
        if r['seed'] != 'all':
            agg[(r['T'], r['kind'])][r['margin']] += int(r['count'])
    for r in histogram:
        if r['seed'] == 'all':
            check(agg[(r['T'], r['kind'])][r['margin']] == int(r['count']),
                  f"histogram pooled row {r['T']}/{r['kind']}")
    # MARGINS.csv recomputes exactly from the weighted HISTOGRAM values.
    check(len(margins) == 32, 'margins row count')
    quantiles = (('p01', D('0.01')), ('p05', D('0.05')), ('p10', D('0.10')),
                 ('p25', D('0.25')), ('p50', D('0.50')), ('p75', D('0.75')),
                 ('p90', D('0.90')), ('p95', D('0.95')), ('p99', D('0.99')))
    per_seed_values = defaultdict(set)
    for r in margins:
        key = (r['T'], r['seed'], r['kind'])
        xs = hist[key]
        n = sum(c for _, c in xs)
        check(n == int(r['n']), f'margins n {key}')
        check(len(xs) == int(r['distinct']), f'margins distinct {key}')
        mean = sum(v * c for v, c in xs) / n
        var = sum(c * (v - mean) ** 2 for v, c in xs) / n
        check(close(mean, r['mean'], STAT_TOL), f'margins mean {key}')
        check(close(var.sqrt(), r['std'], STAT_TOL), f'margins std {key}')
        check(min(v for v, _ in xs) == D(r['min']), f'margins min {key}')
        check(max(v for v, _ in xs) == D(r['max']), f'margins max {key}')
        values = sorted(v for v, c in xs for _ in range(c))
        for col, q in quantiles:
            check(close(type7_quantile(values, q), r[col], STAT_TOL),
                  f'margins {col} {key}')
        if r['seed'] != 'all':
            per_seed_values[r['seed']].update(v for v, _ in xs)
    # The collapse: each seed exposes only a handful of discrete margins,
    # identical at every length; exact-fact writes show exactly three.
    check(len(per_seed_values) == 3, 'margin seed count')
    for seed, values in per_seed_values.items():
        check(len(values) <= 4, f'discrete margin count {seed}')
    for r in margins:
        if r['seed'] != 'all' and r['kind'] == 'exact':
            check(int(r['distinct']) == 3, f"exact margins per seed {r['T']}/{r['seed']}")
    for seed in SEEDS:
        per_t = {t: set() for t in LENGTHS}
        for r in histogram:
            if r['seed'] == seed:
                per_t[int(r['T'])].add(r['margin'])
        sets = [per_t[t] for t in LENGTHS]
        check(all(s == sets[0] for s in sets), f'margin values stable across lengths {seed}')
    # Tail crossovers: max prose margin strictly above min exact-fact margin.
    check(len(tail) == 16, 'tail row count')
    for r in tail:
        n, higher, equal = int(r['n']), int(r['higher']), int(r['equal'])
        check(int(r['both']) == higher + equal, f"tail both {r['T']}/{r['seed']}")
        check(close(D(r['crossover']), D(higher) / D(n), STAT_TOL),
              f"tail crossover {r['T']}/{r['seed']}")
        check(n == (1152 if r['seed'] == 'all' else 384), f"tail n {r['T']}/{r['seed']}")
    all_tail = {int(r['T']): r for r in tail if r['seed'] == 'all'}
    check(int(all_tail[16384]['higher']) == 1126, '16K strict crossover count')
    check(pct(1126, 1152) == '97.74', '16K strict crossover rate')
    for t in (32768, 65536, 131072):
        check(int(all_tail[t]['higher']) == 1152 and int(all_tail[t]['equal']) == 0,
              f'{t} full crossover')
    return {'distinct_margins_per_seed': {s: len(v) for s, v in per_seed_values.items()},
            'crossover_64k': '1152/1152', 'crossover_128k': '1152/1152'}


# ---------------------------------------------------- relations, adversaries

def check_relations(relations):
    """Relation retention at 32 slots, 128K."""
    check(len(relations) == 12, 'relations row count')
    idx = by(relations, 'T', 'relation')
    for (t, rel), r in idx.items():
        check(close(D(r['survival']), D(r['retained']) / D(r['extracted']), STAT_TOL),
              f'survival {t}/{rel}')
    claimed = {'mentor': (6048, 58, '0.96'), 'partner': (5917, 2559, '43.25'),
               'friend': (5892, 5642, '95.76')}
    for rel, (extracted, retained, rate) in claimed.items():
        r = idx[('131072', rel)]
        check(int(r['extracted']) == extracted, f'{rel} extracted')
        check(int(r['retained']) == retained, f'{rel} retained')
        check(pct(retained, extracted) == rate, f'{rel} retention rate')
    return {'mentor_128k': '0.96', 'partner_128k': '43.25', 'friend_128k': '95.76'}


def check_adversaries(overwrite, overflow, probes, no_drift):
    """Lower-margin hits, genuine overflow, probes and no-drift replay."""
    check(len(overwrite) == 3, 'overwrite row count')
    sums = {f: sum(int(r[f]) for r in overwrite)
            for f in ('total', 'both', 'lower', 'updated', 'query_hit', 'lower_hit')}
    check(sums['lower'] == 167 and sums['updated'] == 167 and sums['lower_hit'] == 167,
          '167/167 lower-margin hits updated and answered')
    check(sums['both'] == 167 and sums['total'] == 192 and sums['query_hit'] == 190,
          'overwrite probe totals')
    for r in overwrite:
        check(int(r['lower']) == int(r['updated']) == int(r['lower_hit']),
              f"overwrite seed {r['seed']}")
    # Genuine overflow retention.
    check(len(overflow) == 48, 'overflow row count')
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for r in overflow:
        a = agg[(r['n'], r['arm'], r['mode'])]
        a[0] += int(r['extracted'])
        a[1] += int(r['retained'])
        a[2] += int(r['first_half'])
        a[3] += int(r['last_half'])
        check(int(r['first_half']) + int(r['last_half']) == int(r['retained']),
              f"overflow halves {r['seed']}/{r['n']}/{r['arm']}/{r['mode']}")
    expected = {
        ('40', 'FIFO-32', 'injected'): (120, 96), ('40', 'MINMARG-32', 'injected'): (120, 96),
        ('40', 'FIFO-128', 'injected'): (120, 120), ('40', 'MINMARG-128', 'injected'): (120, 120),
        ('48', 'FIFO-32', 'injected'): (144, 96), ('48', 'MINMARG-32', 'injected'): (144, 96),
        ('48', 'FIFO-128', 'injected'): (144, 144), ('48', 'MINMARG-128', 'injected'): (144, 144),
        ('40', 'FIFO-32', 'text'): (115, 96), ('40', 'MINMARG-32', 'text'): (115, 96),
        ('40', 'FIFO-128', 'text'): (115, 115), ('40', 'MINMARG-128', 'text'): (115, 115),
        ('48', 'FIFO-32', 'text'): (144, 96), ('48', 'MINMARG-32', 'text'): (144, 96),
        ('48', 'FIFO-128', 'text'): (144, 144), ('48', 'MINMARG-128', 'text'): (144, 144),
    }
    for k, (extracted, retained) in expected.items():
        check(tuple(agg[k][:2]) == (extracted, retained), f'overflow {k}')
    # Intervention probes: complete grid, slot geometry.
    check(len(probes) == 60, 'probes row count')
    pidx = by(probes, 'seed', 'kind', 'arm')
    check(set(pidx) == {(s, k, a) for s in SEEDS
                        for k in ('lower', 'tie', 'reject', 'clean')
                        for a in ('FIFO-32', 'MINMARG-32', 'FIFO-128', 'MINMARG-128', 'keep')},
          'probes key set')
    for (s, k, a), r in pidx.items():
        size = 33 if (a in ('FIFO-128', 'MINMARG-128') and k != 'clean') else 32
        check(int(r['size']) == size, f'probes size {s}/{k}/{a}')
    # No-drift replay: identical values under unthresholded policies.
    check(len(no_drift) == 7, 'no-drift row count')
    prompts = defaultdict(int)
    for r in no_drift:
        check(int(r['tape_changes']) == 0 and int(r['decode_changes']) == 0,
              f"no-drift changes {r['T']}/{r['arm']}")
        check(int(r['decode_bytes']) == 7 * int(r['prompts']), f"no-drift bytes {r['T']}/{r['arm']}")
        prompts[r['arm']] += int(r['prompts'])
    check(prompts['MINMARG-32'] == 2446, '2,446 eligible 32-slot prompts')
    check(prompts['MINMARG-128'] == 4608, '4,608 eligible 128-slot prompts')
    return {'lower_margin_hits': 167, 'overflow_40_m32': '96/120',
            'overflow_40_m128': '120/120', 'overflow_48_m32': '96/144',
            'overflow_48_m128': '144/144', 'no_drift_32': 2446, 'no_drift_128': 4608}


# ------------------------------------------------------------------ archive

def check_archive(archive, g5, cuts, grids):
    """Archived 2K-4K and 4K-8K grids: zero regression across five readers."""
    check(len(archive) == 75, 'archive row count')
    aidx = by(archive, 'arm', 'T', 'task')
    check(set(aidx) == {(a, str(t), task) for a in READERS for t in (2048, 4096, 8192)
                        for task in ('one', 'two', 'three', 'overwrite', 'passive')},
          'archive key set')
    agg = defaultdict(lambda: defaultdict(int))
    for (arm, t, task), r in aidx.items():
        for f in ('G2', 'hit', 'total', 'changed', 'span_changed', 'removed',
                  'cuts', 'seven_changed'):
            agg[(arm, t)][f] += int(r[f])
    check(len(g5) == 220, 'g5 row count')
    g5_passed = Counter((r['arm'], r['grid']) for r in g5 if r['passed'] == '1')
    check(all(v == 22 for v in g5_passed.values()) and len(g5_passed) == 10,
          'g5 controls per arm and grid')
    check(len(cuts) == 2160, 'cuts row count')
    cut_counts = Counter((r['arm'], r['T']) for r in cuts)
    check(set(cut_counts.values()) == {120} and len(cut_counts) == 18, 'cuts per arm and T')
    for r in cuts:
        check(r['exact'] == '1' and D(r['max_abs']) == 0
              and r['original'] == r['alternate'], f"cut exact {r['arm']}/{r['T']}/{r['index']}")
    check(len(grids) == 10, 'grids row count')
    for r in grids:
        arm, grid = r['arm'], r['grid']
        ts = GRID_T[grid]
        for f in ('G2', 'hit', 'total', 'changed', 'span_changed', 'removed',
                  'cuts', 'seven_changed'):
            check(sum(agg[(arm, str(t))][f] for t in ts) == int(r[f]),
                  f'grids {arm}/{grid} {f}')
        check(g5_passed[(arm, grid)] == int(r['G5']), f'grids {arm}/{grid} G5')
        check(int(r['total']) == 7680, f'grids {arm}/{grid} total')
        check(int(r['G2']) == 10 and int(r['G5']) == 22 and int(r['cuts']) == 240,
              f'grids {arm}/{grid} gates')
        check(int(r['changed']) == 0 and int(r['span_changed']) == 0
              and int(r['seven_changed']) == 0, f'grids {arm}/{grid} zero drift')
        expected_hit = 7581 if grid == '2048' else 7573
        check(int(r['hit']) == expected_hit, f'grids {arm}/{grid} hits')
        expected_removed = 40 if (arm == 'TAU-MINMARG-32' and grid == '2048') else (
            28 if arm == 'TAU-MINMARG-32' else 0)
        check(int(r['removed']) == expected_removed, f'grids {arm}/{grid} removed')
    return {'grids': '10/10 rows', 'hits_2k4k': 7581, 'hits_4k8k': 7573,
            'g2': '10/10', 'g5': '22/22', 'cuts': '240/240'}


def check_replication(a_replication, decisions):
    """The supplementary fresh A-control rerun matches the pinned archive."""
    check(len(a_replication) == 54, 'replication row count')
    ridx = by(a_replication, 'seed', 'T', 'task')
    check(set(ridx) == {(s, str(t), task) for s in SEEDS for t in (16384, 32768, 65536)
                        for task in TASKS}, 'replication key set')
    total = 0
    for r in a_replication:
        check(int(r['n']) == 64, 'replication cell size')
        check(int(r['hits']) == 0 and int(r['score_changes']) == 0
              and int(r['byte_diffs']) == 0, f"replication zero {r['seed']}/{r['T']}/{r['task']}")
        total += int(r['n'])
    check(total == 3456, 'replication total')
    rep = decisions['A_repeat']
    check(rep == {'byte_diffs': 0, 'changed': 0, 'hits': 0, 'total': 3456},
          'decisions A_repeat')
    return {'a_repeat_total': 3456, 'a_repeat_diffs': 0}


# ------------------------------------------------------------- parity, energy

def check_parity(parity, online, decisions):
    """Zero discrete differences on serving bytes and long replay positions."""
    check(len(parity) == 75, 'parity row count')
    pidx = by(parity, 'seed', 'arm', 'B')
    check(set(pidx) == {(s, a, str(b)) for s in SEEDS for a in READERS for b in BATCHES},
          'parity key set')
    per_arm = defaultdict(lambda: [0, 0, 0, 0])
    for (s, arm, b), r in pidx.items():
        a = per_arm[arm]
        a[0] += int(r['bytes'])
        a[1] += int(r['greedy'])
        a[2] += int(r['copy'])
        a[3] += int(r['action'])
    for arm in READERS:
        check(per_arm[arm] == [67104, 0, 0, 0], f'parity {arm}')
    check(sum(v[0] for v in per_arm.values()) == 335520, 'parity total bytes')
    check(len(online) == 60, 'online row count')
    oidx = by(online, 'seed', 'T', 'arm')
    check(set(oidx) == {(s, str(t), a) for s in SEEDS for t in LENGTHS for a in READERS},
          'online key set')
    per_arm = defaultdict(lambda: [0, 0])
    for (s, t, arm), r in oidx.items():
        for f in ('copy_diffs', 'action_diffs', 'slot_diffs', 'table_diffs', 'bulk_diffs'):
            check(int(r[f]) == 0, f'online {f} {s}/{t}/{arm}')
        per_arm[arm][0] += int(r['positions'])
        per_arm[arm][1] += int(r['independent_detector_positions'])
    for arm in READERS:
        check(per_arm[arm] == [283115520, 4423680], f'online positions {arm}')
    for arm in READERS:
        d = decisions['arms'][arm]
        check(d['serving_bytes'] == 67104 and d['serving_diffs'] == 0, f'decisions serving {arm}')
        check(d['positions'] == 283115520 and d['online_diffs'] == 0, f'decisions online {arm}')
        check(d['paired_wins'] == 15 and d['pooled_wins'] == 5, f'decisions wins {arm}')
        check(d['grids'] is True, f'decisions grids {arm}')
    return {'serving_bytes_per_reader': 67104, 'serving_bytes_total': 335520,
            'long_positions_per_reader': 283115520}


def check_workers(workers, worker_energy, decisions):
    """Clean GPU teardown and NVML board energy over monitored intervals."""
    check(len(workers) == 9, 'worker row count')
    names = [r['worker'] for r in workers]
    check(len(set(names)) == 9, 'worker names unique')
    for r in workers:
        check(int(r['cleanup_bytes']) == 0, f"{r['worker']} live bytes at exit")
        check(int(r['post_mib']) <= 2, f"{r['worker']} post-exit MiB")
        check(int(r['pre_mib']) <= 2, f"{r['worker']} pre MiB")
        check(int(r['rc']) == 0, f"{r['worker']} exit code")
    check(len(worker_energy) == 9, 'worker energy row count')
    check(sorted(r['worker'] for r in worker_energy) == sorted(names), 'energy worker names')
    widx = {r['worker']: r for r in workers}
    total = D(0)
    for r in worker_energy:
        joules = D(r['joules'])
        check(close(joules, D(r['twice_mW_ns']) / D(2) / D(10) ** 12, STAT_TOL),
              f"energy joules {r['worker']}")
        check(close(D(r['avg_w']), joules / (D(r['ns']) / D(10) ** 9), STAT_TOL),
              f"energy avg_w {r['worker']}")
        check(int(r['board_peak']) == int(widx[r['worker']]['board_peak']),
              f"energy board peak {r['worker']}")
        total += joules
    check(close(total, D(str(decisions['worker_energy_J'])), STAT_TOL), 'decisions energy total')
    check(quantized(total, 3) == '103545.407', 'board energy joules')
    check(quantized(total / 3600, 4) == '28.7626', 'board energy watt-hours')
    return {'workers': 9, 'board_joules': quantized(total, 3),
            'board_wh': quantized(total / 3600, 4)}


# ------------------------------------------------------- prefill, device ops

def check_prefill(timing, prefill):
    """End-to-end prefill and seven-byte decode, pooled over seeds."""
    check(len(timing) == 84, 'timing row count')
    tidx = defaultdict(list)
    for r in timing:
        tidx[(r['arm'], r['T'])].append(r)
    check(len(tidx) == 28 and all(len(v) == 3 for v in tidx.values()), 'timing cells')
    check(len(prefill) == 28, 'prefill row count')
    for r in prefill:
        rows = tidx[(r['arm'], r['T'])]
        ms = statistics.median(D(x['ms']) for x in rows)
        check(close(D(r['ms']), ms), f"prefill ms {r['arm']}/{r['T']}")
        check(close(D(r['tok_s']), (D(r['T']) + 7) / (ms / 1000), STAT_TOL),
              f"prefill tok_s {r['arm']}/{r['T']}")
        check(close(D(r['MiB']), max(D(x['MiB']) for x in rows)),
              f"prefill MiB {r['arm']}/{r['T']}")
        for x in rows:
            check(close(D(x['ms']), D(x['median_ns']) / D(10) ** 6, STAT_TOL),
                  f"timing ms {r['arm']}/{r['T']}")
            check(close(D(x['MiB']), D(x['peak']) / D(2) ** 20, STAT_TOL),
                  f"timing MiB {r['arm']}/{r['T']}")
    a128 = by(prefill, 'arm', 'T')[('A-precast', '131072')]
    check(quantized(a128['ms'], 2) == '1407.30', 'A-precast 128K prefill ms')
    check(quantized(a128['MiB'], 3) == '1583.721', 'A-precast 128K peak MiB')
    return {'prefill_cells': 28, 'a_128k_ms': quantized(a128['ms'], 2)}


def check_device_ops(summary, serving_idx, pool):
    """Compact device-operation summary against the per-seed serving rows."""
    check(len(summary) == 36, 'device ops summary row count')
    total = 0
    for r in summary:
        if r['B'] == 'ALL':
            check(r['arm'] == 'ALL' and int(r['device_op_rows']) == DEVICE_OPS_RAW_ROWS,
                  'device ops raw total rows')
            check(total == DEVICE_OPS_RAW_ROWS, 'device ops group sum')
            continue
        b, arm = r['B'], r['arm']
        ops = [int(serving_idx[(s, arm, b)]['ops']) for s in SEEDS]
        check(int(r['ops_min']) == min(ops) and int(r['ops_max']) == max(ops),
              f'device ops min/max {arm}/{b}')
        check(statistics.median(ops) == D(r['ops_median']), f'device ops median {arm}/{b}')
        check(int(r['device_op_rows']) == sum(ops), f'device ops rows {arm}/{b}')
        check(int(pool[(arm, b)]['ops']) == D(r['ops_median']), f'device ops pooled {arm}/{b}')
        total += int(r['device_op_rows'])
    return {'device_op_rows': DEVICE_OPS_RAW_ROWS,
            'device_ops_raw_sha256': DEVICE_OPS_RAW_SHA256}


def check_occupancy(occupancy):
    """Distinct-key occupancy per length stays inside the 128-slot capacity."""
    check(len(occupancy) == 4, 'occupancy row count')
    claimed = {16384: (14, 28, 0), 32768: (18, 38, 28),
               65536: (24, 53, 982), 131072: (37, 76, 1152)}
    for r in occupancy:
        t = int(r['T'])
        lo, hi, over32 = claimed[t]
        check(int(r['n']) == 1152, f'occupancy n {t}')
        check(int(r['min']) == lo and int(r['max']) == hi, f'occupancy range {t}')
        check(int(r['over32']) == over32 and int(r['over128']) == 0, f'occupancy over {t}')
        check(D(r['min']) <= D(r['mean']) <= D(r['max']), f'occupancy mean {t}')
    return {'occupancy_max_128k': 76, 'over128': 0}


# ------------------------------------------------------------- lock, decisions

def check_lock(lock, prereg, test_open, decisions):
    """The preregistered validation lock selected before test opening."""
    candidates = lock['candidates']
    check(len(candidates) == 22, 'lock candidate count')
    eligible = [c for c in candidates if c['eligible']]
    check(len(eligible) == 13, 'lock eligible count')
    for c in eligible:
        check(int(c['facts']) == 24018 and int(c['hits']) == 1408 and int(c['lost']) == 0,
              'lock candidate preservation')
    for c in candidates:
        if not c['eligible']:
            check(int(c['facts']) < 24018 or int(c['hits']) < 1408 or int(c['lost']) > 0,
                  'lock ineligible candidate')
    native = [c for c in candidates if c['delta_tau'] == 0][0]
    check(int(native['wiki']) == 1455 and int(native['off']) == 2213, 'native validation writes')
    # Preregistered rule: minimize total prose writes (raw plus off-position),
    # then the smallest absolute offset.
    best = min(eligible, key=lambda c: (int(c['wiki']) + int(c['off']),
                                        abs(D(str(c['delta_tau'])))))
    check(D(str(best['delta_tau'])) == D(str(lock['delta_tau'])), 'lock selection rule')
    check(D(str(lock['delta_tau'])) == D('-5.767349720001221'), 'locked delta_tau')
    check(int(best['wiki']) == 1413 and int(best['off']) == 2209, 'locked validation writes')
    check(prereg['registered_ns'] < lock['locked_ns'] < test_open['open_ns'], 'chronology')
    check(test_open['lock'] == sha256_bytes((ROOT / 'LOCK.json').read_bytes()),
          'test-open lock receipt')
    note = prereg.get('sanitization', '')
    originals = re.findall(r'[0-9a-f]{64}', note)
    check(originals == [ORIGINAL_PREREG_SHA256], 'original preregistration receipt')
    check(lock['plan'] == ORIGINAL_PREREG_SHA256, 'lock plan receipt')
    check(decisions['primary'] is True and decisions['scalar'] is False
          and decisions['strong'] is False and decisions['dense_zero'] is True,
          'decision gates')
    return {'locked_delta_tau': str(lock['delta_tau']), 'candidates': 22,
            'validation_writes': '1455->1413', 'off_position_writes': '2213->2209'}


# ------------------------------------------------- manifest and hygiene

def scan_disk():
    files, hashes, total = [], {}, 0
    for path in sorted(ROOT.rglob('*')):
        check(not path.is_symlink(), 'unexpected symlink')
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if set(rel.split('/')) & {'__pycache__', '.cache'}:
            continue
        data = path.read_bytes()
        files.append(rel)
        hashes[rel] = sha256_bytes(data)
        total += len(data)
    return files, hashes, total


def parse_manifest(text):
    listed = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        check(len(parts) == 2 and HEX64.match(parts[0]), 'bad manifest line')
        check(parts[1] not in listed, 'duplicate manifest entry')
        listed[parts[1]] = parts[0]
    return listed


def check_manifest(manifest_text, file_hashes, files):
    listed = parse_manifest(manifest_text)
    check('SHA256SUMS' not in listed, 'manifest lists itself')
    for rel, digest in listed.items():
        check(rel in file_hashes, 'manifest entry missing: ' + rel)
        check(file_hashes[rel] == digest, 'hash mismatch: ' + rel)
    actual = set(files) - {'SHA256SUMS'}
    check(actual == set(listed), 'manifest coverage mismatch')


def check_seal(seal_text, actual_digest, name):
    parts = seal_text.split()
    check(len(parts) >= 1 and HEX64.match(parts[0]), f'bad {name} seal')
    check(parts[0] == actual_digest, f'{name} seal mismatch')


def check_hygiene(files, total_bytes):
    check(total_bytes < MAX_TOTAL_BYTES, 'study exceeds 2 MiB')
    for rel in files:
        lower = rel.lower()
        check(not lower.endswith(FORBIDDEN_SUFFIXES), 'forbidden suffix: ' + rel)
        parts = set(rel.split('/'))
        check(not (parts & FORBIDDEN_DIRS), 'forbidden directory: ' + rel)


def check_no_bare_asserts(sources):
    for rel, text in sources.items():
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            check(not isinstance(node, ast.Assert), f'bare assert in {rel}')


def check_stdlib_only(sources):
    allowed = set(sys.stdlib_module_names) | LOCAL_MODULES
    for rel in TOOLS + ('run_r4',):
        name = rel + '.py'
        check(name in sources, 'missing tool source ' + name)
        tree = ast.parse(sources[name], filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split('.')[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                check(node.level == 0, f'relative import in {name}')
                roots = [(node.module or '').split('.')[0]]
            else:
                continue
            for root in roots:
                check(root in allowed, f'non-stdlib import {root} in {name}')


def r4_receipt(outputs):
    return {tool: [{'flags': list(flags), 'bytes': len(data),
                    'sha256': sha256_bytes(data), 'stderr_bytes': 0,
                    'exit_code': 0} for flags in FLAGS]
            for tool, data in outputs.items()}


def check_mutations_receipt(mut):
    families = mut['families']
    check(mut['attempted'] == mut['killed'] == sum(families.values()),
          'mutation receipt totals')
    check(mut['attempted'] >= 64, 'mutation family count')
    check(len(families) >= 64, 'mutation families')
    check(mut['survivors'] == [], 'mutation survivors')
    check(HEX64.match(mut['ledger_sha256']), 'mutation ledger hash')
    return {'attempted': mut['attempted'], 'killed': mut['killed']}


def check_r4_standalone(receipt, outputs):
    """The sealed 3x R4 parity record matches a fresh recomputation."""
    check(receipt.get('cuda_visible_devices') == '', 'R4 CUDA hidden')
    check(receipt.get('byte_identical_stdout') is True, 'R4 byte identity flag')
    tools = receipt.get('tools', {})
    check(set(tools) == {t + '.py' for t in TOOLS}, 'R4 standalone tool set')
    for tool, data in outputs.items():
        entry = tools[tool + '.py']
        check(entry.get('identical') is True, f'R4 identical {tool}')
        runs = entry.get('runs', [])
        check(len(runs) == len(FLAGS), f'R4 run count {tool}')
        for run, flags in zip(runs, FLAGS):
            check(run['flags'] == list(flags), f'R4 flags {tool}')
            check(run['exit_code'] == 0 and run['stderr_bytes'] == 0, f'R4 clean {tool}')
            check(run['stdout_bytes'] == len(data), f'R4 stdout bytes {tool}')
            check(run['sha256'] == sha256_bytes(data), f'R4 stdout sha256 {tool}')


# ------------------------------------------------------------------- main

def collect_stats():
    stats = {}
    serving = read_csv('SERVING.csv')
    serving_idx = check_serving_rows(serving)
    pool = by(read_csv('POOLED.csv'), 'arm', 'B')
    stats['serving'] = check_pooled(serving_idx, read_csv('POOLED.csv'))
    stats['long'] = check_long(read_csv('LONG.csv'), read_csv('LONG_SEEDS.csv'))
    stats['margins'] = check_margins(read_csv('HISTOGRAM.csv'), read_csv('MARGINS.csv'),
                                     read_csv('TAIL.csv'))
    stats['relations'] = check_relations(read_csv('RELATIONS.csv'))
    stats['adversaries'] = check_adversaries(
        read_csv('OVERWRITE.csv'), read_csv('OVERFLOW.csv'), read_csv('PROBES.csv'),
        read_csv('NO_DRIFT.csv'))
    stats['archive'] = check_archive(
        read_csv('ARCHIVE.csv'), read_csv('G5.csv'), read_csv('CUTS.csv'),
        read_csv('GRIDS.csv'))
    decisions = load_json('DECISIONS.json')
    stats['replication'] = check_replication(read_csv('A_REPLICATION.csv'), decisions)
    stats['parity'] = check_parity(read_csv('PARITY.csv'), read_csv('ONLINE.csv'), decisions)
    stats['workers'] = check_workers(read_csv('WORKERS.csv'), read_csv('WORKER_ENERGY.csv'),
                                     decisions)
    stats['prefill'] = check_prefill(read_csv('TIMING.csv'), read_csv('PREFILL.csv'))
    stats['device_ops'] = check_device_ops(read_csv('DEVICE_OPS_SUMMARY.csv'),
                                           serving_idx, pool)
    stats['occupancy'] = check_occupancy(read_csv('OCCUPANCY.csv'))
    stats['lock'] = check_lock(load_json('LOCK.json'), load_json('PREREGISTRATION.json'),
                               load_json('TEST_OPEN.json'), decisions)
    return stats


def main():
    args = sys.argv[1:]
    check(args in ([], ['--core']), 'options')
    full = not args
    stats = collect_stats()
    output = encode(stats)
    if full:
        files, hashes, total = scan_disk()
        check_hygiene(files, total)
        check_manifest((ROOT / 'SHA256SUMS').read_text(), hashes, files)
        check_seal((ROOT / 'PREREGISTRATION.sha256').read_text(),
                   hashes['PREREGISTRATION.json'], 'preregistration')
        check_seal((ROOT / 'LOCK.sha256').read_text(), hashes['LOCK.json'], 'lock')
        sources = {rel: (ROOT / rel).read_text() for rel in files
                   if rel.endswith('.py')}
        check_no_bare_asserts(sources)
        check_stdlib_only(sources)
        check_mutations_receipt(load_json('MUTATIONS.json'))
        outputs = {'verify_study': output,
                   'mutate_study': (ROOT / 'MUTATIONS.json').read_bytes()}
        check(load_json('R4.json') == r4_receipt(outputs), 'R4 receipt drift')
        check_r4_standalone(load_json('R4_STANDALONE.json'), outputs)
    sys.stdout.buffer.write(output)


if __name__ == '__main__':
    main()
