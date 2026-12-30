"""CPU-only verifier for the ComplexSpinor pre-cast BF16 serving study.

Pure standard library. Recomputes the pooled serving rates, strict win
counts, pre-cast parity totals, FP32 divergence counts, the controlled
calibration lock, the 16K/32K/64K streaming accuracy and FIFO attribution,
and the worker teardown receipts from the staged CSV and JSON artifacts.
Full mode also verifies the sealed SHA256SUMS inventory, the
preregistration and lock seals, WEIGHTS=0 hygiene, and zero bare asserts.
It never calls CUDA and never performs neural inference. Full GPU
re-execution requires an NVIDIA GPU and artifacts that are not
distributed, as documented in REPRODUCE.md.
"""
import ast
import csv
import hashlib
import json
import re
import sys
from decimal import Decimal as D
from decimal import ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEX64 = re.compile(r'^[0-9a-f]{64}$')
FLAGS = (('-I', '-B'), ('-I', '-O', '-B'), ('-I', '-B', '-W', 'error'))
TOOLS = ('verify_study', 'mutate_study')
BATCHES = (1, 8, 32, 64, 128)
SEEDS = (24017, 24043, 24089)
ARMS = ('A', 'Ap', 'C', 'Cp', 'unfused', 'fused', 'np', 'cal', 'cp2')
FORBIDDEN_SUFFIXES = ('.npz', '.npy', '.pt', '.pth', '.bin', '.safetensors',
                      '.onnx', '.so', '.o', '.a', '.cubin', '.ptx', '.ttir',
                      '.ttgir', '.llir', '.gz', '.log', '.pyc')
FORBIDDEN_DIRS = {'build', 'inputs', 'raw', 'snapshots', 'weights',
                  '__pycache__', '.cache'}
MAX_TOTAL_BYTES = 2 * 1024 * 1024
LOCAL_MODULES = {'verify_study', 'mutate_study'}
REL_TOL = D('1e-20')

PASSIVE_REQUIRED = (384 * 96 + 99) // 100   # ceil(0.96 * 384) = 369
MULTI_REQUIRED = (1152 * 97 + 99) // 100     # ceil(0.97 * 1152) = 1118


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


# ---------------------------------------------------------------- serving

def check_serving(serving, pooled):
    """Recompute every pooled rate from the per-seed rows and verify wins."""
    check(len(serving) == len(SEEDS) * len(BATCHES) * len(ARMS), 'serving row count')
    check(len(pooled) == len(BATCHES) * len(ARMS), 'pooled row count')
    per_seed = by(serving, 'seed', 'B', 'arm')
    pool = by(pooled, 'B', 'arm')
    for b in BATCHES:
        for arm in ARMS:
            rows = [per_seed[(str(s), str(b), arm)] for s in SEEDS]
            p = pool[(str(b), arm)]
            tokens = sum(int(r['tokens']) for r in rows)
            ns = sum(int(r['ns']) for r in rows)
            seconds = sum(D(r['seconds']) for r in rows)
            joules = sum(D(r['joules']) for r in rows)
            peak = max(int(r['peak']) for r in rows)
            check(tokens == int(p['tokens']), f'pooled tokens {b}/{arm}')
            check(ns == int(p['ns']), f'pooled ns {b}/{arm}')
            check(close(seconds, p['seconds']), f'pooled seconds {b}/{arm}')
            check(close(joules, p['joules']), f'pooled joules {b}/{arm}')
            check(peak == int(p['peak']), f'pooled peak {b}/{arm}')
            tok_s = D(tokens) / seconds
            us = D(b) * D(ns) / D(tokens) / 1000
            check(close(tok_s, p['tok_s']), f'pooled tok/s {b}/{arm}')
            check(close(us, p['us']), f'pooled us/step {b}/{arm}')
            check(close(joules / D(tokens), p['energy_j_per_tok']), f'J/tok {b}/{arm}')
            check(close(D(tokens) / joules, p['energy_tok_per_j']), f'tok/J {b}/{arm}')
            check(close(D(peak) / D(2 ** 20), p['peak_MiB']), f'peak MiB {b}/{arm}')
            delta = us - D(b) * D(sum(int(per_seed[(str(s), str(b), 'Cp')]['ns'])
                                      for s in SEEDS)) / D(
                sum(int(per_seed[(str(s), str(b), 'Cp')]['tokens']) for s in SEEDS)) / 1000
            check(close(delta, p['overhead_us']), f'delta us {b}/{arm}')
    # Pooled strict wins: three metrics (throughput up, peak down, tok/J up)
    # at each of the five batch sizes, against each attention arm.
    wins_a = wins_ap = 0
    for b in BATCHES:
        np_row, a_row, ap_row = (pool[(str(b), k)] for k in ('np', 'A', 'Ap'))
        for ref, counter in ((a_row, 'a'), (ap_row, 'ap')):
            metrics = (D(np_row['tok_s']) > D(ref['tok_s']),
                       int(np_row['peak']) < int(ref['peak']),
                       D(np_row['energy_tok_per_j']) > D(ref['energy_tok_per_j']))
            if counter == 'a':
                wins_a += sum(metrics)
            else:
                wins_ap += sum(metrics)
        check(int(np_row['wins']) == len(SEEDS), f'pooled seed wins {b}')
        check(int(np_row['both']) == 1, f'pooled both flag {b}')
    check(wins_a == 15 and wins_ap == 15, 'pooled strict wins 15/15')
    # Per-seed strict wins against both attention arms.
    seed_wins = 0
    for s in SEEDS:
        for b in BATCHES:
            np_row = per_seed[(str(s), str(b), 'np')]
            a_row = per_seed[(str(s), str(b), 'A')]
            ap_row = per_seed[(str(s), str(b), 'Ap')]
            win = all((
                D(np_row['tok_s']) > D(a_row['tok_s']),
                D(np_row['tok_s']) > D(ap_row['tok_s']),
                int(np_row['peak']) < int(a_row['peak']),
                int(np_row['peak']) < int(ap_row['peak']),
                D(np_row['energy_tok_per_j']) > D(a_row['energy_tok_per_j']),
                D(np_row['energy_tok_per_j']) > D(ap_row['energy_tok_per_j']),
                int(np_row['beat_A']) == 1,
                int(np_row['beat_Ap']) == 1,
                int(np_row['both']) == 1,
            ))
            seed_wins += win
    check(seed_wins == len(SEEDS) * len(BATCHES), 'per-seed strict wins 3/3 x 5')
    b1 = quantized(pool[('1', 'np')]['tok_s'], 1)
    b128 = quantized(pool[('128', 'np')]['tok_s'], 1)
    check(b1 == '5188.7', 'B=1 NL5-precast tok/s')
    check(b128 == '386998.5', 'B=128 NL5-precast tok/s')
    ratio_tok = quantized(D(pool[('128', 'np')]['tok_s'])
                          / D(pool[('128', 'Ap')]['tok_s']), 2)
    ratio_tpj = quantized(D(pool[('128', 'np')]['energy_tok_per_j'])
                          / D(pool[('128', 'Ap')]['energy_tok_per_j']), 2)
    check(ratio_tok == '64.55', 'B=128 tok/s ratio vs A-precast')
    check(ratio_tpj == '83.41', 'B=128 tok/J ratio vs A-precast')
    return {'b1_np_tok_s': b1, 'b128_np_tok_s': b128,
            'b128_vs_ap_tok_s_ratio': ratio_tok,
            'b128_vs_ap_tok_j_ratio': ratio_tpj,
            'per_seed_strict_wins': seed_wins,
            'pooled_wins_vs_a': wins_a, 'pooled_wins_vs_ap': wins_ap}


# ------------------------------------------------- parity and precision

def check_precast(precast):
    """Matched standard vs pre-cast BF16 serving must be byte-exact."""
    rows = by(precast, 'seed', 'B', 'arm')
    for arm in ('np', 'cp2'):
        selected = [r for (s, b, a), r in rows.items() if a == arm]
        check(len(selected) == len(SEEDS) * len(BATCHES), f'{arm} row count')
        check(sum(int(r['bytes']) for r in selected) == 67104, f'{arm} bytes 67104')
        check(sum(int(r['differences']) for r in selected) == 0, f'{arm} byte diffs')
        check(all(int(r['extra']) == 4340224 for r in selected), f'{arm} extra bytes')
        for field in ('hidden', 'logits', 'terminal'):
            check(all(int(r[field]) == 0 for r in selected),
                  f'{arm} {field} mismatches 0/15')
    check(all(int(r['differences']) == 0 for r in precast), 'all pre-cast diffs zero')
    return {'nl5_bytes': 67104, 'cal2_bytes': 67104}


def check_parity(parity):
    """Fused, pre-cast and calibration arms show zero decision diffs."""
    for arm in ('unfused', 'fused', 'np', 'cal', 'cp2'):
        selected = [r for r in parity if r['arm'] == arm]
        check(len(selected) == len(SEEDS) * len(BATCHES), f'{arm} parity rows')
        check(sum(int(r['positions']) for r in selected) == 22368,
              f'{arm} parity positions')
        for field in ('greedy', 'copy', 'action', 'initial'):
            check(sum(int(r[field]) for r in selected) == 0,
                  f'{arm} parity {field} diffs')
    return {'positions_per_arm': 22368}


def check_fp32(fp32):
    """Full FP32 arithmetic honestly diverges from matched BF16 serving."""
    out = {}
    for arm, greedy, copy, action in (('np', 1761, 10, 0), ('cp2', 1929, 0, 3)):
        selected = [r for r in fp32 if r['arm'] == arm]
        check(len(selected) == len(SEEDS) * len(BATCHES), f'{arm} fp32 rows')
        check(sum(int(r['positions']) for r in selected) == 22368,
              f'{arm} fp32 positions')
        check(sum(int(r['greedy']) for r in selected) == greedy, f'{arm} greedy diffs')
        check(sum(int(r['copy']) for r in selected) == copy, f'{arm} copy diffs')
        check(sum(int(r['action']) for r in selected) == action, f'{arm} action diffs')
        out[arm] = greedy
    return {'nl5_greedy': out['np'], 'cal2_greedy': out['cp2'],
            'nl5_copy': 10, 'cal2_action': 3, 'positions': 22368}


# ------------------------------------------------------------ calibration

def check_calibration(validation, lock, decisions, prereg, test_open):
    """The controlled 2x3 lock: no candidate qualified; cal2 fell 3 short."""
    rows = {r['arm']: r for r in validation}
    expected_arms = {'nl5', 'w0d0', 'w0d1', 'w15d0', 'w15d1',
                     'w35d0', 'w35d1', 'w70d0', 'w70d1'}
    check(set(rows) == expected_arms, 'validation arm set')
    check(PASSIVE_REQUIRED == 369 and MULTI_REQUIRED == 1118, 'thresholds')
    for arm, r in rows.items():
        passed = (int(r['eligible']) == 1
                  and int(r['passive']) >= PASSIVE_REQUIRED
                  and int(r['multi']) >= MULTI_REQUIRED)
        check(int(r['passes']) == (1 if passed else 0), f'{arm} passes flag')
        check(int(r['passes']) == 0, f'{arm} qualification')
    locked = [a for a, r in rows.items() if int(r['locked']) == 1]
    check(locked == ['w15d1'], 'locked row')
    cal2 = rows['w15d1']
    check(int(cal2['eligible']) == 1, 'cal2 eligible')
    check(int(cal2['passive']) == 383 >= PASSIVE_REQUIRED, 'cal2 passive')
    check(int(cal2['multi']) == 1115, 'cal2 multi hits')
    check(MULTI_REQUIRED - int(cal2['multi']) == 3, 'cal2 shortfall of 3')
    check(int(rows['nl5']['eligible']) == 0, 'original head excluded from selection')
    decision = lock['decision']
    check(decision['winner'] == 'w15d1', 'lock winner')
    check(decision['qualified'] is False, 'lock qualified flag')
    for arm, r in rows.items():
        stats = decision['stats'][arm]
        for field in ('writes', 'queries', 'passive', 'multi',
                      'passive4096', 'passive8192'):
            check(int(stats[field]) == int(r[field]), f'lock stats {arm}/{field}')
    note = prereg.get('sanitization', '')
    originals = re.findall(r'[0-9a-f]{64}', note)
    check(len(originals) == 1 and decision['plan'] == originals[0],
          'original plan receipt')
    lock_note = lock.get('sanitization', '')
    lock_originals = re.findall(r'[0-9a-f]{64}', lock_note)
    check(len(lock_originals) == 1, 'original lock receipt present')
    check(test_open['winner'] == decision['winner'], 'test-open winner')
    check(test_open['lock'] == lock_originals[0], 'test-open lock receipt')
    quality = decisions['quality']
    for key, cells, hit in (('nl5/2048', 10, 7581), ('nl5/4096', 10, 7573),
                            ('cal/2048', 0, 5440), ('cal/4096', 0, 5346)):
        check(quality[key]['cells'] == cells, f'{key} grid cells')
        check(quality[key]['hit'] == hit, f'{key} grid hits')
        check(quality[key]['total'] == 7680, f'{key} grid total')
    return {'locked': 'w15d1', 'multi_required': MULTI_REQUIRED,
            'multi_shortfall': 3, 'passive_required': PASSIVE_REQUIRED,
            'qualified_rows': 0}


def check_splits(splits, prereg):
    check(len(splits) == 3, 'split row count')
    names = sorted(r['split'] for r in splits)
    check(names == ['test', 'train', 'validation'], 'split names')
    digests = [r['sha256'] for r in splits]
    check(all(HEX64.match(d) for d in digests), 'split hash format')
    check(len(set(digests)) == 3, 'split hashes distinct')
    corpus = prereg['expected_corpus']
    for r in splits:
        check(corpus['corpus'][r['split']] == r['sha256'], 'split hash vs plan')
        check(corpus['sizes'][r['split']] == int(r['bytes']), 'split bytes vs plan')
    return {'splits': 3}


# ------------------------------------------------------------- long context

def check_long(long_rows):
    """16K/32K/64K streaming accuracy and the 64K FIFO attribution."""
    all_rows = {(int(r['T']), r['arm']): r for r in long_rows if r['task'] == 'all'}
    expected = {(16384, 'nl5'): (1098, '95.31'), (32768, 'nl5'): (1072, '93.06'),
                (65536, 'nl5'): (193, '16.75'), (16384, 'cal'): (722, '62.67'),
                (32768, 'cal'): (703, '61.02'), (65536, 'cal'): (733, '63.63')}
    for (t, arm), (hits, rate) in expected.items():
        r = all_rows[(t, arm)]
        check(int(r['hits']) == hits and int(r['total']) == 1152, f'{arm} {t} hits')
        check(pct(hits, 1152) == rate, f'{arm} {t} accuracy')
    for t in (16384, 32768, 65536):
        for arm in ('A', 'C'):
            check(int(all_rows[(t, arm)]['hits']) == 0, f'{arm} {t} zero')
    # Suite rows sum to the pooled row for every length and arm.
    tasks = ('one', 'two', 'three', 'four', 'overwrite', 'passive')
    for t in (16384, 32768, 65536):
        for arm in ('A', 'C', 'nl5', 'cal'):
            suite = [r for r in long_rows
                     if int(r['T']) == t and r['arm'] == arm and r['task'] in tasks]
            check(len(suite) == 6, f'{arm} {t} suite count')
            total = all_rows[(t, arm)]
            for field in ('hits', 'evictions', 'fifo_miss', 'gold_edges', 'queries'):
                check(sum(int(r[field]) for r in suite) == int(total[field]),
                      f'{arm} {t} suite sum {field}')
    nl5_64k = all_rows[(65536, 'nl5')]
    check(int(nl5_64k['evictions']) == 6302, '64K evictions')
    check(int(nl5_64k['evicted_rows']) == 982, '64K prompts with evictions')
    check(int(nl5_64k['fifo_miss']) == 906, '64K FIFO misses')
    check(int(nl5_64k['strict_miss']) == 906, '64K strict misses')
    check(int(nl5_64k['gold_edges']) == 17990, '64K exact facts')
    check(int(nl5_64k['queries']) == 1152, '64K exact questions')
    check(int(nl5_64k['positions']) == 75497472, '64K compared positions')
    check(int(nl5_64k['copy']) == 0 and int(nl5_64k['action']) == 0,
          '64K decision parity')
    recoverable = int(nl5_64k['hits']) + int(nl5_64k['fifo_miss'])
    check(recoverable == 1099, '64K recoverable answers')
    check(pct(recoverable, 1152) == '95.40', '64K recoverable rate')
    check(1152 * 16 == 18432, '64K fact denominator')
    cal_64k = all_rows[(65536, 'cal')]
    check(int(cal_64k['evictions']) == 0, 'cal2 64K evictions')
    check(int(cal_64k['fifo_miss']) == 0, 'cal2 64K FIFO misses')
    check(int(cal_64k['positions']) == 75497472, 'cal2 64K positions')
    check(int(cal_64k['copy']) == 0 and int(cal_64k['action']) == 0,
          'cal2 64K decision parity')
    check(int(all_rows[(16384, 'nl5')]['evictions']) == 0, '16K evictions')
    check(int(all_rows[(32768, 'nl5')]['evictions']) == 60, '32K evictions')
    check(int(all_rows[(32768, 'nl5')]['fifo_miss']) == 26, '32K FIFO misses')
    return {'nl5_16k_hits': 1098, 'nl5_32k_hits': 1072, 'nl5_64k_hits': 193,
            'cal_64k_hits': 733, 'nl5_64k_evictions': 6302,
            'nl5_64k_fifo_misses': 906, 'nl5_64k_recoverable': recoverable}


def check_online(online):
    """Independent online loop: zero copy/action diffs at every length."""
    check(len(online) == len(SEEDS) * 3 * 2, 'online row count')
    for r in online:
        for field in ('copy', 'action', 'bulk_copy', 'bulk_action'):
            check(int(r[field]) == 0, f'online {field} diffs')
    per_seed = {(int(r['T']), r['arm']): 0 for r in online}
    for r in online:
        per_seed[(int(r['T']), r['arm'])] += int(r['positions'])
    for t, expected in ((16384, 295038), (32768, 589950), (65536, 1179774)):
        for arm in ('nl5', 'cal'):
            check(per_seed[(t, arm)] == expected, f'online positions {t}/{arm}')
    return {'positions_64k_per_head': 1179774}


# ---------------------------------------------------------------- workers

def check_workers(workers):
    check(len(workers) == 11, 'worker row count')
    names = [r['worker'] for r in workers]
    check(len(set(names)) == len(names), 'worker names unique')
    for r in workers:
        check(int(r['cleanup_bytes']) == 0, f"{r['worker']} live bytes at exit")
        check(int(r['post_mib']) <= 2, f"{r['worker']} post-exit MiB")
        check(int(r['pre_mib']) <= 2, f"{r['worker']} pre MiB")
        check(int(r['board_peak']) > 0, f"{r['worker']} board peak")
    return {'clean_teardown_rows': len(workers)}


def check_mutations_receipt(mut):
    families = mut['families']
    check(mut['attempted'] == mut['killed'] == sum(families.values()),
          'mutation receipt totals')
    check(mut['attempted'] >= 24, 'mutation family count')
    check(len(families) >= 24, 'mutation families')
    check(mut['survivors'] == [], 'mutation survivors')
    check(HEX64.match(mut['ledger_sha256']), 'mutation ledger hash')
    return {'attempted': mut['attempted'], 'killed': mut['killed']}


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


def manifest():
    files, hashes, _ = scan_disk()
    files = [f for f in files if f != 'SHA256SUMS']
    return ''.join(f'{hashes[f]}  {f}\n' for f in sorted(files)).encode()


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
    for rel in TOOLS:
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


# ------------------------------------------------------------------- main

def collect_stats():
    stats = {}
    stats['serving'] = check_serving(read_csv('SERVING.csv'), read_csv('POOLED.csv'))
    stats['parity'] = check_precast(read_csv('PRECAST.csv'))
    stats['parity'].update(check_parity(read_csv('PARITY.csv')))
    stats['fp32'] = check_fp32(read_csv('FP32.csv'))
    prereg = load_json('PREREGISTRATION.json')
    stats['calibration'] = check_calibration(
        read_csv('VALIDATION.csv'), load_json('LOCK.json'),
        load_json('DECISIONS.json'), prereg, load_json('TEST_OPEN.json'))
    stats['splits'] = check_splits(read_csv('SPLITS.csv'), prereg)
    stats['long'] = check_long(read_csv('LONG.csv'))
    stats['online'] = check_online(read_csv('ONLINE.csv'))
    stats['workers'] = check_workers(read_csv('WORKERS.csv'))
    stats['mutations'] = check_mutations_receipt(load_json('MUTATIONS.json'))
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
        check_seal((ROOT / 'LOCK.sha256').read_text(),
                   hashes['LOCK.json'], 'lock')
        sources = {rel: (ROOT / rel).read_text() for rel in files
                   if rel.endswith('.py')}
        check_no_bare_asserts(sources)
        check_stdlib_only(sources)
        receipt = r4_receipt({'verify_study': output,
                              'mutate_study': (ROOT / 'MUTATIONS.json').read_bytes()})
        check(load_json('R4.json') == receipt, 'R4 receipt drift')
    sys.stdout.buffer.write(output)


if __name__ == '__main__':
    main()
