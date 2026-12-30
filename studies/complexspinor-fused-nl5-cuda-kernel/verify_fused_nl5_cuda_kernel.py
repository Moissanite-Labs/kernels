"""CPU-only verifier for the fused NL5 CUDA kernel study.

Pure standard library. Checks sealed manifests, CSV and JSON arithmetic
consistency, parity counts, power and energy derivations, split SHA-256
provenance, and static source invariants. It never calls CUDA and never
performs neural inference. Full GPU re-execution requires an NVIDIA GPU
with an sm_89 or newer CUDA toolchain, as documented in REPRODUCE.md.
"""
import ast
import csv
import hashlib
import json
import re
import sys
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEX64 = re.compile(r'^[0-9a-f]{64}$')
TITLE_WORD = re.compile(r'^[A-Z][a-z]+$')
FORBIDDEN_CODE_TOKENS = ('gold', 'lexicon')
INFERENCE_PATH = ('inference.py', 'router.py', 'memory.py', 'online.py',
                  'decode.py', 'fused.py', 'models.py')
MAX_FILE_BYTES = 2 * 1024 * 1024
FORBIDDEN_SUFFIXES = ('.pt', '.pth', '.bin', '.safetensors', '.ckpt',
                      '.npz', '.npy', '.so', '.o', '.a', '.log')


class Failure(Exception):
    pass


def check(cond, msg):
    if not cond:
        raise Failure(msg)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(root, name):
    with open(root / name, newline='') as handle:
        return list(csv.DictReader(handle))


def dec(value):
    return D(value)


def close(a, b, tol):
    return abs(a - b) <= tol


def relative_files(root):
    out = []
    for path in sorted(root.rglob('*')):
        if path.is_file():
            out.append(path.relative_to(root).as_posix())
    return out


def check_sha256sums(root):
    manifest = root / 'SHA256SUMS'
    check(manifest.is_file(), 'SHA256SUMS missing')
    listed = {}
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        check(len(parts) == 2 and HEX64.match(parts[0]), 'bad SHA256SUMS line')
        listed[parts[1]] = parts[0]
    check('SHA256SUMS' not in listed, 'SHA256SUMS lists itself')
    for rel, digest in listed.items():
        path = root / rel
        check(path.is_file(), 'manifest entry missing: ' + rel)
        check(sha256_file(path) == digest, 'hash mismatch: ' + rel)
    actual = set(relative_files(root)) - {'SHA256SUMS'}
    check(actual == set(listed), 'manifest does not cover exactly the staged files')


def check_preregistration(root):
    seal = (root / 'PREREGISTRATION.sha256').read_text().split()
    check(len(seal) >= 1 and HEX64.match(seal[0]), 'bad preregistration seal')
    check(sha256_file(root / 'PREREGISTRATION.json') == seal[0],
          'preregistration seal mismatch')
    plan = json.loads((root / 'PREREGISTRATION.json').read_text())
    check(plan.get('study') == 'complexspinor-multiscale-eq-router',
          'unexpected preregistration study field')


def check_splits(root):
    rows = read_csv(root, 'SPLITS.csv')
    check(len(rows) == 3, 'SPLITS.csv must have 3 rows')
    names = sorted(r['split'] for r in rows)
    check(names == ['test', 'train', 'validation'], 'split names wrong')
    digests = [r['sha256'] for r in rows]
    check(all(HEX64.match(d) for d in digests), 'split hash format wrong')
    check(len(set(digests)) == 3, 'split hashes not distinct')
    check(all(int(r['bytes']) > 0 for r in rows), 'split bytes must be positive')
    return {r['split']: r['sha256'] for r in rows}


def energy_derivations(row, label):
    seconds = dec(row['seconds'])
    joules = dec(row['joules'])
    power = dec(row['nvml_avg_power_w'])
    tokens = dec(row['tokens'])
    check(seconds > 0 and joules > 0 and tokens > 0, label + ': nonpositive totals')
    check(close(joules, power * seconds, D('0.000001') * joules),
          label + ': joules != power * seconds')
    check(close(dec(row['energy_tok_per_j']), tokens / joules, D('0.000001')),
          label + ': tok/J derivation wrong')
    check(close(dec(row['energy_wh_run']), joules / D(3600), D('1e-12')),
          label + ': Wh derivation wrong')
    check(close(dec(row['energy_j_per_tok']), joules / tokens, D('1e-15')),
          label + ': J/tok derivation wrong')
    check(close(dec(row['tok_s']), tokens / seconds, D('0.000001')),
          label + ': tok/s derivation wrong')


def check_serving(root):
    rows = read_csv(root, 'SERVING.csv')
    check(len(rows) == 90, 'SERVING.csv must have 90 rows')
    seeds = sorted({r['seed'] for r in rows})
    check(seeds == ['24017', '24043', '24089'], 'serving seeds wrong')
    batches = sorted({r['B'] for r in rows}, key=int)
    check(batches == ['1', '8', '32', '64', '128'], 'serving batches wrong')
    arms = sorted({r['arm'] for r in rows})
    check(arms == ['A', 'C', 'cal', 'fused', 'lf', 'unfused'], 'serving arms wrong')
    by_key = {(r['seed'], r['B'], r['arm']): r for r in rows}
    check(len(by_key) == 90, 'duplicate serving cells')
    for r in rows:
        energy_derivations(r, 'SERVING ' + r['seed'] + '/' + r['B'] + '/' + r['arm'])
        base = by_key[(r['seed'], r['B'], 'C')]
        check(close(dec(r['overhead_us']), dec(r['us']) - dec(base['us']), D('0.000001')),
              'overhead_us derivation wrong')
        unfused = by_key[(r['seed'], r['B'], 'unfused')]
        check(close(dec(r['speedup']), dec(r['tok_s']) / dec(unfused['tok_s']), D('0.000001')),
              'speedup derivation wrong')
    fused = [r for r in rows if r['arm'] == 'fused']
    check(len(fused) == 15, 'expected 15 fused serving rows')
    check(all(r['win'] == '1' for r in fused), 'fused wins must be 15/15')
    for r in fused:
        a = by_key[(r['seed'], r['B'], 'A')]
        check(dec(r['tok_s']) > dec(a['tok_s']), 'fused throughput not above A')
        check(dec(r['peak']) < dec(a['peak']), 'fused peak not below A')
        check(dec(r['energy_tok_per_j']) > dec(a['energy_tok_per_j']),
              'fused tok/J not above A')
    return by_key


def check_pooled(root):
    served = read_csv(root, 'SERVING.csv')
    pooled = read_csv(root, 'POOLED.csv')
    check(len(pooled) == 30, 'POOLED.csv must have 30 rows')
    agg = {}
    for r in served:
        key = (r['B'], r['arm'])
        slot = agg.setdefault(key, [0, 0, D(0), D(0)])
        slot[0] += int(r['tokens'])
        slot[1] += int(r['ns'])
        slot[2] += dec(r['seconds'])
        slot[3] += dec(r['joules'])
    by_key = {}
    for r in pooled:
        key = (r['B'], r['arm'])
        by_key[key] = r
        slot = agg.get(key)
        check(slot is not None, 'pooled cell missing in SERVING.csv')
        check(int(r['tokens']) == slot[0] and int(r['ns']) == slot[1],
              'pooled token/ns totals disagree with SERVING.csv')
        check(dec(r['seconds']) == slot[2] and dec(r['joules']) == slot[3],
              'pooled seconds/joules disagree with SERVING.csv')
        energy_derivations(r, 'POOLED ' + r['B'] + '/' + r['arm'])
    fused = [r for r in pooled if r['arm'] == 'fused']
    check(len(fused) == 5 and all(r['win'] == '1' and r['wins'] == '3' for r in fused),
          'pooled fused wins must be 5/5 cells at 3/3 seeds')
    return by_key


def check_headlines(pooled):
    def cell(b, arm):
        return pooled[(b, arm)]
    f1, a1, u1 = cell('1', 'fused'), cell('1', 'A'), cell('1', 'unfused')
    f128, a128 = cell('128', 'fused'), cell('128', 'A')
    check(close(dec(f1['tok_s']), D('3905.9'), D('0.1')), 'B=1 fused tok/s headline wrong')
    check(close(dec(f1['overhead_us']), D('7.27'), D('0.01')), 'B=1 overhead headline wrong')
    check(close(dec(f1['tok_s']) / dec(a1['tok_s']), D('1.452'), D('0.001')),
          'B=1 fused vs A ratio wrong')
    check(close(dec(f1['speedup']), D('2.582'), D('0.001')), 'B=1 fused vs unfused wrong')
    check(close(dec(f128['tok_s']), D('317083.1'), D('0.5')), 'B=128 fused tok/s wrong')
    check(close(dec(f128['tok_s']) / dec(a128['tok_s']), D('53.36'), D('0.01')),
          'B=128 fused vs A ratio wrong')
    check(close(dec(f128['peak']) / D(2**20), D('39.83'), D('0.01')),
          'B=128 fused peak MiB wrong')
    check(close(dec(a128['peak']) / D(2**20), D('4132.27'), D('0.05')),
          'B=128 A peak MiB wrong')
    check(close(dec(f128['energy_tok_per_j']), D('5131.63'), D('0.05')),
          'B=128 fused tok/J wrong')
    check(close(dec(a128['energy_tok_per_j']), D('74.54'), D('0.01')),
          'B=128 A tok/J wrong')


def check_parity(root):
    rows = read_csv(root, 'PARITY.csv')
    check(len(rows) == 60, 'PARITY.csv must have 60 rows')
    diff_columns = ('greedy', 'copy', 'action', 'initial', 'reference', 'cross')
    for arm in ('unfused', 'fused', 'cal', 'lf'):
        subset = [r for r in rows if r['arm'] == arm]
        check(len(subset) == 15, 'parity rows wrong for ' + arm)
        check(sum(int(r['positions']) for r in subset) == 22368,
              'parity positions must sum to 22368 for ' + arm)
        check(sum(int(r['shared']) for r in subset) == 315,
              'parity shared rows must sum to 315 for ' + arm)
        for r in subset:
            for col in diff_columns:
                check(int(r[col]) == 0, 'parity diff in ' + col + ' for ' + arm)
            check(dec(r['max_abs']) <= D('0.0625'), 'parity max_abs above 0.0625')


def check_probes(root):
    rows = read_csv(root, 'PROBES.csv')
    check(len(rows) == 9, 'PROBES.csv must have 9 rows')
    for arm in ('fused', 'cal', 'lf'):
        subset = [r for r in rows if r['arm'] == arm]
        check(sum(int(r['positions']) for r in subset) == 7680,
              'probe positions must sum to 7680 for ' + arm)
        check(all(int(r['mismatches']) == 0 and int(r['online']) == 0 for r in subset),
              'probe mismatches must be zero for ' + arm)


def check_streaming(root):
    rows = read_csv(root, 'STREAMING.csv')
    check(len(rows) == 18, 'STREAMING.csv must have 18 rows')
    check(sum(int(r['positions']) for r in rows) == 2654964,
          'streaming positions must total 2654964')
    for r in rows:
        check(int(r['copy']) == 0 and int(r['action']) == 0,
              'streaming copy/action diff must be zero')
        check(r['expected'] == r['actual'] and HEX64.match(r['actual']),
              'streaming digest mismatch')


def check_long(root):
    rows = read_csv(root, 'LONG.csv')
    check(len(rows) == 36, 'LONG.csv must have 36 rows')
    expected_hits = {('nl5', '16384'): 1093, ('nl5', '32768'): 1058,
                     ('cal', '16384'): 1115, ('cal', '32768'): 1104,
                     ('lf', '16384'): 736, ('lf', '32768'): 771}
    expected_filler = {('nl5', '16384'): 5886, ('nl5', '32768'): 12961,
                       ('cal', '16384'): 18, ('cal', '32768'): 48,
                       ('lf', '16384'): 2, ('lf', '32768'): 0}
    for (arm, t), hits in expected_hits.items():
        subset = [r for r in rows if r['arm'] == arm and r['T'] == t]
        check(len(subset) == 6, 'long tasks wrong for ' + arm + '/' + t)
        check(sum(int(r['total']) for r in subset) == 1152,
              'long total must be 1152 for ' + arm + '/' + t)
        check(sum(int(r['hits']) for r in subset) == hits,
              'long hits wrong for ' + arm + '/' + t)
        check(sum(int(r['filler']) for r in subset) == expected_filler[(arm, t)],
              'long filler wrong for ' + arm + '/' + t)
        evictions = sum(int(r['evictions']) for r in subset)
        want = 106 if (arm, t) == ('nl5', '32768') else 0
        check(evictions == want, 'long evictions wrong for ' + arm + '/' + t)
    four = [r for r in rows if r['arm'] == 'cal' and r['T'] == '32768' and r['task'] == 'four']
    check(len(four) == 1 and int(four[0]['hits']) == 186,
          'cal 32K four-hop hits must be 186/192')


def check_archive(root):
    rows = read_csv(root, 'ARCHIVE.csv')
    check(len(rows) == 45, 'ARCHIVE.csv must have 45 rows')
    check(all(int(r['total']) == 768 for r in rows), 'archive cells must total 768')
    grids = {(arm, ts): [r for r in rows if r['arm'] == arm and r['T'] in ts]
             for arm in ('nl5', 'cal', 'lf')
             for ts in (('4096', '8192'), ('2048', '4096'))}
    expected = {('nl5', ('4096', '8192')): (7573, 12654, 10),
                ('nl5', ('2048', '4096')): (7581, 8349, 10),
                ('cal', ('4096', '8192')): (7479, 38, 9),
                ('cal', ('2048', '4096')): (7491, 96, 10),
                ('lf', ('4096', '8192')): (6293, 4, 3),
                ('lf', ('2048', '4096')): (6228, 0, 2)}
    for key, (hit, off, g2) in expected.items():
        subset = grids[key]
        check(len(subset) == 10, 'archive grid wrong for ' + str(key))
        check(sum(int(r['hit']) for r in subset) == hit, 'archive hits wrong for ' + str(key))
        check(sum(int(r['off']) for r in subset) == off, 'archive off-gold wrong for ' + str(key))
        check(sum(int(r['G2']) for r in subset) == g2, 'archive G2 wrong for ' + str(key))
    passive = [r for r in rows if r['arm'] == 'cal' and r['T'] == '8192' and r['task'] == 'passive']
    check(len(passive) == 1 and int(passive[0]['hit']) == 690 and passive[0]['G2'] == '0',
          'cal 8K passive must be 690/768 with G2 failed')


def check_decisions(root):
    data = json.loads((root / 'DECISIONS.json').read_text())
    verdicts = data['verdicts']
    want = {
        'nl5': {'G1': True, 'G2': True, 'G2_short': True, 'G3': True, 'G4': True,
                'G4_Fused': True, 'G5': True, 'G5_short': True},
        'cal': {'G1': True, 'G2': False, 'G2_short': True, 'G3': True, 'G4': True,
                'G4_Fused': True, 'G5': True, 'G5_short': True},
        'lf': {'G1': True, 'G2': False, 'G2_short': False, 'G3': True, 'G4': True,
               'G4_Fused': True, 'G5': False, 'G5_short': False},
    }
    check(verdicts == want, 'decision verdicts wrong')
    quality = data['quality']
    expected_quality = {'nl5/4096': (7573, 7680, 10), 'nl5/2048': (7581, 7680, 10),
                        'cal/4096': (7479, 7680, 9), 'cal/2048': (7491, 7680, 10),
                        'lf/4096': (6293, 7680, 3), 'lf/2048': (6228, 7680, 2)}
    for key, (hit, total, cells) in expected_quality.items():
        q = quality[key]
        check((q['hit'], q['total'], q['cells']) == (hit, total, cells),
              'decision quality wrong for ' + key)
        check(q['cuts'] == 240, 'decision cuts wrong for ' + key)
    for arm in ('fused', 'cal', 'lf'):
        serving = data['serving'][arm]
        check(serving['wins'] == [3, 3, 3, 3, 3], 'decision serving wins wrong for ' + arm)
        check(all(v == 0 for v in serving['mismatch'].values()),
              'decision serving mismatches must be zero for ' + arm)
    check(HEX64.match(data['archive_sha256']) and HEX64.match(data['long_sha256']),
          'decision prompt pins malformed')


def check_causal(root):
    rows = read_csv(root, 'CAUSAL.csv')
    check(len(rows) == 1080, 'CAUSAL.csv must have 1080 rows')
    for arm in ('nl5', 'cal', 'lf'):
        subset = [r for r in rows if r['arm'] == arm]
        check(len(subset) == 360, 'causal cuts wrong for ' + arm)
        check(sum(int(r['exact']) for r in subset) == 360,
              'causal exact cuts must all pass for ' + arm)


def check_calibration(root, splits):
    rows = read_csv(root, 'CALIBRATION.csv')
    check(len(rows) == 6, 'CALIBRATION.csv must have 6 rows')
    check(sorted({r['arm'] for r in rows}) == ['cal', 'lf'], 'calibration arms wrong')
    for r in rows:
        check(int(r['params']) == 19689, 'calibration params must be 19689')
        check(r['core'] == r['core_after'], 'frozen core changed during calibration')
        check(r['gradients'] == '0', 'core gradients must be zero')
        check(r['train'] == splits['train'], 'calibration train split pin wrong')
        check(HEX64.match(r['initial']) and HEX64.match(r['final']),
              'calibration digest malformed')


def check_precast(root):
    rows = read_csv(root, 'PRECAST.csv')
    check(len(rows) == 6, 'PRECAST.csv must have 6 rows')
    check(sorted({r['B'] for r in rows}, key=int) == ['1', '128'], 'precast batches wrong')
    for r in rows:
        check(int(r['extra_bytes']) == 4340224, 'precast extra bytes must be 4340224')
        check(r['hidden'] == '1' and r['logits'] == '1' and r['state'] == '1',
              'precast outputs must be byte-identical')
        check(int(r['reused_ns']) < int(r['standard_ns']),
              'precast reused timing must be lower')


def check_training(root):
    rows = read_csv(root, 'TRAIN.csv')
    check(len(rows) == 9, 'TRAIN.csv must have 9 rows')
    check(sorted({r['arm'] for r in rows}) == ['A', 'C', 'C-selckpt'], 'train arms wrong')
    checks = read_csv(root, 'TRAIN_CHECK.csv')
    check(len(checks) == 3, 'TRAIN_CHECK.csv must have 3 rows')
    for r in checks:
        check(r['identical'] == '1' and r['win'] == '1', 'train parity check failed')
        check(dec(r['max_loss_delta']) == 0, 'train loss delta must be zero')


def check_wiki(root):
    rows = read_csv(root, 'WIKI.csv')
    check(len(rows) == 9, 'WIKI.csv must have 9 rows')
    expected = {'nl5': (664, 61), 'cal': (1, 0), 'lf': (0, 0)}
    for arm, (writes, queries) in expected.items():
        subset = [r for r in rows if r['arm'] == arm]
        check(sum(int(r['positions']) for r in subset) == 1572864,
              'wiki positions wrong for ' + arm)
        check(sum(int(r['writes']) for r in subset) == writes,
              'wiki writes wrong for ' + arm)
        check(sum(int(r['queries']) for r in subset) == queries,
              'wiki queries wrong for ' + arm)
        for r in subset:
            check(int(r['overrides']) == 0 and dec(r['delta']) == 0 and r['G3'] == '1',
                  'wiki G3 failure for ' + arm)


def check_workers(root):
    rows = read_csv(root, 'WORKERS.csv')
    check(len(rows) == 18, 'WORKERS.csv must have 18 rows')
    for r in rows:
        check(r['cleanup_bytes'] == '0', 'worker leaked allocations')
        check(int(r['post_mib']) <= 2, 'worker post-process memory above 2 MiB')


def check_mutations(root):
    data = json.loads((root / 'MUTATIONS.json').read_text())
    check(data['attempted'] == data['killed'], 'mutation kill count incomplete')
    check(data['survivors'] == [], 'mutation survivors present')
    check(sum(data['families'].values()) == data['attempted'],
          'mutation family counts do not sum to attempted')
    check(HEX64.match(data['ledger_sha256']), 'mutation ledger hash malformed')


def check_r4(root):
    data = json.loads((root / 'R4.json').read_text())
    tools = sorted(data.keys())
    check(tools == ['mutate_fused_nl5_cuda_kernel', 'verify_fused_nl5_cuda_kernel'],
          'R4.json tool keys wrong')
    for tool in tools:
        entries = data[tool]
        check(len(entries) == 3, 'R4 entries wrong for ' + tool)
        flags = {' '.join(e['flags']) for e in entries}
        check(flags == {'-I -B', '-I -O -B', '-I -B -W error'}, 'R4 flags wrong for ' + tool)
        digests = {e['sha256'] for e in entries}
        check(len(digests) == 1 and HEX64.match(digests.pop()),
              'R4 stdout digests not identical for ' + tool)
        check(all(e['stderr_bytes'] == 0 and e['exit_code'] == 0 for e in entries),
              'R4 stderr or exit code nonzero for ' + tool)


def parse_kernel_offsets(text):
    offsets = {}
    for name, value in re.findall(r'\b([A-Za-z]+)=(\d+)', text):
        offsets.setdefault(name, int(value))
    return offsets


def check_kernel_params(root):
    text = (root / 'nl5.cu').read_text()
    offsets = parse_kernel_offsets(text)
    chain = [('Project', 24 * 256), ('Local', 40 * 120), ('LocalB', 40),
             ('Refine', 40 * 200), ('RefineB', 40), ('Pointer', 6 * 40),
             ('PointerB', 6), ('Event', 32 * 9), ('EventB', 32),
             ('Action', 3 * 32), ('ActionB', 3)]
    running = 0
    for name, size in chain:
        check(offsets.get(name) == running, 'kernel offset wrong for ' + name)
        running += size
    check(running == 19689, 'kernel parameter total must be 19689')
    check('19689' in (root / 'fused.py').read_text(),
          'fused.py must pin the 19689 parameter count')


def code_without_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = getattr(node, 'body', [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                body[0] = ast.Pass()
    return tree


def check_source_static(root):
    text = (root / 'nl5.cu').read_text()
    for line in text.splitlines():
        if line.lstrip().startswith('#include'):
            continue
        check('"' not in line.replace('extern "C"', ''),
              'nl5.cu carries a string literal outside includes')
    for name in INFERENCE_PATH:
        path = root / name
        tree = ast.parse(path.read_text())
        code_without_docstrings(tree)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split('.')[0])
        check('re' not in imported, name + ' imports re on the inference path')
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                low = node.id.lower()
                check(not any(t in low for t in FORBIDDEN_CODE_TOKENS),
                      name + ' carries a forbidden identifier')
            if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
                words = [e.value for e in node.elts
                         if isinstance(e, ast.Constant) and isinstance(e.value, str)
                         and TITLE_WORD.match(e.value)]
                check(len(words) < 3, name + ' carries a hardcoded name list')


def check_source_sanity(root):
    files = relative_files(root)
    for rel in files:
        path = root / rel
        check(path.stat().st_size <= MAX_FILE_BYTES, 'file above 2 MB: ' + rel)
        check(not rel.endswith(FORBIDDEN_SUFFIXES), 'forbidden artifact staged: ' + rel)
    for rel in files:
        if rel.endswith('.py'):
            ast.parse((root / rel).read_text())
    check('nl5.cu' in (root / 'compile.sh').read_text(), 'compile.sh must build nl5.cu')


CHECKS = [
    ('sha256sums', check_sha256sums),
    ('preregistration', check_preregistration),
    ('splits', check_splits),
    ('serving', check_serving),
    ('pooled', check_pooled),
    ('parity', check_parity),
    ('probes', check_probes),
    ('streaming', check_streaming),
    ('long', check_long),
    ('archive', check_archive),
    ('decisions', check_decisions),
    ('causal', check_causal),
    ('calibration', lambda root: check_calibration(root, check_splits(root))),
    ('precast', check_precast),
    ('training', check_training),
    ('wiki', check_wiki),
    ('workers', check_workers),
    ('mutations', check_mutations),
    ('r4', check_r4),
    ('kernel_params', check_kernel_params),
    ('source_static', check_source_static),
    ('source_sanity', check_source_sanity),
]


def run_checks(root):
    root = Path(root)
    failures = []
    pooled = None
    for name, fn in CHECKS:
        try:
            result = fn(root)
            if name == 'pooled':
                pooled = result
        except Failure as exc:
            failures.append(name + ': ' + str(exc))
        except Exception as exc:
            failures.append(name + ': unexpected ' + type(exc).__name__)
    if pooled is not None and not any(f.startswith('pooled') for f in failures):
        try:
            check_headlines(pooled)
        except Failure as exc:
            failures.append('headlines: ' + str(exc))
    return failures


def main():
    failures = run_checks(ROOT)
    summary = {
        'checks': len(CHECKS) + 1,
        'failures': failures,
        'status': 'pass' if not failures else 'fail',
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
