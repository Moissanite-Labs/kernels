"""Deterministic in-memory mutation campaign for the pre-cast BF16 study.

Pure standard library. Loads the staged CSV and JSON artifacts, confirms
the unmutated data passes every verifier check, then injects one negative
mutation per family into an in-memory copy and requires the corresponding
check to reject it. Only explicit rejections count as kills. Working
files are never modified. The expected result is every family attempted,
every family killed, zero survivors.
"""
import copy
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import verify_study as V

DATA_FILES = ('ARCHIVE.csv', 'ATEN.csv', 'CAUSAL.csv', 'DECISIONS.json',
              'FACTORIAL.csv', 'FP32.csv', 'FP32_ROWS.csv', 'LOCK.json',
              'LONG.csv', 'LONG_SEEDS.csv', 'ONLINE.csv', 'PARITY.csv',
              'PASSIVE.csv', 'POOLED.csv', 'PRECAST.csv',
              'PREREGISTRATION.json', 'PROBES.csv', 'PROFILE.csv',
              'SERVING.csv', 'SPLITS.csv', 'TEST_OPEN.json',
              'VALIDATION.csv', 'WORKER_ENERGY.csv', 'WORKERS.csv')


def load_all():
    return {
        'serving': V.read_csv('SERVING.csv'),
        'pooled': V.read_csv('POOLED.csv'),
        'precast': V.read_csv('PRECAST.csv'),
        'parity': V.read_csv('PARITY.csv'),
        'fp32': V.read_csv('FP32.csv'),
        'validation': V.read_csv('VALIDATION.csv'),
        'lock': V.load_json('LOCK.json'),
        'decisions': V.load_json('DECISIONS.json'),
        'prereg': V.load_json('PREREGISTRATION.json'),
        'test_open': V.load_json('TEST_OPEN.json'),
        'splits': V.read_csv('SPLITS.csv'),
        'long': V.read_csv('LONG.csv'),
        'online': V.read_csv('ONLINE.csv'),
        'workers': V.read_csv('WORKERS.csv'),
    }


def baseline(data):
    """The unmutated artifacts must pass every data check first."""
    V.check_serving(data['serving'], data['pooled'])
    V.check_precast(data['precast'])
    V.check_parity(data['parity'])
    V.check_fp32(data['fp32'])
    V.check_calibration(data['validation'], data['lock'], data['decisions'],
                        data['prereg'], data['test_open'])
    V.check_splits(data['splits'], data['prereg'])
    V.check_long(data['long'])
    V.check_online(data['online'])
    V.check_workers(data['workers'])


def find(rows, **want):
    for row in rows:
        if all(row[k] == v for k, v in want.items()):
            return row
    raise V.Failure('row not found: ' + repr(want))


def bump(row, field, delta=1):
    row[field] = str(V.D(row[field]) + delta)


class Campaign:
    def __init__(self):
        self.killed = {}
        self.survivors = []
        self.digest = hashlib.sha256()

    def fault(self, label, fn, *args):
        index = self.killed.get(label, 0)
        try:
            fn(*args)
        except V.Failure as exc:
            self.killed[label] = index + 1
            self.digest.update(f'{label}/{index}/{exc}\n'.encode())
        else:
            self.survivors.append([label, index])

    def report(self):
        total = sum(self.killed.values())
        return {'attempted': total + len(self.survivors),
                'families': dict(sorted(self.killed.items())),
                'killed': total,
                'ledger_sha256': self.digest.hexdigest(),
                'survivors': self.survivors}


def run_campaign(data):
    c = Campaign()

    def serving_case(label, mutate):
        serving = copy.deepcopy(data['serving'])
        pooled = copy.deepcopy(data['pooled'])
        mutate(serving, pooled)
        c.fault(label, V.check_serving, serving, pooled)

    serving_case('serving_tokens', lambda s, p: bump(
        find(s, seed='24017', B='1', arm='np'), 'tokens'))
    serving_case('serving_ns', lambda s, p: bump(
        find(s, seed='24017', B='1', arm='np'), 'ns'))
    serving_case('serving_seconds', lambda s, p: bump(
        find(s, seed='24017', B='1', arm='np'), 'seconds'))
    serving_case('serving_joules', lambda s, p: bump(
        find(s, seed='24017', B='1', arm='np'), 'joules'))
    serving_case('serving_peak_win', lambda s, p: find(
        s, seed='24017', B='1', arm='np').update(
        peak=str(int(find(s, seed='24017', B='1', arm='A')['peak']) + 1)))
    serving_case('serving_pooled_win', lambda s, p: find(
        p, B='1', arm='np').update(tok_s=find(p, B='1', arm='A')['tok_s']))
    serving_case('serving_delta_us', lambda s, p: bump(
        find(s, seed='24017', B='1', arm='Cp'), 'ns'))
    serving_case('serving_ratio_128', lambda s, p: bump(
        find(s, seed='24017', B='128', arm='Ap'), 'tokens'))
    serving_case('serving_seed_flag', lambda s, p: find(
        s, seed='24017', B='1', arm='np').update(both='0'))

    def precast_case(label, arm, field, value):
        rows = copy.deepcopy(data['precast'])
        find(rows, seed='24017', B='1', arm=arm)[field] = str(value)
        c.fault(label, V.check_precast, rows)

    precast_case('precast_differences', 'np', 'differences', 1)
    precast_case('precast_hidden', 'np', 'hidden', 1)
    precast_case('precast_logits', 'cp2', 'logits', 1)
    precast_case('precast_terminal', 'cp2', 'terminal', 1)
    precast_case('precast_bytes_total', 'np', 'bytes', 95)
    precast_case('precast_extra_bytes', 'np', 'extra', 4340223)

    def parity_case(label, field, value):
        rows = copy.deepcopy(data['parity'])
        find(rows, seed='24017', B='1', arm='np')[field] = str(value)
        c.fault(label, V.check_parity, rows)

    parity_case('parity_greedy', 'greedy', 1)
    parity_case('parity_copy', 'copy', 1)
    parity_case('parity_action', 'action', 1)
    parity_case('parity_positions', 'positions', 33)

    def fp32_case(label, arm, field, delta):
        rows = copy.deepcopy(data['fp32'])
        bump(find(rows, seed='24017', B='1', arm=arm), field, delta)
        c.fault(label, V.check_fp32, rows)

    fp32_case('fp32_greedy_nl5', 'np', 'greedy', 1)
    fp32_case('fp32_greedy_cal2', 'cp2', 'greedy', -1)
    fp32_case('fp32_copy_nl5', 'np', 'copy', 1)
    fp32_case('fp32_action_cal2', 'cp2', 'action', -1)
    fp32_case('fp32_positions', 'np', 'positions', 1)

    def calibration_case(label, mutate):
        validation = copy.deepcopy(data['validation'])
        lock = copy.deepcopy(data['lock'])
        decisions = copy.deepcopy(data['decisions'])
        test_open = copy.deepcopy(data['test_open'])
        mutate(validation, lock, decisions, test_open)
        c.fault(label, V.check_calibration, validation, lock, decisions,
                data['prereg'], test_open)

    calibration_case('cal_multi_threshold', lambda v, l, d, t: find(
        v, arm='w15d1').update(multi='1118'))
    calibration_case('cal_passive_hits', lambda v, l, d, t: find(
        v, arm='w15d1').update(passive='368'))
    calibration_case('cal_locked_row', lambda v, l, d, t: (
        find(v, arm='w15d1').update(locked='0'),
        find(v, arm='w35d1').update(locked='1')))
    calibration_case('cal_lock_winner', lambda v, l, d, t: l['decision'].update(
        winner='w35d1'))
    calibration_case('cal_lock_qualified', lambda v, l, d, t: l['decision'].update(
        qualified=True))
    calibration_case('cal_lock_stats', lambda v, l, d, t: l['decision']['stats'][
        'w15d1'].update(multi=1116))
    calibration_case('cal_plan_receipt', lambda v, l, d, t: l['decision'].update(
        plan='0' * 64))
    calibration_case('cal_test_open_receipt', lambda v, l, d, t: t.update(
        lock='0' * 64))
    calibration_case('cal_grid_cells', lambda v, l, d, t: d['quality'][
        'nl5/2048'].update(cells=9))
    calibration_case('cal_grid_hits', lambda v, l, d, t: d['quality'][
        'cal/4096'].update(hit=5345))

    def long_case(label, mutate):
        rows = copy.deepcopy(data['long'])
        mutate(rows)
        c.fault(label, V.check_long, rows)

    def long_all(rows, t, arm):
        return find(rows, T=str(t), task='all', arm=arm)

    long_case('long_hits_64k', lambda r: bump(long_all(r, 65536, 'nl5'), 'hits'))
    long_case('long_hits_16k', lambda r: bump(long_all(r, 16384, 'nl5'), 'hits', -1))
    long_case('long_fifo_misses', lambda r: bump(long_all(r, 65536, 'nl5'), 'fifo_miss', -1))
    long_case('long_evictions', lambda r: bump(long_all(r, 65536, 'nl5'), 'evictions', -1))
    long_case('long_exact_facts', lambda r: bump(long_all(r, 65536, 'nl5'), 'gold_edges', -1))
    long_case('long_exact_questions', lambda r: bump(long_all(r, 65536, 'nl5'), 'queries', -1))
    long_case('long_positions', lambda r: bump(long_all(r, 65536, 'nl5'), 'positions'))
    long_case('long_decision_parity', lambda r: bump(long_all(r, 65536, 'nl5'), 'copy'))
    long_case('long_cal2_evictions', lambda r: bump(long_all(r, 65536, 'cal'), 'evictions'))
    long_case('long_cal2_hits', lambda r: bump(long_all(r, 65536, 'cal'), 'hits'))
    long_case('long_suite_sum', lambda r: bump(
        find(r, T='65536', task='one', arm='nl5'), 'hits'))
    long_case('long_dense_zero', lambda r: bump(long_all(r, 65536, 'A'), 'hits'))

    def online_case(label, field):
        rows = copy.deepcopy(data['online'])
        bump(find(rows, seed='24017', T='65536', arm='nl5'), field)
        c.fault(label, V.check_online, rows)

    online_case('online_copy_diffs', 'copy')
    online_case('online_action_diffs', 'action')
    online_case('online_positions', 'positions')

    def worker_case(label, field, value):
        rows = copy.deepcopy(data['workers'])
        find(rows, worker='fit_all')[field] = str(value)
        c.fault(label, V.check_workers, rows)

    worker_case('worker_live_bytes', 'cleanup_bytes', 1)
    worker_case('worker_post_exit_mib', 'post_mib', 3)

    # Manifest, seal, hygiene and source-scan families run on constructed
    # in-memory inputs so the campaign is independent of seal state.
    hashes = {rel: V.sha256_bytes((V.ROOT / rel).read_bytes())
              for rel in DATA_FILES}
    files = list(DATA_FILES)
    manifest_text = ''.join(f'{hashes[rel]}  {rel}\n' for rel in sorted(files))

    def manifest_case(label, mutate):
        c.fault(label, V.check_manifest, mutate(manifest_text), hashes, files)

    def flip_hash(text):
        lines = text.splitlines()
        head, tail = lines[0].split('  ')
        replacement = '0' if head[0] != '0' else '1'
        lines[0] = replacement + head[1:] + '  ' + tail
        return '\n'.join(lines) + '\n'

    manifest_case('manifest_hash_flip', flip_hash)
    manifest_case('manifest_drop_line', lambda t: '\n'.join(
        t.splitlines()[1:]) + '\n')
    manifest_case('manifest_phantom_entry', lambda t: t + (
        '0' * 64 + '  MISSING.csv\n'))
    manifest_case('manifest_self_listed', lambda t: t + (
        '0' * 64 + '  SHA256SUMS\n'))

    for name, stem in (('prereg', 'PREREGISTRATION'), ('lock', 'LOCK')):
        digest = hashes[stem + '.json']
        seal = f'{digest}  {stem}.json\n'
        c.fault(f'seal_{name}_flip', V.check_seal,
                ('0' if digest[0] != '0' else '1') + digest[1:] + f'  {stem}.json\n',
                digest, stem)
        c.fault(f'seal_{name}_format', V.check_seal, 'not-a-hash\n', digest, stem)

    c.fault('hygiene_forbidden_suffix', V.check_hygiene,
            files + ['weights/model.npz'], 1000)
    c.fault('hygiene_forbidden_dir', V.check_hygiene,
            files + ['raw/dump.csv'], 1000)
    c.fault('hygiene_total_size', V.check_hygiene, files, 3 * 1024 * 1024)

    c.fault('source_bare_assert', V.check_no_bare_asserts,
            {'injected.py': 'x = 1\nassert x\n'})
    tools = {name + '.py': (V.ROOT / (name + '.py')).read_text()
             for name in V.TOOLS}
    c.fault('source_stdlib_import', V.check_stdlib_only,
            {**tools, 'verify_study.py': tools['verify_study.py'] + '\nimport numpy\n'})

    report = c.report()
    V.check(not report['survivors'], 'mutation survivors')
    V.check(report['killed'] == report['attempted'] >= 24, 'mutation kill rate')
    V.check(len(report['families']) >= 24, 'mutation family count')
    return report


def main():
    args = sys.argv[1:]
    V.check(args in ([], ['--collect']), 'options')
    data = load_all()
    baseline(data)
    output = V.encode(run_campaign(data))
    if args == ['--collect']:
        (ROOT / 'MUTATIONS.json').write_bytes(output)
    else:
        V.check((ROOT / 'MUTATIONS.json').read_bytes() == output,
                'mutation receipt drift')
    sys.stdout.buffer.write(output)


if __name__ == '__main__':
    main()
