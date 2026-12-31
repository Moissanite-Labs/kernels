"""Deterministic in-memory mutation campaign for the priority-eviction study.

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

DATA_FILES = ('ARCHIVE.csv', 'A_REPLICATION.csv', 'CUTS.csv', 'DECISIONS.json',
              'DEVICE_OPS_SUMMARY.csv', 'G5.csv', 'GRIDS.csv', 'HISTOGRAM.csv',
              'LOCK.json', 'LONG.csv', 'LONG_SEEDS.csv', 'MARGINS.csv',
              'NO_DRIFT.csv', 'OCCUPANCY.csv', 'ONLINE.csv', 'OVERFLOW.csv',
              'OVERWRITE.csv', 'PARITY.csv', 'POOLED.csv', 'PREFILL.csv',
              'PROBES.csv', 'PREREGISTRATION.json', 'RELATIONS.csv',
              'SERVING.csv', 'TAIL.csv', 'TEST_OPEN.json', 'TIMING.csv',
              'WORKERS.csv', 'WORKER_ENERGY.csv')


def load_all():
    return {
        'serving': V.read_csv('SERVING.csv'),
        'pooled': V.read_csv('POOLED.csv'),
        'long': V.read_csv('LONG.csv'),
        'long_seeds': V.read_csv('LONG_SEEDS.csv'),
        'histogram': V.read_csv('HISTOGRAM.csv'),
        'margins': V.read_csv('MARGINS.csv'),
        'tail': V.read_csv('TAIL.csv'),
        'relations': V.read_csv('RELATIONS.csv'),
        'overwrite': V.read_csv('OVERWRITE.csv'),
        'overflow': V.read_csv('OVERFLOW.csv'),
        'probes': V.read_csv('PROBES.csv'),
        'no_drift': V.read_csv('NO_DRIFT.csv'),
        'archive': V.read_csv('ARCHIVE.csv'),
        'g5': V.read_csv('G5.csv'),
        'cuts': V.read_csv('CUTS.csv'),
        'grids': V.read_csv('GRIDS.csv'),
        'a_replication': V.read_csv('A_REPLICATION.csv'),
        'parity': V.read_csv('PARITY.csv'),
        'online': V.read_csv('ONLINE.csv'),
        'workers': V.read_csv('WORKERS.csv'),
        'worker_energy': V.read_csv('WORKER_ENERGY.csv'),
        'timing': V.read_csv('TIMING.csv'),
        'prefill': V.read_csv('PREFILL.csv'),
        'device_ops': V.read_csv('DEVICE_OPS_SUMMARY.csv'),
        'occupancy': V.read_csv('OCCUPANCY.csv'),
        'lock': V.load_json('LOCK.json'),
        'prereg': V.load_json('PREREGISTRATION.json'),
        'test_open': V.load_json('TEST_OPEN.json'),
        'decisions': V.load_json('DECISIONS.json'),
    }


def run_serving(serving, pooled):
    idx = V.check_serving_rows(serving)
    V.check_pooled(idx, pooled)


def run_device_ops(summary, serving, pooled):
    idx = V.check_serving_rows(serving)
    V.check_device_ops(summary, idx, V.by(pooled, 'arm', 'B'))


def baseline(data):
    """The unmutated artifacts must pass every data check first."""
    run_serving(data['serving'], data['pooled'])
    V.check_long(data['long'], data['long_seeds'])
    V.check_margins(data['histogram'], data['margins'], data['tail'])
    V.check_relations(data['relations'])
    V.check_adversaries(data['overwrite'], data['overflow'], data['probes'],
                        data['no_drift'])
    V.check_archive(data['archive'], data['g5'], data['cuts'], data['grids'])
    V.check_replication(data['a_replication'], data['decisions'])
    V.check_parity(data['parity'], data['online'], data['decisions'])
    V.check_workers(data['workers'], data['worker_energy'], data['decisions'])
    V.check_prefill(data['timing'], data['prefill'])
    run_device_ops(data['device_ops'], data['serving'], data['pooled'])
    V.check_occupancy(data['occupancy'])
    V.check_lock(data['lock'], data['prereg'], data['test_open'], data['decisions'])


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
        c.fault(label, run_serving, serving, pooled)

    def srow(serving, seed, arm, b):
        return find(serving, seed=seed, arm=arm, B=str(b))

    def prow(pooled, arm, b):
        return find(pooled, arm=arm, B=str(b))

    serving_case('serving_tokens', lambda s, p: bump(srow(s, '24017', 'FIFO-128', 128), 'tokens'))
    serving_case('serving_ns', lambda s, p: bump(srow(s, '24017', 'FIFO-128', 128), 'ns'))
    serving_case('serving_joules', lambda s, p: bump(srow(s, '24017', 'FIFO-128', 128), 'joules'))
    serving_case('serving_peak', lambda s, p: srow(s, '24017', 'FIFO-128', 128).update(
        peak=str(int(srow(s, '24017', 'A-precast', 128)['peak']) + 1)))
    serving_case('serving_win_flag', lambda s, p: srow(s, '24017', 'FIFO-128', 128).update(win='0'))
    serving_case('serving_us_step', lambda s, p: bump(srow(s, '24017', 'MINMARG-32', 1), 'us_step'))
    serving_case('serving_delta_c', lambda s, p: bump(srow(s, '24017', 'FIFO-32', 1), 'delta_C_us'))
    serving_case('serving_pooled_tok_s', lambda s, p: bump(prow(p, 'FIFO-128', 128), 'tok_s'))
    serving_case('serving_pooled_win', lambda s, p: prow(p, 'FIFO-128', 128).update(win='0'))
    serving_case('serving_pooled_wins', lambda s, p: prow(p, 'MINMARG-32', 128).update(wins='2'))
    serving_case('serving_pooled_joules', lambda s, p: bump(prow(p, 'FIFO-128', 128), 'joules'))
    serving_case('serving_headline_ratio', lambda s, p: bump(srow(s, '24017', 'MINMARG-32', 128), 'tokens', 1000))
    serving_case('serving_seed_sweep', lambda s, p: srow(s, '24043', 'TAU-MINMARG-32', 64).update(
        peak=str(int(srow(s, '24043', 'A-precast', 64)['peak']) + 1)))

    def long_case(label, mutate):
        rows = copy.deepcopy(data['long'])
        seeds = copy.deepcopy(data['long_seeds'])
        mutate(rows, seeds)
        c.fault(label, V.check_long, rows, seeds)

    def lrow(rows, t, arm, task='all'):
        return find(rows, T=str(t), arm=arm, task=task)

    long_case('long_hits_128k_fifo128', lambda r, s: bump(lrow(r, 131072, 'FIFO-128'), 'hits'))
    long_case('long_hits_64k_minmarg32', lambda r, s: bump(lrow(r, 65536, 'MINMARG-32'), 'hits'))
    long_case('long_hits_16k_fifo32', lambda r, s: bump(lrow(r, 16384, 'FIFO-32'), 'hits', -1))
    long_case('long_accuracy', lambda r, s: bump(lrow(r, 131072, 'FIFO-128'), 'accuracy', V.D('0.001')))
    long_case('long_unlimited', lambda r, s: bump(lrow(r, 131072, 'MINMARG-128'), 'unlimited'))
    long_case('long_exact_128k', lambda r, s: bump(lrow(r, 131072, 'FIFO-32'), 'exact'))
    long_case('long_off_128k', lambda r, s: bump(lrow(r, 131072, 'FIFO-32'), 'off'))
    long_case('long_evictions_128k_fifo32', lambda r, s: bump(lrow(r, 131072, 'FIFO-32'), 'evictions', -1))
    long_case('long_evictions_128k_fifo128', lambda r, s: lrow(r, 131072, 'FIFO-128').update(evictions='1'))
    long_case('long_true_evicted', lambda r, s: bump(lrow(r, 131072, 'MINMARG-32'), 'true_evicted'))
    long_case('long_rescued_64k', lambda r, s: bump(lrow(r, 65536, 'FIFO-32'), 'rescued'))
    long_case('long_gained', lambda r, s: bump(lrow(r, 65536, 'MINMARG-32'), 'gained'))
    long_case('long_lost', lambda r, s: bump(lrow(r, 131072, 'MINMARG-32'), 'lost'))
    long_case('long_reject_off', lambda r, s: bump(lrow(r, 131072, 'MINMARG-32'), 'reject_off'))
    long_case('long_queries', lambda r, s: lrow(r, 131072, 'FIFO-128').update(queries='1151'))
    long_case('long_attribution', lambda r, s: bump(lrow(r, 131072, 'MINMARG-32'), 'loss_prose_higher'))
    long_case('long_absent_link', lambda r, s: bump(lrow(r, 131072, 'MINMARG-32'), 'absent_link'))
    long_case('long_zero_control', lambda r, s: bump(lrow(r, 65536, 'C-precast'), 'hits'))
    long_case('long_suite_sum', lambda r, s: bump(lrow(r, 65536, 'FIFO-32', 'one'), 'hits'))
    long_case('long_seed_sum', lambda r, s: bump(
        find(s, seed='24017', T='131072', arm='FIFO-128', task='one'), 'hits'))

    def margins_case(label, mutate):
        hist = copy.deepcopy(data['histogram'])
        margins = copy.deepcopy(data['margins'])
        tail = copy.deepcopy(data['tail'])
        mutate(hist, margins, tail)
        c.fault(label, V.check_margins, hist, margins, tail)

    margins_case('margins_hist_count', lambda h, m, t: bump(
        find(h, T='131072', seed='24017', kind='exact'), 'count'))
    margins_case('margins_mean', lambda h, m, t: bump(
        find(m, T='131072', seed='all', kind='exact'), 'mean', V.D('0.001')))
    margins_case('margins_std', lambda h, m, t: bump(
        find(m, T='131072', seed='all', kind='prose'), 'std', V.D('0.001')))
    margins_case('margins_distinct', lambda h, m, t: find(
        m, T='131072', seed='24017', kind='exact').update(distinct='4'))
    margins_case('margins_p50', lambda h, m, t: bump(
        find(m, T='65536', seed='all', kind='exact'), 'p50', V.D('0.001')))
    margins_case('margins_min', lambda h, m, t: bump(
        find(m, T='16384', seed='all', kind='exact'), 'min', V.D('-0.001')))
    margins_case('margins_stability', lambda h, m, t: find(
        h, T='131072', seed='24089', kind='exact').update(margin='1.5'))
    margins_case('margins_pooled_row', lambda h, m, t: bump(
        find(h, T='131072', seed='all', kind='exact'), 'count'))
    margins_case('tail_crossover', lambda h, m, t: bump(
        find(t, T='65536', seed='all'), 'higher', -1))
    margins_case('tail_both', lambda h, m, t: bump(find(t, T='131072', seed='all'), 'both'))
    margins_case('tail_equal', lambda h, m, t: bump(find(t, T='16384', seed='all'), 'equal'))

    def relations_case(label, mutate):
        rows = copy.deepcopy(data['relations'])
        mutate(rows)
        c.fault(label, V.check_relations, rows)

    relations_case('relations_retained_mentor', lambda r: bump(
        find(r, T='131072', relation='mentor'), 'retained'))
    relations_case('relations_survival_partner', lambda r: bump(
        find(r, T='131072', relation='partner'), 'survival', V.D('0.001')))
    relations_case('relations_extracted_friend', lambda r: bump(
        find(r, T='131072', relation='friend'), 'extracted'))

    def adv_case(label, mutate):
        ow = copy.deepcopy(data['overwrite'])
        ov = copy.deepcopy(data['overflow'])
        pr = copy.deepcopy(data['probes'])
        nd = copy.deepcopy(data['no_drift'])
        mutate(ow, ov, pr, nd)
        c.fault(label, V.check_adversaries, ow, ov, pr, nd)

    adv_case('overwrite_lower', lambda o, v, p, n: bump(find(o, seed='24017'), 'lower'))
    adv_case('overwrite_updated', lambda o, v, p, n: bump(find(o, seed='24043'), 'updated'))
    adv_case('overwrite_lower_hit', lambda o, v, p, n: bump(find(o, seed='24089'), 'lower_hit'))
    adv_case('overflow_40_m32', lambda o, v, p, n: bump(
        find(v, seed='24017', n='40', arm='FIFO-32', mode='injected'), 'retained'))
    adv_case('overflow_48_m128', lambda o, v, p, n: bump(
        find(v, seed='24017', n='48', arm='MINMARG-128', mode='injected'), 'retained', -1))
    adv_case('overflow_text_40', lambda o, v, p, n: bump(
        find(v, seed='24017', n='40', arm='FIFO-128', mode='text'), 'extracted'))
    adv_case('overflow_halves', lambda o, v, p, n: bump(
        find(v, seed='24017', n='40', arm='FIFO-32', mode='injected'), 'first_half'))
    adv_case('probes_size', lambda o, v, p, n: find(
        p, seed='24017', kind='lower', arm='FIFO-128').update(size='32'))
    adv_case('no_drift_changes', lambda o, v, p, n: find(
        n, T='131072', arm='MINMARG-128').update(tape_changes='1'))
    adv_case('no_drift_decode', lambda o, v, p, n: find(
        n, T='16384', arm='MINMARG-32').update(decode_changes='1'))
    adv_case('no_drift_prompts', lambda o, v, p, n: bump(
        find(n, T='65536', arm='MINMARG-32'), 'prompts'))

    def archive_case(label, mutate):
        ar = copy.deepcopy(data['archive'])
        g5 = copy.deepcopy(data['g5'])
        cuts = copy.deepcopy(data['cuts'])
        grids = copy.deepcopy(data['grids'])
        mutate(ar, g5, cuts, grids)
        c.fault(label, V.check_archive, ar, g5, cuts, grids)

    archive_case('archive_hit', lambda a, g, c, r: bump(
        find(a, arm='FIFO-32', T='2048', task='one'), 'hit'))
    archive_case('archive_changed', lambda a, g, c, r: bump(
        find(a, arm='MINMARG-32', T='4096', task='two'), 'changed'))
    archive_case('archive_cuts', lambda a, g, c, r: bump(
        find(a, arm='FIFO-128', T='8192', task='passive'), 'cuts'))
    archive_case('g5_passed', lambda a, g, c, r: find(
        g, arm='FIFO-32', grid='2048').update(passed='0'))
    archive_case('cuts_exact', lambda a, g, c, r: find(
        c, arm='FIFO-32', T='2048').update(exact='0'))
    archive_case('cuts_max_abs', lambda a, g, c, r: find(
        c, arm='MINMARG-32', T='4096').update(max_abs='0.5'))
    archive_case('cuts_hash', lambda a, g, c, r: find(
        c, arm='FIFO-32', T='2048').update(alternate='0' * 64))
    archive_case('grids_hit', lambda a, g, c, r: bump(
        find(r, arm='FIFO-32', grid='2048'), 'hit'))
    archive_case('grids_g2', lambda a, g, c, r: find(
        r, arm='MINMARG-128', grid='4096').update(G2='9'))
    archive_case('grids_g5', lambda a, g, c, r: find(
        r, arm='FIFO-128', grid='2048').update(G5='21'))
    archive_case('grids_cuts', lambda a, g, c, r: find(
        r, arm='TAU-MINMARG-32', grid='4096').update(cuts='239'))
    archive_case('grids_removed_tau', lambda a, g, c, r: find(
        r, arm='TAU-MINMARG-32', grid='2048').update(removed='39'))
    archive_case('grids_total', lambda a, g, c, r: find(
        r, arm='FIFO-32', grid='2048').update(total='7679'))

    def replication_case(label, mutate):
        rows = copy.deepcopy(data['a_replication'])
        decisions = copy.deepcopy(data['decisions'])
        mutate(rows, decisions)
        c.fault(label, V.check_replication, rows, decisions)

    replication_case('replication_hits', lambda r, d: bump(find(r, seed='24017', T='16384', task='one'), 'hits'))
    replication_case('replication_diffs', lambda r, d: bump(find(r, seed='24043', T='32768', task='two'), 'byte_diffs'))
    replication_case('replication_total', lambda r, d: bump(find(r, seed='24089', T='65536', task='passive'), 'n'))
    replication_case('replication_decisions', lambda r, d: d['A_repeat'].update(total=3455))

    def parity_case(label, mutate):
        parity = copy.deepcopy(data['parity'])
        online = copy.deepcopy(data['online'])
        decisions = copy.deepcopy(data['decisions'])
        mutate(parity, online, decisions)
        c.fault(label, V.check_parity, parity, online, decisions)

    parity_case('parity_bytes', lambda p, o, d: bump(find(p, seed='24017', arm='FIFO-32', B='1'), 'bytes'))
    parity_case('parity_greedy', lambda p, o, d: bump(find(p, seed='24017', arm='MINMARG-32', B='1'), 'greedy'))
    parity_case('parity_copy', lambda p, o, d: bump(find(p, seed='24017', arm='FIFO-128', B='128'), 'copy'))
    parity_case('online_positions', lambda p, o, d: bump(find(o, seed='24017', T='131072', arm='FIFO-32'), 'positions'))
    parity_case('online_diffs', lambda p, o, d: find(o, seed='24017', T='16384', arm='MINMARG-32').update(copy_diffs='1'))
    parity_case('online_slot_diffs', lambda p, o, d: find(o, seed='24043', T='65536', arm='FIFO-128').update(slot_diffs='1'))
    parity_case('decisions_paired_wins', lambda p, o, d: d['arms']['FIFO-32'].update(paired_wins=14))
    parity_case('decisions_positions', lambda p, o, d: d['arms']['MINMARG-128'].update(positions=283115519))

    def worker_case(label, mutate):
        workers = copy.deepcopy(data['workers'])
        energy = copy.deepcopy(data['worker_energy'])
        decisions = copy.deepcopy(data['decisions'])
        mutate(workers, energy, decisions)
        c.fault(label, V.check_workers, workers, energy, decisions)

    worker_case('worker_cleanup', lambda w, e, d: find(w, worker='validate_all').update(cleanup_bytes='1'))
    worker_case('worker_post_mib', lambda w, e, d: find(w, worker='ladder_all').update(post_mib='3'))
    worker_case('worker_rc', lambda w, e, d: find(w, worker='stress_all').update(rc='1'))
    worker_case('energy_joules', lambda w, e, d: bump(find(e, worker='validate_all'), 'joules', V.D('0.001')))
    worker_case('energy_twice_mw_ns', lambda w, e, d: bump(find(e, worker='ladder_all'), 'twice_mW_ns', 10 ** 12))
    worker_case('energy_avg_w', lambda w, e, d: bump(find(e, worker='timing_all'), 'avg_w', V.D('0.001')))
    worker_case('energy_board_peak', lambda w, e, d: find(e, worker='archive_all').update(
        board_peak=str(int(find(w, worker='archive_all')['board_peak']) + 1)))
    worker_case('decisions_energy', lambda w, e, d: d.update(worker_energy_J=103545.5))

    def prefill_case(label, mutate):
        timing = copy.deepcopy(data['timing'])
        prefill = copy.deepcopy(data['prefill'])
        mutate(timing, prefill)
        c.fault(label, V.check_prefill, timing, prefill)

    prefill_case('prefill_ms', lambda t, p: bump(find(p, arm='FIFO-128', T='131072'), 'ms', V.D('0.001')))
    prefill_case('prefill_tok_s', lambda t, p: bump(find(p, arm='A-precast', T='16384'), 'tok_s', V.D('1')))
    prefill_case('prefill_mib', lambda t, p: bump(find(p, arm='C-precast', T='65536'), 'MiB', V.D('0.001')))
    prefill_case('timing_median_ns', lambda t, p: bump(find(t, seed='24017', arm='FIFO-32', T='16384'), 'median_ns'))
    prefill_case('timing_peak', lambda t, p: bump(find(t, seed='24017', arm='FIFO-32', T='16384'), 'peak'))

    def device_ops_case(label, mutate):
        summary = copy.deepcopy(data['device_ops'])
        serving = copy.deepcopy(data['serving'])
        pooled = copy.deepcopy(data['pooled'])
        mutate(summary, serving, pooled)
        c.fault(label, run_device_ops, summary, serving, pooled)

    device_ops_case('device_ops_median', lambda s, v, p: find(s, B='128', arm='FIFO-128').update(ops_median='125'))
    device_ops_case('device_ops_min', lambda s, v, p: find(s, B='1', arm='A-precast').update(ops_min='76'))
    device_ops_case('device_ops_rows', lambda s, v, p: bump(find(s, B='128', arm='FIFO-128'), 'device_op_rows'))
    device_ops_case('device_ops_total', lambda s, v, p: bump(find(s, B='ALL', arm='ALL'), 'device_op_rows'))
    device_ops_case('device_ops_serving_ops', lambda s, v, p: bump(
        find(v, seed='24017', arm='FIFO-128', B='128'), 'ops'))

    def occupancy_case(label, mutate):
        rows = copy.deepcopy(data['occupancy'])
        mutate(rows)
        c.fault(label, V.check_occupancy, rows)

    occupancy_case('occupancy_over32', lambda r: bump(find(r, T='65536'), 'over32'))
    occupancy_case('occupancy_max', lambda r: bump(find(r, T='131072'), 'max'))
    occupancy_case('occupancy_over128', lambda r: find(r, T='131072').update(over128='1'))

    def lock_case(label, mutate):
        lock = copy.deepcopy(data['lock'])
        prereg = copy.deepcopy(data['prereg'])
        test_open = copy.deepcopy(data['test_open'])
        decisions = copy.deepcopy(data['decisions'])
        mutate(lock, prereg, test_open, decisions)
        c.fault(label, V.check_lock, lock, prereg, test_open, decisions)

    def selected(lock):
        return [c for c in lock['candidates']
                if V.D(str(c['delta_tau'])) == V.D(str(lock['delta_tau']))][0]

    lock_case('lock_wiki', lambda l, p, t, d: bump(selected(l), 'wiki'))
    lock_case('lock_off', lambda l, p, t, d: bump(selected(l), 'off'))
    lock_case('lock_delta_tau', lambda l, p, t, d: l.update(delta_tau=-5.668571472167969))
    lock_case('lock_candidate_facts', lambda l, p, t, d: selected(l).update(facts=24017))
    lock_case('lock_eligible_flag', lambda l, p, t, d: selected(l).update(eligible=False))
    lock_case('lock_native_wiki', lambda l, p, t, d: [c for c in l['candidates']
                                                       if c['delta_tau'] == 0][0].update(wiki=1454))
    lock_case('lock_chronology', lambda l, p, t, d: p.update(registered_ns=l['locked_ns'] + 1))
    lock_case('lock_test_open_receipt', lambda l, p, t, d: t.update(lock='0' * 64))
    lock_case('lock_plan_receipt', lambda l, p, t, d: l.update(plan='0' * 64))
    lock_case('lock_prereg_note', lambda l, p, t, d: p.update(sanitization='no receipt here'))
    lock_case('decisions_scalar', lambda l, p, t, d: d.update(scalar=True))
    lock_case('decisions_primary', lambda l, p, t, d: d.update(primary=False))

    # Manifest, seal, hygiene and source-scan families run on constructed
    # in-memory inputs so the campaign is independent of seal state.
    hashes = {rel: V.sha256_bytes((V.ROOT / rel).read_bytes()) for rel in DATA_FILES}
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
    manifest_case('manifest_drop_line', lambda t: '\n'.join(t.splitlines()[1:]) + '\n')
    manifest_case('manifest_phantom_entry', lambda t: t + ('0' * 64 + '  MISSING.csv\n'))
    manifest_case('manifest_self_listed', lambda t: t + ('0' * 64 + '  SHA256SUMS\n'))
    manifest_case('manifest_duplicate', lambda t: t + t.splitlines()[0] + '\n')

    for name, stem in (('prereg', 'PREREGISTRATION'), ('lock', 'LOCK')):
        digest = hashes[stem + '.json']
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
             for name in V.TOOLS + ('run_r4',)}
    c.fault('source_stdlib_import', V.check_stdlib_only,
            {**tools, 'verify_study.py': tools['verify_study.py'] + '\nimport numpy\n'})

    report = c.report()
    V.check(not report['survivors'], 'mutation survivors')
    V.check(report['killed'] == report['attempted'] >= 64, 'mutation kill rate')
    V.check(len(report['families']) >= 64, 'mutation family count')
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