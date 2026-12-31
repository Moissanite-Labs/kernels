"""Deterministic in-memory mutation campaign for the span-confidence study.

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

DATA_FILES = ('ARCHIVE.csv', 'CONTINUITY.csv', 'CPU_REFERENCE.csv', 'CUTS.csv',
              'DECISIONS.json', 'DECOMPOSITION.csv', 'DEVICE_OPS_SUMMARY.csv',
              'DISJOINT.csv', 'DISTRACTORS.csv', 'FIT.csv', 'FREEZE.csv',
              'G5.csv', 'GRIDS.csv', 'HISTOGRAM.csv', 'LOCK.json', 'LONG.csv',
              'LONG_SEEDS.csv', 'OCCUPANCY.csv', 'ONLINE.csv', 'OVERFLOW.csv',
              'OVERWRITE.csv', 'PARITY.csv', 'POOLED.csv', 'PREFILL.csv',
              'PREREGISTRATION.json', 'PR_SUMMARY.csv', 'PROBES.csv',
              'RAW_OMISSIONS_PROVENANCE.json', 'SCORES.csv', 'SERVING.csv',
              'SPLITS.csv', 'SUPPRESSION.csv', 'TEST_OPEN.json', 'TIMING.csv',
              'VALIDATION.csv', 'VALIDATION_GATE.csv', 'WORKERS.csv',
              'WORKER_ENERGY.csv')


def load_all():
    return {
        'serving': V.read_csv('SERVING.csv'),
        'pooled': V.read_csv('POOLED.csv'),
        'long': V.read_csv('LONG.csv'),
        'long_seeds': V.read_csv('LONG_SEEDS.csv'),
        'suppression': V.read_csv('SUPPRESSION.csv'),
        'occupancy': V.read_csv('OCCUPANCY.csv'),
        'scores': V.read_csv('SCORES.csv'),
        'histogram': V.read_csv('HISTOGRAM.csv'),
        'validation': V.read_csv('VALIDATION.csv'),
        'pr_summary': V.read_csv('PR_SUMMARY.csv'),
        'validation_gate': V.read_csv('VALIDATION_GATE.csv'),
        'fit': V.read_csv('FIT.csv'),
        'freeze': V.read_csv('FREEZE.csv'),
        'splits': V.read_csv('SPLITS.csv'),
        'disjoint': V.read_csv('DISJOINT.csv'),
        'distractors': V.read_csv('DISTRACTORS.csv'),
        'overwrite': V.read_csv('OVERWRITE.csv'),
        'overflow': V.read_csv('OVERFLOW.csv'),
        'probes': V.read_csv('PROBES.csv'),
        'decomposition': V.read_csv('DECOMPOSITION.csv'),
        'archive': V.read_csv('ARCHIVE.csv'),
        'g5': V.read_csv('G5.csv'),
        'cuts': V.read_csv('CUTS.csv'),
        'grids': V.read_csv('GRIDS.csv'),
        'continuity': V.read_csv('CONTINUITY.csv'),
        'parity': V.read_csv('PARITY.csv'),
        'online': V.read_csv('ONLINE.csv'),
        'cpu_reference': V.read_csv('CPU_REFERENCE.csv'),
        'workers': V.read_csv('WORKERS.csv'),
        'worker_energy': V.read_csv('WORKER_ENERGY.csv'),
        'timing': V.read_csv('TIMING.csv'),
        'prefill': V.read_csv('PREFILL.csv'),
        'device_ops': V.read_csv('DEVICE_OPS_SUMMARY.csv'),
        'provenance': V.load_json('RAW_OMISSIONS_PROVENANCE.json'),
        'lock': V.load_json('LOCK.json'),
        'prereg': V.load_json('PREREGISTRATION.json'),
        'test_open': V.load_json('TEST_OPEN.json'),
        'decisions': V.load_json('DECISIONS.json'),
    }


def run_serving(serving, pooled):
    idx = V.check_serving_rows(serving)
    V.check_pooled(idx, pooled)


def run_long(long_rows, long_seeds):
    V.check_long(long_rows, long_seeds)


def run_suppression(suppression, long_rows):
    V.check_suppression(suppression, long_rows)


def run_scores(scores):
    V.check_scores(scores)


def run_validation(validation, lock):
    V.check_validation(validation, lock)


def run_pr_summary(pr_summary, validation, lock):
    V.check_pr_summary(pr_summary, validation, lock)


def run_fit_freeze(fit, freeze):
    V.check_fit_freeze(fit, freeze)


def run_splits(splits, disjoint):
    V.check_splits(splits, disjoint)


def run_decomposition(decomp, long_rows):
    V.check_decomposition(decomp, long_rows)


def run_archive(archive, g5, cuts, grids):
    V.check_archive(archive, g5, cuts, grids)


def run_parity(parity, online, cpu_reference, decisions):
    V.check_parity(parity, online, cpu_reference, decisions)


def run_workers(workers, worker_energy, serving, decisions):
    V.check_workers(workers, worker_energy, serving, decisions)


def run_prefill(timing, prefill):
    V.check_prefill(timing, prefill)


def run_device_ops(summary, serving, pooled, provenance):
    idx = V.check_serving_rows(serving)
    V.check_device_ops(summary, idx, V.by(pooled, 'arm', 'B'), provenance)


def run_lock(lock, prereg, test_open, decisions):
    V.check_lock(lock, prereg, test_open, decisions)


def baseline(data):
    """The unmutated artifacts must pass every data check first."""
    run_serving(data['serving'], data['pooled'])
    run_long(data['long'], data['long_seeds'])
    run_suppression(data['suppression'], data['long'])
    V.check_occupancy(data['occupancy'])
    run_scores(data['scores'])
    V.check_histogram(data['histogram'])
    run_validation(data['validation'], data['lock'])
    run_pr_summary(data['pr_summary'], data['validation'], data['lock'])
    V.check_validation_gate(data['validation_gate'])
    run_fit_freeze(data['fit'], data['freeze'])
    run_splits(data['splits'], data['disjoint'])
    V.check_distractors(data['distractors'])
    V.check_overwrite(data['overwrite'])
    V.check_overflow(data['overflow'])
    V.check_probes(data['probes'])
    run_decomposition(data['decomposition'], data['long'])
    run_archive(data['archive'], data['g5'], data['cuts'], data['grids'])
    V.check_continuity(data['continuity'])
    run_parity(data['parity'], data['online'], data['cpu_reference'], data['decisions'])
    run_workers(data['workers'], data['worker_energy'], data['serving'], data['decisions'])
    run_prefill(data['timing'], data['prefill'])
    run_device_ops(data['device_ops'], data['serving'], data['pooled'], data['provenance'])
    run_lock(data['lock'], data['prereg'], data['test_open'], data['decisions'])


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

    def case(label, keys, mutate, runner, *runners):
        """Deep-copy the named artifacts, mutate, require rejection."""
        copies = {k: copy.deepcopy(data[k]) for k in keys}
        mutate(copies)
        args = [copies[k] for k in keys]
        c.fault(label, runner, *args)

    def srow(serving, seed, arm, b):
        return find(serving, seed=seed, arm=arm, B=str(b))

    def prow(pooled, arm, b):
        return find(pooled, arm=arm, B=str(b))

    def lrow(long_rows, t, arm, task='all'):
        return find(long_rows, T=str(t), arm=arm, task=task)

    # ---- serving and pooled rates
    case('serving_tokens', ('serving', 'pooled'),
         lambda d: bump(srow(d['serving'], '24017', 'SPANCONF-32', 128), 'tokens'),
         run_serving)
    case('serving_ns', ('serving', 'pooled'),
         lambda d: bump(srow(d['serving'], '24017', 'SPANCONF-32', 128), 'ns'),
         run_serving)
    case('serving_joules', ('serving', 'pooled'),
         lambda d: bump(srow(d['serving'], '24017', 'FIFO-32', 1), 'joules'),
         run_serving)
    case('serving_peak', ('serving', 'pooled'),
         lambda d: srow(d['serving'], '24017', 'SPANCONF-32', 128).update(
             peak=str(int(srow(d['serving'], '24017', 'A-precast', 128)['peak']) + 1)),
         run_serving)
    case('serving_win_flag', ('serving', 'pooled'),
         lambda d: srow(d['serving'], '24017', 'FIFO-128', 64).update(win='0'),
         run_serving)
    case('serving_us_step', ('serving', 'pooled'),
         lambda d: bump(srow(d['serving'], '24017', 'CONTGATE-32', 1), 'us_step'),
         run_serving)
    case('serving_delta_c', ('serving', 'pooled'),
         lambda d: bump(srow(d['serving'], '24017', 'FIFO-32', 1), 'delta_C_us'),
         run_serving)
    case('serving_delta_fifo', ('serving', 'pooled'),
         lambda d: bump(srow(d['serving'], '24017', 'TAU-SPANCONF-32', 8), 'delta_FIFO_us'),
         run_serving)
    case('serving_speedup', ('serving', 'pooled'),
         lambda d: bump(srow(d['serving'], '24017', 'SPANCONF-128', 32), 'speedup_A'),
         run_serving)
    case('serving_pooled_tok_s', ('serving', 'pooled'),
         lambda d: bump(prow(d['pooled'], 'SPANCONF-32', 128), 'tok_s'),
         run_serving)
    case('serving_pooled_win', ('serving', 'pooled'),
         lambda d: prow(d['pooled'], 'TAU-SPANCONF-32', 128).update(win='0'),
         run_serving)
    case('serving_pooled_wins', ('serving', 'pooled'),
         lambda d: prow(d['pooled'], 'FIFO-128', 128).update(wins='2'),
         run_serving)
    case('serving_pooled_joules', ('serving', 'pooled'),
         lambda d: bump(prow(d['pooled'], 'CONTGATE-128', 64), 'joules'),
         run_serving)
    case('serving_pooled_peak', ('serving', 'pooled'),
         lambda d: bump(prow(d['pooled'], 'FIFO-32', 1), 'peak'),
         run_serving)
    case('serving_headline_ratio', ('serving', 'pooled'),
         lambda d: bump(srow(d['serving'], '24043', 'SPANCONF-32', 128), 'tokens', 1000),
         run_serving)
    case('serving_seed_sweep', ('serving', 'pooled'),
         lambda d: srow(d['serving'], '24089', 'CONTGATE-32', 32).update(
             peak=str(int(srow(d['serving'], '24089', 'A-precast', 32)['peak']) + 1)),
         run_serving)

    # ---- long-context hits, accounting and attribution
    case('long_hits_256k_spanconf', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 262144, 'SPANCONF-32'), 'hits'), run_long)
    case('long_hits_64k_fifo32', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 65536, 'FIFO-32'), 'hits'), run_long)
    case('long_hits_16k_gate', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 16384, 'CONTGATE-32'), 'hits', -1), run_long)
    case('long_accuracy', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 131072, 'FIFO-128'), 'accuracy', V.D('0.001')),
         run_long)
    case('long_parity_lost', ('long', 'long_seeds'),
         lambda d: lrow(d['long'], 131072, 'SPANCONF-32').update(lost='1'), run_long)
    case('long_parity_hits', ('long', 'long_seeds'),
         lambda d: lrow(d['long'], 262144, 'Unlimited NL5').update(hits='540'), run_long)
    case('long_tau_lost_64k', ('long', 'long_seeds'),
         lambda d: lrow(d['long'], 65536, 'TAU-SPANCONF-32').update(lost='0'), run_long)
    case('long_evictions_256k', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 262144, 'SPANCONF-32'), 'evictions', -1), run_long)
    case('long_true_evicted_256k', ('long', 'long_seeds'),
         lambda d: lrow(d['long'], 262144, 'SPANCONF-32').update(true_evicted='1'), run_long)
    case('long_admitted_off_tau', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 262144, 'TAU-SPANCONF-32'), 'admitted_off'), run_long)
    case('long_admitted_exact_tau', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 262144, 'TAU-SPANCONF-32'), 'admitted_exact'), run_long)
    case('long_fifo32_true_evicted', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 262144, 'FIFO-32'), 'true_evicted'), run_long)
    case('long_gate_lost_256k', ('long', 'long_seeds'),
         lambda d: lrow(d['long'], 262144, 'CONTGATE-32').update(lost='3'), run_long)
    case('long_multi', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 131072, 'SPANCONF-32', 'multi'), 'hits'), run_long)
    case('long_suite_256k', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 262144, 'SPANCONF-32', 'passive'), 'hits'), run_long)
    case('long_paired16', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 131072, 'SPANCONF-32', 'paired16'), 'hits'), run_long)
    case('long_without_shared', ('long', 'long_seeds'),
         lambda d: lrow(d['long'], 262144, 'SPANCONF-32', 'without_shared').update(hits='274'),
         run_long)
    case('long_with_shared', ('long', 'long_seeds'),
         lambda d: lrow(d['long'], 262144, 'CONTGATE-32', 'without_shared').update(hits='270'),
         run_long)
    case('long_suite_sum', ('long', 'long_seeds'),
         lambda d: bump(lrow(d['long'], 65536, 'FIFO-32', 'one'), 'hits'), run_long)
    case('long_seed_sum', ('long', 'long_seeds'),
         lambda d: bump(find(d['long_seeds'], seed='24017', T='131072',
                             arm='FIFO-128', task='one'), 'hits'), run_long)
    case('long_seed_pairs', ('long', 'long_seeds'),
         lambda d: find(d['long_seeds'], seed='24017', T='262144',
                        arm='SPANCONF-32', task='one').update(pairs='15'), run_long)
    case('long_span_pairs', ('long', 'long_seeds'),
         lambda d: find(d['long_seeds'], seed='24043', T='262144',
                        arm='SPANCONF-32', task='four').update(both='14'), run_long)

    # ---- suppression and occupancy
    case('sup_emitted_tau', ('suppression', 'long'),
         lambda d: bump(find(d['suppression'], T='262144', arm='TAU-SPANCONF-32'), 'emitted'),
         run_suppression)
    case('sup_admitted_tau', ('suppression', 'long'),
         lambda d: find(d['suppression'], T='262144', arm='TAU-SPANCONF-32').update(admitted='97'),
         run_suppression)
    case('sup_fold', ('suppression', 'long'),
         lambda d: bump(find(d['suppression'], T='262144', arm='TAU-SPANCONF-32'), 'admitted_fold',
                        V.D('0.01')), run_suppression)
    case('sup_baseline', ('suppression', 'long'),
         lambda d: bump(find(d['suppression'], T='131072', arm='FIFO-32'), 'baseline'),
         run_suppression)
    case('sup_writes_per_prompt', ('suppression', 'long'),
         lambda d: bump(find(d['suppression'], T='262144', arm='FIFO-32'), 'writes_per_prompt',
                        V.D('0.01')), run_suppression)
    case('sup_gate_fold', ('suppression', 'long'),
         lambda d: find(d['suppression'], T='262144', arm='CONTGATE-32').update(admitted='503'),
         run_suppression)
    case('occ_range_256k', ('occupancy',),
         lambda d: bump(find(d['occupancy'], T='262144', arm='FIFO-128'), 'max'), 
         V.check_occupancy)
    case('occ_over128_256k', ('occupancy',),
         lambda d: find(d['occupancy'], T='262144', arm='FIFO-128').update(over128='1'),
         V.check_occupancy)
    case('occ_over32_256k', ('occupancy',),
         lambda d: find(d['occupancy'], T='262144', arm='FIFO-128').update(over32='575'),
         V.check_occupancy)
    case('occ_mean_256k', ('occupancy',),
         lambda d: bump(find(d['occupancy'], T='262144', arm='FIFO-128'), 'mean', V.D('0.01')),
         V.check_occupancy)

    # ---- scores and histogram
    case('scores_auc', ('scores',),
         lambda d: bump(find(d['scores'], T='262144', seed='24017', name='SPANCONF'), 'twice'),
         run_scores)
    case('scores_cross', ('scores',),
         lambda d: find(d['scores'], T='262144', seed='24089', name='SPANCONF').update(cross='1'),
         run_scores)
    case('scores_g1_support', ('scores',),
         lambda d: find(d['scores'], T='262144', seed='24017', name='SPANCONF').update(support='99'),
         run_scores)
    case('scores_minmarg_collapse', ('scores',),
         lambda d: find(d['scores'], T='262144', seed='24017', name='MINMARG').update(support='5'),
         run_scores)
    case('scores_higher_256k', ('scores',),
         lambda d: bump(find(d['scores'], T='262144', seed='24043', name='SPANCONF'), 'higher'),
         run_scores)
    case('scores_support_claim', ('scores',),
         lambda d: find(d['scores'], T='262144', seed='24017', name='SPANCONF').update(all_support='9810'),
         run_scores)
    case('scores_pooled', ('scores',),
         lambda d: bump(find(d['scores'], T='16384', seed='24017', name='MINMARG'), 'exact'),
         run_scores)
    case('scores_both', ('scores',),
         lambda d: find(d['scores'], T='262144', seed='24017', name='MINMARG').update(both='191'),
         run_scores)
    case('hist_pooled', ('histogram',),
         lambda d: bump(find(d['histogram'], T='262144', seed='all', name='SPANCONF',
                             kind='fact'), 'count'), V.check_histogram)
    case('hist_seed', ('histogram',),
         lambda d: bump(find(d['histogram'], T='262144', seed='24017', name='SPANCONF',
                             kind='prose'), 'count'), V.check_histogram)

    # ---- validation, lock selection and PR operating points
    case('val_kept', ('validation', 'lock'),
         lambda d: bump(find(d['validation'], seed='24017', name='S5'), 'kept', -1),
         run_validation)
    case('val_tau_cushion', ('validation', 'lock'),
         lambda d: bump(find(d['validation'], seed='24017', name='S5'), 'tau', V.D('0.001')),
         run_validation)
    case('val_lock_entry', ('validation', 'lock'),
         lambda d: [v for v in d['lock']['validation']
                    if v['seed'] == 24017 and v['name'] == 'S5'][0].update(admitted=5),
         run_validation)
    case('val_lock_settings', ('validation', 'lock'),
         lambda d: d['lock']['settings']['24017'].update(tau=0.5), run_validation)
    case('val_lock_mode', ('validation', 'lock'),
         lambda d: d['lock']['settings']['24043'].update(mode=4), run_validation)
    case('val_selection', ('validation', 'lock'),
         lambda d: find(d['validation'], seed='24017', name='S5').update(admitted='2000'),
         run_validation)
    case('val_geometry', ('validation', 'lock'),
         lambda d: find(d['validation'], seed='24017', name='S1').update(admitted='10'),
         run_validation)
    case('val_s5_total', ('validation', 'lock'),
         lambda d: find(d['validation'], seed='24089', name='S5').update(admitted='1'),
         run_validation)
    case('pr_points', ('pr_summary', 'validation', 'lock'),
         lambda d: bump(find(d['pr_summary'], seed='24017', name='S5'), 'points'), run_pr_summary)
    case('pr_tp_at_tau', ('pr_summary', 'validation', 'lock'),
         lambda d: bump(find(d['pr_summary'], seed='24017', name='S5'), 'tp_at_tau', -1),
         run_pr_summary)
    case('pr_fp_at_tau', ('pr_summary', 'validation', 'lock'),
         lambda d: bump(find(d['pr_summary'], seed='24043', name='S5'), 'fp_at_tau'),
         run_pr_summary)
    case('pr_precision', ('pr_summary', 'validation', 'lock'),
         lambda d: bump(find(d['pr_summary'], seed='24017', name='S1'), 'precision_at_tau',
                        V.D('0.001')), run_pr_summary)
    case('pr_f1', ('pr_summary', 'validation', 'lock'),
         lambda d: bump(find(d['pr_summary'], seed='24017', name='CONTGATE'), 'f1_max',
                        V.D('0.001')), run_pr_summary)
    case('pr_tau_locked', ('pr_summary', 'validation', 'lock'),
         lambda d: find(d['pr_summary'], seed='24017', name='S5').update(tau='0.5'),
         run_pr_summary)
    case('pr_gate_tau_locked', ('pr_summary', 'validation', 'lock'),
         lambda d: find(d['pr_summary'], seed='24043', name='CONTGATE').update(tau='0.5'),
         run_pr_summary)
    case('pr_auc_step', ('pr_summary', 'validation', 'lock'),
         lambda d: find(d['pr_summary'], seed='24017', name='S5').update(pr_auc_step='0.5'),
         run_pr_summary)
    case('vg_rows', ('validation_gate',),
         lambda d: bump(d['validation_gate'][0], 'rows'), V.check_validation_gate)
    case('vg_diffs', ('validation_gate',),
         lambda d: d['validation_gate'][0].update(decision_diffs='1'), V.check_validation_gate)
    case('vg_max_abs', ('validation_gate',),
         lambda d: d['validation_gate'][0].update(max_abs='1e-05'), V.check_validation_gate)

    # ---- fit, freeze, splits
    case('fit_epoch', ('fit', 'freeze'),
         lambda d: [r for r in d['fit'] if r['seed'] == '24017' and r['chosen'] == '1'][0].update(epoch='30'),
         run_fit_freeze)
    case('fit_chosen_count', ('fit', 'freeze'),
         lambda d: [r for r in d['fit'] if r['seed'] == '24017' and r['epoch'] == '30'][0].update(chosen='1'),
         run_fit_freeze)
    case('freeze_hash', ('fit', 'freeze'),
         lambda d: d['freeze'][0].update(after='0' * 64), run_fit_freeze)
    case('splits_overlap', ('splits', 'disjoint'),
         lambda d: d['splits'][0].update(name_overlap='1'), run_splits)
    case('splits_shared', ('splits', 'disjoint'),
         lambda d: d['splits'][0].update(test_pool_shared='3'), run_splits)
    case('splits_occurrences', ('splits', 'disjoint'),
         lambda d: d['splits'][0].update(shared_occurrences='4'), run_splits)
    case('splits_candidates', ('splits', 'disjoint'),
         lambda d: d['splits'][4].update(shared_candidates='1'), run_splits)
    case('disjoint_overlap', ('splits', 'disjoint'),
         lambda d: d['disjoint'][0].update(overlap='1'), run_splits)

    # ---- adversarial probes
    case('dist_negated', ('distractors',),
         lambda d: bump(find(d['distractors'], seed='24017', arm='SPANCONF-32',
                             kind='negated'), 'decoy_answer'), V.check_distractors)
    case('dist_decoy_total', ('distractors',),
         lambda d: bump(find(d['distractors'], seed='24017', arm='TAU-SPANCONF-32',
                             kind='quoted'), 'decoy_answer'), V.check_distractors)
    case('dist_gate_claim', ('distractors',),
         lambda d: bump(find(d['distractors'], seed='24043', arm='CONTGATE-32',
                             kind='quoted'), 'admitted'), V.check_distractors)
    case('dist_initial', ('distractors',),
         lambda d: bump(find(d['distractors'], seed='24089', arm='FIFO-32',
                             kind='hypothetical'), 'initial'), V.check_distractors)
    case('ow_lower', ('overwrite',),
         lambda d: bump(find(d['overwrite'], seed='24017', arm='SPANCONF-32'), 'lower'),
         V.check_overwrite)
    case('ow_consistency', ('overwrite',),
         lambda d: find(d['overwrite'], seed='24043', arm='FIFO-32').update(updated='1'),
         V.check_overwrite)
    case('ow_gate', ('overwrite',),
         lambda d: bump(find(d['overwrite'], seed='24089', arm='CONTGATE-32'), 'query_hit'),
         V.check_overwrite)
    case('ov_retained', ('overflow',),
         lambda d: bump(find(d['overflow'], seed='24017', n='40', arm='FIFO-32',
                             mode='injected'), 'retained'), V.check_overflow)
    case('ov_halves', ('overflow',),
         lambda d: bump(find(d['overflow'], seed='24017', n='40', arm='FIFO-32',
                             mode='injected'), 'first_half'), V.check_overflow)
    case('ov_fraction', ('overflow',),
         lambda d: bump(find(d['overflow'], seed='24017', n='48', arm='SPANCONF-128',
                             mode='text'), 'retained_fraction', V.D('0.001')), V.check_overflow)
    case('ov_gate_text', ('overflow',),
         lambda d: bump(find(d['overflow'], seed='24043', n='40', arm='CONTGATE-32',
                             mode='text'), 'extracted'), V.check_overflow)
    case('probes_size', ('probes',),
         lambda d: find(d['probes'], seed='24017', kind='lower', arm='FIFO-128').update(size='32'),
         V.check_probes)
    case('probes_slot', ('probes',),
         lambda d: find(d['probes'], seed='24017', kind='tie', arm='SPANCONF-32').update(overwrite_slot='1'),
         V.check_probes)

    # ---- decomposition and archive
    case('decomp_missing', ('decomposition', 'long'),
         lambda d: find(d['decomposition'], T='262144', arm='FIFO-128').update(missing_fact='34'),
         run_decomposition)
    case('decomp_gate', ('decomposition', 'long'),
         lambda d: find(d['decomposition'], T='262144', arm='CONTGATE-32').update(wrong_fact='14'),
         run_decomposition)
    case('decomp_suppressed', ('decomposition', 'long'),
         lambda d: find(d['decomposition'], T='262144', arm='CONTGATE-32').update(suppressed_exact='3'),
         run_decomposition)
    case('decomp_capacity', ('decomposition', 'long'),
         lambda d: find(d['decomposition'], T='262144', arm='FIFO-32').update(capacity='506'),
         run_decomposition)
    case('decomp_ceiling', ('decomposition', 'long'),
         lambda d: find(d['decomposition'], T='131072', arm='SPANCONF-32').update(ceiling='1100'),
         run_decomposition)
    case('arch_regression', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['archive'], arm='SPANCONF-32', T='4096', task='one').update(lost='1'),
         run_archive)
    case('arch_g5', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['g5'], arm='FIFO-32', grid='2048').update(passed='0'), run_archive)
    case('arch_cuts_exact', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['cuts'], arm='FIFO-32', T='2048').update(exact='0'), run_archive)
    case('arch_cuts_hash', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['cuts'], arm='SPANCONF-32', T='4096').update(alternate='0' * 64),
         run_archive)
    case('arch_cuts_max_abs', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['cuts'], arm='CONTGATE-32', T='8192').update(max_abs='0.5'), run_archive)
    case('arch_grids_hit', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: bump(find(d['grids'], arm='CONTGATE-32', grid='2048'), 'hit'), run_archive)
    case('arch_grids_lost', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['grids'], arm='CONTGATE-32', grid='4096').update(lost='20'), run_archive)
    case('arch_grids_removed', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['grids'], arm='TAU-SPANCONF-32', grid='2048').update(removed='8296'),
         run_archive)
    case('arch_grids_g2', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['grids'], arm='FIFO-128', grid='4096').update(G2='9'), run_archive)
    case('arch_distinct_lost', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['archive'], arm='CONTGATE-32', T='4096', task='one').update(lost='0'),
         run_archive)
    case('arch_lost_write', ('archive', 'g5', 'cuts', 'grids'),
         lambda d: find(d['archive'], arm='CONTGATE-32', T='2048', task='two').update(lost_write='0'),
         run_archive)
    case('cont_identical', ('continuity',),
         lambda d: bump(d['continuity'][0], 'identical', -1), V.check_continuity)

    # ---- parity, workers, energy
    case('par_bytes', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: bump(find(d['parity'], seed='24017', arm='FIFO-32', B='1'), 'bytes'),
         run_parity)
    case('par_greedy', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: find(d['parity'], seed='24017', arm='SPANCONF-32', B='1').update(greedy='1'),
         run_parity)
    case('on_positions', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: bump(find(d['online'], seed='24017', T='262144', arm='FIFO-32'), 'positions'),
         run_parity)
    case('on_diffs', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: find(d['online'], seed='24017', T='16384', arm='SPANCONF-32').update(copy_diffs='1'),
         run_parity)
    case('on_slot_diffs', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: find(d['online'], seed='24043', T='65536', arm='FIFO-128').update(slot_diffs='1'),
         run_parity)
    case('cpu_diffs', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: find(d['cpu_reference'], seed='24017', T='16384').update(feature_diffs='1'),
         run_parity)
    case('cpu_candidates', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: bump(d['cpu_reference'][0], 'candidates'), run_parity)
    case('cpu_max_gate', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: d['cpu_reference'][0].update(max_gate_abs='1e-05'), run_parity)
    case('dec_g4', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: d['decisions']['arms']['CONTGATE-32'].update(G4=True), run_parity)
    case('dec_g2', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: d['decisions']['arms']['FIFO-32'].update(G2_32=True), run_parity)
    case('dec_wins', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: d['decisions']['arms']['SPANCONF-32'].update(paired_wins=14), run_parity)
    case('dec_positions', ('parity', 'online', 'cpu_reference', 'decisions'),
         lambda d: d['decisions']['arms']['FIFO-128'].update(positions=434110463), run_parity)
    case('w_cleanup', ('workers', 'worker_energy', 'serving', 'decisions'),
         lambda d: find(d['workers'], worker='validate_all').update(cleanup_bytes='1'),
         run_workers)
    case('w_post_mib', ('workers', 'worker_energy', 'serving', 'decisions'),
         lambda d: find(d['workers'], worker='ladder_all').update(post_mib='3'), run_workers)
    case('w_rc', ('workers', 'worker_energy', 'serving', 'decisions'),
         lambda d: find(d['workers'], worker='stress_all').update(rc='1'), run_workers)
    case('e_joules', ('workers', 'worker_energy', 'serving', 'decisions'),
         lambda d: bump(find(d['worker_energy'], worker='validate_all'), 'joules', V.D('0.001')),
         run_workers)
    case('e_avg_w', ('workers', 'worker_energy', 'serving', 'decisions'),
         lambda d: bump(find(d['worker_energy'], worker='timing_all'), 'avg_w', V.D('0.001')),
         run_workers)
    case('e_board_peak', ('workers', 'worker_energy', 'serving', 'decisions'),
         lambda d: find(d['worker_energy'], worker='archive_all').update(
             board_peak=str(int(find(d['workers'], worker='archive_all')['board_peak']) + 1)),
         run_workers)
    case('e_total', ('workers', 'worker_energy', 'serving', 'decisions'),
         lambda d: d['decisions'].update(worker_energy_J=84630.5), run_workers)
    case('e_active', ('workers', 'worker_energy', 'serving', 'decisions'),
         lambda d: d['decisions'].update(active_energy_J=7019.9), run_workers)

    # ---- prefill and device ops
    case('pf_ms', ('timing', 'prefill'),
         lambda d: bump(find(d['prefill'], arm='FIFO-128', T='131072'), 'ms', V.D('0.001')),
         run_prefill)
    case('pf_tok_s', ('timing', 'prefill'),
         lambda d: bump(find(d['prefill'], arm='A-precast', T='16384'), 'tok_s', V.D('1')),
         run_prefill)
    case('pf_mib', ('timing', 'prefill'),
         lambda d: bump(find(d['prefill'], arm='C-precast', T='65536'), 'MiB', V.D('0.001')),
         run_prefill)
    case('t_ms', ('timing', 'prefill'),
         lambda d: bump(find(d['timing'], seed='24017', arm='FIFO-32', T='16384'), 'ms',
                        V.D('0.001')), run_prefill)
    case('t_peak', ('timing', 'prefill'),
         lambda d: bump(find(d['timing'], seed='24017', arm='FIFO-32', T='16384'), 'peak'),
         run_prefill)
    case('pf_claim_256k', ('timing', 'prefill'),
         lambda d: bump(find(d['prefill'], arm='SPANCONF-32', T='262144'), 'ms', V.D('1')),
         run_prefill)
    case('do_rows', ('device_ops', 'serving', 'pooled', 'provenance'),
         lambda d: bump(find(d['device_ops'], B='128', arm='SPANCONF-32'), 'device_op_rows'),
         run_device_ops)
    case('do_total', ('device_ops', 'serving', 'pooled', 'provenance'),
         lambda d: bump(find(d['device_ops'], B='ALL', arm='ALL'), 'device_op_rows'),
         run_device_ops)
    case('do_ns_order', ('device_ops', 'serving', 'pooled', 'provenance'),
         lambda d: find(d['device_ops'], B='1', arm='A-precast').update(ns_min='99999999'),
         run_device_ops)
    case('do_prov_rows', ('device_ops', 'serving', 'pooled', 'provenance'),
         lambda d: [e for e in d['provenance']['omitted_raw_files']
                    if e['file'] == 'DEVICE_OPS.csv'][0].update(rows=15011), run_device_ops)
    case('do_prov_sha', ('device_ops', 'serving', 'pooled', 'provenance'),
         lambda d: [e for e in d['provenance']['omitted_raw_files']
                    if e['file'] == 'PR.csv'][0].update(sha256='0' * 64), run_device_ops)
    case('do_prov_weights', ('device_ops', 'serving', 'pooled', 'provenance'),
         lambda d: d['provenance'].update(weights=1), run_device_ops)
    case('do_serving_ops', ('device_ops', 'serving', 'pooled', 'provenance'),
         lambda d: bump(find(d['serving'], seed='24017', arm='FIFO-128', B='128'), 'ops'),
         run_device_ops)

    # ---- lock, chronology and decisions
    case('lock_chronology', ('lock', 'prereg', 'test_open', 'decisions'),
         lambda d: d['prereg'].update(registered_ns=d['lock']['locked_ns'] + 1), run_lock)
    case('lock_test_open_receipt', ('lock', 'prereg', 'test_open', 'decisions'),
         lambda d: d['test_open'].update(lock='0' * 64), run_lock)
    case('lock_prereg_note', ('lock', 'prereg', 'test_open', 'decisions'),
         lambda d: d['prereg'].update(sanitization='no receipt here'), run_lock)
    case('lock_plan', ('lock', 'prereg', 'test_open', 'decisions'),
         lambda d: d['lock'].update(plan='0' * 64), run_lock)
    case('lock_file_hash', ('lock', 'prereg', 'test_open', 'decisions'),
         lambda d: d['lock']['files'].update({'raw/Train24017.gz': 'xyz'}), run_lock)
    case('dec_g1', ('lock', 'prereg', 'test_open', 'decisions'),
         lambda d: d['decisions'].update(G1=False), run_lock)
    case('dec_max_distinct', ('lock', 'prereg', 'test_open', 'decisions'),
         lambda d: d['decisions'].update(max_distinct=112), run_lock)
    case('dec_reference_diffs', ('lock', 'prereg', 'test_open', 'decisions'),
         lambda d: d['decisions'].update(reference_diffs=1), run_lock)
    case('prereg_arms', ('lock', 'prereg', 'test_open', 'decisions'),
         lambda d: d['prereg'].update(arms=d['prereg']['arms'][:-1]), run_lock)

    # ---- manifest, seal, hygiene, source and receipt families on
    # constructed in-memory inputs so the campaign is independent of
    # seal state.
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

    good_mut = {'attempted': 64, 'killed': 64, 'families': {'a': 64},
                'survivors': [], 'ledger_sha256': '0' * 64}
    c.fault('mutations_survivors', V.check_mutations_receipt,
            {**good_mut, 'survivors': [['x', 0]]})
    c.fault('mutations_totals', V.check_mutations_receipt,
            {**good_mut, 'killed': 63})
    c.fault('mutations_families', V.check_mutations_receipt,
            {**good_mut, 'attempted': 32, 'killed': 32, 'families': {'a': 32}})

    outputs = {'verify_study': b'{}\n', 'mutate_study': b'{}\n'}
    good_r4 = {'cuda_visible_devices': '', 'byte_identical_stdout': True,
               'tools': {t + '.py': {'identical': True, 'runs': [
                   {'flags': list(f), 'exit_code': 0, 'stderr_bytes': 0,
                    'stdout_bytes': 3, 'sha256': V.sha256_bytes(b'{}\n')}
                   for f in V.FLAGS]} for t in V.TOOLS}}
    c.fault('r4_identity_flag', V.check_r4,
            {**good_r4, 'byte_identical_stdout': False}, outputs)
    c.fault('r4_cuda_visible', V.check_r4,
            {**good_r4, 'cuda_visible_devices': '0'}, outputs)
    c.fault('r4_sha', V.check_r4,
            {**good_r4, 'tools': {t + '.py': {'identical': True, 'runs': [
                {'flags': list(f), 'exit_code': 0, 'stderr_bytes': 0,
                 'stdout_bytes': 3, 'sha256': '0' * 64} for f in V.FLAGS]}
                for t in V.TOOLS}}, outputs)
    c.fault('r4_flags', V.check_r4,
            {**good_r4, 'tools': {t + '.py': {'identical': True, 'runs': [
                {'flags': ['-I'], 'exit_code': 0, 'stderr_bytes': 0,
                 'stdout_bytes': 3, 'sha256': V.sha256_bytes(b'{}\n')}
                for f in V.FLAGS]} for t in V.TOOLS}}, outputs)

    report = c.report()
    V.check(not report['survivors'], 'mutation survivors: ' + repr(report['survivors']))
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
