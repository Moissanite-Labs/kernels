#!/usr/bin/env python3
"""Standalone pure-stdlib CPU verifier for the frozen-pretrained-backbone
32-slot graph-memory epistemic-gate 256K study.

Runs with zero GPU, zero third-party packages, zero network access and zero
external sibling paths inside a fresh clone of this directory. Every check
raises ValueError on failure; there are no bare asserts. All headline
quantities are recomputed deterministically from the shipped canonical CSVs
and compared against the published values.
"""
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

VERIFY_STDOUT = ('study verified | seals and splits intact | 2 models | '
                 '9216 shared | 1440 streams | 240 cuts | 0 discrete differences')
MUTATE_STDOUT = 'mutations | %d killed | 0 survivors | 100%%'

SMOL_DIGEST = 'd382710e5cdc411990683b04ff997991224c41f1121ad7514ed5429430930bbf'
QWEN_DIGEST = '15f0599b8982861ac015073d3a9a88d4f02d35c41267df48d4d0183a67367b09'
SMOL_PARAMS = '361821120'
QWEN_PARAMS = '494032768'
SEEDS = ('24017', '24043', '24089')
WORKER_NAMES = ('fit_smol', 'fit_qwen', 'test_smol', 'test_qwen', 'shared_replay',
                'full_grid', 'parity_cuts', 'serve_grid', 'read_lm', 'hybrid_grid',
                'live_check')
KINDS = ('plain', 'contrast', 'negation', 'hypothetical', 'attribution',
         'counterfactual', 'retraction', 'update')

# Published headline values, recomputed from the shipped CSVs.
SMOL_OOD_AUC_MEAN = 0.9699975169806484
QWEN_OOD_AUC_MEAN = 0.942716343073177
COND_FPR = 0.12305516265912306          # 87 / 707
CONTRAST_RECALL = 0.84375               # 486 / 576
SMOL_RETRACT_F1 = 0.7580299785867237    # 354 / 467
QWEN_RETRACT_F1 = 0.81640625            # 418 / 512
GATE_ALLOC_MIB = 824.728515625
GATE_TOK_S_256K = 12293.469014769145
GATE_MEM_PCT = 0.6078605512499946
E2E_256K_ACC = 0.20833333333333334      # 15 / 72
TOL = 1e-12

CSV_PINNED = {
    'SPLITS.csv': (('part', 'axis', 'ood_axis', 'n', 'm', 'common', 'dev', 'held'), 14),
    'TOKEN_AUDIT.csv': (('model', 'seed', 'split', 'n', 'longest', 'tokens', 'sha'), 24),
    'FREEZE.csv': (('after', 'before', 'end', 'model', 'parameters', 'start', 'trainable', 'worker'), 11),
    'VALIDATION.csv': (('model', 'seed', 'variant', 'layer', 'objective', 'a', 'd', 'n', 'auc', 'auprc', 'plain', 'contrast', 'update', 'non', 'false_writes', 'fpr', 'non_delete', 'retract', 'true_delete', 'recall', 'precision', 'f1', 'del_plain', 'del_update', 'accuracy'), 672),
    'LAYERS.csv': (('model', 'seed', 'split', 'head', 'layer', 'selected', 'val_auc', 'val_fpr', 'val_f1', 'a', 'd', 'n', 'auc', 'auprc', 'plain', 'contrast', 'update', 'non', 'false_writes', 'fpr', 'non_delete', 'retract', 'true_delete', 'recall', 'precision', 'f1', 'del_plain', 'del_update', 'accuracy'), 1344),
    'METRICS.csv': (('model', 'seed', 'split', 'method', 'n', 'auc', 'auprc', 'plain', 'contrast', 'update', 'non', 'false_writes', 'fpr', 'non_delete', 'retract', 'true_delete', 'recall', 'precision', 'f1', 'del_plain', 'del_update', 'accuracy', 'emitted', 'emitted_fp', 'conditional'), 90),
    'MATCHED.csv': (('model', 'bank', 'method', 'octets', 'exact', 'plain_non', 'contrast_non', 'delete_update', 'correct'), 30),
    'CATEGORIES.csv': (('model', 'split', 'kind', 'n', 'correct', 'write', 'veto', 'delete'), 32),
    'CUES.csv': (('model', 'split', 'kind', 'frame', 'cue', 'n', 'correct', 'write', 'veto', 'delete', 'example', 'predicted', 'seed'), 108),
    'BY_CUE.csv': (('model', 'seed', 'split', 'frame', 'kind', 'cue', 'n', 'asserted', 'veto', 'deleted', 'errors', 'native', 'exact_pointer', 'counterexample', 'action'), 780),
    'SHARED.csv': (('seed', 'length', 'condition', 'task', 'method', 'accuracy', 'n', 'hits', 'lookup', 'old', 'gain', 'loss'), 1152),
    'DECOYS.csv': (('seed', 'length', 'cue', 'n', 'admit', 'commit', 'veto', 'retract', 'delete'), 28),
    'E2E.csv': (('seed', 'length', 'condition', 'task', 'method', 'accuracy', 'n', 'hits', 'live', 'edited', 'watched', 'missing', 'altered', 'deletes', 'writes', 'poisoned', 'query'), 1680),
    'FIRST_MISS.csv': (('seed', 'tokens', 'trial', 'hop', 'reason', 'clause', 'source', 'relation', 'target', 'predicted', 'gate'), 216),
    'EXTRACTOR.csv': (('seed', 'prose', 'prose_writes', 'prose_queries', 'facts', 'fact_exact', 'fact_emitted', 'fact_admitted', 'queries', 'query_exact'), 3),
    'EDITS.csv': (('method', 'condition', 'cue', 'n', 'live', 'edited', 'ops', 'watched', 'missing', 'altered'), 18),
    'LM_READS.csv': (('mode', 'subset', 'tokens', 'condition', 'n', 'hits', 'graph_hits'), 28),
    'OOM.csv': (('attempt', 'phase', 'tokens', 'status', 'allocated_MiB', 'reserved_MiB', 'elapsed', 'error'), 25),
    'SERVING.csv': (('mode', 'tokens', 'clause_count', 'padded', 'runs', 'samples', 'seconds', 'tok_s', 'us_tok', 'watts', 'tok_J', 'J_prompt', 'allocated_MiB', 'reserved_MiB', 'board_MiB', 'kv_MiB'), 24),
    'OVERHEAD.csv': (('tokens', 'wall_pct', 'memory_pct', 'energy_pct', 'vs_roll_pct'), 6),
    'CUTS.csv': (('seed', 'trial', 'cut', 'events', 'original', 'altered', 'operand_diffs', 'action_diffs', 'suffix_changes'), 240),
    'PARITY.csv': (('seed', 'cuts', 'features', 'hidden_pointers', 'gate_maxerr', 'pointer_maxerr', 'total_diffs', 'prefix', 'gate', 'hidden_pointer', 'pointer', 'ledger', 'final', 'writes', 'noop', 'reads', 'deletes'), 3),
    'LIVE.csv': (('tokens', 'trial', 'seed', 'condition', 'clauses', 'raw_diffs', 'operand_gate_diffs', 'inactive_gate', 'argument_diffs', 'slot_read_diffs', 'answer', 'pin'), 20),
    'PRESSURE.csv': (('policy', 'streams', 'steps', 'rejections', 'writes', 'deletes', 'reads', 'diffs'), 3),
    'STREAM_PARITY.csv': (('seed', 'before', 'actions', 'after'), 3),
    'WORKERS.csv': (('worker', 'device', 'torch', 'start', 'end', 'guard', 'offline', 'available_KiB', 'peak', 'board_MiB', 'teardown', 'pre_MiB', 'post_MiB', 'exit_ns'), 11),
    'CHAIN.csv': (('hops', 'n', 'hits', 'pointer', 'authorization', 'complete'), 4),
}

HEX64 = re.compile(r'^[0-9a-f]{64}$')


def fail(msg):
    raise ValueError(msg)


def close(a, b):
    return abs(a - b) <= TOL


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(name):
    return sha256_bytes(Path(name).read_bytes())


def load_raw(name):
    with open(name, newline='', encoding='utf-8') as fh:
        data = list(csv.reader(fh))
    if not data:
        fail('empty table ' + name)
    return data[0], data[1:]


def validate_structure(name, header, raw_rows):
    if name not in CSV_PINNED:
        fail('unknown table ' + name)
    pinned_header, pinned_count = CSV_PINNED[name]
    if tuple(header) != pinned_header:
        fail('header mismatch in ' + name)
    if len(raw_rows) != pinned_count:
        fail('row count mismatch in ' + name)
    rows = []
    for r in raw_rows:
        if len(r) != len(pinned_header):
            fail('field count mismatch in ' + name)
        rows.append(dict(zip(pinned_header, r)))
    return rows


def load_table(name):
    header, raw_rows = load_raw(name)
    return validate_structure(name, header, raw_rows)


def load_json(name):
    return json.loads(Path(name).read_text(encoding='utf-8'))


def select(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return out


# ---------------------------------------------------------------- manifest

def check_manifest(lines, present):
    if not lines:
        fail('empty manifest')
    names = []
    for line in lines:
        if len(line) < 67 or line[64] != ' ' or line[65] not in ' *':
            fail('bad manifest line format')
        digest, name = line[:64], line[66:]
        if not HEX64.match(digest):
            fail('bad manifest digest')
        if not name or '/' in name or name in ('.', '..'):
            fail('bad manifest path')
        names.append(name)
    if len(set(names)) != len(names):
        fail('duplicate manifest entry')
    if names != sorted(names):
        fail('manifest not sorted')
    if set(names) != set(present):
        fail('manifest does not cover exactly the shipped files')
    for line in lines:
        digest, name = line[:64], line[66:]
        if sha256_file(name) != digest:
            fail('manifest digest mismatch for ' + name)


# --------------------------------------------------------------- provenance

def check_provenance(obj, present, lock):
    if not isinstance(obj, dict):
        fail('provenance not an object')
    if obj.get('weights') != 0:
        fail('weights must be zero')
    omitted = obj.get('omitted')
    if not isinstance(omitted, list) or not omitted:
        fail('omitted list missing')
    seen = set()
    for entry in omitted:
        if not isinstance(entry, dict):
            fail('bad provenance entry')
        path = entry.get('path')
        if not isinstance(path, str) or not path or path.startswith('/') or '..' in path.split('/'):
            fail('bad provenance path')
        if path in seen:
            fail('duplicate provenance path')
        seen.add(path)
        if path in present:
            fail('omitted file is present: ' + path)
        if not HEX64.match(str(entry.get('sha256', ''))):
            fail('bad provenance digest')
        if not isinstance(entry.get('bytes'), int) or entry['bytes'] <= 0:
            fail('bad provenance byte count')
        if not isinstance(entry.get('lines'), int) or entry['lines'] < 0:
            fail('bad provenance line count')
        rows = entry.get('rows')
        if rows is not None and (not isinstance(rows, int) or rows < 0):
            fail('bad provenance row count')
    artifacts = lock.get('artifacts', {})
    for path, digest in artifacts.items():
        match = [e for e in omitted if e['path'] == path]
        if not match or match[0]['sha256'] != digest:
            fail('locked artifact not recorded in provenance: ' + path)


# -------------------------------------------------------------------- seals

def check_seals(prereg, lock, opened, prereg_bytes, lock_bytes):
    if sha256_bytes(prereg_bytes) != lock.get('preregistration'):
        fail('preregistration seal mismatch')
    if sha256_bytes(lock_bytes) != opened.get('lock'):
        fail('lock seal mismatch')
    if not (prereg['registered_ns'] < lock['locked_ns'] < opened['opened_ns']):
        fail('seal chronology violated')
    if prereg.get('study') != 'pretrained-graph-epigate-256k':
        fail('study label mismatch')
    if prereg.get('seeds') != [24017, 24043, 24089]:
        fail('seed list mismatch')
    if sorted(lock.get('models', [])) != ['qwen', 'smol']:
        fail('locked model list mismatch')


# ------------------------------------------------------------------- tables

def check_splits(rows, prereg):
    for r in rows:
        if int(r['common']) != 0:
            fail('split overlap on ' + r['part'] + '/' + r['axis'])
        if int(r['n']) <= 0 or int(r['m']) <= 0:
            fail('bad split size')
        if not HEX64.match(r['dev']) or not HEX64.match(r['held']):
            fail('bad split digest')
    got = {(r['part'], r['axis'], r['ood_axis'], int(r['n']), int(r['m']),
            int(r['common']), r['dev'], r['held']) for r in rows}
    want = {(s['part'], s['axis'], s['ood_axis'], s['n'], s['m'], s['common'],
             s['dev'], s['held']) for s in prereg['separation']}
    if got != want:
        fail('splits do not match the preregistered separation')


def check_freeze(rows, workers):
    wmap = {w['worker']: w for w in workers}
    if {r['worker'] for r in rows} != set(WORKER_NAMES):
        fail('freeze worker set mismatch')
    for r in rows:
        if r['before'] != r['after']:
            fail('frozen weights changed in ' + r['worker'])
        if r['trainable'] != '0':
            fail('trainable parameter in ' + r['worker'])
        if r['model'] == 'smol':
            if r['after'] != SMOL_DIGEST or r['parameters'] != SMOL_PARAMS:
                fail('smol freeze digest mismatch')
        elif r['model'] == 'qwen':
            if r['after'] != QWEN_DIGEST or r['parameters'] != QWEN_PARAMS:
                fail('qwen freeze digest mismatch')
        else:
            fail('unknown model in freeze table')
        w = wmap[r['worker']]
        if not (int(w['start']) <= int(r['start']) <= int(r['end']) <= int(w['end'])):
            fail('freeze window outside worker window')


def check_token_audit(rows):
    if {r['model'] for r in rows} != {'smol', 'qwen'}:
        fail('token audit model set')
    if {r['seed'] for r in rows} != set(SEEDS):
        fail('token audit seed set')
    expect_n = {'train': 1824, 'validation': 720, 'id': 456, 'ood': 2448}
    by_key = {}
    for r in rows:
        if int(r['n']) != expect_n.get(r['split'], -1):
            fail('token audit split size')
        if not HEX64.match(r['sha']):
            fail('token audit digest')
        by_key.setdefault((r['seed'], r['split']), {})[r['model']] = r['sha']
    if len(by_key) != 12:
        fail('token audit group count')
    for key, pair in by_key.items():
        if set(pair) != {'smol', 'qwen'} or pair['smol'] != pair['qwen']:
            fail('token audit text digest mismatch at ' + str(key))


def check_metrics(rows):
    if {r['model'] for r in rows} != {'smol', 'qwen'}:
        fail('metrics model set')
    if {r['split'] for r in rows} != {'id', 'ood', 'matched'}:
        fail('metrics split set')
    if {r['method'] for r in rows} != {'gate', 'chars', 'tokens', 'unigram', 'keywords'}:
        fail('metrics method set')
    for model, want in (('smol', SMOL_OOD_AUC_MEAN), ('qwen', QWEN_OOD_AUC_MEAN)):
        sel = sorted(select(rows, model=model, split='ood', method='gate'),
                     key=lambda r: r['seed'])
        if [r['seed'] for r in sel] != list(SEEDS):
            fail('metrics ood seed coverage for ' + model)
        if any(r['n'] != '912' for r in sel):
            fail('metrics ood n for ' + model)
        mean = sum(float(r['auc']) for r in sel) / len(sel)
        if not close(mean, want):
            fail('OOD AUROC mismatch for ' + model)
    sel = sorted(select(rows, model='smol', split='ood', method='gate'),
                 key=lambda r: r['seed'])
    fp = sum(int(r['emitted_fp']) for r in sel)
    em = sum(int(r['emitted']) for r in sel)
    if (fp, em) != (87, 707):
        fail('conditional FPR counts changed')
    if not close(fp / em, COND_FPR):
        fail('conditional OOD FPR mismatch')


def check_categories(rows, metrics):
    for model in ('smol', 'qwen'):
        for split in ('ood', 'matched'):
            sel = select(rows, model=model, split=split)
            if {r['kind'] for r in sel} != set(KINDS) or len(sel) != 8:
                fail('category coverage for ' + model + '/' + split)
            total = sum(int(r['n']) for r in sel)
            mtotal = sum(int(r['n']) for r in select(metrics, model=model,
                         split=split, method='gate'))
            if total != mtotal:
                fail('category totals disagree with metrics for ' + model + '/' + split)
    ood = {r['kind']: r for r in select(rows, model='smol', split='ood')}
    contrast = ood['contrast']
    if (int(contrast['correct']), int(contrast['n'])) != (486, 576):
        fail('positive contrast counts changed')
    if not close(int(contrast['correct']) / int(contrast['n']), CONTRAST_RECALL):
        fail('positive contrast recall mismatch')
    for model, want in (('smol', SMOL_RETRACT_F1), ('qwen', QWEN_RETRACT_F1)):
        sel = {r['kind']: r for r in select(rows, model=model, split='ood')}
        retract = sel['retraction']
        tp = int(retract['delete'])
        fn = int(retract['veto']) + int(retract['write'])
        fp = sum(int(r['delete']) for k, r in sel.items() if k != 'retraction')
        if tp <= 0 or fn < 0 or fp < 0:
            fail('retraction counts invalid for ' + model)
        f1 = 2 * tp / (2 * tp + fp + fn)
        if not close(f1, want):
            fail('retraction F1 mismatch for ' + model)


def check_matched(rows):
    for model, want in (('smol', 202), ('qwen', 357)):
        both = select(rows, model=model, bank='both', method='gate')
        if len(both) != 1:
            fail('matched bank row missing for ' + model)
        row = both[0]
        if int(row['octets']) != 576 or int(row['exact']) != want:
            fail('exact octet count changed for ' + model)
        parts = select(rows, model=model, method='gate')
        if len(parts) != 3:
            fail('matched bank parts missing for ' + model)
        if sum(int(r['exact']) for r in parts if r['bank'] != 'both') != want:
            fail('matched bank parts do not sum for ' + model)
    for r in rows:
        if r['method'] != 'gate' and int(r['exact']) != 0:
            fail('surface control solved octets')


def _pooled_identities(rows):
    groups = {}
    for r in rows:
        key = (r['length'], r['condition'], r['task'], r['method'])
        groups.setdefault(key, {})[r['seed']] = r
    for key, g in groups.items():
        if set(g) != {'0'} | set(SEEDS):
            fail('pooled row coverage at ' + str(key))
        pooled = g['0']
        if int(pooled['n']) != sum(int(g[s]['n']) for s in SEEDS):
            fail('pooled n mismatch at ' + str(key))
        if int(pooled['hits']) != sum(int(g[s]['hits']) for s in SEEDS):
            fail('pooled hits mismatch at ' + str(key))
    for r in rows:
        if not close(float(r['accuracy']), int(r['hits']) / int(r['n'])):
            fail('accuracy column mismatch')
    return groups


def check_shared(rows):
    if {r['method'] for r in rows} != {'FIFO', 'SPAN', 'STUDY44', 'GATE'}:
        fail('shared method set')
    groups = _pooled_identities(rows)

    def pooled(length, condition, task, method):
        return groups[(length, condition, task, method)]['0']

    cases = [
        ('262144', 'poison', 'all', 'STUDY44', 576, 161),
        ('262144', 'poison', 'all', 'GATE', 576, 533),
        ('262144', 'clean', 'all', 'STUDY44', 576, 541),
        ('262144', 'clean', 'all', 'GATE', 576, 535),
        ('262144', 'poison', 'multi', 'STUDY44', 336, 94),
        ('262144', 'poison', 'multi', 'GATE', 336, 302),
    ]
    for length, condition, task, method, n, hits in cases:
        row = pooled(length, condition, task, method)
        if (int(row['n']), int(row['hits'])) != (n, hits):
            fail('shared headline cell changed: ' + method + ' ' + condition + ' ' + task)
    gate = pooled('262144', 'poison', 'all', 'GATE')
    if (int(gate['gain']), int(gate['loss'])) != (374, 2):
        fail('shared gain/loss changed')
    for key, g in groups.items():
        length, condition, task, method = key
        if method == 'GATE':
            hist = groups[(length, condition, task, 'STUDY44')]['0']
            if g['0']['old'] != hist['hits']:
                fail('old-gate column disagrees with historical hits')
    total = sum(int(r['n']) for r in rows
                if r['seed'] == '0' and r['task'] == 'all' and r['method'] == 'GATE')
    if total != 9216:
        fail('shared prompt total changed')


def check_decoys(rows):
    if {r['cue'] for r in rows} - {'assume', 'false', 'wrote'}:
        fail('decoy cue set')
    sums = {c: sum(int(r[c]) for r in rows)
            for c in ('n', 'admit', 'commit', 'veto', 'retract', 'delete')}
    if sums['n'] != 4520 or sums['veto'] != 4520:
        fail('decoy totals changed')
    if sums['commit'] != 0 or sums['admit'] != 0 or sums['retract'] != 0 or sums['delete'] != 0:
        fail('a decoy was committed')


def check_e2e(rows, lm_reads):
    if {r['method'] for r in rows} != {'FIFO', 'GATE', 'SPAN'}:
        fail('e2e method set')
    groups = _pooled_identities(rows)
    row = groups[('262144', 'clean', 'all', 'GATE')]['0']
    if (int(row['n']), int(row['hits'])) != (72, 15):
        fail('learned-pointer 256K cell changed')
    if not close(float(row['accuracy']), E2E_256K_ACC):
        fail('learned-pointer 256K accuracy mismatch')
    total = sum(int(r['n']) for r in rows
                if r['seed'] == '0' and r['task'] == 'all' and r['method'] == 'GATE')
    if total != 1440:
        fail('stream total changed')
    for r in lm_reads:
        if r['mode'] == 'WINDOW' and r['subset'] == 'all':
            match = groups.get((r['tokens'], r['condition'], 'all', 'GATE'))
            if not match or match['0']['hits'] != r['graph_hits']:
                fail('graph readout disagrees with e2e hits')


def check_first_miss(rows, chain):
    reasons = {}
    for r in rows:
        reasons[r['reason']] = reasons.get(r['reason'], 0) + 1
    if reasons != {'pointer': 215, 'authorization': 1}:
        fail('first-miss reason counts changed')
    if sum(int(r['pointer']) for r in chain) != 215:
        fail('chain pointer misses changed')
    if sum(int(r['authorization']) for r in chain) != 1:
        fail('chain authorization misses changed')
    n = sum(int(r['n']) for r in chain)
    hits = sum(int(r['hits']) for r in chain)
    if (n, hits) != (288, 72):
        fail('chain totals changed')
    if sum(int(r['complete']) for r in chain) != hits:
        fail('chain complete column changed')
    if len(rows) != n - hits:
        fail('first-miss rows do not match failed queries')


def check_extractor(rows):
    sums = {c: sum(int(r[c]) for r in rows) for c in
            ('prose', 'prose_writes', 'prose_queries', 'facts', 'fact_exact',
             'fact_emitted', 'fact_admitted', 'queries', 'query_exact')}
    want = {'prose': 18012, 'prose_writes': 0, 'prose_queries': 0, 'facts': 4608,
            'fact_exact': 2642, 'fact_emitted': 2643, 'fact_admitted': 2618,
            'queries': 288, 'query_exact': 288}
    if sums != want:
        fail('extractor totals changed')


def check_edits(rows):
    if {r['method'] for r in rows} != {'FIFO', 'GATE', 'SPAN'}:
        fail('edit method set')
    gate = select(rows, method='GATE')
    retract = select(gate, condition='retract')
    update = select(gate, condition='update')
    if sum(int(r['edited']) for r in retract) != 64:
        fail('retract edits changed')
    if sum(int(r['live']) for r in retract) != 161:
        fail('retract live denominators changed')
    if sum(int(r['edited']) for r in update) != 143:
        fail('update edits changed')
    if sum(int(r['live']) for r in update) != 161:
        fail('update live denominators changed')
    if sum(int(r['watched']) for r in gate) != 4914:
        fail('watched edge total changed')
    if sum(int(r['missing']) for r in rows) != 0 or sum(int(r['altered']) for r in rows) != 0:
        fail('an unrelated edge was lost')


def check_lm_reads(rows):
    window = [r for r in rows if r['mode'] == 'WINDOW' and r['subset'] == 'all']
    if sum(int(r['n']) for r in window) != 1152:
        fail('window readout total changed')
    if sum(int(r['hits']) for r in window) != 0:
        fail('attention-only baseline recovered an answer')
    if sum(int(r['hits']) for r in rows if r['mode'] == 'FULL') != 0:
        fail('full-KV readout recovered an answer')


def check_oom(rows):
    if {r['status'] for r in rows} - {'ok', 'OOM'}:
        fail('oom status set')
    oks = [int(r['tokens']) for r in rows if r['status'] == 'ok']
    ooms = [int(r['tokens']) for r in rows if r['status'] == 'OOM']
    top = max(oks)
    if top != 112236:
        fail('full-KV success boundary changed')
    above = [t for t in ooms if t > top]
    if not above or min(above) != 112237:
        fail('full-KV failure boundary changed')
    recheck = select(rows, phase='recheck')
    if sorted((r['tokens'], r['status']) for r in recheck) != [('112236', 'ok'), ('112237', 'OOM')]:
        fail('boundary recheck missing')
    for r in rows:
        if r['status'] == 'OOM' and 'out of memory' not in r['error']:
            fail('OOM row without error record')
    grid = sorted(int(r['tokens']) for r in select(rows, phase='grid'))
    if grid != [2048, 4096, 8192, 16384, 32768, 65536, 131072]:
        fail('grid doubling sequence changed')


def check_serving(rows):
    if {r['mode'] for r in rows} != {'FULL', 'LOCAL', 'ROLL', 'GATE'}:
        fail('serving mode set')
    gate = sorted(select(rows, mode='GATE'), key=lambda r: int(r['tokens']))
    if [int(r['tokens']) for r in gate] != [4096, 16384, 32768, 65536, 131072, 262144]:
        fail('gate serving lengths changed')
    flat = [float(r['allocated_MiB']) for r in gate if int(r['tokens']) >= 16384]
    if any(not close(a, GATE_ALLOC_MIB) for a in flat):
        fail('gate allocation is not flat through 256K')
    top = gate[-1]
    if not close(float(top['tok_s']), GATE_TOK_S_256K):
        fail('gate 256K throughput changed')
    full_max = max(int(r['tokens']) for r in select(rows, mode='FULL'))
    if full_max != 65536:
        fail('full-KV serving grid changed')


def check_overhead(rows):
    if [int(r['tokens']) for r in rows] != [4096, 16384, 32768, 65536, 131072, 262144]:
        fail('overhead lengths changed')
    if max(float(r['wall_pct']) for r in rows) >= 5.0:
        fail('gate overhead exceeds 5 percent against local')
    if min(float(r['vs_roll_pct']) for r in rows) <= 5.0:
        fail('gate versus rolling comparison changed')
    for r in rows:
        if int(r['tokens']) > 4096 and not close(float(r['memory_pct']), GATE_MEM_PCT):
            fail('gate memory overhead changed')


def check_cuts(rows):
    if sum(int(r['events']) for r in rows) != 942:
        fail('prefix event total changed')
    if sum(int(r['operand_diffs']) for r in rows) != 0:
        fail('counterfactual prefix operand diff')
    if sum(int(r['action_diffs']) for r in rows) != 0:
        fail('counterfactual prefix action diff')
    for r in rows:
        if int(r['suffix_changes']) < 1:
            fail('changed suffix produced no event')
        if not HEX64.match(r['original']) or not HEX64.match(r['altered']):
            fail('cut digest format')
        if r['original'] == r['altered']:
            fail('cut produced no change')


def check_parity(rows, cut_count):
    if {r['seed'] for r in rows} != set(SEEDS):
        fail('parity seed set')
    if sum(int(r['cuts']) for r in rows) != cut_count:
        fail('parity cuts disagree with cut table')
    for r in rows:
        for col in ('total_diffs', 'prefix', 'gate', 'hidden_pointer', 'pointer',
                    'ledger', 'final'):
            if r[col] != '0':
                fail('parity discrete diff in ' + col)
        steps = sum(int(r[c]) for c in ('writes', 'noop', 'reads', 'deletes'))
        if steps != 1280:
            fail('parity ledger step count changed')
        if int(r['features']) != 640:
            fail('parity feature count changed')
        if float(r['gate_maxerr']) >= 0.000032:
            fail('gate logit discrepancy bound exceeded')
        if float(r['pointer_maxerr']) >= 0.000006:
            fail('pointer logit discrepancy bound exceeded')
    if sum(int(r['deletes']) for r in rows) != 48:
        fail('parity delete total changed')


def check_live(rows):
    if {r['condition'] for r in rows} != {'clean', 'poison', 'diverse', 'retract', 'update'}:
        fail('live condition set')
    if {int(r['tokens']) for r in rows} != {16384, 65536, 131072, 262144}:
        fail('live length set')
    if sum(int(r['raw_diffs']) for r in rows) != 494:
        fail('live raw diff total changed')
    if sum(int(r['operand_gate_diffs']) for r in rows) != 321:
        fail('live operand/gate diff total changed')
    for r in rows:
        if r['operand_gate_diffs'] != r['inactive_gate']:
            fail('a live diff touched an active gate decision')
    if sum(int(r['argument_diffs']) for r in rows) != 0:
        fail('live argument diff')
    if sum(int(r['slot_read_diffs']) for r in rows) != 0:
        fail('live slot/read diff')


def check_pressure(rows):
    if {r['policy'] for r in rows} != {'FIFO', 'SPAN', 'GATE'}:
        fail('pressure policy set')
    for r in rows:
        if r['diffs'] != '0':
            fail('pressure suite diff')
        if r['steps'] != '16384' or r['streams'] != '32':
            fail('pressure suite shape changed')


def check_stream_parity(rows, parity):
    if {r['seed'] for r in rows} != {r['seed'] for r in parity}:
        fail('stream parity seed set')
    for r in rows:
        if r['before'] != '0' or r['actions'] != '0' or r['after'] != '0':
            fail('stream parity diff')


def check_workers(rows, interrupted):
    if {r['worker'] for r in rows} != set(WORKER_NAMES) or len(rows) != 11:
        fail('worker set changed')
    for r in rows:
        if r['guard'] != '1' or r['offline'] != '1':
            fail('worker guard flags changed')
        if r['teardown'] != '0':
            fail('worker leaked allocation at teardown')
        if float(r['post_MiB']) > 5 or float(r['pre_MiB']) > 5:
            fail('worker fresh reading above 5 MiB')
        if 'RTX 3080' not in r['device']:
            fail('worker device changed')
    if interrupted.get('guard') != '1' or interrupted.get('offline') != '1':
        fail('interrupted attempt guard flags changed')
    if interrupted.get('cleanup_bytes') != 724004352:
        fail('interrupted cleanup bytes changed')
    if interrupted.get('completed') is not False:
        fail('interrupted attempt marked complete')
    if interrupted.get('exit_status') != 143:
        fail('interrupted exit status changed')
    if not isinstance(interrupted.get('observed_mib_fresh'), int) or interrupted['observed_mib_fresh'] > 5:
        fail('interrupted fresh reading above 5 MiB')
    start, end = interrupted['start'], interrupted['end']
    wmap = {r['worker']: r for r in rows}
    if not (int(wmap['hybrid_grid']['end']) < start < end < int(wmap['live_check']['start'])):
        fail('interrupted attempt ordering changed')
    for r in rows:
        if int(r['start']) <= start < int(r['end']):
            fail('interrupted attempt overlaps a completed worker')


# ------------------------------------------------------------- receipts

def check_r4(obj):
    scripts = obj.get('scripts', {})
    if set(scripts) != {'verify_study.py', 'mutate_study.py'}:
        fail('r4 script set')
    modes = {('-I', '-B'), ('-I', '-O', '-B'), ('-I', '-B', '-W', 'error')}
    mutate_re = re.compile(r'^mutations \| [0-9]+ killed \| 0 survivors \| 100%\n$')
    for name, entries in scripts.items():
        if len(entries) != 3:
            fail('r4 mode count for ' + name)
        if {tuple(e['flags']) for e in entries} != modes:
            fail('r4 flag sets for ' + name)
        for e in entries:
            if e['exit'] != 0 or e['stderr_bytes'] != 0:
                fail('r4 exit or stderr for ' + name)
            if sha256_bytes(e['stdout'].encode('utf-8')) != e['stdout_sha256']:
                fail('r4 stdout digest does not match text for ' + name)
        digests = {e['stdout_sha256'] for e in entries}
        if len(digests) != 1:
            fail('r4 stdout differs across modes for ' + name)
        if not HEX64.match(digests.pop()):
            fail('r4 stdout digest format')
        for e in entries:
            if name == 'verify_study.py':
                if e['stdout'] != VERIFY_STDOUT + '\n':
                    fail('r4 stdout text mismatch for ' + name)
            elif not mutate_re.match(e['stdout']):
                fail('r4 stdout text mismatch for ' + name)
    if obj.get('cuda_visible_devices') != '':
        fail('r4 cuda visibility record')


def check_mutations(obj):
    killed = obj.get('killed')
    if not isinstance(killed, list) or not killed:
        fail('mutation inventory missing')
    if obj.get('survivors') != []:
        fail('mutation survivors present')
    if obj.get('count') != len(killed):
        fail('mutation count mismatch')
    if len(set(killed)) != len(killed):
        fail('duplicate mutation names')
    if len(killed) < 200:
        fail('fewer than 200 mutations')


# ------------------------------------------------------------------ hygiene

def _join(*parts):
    return ''.join(parts)


def banned_patterns():
    dot = chr(46)
    return [
        _join('/ho', 'me/'),
        _join('/Users', '/'),
        _join('AST', 'RA'),
        _join('ast', 'ra'),
        _join('LPI', '-'),
        _join('SOP', '-'),
        _join('EXP', '-Q'),
        _join('CS', '-'),
        _join('AUDIT', '-'),
        _join('KG', '-'),
        _join('Track', ' S'),
        _join('Cod', 'ex'),
        _join('Cla', 'ude'),
        _join('Cop', 'ilot'),
        _join('Cur', 'sor'),
        _join('Chat', 'GPT'),
        _join('Open', 'AI'),
        _join('Anthro', 'pic'),
        _join('Gem', 'ini'),
        _join('Mist', 'ral'),
        _join('Vi', 'be'),
        _join('Alethe', 'ia'),
        _join('Om', 'archy'),
        '\u2014',
        ' ' + '\u2013' + ' ',
        dot + dot + '/',
    ]


MENTION_RE = re.compile(r'(?<![\w.\\/@])@[A-Za-z][A-Za-z0-9-]*')


def general_patterns():
    sibling = chr(46) + chr(46) + chr(47)
    return [p for p in banned_patterns() if p != sibling]


def scan_hygiene(text, name, patterns):
    problems = []
    for pattern in patterns:
        if pattern in text:
            problems.append((name, 'pattern'))
    if name.endswith('.md'):
        for ch in text:
            if ord(ch) > 127:
                problems.append((name, 'non-ascii'))
                break
        if MENTION_RE.search(text):
            problems.append((name, 'mention'))
    if name in ('verify_study.py', 'mutate_study.py'):
        sibling = chr(46) + chr(46) + chr(47)
        if sibling in text:
            problems.append((name, 'sibling-path'))
    return problems


def check_hygiene():
    patterns = general_patterns()
    problems = []
    for path in sorted(ROOT.iterdir()):
        if not path.is_file():
            continue
        text = path.read_bytes().decode('utf-8')
        problems.extend(scan_hygiene(text, path.name, patterns))
    if problems:
        fail('hygiene violations: ' + repr(problems[:5]))


# --------------------------------------------------------------------- main

def main():
    present = sorted(p.name for p in ROOT.iterdir()
                     if p.is_file() and p.name != 'SHA256SUMS')
    manifest_lines = Path('SHA256SUMS').read_text(encoding='utf-8').splitlines()
    check_manifest(manifest_lines, present)

    prereg_bytes = Path('PREREGISTRATION.json').read_bytes()
    lock_bytes = Path('LOCK.json').read_bytes()
    prereg = json.loads(prereg_bytes.decode('utf-8'))
    lock = json.loads(lock_bytes.decode('utf-8'))
    opened = load_json('TEST_OPEN.json')
    check_seals(prereg, lock, opened, prereg_bytes, lock_bytes)

    provenance = load_json('RAW_OMISSIONS_PROVENANCE.json')
    check_provenance(provenance, set(present), lock)

    tables = {name: load_table(name) for name in CSV_PINNED}
    interrupted = load_json('INTERRUPTED.json')

    check_splits(tables['SPLITS.csv'], prereg)
    check_freeze(tables['FREEZE.csv'], tables['WORKERS.csv'])
    check_token_audit(tables['TOKEN_AUDIT.csv'])
    check_metrics(tables['METRICS.csv'])
    check_categories(tables['CATEGORIES.csv'], tables['METRICS.csv'])
    check_matched(tables['MATCHED.csv'])
    check_shared(tables['SHARED.csv'])
    check_decoys(tables['DECOYS.csv'])
    check_e2e(tables['E2E.csv'], tables['LM_READS.csv'])
    check_first_miss(tables['FIRST_MISS.csv'], tables['CHAIN.csv'])
    check_extractor(tables['EXTRACTOR.csv'])
    check_edits(tables['EDITS.csv'])
    check_lm_reads(tables['LM_READS.csv'])
    check_oom(tables['OOM.csv'])
    check_serving(tables['SERVING.csv'])
    check_overhead(tables['OVERHEAD.csv'])
    check_cuts(tables['CUTS.csv'])
    check_parity(tables['PARITY.csv'], len(tables['CUTS.csv']))
    check_live(tables['LIVE.csv'])
    check_pressure(tables['PRESSURE.csv'])
    check_stream_parity(tables['STREAM_PARITY.csv'], tables['PARITY.csv'])
    check_workers(tables['WORKERS.csv'], interrupted)
    check_r4(load_json('R4_PARITY.json'))
    check_mutations(load_json('MUTATIONS.json'))
    check_hygiene()
    print(VERIFY_STDOUT)


if __name__ == '__main__':
    main()
