#!/usr/bin/env python3
"""In-memory negative controls for the standalone study verifier.

Every attack perturbs parsed study data in memory and must be rejected by the
corresponding verifier check with ValueError. Semantic cases intentionally
bypass the file checksum layer. Zero survivors and at least 200 distinct
mutations are required. With --record the inventory is written to
MUTATIONS.json; otherwise the live run must match the recorded inventory.
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_study as V

DOT = chr(46)


def run():
    killed = []
    alive = []

    def attack(name, fn, *args):
        if name in killed or name in alive:
            V.fail('duplicate mutation ' + name)
        try:
            fn(*args)
        except ValueError:
            killed.append(name)
        else:
            alive.append(name)

    def mut(rows, pred, col, value):
        out = copy.deepcopy(rows)
        hits = [r for r in out if pred(r)]
        if not hits:
            V.fail('mutation target not found: ' + col)
        hits[0][col] = value
        return out

    def mut_all(rows, pred, col, value):
        out = copy.deepcopy(rows)
        hits = [r for r in out if pred(r)]
        if not hits:
            V.fail('mutation target not found: ' + col)
        for r in hits:
            r[col] = value
        return out

    tables = {name: V.load_table(name) for name in V.CSV_PINNED}
    raw = {name: V.load_raw(name) for name in V.CSV_PINNED}
    present = sorted(p.name for p in Path('.').iterdir()
                     if p.is_file() and p.name != 'SHA256SUMS')
    manifest_lines = Path('SHA256SUMS').read_text(encoding='utf-8').splitlines()
    prereg_bytes = Path('PREREGISTRATION.json').read_bytes()
    lock_bytes = Path('LOCK.json').read_bytes()
    prereg = json.loads(prereg_bytes.decode('utf-8'))
    lock = json.loads(lock_bytes.decode('utf-8'))
    opened = V.load_json('TEST_OPEN.json')
    provenance = V.load_json('RAW_OMISSIONS_PROVENANCE.json')
    interrupted = V.load_json('INTERRUPTED.json')

    # ---- manifest integrity
    attack('manifest/omit', V.check_manifest, manifest_lines[:-1], present)
    attack('manifest/extra', V.check_manifest, manifest_lines + [manifest_lines[0]], present)
    attack('manifest/order', V.check_manifest, manifest_lines[::-1], present)
    attack('manifest/forged', V.check_manifest,
           ['0' * 64 + manifest_lines[0][64:]] + manifest_lines[1:], present)
    attack('manifest/format', V.check_manifest,
           [manifest_lines[0][1:]] + manifest_lines[1:], present)
    attack('manifest/escape', V.check_manifest,
           [manifest_lines[0][:66] + DOT + DOT + '/LOCK.json'] + manifest_lines[1:], present)
    attack('manifest/replace', V.check_manifest,
           [manifest_lines[1]] + manifest_lines[1:], present)
    attack('manifest/ghost', V.check_manifest, manifest_lines, present + ['ghost.txt'])

    # ---- chronological seals
    attack('seal/prereg-forged', V.check_seals, prereg,
           dict(lock, preregistration='0' * 64), opened, prereg_bytes, lock_bytes)
    attack('seal/lock-forged', V.check_seals, prereg, lock,
           dict(opened, lock='f' * 64), prereg_bytes, lock_bytes)
    attack('seal/chrono-registered', V.check_seals,
           dict(prereg, registered_ns=opened['opened_ns']), lock, opened,
           prereg_bytes, lock_bytes)
    attack('seal/chrono-locked', V.check_seals, prereg,
           dict(lock, locked_ns=prereg['registered_ns']), opened,
           prereg_bytes, lock_bytes)
    attack('seal/chrono-opened', V.check_seals, prereg, lock,
           dict(opened, opened_ns=lock['locked_ns']), prereg_bytes, lock_bytes)
    attack('seal/study-label', V.check_seals, dict(prereg, study='other'),
           lock, opened, prereg_bytes, lock_bytes)
    attack('seal/seeds', V.check_seals, dict(prereg, seeds=[1, 2, 3]),
           lock, opened, prereg_bytes, lock_bytes)

    # ---- omission provenance
    attack('prov/weights', V.check_provenance, dict(provenance, weights=1),
           set(present), lock)
    bad = copy.deepcopy(provenance)
    for e in bad['omitted']:
        if e['path'] == 'raw/smol24017.pt':
            e['sha256'] = '0' * 64
    attack('prov/digest', V.check_provenance, bad, set(present), lock)
    bad = copy.deepcopy(provenance)
    bad['omitted'][0]['bytes'] = 0
    attack('prov/bytes', V.check_provenance, bad, set(present), lock)
    bad = copy.deepcopy(provenance)
    bad['omitted'][0]['rows'] = -1
    attack('prov/rows', V.check_provenance, bad, set(present), lock)
    bad = copy.deepcopy(provenance)
    bad['omitted'][0]['path'] = 'SHARED.csv'
    attack('prov/present-collision', V.check_provenance, bad, set(present), lock)
    bad = copy.deepcopy(provenance)
    bad['omitted'] = [e for e in bad['omitted'] if e['path'] != 'raw/smol24017.pt']
    attack('prov/missing-locked-artifact', V.check_provenance, bad, set(present), lock)
    bad = copy.deepcopy(provenance)
    bad['omitted'].append(copy.deepcopy(bad['omitted'][0]))
    attack('prov/duplicate-path', V.check_provenance, bad, set(present), lock)

    # ---- split quarantine
    splits = tables['SPLITS.csv']
    for i in range(len(splits)):
        bad = copy.deepcopy(splits)
        bad[i]['common'] = '1'
        attack('splits/common/%d' % i, V.check_splits, bad, prereg)
        bad = copy.deepcopy(splits)
        bad[i]['dev'] = '0' * 64
        attack('splits/digest/%d' % i, V.check_splits, bad, prereg)

    # ---- frozen weights
    fz = tables['FREEZE.csv']
    wk = tables['WORKERS.csv']
    for i in range(len(fz)):
        bad = copy.deepcopy(fz)
        bad[i]['before'] = '0' * 64
        attack('freeze/before/%d' % i, V.check_freeze, bad, wk)
        bad = copy.deepcopy(fz)
        bad[i]['trainable'] = '1'
        attack('freeze/trainable/%d' % i, V.check_freeze, bad, wk)
        bad = copy.deepcopy(fz)
        bad[i]['parameters'] = str(int(bad[i]['parameters']) + 1)
        attack('freeze/params/%d' % i, V.check_freeze, bad, wk)
    bad = copy.deepcopy(fz)
    smol_i = next(i for i, r in enumerate(bad) if r['model'] == 'smol')
    qwen_i = next(i for i, r in enumerate(bad) if r['model'] == 'qwen')
    bad[smol_i]['after'], bad[qwen_i]['after'] = bad[qwen_i]['after'], bad[smol_i]['after']
    attack('freeze/digest-swap', V.check_freeze, bad, wk)

    # ---- gate metrics
    met = tables['METRICS.csv']
    for model in ('smol', 'qwen'):
        idxs = [i for i, r in enumerate(met)
                if r['model'] == model and r['split'] == 'ood' and r['method'] == 'gate']
        for i in idxs:
            bad = copy.deepcopy(met)
            bad[i]['auc'] = repr(float(bad[i]['auc']) + 0.01)
            attack('metrics/auc/%s/%d' % (model, i), V.check_metrics, bad)
    idxs = [i for i, r in enumerate(met)
            if r['model'] == 'smol' and r['split'] == 'ood' and r['method'] == 'gate']
    for i in idxs:
        bad = copy.deepcopy(met)
        bad[i]['emitted_fp'] = str(int(bad[i]['emitted_fp']) + 1)
        attack('metrics/emitted-fp/%d' % i, V.check_metrics, bad)
        bad = copy.deepcopy(met)
        bad[i]['emitted'] = str(int(bad[i]['emitted']) + 1)
        attack('metrics/emitted/%d' % i, V.check_metrics, bad)
        bad = copy.deepcopy(met)
        bad[i]['n'] = str(int(bad[i]['n']) + 1)
        attack('metrics/n/%d' % i, V.check_metrics, bad)

    # ---- error anatomy
    cat = tables['CATEGORIES.csv']
    attack('categories/contrast-correct', V.check_categories,
           mut(cat, lambda r: r['model'] == 'smol' and r['split'] == 'ood'
               and r['kind'] == 'contrast', 'correct', '487'), met)
    attack('categories/retract-delete', V.check_categories,
           mut(cat, lambda r: r['model'] == 'smol' and r['split'] == 'ood'
               and r['kind'] == 'retraction', 'delete', '178'), met)
    attack('categories/retract-veto', V.check_categories,
           mut(cat, lambda r: r['model'] == 'smol' and r['split'] == 'ood'
               and r['kind'] == 'retraction', 'veto', '105'), met)
    attack('categories/qwen-retract-delete', V.check_categories,
           mut(cat, lambda r: r['model'] == 'qwen' and r['split'] == 'ood'
               and r['kind'] == 'retraction', 'delete', '210'), met)
    attack('categories/false-retract', V.check_categories,
           mut(cat, lambda r: r['model'] == 'smol' and r['split'] == 'ood'
               and r['kind'] == 'plain', 'delete', '3'), met)
    attack('categories/n-total', V.check_categories,
           mut(cat, lambda r: r['model'] == 'smol' and r['split'] == 'ood'
               and r['kind'] == 'plain', 'n', '505'), met)

    # ---- matched octets
    mat = tables['MATCHED.csv']
    attack('matched/smol-exact', V.check_matched,
           mut(mat, lambda r: r['model'] == 'smol' and r['bank'] == 'both'
               and r['method'] == 'gate', 'exact', '203'))
    attack('matched/qwen-exact', V.check_matched,
           mut(mat, lambda r: r['model'] == 'qwen' and r['bank'] == 'both'
               and r['method'] == 'gate', 'exact', '358'))
    attack('matched/octets', V.check_matched,
           mut(mat, lambda r: r['model'] == 'smol' and r['bank'] == 'both'
               and r['method'] == 'gate', 'octets', '577'))
    attack('matched/control-exact', V.check_matched,
           mut(mat, lambda r: r['method'] == 'chars' and r['bank'] == 'both',
               'exact', '1'))

    # ---- shared historical replay
    sh = tables['SHARED.csv']
    attack('shared/poison-hist-hits', V.check_shared,
           mut(sh, lambda r: r['seed'] == '0' and r['length'] == '262144'
               and r['condition'] == 'poison' and r['task'] == 'all'
               and r['method'] == 'STUDY44', 'hits', '162'))
    attack('shared/poison-gate-hits', V.check_shared,
           mut(sh, lambda r: r['seed'] == '0' and r['length'] == '262144'
               and r['condition'] == 'poison' and r['task'] == 'all'
               and r['method'] == 'GATE', 'hits', '534'))
    attack('shared/clean-gate-hits', V.check_shared,
           mut(sh, lambda r: r['seed'] == '0' and r['length'] == '262144'
               and r['condition'] == 'clean' and r['task'] == 'all'
               and r['method'] == 'GATE', 'hits', '536'))
    attack('shared/multi-gate-hits', V.check_shared,
           mut(sh, lambda r: r['seed'] == '0' and r['length'] == '262144'
               and r['condition'] == 'poison' and r['task'] == 'multi'
               and r['method'] == 'GATE', 'hits', '303'))
    attack('shared/gain', V.check_shared,
           mut(sh, lambda r: r['seed'] == '0' and r['length'] == '262144'
               and r['condition'] == 'poison' and r['task'] == 'all'
               and r['method'] == 'GATE', 'gain', '375'))
    attack('shared/pooled-n', V.check_shared,
           mut(sh, lambda r: r['seed'] == '0' and r['length'] == '262144'
               and r['condition'] == 'poison' and r['task'] == 'all'
               and r['method'] == 'GATE', 'n', '577'))
    attack('shared/seed-hits', V.check_shared,
           mut(sh, lambda r: r['seed'] == '24017' and r['length'] == '262144'
               and r['condition'] == 'poison' and r['task'] == 'all'
               and r['method'] == 'GATE', 'hits', '182'))
    attack('shared/method-rename', V.check_shared,
           mut(sh, lambda r: r['method'] == 'STUDY44', 'method', 'XXX'))
    attack('shared/old-column', V.check_shared,
           mut(sh, lambda r: r['seed'] == '0' and r['length'] == '262144'
               and r['condition'] == 'poison' and r['task'] == 'all'
               and r['method'] == 'GATE', 'old', '160'))

    # ---- decoy accounting
    dec = tables['DECOYS.csv']
    attack('decoys/commit', V.check_decoys, mut(dec, lambda r: True, 'commit', '1'))
    attack('decoys/n', V.check_decoys, mut(dec, lambda r: True, 'n', '33'))
    attack('decoys/veto', V.check_decoys, mut(dec, lambda r: True, 'veto', '33'))

    # ---- learned end-to-end streams
    e2e = tables['E2E.csv']
    lm = tables['LM_READS.csv']
    attack('e2e/hits-256k', V.check_e2e,
           mut(e2e, lambda r: r['seed'] == '0' and r['length'] == '262144'
               and r['condition'] == 'clean' and r['task'] == 'all'
               and r['method'] == 'GATE', 'hits', '16'), lm)
    attack('e2e/n-256k', V.check_e2e,
           mut(e2e, lambda r: r['seed'] == '0' and r['length'] == '262144'
               and r['condition'] == 'clean' and r['task'] == 'all'
               and r['method'] == 'GATE', 'n', '73'), lm)
    attack('e2e/seed-hits', V.check_e2e,
           mut(e2e, lambda r: r['seed'] == '24017' and r['length'] == '262144'
               and r['condition'] == 'clean' and r['task'] == 'all'
               and r['method'] == 'GATE', 'hits', '6'), lm)
    attack('e2e/graph-readout', V.check_e2e, e2e,
           mut(lm, lambda r: r['mode'] == 'WINDOW' and r['subset'] == 'all'
               and r['tokens'] == '262144' and r['condition'] == 'clean',
               'graph_hits', '16'))

    # ---- first misses and chain
    fm = tables['FIRST_MISS.csv']
    ch = tables['CHAIN.csv']
    attack('firstmiss/reason-flip', V.check_first_miss,
           mut(fm, lambda r: r['reason'] == 'pointer', 'reason', 'authorization'), ch)
    attack('firstmiss/delete-row', V.check_first_miss, fm[:-1], ch)
    attack('chain/pointer', V.check_first_miss, fm,
           mut(ch, lambda r: r['hops'] == '1', 'pointer', '35'))
    attack('chain/hits', V.check_first_miss, fm,
           mut(ch, lambda r: r['hops'] == '1', 'hits', '39'))
    attack('chain/complete', V.check_first_miss, fm,
           mut(ch, lambda r: r['hops'] == '1', 'complete', '39'))

    # ---- extractor, edits, readouts
    ex = tables['EXTRACTOR.csv']
    attack('extractor/fact-exact', V.check_extractor,
           mut(ex, lambda r: True, 'fact_exact', '808'))
    attack('extractor/facts', V.check_extractor,
           mut(ex, lambda r: True, 'facts', '1537'))
    attack('extractor/prose-writes', V.check_extractor,
           mut(ex, lambda r: True, 'prose_writes', '1'))
    ed = tables['EDITS.csv']
    attack('edits/retract-edited', V.check_edits,
           mut(ed, lambda r: r['method'] == 'GATE' and r['condition'] == 'retract',
               'edited', '19'))
    attack('edits/update-edited', V.check_edits,
           mut(ed, lambda r: r['method'] == 'GATE' and r['condition'] == 'update',
               'edited', '76'))
    attack('edits/watched', V.check_edits,
           mut(ed, lambda r: r['method'] == 'GATE', 'watched', '633'))
    attack('edits/missing', V.check_edits, mut(ed, lambda r: True, 'missing', '1'))
    attack('lm/window-hits', V.check_lm_reads,
           mut(lm, lambda r: r['mode'] == 'WINDOW' and r['subset'] == 'all',
               'hits', '1'))
    attack('lm/window-n', V.check_lm_reads,
           mut(lm, lambda r: r['mode'] == 'WINDOW' and r['subset'] == 'all',
               'n', '73'))
    attack('lm/full-hits', V.check_lm_reads,
           mut(lm, lambda r: r['mode'] == 'FULL', 'hits', '1'))

    # ---- full-KV boundary and serving costs
    oom = tables['OOM.csv']
    attack('oom/boundary-ok', V.check_oom,
           mut_all(oom, lambda r: r['tokens'] == '112236' and r['status'] == 'ok',
                   'status', 'OOM'))
    attack('oom/boundary-fail', V.check_oom,
           mut_all(oom, lambda r: r['tokens'] == '112237', 'status', 'ok'))
    attack('oom/tokens', V.check_oom,
           mut_all(oom, lambda r: r['tokens'] == '112237', 'tokens', '112238'))
    attack('oom/error-cleared', V.check_oom,
           mut(oom, lambda r: r['status'] == 'OOM', 'error', ''))
    attack('oom/grid', V.check_oom,
           mut(oom, lambda r: r['phase'] == 'grid' and r['tokens'] == '131072',
               'tokens', '131073'))
    sv = tables['SERVING.csv']
    attack('serving/gate-alloc-256k', V.check_serving,
           mut(sv, lambda r: r['mode'] == 'GATE' and r['tokens'] == '262144',
               'allocated_MiB', '825.728515625'))
    attack('serving/gate-alloc-flat', V.check_serving,
           mut(sv, lambda r: r['mode'] == 'GATE' and r['tokens'] == '16384',
               'allocated_MiB', '825.728515625'))
    attack('serving/gate-toks', V.check_serving,
           mut(sv, lambda r: r['mode'] == 'GATE' and r['tokens'] == '262144',
               'tok_s', '12294.469014769145'))
    attack('serving/full-max', V.check_serving,
           mut(sv, lambda r: r['mode'] == 'FULL' and r['tokens'] == '65536',
               'tokens', '131072'))
    ov = tables['OVERHEAD.csv']
    attack('overhead/wall', V.check_overhead,
           mut(ov, lambda r: True, 'wall_pct', '5.5'))
    attack('overhead/vs-roll', V.check_overhead,
           mut(ov, lambda r: True, 'vs_roll_pct', '4.0'))
    attack('overhead/memory', V.check_overhead,
           mut(ov, lambda r: r['tokens'] != '4096', 'memory_pct', '0.7078605512499946'))

    # ---- counterfactual cuts and parity
    cu = tables['CUTS.csv']
    attack('cuts/operand-diff', V.check_cuts, mut(cu, lambda r: True, 'operand_diffs', '1'))
    attack('cuts/events', V.check_cuts, mut(cu, lambda r: True, 'events', '2'))
    attack('cuts/suffix', V.check_cuts, mut(cu, lambda r: True, 'suffix_changes', '0'))
    bad = copy.deepcopy(cu)
    bad[0]['altered'] = bad[0]['original']
    attack('cuts/no-change', V.check_cuts, bad)
    pa = tables['PARITY.csv']
    attack('parity/total-diffs', V.check_parity,
           mut(pa, lambda r: True, 'total_diffs', '1'), len(cu))
    attack('parity/deletes', V.check_parity,
           mut(pa, lambda r: True, 'deletes', '6'), len(cu))
    attack('parity/gate-maxerr', V.check_parity,
           mut(pa, lambda r: True, 'gate_maxerr', '0.0001'), len(cu))
    attack('parity/steps', V.check_parity,
           mut(pa, lambda r: True, 'writes', '567'), len(cu))
    attack('parity/cuts-total', V.check_parity, pa, len(cu) + 1)

    # ---- live replay, pressure, stream parity
    lv = tables['LIVE.csv']
    attack('live/raw-diffs', V.check_live, mut(lv, lambda r: True, 'raw_diffs', '13'))
    attack('live/opgate-diffs', V.check_live,
           mut(lv, lambda r: True, 'operand_gate_diffs', '3'))
    attack('live/argument-diffs', V.check_live,
           mut(lv, lambda r: True, 'argument_diffs', '1'))
    attack('live/slot-read-diffs', V.check_live,
           mut(lv, lambda r: True, 'slot_read_diffs', '1'))
    pr = tables['PRESSURE.csv']
    attack('pressure/diffs', V.check_pressure, mut(pr, lambda r: True, 'diffs', '1'))
    attack('pressure/steps', V.check_pressure, mut(pr, lambda r: True, 'steps', '16385'))
    sp = tables['STREAM_PARITY.csv']
    attack('stream-parity/actions', V.check_stream_parity,
           mut(sp, lambda r: True, 'actions', '1'), pa)

    # ---- workers and the interrupted attempt
    attack('workers/teardown', V.check_workers,
           mut(wk, lambda r: True, 'teardown', '1'), interrupted)
    attack('workers/post-mib', V.check_workers,
           mut(wk, lambda r: True, 'post_MiB', '6'), interrupted)
    attack('workers/guard', V.check_workers,
           mut(wk, lambda r: True, 'guard', '0'), interrupted)
    attack('workers/device', V.check_workers,
           mut(wk, lambda r: True, 'device', 'unknown'), interrupted)
    attack('interrupted/cleanup-bytes', V.check_workers, wk,
           dict(interrupted, cleanup_bytes=724004353))
    attack('interrupted/completed', V.check_workers, wk,
           dict(interrupted, completed=True))
    attack('interrupted/observed-mib', V.check_workers, wk,
           dict(interrupted, observed_mib_fresh=6))
    attack('interrupted/exit-status', V.check_workers, wk,
           dict(interrupted, exit_status=0))
    hybrid_end = int(next(r for r in wk if r['worker'] == 'hybrid_grid')['end'])
    attack('interrupted/ordering', V.check_workers, wk,
           dict(interrupted, start=hybrid_end - 1))

    # ---- token audit
    ta = tables['TOKEN_AUDIT.csv']
    attack('token-audit/sha', V.check_token_audit,
           mut(ta, lambda r: r['model'] == 'smol', 'sha', '0' * 64))
    attack('token-audit/n', V.check_token_audit,
           mut(ta, lambda r: True, 'n', '1825'))

    # ---- table structure, every shipped CSV
    for name in sorted(V.CSV_PINNED):
        header, rows = raw[name]
        attack('structure/%s/omit-row' % name, V.validate_structure,
               name, header, rows[:-1])
        attack('structure/%s/duplicate-row' % name, V.validate_structure,
               name, header, rows + [rows[0]])
        bad_header = list(header)
        bad_header[0] = 'zzz'
        attack('structure/%s/header' % name, V.validate_structure,
               name, bad_header, rows)
        attack('structure/%s/extra-column' % name, V.validate_structure,
               name, list(header) + ['zzz'], rows)
        attack('structure/%s/short-row' % name, V.validate_structure,
               name, header, [rows[0][:-1]] + rows[1:])

    # ---- hygiene scanner
    patterns = V.banned_patterns()
    general = V.general_patterns()

    def hygiene_case(name, text, fname, pats):
        def check():
            problems = V.scan_hygiene(text, fname, pats)
            if problems:
                V.fail('hygiene violation detected: ' + name)
        attack(name, check)

    for i, pattern in enumerate(patterns):
        if pattern == DOT + DOT + '/':
            continue
        hygiene_case('hygiene/pattern/%d' % i, 'alpha ' + pattern + ' omega',
                     'note.txt', general)
    hygiene_case('hygiene/sibling-path', 'import x from ' + DOT + DOT + '/y',
                 'verify_study.py', general)
    hygiene_case('hygiene/non-ascii-md', 'caf\u00e9 note', 'note.md', general)
    hygiene_case('hygiene/mention-md', 'thanks ' + chr(64) + 'user', 'note.md', general)

    # ---- R4 receipt structure
    def r4_base():
        def entries(out):
            return [{'exit': 0, 'flags': list(f), 'stderr_bytes': 0, 'stdout': out,
                     'stdout_sha256': V.sha256_bytes(out.encode('utf-8'))}
                    for f in (('-I', '-B'), ('-I', '-O', '-B'), ('-I', '-B', '-W', 'error'))]
        return {'cuda_visible_devices': '', 'python': '3.x',
                'scripts': {'verify_study.py': entries(V.VERIFY_STDOUT + '\n'),
                            'mutate_study.py': entries('mutations | 1 killed | 0 survivors | 100%\n')}}

    base = r4_base()
    V.check_r4(base)
    bad = r4_base()
    bad['scripts']['verify_study.py'][0]['exit'] = 1
    attack('r4/exit', V.check_r4, bad)
    bad = r4_base()
    bad['scripts']['verify_study.py'][0]['stderr_bytes'] = 1
    attack('r4/stderr', V.check_r4, bad)
    bad = r4_base()
    bad['scripts']['verify_study.py'][0]['stdout_sha256'] = '0' * 64
    attack('r4/digest', V.check_r4, bad)
    bad = r4_base()
    bad['scripts']['verify_study.py'][0]['stdout'] = 'wrong\n'
    attack('r4/stdout-text', V.check_r4, bad)
    bad = r4_base()
    bad['scripts']['mutate_study.py'] = bad['scripts']['mutate_study.py'][:-1]
    attack('r4/mode-count', V.check_r4, bad)
    bad = r4_base()
    bad['scripts']['mutate_study.py'][1]['stdout'] = 'mutations | 2 killed | 0 survivors | 100%\n'
    attack('r4/cross-mode', V.check_r4, bad)

    # ---- mutation inventory shape
    attack('mutations/survivors', V.check_mutations,
           {'count': 1, 'killed': ['a'], 'survivors': ['b']})
    attack('mutations/count', V.check_mutations,
           {'count': 2, 'killed': ['a'], 'survivors': []})
    attack('mutations/too-few', V.check_mutations,
           {'count': 5, 'killed': ['a', 'b', 'c', 'd', 'e'], 'survivors': []})
    attack('mutations/duplicate', V.check_mutations,
           {'count': 2, 'killed': ['a', 'a'], 'survivors': []})

    if alive:
        V.fail('survivors ' + repr(alive))
    if len(killed) < 200:
        V.fail('too few mutations: %d' % len(killed))
    return {'count': len(killed), 'killed': killed, 'survivors': alive}


def main():
    result = run()
    if sys.argv[1:] == ['--record']:
        Path('MUTATIONS.json').write_text(
            json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    else:
        recorded = json.loads(Path('MUTATIONS.json').read_text(encoding='utf-8'))
        if recorded != result:
            V.fail('mutation inventory mismatch')
    print(V.MUTATE_STDOUT % result['count'])


if __name__ == '__main__':
    main()
