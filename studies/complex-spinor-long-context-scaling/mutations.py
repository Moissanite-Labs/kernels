"""In-memory negative controls against the shipped offline predicates.

Self-contained on CPU: every family attacks the predicates that verify the
shipped bundle (CSVs, verdicts, replay summaries, telemetry, registration,
kernel source). Numerical families exercise the recomputed CPU reference
recurrence and the residual comparison predicate. The device scan arrays and
raw power traces are not part of this bundle, so those families act on the
CPU reference and the sealed summaries instead.
"""
from collections import Counter
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_audit as audit


def boolean_paths(node, path=()):
    if type(node) is bool:
        yield path
    elif isinstance(node, dict):
        for k, value in node.items():
            yield from boolean_paths(value, path+(k,))


def exercise():
    plan, env, corpus, tables, numeric, summary, truth = audit.evaluate()
    audit.check_verdict(audit.read('VERDICTS.json'), truth)
    killed, survivors = {}, []

    def attack(kind, label, validator, *args):
        key = f'{kind}/{label}'
        if key in killed or key in survivors:
            raise RuntimeError('duplicate mutation')
        try:
            validator(*args)
        except audit.Invalid as exc:
            killed[key] = str(exc)
        else:
            survivors.append(key)

    for name, rows in zip(audit.TABLES, tables):
        with (audit.HERE/(name+'.csv')).open(newline='') as f:
            actual = list(csv.DictReader(f))
        for i, (got, expected) in enumerate(zip(actual, rows, strict=True)):
            audit.check_row(got, expected)
            cols = [k for k in got if k not in ('arm', 'seed', 'T') and got[k] != '']
            k = cols[i % len(cols)]
            edited = got.copy()
            value = edited[k]
            edited[k] = str(int(value)+1) if value.isdigit() else str(math.nextafter(float(value), math.inf))
            attack('csv', f'{name}.{i}.{k}', audit.check_row, edited, expected)
            if name == 'WIKITEXT_NLL' and expected['arm'] != 'A':
                edited = dict(got, delta_A=str(-expected['delta_A']))
                attack('sign_delta', i, audit.check_row, edited, expected)

    for path in boolean_paths(truth):
        mutant = deepcopy(truth)
        row = mutant
        for k in path[:-1]:
            row = row[k]
        row[path[-1]] = not row[path[-1]]
        attack('inversion', '.'.join(path), audit.check_verdict, mutant, truth)
    for arm, suffixes in truth['T_star'].items():
        for metric, value in suffixes.items():
            mutant = deepcopy(truth)
            mutant['T_star'][arm][metric] = 1024 if value is None else None
            attack('crossover', arm+'.'+metric, audit.check_verdict, mutant, truth)

    # Numerical families act on the recomputed CPU reference: the residual
    # predicate must reject sign flips, a missing conjugation and an
    # off-by-one ring, exactly as it rejected them in the device arrays.
    for row in numeric:
        if row['real']:
            continue
        t, ds = row['t'], row['banks']
        ref, fifo = audit.cpu_system(t, ds, False)
        out = ref.astype(np.float32)
        ring = fifo.astype(np.float32)
        expected = audit.compare_case(out, ring, ref, fifo)

        def validate(candidate_out, candidate_ring, want):
            audit.check_verdict(audit.compare_case(candidate_out, candidate_ring, ref, fifo), want)

        validate(out, ring, expected)
        for axis in range(3):
            mutant = out.copy()
            mutant[axis, ..., 1] *= -1
            attack('imaginary_sign', f'{t}.{ds}.{axis}', validate, mutant, ring, expected)
        dv = ref[1, ..., 0]+1j*ref[1, ..., 1]
        z = ref[0, ..., 0]+1j*ref[0, ..., 1]
        bad = out.copy()
        for h, delay in enumerate(ds):
            sl = slice(2*h, 2*h+2)
            wrong = dv[sl, delay:]*z[sl, :-delay]
            bad[2, sl, delay:, 0] = wrong.real
            bad[2, sl, delay:, 1] = wrong.imag
        attack('missing_conjugate', f'{t}.{ds}', validate, bad, ring, expected)
        wrong_ring = ring.copy()
        wrong_ring[:, 1:] = ring[:, :-1]
        wrong_ring[:, 0] = 0
        attack('ring_off_by_one', f'{t}.{ds}', validate, out, wrong_ring, expected)

    source = audit.raw('kernel_scan.py')
    audit.pin(source, audit.KERNEL_SCAN_PIN)
    for i, (before, after) in enumerate([
            ('wi = -wi', 'wi = wi'), ('idx + d if REV', 'idx - d if REV'),
            ('zr*xr + zi*xi', 'zr*xr - zi*xi'), ('zi*xr - zr*xi', 'zi*xr + zr*xi'),
            ('-ci,ai', 'ci,ai'), ('wr*a - wi*b', 'wr*a + wi*b'), ('wi*a + wr*b', 'wi*a - wr*b'),
            ('POS % d', '(POS + 1) % d'), ('POS % d', '(POS - 1) % d'), ('k + CAP', 'k + CAP + 1'),
            ('enable_fp_fusion=real', 'enable_fp_fusion=True'), ('s+e', 's-e')]):
        mutant = source.replace(before.encode(), after.encode(), 1)
        if mutant == source:
            raise RuntimeError(before)
        audit.source_check(mutant)
        attack('kernel_source', i, audit.pin, mutant, audit.KERNEL_SCAN_PIN)
    for file in sorted(audit.HERE.glob('*.py')):
        data = file.read_bytes()
        audit.source_check(data)
        attack('source_ast', file.name, audit.source_check, data+b'\nassert False\n')

    plan_bytes = audit.raw('PREREGISTRATION.json')
    audit.registration(plan_bytes)
    for i, word in enumerate(['24017', '24043', '24089', '2240256', '1e-5', '8192', '1024', '512',
                              '128', '95%', '4000', '0.', '10000', '900', 'FMA', 'seed']):
        if word.encode() in plan_bytes:
            alt = str(int(word)+1) if word.isdigit() else 'changed'
            mutant = plan_bytes.replace(word.encode(), alt.encode(), 1)
            json.loads(mutant)
            attack('preregistration', i, audit.registration, mutant)
    for i in (0, 9, 32, 63):
        code = list(audit.PLAN_PIN)
        code[i] = '0' if code[i] != '0' else '1'
        attack('hash', i, audit.pin, plan_bytes, ''.join(code))

    # Telemetry families act on the shipped meter arithmetic and worker
    # summaries, which the raw power traces fed in the closed bundle.
    train, decode, wiki = tables[0], tables[1], tables[2]
    for i, row in enumerate(train):
        mutant = dict(row)
        mutant['tokens'] = row['tokens']+1
        attack('telemetry', f'train.{i}', audit.check_train_row, mutant)
    for i, row in enumerate(decode):
        mutant = dict(row)
        mutant['tokens'] = row['tokens']+1
        attack('telemetry', f'decode.{i}', audit.check_decode_row, mutant)
    for i, row in enumerate(wiki):
        mutant = dict(row)
        mutant['delta_A'] = math.nextafter(row['delta_A'], math.inf)
        rows = list(wiki)
        rows[i] = mutant
        attack('telemetry', f'wiki.{i}', audit.check_wiki_rows, rows)
    for i, row in enumerate(summary):
        mutant = dict(row)
        mutant['cleanup_bytes'] = 1
        attack('telemetry', f'worker.{i}.cleanup', audit.check_nvml_row, mutant)
        mutant = dict(row)
        mutant['min_w'] = 0
        attack('telemetry', f'worker.{i}.range', audit.check_nvml_row, mutant)
    mutant = deepcopy(env)
    mutant['preregistration_sha256'] = audit.PLAN_PIN
    attack('telemetry', 'environment.pin', audit.check_environment, mutant)
    mutant = deepcopy(corpus)
    key = sorted(mutant['windows'])[0]
    mutant['windows'][key]['train'] = '0'*63
    attack('telemetry', 'corpus.window', audit.check_corpus, mutant, plan)

    result = dict(killed=len(killed), survivors=survivors, total=len(killed)+len(survivors),
                  families=dict(Counter(k.split('/')[0] for k in killed)), reasons=killed)
    if survivors or len(killed) < 250:
        raise RuntimeError(result)
    return result


if __name__ == '__main__':
    result = exercise()
    (audit.HERE/'MUTATIONS.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'reasons'}, sort_keys=True))
