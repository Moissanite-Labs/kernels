"""In-memory negative controls for the portable offline verifier.

Runs targeted mutations against verify_audit.py functions. Every mutation
must be rejected (killed); zero survivors required. No GPU code is imported.
"""
from collections import Counter
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_audit as audit


def exercise():
    """Run all negative controls. Returns kill statistics."""
    # Baseline: run the full evaluation to confirm it passes.
    baseline = audit.evaluate()

    # Load baseline data for mutation targets.
    wiki_rows = audit.read_csv('E_WIKI.csv')
    decode_rows = audit.read_csv('DECODE.csv')
    osc_rows = audit.read_csv('E_OSC.csv')
    numbers, num_gates, _ = audit.kernel_evidence()
    base_gates, base_race, base_exact = audit.compute_race(
        wiki_rows, decode_rows, osc_rows, num_gates)

    rejected = {}
    survivors = []

    def attack(family, ident, validator, *args):
        name = f'{family}/{ident}'
        if name in rejected or name in survivors:
            raise RuntimeError('duplicate attack')
        try:
            validator(*args)
        except audit.Invalid as exc:
            rejected[name] = str(exc)
        else:
            survivors.append(name)

    # ---- source: edit kernel source, SHA-256 pin must reject ----
    source_path = 'triton_complex_dilated_scan.py'
    source = audit.raw(source_path).decode()
    source_sha = None
    for line in audit.raw('SHA256SUMS').decode().splitlines():
        code, f = line.split('  ')
        if f == source_path:
            source_sha = code
            break
    if source_sha is None:
        raise RuntimeError('source not in SHA256SUMS')
    edits = [
        ('wi = -wi', 'wi = wi'),
        ('idx + d if REV', 'idx - d if REV'),
        ('zr*xr + zi*xi', 'zr*xr - zi*xi'),
        ('zi*xr - zr*xi', 'zi*xr + zr*xi'),
        ('-ci,ai', 'ci,ai'),
        ('wr*a - wi*b', 'wr*a + wi*b'),
        ('wi*a + wr*b', 'wi*a - wr*b'),
        ('POS % d', '(POS + 1) % d'),
        ('POS % d', '(POS - 1) % d'),
        ('k + CAP', 'k + CAP + 1'),
    ]
    for j, (before, after) in enumerate(edits):
        edited = source.replace(before, after, 1)
        if source == edited:
            raise RuntimeError(f'source edit {j} had no effect: {before!r}')
        compile(edited, source_path, 'exec')
        attack('source', j, audit.pin, edited.encode(), source_sha)

    # ---- numerical mutations on homogeneous complex cases ----
    records = audit.read('CPU_REPLAY.json')
    with np.load(audit.HERE / 'scan_arrays.npz', allow_pickle=False) as arrays:
        for i, row in enumerate(records):
            if 'dense_rel' not in row:
                continue
            t, d = row['t'], row['delays'][0]
            tag = f'{t}.{d}'
            out = arrays['out' + str(i)]
            ring = arrays['ring' + str(i)]
            ref, fifo = audit.cpu_system(t, (d, d), False)
            dense = arrays['dense' + str(i)]
            tail = (ref, fifo, dense)

            # Positive control: unmutated case must pass.
            audit.compare_case(row, out, ring, *tail)

            # imaginary_sign: flip imaginary component of forward output.
            bad = out.copy()
            bad[0, :, :, 1] *= -1
            attack('imaginary_sign', tag, audit.compare_case,
                   row, bad, ring, *tail)

            # missing_conjugate: omit conjugation of previous state in VJP.
            bad = out.copy()
            dv = ref[1, :, :, 0] + 1j * ref[1, :, :, 1]
            z = ref[0, :, :, 0] + 1j * ref[0, :, :, 1]
            wrong = dv[:, d:] * z[:, :-d]
            bad[2, :, d:, 0] = wrong.real
            bad[2, :, d:, 1] = wrong.imag
            attack('missing_conjugate', tag, audit.compare_case,
                   row, bad, ring, *tail)

            # ring_off_by_one: ring with an extra slot implements delay d+1.
            rng = np.random.default_rng(210000 + 100 * t + d)
            v = rng.uniform(-.2, .2, (4, t, 2)).astype('f')
            radius = rng.uniform(.05, .999, (4, t))
            angle = rng.uniform(-np.pi, np.pi, (4, t))
            angle[-1] = np.pi / 16
            radius[-1] = .999
            coeff = (radius * np.exp(1j * angle)).astype('complex64')
            shifted = v[..., 0] + 1j * v[..., 1]
            for k in range(d + 1, t):
                shifted[:, k] += coeff[:, k] * shifted[:, k - d - 1]
            attack('ring_off_by_one', tag, audit.compare_case,
                   row, out, np.stack([shifted.real, shifted.imag], -1), *tail)

    # ---- csv: perturb numeric cells, verdict recomputation must detect ----
    base_truth = dict(gates=base_gates, race=base_race, osc_exact=base_exact)

    def make_csv_validator(field, row_idx, which, baseline_truth):
        """Recompute full verdict with one CSV cell perturbed; must differ."""
        def validator():
            w = [dict(r) for r in wiki_rows]
            d = [dict(r) for r in decode_rows]
            o = [dict(r) for r in osc_rows]
            target = {'wiki': w, 'decode': d, 'osc': o}[which]
            original = target[row_idx][field]
            if original.isdigit():
                target[row_idx][field] = str(int(original) + 1)
            else:
                target[row_idx][field] = str(
                    math.nextafter(float(original), math.inf))
            gates, race, exact = audit.compute_race(w, d, o, num_gates)
            truth = dict(gates=gates, race=race, osc_exact=exact)
            audit.verdict_check(truth, baseline_truth)
        return validator

    csv_targets = [
        ('E_WIKI.csv', 'wiki', wiki_rows, ['test_nll', 'ms_step', 'energy_tok_per_j']),
        ('DECODE.csv', 'decode', decode_rows, ['ms_byte', 'energy_tok_per_j']),
    ]
    for fname, which, rows, fields in csv_targets:
        for j, row in enumerate(rows):
            for field in fields:
                attack('csv', f'{fname}.{j}.{field}',
                       make_csv_validator(field, j, which, base_truth))

    # ---- verdict: flip each boolean in the verdict tree ----
    def flip_bool_paths(node, trail=()):
        if type(node) == bool:
            yield trail
        elif type(node) == dict:
            for k, x in node.items():
                yield from flip_bool_paths(x, trail + (k,))

    truth = dict(gates=base_gates, race=base_race, osc_exact=base_exact)
    for path in flip_bool_paths(truth):
        doc = copy.deepcopy(truth)
        cursor = doc
        for key in path[:-1]:
            cursor = cursor[key]
        cursor[path[-1]] = not cursor[path[-1]]
        attack('verdict', '.'.join(path), audit.verdict_check, doc, truth)

    # ---- preregistration: any edit changes the sealed SHA-256 ----
    original_plan = audit.raw('PREREGISTRATION.json')
    plan_hash = audit.fingerprint(original_plan)
    plan_edits = [
        ('21017', '21018'),
        ('21043', '21044'),
        ('21089', '21090'),
        ('1e-5', '1e-3'),
        ('1e-4', '1e-2'),
        ('595968', '595969'),
        ('604192', '604193'),
        ('0.65', '0.06'),
        ('8192', '8191'),
        ('2048', '4096'),
        ('10000', '10001'),
        ('.999', '.998'),
        ('sigmoid', 'sigmoid '),
        ('tanh', 'tanh '),
    ]
    for j, (before, after) in enumerate(plan_edits):
        changed = original_plan.replace(before.encode(), after.encode(), 1)
        if changed == original_plan:
            raise RuntimeError(f'plan edit {j} had no effect: {before!r}')
        json.loads(changed)
        attack('preregistration', j, audit.pin, changed, plan_hash)

    count = len(rejected) + len(survivors)
    if survivors or count < 150:
        raise RuntimeError((count, survivors))
    return dict(count=count, killed=len(rejected), survivors=survivors,
                families=dict(Counter(k.split('/')[0] for k in rejected)),
                reasons=rejected)


if __name__ == '__main__':
    print(json.dumps(exercise(), sort_keys=True))
