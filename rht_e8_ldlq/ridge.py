"""Absolute ridge sweep. Fitting touches only validation Grams and old WS packs."""
import csv
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (SHAPES, ROOT, RESULTS, CACHE, SHA, MODEL, check, sha, writejson, rss,
                    np, ptr, lib, original, path, matrix_bytes, projection)
from model import unpack

GROUP = dict(q='q', k='q', v='q', o='o', gate='gate', up='gate', down='down')
LABELS = dict(zip(('1e5', '1e4', '1e3', '01', '05', '15'), (1e-5, 1e-4, 1e-3, .01, .05, .15)))
SETTINGS = {
    base + ('_cent' + key if cent else '' if key == '15' else '_' + key): (a, cent)
    for cent in (False, True) for key, a in LABELS.items() for base in ('e15c', 'e15w')
}
LEGACY = ROOT.parent / 'e8-unrotated-baseline' / 'results'


def legacy(filename):
    return json.loads((LEGACY / (filename + '.json')).read_text())


def gram_path(split, layer, name):
    return CACHE / 'grams' / f'{split}.{layer}.{GROUP[name]}.npy'


def check_capture(split):
    digest = hashlib.sha256()
    for f in sorted(gram_path(split, l, n) for l in range(30) for n in set(GROUP.values())):
        digest.update(f.read_bytes())
    check(digest.hexdigest() == legacy('capture')['scores']['capture'][split + '_grams_sha256'],
          'different teacher capture')


def principal(layer, name):
    k = SHAPES[name][1]
    x = np.load(gram_path('cal', layer, name), mmap_mode='r')
    idx = np.arange(k).reshape(-1, 16)
    h = x[idx[:, :, None], idx[:, None, :]].astype('f8')
    mu = x[-1, idx].astype('f8')
    return h, h - mu[:, :, None] * mu[:, None, :]


def fit_batch(methods):
    """Freeze row scales and escape records at the original verified W3B values."""
    totals = {name: np.zeros(3, 'i8') for name in methods}
    tmp = {name: path(name).with_suffix('.tmp') for name in methods}
    check(all(not f.is_symlink() for f in tmp.values()), 'refuse redirected output')
    files = {name: f.open('wb') for name, f in tmp.items()}
    for layer in range(30):
        for n, (m, k) in SHAPES.items():
            w = original(layer, n)
            base, scale, _ = projection('e15base', layer, n)
            blocks = principal(layer, n)
            for cap in ('e15c', 'e15w'):
                _, fixed, coo = projection(cap, layer, n)
                check(np.array_equal(scale, fixed), 'changed E15 scale')
                mask = np.zeros((m, k), 'u1')
                mask.flat[coo['pos']] = 1
                for method in methods:
                    if not method.startswith(cap):
                        continue
                    a, centered = SETTINGS[method]
                    gram = np.ascontiguousarray(blocks[centered] + a * np.eye(16))
                    out = np.empty_like(base)
                    counts = np.zeros(3, 'i8')
                    ok = lib().feedback(m, k, 15, ptr(w), ptr(gram), ptr(scale),
                                        ptr(base), ptr(mask), ptr(out), ptr(counts))
                    check(ok == 1 and counts[2] == 0, (method, n, layer, counts))
                    totals[method] += counts
                    for buf in (out, scale, coo):
                        buf.tofile(files[method])
        if layer % 5 == 0:
            print(layer, methods, rss(), flush=True)
    fits = {}
    for method, file in files.items():
        file.close()
        check(not path(method).is_symlink(), 'refuse redirected output')
        tmp[method].replace(path(method))
        counts = totals[method].tolist()
        fits[method] = dict(sha256=sha(path(method)), size=path(method).stat().st_size,
                            schur=counts[0], sweep=counts[1], errors=counts[2], origin='refit')
    return fits


def fit():
    check(sha(MODEL) == SHA, 'checkpoint')
    check_capture('cal')
    check(sha(path('e15base')) == legacy('base')['sha256']['e15base'], 'E15 initial codes')
    old = legacy('main')['fits'] | legacy('abl')['fits']
    fits = {}
    todo = []
    for key in SETTINGS:
        if key in old:
            check(sha(path(key)) == old[key]['sha256'], 'W3B pack ' + key)
            fits[key] = dict(**old[key], origin='W3B')
        else:
            todo.append(key)
    lib().neighbors()
    t = time.monotonic()
    for i in range(0, len(todo), 4):
        fits.update(fit_batch(todo[i:i + 4]))
        for name, row in fits.items():
            check(row['size'] == 30 * sum(matrix_bytes(name, n) for n in SHAPES), 'length')
            row['ridge'], row['centered'] = SETTINGS[name]
        writejson(RESULTS / 'ridge_fit.json', dict(fits=fits, rss_kib=rss()))
        print(len(fits), round(time.monotonic() - t, 2), rss(), flush=True)


def contract(x, y):
    """Frobenius inner product without a matrix temporary."""
    return float(np.einsum('ij,ij->', x, y))


def observation(error, train, test, method):
    # Evaluate the damped objective and Hessian shift in input space. Use a
    # different contraction order in output space for the held-out loss.
    a, centered = SETTINGS[method]
    h, mu = train[:-1], train[-1]
    t, nu = test[:-1], test[-1]
    k = mu.size
    f = contract(error, error)
    cm, tm = error @ mu, error @ nu
    offset_cal = float(cm @ cm)
    offset_ood = float(2 * cm @ tm - cm @ cm)
    ood = contract(error @ t, error)
    corr = error.T @ error
    damped = h.copy()
    if centered:
        damped -= np.outer(mu, mu)
    damped.flat[::k+1] += a
    j = contract(corr, damped)
    ix = np.arange(k).reshape(-1, 16)
    ii = (ix[:, :, None], ix[:, None, :])
    j16 = float(np.sum(damped[ii] * corr[ii]))
    del damped
    shift = t - h
    if centered:
        shift -= np.outer(mu, nu - mu)
        shift -= np.outer(nu - mu, mu)
    s = contract(corr, shift)
    bias = offset_ood if centered else 0.
    cal = contract(corr, h)
    cal_center = cal - offset_cal
    ood_center = ood - offset_ood
    # Neither right hand side is obtained by subtracting the target metric.
    resid_cal = (j - a * f) - (cal_center if centered else cal)
    resid_ood = j - a * f + s + bias - ood
    check(min(f, cal, ood, cal_center, ood_center) >= 0, 'negative SSE')
    check(abs(resid_ood) < 1e-9 * (1 + ood) and abs(resid_cal) < 1e-9 * (1 + cal),
          ('Hessian shift', method, resid_cal, resid_ood))
    return dict(f=f, cal=cal, ood=ood, cal_center=cal_center, ood_center=ood_center,
                objective=j, block_objective=j16, off_block=j-j16,
                ridge_penalty=a*f, shift=s, offset=bias,
                residual_cal=resid_cal, residual_ood=resid_ood)


def measure_batch(names):
    t0 = time.monotonic()
    for layer in range(30):
        for n, (m, k) in SHAPES.items():
            train, test = (np.load(gram_path(s, layer, n)).astype('f8') for s in ('cal', 'eval'))
            w = original(layer, n).astype('f8')
            for method in names:
                vals = observation(w - unpack(method, layer, n), train, test, method)
                yield dict(method=method, layer=layer, proj=n, m=m, k=k, **vals)
            del train, test, w
        if layer % 5 == 0:
            print('metrics', names[0], layer, round(time.monotonic() - t0, 2), rss(), flush=True)


def summarize(rows):
    result = {}
    for name in SETTINGS:
        part = [row for row in rows if row['method'] == name]
        n = sum(r['m'] for r in part)
        count = sum(r['m'] * r['k'] for r in part)
        check(len(part) == 210 and n == 155520 and count == 106168320, name)
        stats = {}
        for key in list(part[0])[5:]:
            if key.startswith('residual'):
                stats[key+'_max_abs'] = max(abs(r[key]) for r in part)
            else:
                stats[key+'_mse'] = sum(r[key] for r in part) / (count if key == 'f' else n)
        result[name] = stats
    return result


def differences(stats):
    """Each adjacent-ridge pair uses the lower ridge as fixed comparator."""
    output = {}
    for centered in (False, True):
        for cap in ('e15c', 'e15w'):
            ordered = sorted((name for name, (_, cent) in SETTINGS.items()
                              if cent == centered and name.startswith(cap)), key=SETTINGS.get)
            for left, right in zip(ordered[:-1], ordered[1:]):
                a, b = SETTINGS[left][0], SETTINGS[right][0]
                old, new = stats[left], stats[right]

                def delta(term):
                    return new[term + '_mse'] - old[term + '_mse']

                # Convert from weight units to output units before multiplying by a.
                relief = -a * delta('f') * (106168320 / 155520)
                d16 = delta('block_objective') - (b-a) * new['f_mse'] * (106168320 / 155520)
                terms = dict(block_at_a=d16, ridge_relief=relief, off_block=delta('off_block'),
                             shift=delta('shift'), offset=delta('offset'))
                gap = sum(terms.values()) - delta('ood')
                check(abs(gap) < 1e-10, ('pair residual', left, right, gap))
                output[left + '->' + right] = dict(**terms, ood=delta('ood'), residual=gap)
    return output


def measure():
    check_capture('cal')
    check_capture('eval')
    rows = []
    for start in range(0, len(SETTINGS), 6):
        names = list(SETTINGS)[start:start+6]
        fits = json.loads((RESULTS / 'ridge_fit.json').read_text())['fits']
        for name in names:
            check(sha(path(name)) == fits[name]['sha256'], name)
        rows.extend(measure_batch(names))
    dest = RESULTS / 'ridge_layers.csv'
    with dest.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    stats = summarize(rows)
    writejson(RESULTS / 'ridge.json', dict(metrics=stats, differences=differences(stats),
                                         sha256=sha(dest), rss_kib=rss()))


def mutants():
    """Only a detected equation failure can kill a mutant, never a syntax error."""
    edits = {
        'ridge_sign': ('damped.flat[::k+1] += a', 'damped.flat[::k+1] -= a'),
        'skip_centering': ('damped -= np.outer(mu, mu)', 'pass'),
        'omit_restored_mean': ('bias = offset_ood if centered else 0.', 'bias = 0.'),
        'reverse_shift': ('shift = t - h', 'shift = h - t'),
    }
    method = 'e15c_cent15'
    error = original(0, 'q').astype('f8') - unpack(method, 0, 'q')
    train, test = (np.load(gram_path(s, 0, 'q')).astype('f8') for s in ('cal', 'eval'))
    observation(error, train, test, method)
    source = inspect.getsource(observation)
    killed = []
    for name, (before, after) in edits.items():
        check(source.count(before) == 1, ('ambiguous R1 mutation', name))
        scope = {}
        exec(compile(source.replace(before, after), name, 'exec'), globals(), scope)
        try:
            scope['observation'](error, train, test, method)
        except ValueError as exc:
            if not isinstance(exc.args[0], tuple) or exc.args[0][0] != 'Hessian shift':
                raise
            killed.append(name)
        else:
            raise ValueError(('surviving R1 mutation', name))
    return killed


def paired():
    """Descriptive paired resampling after ranking the FP32-activation fits."""
    prior = legacy('eval-0-1')['scores'] | legacy('extra')['scores']
    fits = json.loads((RESULTS / 'ridge_fit.json').read_text())['fits']
    means = {}
    for name in SETTINGS:
        file = RESULTS / f'fp-{name}.json'
        row = json.loads(file.read_text()) if file.exists() else prior[name]
        check(row['weights_sha256'] == fits[name]['sha256'], 'R1 score pack ' + name)
        means[name] = np.array(row['seq_nll'], 'f8')
        check(means[name].shape == (32,) and row['tokens'] == 4064, 'R1 targets')
        check(abs(means[name].mean() - row['nll']) < 1e-12, 'R1 sequence average')
    seed = 20261211
    indices = np.random.default_rng(seed).integers(32, size=(20000, 32))

    def pair(first, second):
        delta = means[first] - means[second]
        draws = delta[indices].mean(axis=1)
        lo, hi = np.exp(np.quantile(draws, [.025, .975]))
        return dict(first=first, second=second, ratio=float(np.exp(delta.mean())),
                    ci=[float(lo), float(hi)], windows_won=int(np.sum(delta < 0)))

    output = {}
    for cap in ('e15c', 'e15w'):
        for centered in (False, True):
            arm = [name for name, (_, c) in SETTINGS.items()
                   if c == centered and name.startswith(cap)]
            first, second = sorted(arm, key=lambda name: means[name].mean())[:2]
            reference = max(arm, key=lambda name: SETTINGS[name][0])
            counterpart, = [name for name, (a, c) in SETTINGS.items()
                            if name.startswith(cap) and centered != c and a == SETTINGS[first][0]]
            output[first] = dict(runner_up=pair(first, second), ridge_015=pair(first, reference),
                                 other_centering=pair(first, counterpart))
    return dict(seed=seed, draws=len(indices), posthoc=output)


def write_paired():
    writejson(RESULTS / 'ridge_paired.json', paired())


def verify():
    """Reconstruct every reported contraction identity from the projection ledger."""
    fit_rows = json.loads((RESULTS / 'ridge_fit.json').read_text())['fits']
    report = json.loads((RESULTS / 'ridge.json').read_text())
    ledger = RESULTS / 'ridge_layers.csv'
    check(sha(ledger) == report['sha256'], 'R1 CSV digest')
    check(set(fit_rows) == set(SETTINGS), 'R1 fit inventory')
    old = legacy('main')['fits'] | legacy('abl')['fits']
    for name, (a, centered) in SETTINGS.items():
        fit_row = fit_rows[name]
        check(sha(path(name)) == fit_row['sha256'] and fit_row['errors'] == 0, name)
        check((a, centered) == (fit_row['ridge'], fit_row['centered']), name)
        check(path(name).stat().st_size == fit_row['size'] ==
              30 * sum(matrix_bytes(name, n) for n in SHAPES), 'R1 bytes')
        if name in old:
            check(fit_row['sha256'] == old[name]['sha256'], 'R1 legacy ' + name)
    rows = []
    wanted = {(name, layer, n) for name in SETTINGS for layer in range(30) for n in SHAPES}
    with ledger.open() as file:
        for row in csv.DictReader(file):
            for key, value in row.items():
                if key in ('m', 'k', 'layer'):
                    row[key] = int(value)
                elif key not in ('method', 'proj'):
                    row[key] = float(value)
            name = row['method']
            n = row['proj']
            wanted.remove((name, row['layer'], n))
            check(SHAPES[n] == (row['m'], row['k']), 'R1 dimensions')
            a, centered = SETTINGS[name]
            damped = row['block_objective'] + row['off_block']
            cal = row['cal_center'] if centered else row['cal']
            test = row['ood_center'] if centered else row['ood']
            for x, y in ((damped, row['objective']), (row['ridge_penalty'], a * row['f']),
                         (damped - row['ridge_penalty'], cal), (test - cal, row['shift']),
                         (test + row['offset'], row['ood'])):
                check(abs(x - y) < 1e-9 * (1 + abs(y)), ('R1 equation', name, row['layer'], n))
            rows.append(row)
    check(not wanted, 'missing R1 observations')
    stats = summarize(rows)
    check(report['metrics'] == stats and report['differences'] == differences(stats),
          'R1 aggregation')
    check(json.loads((RESULTS / 'ridge_paired.json').read_text()) == paired(), 'R1 paired NLL')
    return dict(projections=len(rows), packs=len(fit_rows), adjacent=len(report['differences']),
                sha256=report['sha256'], killed=mutants())


if __name__ == '__main__':
    {'fit': fit, 'measure': measure, 'paired': write_paired, 'verify': verify}[sys.argv[1]]()
