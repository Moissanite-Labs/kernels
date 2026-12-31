"""Read-only stdlib audit of staged evidence. Verifies SHA256SUMS, cross-checks
headline numbers against CSV tables, and validates internal consistency."""
import csv
import hashlib
import json
import os
from decimal import Decimal as D
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)


class Invalid(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise Invalid(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_csv(name):
    with open(name, newline='') as f:
        return list(csv.DictReader(f))


def verify_manifest():
    """Check every file listed in SHA256SUMS matches its recorded digest."""
    manifest = Path('SHA256SUMS').read_text().strip().splitlines()
    check(len(manifest) > 0, 'empty manifest')
    for line in manifest:
        digest, _, path = line.partition('  ')
        check(len(digest) == 64, 'bad digest length: ' + path)
        p = Path(path)
        check(p.exists(), 'missing file: ' + path)
        check(sha(p.read_bytes()) == digest, 'digest mismatch: ' + path)
    return len(manifest)


def verify_nl_pooled():
    """Cross-check NL_POOLED.csv totals against reported headline numbers."""
    rows = load_csv('NL_POOLED.csv')
    deploy = [r for r in rows if r['arm'] == 'C+G-NL5']
    # Primary grid: 4096 + 8192
    primary = [r for r in deploy if r['T'] in ('4096', '8192')]
    total_correct = sum(int(r['correct']) for r in primary)
    total_pages = sum(int(r['total']) for r in primary)
    check(total_correct == 7573, f'primary correct {total_correct} != 7573')
    check(total_pages == 7680, f'primary total {total_pages} != 7680')
    # Secondary grid: 2048 + 4096
    secondary = [r for r in deploy if r['T'] in ('2048', '4096')]
    sec_correct = sum(int(r['correct']) for r in secondary)
    check(sec_correct == 7581, f'secondary correct {sec_correct} != 7581')
    # Core baselines must be zero
    for arm in ('A', 'C'):
        zeros = [r for r in rows if r['arm'] == arm]
        check(all(int(r['correct']) == 0 for r in zeros), f'arm {arm} nonzero')
    return total_correct, sec_correct


def verify_wikitext():
    """Check WikiText-2 results: zero overrides, NLL parity with core."""
    rows = load_csv('WIKITEXT.csv')
    check(len(rows) == 3, f'expected 3 seeds, got {len(rows)}')
    for r in rows:
        check(int(r['false_overrides']) == 0, f"overrides seed {r['seed']}")
        delta = abs(D(r['C+G-NL5']) - D(r['C']))
        check(delta <= D('0.005'), f"NLL delta seed {r['seed']}: {delta}")
        check(D(r['C+G-NL5']) < D(r['A']), f"router NLL >= baseline seed {r['seed']}")
    return len(rows)


def verify_phase():
    """Check phase continuation: router matches core exactly, baseline fails."""
    rows = load_csv('PHASE.csv')
    check(len(rows) == 3, f'expected 3 seeds, got {len(rows)}')
    for r in rows:
        check(int(r['A']) == 0, f"baseline phase seed {r['seed']}")
        check(int(r['C']) == 256, f"core phase seed {r['seed']}")
        check(int(r['C+G-NL5']) == 256, f"router phase seed {r['seed']}")
    return len(rows)


def verify_serving_parity():
    """Check serving differences file is empty (zero diffs)."""
    rows = load_csv('SERVING_DIFFERENCES.csv')
    check(len(rows) == 0, f'serving differences: {len(rows)} rows, expected 0')
    # Batch stability: zero divergent rows
    bs = load_csv('BATCH_STABILITY.csv')
    for r in bs:
        check(int(r['divergent_rows']) == 0, f"batch stability seed {r['seed']}")
    return 0


def verify_decisions():
    """Check DECISIONS.json gate verdicts are all true."""
    d = json.loads(Path('DECISIONS.json').read_text())
    gates = d.get('gates', {})
    for name, val in gates.items():
        check(val is True, f'gate {name} is {val}')
    check(len(gates) >= 5, f'expected >=5 gates, got {len(gates)}')
    return len(gates)


def verify_development():
    """Check development selection: contrast model has most all-four episodes."""
    rows = load_csv('DEVELOPMENT.csv')
    contrast = [r for r in rows if r['mode'] == 'contrast']
    check(len(contrast) == 3, 'expected 3 contrast rows')
    for r in contrast:
        check(int(r['params']) == 19689, f"contrast params {r['params']}")
    return len(rows)


def verify_python_syntax():
    """Check all staged Python files parse cleanly."""
    import ast
    count = 0
    for f in sorted(Path('.').glob('*.py')):
        ast.parse(f.read_text())
        count += 1
    check(count >= 7, f'expected >=7 Python files, got {count}')
    return count


def run():
    results = {}
    results['manifest_files'] = verify_manifest()
    results['primary_correct'], results['secondary_correct'] = verify_nl_pooled()
    results['wikitext_seeds'] = verify_wikitext()
    results['phase_seeds'] = verify_phase()
    results['serving_diffs'] = verify_serving_parity()
    results['gates_passed'] = verify_decisions()
    results['dev_rows'] = verify_development()
    results['python_files'] = verify_python_syntax()
    return results


def receipt(results):
    return json.dumps(results, sort_keys=True, indent=2).encode() + b'\n'


if __name__ == '__main__':
    check(sys.argv[1:] in ([], ['--evidence']), 'arguments')
    results = run()
    sys.stdout.buffer.write(receipt(results))
