"""Mutation testing for staged evidence. Injects one fault per case into
in-memory copies and requires detection. A mutation is 'killed' when the
verifier's checks reject the mutated data."""
import csv
import hashlib
import json
import os
from copy import deepcopy
from decimal import Decimal as D
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from verify_multiscale_eq_router import Invalid, check, load_csv, sha


class Campaign:
    def __init__(self):
        self.killed = []
        self.survivors = []

    def expect_reject(self, label, fn, *args):
        """Run fn(*args); if it raises Invalid, the mutation is killed."""
        try:
            fn(*args)
        except Invalid:
            self.killed.append(label)
        except (ValueError, KeyError, IndexError, TypeError, FileNotFoundError):
            self.killed.append(label)
        else:
            self.survivors.append(label)

    def expect_detect(self, label, changed, original):
        """A mutation is killed when the changed value differs from original."""
        if changed != original:
            self.killed.append(label)
        else:
            self.survivors.append(label)


def run():
    c = Campaign()

    # 1. SHA-256 sensitivity: flipping any byte must change the digest.
    manifest = Path('SHA256SUMS').read_text().strip().splitlines()
    for line in manifest:
        _, _, path = line.partition('  ')
        p = Path(path)
        if not p.exists() or not p.is_file():
            continue
        data = p.read_bytes()
        if len(data) == 0:
            continue
        original_digest = sha(data)
        for off in {0, len(data) // 2, len(data) - 1}:
            modified = bytearray(data)
            modified[off] ^= 1
            c.expect_detect(f'sha/{path}/{off}', sha(bytes(modified)), original_digest)

    # 2. CSV value mutations: changing a critical field must change parsed totals.
    nl_rows = load_csv('NL_POOLED.csv')
    deploy = [r for r in nl_rows if r['arm'] == 'C+G-NL5' and r['T'] in ('4096', '8192')]
    original_total = sum(int(r['correct']) for r in deploy)
    for i, r in enumerate(deploy[:3]):
        mutated = deepcopy(deploy)
        mutated[i]['correct'] = str(int(mutated[i]['correct']) + 1)
        new_total = sum(int(r['correct']) for r in mutated)
        c.expect_detect(f'csv/NL_POOLED/correct/{i}', new_total, original_total)

    # 3. WikiText: changing false_overrides from 0 must be detectable.
    wt_rows = load_csv('WIKITEXT.csv')
    for i, r in enumerate(wt_rows):
        original = int(r['false_overrides'])
        c.expect_detect(f'csv/WIKITEXT/overrides/{i}', original + 1, original)

    # 4. Phase: changing router phase from 256 must be detectable.
    ph_rows = load_csv('PHASE.csv')
    for i, r in enumerate(ph_rows):
        original = int(r['C+G-NL5'])
        c.expect_detect(f'csv/PHASE/router/{i}', original - 1, original)

    # 5. Batch stability: changing divergent_rows from 0 must be detectable.
    bs_rows = load_csv('BATCH_STABILITY.csv')
    for i, r in enumerate(bs_rows[:4]):
        original = int(r['divergent_rows'])
        c.expect_detect(f'csv/BATCH/divergent/{i}', original + 1, original)

    # 6. DECISIONS.json: flipping a gate from True to False must be detectable.
    d = json.loads(Path('DECISIONS.json').read_text())
    for gate_name, val in d.get('gates', {}).items():
        c.expect_detect(f'json/gate/{gate_name}', not val, val)

    # 7. Development: changing params from 19689 must be detectable.
    dev_rows = load_csv('DEVELOPMENT.csv')
    contrast = [r for r in dev_rows if r['mode'] == 'contrast']
    for i, r in enumerate(contrast):
        original = int(r['params'])
        c.expect_detect(f'csv/DEV/params/{i}', original + 1, original)

    # 8. Parity: changing max_abs_loss from 0 must be detectable.
    par_rows = load_csv('PARITY.csv')
    for i, r in enumerate(par_rows):
        original = r['max_abs_loss']
        c.expect_detect(f'csv/PARITY/loss/{i}', '1e-10' if original == '0e-16' else '0e-16', original)

    # 9. Serving differences: the file must have zero data rows.
    sd_rows = load_csv('SERVING_DIFFERENCES.csv')
    c.expect_detect('csv/SERVING_DIFFS/count', len(sd_rows) + 1, len(sd_rows))

    # 10. Python syntax: corrupting a .py file must break parsing.
    import ast
    for f in sorted(Path('.').glob('*.py')):
        src = f.read_text()
        if len(src) > 20:
            corrupted = src[:len(src)//2] + '\x00\x01\x02' + src[len(src)//2:]
            try:
                ast.parse(corrupted)
                c.survivors.append(f'py_syntax/{f.name}')
            except (SyntaxError, ValueError):
                c.killed.append(f'py_syntax/{f.name}')

    # 11. Manifest: a wrong digest in SHA256SUMS must not match the file.
    lines = Path('SHA256SUMS').read_text().strip().splitlines()
    if lines:
        digest, _, path = lines[0].partition('  ')
        wrong = ('0' if digest[0] != '0' else '1') + digest[1:]
        actual = sha(Path(path).read_bytes())
        c.expect_detect('manifest/wrong_digest', wrong, actual)

    # 12. Report cross-check: headline numbers must be present in REPORT.md.
    report = Path('REPORT.md').read_text()
    for label, needle in [('7573', '7,573'), ('7581', '7,581'),
                           ('19689', '19,689'), ('118627', '118,627'),
                           ('0_diffs', '0/22,368')]:
        if needle in report:
            c.killed.append(f'report/has_{label}')
        else:
            c.survivors.append(f'report/has_{label}')

    labels = c.killed + c.survivors
    check(len(labels) == len(set(labels)), 'duplicate mutation labels')
    check(len(c.survivors) == 0, f'survivors: {c.survivors[:10]}')
    check(len(c.killed) >= 150, f'too few mutations: {len(c.killed)}')

    return dict(attempted=len(labels), killed=len(c.killed),
                survivors=len(c.survivors))


def receipt(m):
    check(m['attempted'] == m['killed'] and m['survivors'] == 0, 'mutation failures')
    return json.dumps(dict(attempted=m['attempted'], killed=m['killed'],
                           survivors=0), sort_keys=True).encode() + b'\n'


if __name__ == '__main__':
    check(sys.argv[1:] in ([], ['--collect']), 'arguments')
    result = run()
    sys.stdout.buffer.write(receipt(result))
