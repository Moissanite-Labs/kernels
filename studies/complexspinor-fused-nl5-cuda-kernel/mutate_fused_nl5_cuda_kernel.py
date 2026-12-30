"""Deterministic fault-injection audit for the fused NL5 CUDA kernel study.

Copies the staged study into a temporary directory, applies one corruption
per run, regenerates the SHA256SUMS manifest so the manifest check cannot
mask semantic failures, and confirms the CPU verifier rejects every
mutation. Working files are never modified. Pure standard library.
"""
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location(
    'fused_nl5_verify', ROOT / 'verify_fused_nl5_cuda_kernel.py')
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def load(name):
    return (ROOT / name).read_text()


def replace_once(text, old, new):
    if old not in text:
        raise RuntimeError('mutation anchor missing: ' + old[:40])
    return text.replace(old, new, 1)


def mutate_csv_row(text, row_index, column, value):
    lines = text.splitlines()
    header = lines[0].split(',')
    cells = lines[row_index + 1].split(',')
    cells[header.index(column)] = value
    lines[row_index + 1] = ','.join(cells)
    return '\n'.join(lines) + '\n'


def flip_hex(text, anchor):
    index = text.index(anchor)
    position = index + len(anchor) - 1
    replacement = '0' if text[position] != '0' else '1'
    return text[:position] + replacement + text[position + 1:]


def flip_first_hex_after(text, anchor):
    index = text.index(anchor) + len(anchor)
    replacement = '0' if text[index] != '0' else '1'
    return text[:index] + replacement + text[index + 1:]


MUTATIONS = [
    ('serving_tok_s', 'SERVING.csv',
     lambda t: mutate_csv_row(t, 0, 'tok_s', '9999999')),
    ('serving_win', 'SERVING.csv',
     lambda t: mutate_csv_row(t, 3, 'win', '0')),
    ('serving_peak', 'SERVING.csv',
     lambda t: mutate_csv_row(t, 3, 'peak', '999999999999')),
    ('serving_joules', 'SERVING.csv',
     lambda t: mutate_csv_row(t, 0, 'joules', '999999')),
    ('pooled_seconds', 'POOLED.csv',
     lambda t: mutate_csv_row(t, 0, 'seconds', '999999')),
    ('parity_greedy', 'PARITY.csv',
     lambda t: mutate_csv_row(t, 0, 'greedy', '1')),
    ('parity_positions', 'PARITY.csv',
     lambda t: mutate_csv_row(t, 0, 'positions', '33')),
    ('parity_shared', 'PARITY.csv',
     lambda t: mutate_csv_row(t, 0, 'shared', '1')),
    ('probes_mismatch', 'PROBES.csv',
     lambda t: mutate_csv_row(t, 0, 'mismatches', '1')),
    ('streaming_copy', 'STREAMING.csv',
     lambda t: mutate_csv_row(t, 0, 'copy', '1')),
    ('streaming_digest', 'STREAMING.csv',
     lambda t: flip_hex(t, 'bd80ab8d1215d627a71a404ce5891de5838754edf3aa4d0d6a35fc370ade3297')),
    ('long_hits', 'LONG.csv',
     lambda t: mutate_csv_row(t, 0, 'hits', '189')),
    ('long_evictions', 'LONG.csv',
     lambda t: mutate_csv_row(t, 12, 'evictions', '1')),
    ('archive_hit', 'ARCHIVE.csv',
     lambda t: mutate_csv_row(t, 0, 'hit', '763')),
    ('archive_g2', 'ARCHIVE.csv',
     lambda t: mutate_csv_row(t, 0, 'G2', '0')),
    ('decisions_verdict', 'DECISIONS.json',
     lambda t: replace_once(t, '"nl5": {\n      "G1": true,\n      "G2": true',
                             '"nl5": {\n      "G1": true,\n      "G2": false')),
    ('decisions_quality', 'DECISIONS.json',
     lambda t: replace_once(t, '"hit": 7573', '"hit": 7572')),
    ('causal_exact', 'CAUSAL.csv',
     lambda t: mutate_csv_row(t, 0, 'exact', '0')),
    ('calibration_params', 'CALIBRATION.csv',
     lambda t: mutate_csv_row(t, 0, 'params', '19688')),
    ('calibration_core', 'CALIBRATION.csv',
     lambda t: flip_hex(t, 'e7d6996298cbc6c9d28077580adcfe6b034d34be2bf0f2425e19fe71880fadf6')),
    ('precast_bytes', 'PRECAST.csv',
     lambda t: mutate_csv_row(t, 0, 'extra_bytes', '4340225')),
    ('precast_flag', 'PRECAST.csv',
     lambda t: mutate_csv_row(t, 0, 'hidden', '0')),
    ('train_check', 'TRAIN_CHECK.csv',
     lambda t: mutate_csv_row(t, 0, 'identical', '0')),
    ('wiki_writes', 'WIKI.csv',
     lambda t: mutate_csv_row(t, 0, 'writes', '241')),
    ('workers_cleanup', 'WORKERS.csv',
     lambda t: mutate_csv_row(t, 0, 'cleanup_bytes', '8')),
    ('mutations_killed', 'MUTATIONS.json',
     lambda t: replace_once(t, '"killed": 375337', '"killed": 375336')),
    ('r4_digest', 'R4.json',
     lambda t: flip_first_hex_after(t, '"sha256": "')),
    ('splits_duplicate', 'SPLITS.csv',
     lambda t: replace_once(t,
         '93abc2e0cd803097893a176fd0de13e75c77a1414c5e64af7bbcf705068938c5',
         '2e07fe932e1b0d9384b9bb821c9ad5567cdb89b62399b8f55415b0d82c6a15a7')),
    ('preregistration_seal', 'PREREGISTRATION.json',
     lambda t: t + ' '),
    ('manifest_entry', 'SHA256SUMS',
     lambda t: flip_hex(t, '  ATEN.csv')),
    ('manifest_missing', 'SHA256SUMS',
     lambda t: '\n'.join(t.splitlines()[1:]) + '\n'),
    ('kernel_param', 'nl5.cu',
     lambda t: replace_once(t, 'ActionB=19686', 'ActionB=19685')),
    ('kernel_string', 'nl5.cu',
     lambda t: replace_once(t, '__device__ float silu(float x)',
                             '__device__ const char* kWord = "Secret";\n'
                             '__device__ float silu(float x)')),
    ('python_lexicon', 'inference.py',
     lambda t: t + '\nNAMES = ["Alpha", "Beta", "Gamma"]\n'),
    ('python_gold', 'router.py',
     lambda t: t + '\ngold_offset = 191\n'),
    ('python_syntax', 'prose.py',
     lambda t: t + '\ndef broken(:\n'),
]


def regenerate_manifest(root):
    entries = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name != 'SHA256SUMS':
            digest = verify.sha256_file(path)
            entries.append(digest + '  ' + path.relative_to(root).as_posix())
    (root / 'SHA256SUMS').write_text('\n'.join(entries) + '\n')


def run_mutation(family, name, transform):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'study'
        shutil.copytree(ROOT, target, ignore=shutil.ignore_patterns('__pycache__'))
        path = target / name
        original = path.read_text()
        mutated = transform(original)
        if mutated == original:
            return False, 'transform left file unchanged'
        path.write_text(mutated)
        if name != 'SHA256SUMS':
            regenerate_manifest(target)
        failures = verify.run_checks(target)
        return (len(failures) > 0), '; '.join(failures[:2])


def main():
    attempted = 0
    killed = 0
    survivors = []
    families = {}
    for family, name, transform in MUTATIONS:
        attempted += 1
        families[family] = families.get(family, 0) + 1
        try:
            was_killed, detail = run_mutation(family, name, transform)
        except Exception as exc:
            was_killed, detail = False, type(exc).__name__ + ': ' + str(exc)
        if was_killed:
            killed += 1
        else:
            survivors.append(family + ' (' + detail + ')')
    summary = {
        'attempted': attempted,
        'families': dict(sorted(families.items())),
        'killed': killed,
        'survivors': survivors,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if killed == attempted else 1


if __name__ == '__main__':
    sys.exit(main())
