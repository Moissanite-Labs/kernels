"""Deterministic 613-case in-memory mutation campaign for the compact study.

Pure standard library. Every attempted fault must be rejected explicitly by a
verifier check. Working files are never modified unless --collect is used to
write the resulting receipt after all 613 cases have been killed.
"""
import copy
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import verify_study as V

SEMANTIC_TABLES = (
    ('LONG.csv', V.check_long), ('LONG_SEEDS.csv', V.check_long),
    ('SERVING.csv', V.check_serving), ('POOLED.csv', V.check_serving),
    ('PROBES.csv', V.check_clauses), ('BOUNDS.csv', V.check_clauses),
    ('UPDATES.csv', V.check_clauses), ('GRIDS.csv', V.check_archive),
    ('PARITY.csv', V.check_parity_workers),
)


class Campaign:
    def __init__(self):
        self.killed = []
        self.survivors = []

    def fault(self, name, function, *args):
        try:
            function(*args)
        except ValueError:
            self.killed.append(name)
        else:
            self.survivors.append(name)

    def report(self):
        return {
            'schema': 'compact-mutations-v1',
            'attempted': len(self.killed) + len(self.survivors),
            'total': len(self.killed) + len(self.survivors),
            'killed': len(self.killed),
            'survivors': self.survivors,
            'families': dict(Counter(name.split('/')[0] for name in self.killed)),
            'cases': self.killed,
        }


def changed(data, table, field, value):
    result = copy.deepcopy(data)
    result['tables'][table][0][field] = value
    return result


def inventory_faults(campaign, data):
    for name in sorted(V.COUNTS):
        deleted = copy.deepcopy(data)
        del deleted['tables'][name][0]
        campaign.fault(f'inventory/{name}/deleted', V.check_inventory, deleted)

        header = copy.deepcopy(data)
        header['headers'][name] = ('INVALID',) + header['headers'][name][1:]
        campaign.fault(f'inventory/{name}/header', V.check_inventory, header)

        duplicate = copy.deepcopy(data)
        duplicate['tables'][name].append(copy.deepcopy(duplicate['tables'][name][0]))
        campaign.fault(f'inventory/{name}/duplicate', V.check_inventory, duplicate)


def semantic_faults(campaign, data):
    attempted = 0
    for table, checker in SEMANTIC_TABLES:
        for field in V.HEADERS[table]:
            if attempted == 141:
                return
            value = 'INVALID' if field in V.TEXT_FIELDS else '-999'
            campaign.fault(f'semantic/{table}/{field}', checker,
                           changed(data, table, field, value))
            attempted += 1
    check_attempted(attempted)


def check_attempted(value):
    V.check(value == 141, ('semantic case count', value))


def canonical_faults(campaign, data):
    for name in sorted(V.COUNTS):
        fields = data['headers'][name]
        pristine = data['tables'][name]
        expected = (ROOT / name).read_bytes()
        V.check_canonical_csv(fields, pristine, expected)
        for field in fields:
            rows = copy.deepcopy(pristine)
            old = rows[0][field]
            rows[0][field] = '0' if old != '0' else '1'
            campaign.fault(f'csv/{name}/{field}', V.check_canonical_csv,
                           fields, rows, expected)


def good_mutation_receipt():
    return {
        'schema': 'compact-mutations-v1', 'attempted': 613, 'total': 613,
        'killed': 613, 'survivors': [], 'families': {'all': 613},
        'cases': [f'case/{index}' for index in range(613)],
    }


def good_r4_receipt():
    outputs = {'verify_study': b'{}\n', 'mutate_study': b'{}\n'}
    receipt = {
        'schema': 'compact-r4-v1', 'cuda_visible_devices': '',
        'byte_identical_stdout': True,
        'tools': {
            tool + '.py': {
                'identical': True,
                'runs': [{
                    'flags': list(flags), 'exit_code': 0, 'stderr_bytes': 0,
                    'stdout_bytes': len(data), 'sha256': V.sha256_bytes(data),
                } for flags in V.FLAGS],
            } for tool, data in outputs.items()
        },
    }
    return receipt, outputs


def release_faults(campaign, data):
    files = ['A.csv', 'B.py']
    hashes = {'A.csv': '0' * 64, 'B.py': '1' * 64}
    good = V.manifest_text(hashes, files)
    lines = good.splitlines(keepends=True)
    V.check_manifest(good, hashes, files)
    campaign.fault('manifest/duplicate', V.check_manifest,
                   good + lines[0], hashes, files)
    campaign.fault('manifest/deleted', V.check_manifest,
                   ''.join(lines[1:]), hashes, files)
    campaign.fault('manifest/path', V.check_manifest,
                   good.replace('  A.csv', '  ../A.csv', 1), hashes, files)
    campaign.fault('manifest/digest', V.check_manifest,
                   '1' + good[1:], hashes, files)
    campaign.fault('manifest/truncated', V.check_manifest,
                   good[:-1], hashes, files)
    campaign.fault('manifest/injected', V.check_manifest,
                   good + '0' * 64 + '  MISSING.csv\n', hashes, files)
    campaign.fault('manifest/reordered', V.check_manifest,
                   ''.join(reversed(lines)), hashes, files)
    campaign.fault('manifest/self_listed', V.check_manifest,
                   good + '0' * 64 + '  SHA256SUMS\n', hashes, files)

    V.check_seal('0' * 64 + '  PREREGISTRATION.json\n', '0' * 64, 'PREREGISTRATION.json')
    campaign.fault('seal/prereg_flip', V.check_seal,
                   '1' + '0' * 63 + '  PREREGISTRATION.json\n',
                   '0' * 64, 'PREREGISTRATION.json')
    campaign.fault('seal/lock_flip', V.check_seal,
                   '0' * 64 + '  LOCK.json\n', '1' * 64, 'LOCK.json')

    V.check_hygiene(['A.csv'], 1000)
    campaign.fault('hygiene/forbidden_suffix', V.check_hygiene,
                   ['A.csv', 'weights.npz'], 1000)
    campaign.fault('hygiene/forbidden_dir', V.check_hygiene,
                   ['A.csv', 'raw/dump.csv'], 1000)
    campaign.fault('hygiene/total_size', V.check_hygiene,
                   ['A.csv'], V.MAX_TOTAL_BYTES)

    campaign.fault('source/bare_assert', V.check_no_bare_asserts,
                   {'injected.py': 'x = 1\nassert x\n'})
    verify_source = (ROOT / 'verify_study.py').read_text()
    r4_source = (ROOT / 'run_r4.py').read_text()
    campaign.fault('source/external_import', V.check_stdlib_only,
                   {'verify_study.py': verify_source + '\nimport numpy\n'})
    campaign.fault('source/run_r4_external', V.check_stdlib_only,
                   {'run_r4.py': r4_source + '\nimport numpy\n'})

    good_mutations = good_mutation_receipt()
    V.check_mutations_receipt(good_mutations)
    campaign.fault('mutations/survivors', V.check_mutations_receipt,
                   {**good_mutations, 'survivors': [['x', 0]]})
    campaign.fault('mutations/totals', V.check_mutations_receipt,
                   {**good_mutations, 'killed': 612})
    campaign.fault('mutations/families', V.check_mutations_receipt,
                   {**good_mutations, 'families': {'all': 612}})
    duplicate_cases = good_mutations['cases'].copy()
    duplicate_cases[0] = duplicate_cases[1]
    campaign.fault('mutations/duplicate_cases', V.check_mutations_receipt,
                   {**good_mutations, 'cases': duplicate_cases})
    campaign.fault('mutations/schema', V.check_mutations_receipt,
                   {**good_mutations, 'schema': 'invalid'})

    good_r4, outputs = good_r4_receipt()
    V.check_r4(good_r4, outputs)
    campaign.fault('r4/identity', V.check_r4,
                   {**good_r4, 'byte_identical_stdout': False}, outputs)
    campaign.fault('r4/cuda', V.check_r4,
                   {**good_r4, 'cuda_visible_devices': '0'}, outputs)
    bad_sha = copy.deepcopy(good_r4)
    bad_sha['tools']['verify_study.py']['runs'][0]['sha256'] = '0' * 64
    campaign.fault('r4/sha', V.check_r4, bad_sha, outputs)
    bad_flags = copy.deepcopy(good_r4)
    bad_flags['tools']['verify_study.py']['runs'][0]['flags'] = ['-I']
    campaign.fault('r4/flags', V.check_r4, bad_flags, outputs)
    bad_stderr = copy.deepcopy(good_r4)
    bad_stderr['tools']['verify_study.py']['runs'][0]['stderr_bytes'] = 1
    campaign.fault('r4/stderr', V.check_r4, bad_stderr, outputs)

    raw_rows = copy.deepcopy(data)
    raw_rows['json']['RAW_OMISSIONS_PROVENANCE.json']['omitted_raw_files'][0]['rows'] = 8075
    campaign.fault('device/raw_rows', V.check_device_ops, raw_rows)
    raw_sha = copy.deepcopy(data)
    raw_sha['json']['RAW_OMISSIONS_PROVENANCE.json']['omitted_raw_files'][0]['sha256'] = '0' * 64
    campaign.fault('device/raw_sha', V.check_device_ops, raw_sha)
    weights = copy.deepcopy(data)
    weights['json']['RAW_OMISSIONS_PROVENANCE.json']['weights'] = 1
    campaign.fault('device/weights', V.check_device_ops, weights)

    decision = copy.deepcopy(data)
    decision['json']['DECISIONS.json']['G1'] = True
    campaign.fault('decisions/G1', V.check_decisions, decision)


def run_campaign(data):
    V.validate_data(data)
    campaign = Campaign()
    inventory_faults(campaign, data)
    semantic_faults(campaign, data)
    canonical_faults(campaign, data)
    release_faults(campaign, data)
    report = campaign.report()
    V.check(not report['survivors'], ('mutation survivors', report['survivors']))
    V.check(report['attempted'] == report['killed'] == 613,
           ('mutation total', report['attempted'], report['killed']))
    V.check_mutations_receipt(report)
    return report


def main():
    args = sys.argv[1:]
    V.check(args in ([], ['--collect']), 'options')
    V.check(__import__('os').environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    output = V.encode(run_campaign(V.load_data()))
    if args == ['--collect']:
        (ROOT / 'MUTATIONS.json').write_bytes(output)
    else:
        V.check((ROOT / 'MUTATIONS.json').read_bytes() == output, 'mutation receipt drift')
    sys.stdout.buffer.write(output)


if __name__ == '__main__':
    main()
