"""Collect real subprocess receipts, then exercise the sealed release.

Runs both standalone tools under all three interpreter flag sets with
CUDA hidden, requires exit code zero, empty stderr and byte-identical
stdout, and seals the digests in R4.json and R4_STANDALONE.json.
"""
import concurrent.futures
import json
import os
from hashlib import sha256
import subprocess
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_study import FLAGS, TOOLS, check, encode, r4_receipt, sha256_bytes

ROOT = Path(__file__).resolve().parent


def execute(flags, collect):
    result = {}
    for tool in TOOLS:
        command = [sys.executable, *flags, tool + '.py']
        if collect and tool == TOOLS[0]:
            command.append('--core')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        proc = subprocess.run(command, capture_output=True, env=env, cwd=ROOT)
        check(not proc.returncode and not proc.stderr,
              (command, proc.returncode, proc.stderr.decode()))
        result[tool] = proc.stdout
    return result


def standalone_receipt(outputs):
    tools = {}
    for tool, data in outputs.items():
        digest = sha256_bytes(data)
        tools[tool + '.py'] = {
            'identical': True,
            'runs': [{'flags': list(flags), 'exit_code': 0, 'stderr_bytes': 0,
                      'stdout_bytes': len(data), 'sha256': digest}
                     for flags in FLAGS],
        }
    return {'byte_identical_stdout': True, 'cuda_visible_devices': '',
            'tools': tools}


def main():
    collect = sys.argv[1:] == ['--collect']
    check(collect or not sys.argv[1:], 'flags')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda f: execute(f, collect), FLAGS))
    check(results[0] == results[1] == results[2], 'nonidentical output')
    evidence = encode(r4_receipt(results[0]))
    standalone = encode(standalone_receipt(results[0]))
    if collect:
        (ROOT / 'R4.json').write_bytes(evidence)
        (ROOT / 'R4_STANDALONE.json').write_bytes(standalone)
    else:
        check((ROOT / 'R4.json').read_bytes() == evidence, 'sealed audit drift')
        check((ROOT / 'R4_STANDALONE.json').read_bytes() == standalone,
              'sealed standalone audit drift')
    for name, data in results[0].items():
        print(name, len(data), 'bytes, three identical stdout streams, '
              'empty stderr, SHA-256', sha256(data).hexdigest())


if __name__ == '__main__':
    main()