"""Execute both offline tools under all three interpreter flag sets.

Runs verify_study.py and mutate_study.py under -I -B, -I -O -B and
-I -B -W error with CUDA hidden, requires exit code 0, empty stderr and
byte-identical stdout across the three runs of each tool, and reconciles
the receipt against R4.json. With --collect the receipt is written;
verify_study.py runs in --core mode during collection so the sealed
manifest is not required yet.
"""
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from verify_study import FLAGS, TOOLS, check, encode, sha256_bytes


def run(flags, collect):
    outputs = {}
    for tool in TOOLS:
        cmd = [sys.executable, *flags, tool + '.py']
        if collect and tool == TOOLS[0]:
            cmd.append('--core')
        proc = subprocess.run(cmd, capture_output=True, cwd=ROOT,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        check(proc.returncode == 0 and not proc.stderr,
              (cmd, proc.returncode, proc.stderr.decode()))
        outputs[tool] = proc.stdout
    return outputs


def receipt(outputs):
    return {
        'cuda_visible_devices': '',
        'byte_identical_stdout': True,
        'tools': {
            tool + '.py': {
                'identical': True,
                'runs': [{'flags': list(flags), 'exit_code': 0, 'stderr_bytes': 0,
                          'stdout_bytes': len(data),
                          'sha256': sha256_bytes(data)} for flags in FLAGS],
            } for tool, data in outputs.items()
        },
    }


def main():
    args = sys.argv[1:]
    check(args in ([], ['--collect']), 'options')
    collect = args == ['--collect']
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda flags: run(flags, collect), FLAGS))
    check(results[0] == results[1] == results[2], 'R4 output mismatch')
    data = encode(receipt(results[0]))
    if collect:
        (ROOT / 'R4.json').write_bytes(data)
    else:
        check((ROOT / 'R4.json').read_bytes() == data, 'R4 digest mismatch')
    for tool, output in results[0].items():
        print(tool, '3/3, identical stdout, zero stderr, SHA256',
              hashlib.sha256(output).hexdigest())


if __name__ == '__main__':
    main()
