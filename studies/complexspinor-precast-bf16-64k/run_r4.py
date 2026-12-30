"""Collect real subprocess receipts, then exercise the sealed release."""
import concurrent.futures
from hashlib import sha256
import subprocess
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_study import FLAGS, TOOLS, check, encode, r4_receipt


def execute(flags, collect):
    result = {}
    for tool in TOOLS:
        command = [sys.executable, *flags, tool + '.py']
        if collect and tool == TOOLS[0]:
            command.append('--core')
        proc = subprocess.run(command, capture_output=True)
        check(not proc.returncode and not proc.stderr,
              (command, proc.returncode, proc.stderr.decode()))
        result[tool] = proc.stdout
    return result


def main():
    collect = sys.argv[1:] == ['--collect']
    check(collect or not sys.argv[1:], 'flags')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda f: execute(f, collect), FLAGS))
    check(results[0] == results[1] == results[2], 'nonidentical output')
    evidence = encode(r4_receipt(results[0]))
    if collect:
        Path('R4.json').write_bytes(evidence)
    else:
        check(Path('R4.json').read_bytes() == evidence, 'sealed audit drift')
    for name, data in results[0].items():
        print(name, len(data), 'bytes, three identical stdout streams, '
              'empty stderr, SHA-256', sha256(data).hexdigest())


if __name__ == '__main__':
    main()
