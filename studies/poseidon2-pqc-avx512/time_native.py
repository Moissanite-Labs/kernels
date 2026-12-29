"""Choose a quiet SMT pair, run the single-thread driver, save environment."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'benchmarks'


def usage():
    times = {}
    for line in Path('/proc/stat').read_text().splitlines():
        fields = line.split()
        if fields and fields[0].startswith('cpu') and fields[0][3:].isdigit():
            ticks = list(map(int, fields[1:9]))
            times[int(fields[0][3:])] = sum(ticks), ticks[3]+ticks[4]
    return times


def diff(a, b):
    return {i: [j-k for j, k in zip(b[i], a[i])] for i in a}


def busy(sample):
    total, idle = sample
    return round(1-idle/max(1, total), 5)


def siblings(cpu):
    path = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
    result = set()
    for item in path.read_text().strip().split(','):
        ends = list(map(int, item.split('-')))
        result.update(range(ends[0], ends[-1]+1))
    return sorted(result-{cpu})


def digest(file):
    return sha256((ROOT/file).read_bytes()).hexdigest()


def version(*cmd):
    return subprocess.check_output(cmd, text=True).splitlines()[0]


def main():
    OUT.mkdir(exist_ok=True)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    allowed = sorted(os.sched_getaffinity(0))
    start = usage()
    time.sleep(1)
    pre = {i: busy(s) for i, s in diff(start, usage()).items()}

    def score(i):
        return (pre[i]+sum(pre[j] for j in siblings(i)), pre[i], i != 7, i)

    cpu = int(os.environ['PQC_BENCH_CPU']) if 'PQC_BENCH_CPU' in os.environ else min(allowed, key=score)
    threads = [cpu] + siblings(cpu)
    print("Timing CPU", cpu, "SMT peers", threads[1:], "pre-run busy", [pre[i] for i in threads],
          flush=True)
    info = {k.strip(): v.strip() for k, v in (
        line.split(':', 1) for line in Path('/proc/cpuinfo').read_text().split('\n\n')[0].splitlines()
        if ':' in line)}
    start = usage()
    timestamp = datetime.now(timezone.utc).isoformat()
    job = subprocess.run([str(ROOT/'poseidon2_pqc_bench'), str(cpu)], check=True, capture_output=True, text=True)
    during = diff(start, usage())
    print(job.stderr, end='')
    rows = list(csv.DictReader(io.StringIO(job.stdout)))
    if len(rows) != 120*13 or {int(r['cpu']) for r in rows} != {cpu}:
        raise RuntimeError("incomplete timing run")
    (OUT/'raw.csv').write_text(job.stdout)
    metadata = dict(start_utc=timestamp, processor=info['model name'],
                    microcode=info['microcode'], isa=[s for s in info['flags'].split() if 'avx' in s],
                    cpu=cpu, siblings=threads[1:], pre_busy=pre, total_idle_ticks=during,
                    benchmark_busy={i: busy(during[i]) for i in threads},
                    gcc=version('gcc', '--version'), objdump=version('objdump', '--version'),
                    python=platform.python_version(), kernel=platform.release(),
                    cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                    sha256={f: digest(f) for f in ('poseidon2_pqc_bench', 'libposeidon2_pqc.so', 'pose_generated.inc',
                                                    'benchmarks/raw.csv')},
                    log=job.stderr.splitlines())
    (OUT/'host.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print("Busy during run", metadata['benchmark_busy'])


if __name__ == '__main__':
    main()
