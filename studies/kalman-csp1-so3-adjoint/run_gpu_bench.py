"""Sealed benchmark. CUDA execution requires explicit --device cuda."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

START = time.perf_counter()
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if __name__ == '__main__' and '--smoke' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.update(TRITON_DEFAULT_FP_FUSION='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                  HF_DATASETS_OFFLINE='1', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1')

import torch
import triton
import pyarrow
import tasks
import verify_cpu as verify
from data import corpus, digest, require, HASHES
from meter import Run, DEVICES, ALLOC_LIMIT, LIMIT, energy, now

FILES = ('PREREG.md', 'triton_csp1_scan.py', 'triton_kalman_csp1_scan.py',
         'controls.py', 'models.py', 'data.py', 'groups.py',
         'exact.py', 'meter.py', 'tasks.py', 'verify_cpu.py',
         'verify_kernels.py', 'verify_pilot.py', 'run_gpu_bench.py',
         *(f'data/{s}-00000-of-00001.parquet' for s in HASHES))
GATES = tuple(f'G{i}' for i in range(1,6))


def seal():
    hashes = {name:digest((ROOT/name).read_bytes()) for name in FILES}
    raw = ''.join(f'{h}  {name}\n' for name,h in hashes.items()).encode()
    require(raw == (ROOT/'PREREG_SHA256SUMS').read_bytes(), 'preregistration checksum mismatch')
    return {**hashes,'PREREG_SHA256SUMS':digest(raw)}


def atomic(path, d):
    raw = json.dumps(d, sort_keys=True, indent=2, allow_nan=False)+'\n'
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def gpu_checks(run):
    parity = verify.parity(gpu=True)
    signs = verify.sign_checks('cuda')
    leaks = verify.model_checks('cuda')
    run.tokens += 2*sum(parity['lengths']) + 259
    run.sync()
    run.check()
    return dict(parity=parity, signs=signs, model_leak=leaks, passed=True)


def resources_ok(d):
    r = d['resources']
    samples = r['raw_s_w_bytes']
    require(len(samples) >= 5 and all(0 < w < 1000 and 0 < b < LIMIT for _,w,b in samples),
            'invalid telemetry')
    total = energy(samples, samples[0][0], samples[-1][0], r['tokens'])
    require(all(r[k] == v for k,v in total.items()), 'suite energy mismatch')
    return (d['gpu'] in DEVICES and r['power_source'] == 'NVML' and r['exit_allocated_bytes'] == 0
            and 0 < r['suite_wall_s'] <= d['wall_s'] < 360.
            and 0 < r['peak_allocated_bytes'] <= r['peak_reserved_bytes'] <= ALLOC_LIMIT
            and max(s[2] for s in samples) == r['peak_sampled_board_bytes'] < LIMIT)


def decide(d):
    if d['smoke']:
        tasks.check_grid(d, False)
        require(not torch.cuda.is_initialized(), 'CUDA accessed in smoke')
        d.update(verdict='CPU_SMOKE_ONLY', gates=dict.fromkeys(GATES,'UNMEASURED_CPU'))
        return
    clean = resources_ok(d)
    d['resource_pass'] = clean
    first = d['oracle']['result'] == 'PASS' and d['gpu_preflight']['passed']
    if d['check_only']:
        d['gates']['G1'] = 'PASS' if first else 'KILL'
        d['verdict'] = 'GPU_SELF_TEST_PASS' if first and clean else 'KILL'
        return
    tasks.check_grid(d, True)
    ratios = tasks.speed_ratios(d['speed'])
    second = clean and min(ratios['2048'].values()) >= 2.
    comparisons, rest = tasks.comparisons(d)
    d['comparisons'] = dict(**comparisons, adj_over_rope=ratios)
    passed = (first, second, *rest)
    d['gates'] = {k:'PASS' if ok else 'KILL' for k,ok in zip(GATES, passed, strict=True)}
    d['verdict'] = 'PASS' if all(passed) else 'KILL'


def workload(run, d, path):
    if run.gpu:
        d['gpu'] = run.meter.name
        d['phase'] = 'GPU preflight'
        d['gpu_preflight'] = gpu_checks(run)
        d['gates']['G1'] = 'PASS'
        atomic(path,d)
    if d['check_only']:
        return
    d['phase'] = 'corpus'
    train, val, d['data'] = corpus()
    val = val.long().to(run.device)
    d['phase'] = 'speed'
    d['speed'] = tasks.speed_task(run,val)
    atomic(path,d)
    d['phase'] = 'lm'
    d['lm'] = tasks.lm_task(run, train, val)
    del train, val
    atomic(path,d)
    d['groups'] = {}
    for group in tasks.GROUPS:
        d['phase'] = group
        d['groups'][group] = tasks.group_task(run, group)
        atomic(path,d)


def experiment(d,path):
    gpu = d['device'] == 'cuda'
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(not gpu)
    d['sha256'] = seal()
    d['phase'] = 'CPU verification'
    d['oracle'] = verify.verify()
    d['phase'] = 'initialization'
    run = Run(gpu, START)
    try:
        workload(run,d,path)
        d['phase'] = 'resources'
        gc.collect()
        d['resources'] = run.finish()
    finally:
        if run.meter is not None:
            run.meter.close()
    require(d['sha256'] == seal(), 'changed preregistration')
    d['wall_s'] = now()-START
    decide(d)
    d['phase'] = 'complete'


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--device', choices=('cpu','cuda'), required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--check-triton-on-gpu', action='store_true')
    args = parser.parse_args()
    if (args.device == 'cpu') != args.smoke or (args.smoke and args.check_triton_on_gpu):
        parser.error('use --device cpu --smoke or --device cuda [--check-triton-on-gpu]')
    d = dict(verdict='INCOMPLETE', gates=dict.fromkeys(GATES,'NOT_RUN'), device=args.device,
             smoke=args.smoke, check_only=args.check_triton_on_gpu, phase='seal',
             torch=str(torch.__version__), triton=triton.__version__, pyarrow=pyarrow.__version__,
             python=sys.version.split()[0])
    directory = ROOT/('verification' if args.smoke else 'gpu')
    directory.mkdir(exist_ok=True)
    stem = 'CPU_SMOKE' if args.smoke else 'TRITON_CHECK' if d['check_only'] else 'STAGE1_VERDICT'
    path = directory/(stem+'.json')
    if not args.smoke:
        if path.exists():
            path = directory/f'{stem}_{time.time_ns()}.json'
        path.touch(exist_ok=False)
    atomic(path,d)
    try:
        experiment(d,path)
    except Exception as exc:
        traceback.print_exc()
        d.update(verdict='INVALID',error=repr(exc), wall_s=now()-START)
        if d['phase'] in ('CPU verification','GPU preflight'):
            d['gates']['G1'] = 'KILL'
        if d['phase'] == 'resources' and not d['smoke']:
            d['gates']['G2'] = 'KILL'
    atomic(path,d)
    print(json.dumps(dict(path=str(path.relative_to(ROOT)), verdict=d['verdict'], gates=d['gates']),
                     sort_keys=True))
    return 2 if d['verdict'] == 'INVALID' else int(d['verdict'] == 'KILL')


if __name__ == '__main__':
    sys.exit(main())
