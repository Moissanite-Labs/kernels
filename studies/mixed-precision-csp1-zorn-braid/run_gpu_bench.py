"""One-shot sealed runner. CPU smoke and CUDA are mutually exclusive."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import threading
import time
import traceback

START = time.perf_counter()
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if (args.device == 'cpu') != args.smoke:
        parser.error('use --device cpu --smoke or --device cuda')
    if args.smoke:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif not os.environ.get('CUDA_VISIBLE_DEVICES') or os.getenv('TRITON_INTERPRET') == '1':
        parser.error('explicitly expose the assigned GPU and unset TRITON_INTERPRET')
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  TRITON_DEFAULT_FP_FUSION='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                  HF_DATASETS_OFFLINE='1', HF_HUB_OFFLINE='1')


def seal():
    """Digest of the preserved preregistration manifest receipt.

    The live run sealed its verdict with the SHA-256 of the ordered source
    manifest. Publication renames files to neutral names and omits the data
    parquets, so the manifest receipt is preserved byte-identical at
    PREREG_SHA256SUMS and the seal anchors to its digest, keeping the seal
    value identical to the live run. See RENAMING.md and SHA256SUMS.
    """
    return hashlib.sha256((ROOT/'PREREG_SHA256SUMS').read_bytes()).hexdigest()


if __name__ == '__main__':
    INITIAL_SEAL = seal()
    if not args.smoke:
        deadline = threading.Timer(max(.01, 339.5-(time.perf_counter()-START)), os._exit, [124])
        deadline.daemon = True
        deadline.start()

import torch
import triton
import pyarrow
import scan_checks
from data import corpus, require
from runtime import Run, now
from micro import run_micro
from training import LM_SEEDS, WORD_SEEDS
from quality import language, words
from graph_trial import graph_task
from performance import decode, train_task, wide_task, DECODE, cached_quality
from verdict import decide, GATES
from verify_cpu import verify


def atomic(path, row):
    raw = json.dumps(row, indent=2, sort_keys=True, allow_nan=False)+'\n'
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def workload(run, d, path):
    def phase(name):
        run.check()
        d['phase'] = name
        atomic(path,d)
    if run.gpu:
        d['gpu'] = run.meter.name
        phase('GPU parity')
        d['live_checks'] = scan_checks.live_checks()
    phase('corpus')
    train, val, d['data'] = corpus()
    val = val.long().to(run.device)
    phase('projection controls')
    d['micro'] = run_micro(run)
    if run.gpu:
        torch.cuda.empty_cache()
    d['lm'], d['words'] = {}, {}
    for seed in (LM_SEEDS if run.gpu else LM_SEEDS[:1]):
        phase(f'language {seed}')
        d['lm'][str(seed)], models = language(run, train, val, seed, short=not run.gpu)
        if seed == LM_SEEDS[0]:
            phase('rank training')
            d['training'] = train_task(run, models, train)
            phase('unified decode')
            d['decode'] = decode(run, {k:models[k] for k in DECODE}, val)
            d["cached_quality"] = cached_quality(run, models, val)
            phase('wide mechanical control')
            d['wide'] = wide_task(run, models, val)
        del models
    del train, val
    if run.gpu:
        torch.cuda.empty_cache()
    for seed in (WORD_SEEDS if run.gpu else WORD_SEEDS[:1]):
        phase(f'2T {seed}')
        d['words'][str(seed)] = words(run, seed, short=not run.gpu)
    phase('graph')
    d['graph'] = graph_task(run)
    phase('cleanup')


def experiment(gpu, d, path):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(not gpu)
    if gpu:
        require((str(torch.__version__), triton.__version__, sys.version.split()[0]) ==
                ('2.15.0+cu132','3.9.0','3.12.16'), 'wrong environment')
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    d['phase'] = 'oracle'
    d['oracle'] = verify()
    d['phase'] = 'device'
    run = Run(gpu, START)
    try:
        workload(run, d, path)
        gc.collect()
        d['resources'] = run.finish()
    finally:
        if run.meter is not None:
            run.meter.close()
    require(seal() == INITIAL_SEAL, 'preregistration changed')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(rss < (6*2**20 if gpu else 2**21), 'host RSS cap')
    if gpu:
        d.update(peak_host_rss_kib=rss, wall_s=now()-START)
    else:
        require(not torch.cuda.is_initialized(), 'CUDA initialized in smoke')
        d.update(cuda_initialized=False)
    decide(d)
    d['phase'] = 'complete'


def main():
    gpu = not args.smoke
    path = ROOT/('gpu/STAGE1_VERDICT.json' if gpu else 'verification/CPU_SMOKE.json')
    path.parent.mkdir(exist_ok=True)
    if gpu:
        path.touch(exist_ok=False)
    d = dict(phase='seal', smoke=args.smoke, device=args.device, verdict='INCOMPLETE',
             gates=dict.fromkeys(GATES,'NOT_RUN'), prereg_sha256=INITIAL_SEAL,
             torch=str(torch.__version__), triton=triton.__version__, pyarrow=pyarrow.__version__,
             python=sys.version.split()[0])
    atomic(path,d)
    try:
        experiment(gpu,d,path)
    except Exception as exc:
        traceback.print_exc()
        d.update(verdict='INVALID', error=repr(exc), wall_s=now()-START)
    atomic(path,d)
    if gpu:
        deadline.cancel()
    print(json.dumps(dict(path=str(path.relative_to(ROOT)),verdict=d['verdict'],gates=d['gates']),
                     sort_keys=True))
    return 2 if d['verdict'] == 'INVALID' else int(d['verdict'] == 'KILL')


if __name__ == '__main__':
    sys.exit(main())
