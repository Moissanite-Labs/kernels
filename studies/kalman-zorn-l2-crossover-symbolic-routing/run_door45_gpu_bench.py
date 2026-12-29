"""One sealed live attempt, or a CPU-only smoke run without any performance claims."""
import argparse
import gc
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec45 import ROOT, GATES, CELLS, SMOKE_CELLS, MUTATIONS, require, seal


def parse():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if (args.device == 'cpu') != args.smoke:
        parser.error('use --device cpu --smoke or --device cuda')
    if args.smoke:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif not os.environ.get('CUDA_VISIBLE_DEVICES'):
        parser.error('explicitly expose the assigned GPU')
    if os.getenv('TRITON_INTERPRET') == '1':
        parser.error('unset TRITON_INTERPRET')
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      TRITON_DEFAULT_FP_FUSION='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      HF_DATASETS_OFFLINE='1', HF_HUB_OFFLINE='1')
    return args


def atomic(path, row):
    raw = json.dumps(row, sort_keys=True, indent=2, allow_nan=False)+'\n'
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def experiment(d, path):
    import torch
    import triton
    import pyarrow
    from runtime45 import Run, now
    from quality45 import run_quality
    from symbolic45 import run_graph
    import decode45
    from verdict45 import decide, check_rss
    import audit45

    gpu = not d['smoke']
    d.update(torch=str(torch.__version__), triton=triton.__version__,
             python=sys.version.split()[0], pyarrow=pyarrow.__version__)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(not gpu)
    if gpu:
        require((d['torch'], d['triton'], d['python']) == ('2.15.0+cu132','3.9.0','3.12.16'),
                'unexpected GPU software stack')
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    run = Run(gpu, START)

    def phase(name):
        run.check()
        d['phase'] = name
        if gpu:
            print(f'{now()-START:.2f}s {name}', file=sys.stderr, flush=True)
            atomic(path, d)

    try:
        phase('mixed precision')
        d['quality'] = run_quality(run.device)
        phase('symbolic routing')
        d['graph'] = run_graph(run.device)
        phase('cached decode')
        gc.collect()
        d['decode'] = {}
        if gpu:
            run.sync()
            torch.cuda.empty_cache()
            with torch.cuda.stream(torch.cuda.Stream()):
                decode45.sweep(run, CELLS, phase, d['decode'])
            run.sync()
        else:
            decode45.sweep(run, SMOKE_CELLS, phase, d['decode'])
        phase('cleanup')
        gc.collect()
        d['resources'] = run.finish()
    finally:
        if run.meter is not None:
            run.meter.close()

    def snapshot():
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        check_rss(gpu, peak)
        if gpu:
            d.update(wall_s=now()-START, peak_host_rss_kib=peak)
        else:
            require(not torch.cuda.is_initialized(), 'CUDA initialized in CPU mode')
            d.update(cuda_initialized=False)

    # Only publish after a full replay and the same adversarial suite as audit45.py.
    require(seal() == d['prereg_sha256'], 'preregistration changed')
    d.update(phase='complete', audit=dict(replay=True, rejected=list(MUTATIONS)))
    snapshot()
    d.update(decide(d, d['prereg_sha256']))
    d['receipt_sha256'] = audit45.authenticate(d)
    audit45.replay(d, d['prereg_sha256'])
    d['audit'] = audit45.mutations(d, d['prereg_sha256'])
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp)/'pending'
        for _ in range(2):
            snapshot()
            d.update(decide(d, seal()))
            d['receipt_sha256'] = audit45.authenticate(d)
            atomic(pending, d)
            audit45.replay(audit45.read_receipt(pending), seal())
            check_rss(gpu, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if not gpu or now()-START <= 280 or d['gates']['KG-6'] == 'KILL':
                break
        os.replace(pending, path)


def main():
    args = parse()
    initial = seal()
    path = ROOT/('verification/CPU_SMOKE.json' if args.smoke else 'gpu/STAGE1_VERDICT.json')
    path.parent.mkdir(exist_ok=True)
    if not args.smoke:
        path.touch(exist_ok=False)
        deadline = threading.Timer(max(.01, 299.-(time.perf_counter()-START)), os._exit, [124])
        deadline.daemon = True
        deadline.start()
    d = dict(prereg_sha256=initial, device=args.device, smoke=args.smoke, phase='start',
             gates=dict.fromkeys(GATES, 'NOT_RUN'), verdict='INCOMPLETE')
    atomic(path, d)
    try:
        experiment(d, path)
    except Exception as exc:
        traceback.print_exc()
        d.update(verdict='INVALID', error=repr(exc), phase='invalid',
                 gates=dict.fromkeys(GATES, 'INVALID'), wall_s=time.perf_counter()-START)
        atomic(path, d)
    if not args.smoke:
        deadline.cancel()
    print(json.dumps(dict(path=str(path.relative_to(ROOT)), verdict=d['verdict'],
                          gates=d['gates']), sort_keys=True))
    return 2 if d['verdict'] == 'INVALID' else int(d['verdict'] == 'KILL')


if __name__ == '__main__':
    sys.exit(main())
