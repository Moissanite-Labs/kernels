"""Rebuild Door 45's frozen FP32 quality checkpoints, CPU only.

Run outside the timed harness. The optimizer and all curricula are inherited
from Door 40. Only the dense observer trains. No evaluation data enter fit().
"""
import json
import os
from pathlib import Path
import resource
import sys
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch
from door30_data import corpus, lm_stream, digest, require
from door30_groups import TetraWords
from door30_models import ADJ
from training40 import fit, LM_SEEDS, WORD_SEEDS, CURRICULUM


class CPU:
    gpu, device, tokens = False, 'cpu', 0

    def check(self):
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 2**21, 'host RSS cap')
        require(not torch.cuda.is_initialized(), 'unexpected CUDA initialization')


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run = CPU()
    train, _, meta = corpus()
    data = TetraWords()
    rows = {}
    for seed in (*LM_SEEDS, *WORD_SEEDS):
        if seed in LM_SEEDS:
            batches = lm_stream(train, seed+10000, 192, 16)
            stages = [(batches[:, :, :-1], batches[:, :, 1:])]
            group = False
        else:
            stages = [data.train(seed+10000+100*j, k, n, 64, 'cpu')
                      for j, (n, k) in enumerate(CURRICULUM)]
            group = '2T'
        model, hist = fit(run, ADJ, seed, stages, group)
        # Parameter order from fresh(). No pickle, optimizer, labels or eval items.
        payload = torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy().astype('<f4').tobytes()
        (out / f'{seed}.f32').write_bytes(payload)
        rows[str(seed)] = dict(task=group or 'LM', train=hist, sha256=digest(payload),
                               n_parameters=len(payload)//4)
        run.check()
        print(seed, rows[str(seed)]['sha256'], file=sys.stderr, flush=True)
    result = dict(data=meta, models=rows, torch=str(torch.__version__), train_tokens=run.tokens)
    (out / 'training.json').write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n')


if __name__ == '__main__':
    require(len(sys.argv) == 2, 'specify a fresh output directory')
    dest = Path(sys.argv[1])
    require(not dest.exists(), 'refusing to replace existing quality weights')
    build(dest)
