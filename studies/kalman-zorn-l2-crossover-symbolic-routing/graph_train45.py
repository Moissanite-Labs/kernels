"""Rebuild the sealed graph-specific weights from scratch. CPU only."""
import json
import os
from pathlib import Path
from random import Random
import resource
import sys
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

from door30_data import require, tensorize, digest
from training40 import fit
from braid40 import ADJ, ROPE, MIX, convert
from graph_cases45 import TRAIN, prompts
from graph_router45 import Trigger, features, RANK


class CPU:
    gpu, device, tokens = False, 'cpu', 0

    def check(self):
        require(not torch.cuda.is_initialized(), 'unexpected GPU access')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 2**21, 'CPU RSS limit')


def fit_head(model, data, run):
    # Training augmentation changes only intent or replaces the prefix with prose.
    texts = [e.tokens for e in data]+[e.negative for e in data]+[e.prose for e in data]
    x = torch.cat([features(model, part)[0] for part in tensorize(texts).long().split(24)])
    n = len(data)
    targets = torch.tensor([e.order for e in data]*2).flatten()
    labels = (torch.arange(3*n) < n).float()
    torch.random.default_generator.manual_seed(45019)
    head = Trigger()
    opt = torch.optim.AdamW(head.parameters(), lr=.015)
    for step in range(300):
        opt.zero_grad(set_to_none=True)
        logit, fields = head(x)
        bce = F.binary_cross_entropy_with_logits(logit, labels)
        ptr = F.cross_entropy(fields[:2*n].reshape(-1, 4), targets)
        (bce+ptr).backward()
        opt.step()
        if step % 10 == 0:
            run.check()
    with torch.no_grad():
        scores, fields = head(x)
        hist = dict(seed=45019, rank=RANK, steps=300, last_bce=bce.item(), last_ce=ptr.item(),
                    triggers=3*n, correct_triggers=int(((scores >= 0) == labels).sum()),
                    arguments=8*n, correct_arguments=int(
                        (fields[:2*n].argmax(-1).flatten() == targets).sum()))
    return head.eval(), hist


def build(dest):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run = CPU()
    dest.mkdir(parents=True)
    data = prompts(TRAIN, 192, 100)
    Random(45010).shuffle(data)
    x = tensorize([e.tokens for e in data]).long().view(100, 14, 192)
    y = torch.tensor([e.label for e in data]).view(100, 14)
    result = dict(seed=TRAIN, length=192, positives=len(data),
                  shuffled_sha256=digest(b''.join(e.tokens for e in data)),
                  torch=str(torch.__version__), models={})
    for name in (ROPE, ADJ, 'trigger'):
        if name == 'trigger':
            model, hist = fit_head(observer, data, run)
        else:
            model, hist = fit(run, name, 4511, [(x, y)], terminal=True)
            if name == ADJ:
                observer = convert(model, MIX)[0]
        payload = torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy().astype('<f4').tobytes()
        (dest / f'{name}.f32').write_bytes(payload)
        result['models'][name] = dict(sha256=digest(payload), params=len(payload)//4, history=hist)
        run.check()
        print(name, result['models'][name], file=sys.stderr, flush=True)
    (dest / 'training.json').write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    require(len(sys.argv) == 2, 'supply a fresh output directory')
    build(Path(sys.argv[1]))
