"""One preregistration development pilot. No device verdicts."""
import os
import sys
from pathlib import Path
import json
import resource
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from runtime import Run, now
from data import require, corpus
from quality import words, language

if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run = Run(False, now())
    if sys.argv[1:] == ['2T']:
        row = words(run, 811, pilot=True)
    elif sys.argv[1:] == ['LM']:
        train, val, _ = corpus()
        row = language(run, train, val.long(), 2303, pilot=True)[0]
    else:
        raise ValueError('use LM or 2T')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(rss < 2**21 and not torch.cuda.is_initialized(), 'resource failure')
    print(json.dumps(dict(cpu_pilot=row, rss_kib=rss), indent=2, sort_keys=True, allow_nan=False))
