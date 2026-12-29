"""Auxiliary CPU fit at exactly m=1024, independent of the live speed probe."""
import os
import sys
import json
import resource
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from runtime import Run, now
from data import require, corpus, lm_stream
from braid import structured, expanded, convert, RANKQ, RANK, relative
from training import fit, bpb


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run = Run(False, now())
    train, val, _ = corpus()
    val = val.long()
    batches = lm_stream(train, 12303, 192, 8)
    model, hist = fit(run, RANK, 2303, [(batches[:,:,:-1], batches[:,:,1:])],
                      model=structured(2303,'cpu'))
    with torch.no_grad():
        packed, proof = convert(model,RANKQ)
        x = val[:1,:1024]
        orig = model(x)
        data = dict(train=hist, conversion=proof, pre_lut_logit_rel=relative(expanded(model)(x),orig),
                    post_lut_logit_rel=relative(packed(x),orig),
                    scores={arm:{n:bpb(run,m,val,n) for n in (128,512,1024)}
                            for arm,m in ((RANK,model),(RANKQ,packed))})
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(rss < 2**21 and not torch.cuda.is_initialized(), 'resource failure')
    print(json.dumps(dict(cpu_pilot=data, rss_kib=rss), indent=2, sort_keys=True, allow_nan=False))
