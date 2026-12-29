"""Optional single-seed CPU development trial. Never feeds the GPU verdict."""
import json
import os
from pathlib import Path
import sys
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import tasks
from data import corpus, lm_stream, require
from meter import Run
from models import ADJ, NO_ADJ


def pilot(case):
    run = Run(False,0)
    if case == 'lm':
        seed = tasks.LM_SEEDS[0]
        train,val,_ = corpus()
        batches = lm_stream(train,seed+10000,tasks.LM_STEPS,16)
        stages = [(batches[:,:,:-1],batches[:,:,1:])]
        model,hist = tasks.fit(run,ADJ,seed,stages)
        bpb = {str(n):tasks.bpb(run,model,val.long(),n) for n in tasks.EVAL}
        return dict(seed=seed,arm=ADJ,train=hist,bpb=bpb)
    seed = tasks.WORD_SEEDS[0]
    group, arm = ('S4',NO_ADJ) if case == 'no_adj' else (case,ADJ)
    require(group in tasks.GROUPS, 'unknown pilot')
    words = tasks.S4Words() if group == 'S4' else tasks.TetraWords()
    stages = [words.train(seed+10000+100*j,steps,n,64,'cpu')
              for j,(n,steps) in enumerate(tasks.CURRICULUM)]
    model,hist = tasks.fit(run,arm,seed,stages,group)
    scores = {str(n):tasks.score_words(run,model,*words.test(seed+20000+10*n,n,'cpu'))
              for n in tasks.LONG}
    return dict(seed=seed,group=group,arm=arm,train=hist,scores=scores)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = pilot(sys.argv[1])
    require(not torch.cuda.is_initialized(), 'CUDA initialized')
    print(json.dumps(dict(status='CPU_DEVELOPMENT_ONLY', **result),
                     sort_keys=True, indent=2, allow_nan=False))
