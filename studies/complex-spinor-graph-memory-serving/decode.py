import torch
from models import sdpa_kernel,SDPBackend
from serving import weights,prompts,release,probe
import online

def run(name,plan,board):
    seed=int(name[1:])
    test=prompts(seed,plan)
    cells=[]
    digests={}
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(),torch.cuda.stream(s),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        checks=online.check(seed)
        print('online validation',checks)
        release()
        for i,b in enumerate(plan['batches']):
            order=['A','C','C+G']
            j=(i+plan['seeds'].index(seed))%3
            for arm in order[j:]+order[:j]:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    net,digests[arm]=weights(seed,arm,plan)
                    cells.append(probe(seed,arm,b,net,test,board))
                del net
                release()
    return dict(seed=seed,weights=digests,checks=checks,cells=cells)
