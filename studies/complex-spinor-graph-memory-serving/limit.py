import torch
from models import sdpa_kernel,SDPBackend
from serving import weights,prompts,host_prefix,release,probe

def run(name,plan,board):
    seed=int(name[1:])
    test=prompts(seed,plan)
    trials=[]
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(),torch.cuda.stream(s),sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        net,h=weights(seed,'A',plan)
        host=host_prefix(net,test)
        release()
        def attempt(b):
            row=probe(seed,'A',b,net,test,None,host)
            trials.append(row)
            return 'oom' not in row
        lo,hi=0,256
        if attempt(hi):
            lo,hi=hi,None
        else:
            while hi-lo>1:
                b=(lo+hi)//2
                if attempt(b):
                    lo=b
                else:
                    hi=b
    return dict(seed=seed,weight=h,last_ok=lo,first_oom=hi,trials=trials)
