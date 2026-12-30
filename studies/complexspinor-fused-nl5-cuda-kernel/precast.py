"""Diagnostic only. Reuse the identical BF16 operands; never timed as a serving arm."""
import torch
from torch.nn import functional as F
from decode import prompts
from design import SEEDS,sha
from experiment import save
from inference import load,tensor,release
from models import digest
from precision import tile_64

def memoize(net):
    count=0
    for layer in net.modules():
        if isinstance(layer,torch.nn.Linear):
            w=layer.weight.detach().bfloat16()
            b=layer.bias.detach().bfloat16()
            count+=w.nbytes+b.nbytes
            def apply(x,w=w,b=b):
                return F.linear(x,w,b)
            layer.forward=apply
    return count

def record(seed,b,ids,plan,use_cache):
    net,_,src=load(seed,'C',plan)
    cache=net.allocate(b,8223)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,b,4):
            net(ids[i:min(b,i+4),:-1],[(z[i:i+4],) for z, in cache])
    extra=memoize(net) if use_cache else 0
    tile_64(net,['qkv'])
    initial=[z.clone() for z, in cache]
    def reset():
        for (z,),old in zip(cache,initial):
            z.copy_(old)
    def block():
        x=ids[:b,-1:]
        hidden=[]
        logits=[]
        for pos in range(8191,8223):
            h=net(x,cache,pos)
            hidden.append(h)
            z=net.head(h)
            logits.append(z)
            x=z.argmax(-1)
        return torch.cat(hidden,1),torch.cat(logits,1)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        block()
        reset()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            h,z=block()
        reset()
        graph.replay()
        pairs=[]
        for _ in range(16):
            a=torch.cuda.Event(enable_timing=True)
            c=torch.cuda.Event(enable_timing=True)
            reset()
            a.record()
            graph.replay()
            c.record()
            pairs.append((a,c))
        torch.cuda.synchronize()
        timings=[round(a.elapsed_time(c)*10**6) for a,c in pairs]
        def pin(x):
            return sha(x.view(torch.uint8).cpu().numpy().tobytes())
        return dict(seed=seed,B=b,reuse=int(use_cache),core=digest(net),original=src['core'],bytes=extra,
                    hidden=pin(h),logits=pin(z),state=[pin(v) for v, in cache],ns=timings)

@torch.no_grad()
def run(stage,plan,board):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    rows=[]
    with torch.cuda.stream(stream):
        for seed in SEEDS:
            ids=tensor(prompts(seed,plan))
            for b in (1,128):
                for reuse in (False,True):
                    rows.append(record(seed,b,ids,plan,reuse))
                    release()
                print(seed,b,[k for k in ('hidden','logits','state') if rows[-1][k]!=rows[-2][k]])
    save('precast',rows)
