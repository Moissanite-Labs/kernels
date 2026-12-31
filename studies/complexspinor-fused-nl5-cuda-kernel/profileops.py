"""CUPTI device trace for an actual cached byte. No profiling in measured serving."""
import torch
from decode import prompts,check_online
from design import SEEDS
from experiment import calibrated,save
from fused import Fused
from inference import load,tensor,release
from models import SDPBackend,sdpa_kernel,require
from online import Online
from precision import tile_64

def sample(net,heads,prefix,b,arm,term):
    ids=tensor(prefix[:b])
    cache=net.allocate(b,8223)
    g=None if arm=='C' else (Fused if arm=='fused' else Online)(net,heads['nl5'])
    for i in range(0,b,4):
        x=ids[i:i+4,:-1]
        part=[tuple(z[i:i+4] for z in layer) for layer in cache]
        h=net(x,part)
        if g:
            g.prime(net,x,h)
    if g:
        g.finish()
    state=[z for layer in cache for z in layer]+(g.state if g else [])
    snapshots=[x.clone() for x in state]
    def reset():
        for x,y in zip(state,snapshots):
            x.copy_(y)
    x=ids[:,-1:] if term else torch.full_like(ids[:,-1:],97)
    def step():
        h=net(x,cache,8191)
        logits=net.head(h)
        if g:
            logits,_,_=g.step(x,h,logits)
        return logits.argmax(-1)
    eager=step()
    reset()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        out=step()
    reset()
    graph.replay()
    require(torch.equal(out,eager),'profile graph')
    events=[]
    activity=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]
    # Use eager correlation IDs only for the ATen mapping. For graphs
    # retain the device kernel list, including memory copies, in launch order.
    reset()
    with torch.profiler.profile(activities=activity) as p:
        step()
        torch.cuda.synchronize()
    aten=[[e.key,e.count,round(e.self_device_time_total*1000)] for e in p.key_averages()
          if e.key.startswith('aten::') and e.self_device_time_total>0]
    for j in range(8):
        reset()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=activity) as prof:
            graph.replay()
            torch.cuda.synchronize()
        kernels=[[e.name,round(e.time_range.elapsed_us()*1000)] for e in prof.events()
                 if e.device_type==torch.autograd.DeviceType.CUDA]
        events.append(kernels)
    print('sample',arm,b,term,len(aten),len(events[0]),sum(z[1] for z in events[0]))
    return dict(arm=arm,b=b,term=term,aten=aten,replays=events)

@torch.no_grad()
def run(stage,plan,board):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        seed=SEEDS[0]
        test=prompts(seed,plan)
        net,heads,_=load(seed,'C',plan,['nl5'])
        tile_64(net,['qkv'])
        out=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for b in (1,128):
                for arm in ('C','unfused','fused'):
                    for term in (False,True):
                        out.append(sample(net,heads,test,b,arm,term))
            for mode in ('base','cal'):
                r=heads['nl5'] if mode=='base' else calibrated(seed,heads['nl5'])
                print(mode,check_online(net,r,seed,Fused)['mismatches'])
        save('profile',out)
