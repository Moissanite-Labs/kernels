"""Full-prefix serving with one static 32-step CUDA graph per cell."""
import gc
import json
from pathlib import Path
import numpy as np
import torch
import stimuli
from models import Model,dataset,digest,require
from online import Online

def release():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()

def weights(seed,arm,plan):
    base='A' if arm=='A' else 'C'
    net=Model(base,plan['banks'])
    with np.load(f'weights/{base}{seed}.npz') as weights:
        for k,v in net.named_parameters():
            v.copy_(torch.from_numpy(weights[k]))
    h=digest(net)
    require(h==json.loads(Path(f'raw/W{seed}.json').read_text())['arms'][base]['final'],'weight transport')
    return net.cuda().eval(),h

def prompts(seed,plan):
    corpus=dataset(plan)
    _,data=stimuli.wiki(seed,8192,plan,{k:len(v) for k,v in corpus.items()},corpus)
    return data['test'][:,:8192]

def prime(net,cache,ids):
    for i in range(0,len(ids),4):
        part=[tuple(z[:,i:i+4] if z.ndim==5 else z[i:i+4] for z in layer) for layer in cache]
        net(ids[i:i+4,:-1],part)

def host_prefix(net,test):
    ids=torch.from_numpy(test[:1].astype('i8')).cuda()
    cache=net.allocate(1,8191)
    prime(net,cache,ids)
    return [layer[0].cpu() for layer in cache]

def measure(seed,arm,b,net,test,board,status,host=None):
    status['stage']='allocate'
    raw=test[np.arange(b)%len(test)] if host is None else np.repeat(test[:1],b,0)
    cache=net.allocate(b,8223)
    ids=torch.from_numpy(raw.astype('i8')).cuda()
    buffers=[z for layer in cache for z in layer]
    cache_bytes=sum(z.nbytes for z in buffers)
    status['stage']='prefill'
    if host is None:
        prime(net,cache,ids)
    else:
        for z,src in zip(buffers,host):
            z[:,:1,:,:8191].copy_(src)
            z[:,1:,:,:8191].copy_(z[:,:1,:,:8191].expand(-1,b-1,-1,-1,-1))
    g=Online(seed,raw[:,:-1]) if arm=='C+G' else None
    aux=sum(z.nbytes for z in g.state) if g else 0
    resettable=[z for z in buffers if z.ndim==3]+(g.state if g else [])
    snap=[z.clone() for z in resettable]
    def reset():
        for z,s in zip(resettable,snap):
            z.copy_(s)
    def block():
        x=ids[:,-1:]
        stream=[]
        for pos in range(8191,8223):
            nxt=net.head(net(x,cache,pos)).argmax(-1)
            if g is not None:
                v,_=g.step(x,pos)
                nxt=torch.where(v>=0,v,nxt)
            x=nxt
            stream.append(x)
        return torch.cat(stream,1)
    status['stage']='eager'
    eager=block().byte().cpu().numpy()
    reset()
    graph=torch.cuda.CUDAGraph()
    status['stage']='capture'
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        tokens=block()
    status['stage']='replay'
    reset()
    graph.replay()
    torch.cuda.synchronize()
    warm=tokens.byte().cpu().numpy()
    if board is not None:
        board.measure(f'{arm}/{b}',b*32,graph.replay,reset)
    peak=torch.cuda.max_memory_allocated()
    last=tokens.byte().cpu().numpy()
    require(np.array_equal(eager,warm) and np.array_equal(warm,last),'replay divergence')
    return dict(batch=b,arm=arm,peak=peak,reserved=torch.cuda.max_memory_reserved(),
                cache=cache_bytes,aux=aux,stream=last.tobytes().hex(),
                eager=stimuli.pin(eager),warm=stimuli.pin(warm),prefix=stimuli.pin(raw))

def probe(seed,arm,b,net,test,board,host=None):
    status={}
    try:
        answer=measure(seed,arm,b,net,test,board,status,host)
    except torch.cuda.OutOfMemoryError as exc:
        answer=dict(batch=b,arm=arm,oom=status['stage'],reason=str(exc).split('.')[0],
                    allocated=torch.cuda.memory_allocated())
    release()
    print(arm,b,answer.get('oom','OK'),answer.get('peak',0)/2**20)
    return answer
