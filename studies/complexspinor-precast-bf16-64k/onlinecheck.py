"""Independent unfused byte loop. No parser priming and no boundary skipping."""
import torch,numpy as np
from online import Online
from fused import Stream
from inference import load,parse,tensor,release
from design import SEEDS,LONG,TASKS,generate,names,split,sha
from streaming import decision_matrix
from storage import calibrated,save
from precast import install
from lock import verify_lock
import prose

def unfused(net,head,ids,h):
    b,t=ids.shape
    g=Online(net,head,4)
    def zeros(*size):
        return torch.zeros(*size,device='cuda',dtype=torch.long)
    g.state=[zeros(b,96),torch.zeros(b,95,256,device='cuda'),torch.zeros(b,7,256,device='cuda'),
             zeros(b,32).fill_(-1),zeros(b,32),zeros(b,1),zeros(b,1)]
    n=16
    x=zeros(b,n)
    z=torch.zeros(n,b,1,256,device='cuda')
    def block():
        items=[]
        for i in range(n):
            _,byte,event=g.step(x[:,i:i+1],z[i],z[i])
            items.append(torch.cat((byte,event),1))
        return torch.stack(items,1).byte()
    block()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        out=block()
    for k,v in enumerate(g.state):
        v.fill_(-1 if k==3 else 0)
    tape=torch.empty((b,t,2),dtype=torch.uint8,device='cuda')
    for j in range(0,t,n):
        width=min(n,t-j)
        x[:,:width].copy_(ids[:,j:j+width])
        z[:width,:,0].copy_(h[:,j:j+width].transpose(0,1))
        graph.replay()
        tape[:,j:j+width].copy_(out[:,:width])
    return tape.cpu().numpy()

def check(seed,t,plan,winner,pool,vocab):
    samples=[next(generate(seed+580000,t,k,pool,vocab))[0]+b' '*7 for k in TASKS]
    raw=np.stack([np.frombuffer(x,'u1') for x in samples])
    net,heads,_=load(seed,'C',plan,['nl5'])
    heads['cal']=calibrated(seed,heads['nl5'],winner)
    install(net)
    ids=tensor(raw)
    h=net(ids).contiguous()
    # Limit bulk pool allocations. The six online sequences stay continuous.
    results=[]
    for k,r in heads.items():
        bulk=[]
        for i in range(0,len(ids),2):
            bulk.extend(parse(net,{k:r},ids[i:i+2],h[i:i+2],max_hops=4)[k])
        expected=decision_matrix(bulk,t+7)
        g=Stream(net,r,len(ids))
        fs=[]
        for j in range(0,t+7,4096):
            fs.append(g.scan(ids[:,j:j+4096].contiguous(),h[:,j:j+4096].contiguous())[0])
        actual=torch.cat(fs,1).cpu().numpy()
        ref=unfused(net,r,ids,h)
        print(seed,t,k,(actual!=ref).sum(),(actual!=expected).sum(),flush=True)
        def encode(x):
            return dict(pin=sha(x.tobytes()),sparse=[[int(i),int(j),*x[i,j].tolist()] for i,j in zip(*np.nonzero(x.any(-1)))])
        results.append(dict(seed=seed,t=t,arm=k,inputs=sha(raw.tobytes()),fused=encode(actual),
                            online=encode(ref),bulk=encode(expected),events=bulk))
    return results

@torch.no_grad()
def run(stage,plan,board):
    pool=prose.pool(split(plan,'test'))
    vocab=names(plan)
    winner=verify_lock()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream),torch.autocast('cuda',dtype=torch.bfloat16):
        data=[]
        for seed in SEEDS:
            for t in LONG:
                data.extend(check(seed,t,plan,winner,pool,vocab))
                release()
        save('online',data)
