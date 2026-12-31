"""Exercise the extended CUDA reader without precomputing its table or word features."""
import torch
import numpy as np
from models import require
import memory
import prose
from design import SEEDS,TASKS,LONG,generate,names,split,sha
from inference import load,parse,tensor,release
from experiment import calibrated,save
from fused import Fused

@torch.no_grad()
def run(stage,plan,board):
    vocab=names(plan)
    pool=prose.pool(split(plan,'test'))
    data=[]
    for seed in SEEDS:
        net,heads,_=load(seed,'C',plan,['nl5'])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for t in LONG:
                examples=[next(generate(seed,t,k,pool,vocab))[0] for k in TASKS]
                # Add seven neutral feedback bytes so an answer can fully drain.
                raw=np.stack([np.frombuffer(x+b'       ','u1') for x in examples])
                ids=tensor(raw)
                h=net(ids)
                for arm in ('base','cal','prose'):
                    if arm!='base':
                        calibrated(seed,heads['nl5'],arm)
                    ev=parse(net,heads,ids,h,max_hops=4)['nl5']
                    expected=np.zeros((2,len(ids),ids.size(1)),dtype='u1')
                    for j,row in enumerate(ev):
                        for i,x,r,y in row:
                            expected[1,j,i]=1 if y else 2
                        for i,v in memory.patches(memory.replay(row)[1],ids.size(1)).items():
                            expected[0,j,i]=v
                    g=Fused(net,heads['nl5'],4)
                    # Empty table and zero history, including at the first byte.
                    g.state=[torch.zeros(len(ids),31,256,device='cuda'),
                             torch.zeros(len(ids),141,dtype=torch.int64,device='cuda')]
                    g.state[1][:,72:104]=-1
                    hs=h.transpose(0,1).contiguous()
                    result=torch.empty(ids.size(1),2,len(ids),device='cuda',dtype=torch.long)
                    for i in range(ids.size(1)):
                        v=hs[i,:,None,:]
                        _,copy,op=g.step(ids[:,i:i+1],v,v)
                        result[i].copy_(torch.cat((copy,op),1).T)
                    actual=result.permute(1,2,0).byte().cpu().numpy()
                    rec=dict(seed=seed,t=t,arm=arm,positions=ids.numel(),pin=sha(raw.tobytes()),
                             expected=sha(expected.tobytes()),actual=sha(actual.tobytes()),
                             copy=int((actual[0]!=expected[0]).sum()),action=int((actual[1]!=expected[1]).sum()),
                             four=list(map(int,actual[0,3,t-1:t+6])))
                    print(seed,t,arm,rec['copy'],rec['action'],rec['four'])
                    data.append(rec)
                del h,hs,v,g,net,heads
                net,heads,_=load(seed,'C',plan,['nl5'])
        del net,heads
        release()
    save('streaming',data)
