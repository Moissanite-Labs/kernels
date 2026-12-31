"""Post-lock diagnostic. The trace adds stores only, no effect on primary outcomes."""
import ctypes as ct
from pathlib import Path
import numpy as np
import torch
from design import SEEDS,TASKS,LONG,generate,names,split,sha
from inference import load,tensor,release
from models import require,digest
from storage import save
from lock import verify_lock
from precast import install
from fused import Reader,unpack,lib,stream
import prose

@torch.no_grad()
def probe(net,head,raw,delta):
    diag=ct.CDLL(str(Path('build/instrument.so').resolve()))
    diag.scan.argtypes=lib.scan.argtypes
    b,t=raw.shape
    w=4096
    cache=net.allocate(b,w)
    g=Reader(head,b,'DEV-32')
    cg=Reader(head,b,'CONTGATE-32',delta)
    result=[[] for _ in raw]
    for start in range(0,t,w):
        x=tensor(raw[:,start:start+w].copy())
        h=net(x,cache,start).contiguous()
        tape=torch.empty((b,w,3),device='cuda',dtype=torch.uint8)
        ops=torch.empty((b,w,93),device='cuda',dtype=torch.long)
        rc=diag.scan(stream(),b,w,x.data_ptr(),h.data_ptr(),g.p.data_ptr(),g.hist.data_ptr(),g.meta.data_ptr(),
                     tape.data_ptr(),ops.data_ptr(),*g.extra)
        require(rc==0,'diagnostic launch')
        gate,cp=cg.scan(x,h,True)
        require(torch.equal(tape[:,:,2],gate[:,:,2]),'candidate identity')
        ii,jj=torch.nonzero(tape[:,:,2],as_tuple=True)
        for a,j,row,event,act,op in zip(ii.tolist(),jj.tolist(),ops[ii,jj].cpu().numpy(),cp[ii,jj].tolist(),tape[ii,jj,1].tolist(),gate[ii,jj,1].tolist()):
            v=row[5:].view('f4')
            n=int(v[31])
            require(1<=n<=24 and row[:3].tolist()==event[:3],'pointer operands')
            result[a].append([start+j,*unpack(event)[:4],act,op,v[:31].tolist(),v[32:32+6*n].tolist()])
        del x,h,ops,cp,tape,gate
    return result

@torch.no_grad()
def run(stage,plan,board):
    pool=prose.pool(split(plan,'test'))
    vocab=names(plan)
    for seed in SEEDS:
        net,heads,src=load(seed,'C',plan,['nl5'])
        extra=install(net)
        cells=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for t in LONG:
                test=[next(generate(seed+580000,t,task,pool,vocab))[0] for task in TASKS]
                rows=probe(net,heads['nl5'],np.stack([np.frombuffer(x,'u1') for x in test]),verify_lock(seed))
                cells.append(dict(t=t,pins=[sha(x) for x in test],rows=rows))
                print(seed,t,sum(map(len,rows)),flush=True)
        require(digest(net)==src['core'] and digest(heads['nl5'])==src['heads']['nl5'],'frozen')
        save('X'+str(seed),dict(seed=seed,src=src,extra=extra,cells=cells))
        del net,heads
        release()
