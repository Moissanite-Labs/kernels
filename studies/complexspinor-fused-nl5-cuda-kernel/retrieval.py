"""Matched zero-shot evaluation. Labels are used only after parser inference."""
import hashlib
import numpy as np
import torch

from models import sdpa_kernel,SDPBackend
from inference import tensor,load,corpus,parse,inject,release
from router import MODES
import prose
import lengths
import memory
import stimuli

CONDITIONS=('C',*MODES,'shuffle','first')


def rollout(net,cache,h,t,spans):
    b=len(h)
    n=len(spans)//b
    copies=tensor(np.array([list(s.encode().ljust(7,b'\0')) for s in spans]))
    if n>1:
        cache=[(s.repeat(n,1,1),) for s, in cache]
    logits=net.head(h[:,-1:]).float().repeat(n,1,1)
    vocab=torch.arange(256,device='cuda')
    generated=[]
    for i in range(7):
        v=copies[:,i:i+1,None]
        logits=torch.where(v>0,32.*(v==vocab),logits)
        byte=logits.argmax(-1)
        generated.append(byte)
        state=net(byte,cache,t+i)
        logits=net.head(state).float()
    return [r.tobytes().hex() for r in torch.cat(generated,1).byte().cpu().numpy()]


def causal(net,heads,raw,gold,index):
    text=raw+b' A sunny day followed.'
    offset=[len(raw)-1, gold[0][0],len(raw)//2,len(raw)-1][index%4]
    alt=text[:offset+1]+bytes(32+(v-32+31)%95 for v in text[offset+1:])
    ids=tensor(np.array([list(text),list(alt)]))
    h=net(ids)
    logits=net.head(h).float()
    events=parse(net,heads,ids,h)['nl5']
    reads=[memory.replay(row)[1] for row in events]
    result=dict(cut=offset,size=len(text),diff=sum(a!=b for a,b in zip(text,alt)),
                original=stimuli.pin(text),changed=stimuli.pin(alt),hit=offset in reads[0])
    for k,z in [('dense',logits),('graph',inject(logits,reads))]:
        pair=z[:,:offset+1].contiguous()
        result[k]=dict(max_abs=float((pair[0]-pair[1]).abs().max()),
                       hashes=[stimuli.pin(y.cpu().numpy()) for y in pair])
    return result


def test_cell(nets,heads,seed,t,d,suite,pool):
    examples=list(lengths.generate(seed,t,d,suite,pool))
    meta=[row for _,row in examples]
    raw=np.frombuffer(b''.join(x for x,_ in examples),'u1').reshape(-1,t).copy()
    for arm in 'AC':
        net=nets[arm]
        for start in range(0,len(examples),16):
            ids=tensor(raw[start:start+16])
            rows=meta[start:start+len(ids)]
            cache=net.allocate(len(ids),t+7)
            h=net(ids,cache)
            if arm=='A':
                for r,y in zip(rows,rollout(net,cache,h,t,['']*len(ids))):
                    r['out']={'A':y}
            else:
                detector={}
                events=parse(net,heads,ids,h,tapes=detector)
                spans={k:[] for k in CONDITIONS}
                for i,r in enumerate(rows):
                    r['detector']={mode:detector[mode][i] for mode in MODES}
                    r['events']={mode:events[mode][i] for mode in MODES}
                    r['rng']=seed*10**6+t*100+prose.SUITES.index(suite)*1000+start+i
                    r['copy']={}
                    for k in CONDITIONS:
                        ev=r['events'].get(k,r['events']['nl5'])
                        if k=='C':
                            ev=[]
                        _,reads=memory.replay(ev,first=k=='first',shuffle=r['rng'] if k=='shuffle' else None)
                        copy=reads.get(t-1,'')
                        r['copy'][k]=copy
                        spans[k].append(copy)
                pred=rollout(net,cache,h,t,sum(spans.values(),[]))
                for j,k in enumerate(CONDITIONS):
                    for row,y in zip(rows,pred[j*len(ids):(j+1)*len(ids)]):
                        row['out'][k]=y
            del cache,h
    cuts=[causal(nets['C'],{'nl5':heads['nl5']},examples[i][0],meta[i]['gold'],i)
          for i in range(8)]
    counts={k:sum(bytes.fromhex(row['out'][k]).startswith(row['target'].encode()) for row in meta)
            for k in meta[0]['out']}
    print('zero shot',seed,t,suite,counts,flush=True)
    return dict(t=t,d=d,suite=suite,rows=meta,cuts=cuts)


@torch.no_grad()
def run(name,plan,board):
    seed=int(name[1:])
    pool=prose.pool(corpus(plan)['test'])
    sources={}
    nets={}
    for arm in 'AC':
        nets[arm],heads,sources[arm]=load(seed,arm,plan,MODES if arm=='C' else [])
    cells=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for t,d in plan['distances']:
            for suite in prose.SUITES:
                cells.append(board.measure(f'{t}/{suite}',256*t,
                             lambda:test_cell(nets,heads,seed,t,d,suite,pool)))
                release()
    return dict(seed=seed,sources=sources,cells=cells)
