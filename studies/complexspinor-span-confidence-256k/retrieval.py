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


def causal(net,heads,raw,distance,index):
    text=raw+b' A sunny day followed.'
    offset=[len(raw)-1, len(raw)-1-distance,len(raw)//2,len(raw)-1][index%4]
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


