"""Final joint models, paired raw WikiText and exact phase trajectories."""
import base64
import zlib

import torch
from torch.nn import functional as F

from models import sdpa_kernel,SDPBackend,require
from inference import tensor,load,corpus,parse,inject,release
import stimuli
import memory


def wiki(net,heads,windows):
    rows=[]
    for sample in windows:
        x=tensor(sample[None])
        ids=x[:,:-1]
        h=net(ids)
        logits=net.head(h).float()
        def nll(z):
            return F.cross_entropy(z[0],x[0,1:]).item()
        row=dict(nll=nll(logits))
        if heads:
            tapes={}
            events=parse(net,heads,ids,h,tapes=tapes)['nl5'][0]
            row['detector']=tapes['nl5'][0]
            _,reads=memory.replay(events)
            patched=inject(logits,[reads])
            row.update(events=events,reads=[[j,y] for j,y in reads.items()],
                       overrides=len(memory.patches(reads,8192)),aug=nll(patched))
        rows.append(row)
    return rows


def sample(net,heads):
    raw=stimuli.phase_grid(4096)
    grid=tensor(raw)
    cache=net.allocate(256,4096)
    net(grid[:,:1],cache)
    x=grid[:,1:2]
    stream=[]
    # Exact-trajectory scoring: until a row's first error there can be
    # no completed alphabetic word, hence no possible write or read.
    require(int(raw.max())<32,'phase domain')
    for pos in range(1,4096):
        x=net.head(net(x,cache,pos)).argmax(-1)
        stream.append(x)
        if pos%256==0 and not (torch.cat(stream,1)==grid[:,2:pos+2]).all(1).any().item():
            break
    pred=torch.cat(stream,1)
    exact=int((pred==grid[:,2:pred.size(1)+2]).all(1).sum())
    buf=pred.byte().cpu().numpy().tobytes()
    return dict(exact=exact,aug=exact if heads else None,generated=len(stream),
                rollout=base64.b64encode(zlib.compress(buf,9)).decode())


@torch.no_grad()
def run(name,plan,board):
    seed=int(name[1:])
    _,data=stimuli.wiki(seed,8192,plan,plan['expected_corpus']['sizes'],corpus(plan))
    windows=data['test']
    pin=stimuli.pin(windows)
    require(pin==plan['expected_corpus']['windows'][f'8192/{seed}']['test'],'wiki pin')
    out={}
    del data
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for arm in 'AC':
            net,heads,source=load(seed,arm,plan,['nl5'] if arm=='C' else [])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                info=dict(source=source)
                if arm in 'AC':
                    info['wiki']=board.measure(arm+'/wiki',64*8192,lambda:wiki(net,heads,windows))
                    print('nll',seed,arm,sum(x['nll'] for x in info['wiki'])/64)
                info['phase']=board.measure(arm+'/phase',256*4095,lambda:sample(net,heads))
                board.spans[arm+'/phase']['tokens']=256*info['phase']['generated']
                print('phase',seed,arm,info['phase']['exact'])
            out[arm]=info
            del net,heads
            release()
    return dict(seed=seed,pin=pin,arms=out)
