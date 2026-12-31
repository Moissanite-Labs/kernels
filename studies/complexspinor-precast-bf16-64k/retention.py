"""Replay both grids with all historical controls and paired calibration."""
from copy import deepcopy
import numpy as np
import torch
from models import require,digest,sdpa_kernel,SDPBackend
from inference import load,parse,tensor,release
from storage import save,calibrated,recipes
from lock import verify_lock
from precast import install
from design import split,SEEDS,sha
from router import MODES
import lengths
import evaluate
import memory
import prose
import retrieval
import stimuli

def retrieval_cell(nets,heads,seed,t,d,task,pool):
    pairs=list(lengths.generate(seed,t,d,task,pool))
    records=[]
    heads={k:r for k,r in heads.items() if task=='passive' or k in (*MODES,'cal')}
    for i in range(0,len(pairs),16):
        batch=pairs[i:i+16]
        ids=tensor(np.stack([np.frombuffer(x,'u1') for x,_ in batch]))
        group=[dict(pin=m['pin'],out={},ev={},trace={}) for _,m in batch]
        for arm,net in nets.items():
            cache=net.allocate(len(batch),t+7)
            h=net(ids,cache)
            spans={arm:['']*len(batch)}
            if arm=='C':
                trace={}
                tables=parse(net,heads,ids,h,tapes=trace)
                for mode in (*heads,'shuffle','first','cal_shuffle','cal_first'):
                    source=mode if mode in heads else 'cal' if mode.startswith('cal_') else 'nl5'
                    spans[mode]=[]
                    for j,(row,events) in enumerate(zip(group,tables[source])):
                        if mode in heads and (mode in ('nl5','cal') or mode not in MODES):
                            row['ev'][mode]=events
                            row['trace'][mode]=trace[mode][j]
                        rng=seed*10**6+t*100+prose.SUITES.index(task)*1000+i+j
                        reads=memory.replay(events,first=mode.endswith('first'),
                                            shuffle=rng if mode.endswith('shuffle') else None)[1]
                        spans[mode].append(reads.get(t-1,''))
            out=retrieval.rollout(net,cache,h,t,sum(spans.values(),[]))
            for j,key in enumerate(spans):
                for row,y in zip(group,out[j*len(batch):(j+1)*len(batch)]):
                    row['out'][key]=y
            del h,cache
        records.extend(group)
    cuts={k:[retrieval.causal(nets['C'],{'nl5':heads[k]},x,d,i)
             for i,(x,m) in enumerate(pairs[:8])] for k in ('nl5','cal') if k in heads}
    print(seed,t,task,[sum(bytes.fromhex(r['out'][k]).startswith(m['target'].encode())
                           for r,(_,m) in zip(records,pairs)) for k in ('nl5','cal') if k in heads])
    return dict(t=t,suite=task,rows=records,cuts=cuts)

@torch.no_grad()
def run(stage,plan,board):
    winner=verify_lock()
    data={k:split(plan,k) for k in ('train','validation','test')}
    pool=prose.pool(data['test'])
    for seed in SEEDS:
        nets={}
        src={}
        for arm in 'AC':
            nets[arm],heads,src[arm]=load(seed,arm,plan,MODES if arm=='C' else [])
            install(nets[arm])
        for name in recipes():
            heads['cal' if name==winner else name]=calibrated(seed,heads['nl5'],name)
        _,windows=stimuli.wiki(seed,8192,plan,plan['expected_corpus']['sizes'],data)
        pin=sha(windows['test'].tobytes())
        require(pin==plan['expected_corpus']['windows'][f'8192/{seed}']['test'],'windows')
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            # On a correct phase trajectory every byte <32. Neither head
            # can have an alphabetic operand up to and including the first miss.
            phase={arm:evaluate.sample(n,heads if arm=='C' else {}) for arm,n in nets.items()}
            wiki={mode:evaluate.wiki(nets['A' if mode=='A' else 'C'],
                      {} if mode=='A' else {'nl5':heads[mode]},windows['test'])
                  for mode in ['A','nl5','cal',*[x for x in recipes() if x!=winner]]}
            print(seed,{k:r['exact'] for k,r in phase.items()},
                  {k:sum(len(r.get('events',[])) for r in v) for k,v in wiki.items()})
            save('E'+str(seed),dict(seed=seed,pin=pin,wiki=wiki,phase=phase))
            cells=[]
            for t,d in plan['distances']:
                for task in prose.SUITES:
                    cells.append(retrieval_cell(nets,heads,seed,t,d,task,pool))
            require(all(digest(nets[a])==src[a]['core'] for a in nets),'core')
            save('N'+str(seed),dict(seed=seed,src=src,cal=digest(heads['cal']),heads={k:digest(r) for k,r in heads.items()},cells=cells))
        del nets,heads
        release()
