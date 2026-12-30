"""Fresh fused reader grids. Frozen non-reader controls pinned by prompt hash."""
import torch,numpy as np
import lengths,prose,memory,stimuli
from design import SEEDS,split
from inference import load,tensor,release
from retrieval import rollout
from fused import Reader,extract
from lock import verify_lock
from precast import install
from replay import replay,emitted
from models import require,digest
from storage import save

def causal(net,head,pairs,arms,delta):
    texts=[]
    cuts=[]
    for i,(x,m) in enumerate(pairs):
        pos=[len(x)-1,m['gold'][0][0],len(x)//2,len(x)-1][i%4]
        x+=b' A sunny day followed.'
        y=x[:pos+1]+bytes(32+(v-32+31)%95 for v in x[pos+1:])
        texts.extend([x,y])
        cuts.append(dict(offset=pos,inputs=[stimuli.pin(x),stimuli.pin(y)],outputs={}))
    ids=tensor(np.stack([np.frombuffer(x,'u1') for x in texts]))
    h=net(ids).contiguous()
    logits=net.head(h).float()
    for k in ['C-precast',*arms]:
        z=logits
        if k!='C-precast':
            g=Reader(head,len(texts),k,delta,3)
            v=g.scan(ids,h)[0][:,:,0].long().unsqueeze(2)
            z=torch.where(v>0,(v==torch.arange(256,device='cuda'))*32.,logits)
        cpu=z.cpu().numpy()
        for j,c in enumerate(cuts):
            a,b=cpu[j*2:j*2+2,:c['offset']+1]
            c['outputs'][k]=[stimuli.pin(a),stimuli.pin(b),float(np.abs(a-b).max())]
    return cuts

def cell(net,head,seed,t,d,task,pool,arms,delta):
    pairs=list(lengths.generate(seed,t,d,task,pool))
    records=[]
    for i in range(0,len(pairs),32):
        group=pairs[i:i+32]
        b=len(group)
        ids=tensor(np.stack([np.frombuffer(x,'u1') for x,m in group]))
        cache=net.allocate(b,t+7)
        h=net(ids,cache).contiguous()
        rows=[dict(pin=m['pin'],answers={}) for x,m in group]
        spans=[]
        for k in arms:
            g=Reader(head,b,k,delta,3)
            tape,ops=g.scan(ids,h,True)
            events=[[] for _ in group]
            extract(tape,ops,events)
            pending=g.meta[:,73].tolist()
            lead=tape[:,-1,0].tolist()
            values=[[],[],[]]
            for j,(ev,row) in enumerate(zip(events,rows)):
                row[k]=[e[:5] for e in ev]
                if k=='SPANCONF-32':
                    require([e[:4] for e in ev]==[e[:4] for e in row['FIFO-32']],'native operands')
                if k=='EPIGATE-SPAN-32':
                    native={e[0]:e for e in row['SPANCONF-32']}
                    require(all(native[e[0]]==e[:5] for e in ev),'residual filter')
                    require([e[:5] for e in ev if not e[3]]==[e for e in native.values() if not e[3]],'reads')
                table,reads,slots=replay(ev,k)
                require(slots==[e[5] for e in ev],'archive slots')
                span=((pending[j]<<8)|lead[j]).to_bytes(7,'little').rstrip(b'\0').decode('ascii')
                require(span==reads.get(t-1,''),'archive span')
                rng=seed*10**6+t*100+prose.SUITES.index(task)*1000+i+j
                values[0].append(span)
                values[1].append(replay(ev,k,first=True)[1].get(t-1,''))
                values[2].append(replay(ev,k,shuffle=rng)[1].get(t-1,''))
            spans.extend(sum(values,[]))
            del tape,ops,g
        answers=rollout(net,cache,h,t,spans)
        for j,row in enumerate(rows):
            for a,k in enumerate(arms):
                row['answers'][k]=[answers[b*(3*a+u)+j] for u in range(3)]
        records.extend(rows)
        del h,cache
    cuts=causal(net,head,pairs[:8],arms,delta)
    print(seed,t,task,[sum(bytes.fromhex(r['answers'][k][0]).startswith(m['target'].encode())
           for r,(_,m) in zip(records,pairs)) for k in arms],flush=True)
    return dict(t=t,task=task,rows=records,cuts=cuts)

@torch.no_grad()
def run(stage,plan,board):
    pool=prose.pool(split(plan,'test'))
    for seed in SEEDS:
        delta=verify_lock(seed)
        net,heads,src=load(seed,'C',plan,['nl5'])
        extra=install(net)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            cells=[cell(net,heads['nl5'],seed,t,d,task,pool,plan['arms'][2:],delta)
                   for t,d in plan['distances'] for task in prose.SUITES]
        require(digest(net)==src['core'] and digest(heads['nl5'])==src['heads']['nl5'],'core')
        save(f'G{seed}',dict(seed=seed,src=src,extra=extra,cells=cells))
        del net,heads
        release()
