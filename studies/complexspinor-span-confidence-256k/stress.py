"""Controlled interventions and actual frozen-text detector stress."""
import struct
import numpy as np
import torch
from design import names,SEEDS,sha
from inference import load,tensor,release
from memory import pack
from precast import install
from models import digest,require
from challenges import challenges,overflow,probes,distractors
from lock import verify_lock
from fused import Reader,extract
from storage import save

def force(head,events,k,delta,keep=False):
    g=Reader(head,1,k,delta)
    triples=[[4*pack(x)+c[0],pack(y),struct.unpack('i',struct.pack('f',s))[0]] for _,x,c,y,s in events]
    slots=g.force(triples,keep)
    return dict(slots=slots,table=g.tables()[0])

@torch.no_grad()
def run(stage,plan,board):
    vocab=names(plan)
    arms=plan['arms'][2:]
    data=[]
    for seed in SEEDS:
        delta=verify_lock(seed)
        net,heads,src=load(seed,'C',plan,['nl5'])
        extra=install(net)
        r=heads['nl5']
        def detect(texts,k):
            x=tensor(np.stack([np.frombuffer(z,'u1') for z in texts]))
            with torch.autocast('cuda',dtype=torch.bfloat16):
                h=net(x).contiguous()
            g=Reader(r,len(x),k,delta)
            tape,ops=g.scan(x,h,True)
            events=[[] for _ in texts]
            extract(tape,ops,events)
            return [dict(events=e,table=t,pin=sha(z),last=byte) for e,t,z,byte in
                    zip(events,g.tables(),texts,tape[:,-1,0].tolist())]
        probe={kind:{k:force(r,ev,k,delta) for k in arms}|{'keep':force(r,ev,'SPANCONF-32',delta,True)} for kind,ev in probes(vocab)}
        text=[x for x,_ in challenges(seed,vocab)]
        pairs={k:detect(text,k) for k in arms}
        near={k:detect([v[0] for v in distractors(seed,vocab)],k) for k in arms}
        overflow_rows=[]
        for n in (40,48):
            blob,facts=overflow(seed,n,vocab)
            for k in arms:
                overflow_rows.append(dict(n=n,arm=k,forced=force(r,facts,k,delta),real=detect([blob],k)[0]))
        require(digest(net)==src['core'] and digest(r)==src['heads']['nl5'],'core')
        data.append(dict(seed=seed,src=src,extra=extra,pairs=pairs,near=near,probes=probe,overflow=overflow_rows))
        print(seed,[len(z['table']) for z in pairs[arms[0]]].count(1),[len(x['real']['table']) for x in overflow_rows])
        del r,heads,net
        release()
    save('stress',data)
