from streams47 import *
from ledger47 import event,Ledger,pack
from pressure47 import pressure
from legacy47 import load
import struct
def audit():
    seed=SEEDS[0];lens=obj(f'raw/streams{seed}.json');by=partitions(lens)
    capture=iter(load('raw/live.gz'));rows=[];stress=[]
    cache={s:r for s,r in zip(corpus(seed),struct.iter_unpack('<5q',Path(f'raw/streams{seed}.events').read_bytes()),strict=True)}
    for t in LENGTHS:
        tr=trial(seed,t,3)
        for b,seq,count in episodes(tr,lens,by):
            k,c,pin,ops,final=next(capture)
            check((k,c,pin)==(t,b,encoded_identity(seq,lens)[1]),'live')
            tab=Ledger();old=Ledger();diffs=actions=slots=inactive=argdiff=0
            for s,(r,op) in zip(seq,ops,strict=True):
                slot,out=tab.step(*event(r))
                check([slot,pack(out)]==op,'live transition')
                prev=cache[s]
                diffs+=int(list(prev)!=r)
                actions+=int(tuple(r[:3]+r[4:])!=prev[:3]+prev[4:])
                inactive+=int(r[4]!=prev[4] and not r[0] and not prev[0])
                argdiff+=int(tuple(r[:3])!=prev[:3])
                slots+=int(old.step(*event(prev))!=(slot,out))
            check(tab.packed().hex()==final,'live final')
            rows.append(dict(tokens=t,trial=3,seed=seed,condition=b,clauses=len(seq),raw_diffs=diffs,operand_gate_diffs=actions,inactive_gate=inactive,argument_diffs=argdiff,slot_read_diffs=slots,answer=out,pin=pin))
    check(next(capture,None) is None,'live size')
    for policy,(ops,final) in zip(['FIFO','SPAN','GATE'],load('raw/pressure.gz'),strict=True):
        tables=bytearray();rejections=writes=deletes=reads=diffs=0
        for i,group in enumerate(ops):
            tab=Ledger(policy)
            for ev,pair in zip(pressure(i),group,strict=True):
                slot,out=tab.step(*event(ev))
                diffs+=int([slot,pack(out)]!=pair)
                rejections+=int(slot==-1);writes+=int(slot>=0);deletes+=int(slot<=-6);reads+=int(slot==-2)
            tables+=tab.packed()
        check(len(ops)==32 and tables.hex()==final,'capacity replay')
        stress.append(dict(policy=policy,streams=32,steps=32*512,rejections=rejections,writes=writes,deletes=deletes,reads=reads,diffs=diffs))
    return dict(LIVE=rows,PRESSURE=stress)
