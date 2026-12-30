"""Post-lock evaluations. Every terminal clause is scored even when parsing fails."""
import struct
import numpy as np,torch
from pathlib import Path
from features import last,eval_weights
from inference import load,tensor,release
from design import SEEDS,sha
from precast import install
from lock import verify_lock
from models import require
from validate import freeze
from storage import save
from clauses import examples
from splits import pools
from fused import Reader,unpack

def asfloat(v):return struct.unpack('f',struct.pack('i',v))[0]

@torch.no_grad()
def run(stage,plan,board):
    q,_=pools(plan)
    for seed in SEEDS:
        delta=verify_lock(seed)
        net,heads,src=load(seed,'C',plan,['nl5'])
        extra=install(net)
        head=heads['nl5']
        before=freeze(net,head)
        weights=[torch.from_numpy(np.fromfile(f'raw/{k}{seed}.f32',dtype='<f4')) for k in ('linear','mlp')]
        for part in ('id','ood'):
            data=list(examples(part,q[part]))
            rows=[];trace=[];allx=[]
            for j in range(0,len(data),128):
                group=data[j:j+128]
                raw=np.stack([np.frombuffer(t,'u1') for t,m in group])
                ids=tensor(raw)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    h=net(ids).contiguous()
                x,z,n,v,projection,ref,lo=last(head,raw,h,True)
                x=x.cpu()
                allx.append(x)
                scores=[eval_weights(x,w).tolist() for w in weights]
                tags,act=head.decide(z,n,ids[:,-1])
                g=Reader(head,len(group),'EPIGATE-SPAN-32',delta)
                tape,ops=g.scan(ids,h,True)
                old=Reader(head,len(group),'SPANCONF-32',delta)
                native,aux=old.scan(ids,h,True)
                ends=tape[:,-1].tolist();op=ops[:,-1].tolist()
                actions=native[:,-1,1].tolist();baseops=aux[:,-1].tolist()
                log=z.tolist();tags=tags.tolist();act=act.tolist()
                for i,(text,m) in enumerate(group):
                    typ=ends[i][2]//2
                    ev=unpack(op[i][:5]) if typ else None
                    if typ:require(ev[:4]==unpack(baseops[i])[:4],'native operands')
                    require(typ==actions[i],'native action')
                    # Independent pointer comparison for all structurally valid writes.
                    import re
                    words=re.findall('[a-zA-Z]+',text[lo[i]:-1].decode())[-24:]
                    a=tags[i][:len(words)]
                    ent=lambda t:words[a.index(t)]
                    rel=[t-3 for t in a if t>=3]
                    ptr=[ent(1),rel,ent(2)] if a.count(1)==a.count(2)==len(rel)==1 and max(len(ent(1)),len(ent(2)))<=7 and act[i]==1 else None
                    cuda=asfloat(op[i][5]) if typ==1 else None
                    rows.append([sha(text),scores[0][i],scores[1][i],ptr,ev,ends[i][1],cuda])
                    if typ==1 and (j+i)%8==0:
                        trace.append([j+i,log[i][:len(words)]])
            Path(f'raw/{part}{seed}.f32').write_bytes(torch.cat(allx).numpy().tobytes())
            require(before==freeze(net,head),'frozen')
            save(part+str(seed),dict(before=before,rows=rows,trace=trace))
            print(seed,part,len(rows),len(trace),sum(r[5]==1 for r in rows),
                  'pointer diffs',sum(r[3]!=(r[4][:3] if r[4] and r[4][2] else None) for r in rows),
                  'filter diffs',sum((r[5]==1)!=(r[1+(delta['kind']=='mlp')]>=delta['threshold']) for r in rows if r[6]!=None))
        del net,heads,head,g,old,h,v,z,projection,ref,aux,ops,ids
        release()
