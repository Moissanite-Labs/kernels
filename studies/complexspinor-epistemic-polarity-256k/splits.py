"""Pre-fit quarantine uses only normalized corpus membership, never test prompts."""
import re,json,itertools
from pathlib import Path
from storage import check,filehash
from clauses import cues,vocabulary,forms
from design import sha,split
import prose
PARTS=('train','validation','id','ood')
def signed(items):
    return sha(json.dumps(sorted(items),separators=(',',':')).encode())
def pools(plan):
    check(filehash('clauses.py')==plan['clauses'],'frame seal')
    a,b,c=[prose.pool(split(plan,k)) for k in ('train','validation','test')]
    def flat(p):return {v for group in p.values() for v in group}
    va,te=flat(b),flat(c)
    tr=flat(a)-va
    overlap=[sorted(sha(s.encode()) for s in p&te) for p in (tr,va)]
    check(list(map(len,overlap))==[4,1],'legacy quarantine')
    banned=set.union(*(cues(k) for k in PARTS))
    names={x.lower() for k in PARTS for x in vocabulary(k)}
    pat=re.compile("[a-z]+")
    def clean(p,held,sub):
        d={}
        for n,v in p.items():
            group=[s for s in v if s not in held and not banned.intersection(pat.findall(s.lower())) and not names.intersection(pat.findall(s.lower())) and (sub==2 or int(sha(s.encode())[:2],16)%8==0 if sub else int(sha(s.encode())[:2],16)%8!=0)]
            if group:d[n]=group
        return d
    q=dict(train=clean(a,va|te,0),validation=clean(b,te,2),id=clean(a,va|te,1),ood=c)
    data={k:dict(names=set(vocabulary(k)),frames={s for _,_,s in forms(k)},cues=cues(k),prose=flat(q[k])) for k in PARTS}
    for k,d in data.items():
        for _,z,s in forms(k):
            if z!='-':check(z in re.findall('[a-z]+',s.lower()),'cue '+z)
        for l in PARTS:
            if l==k:continue
            for field,z in d.items():
                if {k,l}=={'train','id'} and field in ['cues','frames']:continue
                check(z.isdisjoint(data[l][field]),field+' overlap '+k+' '+l)
                if field=='cues':
                    check(not any(z.intersection(re.findall('[a-z]+',s.lower())) for s in data[l]['frames']),'cue text')
    return q,dict(excluded=overlap,sets={k:{f:[len(z),signed(z)] for f,z in d.items()} for k,d in data.items()})
if __name__=='__main__':
    from clauses import examples
    plan=json.loads(Path('PREREGISTRATION.json').read_bytes())
    q,s=pools(plan)
    print(s['excluded'])
    for k in PARTS[:2]:
        print(k,len(list(examples(k,q[k]))))
    Path('SPLITS.json').write_text(json.dumps(s,indent=2)+'\n')
