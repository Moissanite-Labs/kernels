"""Reconstruct identities, disjointness and validation experiments using the stdlib."""
from pathlib import Path
import ast,gzip,json,hashlib,math,zipfile,struct
from collections import Counter
from design import REF,SEEDS,sha,split,names,LONG
import devdata,prose
from lock import verify_lock,selection
from storage import filehash,check,read

OLD=Path('../prior_priority_eviction_128k')
def signed(items):
    return sha(('\n'.join(sorted(items))+'\n').encode())
def signatures(seed,core):
    # Rebuild the concatenated FP32 checksums straight from the transport.
    result={'core':core}
    with zipfile.ZipFile(REF/f'router{seed}.npz') as z:
        frozen=b''
        for layer,suffixes in [('W_mem',['weight']),('local',['weight','bias']),('refine',['weight','bias']),
                                 ('pointer',['weight','bias']),('event',['0.weight','0.bias','2.weight','2.bias'])]:
            raw=b''
            for suffix in suffixes:
                b=z.read('nl5/'+layer+'.'+suffix+'.npy')
                check(b[:8]==b'\x93NUMPY\x01\x00' and b"'<f4'" in b[:128],'dtype')
                raw+=b[10+int.from_bytes(b[8:10],'little'):]
            result[layer]=sha(raw)
            if layer!='event':frozen+=raw
        check(len(frozen)==19270*4 and len(raw)==419*4,'prefix count')
        result.update(prefix=sha(frozen),nl5=sha(frozen+raw))
    return result

class Context:
    def __init__(self):
        self.plan=p=json.loads(Path('PREREGISTRATION.json').read_bytes())
        self.arms=p['arms']
        self.readers=self.arms[2:]
        self.lock=verify_lock()
        self.delta={s:verify_lock(s) for s in SEEDS}
        self.expected={s:signatures(s,p['cores']['C'+str(s)]['final']) for s in SEEDS}
        self.dev=set()
        self.test=set()
        self.test_names=names(p)
    def model(self,data,seed,k):
        arm='A' if k==self.arms[0] else 'C'
        heads=dict(nl5=self.expected[seed]['nl5']) if k in self.readers else {}
        check(data['src']==dict(core=self.plan['cores'][arm+str(seed)]['final'],heads=heads)
              and data['extra']==4340224,'model provenance')
    def preflight(self):
        p=self.plan
        check(Path('PREREGISTRATION.sha256').read_text()==filehash('PREREGISTRATION.json')+'  PREREGISTRATION.json\n','preregistration')
        check(p['seeds']==list(SEEDS) and p['long']['lengths']==list(LONG) and p['long']['pairs']==[32]*4+[16]
            and p['brief']==filehash('BRIEF_SPANCONF_256K.md'),'design provenance')
        for name,digest in p['manifests'].items():
            parent=Path('..')/name
            check(filehash(parent/'SHA256SUMS')==digest,'parent manifest')
            pins=(parent/'SHA256SUMS').read_text().splitlines()
            check([line[66:]+': OK' for line in pins]==Path('raw/'+name+'.checks').read_text().splitlines(),'prior receipt')
            for line in pins:check(filehash(parent/line[66:])==line[:64],'parent '+line[66:])
        for name,v in p['inputs'].items():check(filehash(REF/name)==v,'transport')
        for seed in SEEDS:
            check(self.expected[seed]['nl5']==json.loads((REF/f'J{seed}.json').read_bytes())['heads']['nl5']['final'],'nl5')
        opened=json.loads(Path('TEST_OPEN.json').read_text())
        check(self.lock==dict(**selection(),locked_ns=self.lock['locked_ns']) and opened['lock']==filehash('LOCK.json'),'lock selection')
        check(p['registered_ns']<self.lock['locked_ns']<opened['opened_ns'],'chronology')
        for f in [*Path('.').glob('*.py'),*Path('snapshots').glob('*.py')]:
            check(not any(isinstance(n,ast.Assert) for n in ast.walk(ast.parse(f.read_bytes()))),'bare assert '+str(f))

def validate_inputs(ctx,tables):
    p=ctx.plan
    curves=[]
    v=selection(curves)
    tables['VALIDATION']=v['validation']
    tables['PR']=[dict(zip(('seed','name','score','tp','fp','precision','recall'),r)) for r in curves]
    pools=devdata.pools(p)
    sets=[{x for group in q.values() for x in group} for q in [*pools,prose.pool(split(p,'test'))]]
    ctx.shared=[s.encode() for s in sorted((sets[0]|sets[1])&sets[2])]
    check(sets[0].isdisjoint(sets[1]),'development prose split')
    test_names=set(ctx.test_names+prose.TEST)
    test_templates=set(prose.WRITES[1]+prose.REVERSED[1]+prose.QUESTIONS[1])
    for seed in SEEDS:
        data=read(f'V{seed}')
        fit=data['fit']
        from reference import verify_gate
        tables['VALIDATION_GATE'].append(dict(seed=seed,**verify_gate(data['rows'],fit['gate'],ctx.delta[seed])))
        check(data['before']==data['after']==ctx.expected[seed],'before/after')
        for name,digest in data['before'].items():
            tables['FREEZE'].append(dict(seed=seed,component=name,before=digest,after=data['after'][name]))
        curve=fit['curve']
        check([v[0] for v in curve]==list(range(5,curve[-1][0]+1,5)) and all(min(a,b)>0 for _,a,b in curve)
              and min(curve,key=lambda r:r[2])[0]==fit['chosen'] and curve[-1][0]==min(fit['chosen']+40,240),'early stop')
        for epoch,training,validation in curve:
            tables['FIT'].append(dict(seed=seed,epoch=epoch,train=training,validation=validation,chosen=int(fit['chosen']==epoch)))
        prev=set();vocab=set();templates=set()
        for i,group in enumerate(('train','validation')):
            words,groups=devdata.lexicon(seed,i)
            grammars=set(sum(groups,[]))
            check(not vocab.intersection(words) and not test_names.intersection(words) and not templates&grammars and not grammars&test_templates,'entity/template holdout')
            vocab.update(words);templates.update(grammars)
            x=list(devdata.dev(seed,i,pools[i]))
            pins=[sha(text) for text,_ in x]
            check(pins==data[group] and len(set(pins))==len(pins) and prev.isdisjoint(pins),'dev binding')
            prev.update(pins);ctx.dev.update(pins)
            shared=sorted(sets[i]&sets[2])
            shared_bytes=[s.encode() for s in shared]
            observed=sum(text.count(s) for text,_ in x for s in shared_bytes)
            rows=data['rows'] if i else read('Train'+str(seed))
            labels=Counter()
            last=(-1,-1);shared_candidates=0
            for r in rows:
                a,t,y,g,op,write=r[:6]
                text,gold=x[a]
                check(len(r)==37 and (a,t)>last and text[t] in b'.!?\n' and y==(1+int(t==4095) if t in gold else 0) and g in (0,1)
                    and write in (0,1) and op in (0,1,2) and all(math.isfinite(u) for u in r[6:]),'candidate provenance')
                check(r[6]==1 and r[7]==write and r[11:15]==[float(text[t]==c) for c in b'.!?\n'],'event features')
                labels[y]+=1; last=(a,t)
                for item in shared_bytes:
                    start=text.rfind(item,0,t+len(item)+1)
                    if start>=0 and start<=t<start+len(item):shared_candidates+=1
            check([labels[j] for j in range(3)]==fit['val_classes' if i else 'train_classes'],'class counts')
            tables['SPLITS'].append(dict(seed=seed,split=group,prompts=len(x),prompt_set_sha=signed(pins),
                 names_sha=signed(words),templates_sha=signed(grammars),name_overlap=0,template_overlap=0,sentences=len(sets[i]),
                 test_pool_shared=len(shared),shared_occurrences=observed,shared_candidates=shared_candidates,
                 none=labels[0],facts=labels[1],reads=labels[2]))
