"""Split reconstruction, intrinsic readability and conditional/end-to-end write rates."""
from collections import Counter,defaultdict
from pathlib import Path
import json,re,math,struct
from clauses import examples,forms,POS,vocabulary,keywords
from splits import pools,PARTS,signed
from policies import ARMS,EPI,keep
from design import SEEDS,sha
from lock import auc
from storage import check,read
from reference import score,features,mlp,weights,from_hidden
from changes import issues
from replay import replay,table
import prose

def corpus(ctx,tables):
    q,receipt=pools(ctx.plan)
    check(json.loads(Path('SPLITS.json').read_bytes())==receipt,'split receipt')
    prompts=set();sentences=set();data={}
    for part in PARTS:
        group=data[part]=list(examples(part,q[part]))
        pins=[sha(x) for x,m in group]
        texts={m[3] for x,m in group}
        check(len(group)==len(set(pins))==len(texts) and not prompts.intersection(pins) and not sentences&texts,'examples')
        check(set(vocabulary(part)).isdisjoint(ctx.test_names+prose.TEST),'name collision')
        prompts.update(pins);sentences.update(texts)
        (ctx.dev if part in PARTS[:2] else ctx.test).update(pins)
        tables['SPLITS'].append(dict(split=part,n=len(pins),prompt_sha=signed(pins),sentence_sha=signed(texts),
            **{f:count for f,(count,digest) in receipt['sets'][part].items()}))
    return data

def surface(data):
    """Exploratory add-one multinomial unigram diagnostic. OOV words are ignored."""
    count=[Counter(),Counter()]
    def bag(s):return re.findall('[a-z]+',s.lower())
    for _,m in data['train']:count[int(m[1] in POS)].update(bag(m[3]))
    vocab=set(count[0])|set(count[1])
    n=[sum(d.values())+len(vocab) for d in count]
    ratios={w:math.log((1+count[1][w])*n[0]/((1+count[0][w])*n[1])) for w in vocab}
    return lambda s:sum(ratios.get(w,0) for w in bag(s))

def validate_row(r,x,m,delta):
    pin,linear,mlp_score,ptr,ev,op,cuda=r
    check(pin==sha(x) and op in (0,1,2) and all(map(math.isfinite,[linear,mlp_score])),'row shape')
    native=ev is not None and bool(ev[2])
    check(native==(cuda is not None) and (ev is None or len(ev)==5 and math.isfinite(ev[3])),'event type')
    if native:
        check(ev[0] in m[3] and ev[2] in m[3] and len(ev[1])==1 and ev[1][0] in (0,1,2),'operands')
        check(math.isfinite(cuda) and (cuda>=delta['threshold'])==(op==1),'CUDA threshold')
    else:check(op==(2 if ev else 0),'read untouched')
    return native

def measures(ctx,tables,data,diagnostic=True):
    unigram=surface(data)
    counts=defaultdict(Counter);worst={}
    for seed in SEEDS:
        delta=ctx.delta[seed];mode=delta['kind'];cut=delta['threshold']
        d=read('V'+str(seed))
        check(d['before']==d['after']==ctx.expected[seed] and d['extra']==4340224,'frozen tensors')
        check(d['pins']==[[sha(x) for x,m in data[k]] for k in PARTS[:2]],'dev hashes')
        for key,value in d['before'].items():
            tables['FREEZE'].append(dict(seed=seed,component=key,before=value,after=d['after'][key]))
        for k,f in d['fit'].items():
            for epoch,l,v in f['curve']:tables['FIT'].append(dict(seed=seed,model=k,epoch=epoch,train=l,validation=v,best=int(epoch==f['epoch'])))
        sample=read('X'+str(seed))['sample'] if diagnostic else []
        for part in ('validation','id','ood'):
            items=data[part];y=[m[1] in POS for x,m in items]
            if part=='validation':
                rows=[[sha(x),a,b] for (x,m),a,b in zip(items,d['fit']['linear']['logit'],d['fit']['mlp']['logit'],strict=True)]
            else:
                res=read(part+str(seed))
                check(res['before']==ctx.expected[seed],'test freeze')
                rows=res['rows']
            inputs=Path(f'raw/{part}{seed}.f32').read_bytes()
            check(len(inputs)==len(items)*2560,'feature width')
            preds={k:[r[i] for r in rows] for i,k in enumerate(('linear','mlp'),1)}
            preds['keywords']=[int(not keywords(m[3])) for _,m in items]
            preds['unigram']=[unigram(m[3]) for _,m in items]
            preds['shorter']=[-len(m[3]) for _,m in items]
            for k,z in preds.items():
                v=delta['probes'].get(k)
                tau=v['threshold'] if v else 0.5 if k=='keywords' else 0.
                positive=sum(y)
                a=auc(y,z)
                if v and part=='validation':check(v['auc']==a,'validation AUC')
                tables['PROBES'].append(dict(seed=seed,split=part,model=k,chosen=int(k==mode),auc=a,threshold='' if k=='shorter' else tau,
                    positives=positive,negatives=len(y)-positive,tp='' if k=='shorter' else sum(t and s>=tau for t,s in zip(y,z)),
                    fp='' if k=='shorter' else sum(not t and s>=tau for t,s in zip(y,z))))
            errors=Counter();scalar_max=cuda_max=s5_max=0.
            for i,(r,(x,m)) in enumerate(zip(rows,items,strict=True)):
                s=preds[mode][i]
                check(r[0]==sha(x),'prompt digest')
                f=struct.unpack_from('<640f',inputs,i*2560)
                g=score(f,delta['weights'])
                check(math.isfinite(g) and abs(g-s)<.001,'scalar agreement')
                scalar_max=max(scalar_max,abs(g-s))
                errors['score_diffs']+=int((g>=cut)!=(s>=cut))
                if part=='validation':continue
                idx,kind,cue,sentence,a,rel,b=m
                native=validate_row(r,x,m,delta)
                ptr,ev,op,cuda=r[3:]
                errors['operand_diffs']+=int(ptr!=(ev[:3] if native else None))
                errors['filter_diffs']+=int((op==1)!=(native and s>=cut))
                if native:cuda_max=max(cuda_max,abs(s-cuda))
                exact=native and ev[:3]==[a,[rel],b]
                errors['native']+=int(native)
                for arm in ARMS:
                    accepted=native and keep(arm,delta['tau'],cut,b,ev[3],cuda,sentence)
                    rec=dict(n=1,native=int(native),exact_native=int(exact),write=int(accepted),exact=int(accepted and exact),
                             raw_pass=int(s>=cut) if arm.startswith('EPI') else int(not keywords(sentence)) if arm.startswith('KEY') else '')
                    if rec['raw_pass']=='':del rec['raw_pass']
                    for sid in (0,seed):
                        for group,j in [(kind,idx),(kind,-1),('positive' if y[i] else 'negative',-1)]:
                            counts[sid,part,arm,group,j].update(rec)
                fail='false_write' if (not y[i] and exact and op==1) else 'veto' if (y[i] and exact and op!=1) else 'extraction' if (y[i] and not exact) else ''
                if fail:
                    key=(seed,part,kind,fail)
                    cand=dict(seed=seed,split=part,kind=kind,error=fail,index=i,sentence=sentence,prompt=r[0],cue=cue,
                              source=a,relation=prose.REL[rel],dest=b,emitted=str(ev[:3] if op==1 else []),logit=s,threshold=cut)
                    if key not in worst or len(sentence)<len(worst[key]['sentence']):worst[key]=cand
            ntrace=nh=0;hmax=0.
            if part!='validation':
                for i,z in res['trace']:
                    x=items[i][0]
                    ptr,f,s5=features(x,255,sum(z,[]))
                    a=mlp(f[:9],*weights(seed))
                    errors['pointer_trace_diffs']+=int(ptr!=rows[i][4][:3] or a.index(max(a))!=1)
                    s5_max=max(s5_max,abs(s5[4]-rows[i][4][3]));ntrace+=1
                samples=[q for q in sample if q['part']==part]
                if diagnostic:check([q['i'] for q in samples]==[i for i,z in res['trace']][::12],'hidden sample')
                for q in samples:
                    i=q['i'];r=rows[i]
                    args,logit,op,s=from_hidden(seed,items[i][0],q,delta)
                    hmax=max(hmax,abs(logit-r[6]));nh+=1
                    errors['hidden_diffs']+=int(args!=r[4][:3] or op!=r[5] or bool(q['events'])!=bool(op) or bool(op) and args!=q['events'][0][1:4])
            tables['CPU_REFERENCE'].append(dict(seed=seed,split=part,n=len(items),trace=ntrace,hidden=nh,**errors,
                scalar_abs=round(scalar_max,8),cuda_abs=round(cuda_max,8),s5_abs=round(s5_max,8),hidden_abs=round(hmax,8)))
    tables['EXAMPLES'].extend(worst.values())
    for (sid,part,k,kind,index),z in sorted(counts.items()):
        r=dict(seed=sid,split=part,arm=k,kind=kind,**z,rate=z['write']/z['n'],exact_rate=z['exact']/z['n'],
               conditional=z['write']/z['native'] if z['native'] else '',exact_cond=z['exact']/z['exact_native'] if z['exact_native'] else '')
        if index<0:tables['DISCRIMINATION'].append(r)
        else:
            _,cue,s=forms(part)[index]
            tables['BY_CUE'].append(dict(**r,frame=index,cue=cue,template=s))

def update(ctx,tables):
    counts=defaultdict(Counter)
    for seed in SEEDS:
        d=read('X'+str(seed))
        ctx.model(d,seed,EPI)
        for (x,m),r in zip(issues(seed),d['updates'],strict=True):
            check(r['pin']==sha(x),'correction data')
            kind,cue,a,rel,y,z=m
            for arm in ('SPANCONF-32',EPI,'EXPLICIT'):
                state=r['SPANCONF-32' if arm=='EXPLICIT' else arm]
                ev=state['events']
                tab,reads,slots=replay(ev,EPI)
                check(slots==[e[5] for e in ev] and state['answer']==reads.get(255,'') and state['table']==table(tab,EPI),'correction replay')
                second=x.index(b'.',x.index(b'.')+1)
                initial=any(e[:4]==[x.index(b'.'),a,[rel],y] for e in ev)
                extracted=any(e[:4]==[second,a,[rel],z] for e in ev)
                query=any(e[:4]==[255,a,[rel],''] for e in ev)
                answer=state['answer']
                deleted=False
                if arm=='EXPLICIT':
                    # Oracle cue list for this diagnostic alone. Operands still from NL5.
                    store={}
                    for j,u,c,b,*_ in ev:
                        if not b:continue
                        start=x.rfind(b'.',0,j)+1
                        if re.search(rb'\b(formerly|used to be|no longer|ended)\b',x[start:j]):
                            if store.get((u,c[0]))==b:
                                del store[u,c[0]]
                                deleted=True
                        else:store[u,c[0]]=b
                    answer=store.get((a,rel),'') if query else ''
                correct=(not answer and initial and query and (deleted if arm=='EXPLICIT' else False)) if kind=='retraction' else (initial and query and answer==z)
                for sid in (0,seed):
                    counts[sid,arm,kind,cue].update(n=1,initial=int(initial),parsed=int(extracted),read=int(query),
                         abstain=int(not answer),stale=int(answer==y),exact=int(correct),supported=int(initial and query),delete=int(deleted))
    for (sid,arm,k,c),v in sorted(counts.items()):
        tables['UPDATES'].append(dict(seed=sid,arm=arm,kind=k,cue=c,**v))
