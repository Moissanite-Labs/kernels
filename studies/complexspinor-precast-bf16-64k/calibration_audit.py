"""Check both independent inputs and all eight trained recipes without numerical packages."""
from pathlib import Path
import hashlib
import random
from collections import Counter
from auditlib import check,read,packed,match,sha,pin,checkpoint,replay,bind_target
from design import SEEDS,split,REF
from storage import recipes
from lock import verify_lock
import samples,prose

def training(plan,seed,tables,pool,lexicon,train):
    info=read(REF/f'J{seed}.json')
    checkpoint(REF/f'router{seed}.npz',info['file'],info['heads'])
    for arm in 'AC':
        spec=plan['cores'][arm+str(seed)]
        checkpoint(REF/f'{arm}{seed}.npz',spec['file'],{'core':spec})
    source=plan['cores']['C'+str(seed)]['final']
    initial=info['heads']['nl5']['final']
    expected={'nl5':initial}
    pins=[sha(b''.join(x for x,_ in samples.episodes(seed,pool,lexicon,d))) for d in (0,1)]
    ordinary=sha(b''.join(x for x,_ in samples.ordinary(seed,pool)))
    draws=set()
    for name in recipes():
        row=read(f'raw/fit-{name}-{seed}.json')
        check(row['seed']==seed and row['arm']==name and row['params']==19689 and row['initial']==initial and
            row['core']==row['core_after']==source and row['gradients']==0 and row['pos']==12288 and
            row['neg']>4096 and row['synthetic_neg']==4096 and len(row['losses'])==768 and
            all(0<x<100 for x in row['losses']),'matched calibration')
        check(row['episodes']==pins[int(name[-1])] and row['ordinary']==ordinary and row['train']==sha(train),'training inputs')
        checkpoint(f'weights/{name}-{seed}.npz',row['file'],{'core':row})
        draws.add(row['draws'])
        expected[name]=row['final']
        tables['TRAIN'].append({k:v for k,v in row.items() if k!='losses'})
    check(len(draws)==1 and len(set(pins))==2,'common draws')
    return expected

def validation(plan,tables):
    winner=verify_lock()
    decision=read('LOCK.json')['decision']
    train=split(plan,'train')
    pool=prose.pool(train,exclude=prose.TRAIN)
    lexicon=samples.lex(train)
    val=split(plan,'validation')
    vp=prose.pool(val,exclude=prose.TRAIN)
    stats={k:Counter() for k in ['nl5',*recipes()]}
    sources={}
    for seed in SEEDS:
        expected=training(plan,seed,tables,pool,lexicon,train)
        v=packed('V'+str(seed))
        check(v['heads']==expected and v['core']==plan['cores']['C'+str(seed)]['final'] and
              v['seed']==seed and v['validation']==sha(val),'validation bindings')
        sources[seed]={**expected,'cal':expected[winner]}
        check(len(v['wiki'])==(len(val)+8191)//8192,'val coverage')
        for i,w in enumerate(v['wiki']):
            b=val[i*8192:(i+1)*8192]
            match(b,w['pin'],'validation bytes')
            for k,c in stats.items():
                for j,x,r,y in w['ev'][k]:
                    check(b[j] in b'.!?\n','commit')
                    c['writes' if y else 'queries']+=1
        vocab=samples.validation_names(seed,val)
        check(len(v['cells'])==8,'validation tasks')
        for cell,(t,task,rows) in zip(v['cells'],samples.validation(seed,vp,vocab)):
            check((cell['t'],cell['task'],len(cell['rows']))==(t,task,64),'val size')
            for row,(_,meta) in zip(cell['rows'],rows):
                check(row['pin']==meta['pin'] and row['target']==meta['target'],'validation ground truth')
                bind_target(meta['gold'],t,row['target'])
                for k,c in stats.items():
                    hit=int(replay(row['ev'][k]).get(t-1)==row['target'])
                    c['passive' if task=='passive' else 'multi']+=hit
                    c[task+str(t)]+=hit
    order=[]
    for k,c in stats.items():
        check(all(c[field]==n for field,n in decision['stats'][k].items()),'validation replay')
        allowed=k!='nl5' and not k.startswith('w0')
        gap=3*max(0,96*384-100*c['passive'])+max(0,97*1152-100*c['multi'])
        if allowed:
            order.append((gap,c['writes'],-c['passive'],-c['multi'],int(k[1:-2]),int(k[-1]),k))
        tables['VALIDATION'].append(dict(arm=k,eligible=int(allowed),passes=int(allowed and gap==0),
            locked=int(k==winner),positions=3*len(val),**{j:c[j] for j in ('writes','queries','passive4096','passive8192','passive','two4096','two8192','three4096','three8192','four4096','four8192','multi')}))
    check(min(order)[-1]==winner and decision['qualified']==(min(order)[0]==0),'selection rank')
    return sources

def windows(plan,seed):
    raw=split(plan,'test')
    rng=random.Random(1000*seed+8192)
    for k,n in [('train',128),('validation',32),('test',64)]:
        starts=[rng.randrange(plan['expected_corpus']['sizes'][k]-8192) for _ in range(n)]
    rows=[raw[i:i+8193] for i in starts]
    match(b''.join(rows),plan['expected_corpus']['windows'][f'8192/{seed}']['test'],'test windows')
    return rows
