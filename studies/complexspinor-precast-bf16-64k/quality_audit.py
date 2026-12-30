"""Rebuild retrieval decisions, first-write and shuffled controls from independent event replay."""
from collections import Counter,defaultdict
import csv
from decimal import Decimal as D
import hashlib
import struct
from auditlib import (bind_target,check,sha,match,pin,read,packed,replay,cut,validate_detector,
                      phase,checkpoint,MODES,LENGTHS,DiscreteRandom)
import prose
import lengths
from storage import recipes
from lock import verify_lock
from design import REF,SEEDS,split

def wiki(seed,windows,tables,full=True):
    e=packed('E'+str(seed))
    ph={k:phase(e['phase'][k],k=='C') for k in 'AC'}
    w=e['wiki']
    check(e['seed']==seed and e['pin']==sha(b''.join(windows)) and len(w['A'])==64,'Wiki windows')
    records={k:v for k,v in w.items() if k!='A'}
    check(len(records)==9,'all factorial controls')
    a=sum(z['nll'] for z in w['A'])/64
    c=sum(z['nll'] for z in w['nl5'])/64
    for arm,rows in records.items():
        check(len(rows)==64,'window count')
        writes=queries=over=0
        for text,z,base in zip(windows,rows,w['nl5']):
            ev=z['events']
            validate_detector(text[:-1],z['detector'],ev)
            rd=replay(ev)
            nw=sum(bool(y) for _,_,_,y in ev)
            writes+=nw
            queries+=len(ev)-nw
            num=len({j+k for j,y in rd.items() for k in range(len(y)) if j+k<8192})
            over+=num
            check(z['reads']==[[k,v] for k,v in rd.items()] and z['overrides']==num,'wiki patches')
            check(0<z['nll']==base['nll']<100 and 0<z['aug']<100 and (num or z['nll']==z['aug']),'wiki nll')
        aug=sum(z['aug'] for z in rows)/64
        passed=(aug<a and abs(aug-c)<=D('0.005') and not over and ph['A']==0 and ph['C']==256)
        tables['WIKI'].append(dict(seed=seed,arm=arm,positions=64*8192,A=a,C=c,nll=aug,delta=aug-c,
             writes=writes,queries=queries,overrides=over,A_phase=ph['A'],phase=ph['C'],G3=int(passed)))

def decode_hex(h):
    s=bytes.fromhex(h)
    check(len(s)==7,'rollout length')
    return s

def inspect_answer(raw,meta,row,key,rng,cnt):
    out=row['out']
    ev=row['ev'][key]
    validate_detector(raw,row['trace'][key],ev)
    gold=meta['gold']
    facts={e[0] for e in gold[:-1]}
    cnt.update(total=1,off=sum(bool(y) and j not in facts for j,x,c,y in ev),
               parsed=sum(e in ev for e in gold[:-1]),queries=int(gold[-1] in ev))
    for kind in ('hit','first','shuffle'):
        stream=decode_hex(out[key if kind=='hit' else ('cal_' if key=='cal' else '')+kind])
        rd=replay(ev,first=kind=='first',shuffle=rng if kind=='shuffle' else None)
        span=rd.get(len(raw)-1,'').encode()
        check(stream.startswith(span),'override')
        cnt[kind]+=int(stream.startswith(meta['target'].encode()))
        if kind=='first':
            cnt['stale']+=int(bool(meta['stale']) and stream.startswith(meta['stale'].encode()))
        if kind=='hit':
            result=span
    return result

def archive(plan,tables,sources,full=True):
    pool=prose.pool(split(plan,'test'))
    pins=[hashlib.sha256(),hashlib.sha256()]
    grid=defaultdict(Counter)
    winner=verify_lock()
    ancillary=[k for k in recipes() if k!=winner]
    serving={}
    with (REF/'PREDICTIONS.csv').open(newline='') as f:
        historical=list(csv.DictReader(f))
    n=0
    for seed in SEEDS:
        data=packed('N'+str(seed))
        check(data['seed']==seed and data['cal']==sources[seed]['cal'] and len(data['cells'])==15,'retrieval sources')
        check(all(data['heads'][k]==sources[seed][k] for k in ['nl5','cal',*ancillary]),'heads')
        for arm in 'AC':
            check(data['src'][arm]['core']==plan['cores'][arm+str(seed)]['final'],'core identity')
        check(data['src']['C']['heads']['nl5']==sources[seed]['nl5'],'head identity')
        service=[]
        for i,cell in enumerate(data['cells']):
            t,d=LENGTHS[i//5]
            task=prose.SUITES[i%5]
            arms={'nl5':(cell,'nl5'),'cal':(cell,'cal')}
            examples=list(lengths.generate(seed,t,d,task,pool))
            for mode,(z,key) in arms.items():
                check((z['t'],z['suite'],len(z['rows']),len(z['cuts'][key]))==(t,task,256,8),'grid')
                for a,record in enumerate(z['cuts'][key]):
                    raw,meta=examples[a]
                    c=cut(record,raw,meta['gold'],a)
                    tables['CAUSAL'].append(dict(seed=seed,T=t,task=task,arm=mode,index=a,
                                               **{k:c[k] for k in ('cut','exact','hit','changed')}))
                    grid[t,task,mode]['cuts']+=c['exact']
            prompts=[]
            for j,(raw,meta) in enumerate(examples):
                pins[t==2048].update(raw)
                archived=historical[n]
                n+=1
                check(archived['prompt_sha']==meta['pin'] and meta["target"]==archived["target"],"archive binding")
                bind_target(meta["gold"],t,meta["target"])
                rng=seed*10**6+t*100+(i%5)*1000+j
                control=cell['rows'][j]['out']
                for k in ['A','C',*MODES,'shuffle','first']:
                    # A different rollout matrix height can change trailing dense feedback.
                    a=decode_hex(control[k])
                    b=decode_hex(archived['greedy_'+k])
                    check(a.startswith(meta['target'].encode())==b.startswith(meta['target'].encode()),'archived score')
                item={'raw':raw}
                for mode,(z,key) in arms.items():
                    row=z['rows'][j]
                    check(row['pin']==meta['pin'],'prompt pin')
                    cnt=grid[t,task,mode]
                    span=inspect_answer(raw,meta,row,key,rng,cnt)
                    item[mode]=span
                    for k in ['A','C',*MODES[1:]]:
                        cnt[k]+=int(decode_hex(control[k]).startswith(meta['target'].encode()))
                if task=='passive':
                    for key in ancillary:
                        validate_detector(raw,cell['rows'][j]['trace'][key],cell['rows'][j]['ev'][key])
                        answer=decode_hex(control[key])
                        check(answer.startswith(replay(cell['rows'][j]['ev'][key]).get(t-1,'').encode()),'factorial span')
                        grid[t,task,key]['hit']+=int(answer.startswith(meta['target'].encode()))
                        grid[t,task,key]['total']+=1
                if t==8192 and j<32:
                    prompts.append(item)
            if prompts:
                service.append(prompts)
        serving[seed]=[r for batch in zip(*service) for r in batch]
    check(n==len(historical)==11520 and [x.hexdigest() for x in pins]==[plan['nl']['corpus_sha256'],plan['short_sha256']],'archive digest')
    for (t,k,m),cnt in grid.items():
        check(cnt['total']==768,'pooled count')
        if k=='passive':
            tables['PASSIVE'].append(dict(T=t,arm=m,hit=cnt['hit'],total=cnt['total']))
        if m in ancillary:
            continue
        passed=(cnt['hit']>=692 and cnt['A']==cnt['C']==0 and
                cnt['hit']-max(cnt['A'],cnt['C'])>=576 and cnt['shuffle']<=76 and cnt['cuts']==24)
        tables['ARCHIVE'].append(dict(T=t,task=k,arm=m,G2=int(passed),**cnt))
    return serving

def decisions(tables,heads):
    verdicts={}
    for m in heads:
        for grid in ((4096,8192),(2048,4096)):
            rows=[r for r in tables['ARCHIVE'] if r['arm']==m and r['T'] in grid]
            check(len(rows)==10,'grid size')
            controls={}
            def gain(k,multi=False):
                return sum(r['hit']-r[k] for r in rows if not multi or r['task'] in ('two','three'))
            for r in rows:
                name=str(r['T'])+'/'+r['task']
                controls['bare/'+name]=r['hit']>r['bare']
                if r['task'] in ('two','three','passive'):
                    controls['isolated/'+name]=r['hit']-r['isolated']>=77
                if r['task']=='overwrite':
                    controls['first/'+name]=r['first']<=115 and r['stale']>=653
            for arm in ('nl4','matched','combined'):
                controls[arm]=gain(arm)>0
            controls['window']=gain('window')>=0 or gain('window',True)>0
            check(len(controls)==22,'all controls')
            verdicts[m+'/'+str(grid[0])]=dict(cells=sum(r['G2'] for r in rows),controls=controls,
                **{k:sum(r[k] for r in rows) for k in ['hit','total','off','parsed','queries','cuts','local','matched','isolated','combined']})
    return verdicts
