from metrics47 import *
from collections import defaultdict
def pointer(s,row):
    spans=list(re.finditer('[a-zA-Z]+',s))[-24:]
    scores=list(zip(*[iter(row)]*6))[:len(spans)]
    tags=[r.index(max(r)) for r in scores]
    pair=[i for i,t in enumerate(tags) if t in (1,2)]
    if len(pair)==2:
        a,b=sorted(pair,key=lambda i:scores[i][2]-scores[i][1])
        tags[a]=1;tags[b]=2
    if tags.count(1)!=1:return None
    x=spans[tags.index(1)].group()
    y=spans[tags.index(2)].group() if 2 in tags else ''
    rs=[j-3 for j in reversed(tags) if j>2]
    if max(len(x),len(y))>7 or (tags.count(2),len(rs)) not in [(1,1),(0,1),(0,2),(0,3),(0,4)]:return None
    return x,rs,y
def evaluate():
    lock=obj('LOCK.json')
    tables=defaultdict(list)
    validation={(r['model'],int(r['seed']),r['variant'],int(r['layer'])):r for r in readcsv('VALIDATION.csv')}
    pool=defaultdict(list)
    for m in lock['models']:
        for seed in SEEDS:
            key=m+str(seed);pick=lock['choices'][key];tr=list(samples(seed,'train'))
            for part in ['id','ood']:
                rows=list(samples(seed,part))
                root='raw/'+key+'.'+part
                md=obj(root+'.json');lens=md['lens']
                check(md['inputs']==sha(json.dumps(rows).encode()) and len(lens)==len(rows) and 0<min(lens)<=max(lens)<=256,'test input')
                banks={'id':list(range(len(rows)))} if part=='id' else {'ood':[i for i,r in enumerate(rows) if r[3]<0],'matched':[i for i,r in enumerate(rows) if r[3]>=0]}
                k=kinds_of(rows)
                ptrs=[True]*len(rows)
                if m=='smol':
                    ptrs=[pointer(r[-1],u) for r,u in zip(rows,struct.iter_unpack('<144f',Path(root+'.ptr').read_bytes()),strict=True)]
                eligible=[int(bool(u and (m!='smol' or u[2]))) for u in ptrs]
                candidates={}
                for j,l,scores in unpack(root+'.logits',len(rows),DEPTH[m]):
                    v=validation[m,seed,ARMS[j],l]
                    t={z:float(v[z]) for z in ['a','d']}
                    ad=raw(scores)
                    chosen=(j,l)==(pick['variant'],pick['layer'])
                    if chosen:candidates['gate']=ad,pick
                    n=len(next(iter(banks.values())))
                    stats=metrics(k[:n],ad[:n],t)
                    tables['LAYERS'].append(dict(model=m,seed=seed,split=part,head=ARMS[j],layer=l,selected=int(chosen),
                        val_auc=v['auc'],val_fpr=v['fpr'],val_f1=v['f1'],**t,**stats))
                for b,scores in controls(tr,rows,lens).items():candidates[b]=raw(scores),pick['controls'][b]
                for split,idx in banks.items():
                    ks=[k[i] for i in idx]
                    es=[eligible[i] for i in idx]
                    for name,(ad,t) in candidates.items():
                        subset=[ad[i] for i in idx]
                        stats=metrics(ks,subset,t,es)
                        if m!='smol':stats.update(emitted='',emitted_fp='',conditional='')
                        tables['METRICS'].append(dict(model=m,seed=seed,split=split,method=name,**stats))
                        acts=decisions(ad,t)
                        pool[m,split,name].extend((k[i],acts[i],eligible[i]) for i in idx)
                        if split=='matched':
                            for g in range(192):
                                ii=idx[8*g:8*g+8]
                                check([rows[i][3] for i in ii]==[g]*8 and [k[i] for i in ii]==list(range(8)) and len({rows[i][4:7] for i in ii})==1,'minimal pairs')
                                nc=[len(rows[i][-1]) for i in ii];nt=[lens[i] for i in ii]
                                check(max(nc)-min(nc)<=2 and max(nt)-min(nt)<=2,'length')
                                ok=[int(acts[i]==LABEL[k[i]]) for i in ii]
                                tables['PAIRS'].append(dict(model=m,seed=seed,method=name,group=g,chars_min=min(nc),chars_max=max(nc),tokens_min=min(nt),tokens_max=max(nt),
                                     exact=int(all(ok)),plain_non=sum(ok[0]*ok[i] for i in [2,3,4,5]),contrast_non=sum(ok[1]*ok[i] for i in [2,3,4,5]),delete_update=ok[6]*ok[7],correct=sum(ok)))
                        if name!='gate':continue
                        for j,ids in itertools.groupby(idx,key=lambda i:rows[i][2]) if split!='matched' else [(j,[i for i in idx if rows[i][2]==j]) for j in sorted(set(rows[i][2] for i in idx))]:
                            ids=list(ids);r=rows[ids[0]];label=LABEL[k[ids[0]]]
                            c=Counter(acts[i] for i in ids)
                            wrong=[i for i in ids if acts[i]!=label]
                            i=min(wrong,key=lambda a:len(rows[a][-1])) if wrong else None
                            tables['BY_CUE'].append(dict(model=m,seed=seed,split=split,frame=j,kind=r[0],cue=r[1],n=len(ids),asserted=c[0],veto=c[1],deleted=c[2],
                                errors=len(wrong),native=sum(eligible[a] for a in ids) if m=='smol' else '',
                                exact_pointer=sum(ptrs[a]==(rows[a][4],[rows[a][5]],rows[a][6]) for a in ids) if m=='smol' else '',
                                counterexample=rows[i][-1] if wrong else '',action=['ASSERT','NON_ASSERT','RETRACT'][acts[i]] if wrong else ''))
                        for i in idx:
                            r=rows[i]
                            tables['PREDICTIONS'].append(dict(model=m,seed=seed,split=split,frame=r[2],pair=r[3],kind=r[0],cue=r[1],clause=r[-1],nt=lens[i],
                                score=ad[i][0],delete_score=ad[i][1],action=acts[i],label=LABEL[k[i]],operand=repr(ptrs[i]) if m=='smol' else ''))
    for (m,split,name),rows in pool.items():
        vs=[r for r in tables['METRICS'] if (r['model'],r['split'],r['method'])==(m,split,name)]
        k,a,e=zip(*rows)
        ad=[(1 if u==0 else -1,1 if u==2 else -1) for u in a]
        stats=metrics(list(k),ad,dict(a=0,d=0),e)
        for z in ['auc','auprc']:stats[z]=sum(r[z] for r in vs)/len(vs)
        if m!='smol':stats.update(emitted='',emitted_fp='',conditional='')
        tables['POOLED'].append(dict(model=m,split=split,method=name,**stats))
    return tables
if __name__=='__main__':
    for k,v in evaluate().items():table(k+'.csv',v)
