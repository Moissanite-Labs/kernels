from bank55 import *
from engine55 import *
from fit_utils import supervision,optimize

@torch.no_grad()
def hidden(enc,rows):
    texts=[v[-1] for v in rows];es=enc.encode(texts)
    k=max(len(spans(s)) for s in texts)
    x=torch.empty(len(texts),6,k+1,enc.d,dtype=torch.bfloat16,device='cuda')
    ms=[]
    for i in range(0,len(texts),96):
        ids,idx,m,_=prep(texts[i:i+96],es[i:i+96],count=k)
        x[i:i+96]=enc.embed(cuda(ids),cuda(idx));ms.append(cuda(m))
    return x,torch.cat(ms)
def fit(enc,seed):
    td=training(seed);vd=development(seed)
    key=enc.kind+str(seed)
    plan=obj('PREREGISTRATION.json')['quarantine']['banks']
    for part,rows in [('train',td),('validation',vd)]:
        check(audit(rows)==plan[str(seed)+part],'development data')
    x,m=hidden(enc,td)
    n=sum(bool(row[3]) for row in td)
    y=cuda([LABEL[KINDS.index(row[0])] for row in td[:n]])
    mask=m[:,:,2]>0
    start=time.time_ns();heads={}
    for k,cls in [('mix',Gate)]:
        torch.manual_seed(seed);net=cls(enc.d).cuda()
        net.adapt(x[:n],mask[:n])
        optimize(net,n,8,.002,lambda i:F.cross_entropy(net(x[i],mask[i]),y[i]))
        heads[k]=net
    if enc.kind=='instruct':
        torch.manual_seed(seed+1)
        ptr=Pointer(enc.d).cuda()
        ptr.adapt(x,mask)
        joint,tags,intent=supervision([(a,b,s) for k,a,r,b,s in td],m.size(1))
        k=m.size(1);dst=(joint-1)%k
        def objective(i):
            j,t,w,roles=ptr(x[i],m[i])
            candidates=(tags[i]==1)&(joint[i,None]>0)
            role_label=(torch.arange(k,device='cuda')==dst[i,None]).long()
            aux=F.cross_entropy(roles.transpose(1,2),role_label.masked_fill(~candidates,-100))
            cost=F.cross_entropy(j,joint[i],reduction='none')
            return (cost*(1+2*(joint[i]>0))).mean()+2*F.cross_entropy(t.transpose(1,2),tags[i])+F.cross_entropy(w,intent[i])+aux
        optimize(ptr,len(x),12,.001,objective)
        heads['ptr']=ptr
    del x,m,mask
    # Train the two binary classifiers independently. Temporal supervision is A/R only.
    pairs=list(auxiliary(seed))
    check(audit(pairs)==plan[str(seed)+'pairs'],'auxiliary bank')
    x,m=hidden(enc,td[:n]+pairs)
    label=torch.cat([y,cuda(Y*(len(pairs)//8))])
    mask=m[:,:,2]>0
    for name in ['fact','time']:
        torch.manual_seed(seed+2+int(name=='time'))
        net=Binary(enc.d).cuda()
        ix=torch.arange(len(label),device='cuda') if name=='fact' else torch.where(label!=1)[0]
        target=(label==(1 if name=='fact' else 2)).long()
        net.adapt(x[ix],mask[ix])
        optimize(net,len(ix),8,.002,lambda i:F.cross_entropy(net(x[ix[i]],mask[ix[i]]),target[ix[i]]))
        heads[name]=net
    del x,m,mask
    state={k:{name:w.cpu() for name,w in net.state_dict().items()} for k,net in heads.items()}
    torch.save(state,'raw/'+key+'.pt')
    with torch.no_grad():
        ss=[r[-1] for r in vd]
        if enc.kind=='base':ss=ss[:384]
        data=stage1(enc,heads,batches(ss,enc.encode(ss)),len(ss))
        if enc.kind=='base':
            ref=obj('raw/instruct'+str(seed)+'.val.json')['stage']
            data=[(ref[i][0],l,h) for i,(_,l,h) in enumerate(data)]
    enc.fits.append(dict(seed=seed,start=start,end=time.time_ns(),sha=digest('raw/'+key+'.pt')))
    print('fit complete',key)
    return heads,dict(stage=data)
from semantic58 import *
def run(stage,board,label):
    check(quarantine(True)==obj('PREREGISTRATION.json')['quarantine'],'quarantine')
    enc=Frozen(stage,label)
    for seed in SEEDS:
        heads,d=fit(enc,seed)
        with torch.no_grad():
            ptr=[v[0] for v in d['stage'][:384]]
            texts=[anonymize(r[-1],operand(p)) if operand(p)[2] else '' for p,r in zip(ptr,validation(seed),strict=True)]
            unique=sorted(set(texts)-{''})
            prompts={arm:dict(zip(unique,semantic(enc,unique,arm),strict=True)) for arm in (ONLY,VER)}
            dump('raw/dev'+str(seed)+'.json',dict(ptr=ptr,prompts=prompts))
        del heads,d
        gc.collect();torch.cuda.empty_cache()
    enc.finish()
    del enc.net,enc
