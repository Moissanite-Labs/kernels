"""Locked validation selection, exact tie handling, no test inputs."""
import json,sys,time,struct,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from design import SEEDS
from storage import filehash,read,check

def f32(v):
    return struct.unpack('<f',struct.pack('<f',v))[0]

def metrics(pos,neg,curve=None):
    check(pos and neg and all(math.isfinite(x) for x in pos+neg),'both classes')
    bins={}
    for c,group in enumerate((pos,neg)):
        for x in group: bins.setdefault(x,[0,0])[c]+=1
    n,m=len(pos),len(neg)
    tp=fp=twice=0
    ap=0.
    for x,(u,v) in sorted(bins.items(),reverse=True):
        twice+=u*(2*(m-fp)-v)
        tp+=u;fp+=v
        ap+=u*tp/(tp+fp)
        if curve is not None: curve.append([x,tp,fp,tp/(tp+fp),tp/n])
    tau=f32(min(pos)-.0001)
    return dict(exact=n,prose=m,support=len(bins),twice=twice,auc=twice/(2*m*n),ap=ap/n,min_fact=min(pos),max_prose=max(neg),
                cross=int(max(neg)>min(pos)),tau=tau,kept=sum(z>=tau for z in pos),admitted=sum(z>=tau for z in neg))

def selection(curves=None):
    rows=[]
    files={}
    for seed in SEEDS:
        data=read(f'V{seed}')
        check(data['seed']==seed and data['before']==data['after'],'frozen')
        fit=data['fit']
        for path in (f'raw/V{seed}.gz',f'raw/gate{seed}.f32',f'raw/Train{seed}.gz'):
            files[path]=filehash(path)
        check(files[f'raw/gate{seed}.f32']==fit['weight_sha'],'checkpoint')
        for k in range(1,7):
            pos=[];neg=[]
            for r,g in zip(data['rows'],fit['gate'],strict=True):
                a,t,label,exact,op,write=r[:6]
                if not write or k<6 and op!=1:continue
                score=g if k==6 else r[31+k]
                if label==1 and exact:pos.append(score)
                if label==0:neg.append(score)
            curve=[] if curves is not None else None
            name='CONTGATE' if k==6 else 'S'+str(k)
            rows.append(dict(seed=seed,name=name,**metrics(pos,neg,curve)))
            if curves is not None:curves.extend([[seed,name,*x] for x in curve])
    def key(i):
        v=[r for r in rows if r['name']=='S'+str(i)]
        return sum(x['admitted'] for x in v),-sum(x['auc'] for x in v),i
    mode=min(range(1,6),key=key)
    settings={}
    for seed in SEEDS:
        z={r['name']:r['tau'] for r in rows if r['seed']==seed}
        settings[str(seed)]=dict(mode=mode,tau=z['S'+str(mode)],gate_tau=z['CONTGATE'])
    return dict(plan=filehash('PREREGISTRATION.json'),files=files,validation=rows,settings=settings)

def verify_lock(seed=None):
    check(Path('LOCK.sha256').read_text()==filehash('LOCK.json')+'  LOCK.json\n','lock digest')
    lock=json.loads(Path('LOCK.json').read_bytes())
    check(lock['plan']==filehash('PREREGISTRATION.json'),'plan')
    if seed is None:return lock
    path=f'raw/gate{seed}.f32'
    check(filehash(path)==lock['files'][path],'weight lock')
    return dict(**lock['settings'][str(seed)],weights=list(struct.unpack('<1923f',Path(path).read_bytes())))

if __name__=='__main__':
    check(Path('raw/validate_all.post_mib').read_text().split()[1]=='0' and not Path('TEST_OPEN.json').exists(),'dev phase')
    result=selection()
    result['locked_ns']=time.time_ns()
    with open('LOCK.json','x') as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    with open('LOCK.sha256','x') as f:f.write(filehash('LOCK.json')+'  LOCK.json\n')
    for path in ('LOCK.json','LOCK.sha256'):Path(path).chmod(0o444)
    print(verify_lock()['settings'])
    for r in result['validation']:print(r)
