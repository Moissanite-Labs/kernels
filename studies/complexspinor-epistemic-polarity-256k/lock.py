"""Recomputable validation-only selection. No evaluation data read here."""
import json,time,math,struct
from pathlib import Path
from design import SEEDS
from clauses import POS,forms
from storage import read,check,filehash
from margin import f32

def auc(y,z):
    m=sum(y);n=len(y)-m
    check(n*m and len(y)==len(z) and all(map(math.isfinite,z)),'AUROC inputs')
    bins={}
    for t,v in zip(y,z):bins.setdefault(v,[0,0])[int(t)]+=1
    lower=wins=0
    for v,(neg,pos) in sorted(bins.items()):
        wins+=pos*(lower*2+neg)
        lower+=neg
    return wins/(2*m*n)

def selection():
    p=json.loads(Path('PREREGISTRATION.json').read_bytes())
    files={'SPLITS.json':filehash('SPLITS.json')}
    settings={}
    val=[k for k,c,s in forms('validation') for _ in range(160)]
    for seed in SEEDS:
        d=read('V'+str(seed))
        check(d['before']==d['after'] and d['before']['core']==p['cores']['C'+str(seed)]['final'],'freeze')
        files[f'raw/V{seed}.gz']=filehash(f'raw/V{seed}.gz')
        files.update(d['features'])
        candidates={}
        for kind in ('linear','mlp'):
            r=d['fit'][kind]
            files[f'raw/{kind}{seed}.f32']=r['sha']
            check([u[0] for u in r['curve']]==list(range(5,121,5)) and min(r['curve'],key=lambda x:x[2])[0]==r['epoch'],'epoch')
            z=r['logit']
            scores=lambda k:sorted(x for x,y in zip(z,val) if y==k)
            a=scores('plain');b=scores('contrast')
            tau=f32(min(a[0],b[len(b)//20])-.25)
            candidates[kind]=dict(epoch=r['epoch'],auc=auc([k in POS for k in val],z),threshold=tau,
                retained=[sum(v>=tau for v in g) for g in (a,b,[v for k,v in zip(val,z) if k not in POS])])
        kind=max(candidates,key=lambda k:candidates[k]['auc'])
        settings[str(seed)]=dict(mode=5,tau=p['baseline'][str(seed)]['tau'],kind=kind,threshold=candidates[kind]['threshold'],probes=candidates)
    for k,v in files.items():check(filehash(k)==v,k)
    return dict(plan=filehash('PREREGISTRATION.json'),files=files,settings=settings)
def verify_lock(seed=None):
    check(Path('LOCK.sha256').read_text()==filehash('LOCK.json')+'  LOCK.json\n','lock seal')
    d=json.loads(Path('LOCK.json').read_bytes())
    check(d['plan']==filehash('PREREGISTRATION.json'),'registration')
    if seed is None:return d
    z=d['settings'][str(seed)]
    def weights(kind):
        p=f'raw/{kind}{seed}.f32'
        check(filehash(p)==d['files'][p],'weight drift')
        return struct.unpack('<641f' if kind=='linear' else '<15409f',Path(p).read_bytes())
    return dict(**z,weights=weights(z['kind']))
def seal(path,d):
    with open(path,'x') as f:json.dump(d,f,indent=2,sort_keys=True);f.write('\n')
    Path(path).chmod(0o444)
if __name__=='__main__':
    check(Path('raw/validate_all.post_mib').read_text().split()[1]=='0' and not Path('TEST_OPEN.json').exists(),'validation worker')
    d=selection()
    seal('LOCK.json',dict(**d,locked_ns=time.time_ns()))
    with open('LOCK.sha256','x') as f:f.write(filehash('LOCK.json')+'  LOCK.json\n')
    Path('LOCK.sha256').chmod(0o444)
    print(verify_lock()['settings'])
