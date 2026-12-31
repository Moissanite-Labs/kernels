"""CPU-only, deterministic selection. Run once after guarded validation has released the GPU."""
import gzip,hashlib,json,time
from pathlib import Path
from storage import filehash,recipes
from design import SEEDS
import memory

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def select():
    stats={}
    for name in ['nl5',*recipes()]:
        stats[name]=dict(writes=0,queries=0,passive=0,multi=0,passive4096=0,passive8192=0)
    pins={}
    for seed in SEEDS:
        path=f'raw/V{seed}.gz'
        pins[path]=filehash(path)
        d=json.loads(gzip.decompress(Path(path).read_bytes()))
        for k,r in stats.items():
            for w in d['wiki']:
                for j,x,c,y in w['ev'][k]:
                    r['writes' if y else 'queries']+=1
            for cell in d['cells']:
                t=cell['t']
                n=sum(memory.replay(row['ev'][k])[1].get(t-1)==row['target'] for row in cell['rows'])
                if cell['task']=='passive':
                    r['passive']+=n
                    r['passive'+str(t)]+=n
                else:
                    r['multi']+=n
    def rank(name):
        row=stats[name]
        w,d=map(int,name[1:].split('d'))
        p,m=row['passive'],row['multi']
        gap=3*max(0,96*384-100*p)+max(0,97*1152-100*m)
        return gap,row['writes'],-p,-m,w,d
    winner=min([k for k in recipes() if not k.startswith('w0')],key=rank)
    return dict(winner=winner,qualified=rank(winner)[0]==0,stats=stats,validation=pins,
        files={str(seed):filehash(f'weights/{winner}-{seed}.npz') for seed in SEEDS},
        plan=filehash('PREREGISTRATION.json'))

def verify_lock():
    info=json.loads(Path('LOCK.json').read_bytes())
    need(Path('LOCK.sha256').read_text()==filehash('LOCK.json')+'  LOCK.json\n','lock hash')
    need(info['decision']==select(),'lock selection')
    return info['decision']['winner']

if __name__=='__main__':
    for label in ['fit_all','validate_all']:
        need(json.loads(Path(f'raw/{label}.run.json').read_bytes())['state']=='ok' and
             int(Path(f'raw/{label}.post_mib').read_text().split()[-1])<=5,'not released')
    d=select()
    with open('LOCK.json','x') as f: json.dump(dict(decision=d,locked_ns=time.time_ns()),f,indent=2,sort_keys=True);f.write('\n')
    with open('LOCK.sha256','x') as f: f.write(filehash('LOCK.json')+'  LOCK.json\n')
    print(json.dumps(d,indent=2))
