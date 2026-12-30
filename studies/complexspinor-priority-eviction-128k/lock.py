"""Recomputable one-scalar calibration with no test dependencies."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storage import check,read,filehash
from replay import replay,emitted
from design import SEEDS,REF

def selection():
    p=json.loads(Path('PREREGISTRATION.json').read_text())
    rows=[]
    files={}
    sources={}
    for seed in SEEDS:
        v=read(f'V{seed}')
        check(v['seed']==seed and v['validation']==p['expected_corpus']['corpus']['validation'],'validation identity')
        sources[str(seed)]=v['src']
        rows.extend(v['rows'])
        files[str(seed)]=filehash(f'raw/V{seed}.gz')
    grid=sorted({0.}|{e[4] for r in rows for e in r['ev'] if e[3] and e[4]>0})
    candidates=[]
    for cut in grid:
        good=set()
        facts=prose=wiki=0
        for i,row in enumerate(rows):
            ev=emitted(row['ev'],-cut)
            if not row['gold']:
                wiki+=sum(bool(e[3]) for e in ev)
                continue
            gold={e[0]:e for e in row['gold'][:-1]}
            facts+=sum(e[:4]==gold.get(e[0]) for e in ev)
            prose+=sum(bool(e[3]) and e[0] not in gold for e in ev)
            if replay(ev,'MINMARG-32')[1].get(row['T']-1)==row['target']:
                good.add(i)
        if not cut: baseline,orig=good,facts
        candidates.append(dict(delta_tau=-cut if cut else 0,facts=facts,hits=len(good),lost=len(baseline-good),
                               wiki=wiki,off=prose,eligible=not (baseline-good) and orig==facts))
    best=min((r for r in candidates if r['eligible']),key=lambda r:(r['wiki']+r['off'],abs(r['delta_tau'])))
    return dict(delta_tau=best['delta_tau'],candidates=candidates,validation=files,sources=sources,
                split=p['expected_corpus']['corpus']['validation'],plan=filehash('PREREGISTRATION.json'),
                transport={k:v for k,v in p['inputs'].items() if k.endswith('.npz') or k.startswith('J')})
def verify_lock():
    p=Path('LOCK.json')
    check(Path('LOCK.sha256').read_text()==filehash(p)+'  LOCK.json\n','lock digest')
    lock=json.loads(p.read_bytes())
    check(lock['plan']==filehash('PREREGISTRATION.json'),'design')
    return lock['delta_tau']

if __name__=='__main__':
    result=selection()
    result['locked_ns']=time.time_ns()
    check(Path('raw/validate_all.post_mib').read_text().split()[1]=='0','validation worker')
    with Path('LOCK.json').open('x') as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    with Path('LOCK.sha256').open('x') as f:f.write(filehash('LOCK.json')+'  LOCK.json\n')
    for name in ('LOCK.json','LOCK.sha256'):Path(name).chmod(0o444)
    print('locked',verify_lock(),result['candidates'][:4])
