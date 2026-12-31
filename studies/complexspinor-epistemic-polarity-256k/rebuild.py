"""Offline reconstruction. A failed scientific gate is a result, never a verification error."""
import sys,os
from pathlib import Path
if __name__=='__main__':os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import defaultdict
from context import Context,signed
from audit_clauses import corpus,measures,update
from audit_long import long
from audit_grid import grid
from audit_perf import workers,serving
from dataio import publish,encoded,match
from design import SEEDS
from storage import check
from bounds import ceilings,structural
from policies import EPI
import paired

def decide(t):
    def get(name,**filters):
        rows=[r for r in t[name] if all(r[k]==v for k,v in filters.items())]
        check(len(rows)==1,(name,filters))
        return rows[0]
    g1=[]
    for s in SEEDS:
        auc=get('PROBES',seed=s,split='ood',chosen=1)['auc']
        rates=[get('DISCRIMINATION',seed=s,split='ood',kind=k,arm=EPI)['conditional'] for k in ('negative','plain','contrast')]
        g1.append(dict(seed=s,auc=auc,fpr=rates[0],plain=rates[1],contrast=rates[2],passed=auc>=.8 and rates[0]<=.15 and min(rates[1:])>=.9))
    clean=[get('LONG',arm=EPI,condition='clean',T=n,task='all')['accuracy'] for n in (65536,131072,262144)]
    poison=[get('LONG',arm=EPI,condition='poison',T=n,task=task)['accuracy'] for task in ('all','multi') for n in (16384,65536,131072,262144)]
    loss=sum(r['lost'] for r in t['ARCHIVE'] if r['arm']==EPI)
    grids=[get('GRIDS',grid=k,arm=EPI) for k in (2048,4096)]
    diffs={family:sum(v for r in t[family] for k,v in r.items() if k.endswith('_diffs') or k in ('copy','action','greedy')) for family in ('BULK','CPU_REFERENCE','PARITY')}
    wins=[sum(r['win'] for r in t[k] if r['arm']==EPI) for k in ('SERVING','POOLED')]
    check(len(t['BULK'])==162 and len(t['PARITY'])==45 and len(t['WORKERS'])==9,'coverage')
    disjoint=not any(int(r['overlap']) for r in t['SENSITIVITY'] if int(r['mask_width'])==1)
    return dict(G0=disjoint,registered_hash_checks=True,masked_structure_disjoint=disjoint,G1=all(r['passed'] for r in g1),G2=min(clean)>=.92 and min(poison)>=.85,
                G3=loss==0 and all((r['G2'],r['G5'],r['cuts'])==(10,22,240) for r in grids),
                G4=wins==[15,5] and not sum(diffs.values()),G5='Guard checked here. R4 and mutation receipts separately required.',
                ood=g1,clean=clean,poison=poison,archive_losses=loss,grids=grids,diffs=diffs,strict_wins=wins)

def build(write=False):
    t=defaultdict(list)
    c=Context()
    c.preflight()
    data=corpus(c,t)
    measures(c,t,data)
    ceilings(c,t,data)
    structural(c,t)
    update(c,t)
    del data
    long(c,t)
    grid(c,t)
    check(c.test.isdisjoint(c.dev) and len(c.test)==2240+3648+5184+4032+11520,'unique prompt set')
    t['DISJOINT'].append(dict(dev=len(c.dev),test=len(c.test),overlap=0,dev_sha=signed(c.dev),test_sha=signed(c.test)))
    if write and '--wait' in sys.argv:
        import time
        while not Path('raw/paired_all.post_mib').exists():time.sleep(2)
    paired.audit(c,t)
    meters=workers(c,t)
    serving(c,t,meters)
    gates=decide(t)
    publish(t,write)
    path=Path('DECISIONS.json')
    if write:path.write_bytes(encoded(gates))
    match(path.read_bytes(),encoded(gates),str(path))
    return t,gates

if __name__=='__main__':print(build(True)[1])
