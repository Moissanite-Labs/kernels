"""Historical sign test. No dependency on study 58."""
import csv,gzip,json,bisect
from collections import defaultdict

def auc(pos,neg):
    neg=sorted(neg)
    return sum(bisect.bisect_left(neg,x)+bisect.bisect_right(neg,x) for x in pos)/(2*len(pos)*len(neg))

def diagnose():
    with gzip.open('inputs/MARGINS.csv.gz','rt') as f:
        records=list(csv.DictReader(f))
    with open('inputs/ATTACKS.csv') as f:
        varied={(r['suite'],r['cue']) for r in csv.DictReader(f) if r['condition']=='diverse'}
    out={}
    for b in ['OOD-37','OOD-55']:
        rows=[r for r in records if r['suite']==b and r['length']=='0' and r['bank']!='matched' and r['proposed']=='1']
        def scores(gold,seed=None):
            return [float(r['prompt']) for r in rows if r['gold'] in gold and (seed is None or r['seed']==seed)]
        def sign(values):
            return [sum(x>=0 for x in values),len(values)]
        groups=defaultdict(list)
        for r in rows:
            if r['gold']=='N' or r['cue'] in ('roster','registry'):
                groups[r['cue']].append(float(r['prompt']))
        out[b]=dict(n=len(rows),auc_A_N=auc(scores('A'),scores('N')),auc_F_N=auc(scores('AR'),scores('N')),
            mean_seed_A_N=sum(auc(scores('A',s),scores('N',s)) for s in sorted(set(r['seed'] for r in rows)))/3,
            N_as_A=sign(scores('N')),cues={c:sign(q) for c,q in groups.items()},
            varied_positive=sorted(c for c,q in groups.items() if (b,c) in varied and max(q)>0))
    return out
if __name__=='__main__':print(json.dumps(diagnose(),sort_keys=True,indent=2))
