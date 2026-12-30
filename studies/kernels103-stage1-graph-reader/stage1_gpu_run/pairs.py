"""Diagnose harmful and inert operations on branch-matched fresh cases."""
import sys, gzip, json
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tables import D, arms, writecsv, line, header
pairs=defaultdict(dict)
with gzip.open(D/'case_audit.jsonl.gz','rt') as f:
    for row in f:
        key,a,h,t,ans,q,why,edits=json.loads(row)
        if key.startswith('ood/') and a!='B':
            trial,branch=key.rsplit('/',1)
            pairs[a,trial][branch]=(why,t,ans,edits)
rows=[]
for (a,trial),obs in pairs.items():
    c,target,_,_=obs['clean']
    _,_,_,affirm=obs['affirmative']
    for br in ('negated','hypothetical','quoted'):
        reason,t,ans,edits=obs[br]
        ix,k,g,p,prior,effect=edits[0]
        if t!=target or g[1:]!=affirm[0][2][1:]:
            raise ValueError(trial,br)
        rows.append(dict(arm=a,key=trial+'/'+br,clean_intact=int(c=='ok'),branch_intact=int(reason=='ok'),
             lost=int(c=='ok' and reason!='ok'),gained=int(c!='ok' and reason=='ok'),
             matched_operands=int(p[1:]==g[1:]),op=p[0],prior=prior,correct_prior=int(prior==t),
             harmful=int(prior==t and (effect=='DELETED' or (effect=='UPDATED' and p[3]!=t)) and p[1:3]==g[1:3]),
             applied=int(effect in ['UPDATED','INSERTED','DELETED']),effect=effect,
             returned_false=int(ans==g[3]),clean_answer=t,returned=ans,false_object=g[3]))
writecsv('paired_negatives.csv',rows)
out=['### What happened when the clean branch was intact?',
    'Each false-update version proposes the same new object as its affirmative counterpart. Each cell gives clean successes lost / losses where the predicted operation removed or overwrote the correct final value / new strict successes on previously failed paths. A matched path shares the original facts. The tail and the amount of background padding may differ. Counts are descriptive.']
tab=[header('Arm','Clean intact','Negated','Hypothetical','Quoted')]
for a in arms:
    if a=='B': continue
    cells=[]
    for br in ('negated','hypothetical','quoted'):
        sub=[r for r in rows if r['arm']==a and r['key'].endswith('/'+br)]
        if len(sub)!=72: raise ValueError(a,br)
        cells.append('/'.join(map(str,(sum(r['lost'] for r in sub),sum(r['lost']*r['harmful'] for r in sub),sum(r['gained'] for r in sub)))))
    tab.append(line(a,sum(r['clean_intact'] for r in sub),*cells))
out.append('\n'.join(tab))
(D/'pairs.md').write_text('\n\n'.join(out)+'\n')
print('PASS',len(rows),'fresh paired negative observations')
