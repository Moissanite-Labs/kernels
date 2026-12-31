"""Descriptive limits only. No new model, threshold, or test labels feed inference."""
from design import SEEDS
from clauses import POS
from lock import auc
from storage import read,check
def ceilings(ctx,tables,data):
    for seed in SEEDS:
        for part in ('id','ood'):
            d=read(part+str(seed))['rows']
            for j,model in enumerate(('linear','mlp'),1):
                groups={'plain':[],'contrast':[],'negative':[]}
                y=[];z=[]
                for (x,m),r in zip(data[part],d,strict=True):
                    if m[1]!='update':
                        y.append(m[1] in POS);z.append(r[j])
                    if r[6] is not None and m[1]!='update':
                        groups[m[1] if m[1] in POS else 'negative'].append(r[j])
                a,b,n=groups.values()
                # Highest inclusive score threshold compatible with BOTH native recall floors.
                limit=min(sorted(p)[len(p)//10] for p in (a,b))
                fp=sum(s>=limit for s in n)
                tables['BOUNDS'].append(dict(seed=seed,split=part,model=model,auc_without_updates=auc(y,z),
                    plain=len(a),contrast=len(b),native_negative=len(n),min_fp_at_both90=fp,
                    fpr_floor=fp/len(n),feasible=int(fp/len(n)<=.15)))

def structural(ctx,tables):
    """Extra conservative post-lock audit. No post hoc change to the registered denominator."""
    import re
    from clauses import forms
    def masked(k,limit):
        d={}
        for i,(kind,cue,s) in enumerate(forms(k)):
            words=re.findall('[a-z]+',s.lower())
            if cue=='-':continue
            j=words.index(cue)
            for start in range(max(0,j+1-limit),j+1):
                for end in range(j+1,min(len(words),start+limit)+1):
                    if set(words[start:end])&{'x','y','r'}:continue
                    z=' '.join(words[:start]+['@']+words[end:])
                    d.setdefault(z,set()).add(i)
        return d
    for width in (1,3):
        train,val,test=[masked(k,width) for k in ('train','validation','ood')]
        banned=set()
        for k,dev in [('train',train),('validation',val)]:
            for z in sorted(dev.keys()&test.keys()):
                banned.update(test[z])
                tables['SKELETONS'].append(dict(width=width,development=k,masked=z,dev_frames=str(sorted(dev[z])),ood_frames=str(sorted(test[z]))))
        for seed in SEEDS:
            rows=read('ood'+str(seed))['rows']
            d=ctx.delta[seed]
            idx=1+int(d['kind']=='mlp')
            sel=[(forms('ood')[i//96][0],r) for i,r in enumerate(rows) if i//96 not in banned and forms('ood')[i//96][0]!='update']
            y=[k in POS for k,r in sel]
            f=[r for k,r in sel if k not in POS and r[6]!=None]
            a=[r for k,r in sel if k=='plain' and r[6]!=None]
            b=[r for k,r in sel if k=='contrast' and r[6]!=None]
            threshold=min(sorted(r[idx] for r in p)[len(p)//10] for p in (a,b))
            tables['SENSITIVITY'].append(dict(seed=seed,mask_width=width,n=len(sel),frames=len(sel)//96,overlap=len(banned),
                train_val_common_masks=len(train.keys()&val.keys()),auc=auc(y,[r[idx] for k,r in sel]),
                fp=sum(r[5]==1 for r in f),native_neg=len(f),fpr=sum(r[5]==1 for r in f)/len(f),
                tpr_plain=sum(r[5]==1 for r in a)/len(a),tpr_contrast=sum(r[5]==1 for r in b)/len(b),
                min_fp_at_both90=sum(r[idx]>=threshold for r in f)))
