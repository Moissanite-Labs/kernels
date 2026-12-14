"""Merge the receipts without refitting or selecting on test results."""
import csv, hashlib, json, math
from pathlib import Path
import numpy as np
from common import check, sha, path, SHAPES, matrix_bytes, RESULTS, SHA, ROOT, MODEL
from ridge import SETTINGS, legacy
from rht import METHODS, GROUPS, RIDGE
from groups import GROUPED, WIDE
from matched import MATCH
from extra import EXTRA, ARMS
from codec import settings, formats, stride

LINEAR=106168320
SHARED=113386752
BASE=['fp32','int2ws','q2k','e12c','e15c','e15w']
ALL=list(dict.fromkeys(BASE+list(SETTINGS)+METHODS+GROUPED+WIDE+EXTRA+MATCH))
def load(filename):
    return json.loads((RESULTS/(filename+'.json')).read_text())

def size(method):
    if method=='fp32':
        return LINEAR*4
    if method.startswith('mix'):
        fmt=method.split('_')[0]
        rows=0
        for n,(m,k) in SHAPES.items():
            widths,counts=np.unique(formats(fmt,n),return_counts=True)
            rows+=4*m+sum(int(t)*stride(k,int(b)) for b,t in zip(widths,counts))
        return rows*30
    return 30*sum(matrix_bytes(method,n) for n in SHAPES)

def inventory():
    info=load('ridge_fit')['fits']
    for group,methods in [*GROUPS.items(),*ARMS.items(),('grouped',GROUPED),('widegroups',WIDE),('matched',MATCH)]:
        rec=load('fit-'+group)
        check(set(rec['fits'])==set(methods) and rec['ridge']==(0 if group.startswith('exact') or group.startswith('undamped') else RIDGE),'fit '+group)
        info.update(rec['fits'])
    check(len(info)==len(SETTINGS)+len(METHODS)+len(GROUPED)+len(WIDE)+len(EXTRA)+len(MATCH),'inventory')
    check(len({v['sha256'] for v in info.values()})==len(info),'duplicate fitted streams')
    return info

def scores():
    old=legacy('eval-0-1')['scores']|legacy('eval-0-2')['scores']|legacy('extra')['scores']
    olda=legacy('native')['scores']
    fp={'fp32':dict(**load('capture')['scores']['capture'],weights_sha256=SHA)}
    a8={}
    for method in ALL[1:]:
        fp[method]=old[method] if method in old else load('fp-'+method)
        a8[method]=olda[method] if method in olda and method!='e15w' else load('a8-'+method)
    for key in ('logits_sha256','weights_sha256','token_loss_sha256','nll','seq_nll','ppl'):
        check(a8['e15w'][key]==olda['e15w'][key],'native replay '+key)
    return fp,a8

def metrics():
    metrics=load('ridge')['metrics'] | load('ood')['metrics'] | load('grouped')['metrics'] | load('fixed')['metrics'] | load('widegroups')['metrics'] | load('matched')['metrics']
    for key,row in legacy('metrics')['summary'].items():
        if key in BASE and key not in metrics:
            metrics[key]=row['all']
    metrics['fp32']=dict(ood_mse=0.,f_mse=0.)
    return metrics

def ledger(verify_hash=False):
    fits=inventory()
    fp,a8=scores()
    reference=fp['fp32']['ppl']
    mses=metrics()
    rows={}
    for method in ALL:
        linear=size(method)
        data=MODEL if method=='fp32' else path(method)
        digest=fp[method]['weights_sha256']
        if method in fits:
            check(fits[method]['size']==linear and fits[method]['sha256']==digest,method)
        if verify_hash:
            check(sha(data)==digest,method+' checkpoint digest')
        if method!='fp32':
            check(linear==data.stat().st_size,method+' bytes')
        for res in [fp[method]]+([a8[method]] if method!='fp32' else []):
            check(res['weights_sha256']==digest and res['tokens']==4064 and len(res['seq_nll'])==32
                  and math.isclose(np.mean(res['seq_nll']),res['nll'],rel_tol=1e-13)
                  and math.isclose(math.exp(res['nll']),res['ppl'],rel_tol=1e-13)
                  and len(bytes.fromhex(res['token_loss_sha256']))==32,method+' PPL')
        if method.startswith('mix'):
            check(linear==size('e'+method[3:5]+'zero'),'strict matched bytes')
        ppl=fp[method]['ppl']
        a=a8[method]['ppl'] if method!='fp32' else None
        ri,cent=SETTINGS.get(method,(None,None))
        if method in METHODS+GROUPED+WIDE+EXTRA+MATCH:
            mode=settings(method)[-1]
            ri=0 if mode in 'XZ' else RIDGE if mode in 'DLGP' else None
            cent=False
        rows[method]=dict(method=method,ridge=ri,centered=cent,linear_B=linear,total_B=linear+SHARED,
                          bpw=8*linear/LINEAR,ppl=ppl,delta=ppl-reference,f_mse=mses[method]['f_mse'],
                          ood_mse=mses[method]['ood_mse'],a8_ppl=a,a8_delta=a-reference if a else None,
                          sha256=digest)
    return rows

def paired(fp,a,b):
    delta=np.subtract(fp[a]['seq_nll'],fp[b]['seq_nll'])
    rng=np.random.default_rng(20261211)
    boot=rng.choice(delta,(20000,32)).mean(axis=1)
    return dict(first=a,second=b,ratio=math.exp(delta.mean()),wins=int((delta<0).sum()),
                interval=np.exp(np.quantile(boot,[.025,.975])).tolist())

def comparisons(rows):
    fp,_=scores()
    pairs=[]
    for bits in (12,15):
        e=f'e{bits}zero_'
        for mode in 'LSD':
            pairs.extend([(e+'r64'+mode,e+'i64'+mode),(e+'r64'+mode,f'mix{bits}_r64'+mode)])
        for side in ('r64','d64','r128','d128'):
            p=e+side
            for a,b in [('D','N'),('L','S'),('L','D'),('S','N')]:
                pairs.append((p+a,p+b))
            pairs.extend([(p+'G',p+'D'),(p+'G',p+'P')])
        pairs.append((e+'d64D',f'mix{bits}_d64D'))
        for rot in ['r128','d128']:
            pairs.append((e+rot+'D',f'mix{bits}_'+rot+'D'))
        for rot in ('r64','r128'):
            pairs.append((e+rot+'G',f'mix{bits}_'+rot+'G'))
        for rot in 'rd':
            pairs.append((e+rot+'128G',e+rot+'64G'))
        for mode in 'DL':
            pairs.extend([(e+'d64'+mode,e+'r64'+mode),(e+'d128'+mode,e+'r128'+mode)])
    best=min(METHODS+GROUPED+WIDE+EXTRA+MATCH,key=lambda m:rows[m]['ppl'])
    for old in ['fp32','q2k','e15w','e15w_1e5']:
        pairs.append((best,old))
    return [paired(fp,a,b) for a,b in pairs]

def peak():
    values={p.name:json.loads(p.read_text()).get('rss_kib',0) for p in RESULTS.glob('*.json')}
    return max(values.items(),key=lambda t:t[1])

def csv_rows(rows):
    import io
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=next(iter(rows.values())).keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows.values())
    return f.getvalue()
