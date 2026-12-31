"""Recompute released tables, gates, independent replay and provenance on CPU."""
import ast,csv,io,json,sys
from decimal import Decimal as D
from pathlib import Path
from collections import defaultdict
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parent))
from auditlib import check,read,pin,seal,sha,packed,MIB,power
from design import SEEDS,BATCHES,split,REF
import calibration_audit as fit
import quality_audit as quality
import service_audit as perf
from long_audit import reduce_long,HORIZONS,ARMS
from storage import recipes

def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False,default=str)+'\n').encode()

def csv_bytes(rows):
    buf=io.StringIO()
    fields=list(dict.fromkeys(k for r in rows for k in r))
    writer=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n',restval=0)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()

def preflight(tables):
    seal(Path('PREREGISTRATION.json').read_bytes(),Path('PREREGISTRATION.sha256').read_bytes())
    plan=read('PREREGISTRATION.json')
    check(tuple(plan['arms'])==perf.ARMS and plan['seeds']==list(SEEDS),'arm schedule')
    for path,digest in plan['inputs'].items():
        check(pin(REF/path)==digest,'input '+path)
    test=read('TEST_OPEN.json')
    check(test['lock']==pin('LOCK.json') and test['winner']==read('LOCK.json')['decision']['winner'],'test receipt')
    for name in ('PREDICTIONS.csv','test.utf8.gz'):
        check(pin(REF/name)==test[name],'evaluation input')
    for k in ('train','validation','test'):
        x=split(plan,k)
        check(len(x)==plan['expected_corpus']['sizes'][k],'split length')
        tables['SPLITS'].append(dict(split=k,bytes=len(x),sha256=sha(x)))
    for f in Path('.').rglob('*.py'):
        if '.cache' not in f.parts and '__pycache__' not in f.parts:
            check(not any(isinstance(x,ast.Assert) for x in ast.walk(ast.parse(f.read_bytes()))),
                  'bare assertion in '+str(f))
    return plan

def resource(r,mem,pre,free,end,rc,post):
    check(mem>=10485760 and 0<=pre<=5 and free>7400 and r['lock']=='heavy_model_loader.lock','preflight')
    check(r['state']=='ok' and rc==0 and r['cleanup_bytes']==0 and 0<=post<=5 and
          0<r['start']<r['end']<=end and 'RTX 3080' in r['device'] and 0<r['board_peak']<7200*MIB,'teardown')

def worker(label,tables):
    base='raw/'+label
    r=read(base+'.run.json')
    mem=int(Path(base+'.mem_kib').read_text())
    pre,free=map(int,Path(base+'.pre_mib').read_text().split(','))
    end,rc,post=map(int,Path(base+'.post_mib').read_text().split())
    resource(r,mem,pre,free,end,rc,post)
    kind=label.split('_')[0]
    deps=['models.py','kernel_scan.py','guard.sh','worker.py','prose.py','inference.py','router.py','memory.py','design.py',kind+'.py']
    if kind in ('serving','streaming','profileops','onlinecheck','sensitivity'):
        deps+=['nl5.cu','fused.py','online.py','precision.py','precast.py']
    if kind in ('serving','profileops','sensitivity'):
        deps+=['decode.py']
    if kind in ('attention','streaming','retention'):
        deps+=['lengths.py','retrieval.py','precast.py','precision.py']
    if kind=='streaming':
        deps+=['attention.py']
    if kind=='retention':
        deps+=['evaluate.py']
    if kind=='onlinecheck':
        deps+=['streaming.py']
    if kind=='profileops':
        deps+=['serving.py']
    if kind in ('fit','validate'):
        deps+=['samples.py']
    else:
        deps+=['lock.py','storage.py']
    for name in deps:
        check(any(p.exists() and pin(p)==r['sources'][name] for p in [Path(name),Path('snapshots')/name]),'source '+label+' '+name)
    if kind!='serving':
        check(not power(label,False,tables),'no timed replay')
        check(tables['WORKER_ENERGY'][-1]['peak_board']==r['board_peak'],'board peak')
    tables['WORKERS'].append(dict(worker=label,start=r['start'],end=r['end'],release=end,device=r['device'],
        torch=r['torch'],triton=r['triton'],host_kib=mem,pre_mib=pre,board_peak=r['board_peak'],
        sampled_MiB=D(r['board_peak'])/MIB,cleanup_bytes=r['cleanup_bytes'],post_mib=post))
    return r

def ordering(plan,tables):
    labels=['fit_all','validate_all','attention_all','streaming_all','retention_all','onlinecheck_all',
            *[f'serving_{s}' for s in SEEDS],'profileops_all','sensitivity_all']
    check(set(p.name.split('.')[0] for p in Path('raw').glob('*.run.json'))==set(labels),'worker inventory')
    jobs=[worker(k,tables) for k in labels]
    w=tables['WORKERS']
    check(plan['registered_ns']<w[0]['start'] and all(a['release']<b['start'] for a,b in zip(w,w[1:])),'serialization')
    check(w[1]['release']<read('LOCK.json')['locked_ns']<read('TEST_OPEN.json')['start_ns']<w[2]['start'],'lock chronology')

def aggregate(tables,plan,heads):
    for t in HORIZONS:
        for arm in ARMS:
            rows=[r for r in tables['TIMING'] if r['T']==t and r['arm']==arm]
            check(len(rows)==3,'timing coverage')
            ns=median(r['median_ns'] for r in rows)
            cells=[r for r in tables['ARCHIVE'] if r['T']==t and r['arm']==(arm if arm in heads else 'nl5')]
            if cells:
                hits=sum(c['hit' if arm in heads else arm] for c in cells)
                total=sum(c['total'] for c in cells)
            else:
                c,=[r for r in tables['LONG'] if r['T']==t and r['arm']==arm and r['task']=='all']
                hits,total=c['hits'],c['total']
            tables['SCALING'].append(dict(T=t,arm=arm,hits=hits,total=total,ms=D(ns)/10**6,
                tok_s=D(t+7)*10**9/ns,peak=max(r['peak'] for r in rows),MiB=max(r['MiB'] for r in rows)))
    locked=read('LOCK.json')['decision']['winner']
    for name in ['nl5',*recipes()]:
        key='cal' if name==locked else name
        wiki=[r for r in tables['WIKI'] if r['arm']==key]
        val,=[r for r in tables['VALIDATION'] if r['arm']==name]
        rows={r['T']:r['hit'] for r in tables['PASSIVE'] if r['arm']==key}
        check(len(wiki)==3 and len(rows)==3,'attribution')
        tables['FACTORIAL'].append(dict(arm=name,locked=val['locked'],val_writes=val['writes'],val_queries=val['queries'],
             val_passive=val['passive'],val_multi=val['multi'],writes=sum(r['writes'] for r in wiki),
             queries=sum(r['queries'] for r in wiki),overrides=sum(r['overrides'] for r in wiki),
             passive2048=rows[2048],passive4096=rows[4096],passive8192=rows[8192]))

def build():
    tables=defaultdict(list)
    plan=preflight(tables)
    ordering(plan,tables)
    sources=fit.validation(plan,tables)
    for seed in SEEDS:
        quality.wiki(seed,fit.windows(plan,seed),tables)
    heads=('nl5','cal')
    service=quality.archive(plan,tables,sources)
    decisions=quality.decisions(tables,heads)
    long_pin=reduce_long(plan,tables,sources)
    perf.profile(tables)
    for seed in SEEDS:
        perf.serving(plan,seed,tables,service[seed],sources[seed])
        check(tables['WORKER_ENERGY'][-1]['peak_board']==read('raw/serving_'+str(seed)+'.run.json')['board_peak'],'NVML')
    serves=perf.pool(tables)
    aggregate(tables,plan,heads)
    verdicts={}
    for m,arm in zip(heads,('np','cp2')):
        g=decisions[m+'/4096']
        short=decisions[m+'/2048']
        s=serves[arm]
        exact=not any(s['mismatch'].values()) and not any(r[k] for r in tables['PRECAST'] for k in ('differences','hidden','logits','terminal'))
        exact=exact and not any(r[k] for r in tables['LONG'] if r['arm']==m for k in ('copy','action','operand_rows'))
        exact=exact and not any(r[k] for r in tables['ONLINE'] if r['arm']==m for k in ('copy','action','bulk_copy','bulk_action'))
        verdicts[m]=dict(G1=all(r['both'] for r in tables['POOLED'] if r['arm']==arm),
             G2=g['cells']==10,G2_short=short['cells']==10,G3=all(r['G3'] for r in tables['WIKI'] if r['arm']==m),
             G4=exact,G5=all(g['controls'].values()),G5_short=all(short['controls'].values()))
    result=dict(verdicts=verdicts,quality=decisions,serving=serves,long_sha256=long_pin,
                selection=read('LOCK.json')['decision']['qualified'],archive_sha256=plan['nl']['corpus_sha256'])
    files={k+'.csv':csv_bytes(rows) for k,rows in tables.items()}
    files['DECISIONS.json']=encode(result)
    return files,result

if __name__=='__main__':
    files,result=build()
    for name,data in files.items():
        Path(name).write_bytes(data)
    print(result['verdicts'])
