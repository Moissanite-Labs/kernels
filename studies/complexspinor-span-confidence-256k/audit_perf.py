"""Integer NVML quadrature and symmetric paired GPU benchmark reconstruction."""
import bisect,json,struct,statistics
from pathlib import Path
from collections import defaultdict
from design import SEEDS,BATCHES,LONG,split,sha,generate,names
from replay import replay,emitted
from margin import score_events
from storage import read,filehash,check
import prose

MIB=2**20
LABELS=['validate_all','ladder_all','timing_all',*[f'serving_{s}' for s in SEEDS],'archive_all','stress_all','probes_all']

def area(trace):
    return sum((b[0]-a[0])*(a[1]+b[1]) for a,b in zip(trace,trace[1:]))

def integrate(m,trace,times,b):
    ns=value=samples=0
    spans=m['intervals']
    check(m['tokens']==32*b*len(spans),'meter tokens')
    prev=times[0]
    for a,z in spans:
        check(prev<=a[0]<z[0]<=times[-1] and min(a[1:]+z[1:])>0,'meter limits')
        points=[a]+trace[bisect.bisect_right(times,a[0]):bisect.bisect_left(times,z[0])]+[z]
        prev=z[0]
        ns+=z[0]-a[0]
        value+=area(points)
        samples+=len(points)
    check(ns>=10**9 and samples==m['samples'],'meter coverage')
    j=value/2e12
    sec=ns*1e-9
    check(m['seconds']==sec and m['joules']==j and m['nvml_avg_power_w']==j/sec
          and m['energy_j_per_tok']==j/m['tokens'] and m['energy_tok_per_j']==m['tokens']/j
          and m['energy_wh_run']==j/3600,'meter integrals')
    return dict(ns=ns,twice_mW_ns=value,tokens=m['tokens'],samples=samples)

def resource(r,mem,pre,free,release,rc,post):
    check(mem>=10485760 and 0<=pre<=5 and free>7400 and r['lock']=='heavy_model_loader.lock','preflight')
    check(r['state']=='ok' and rc==0 and r['cleanup_bytes']==0 and 0<=post<=5 and
          0<r['start']<r['end']<=release and 'RTX 3080' in r['device'] and
          0<r['board_peak']<7200*MIB and 0<r['peak_bytes']<=.73*8192*MIB,'teardown')

def worker(label,tables):
    def contents(ext):
        return Path(f'raw/{label}.{ext}').read_text()
    r=json.loads(contents('run.json'))
    mem=int(contents('mem_kib'))
    pre,free=map(int,contents('pre_mib').split(','))
    release,rc,post=map(int,contents('post_mib').split())
    resource(r,mem,pre,free,release,rc,post)
    data=json.loads(contents('power.json'))
    trace=data['trace']
    times=[v[0] for v in trace]
    check(data['units']==['monotonic_ns','mW','bytes'] and len(trace)>2 and
          all(a<b for a,b in zip(times,times[1:])) and all(0<w<300000 and 0<m<7200*MIB for t,w,m in trace)
          and r['board_peak']==max(z[2] for z in trace),'board samples')
    value=area(trace)
    tables['WORKER_ENERGY'].append(dict(worker=label,ns=times[-1]-times[0],samples=len(times),twice_mW_ns=value,
        joules=value/2e12,avg_w=value/2000/(times[-1]-times[0]),board_peak=r['board_peak']))
    tables['WORKERS'].append(dict(worker=label,start=r['start'],end=r['end'],release=release,device=r['device'],
        torch=r['torch'],triton=r['triton'],host_kib=mem,pre_mib=pre,free_mib=free,board_peak=r['board_peak'],
        sampled_MiB=r['board_peak']/MIB,allocator_peak=r['peak_bytes'],cleanup_bytes=r['cleanup_bytes'],post_mib=post,rc=rc))
    kind=label.split('_')[0]
    deps=[kind+'.py','worker.py','guard.sh','models.py','inference.py','fused.py','storage.py','router.py','nl5_spanconf.cu',
          'design.py','prose.py','kernel_scan.py','precision.py','precast.py','memory.py','stimuli.py']
    deps+=['devdata.py'] if kind=='validate' else ['lock.py','replay.py']
    deps+=dict(serving=['decode.py','bulk.py'],ladder=['bulk.py'],timing=['ladder.py','retrieval.py'],archive=['lengths.py','retrieval.py'],
               probes=['instrument.py'],stress=['challenges.py','margin.py']).get(kind,[])
    for f in deps:
        check(any(p.exists() and filehash(p)==r['sources'][f] for p in (Path(f),Path('snapshots')/f)),'worker code '+f)
    check(bool(data['meters'])==(kind=='serving'),'NVML spans')
    return {k:integrate(v,trace,times,int(k.split('/')[1])) for k,v in data['meters'].items()}

def workers(ctx,tables):
    check({x.name.split('.')[0] for x in Path('raw').glob('*.run.json')}==set(LABELS),'worker inventory')
    meters={k:worker(k,tables) for k in LABELS}
    w=tables['WORKERS']
    opened=json.loads(Path('TEST_OPEN.json').read_text())['opened_ns']
    check(ctx.plan['registered_ns']<w[0]['start']<w[0]['release']<ctx.lock['locked_ns']<opened<w[1]['start']
          and all(a['release']<b['start'] for a,b in zip(w,w[1:])),'serialization')
    return meters

def rates(rows,b):
    for r in rows.values():
        r['us_step']=r['ns']*b/r['tokens']/1000
    for k,r in rows.items():
        j=r['twice_mW_ns']/2e12
        r.update(MiB=r['peak']/MIB,tok_s=r['tokens']*1e9/r['ns'],delta_C_us=r['us_step']-rows['C-precast']['us_step'],
                 delta_FIFO_us=r['us_step']-rows['FIFO-32']['us_step'],joules=j,board_W=j*1e9/r['ns'],
                 J_tok=j/r['tokens'],tok_J=r['tokens']/j)
    a=rows['A-precast']
    for r in rows.values():
        r.update(speedup_A=r['tok_s']/a['tok_s'],efficiency_A=r['tok_J']/a['tok_J'],
                 win=int(r['tok_s']>a['tok_s'] and r['tok_J']>a['tok_J'] and r['peak']<a['peak']))

def check_stream(c,prefix,k,b):
    stream=bytes.fromhex(c['stream'])
    reader=k not in ('A-precast','C-precast')
    check(len(stream)==b*(96 if reader else 32) and c['prefix']==sha(b''.join(prefix[:b])) and
          c['eager']==c['warm']==sha(stream),'eager/graph capture')
    cap=int(k.split('-')[-1]) if reader else 0
    aux=b*(31*256*4+(77+cap*2)*8+4*cap*('SPANCONF' in k or 'CONTGATE' in k)) if reader else 0
    cache=(4096*8223 if k=='A-precast' else 256*4*(2+8+32+1))*b
    check(c['aux']==aux and c['cache']==cache and cache+aux<c['peak']<=c['reserved']<=.73*8192*MIB,'serving bytes')
    ops=c['ops']
    check(len(ops)>0 and all(name and ns>=0 for name,ns in ops) and sum('nl5_step' in name for name,_ in ops)==int(reader),'CUPTI launches')
    return stream

def step_check(c,seed,k,b,prefix,stream,delta):
    check(len(c['evidence'])==b,'reference size')
    ref=bytearray()
    for i,row in enumerate(c['evidence']):
        start=96*i
        x=prefix[i]+stream[start:start+31]
        ev=row['events']
        check(all((0<=e[0]<len(x) and x[e[0]] in b'.!?\n' and (not e[3] or e[4]>=(delta['gate_tau'] if 'CONTGATE' in k else delta['tau'] if 'TAU' in k else -1e25))) for e in ev),'bulk reference events')
        dense=bytearray.fromhex(row['dense'])
        check(len(dense)==32,'dense bytes')
        copy=bytearray(32)
        action=bytearray(32)
        for p,src,chain,dst,s in ev:
            if p>=8191:action[p-8191]=1 if dst else 2
        for p,y in replay(ev,k)[1].items():
            for j,ch in enumerate(y.encode(),p-8191):
                if 0<=j<32:copy[j]=dense[j]=ch
        ref+=dense+copy+action
    check(ref.hex()==c['bulk'] and len(stream)==len(ref),'reference replay')
    counts=[0]*3
    for i,(x,y) in enumerate(zip(stream,ref)):
        counts[(i%96)//32]+=int(x!=y)
    check(c['diffs']==counts,'parity counts')
    diffs=struct.unpack(f'<{b*32}f',bytes.fromhex(c['deltas']))
    check(min(diffs)>=0 and max(diffs)==c['max_abs'] and
          c['max_dense']==max(v for j,v in enumerate(diffs) if not stream[j//32*96+32+j%32]),'logit deltas')
    return counts

def serving(ctx,tables,meters):
    pool=prose.pool(split(ctx.plan,'test'))
    arms=ctx.arms
    for seed in SEEDS:
        streams=[prose.generate(seed,8192,8000,s,pool,16) for s in prose.SUITES]
        prefix=[x for rows in zip(*streams) for x,m in rows]
        data=read('D'+str(seed))
        met=meters[f'serving_{seed}']
        check(data['seed']==seed and data['tiling']==['qkv',64] and not data['reduced'] and not data['tf32'] and
              len(data['cells'])==len(met)==5*len(arms),'serving schedule')
        for i,b in enumerate(BATCHES):
            cells=data['cells'][len(arms)*i:len(arms)*(i+1)]
            start=(i+SEEDS.index(seed))%len(arms)
            check([z['arm'] for z in cells]==arms[start:]+arms[:start],'rotation')
            rows={}
            for c in cells:
                k=c['arm']
                ctx.model(c,seed,k)
                check(c['batch']==b,'serving batch')
                stream=check_stream(c,prefix,k,b)
                ident=dict(seed=seed,arm=k,B=b)
                if k in ctx.readers:
                    a,d,e=step_check(c,seed,k,b,prefix,stream,ctx.delta[seed])
                    tables['PARITY'].append(dict(**ident,bytes=len(stream),greedy=a,copy=d,action=e,
                                                max_dense=c['max_dense'],max_all=c['max_abs']))
                for j,(name,ns) in enumerate(c['ops']):
                    tables['DEVICE_OPS'].append(dict(**ident,index=j,operation=name,ns=ns))
                rows[k]=dict(**ident,**met[f'{k}/{b}'],peak=c['peak'],ops=len(c['ops']),aux=c['aux'],cache=c['cache'],
                    device_ns=sum(z[1] for z in c['ops']),reader_ns=sum(ns for name,ns in c['ops'] if 'nl5_step' in name))
            rates(rows,b)
            tables['SERVING'].extend(rows[k] for k in arms)
    for b in BATCHES:
        rows={}
        for k in arms:
            cells=[r for r in tables['SERVING'] if r['arm']==k and r['B']==b]
            rows[k]=dict(B=b,arm=k,peak=max(c['peak'] for c in cells),ops=statistics.median(c['ops'] for c in cells),
                         wins=sum(c['win'] for c in cells),**{u:sum(c[u] for c in cells) for u in ('ns','twice_mW_ns','tokens','samples')})
        rates(rows,b)
        tables['POOLED'].extend(rows.values())

def timing(ctx,tables):
    data=read('timing')
    pool=prose.pool(split(ctx.plan,'test'))
    vocab=names(ctx.plan)
    check([(z['seed'],z['t'],z['arm']) for z in data]==[(s,t,k) for s in SEEDS for t in LONG for k in ctx.arms if not (k=='A-precast' and t==262144)],'timing schedule')
    for z in data:
        s,t,k=z['seed'],z['t'],z['arm']
        ctx.model(z,s,k)
        check(z['pin']==next(generate(s+580000,t,'one',pool,vocab))[1]['pin'],'timing prompt')
        ns=z['ns']
        a=k==ctx.arms[0]
        check(len(ns)==3 and min(ns)>0 and 0<z['peak']<=z['reserved']<=z['board']*.73 and
              (not a or (t+7)*32768+256*MIB<min(z['board']*.73,5632*MIB)) and len(bytes.fromhex(z['answer'][0] if a else z['answer'][k][0]))==7,'timing bounds')
        median=statistics.median(ns)
        tables['TIMING'].append(dict(seed=s,T=t,arm=k,median_ns=median,ms=median/1e6,tok_s=(t+7)*1e9/median,
                                     peak=z['peak'],MiB=z['peak']/MIB,kv_bytes=(t+7)*4096 if a else 0))
    for t in LONG:
        for k in ctx.arms:
            cells=[r for r in tables['TIMING'] if r['arm']==k and r['T']==t]
            if not cells:
                check(t==262144 and k=='A-precast' and (t+7)*32768+256*MIB>=5632*MIB,'A skip')
                continue
            median=statistics.median(c['median_ns'] for c in cells)
            tables['PREFILL'].append(dict(T=t,arm=k,ms=median/1e6,tok_s=(t+7)*1e9/median,MiB=max(c['MiB'] for c in cells)))
