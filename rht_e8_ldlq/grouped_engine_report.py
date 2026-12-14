"""Validate the grouped extension independently of the row-scale receipts."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT, RESULTS, SHA, sha, path, check, np
from grouped_engine import PACKS, CONTROL, wide_packs


def read(stem):
    return json.loads((RESULTS/(stem+'.json')).read_text())


def verify(require_a8=True,wide=False):
    packs=wide_packs() if wide else PACKS
    stem='wide_engine' if wide else 'grouped_engine'
    speed=read(stem+'_time')
    base=read(stem+'_check')
    san=read(stem+'_sanitize')
    controls=read('engine_time')['methods']
    fits=read('fit-widegroups' if wide else 'fit-grouped')['fits']
    for r in (base,san,speed):
        check(0<r['rss_kib']<=800*1024 and r['checkpoint_sha256']==SHA and
              r['prompt']==[1116,446],'grouped inputs')
    check(not base['asan_ubsan'] and san['asan_ubsan'] and base['methods']==san['methods']
          and set(base['methods'])==packs.keys(),'grouped instrumentation')
    check((speed['warmup_trials'],speed['measured_trials'],speed['measured_tokens'])==(1,5,12),
          'grouped protocol')
    sched={(m,t,False) for m in packs|CONTROL for t in (1,2,4,8)}
    check(len(speed['rounds'])==6 and all(len(r['order'])==16 and
          set(map(tuple,r['order']))==sched for r in speed['rounds']),'grouped rounds')
    check(set(speed['methods'])==(packs|CONTROL).keys(),'grouped inventory')
    for m,d in speed['methods'].items():
        check(d['sha256']==sha(path(m)) and len(d['ids'])==14,'grouped payload')
        if m in packs:
            p=base['methods'][m]
            check(p['sha256']==d['sha256']==fits[m]['sha256'] and
                  p['hashes']['logits']==d['prefix3_sha256'],'grouped replay')
            check(p['threads']==[1,8] and p['projections']==210 and p['steps']==3 and
                  p['mismatches']==p['max_ulp']==0,'grouped parity')
            check(p['compared_per_thread']==dict(ids=3,raw=466560,rotated=293760,
                  ticks=293760,step=360,logits=147456),'grouped coverage')
            if require_a8:
                a8=read('a8-'+m)
                check(a8['weights_sha256']==p['sha256'] and a8['prefix2_sha256']==p['prefix2_sha256'],
                      'grouped batch vs decode')
        else:
            for key in ('sha256','full_logits_sha256','ids'):
                check(d[key]==controls[m][key],'grouped controls')
        check(set(d['threads'])=={'1','2','4','8'},'grouped thread counts')
        for nt,row in d['threads'].items():
            stats=row['rescue_and_worker_tiles']
            check(len(stats)==5 and all(len(z)==int(nt)+1 and sum(z[1:])-z[0]==14*2892
                  for z in stats),'grouped tiles')
            ns=np.array(row['ns'])
            check(ns.shape==(5,2) and np.all((ns[:,0]>0)&(ns[:,1]>ns[:,0])),'grouped times')
            for scope,data in zip(('linear','full'),ns.T):
                ms=data/12/1e6
                for unit,vals in [('ms_per_token',ms),('tokens_per_second',1000/ms)]:
                    q1,median,q3=np.quantile(vals,[.25,.5,.75])
                    check(row[scope][unit]==dict(q1=q1,q3=q3,median=median,iqr=q3-q1),
                          'grouped quartiles')
    return speed


def report(d,wide=False):
    packs=wide_packs() if wide else PACKS
    stem='wide_engine' if wide else 'grouped_engine'
    size=128 if wide else 64
    loads=[r['load'][0] for r in d['rounds']]+[d['load_end'][0]]
    text=[f'# Two scales per row on the packed H{size} decoder','',
          'The G checkpoints keep the D rank bytes and replace each FP32 row scale with two FP16 scales. '
          'Each covers half the input channels. The [specialization](grouped_engine.c) reads the same '
          '12- or 15-byte packets of eight E8 ranks as the packed kernel. Width 1536 splits cleanly after twelve '
          'packets. Width 576 splits its fifth packet at channel 288. The kernel assigns its first eight '
          'VNNI dwords to the left accumulator and the other eight to the right. Each side removes its '
          'own dictionary bias and applies its scale in FP64. The [adaptive pool and fused activation '
          'conversion](ENGINE.md) use the same schedule. '
          + ('The H128 build combines neighboring H64 blocks with a final normalized butterfly before measuring the activation peak. '
             'The last block of a 576-channel input stays H64. ' if wide else '')
          + 'These are separate shared-host trials. Compare methods within this table.','',
          '## Interleaved measurements','',
          'Each round shuffles the 16 cases. Five rounds follow one discarded warmup under concurrent '
          'study workloads. Each trial uses prompt IDs 1116 and 446 and times 12 greedy steps. '
          f'Sampled one-minute loads span {min(loads):.2f} to {max(loads):.2f}. '
          'The linear subtotal includes all 210 projections and 120 input conversions per token. '
          'Full includes the transformer, tied FP32 vocabulary head and greedy selection. '
          'Values are medians [IQR width] over trial averages. Throughput uses the reciprocal of each '
          f'trial average. [Raw nanoseconds, trial order and quartiles](results/{stem}_time.json).','',
          '| Payload | Threads | Linear ms/tok | Linear tok/s | Full ms/tok | Full tok/s |',
          '|---|---:|---:|---:|---:|---:|']
    for m,label in zip(packs|CONTROL,[f'RHT{size} E12 G',f'RHT{size} E15 G','INT2 WS','Q2_K']):
        for t,r in d['methods'][m]['threads'].items():
            cells=[label,t+'T']
            for scope in ('linear','full'):
                for unit in ('ms_per_token','tokens_per_second'):
                    v=r[scope][unit]
                    cells.append(f"{v['median']:.6f} [{v['iqr']:.6f}]")
            text.append('| '+' | '.join(cells)+' |')
    text.extend(['','## Verification','',
                 'The [NumPy reference](engine.py) broadcasts each scale over its half-row before '
                 'a direct FP64 matrix product. Both grouped payloads at 1T and 8T matched exactly '
                 'on two real prefix tokens and one greedy continuation across every projection. '
                 'That covers 1,866,240 raw dots, 1,175,040 transformed floats, 1,175,040 INT8 ticks, '
                 '1,440 activation steps, 589,824 logits and 12 greedy choices. '
                 f'[Optimized](results/{stem}_check.json) and '
                 f'[ASan + UBSan](results/{stem}_sanitize.json) trace digests agree. '
                 'The two scalar controls reproduced the prior 14-token logit hashes.',''])
    (ROOT/(stem.upper()+'.md')).write_text('\n'.join(text))


if __name__=='__main__':
    report(verify())
    report(verify(wide=True),wide=True)
