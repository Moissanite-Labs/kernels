"""Recalculate benchmark quartiles, check parity witnesses and render ENGINE.md."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, SHA, check, np, path, sha
from engine_mutants import MUTATIONS

LABELS={'e12zero_r64L':'RHT64 E12 L','e15zero_r64L':'RHT64 E15 L',
        'int2ws':'INT2 WS','q2k':'Q2_K'}
EXTRA={'e12zero_r64D':'RHT64 E12 D','e15zero_r64D':'RHT64 E15 D'}


def record(file):
    return json.loads((RESULTS/(file+'.json')).read_text())


def verify(require_a8=True,require_loaded=True):
    primary=verify_one(require_a8,False)
    if require_loaded:
        loaded=verify_one(require_a8,True)
        for m,a in primary['methods'].items():
            b=loaded['methods'][m]
            check(a['full_logits_sha256']==b['full_logits_sha256'] and
                  a['ids']==b['ids'],'equal logits across contention levels')
    return primary


def verify_one(require_a8,loaded):
    labels=LABELS|EXTRA if loaded else LABELS
    check_run=record('engine')
    san=record('engine_san')
    mut=record('engine_mutants')
    speed=record('engine_loaded' if loaded else 'engine_time')
    if loaded:
        stall=record('engine_stall')
        check(0<stall['rss_kib']<=800*1024 and set(stall['methods'])==LABELS.keys(),
              'stall model inventory')
        for method,row in stall['methods'].items():
            z=row['rescue_and_worker_tiles']
            check(row['stale_rejected_mask']==254 and len(z)==9 and z[0]>=7 and
                  min(z[1:])>0 and sum(z[1:])-z[0]==3*2892 and
                  row['hashes']==check_run['methods'][method]['hashes'],'stale publication')
        for r,extra in ((check_run,record('engine_d')),(san,record('engine_d_san'))):
            check(r['checkpoint_sha256']==extra['checkpoint_sha256'] and
                  r['prompt']==extra['prompt'] and r['asan_ubsan']==extra['asan_ubsan'] and
                  0<extra['rss_kib']<=800*1024 and set(extra['methods'])==EXTRA.keys(),'D parity')
            r['methods'].update(extra['methods'])
    old=json.loads((ROOT.parent/'e8-unrotated-baseline/results/decode.json').read_text())['methods']
    fits=record('fit-main')['fits']
    check(all(0<d['rss_kib']<=800*1024 for d in (check_run,san,mut,speed)),'engine RSS')
    check(san['asan_ubsan'] and not check_run['asan_ubsan'],'sanitizer')
    check(san['methods']==check_run['methods'],'ASan+UBSan parity')
    check(mut['total']==len(MUTATIONS)==8 and set(mut['killed'])==MUTATIONS.keys()
          and all(mut['killed'].values()),'mutation coverage')
    check(mut['threads']==8 and mut['method']=='e12zero_r64L' and
          mut['sha256']==fits[mut['method']]['sha256'],'mutation fixture')
    for r in (check_run,san,speed):
        check(set(r['methods'])==labels.keys() and r['prompt']==[1116,446] and
              r['checkpoint_sha256']==SHA,'method inventory')
    n=speed['measured_trials']
    length=speed['measured_tokens']
    check((n,length,speed['warmup_trials'])==(7,12,1),'timing policy')
    sched={(m,t,False) for m in labels for t in [1,2,4,8]}
    sched.update((m,8,True) for m in labels if m.startswith('e'))
    check(len(speed['rounds'])==n+1 and all(len(r['order'])==len(sched) and
          set(map(tuple,r['order']))==sched for r in speed['rounds']),'round schedule')
    for m in labels:
        p=check_run['methods'][m]
        d=speed['methods'][m]
        check(p['mismatches']==p['max_ulp']==0 and p['steps']==3 and
              p['threads']==[1,8] and p['projections']==210,'bit parity')
        check(p['compared_per_thread']==dict(ids=3,raw=466560,rotated=293760,ticks=293760,
              step=360,logits=147456),'trace sizes')
        check(d['sha256']==p['sha256']==sha(path(m)) and
              d['prefix3_sha256']==p['hashes']['logits'],'exact benchmark payload and prefix')
        check(set(d['threads'])=={'1','2','4','8'} and len(d['ids'])==length+2,'trials')
        if m in old:
            check(p['sha256']==old[m]['sha256'] and
                  d['full_logits_sha256']==old[m]['full_logits_sha256'],'the unrotated baseline control')
        else:
            check(p['sha256']==fits[m]['sha256'],'RHT fits')
            if require_a8:
                a8=record('a8-'+m)
                check(a8['prefix2_sha256']==p['prefix2_sha256'] and
                      a8['weights_sha256']==p['sha256'],'batch and decode prefixes')
        rows=list(d['threads'].items())
        if m.startswith('e'):
            rows.append(('fixed',d['static8']))
        for k,row in rows:
            nt=8 if k=='fixed' else int(k)
            stats=row['rescue_and_worker_tiles']
            check(len(stats)==n,'stats')
            for result in stats:
                check(len(result)==nt+1 and sum(result[1:])-result[0]==(length+2)*2892,'tiles')
                if k=='fixed' or nt==1:
                    check(result[0]==0,'unexpected replay')
            ns=np.array(row['ns'])
            check(ns.shape==(n,2) and np.all((0<ns[:,0]) & (ns[:,0]<ns[:,1])),'durations')
            for key,vals in zip(('linear','full'),ns.T):
                ms=vals/length/1e6
                for label,data in [('ms_per_token',ms),('tokens_per_second',1000/ms)]:
                    q1,med,q3=np.quantile(data,[.25,.5,.75])
                    check(row[key][label]==dict(q1=q1,median=med,q3=q3,iqr=q3-q1),'quartiles')
    return speed


def report(speed):
    out=['# Fused RHT64 batch-one decode on the i9-11900H','',
         'All timed RHT64 payloads use full block LDLQ and zero escapes. D keeps the initial row scale, while L refines it by Euclidean least squares using FP32 products and FP64 sums. The two have identical rank bytes. '
         'Each of 30 layers converts four distinct inputs. Q/K/V share one conversion and gate/up share another. '
         'The C11 routine reads FP32 activations, applies deterministic signs, runs six Sylvester stages, '
         'scales by 1/8, then rounds to nearest even with a binary64 step of peak / 127. '
         'The unrotated INT2 WS and Q2_K controls share these group boundaries and skip the transform. '
         'the packed kernel supplies the packed AVX-512 VNNI kernels. Q2_K uses its local 84-byte implementation.','',
         '## What the tile scheduler changes','',
         'A persistent pthread team spans one sequence, including the calling thread. '
         'Each group shares a single atomic tile counter. Width 576 uses 64-row tiles and width 1536 uses '
         '32-row tiles. The tied FP32 vocabulary head uses 256-row tiles. '
         'The leader may redo a still-unpublished tile after the queue empties. '
         'Only one completed copy wins the release compare-and-exchange. '
         'A preempted worker can miss entire subsequent groups and rejoin the current one. '
         'The static control uses the same team, tiling, weights and kernels with fixed cyclic ownership '
         'and waits for every assigned tile.','',
         'A worker writes to its own 64-byte-aligned scratch area. Each publication flag has its own line. '
         'The counter and current job pointer are intentionally shared. Read-only worker metadata '
         'has a separate line from leader cursors. After acquire, the leader copies the winning tile '
         'before releasing the next job, which orders the next reuse of that scratch. '
         'Job inputs and flags remain allocated through pthread join to protect late readers. '
         'This layout prevents worker output false sharing by construction. '
         'No hardware coherence counter was measured.','',
         '## Interleaved timings','',
         'Each of seven measured rounds randomly permutes all combinations after a discarded round. '
         'Every trial uses prompt IDs 1116 and 446 followed by 12 greedy steps, with no reuse of old logits. '
         'CLOCK_MONOTONIC_RAW records linear and full durations in C. Linear includes conversion, scheduling, '
         'dot products and rescaling for all 210 projections. Its reciprocal is a subtotal rate. '
         'Full includes embedding, RMS, RoPE, KV attention, residuals, SwiGLU, the tied head and greedy selection. '
         'Both exclude prompt tokens, thread and arena setup, teardown and Python. '
         'Threads use OS scheduling. Study fitting and scoring paused for the first run. Concurrent work resumed for a second run on the same machine. Both runs share the host with outside tasks. Compare arms within each run. CPU frequency and temperature were uncontrolled.','',
         'Each entry gives median [IQR width] over seven trial averages. '
         'Throughput quartiles use individual trial reciprocals. '
         'Replay counts include prompt steps, the head and all seven measured trials. '
         'A replay can be triggered by a normally finishing worker. It does not establish a preemption.','']
    for study,labels,header,file in [
            (speed,LABELS,'Study workloads paused','engine_time'),
            (record('engine_loaded'),LABELS|EXTRA,'Concurrent study workloads','engine_loaded')]:
        start,end=study['rounds'][0]['load'][0],study['load_end'][0]
        combinations=len(study['rounds'][0]['order'])
        out.extend(['### '+header,'',
         f'{combinations} combinations. One-minute host loads were {start:.2f} before and {end:.2f} after timing. '
         f'[Raw trial totals, per-worker tile counts, order and unrounded quartiles](results/{file}.json).','',
         '| Payload | Threads | Linear ms/tok | Linear tok/s | Full ms/tok | Full tok/s | Replays |',
         '|---|---:|---:|---:|---:|---:|---:|'])
        def fmt(a):
            return f"{a['median']:.6f} [{a['iqr']:.6f}]"
        for m,title in labels.items():
            d=study['methods'][m]
            rows=[(k+'T',v) for k,v in d['threads'].items()]
            if 'static8' in d:
                rows.append(('8T static',d['static8']))
            for label,row in rows:
                stats=[fmt(row[key][unit]) for key in ('linear','full')
                       for unit in ('ms_per_token','tokens_per_second')]
                replays=sum(item[0] for item in row['rescue_and_worker_tiles'])
                out.append('| '+' | '.join([title,label,*stats,str(replays)])+' |')
        out.append('')
        out.extend(['The table below pairs the two 8T schedules by measurement round. '
                    'A ratio above one favors the adaptive scheduler. The median of the seven '
                    'paired ratios can differ from the ratio of the two displayed medians.','',
                    '| Payload | Linear static/adaptive time | Linear wins | Full static/adaptive time | Full wins |',
                    '|---|---:|---:|---:|---:|'])
        for m,title in labels.items():
            d=study['methods'][m]
            if 'static8' not in d:
                continue
            a=np.array(d['threads']['8']['ns'])
            b=np.array(d['static8']['ns'])
            wins=(a<b).sum(axis=0)
            r=np.median(b/a,axis=0)
            out.append(f'| {title} | {r[0]:.4f}× | {wins[0]}/7 | {r[1]:.4f}× | {wins[1]}/7 |')
        out.append('')
    out.extend(['## Checks and scope','',
                'The [NumPy oracle](engine.py) decodes all ranks independently and computes FP64 matrix products. '
                'Across four RHT checkpoints, two thread counts and three tokens per run, '
                '3,732,480 raw dots, 2,350,080 rotated floats, 2,350,080 activation bytes, '
                '2,880 steps, 1,179,648 logits and 24 argmax IDs matched exactly, including signs of zeros. '
                'The two scalar baselines add half those counts. Each trial also reproduces all 14 one-thread logit '
                'vectors and greedy choices bit for bit. These are checks on the stated inputs.','',
                'A separate [schedule probe](engine_stall.py) holds all seven helpers immediately before '
                'their first publication. The leader completes the group and advances. The seven helpers then try '
                'to publish the stale outputs. All 28 attempts across the two L and two scalar payloads '
                '[lost as required](results/engine_stall.json), with identical traces. No delay hooks run in timed builds.','',
                'The [optimized](results/engine.json) and [ASan + UBSan](results/engine_san.json) runs '
                'cover both L and the scalar controls at 1T and 8T. D has separate [optimized](results/engine_d.json) and [instrumented](results/engine_d_san.json) receipts. GCC instruments the engine and both kernel objects. '
                'Leak detection is disabled for the Python process. ThreadSanitizer was not used. '
                'All [eight compiled engine mutants](results/engine_mutants.json) were rejected. '
                'The publication mutant simulates a lost tile by giving the compare-and-exchange an incorrect '
                'expected value. The tile coverage mutant omits the last GEMV row of each E8 tile.',''])
    (ROOT/'ENGINE.md').write_text('\n'.join(out))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--skip-a8',action='store_true')
    args=parser.parse_args()
    report(verify(require_a8=not args.skip_a8))
