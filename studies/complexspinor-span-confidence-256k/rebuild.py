"""Deterministic stdlib reconstruction of primary and diagnostic tables."""
import os,sys,json
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storage import check
from context42 import Context,validate_inputs,signed
from audit_perf import workers,timing,serving
from audit_grid import grid
from audit_long import reduce_long,LONG
from audit_stress import stress
from reference import audit
from dataio import publish,encoded,match

def decisions(ctx,t):
    results={(r['T'],r['arm']):r for r in t['LONG'] if r['task']=='all'}
    gates=dict(worker_energy_J=sum(r['joules'] for r in t['WORKER_ENERGY']),
        active_energy_J=sum(r['joules'] for r in t['SERVING']),arms={},
        elapsed_s=(t['WORKERS'][-1]['release']-ctx.plan['registered_ns'])/1e9,
        reference_diffs=sum(v for r in t['CPU_REFERENCE'] for f,v in r.items() if f.endswith('_diffs')),
        max_distinct=max(r['max'] for r in t['OCCUPANCY'] if r['arm']=='FIFO-128'),
        G1=all(r['all_support']>=100 for r in t['SCORES'] if r['name']!='MINMARG'),
        continuity=all(r['identical']==r['prompts'] for r in t['CONTINUITY']))
    for k in ctx.readers:
        grids=[r for r in t['GRIDS'] if r['arm']==k]
        p=[r for r in t['PARITY'] if r['arm']==k]
        online=[r for r in t['ONLINE'] if r['arm']==k]
        cells=[r for r in t['SERVING'] if r['arm']==k]
        check(len(grids)==2 and sum(r['bytes'] for r in p)==67104 and len(online)==15 and len(cells)==15,'gate coverage')
        wins=sum(r['win'] for r in cells)
        pooled=sum(r['win'] for r in t['POOLED'] if r['arm']==k)
        gates['arms'][k]=dict(G2_32=k.endswith('-32') and all(results[x,k]['accuracy']>=.90 for x in LONG[2:]),
            G4=all(r['G2']==10 and r['G5']==22 and r['lost']==0 and r['cuts']==240 for r in grids),
            G6=wins==15 and pooled==5,paired_wins=wins,pooled_wins=pooled,
            serving_bytes=sum(r['bytes'] for r in p),serving_diffs=sum(r['greedy']+r['copy']+r['action'] for r in p),
            positions=sum(r['positions'] for r in online),online_diffs=sum(v for r in online for f,v in r.items() if f.endswith('_diffs')))
    gates['G7']=gates['reference_diffs']==0 and all(r['serving_diffs']==r['online_diffs']==0 for r in gates['arms'].values())
    return gates

def build(write=False):
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only audit required')
    ctx=Context()
    ctx.preflight()
    t=defaultdict(list)
    validate_inputs(ctx,t)
    meters=workers(ctx,t)
    timing(ctx,t)
    serving(ctx,t,meters)
    stress(ctx,t)
    audit(ctx,t)
    grid(ctx,t)
    reduce_long(ctx,t)
    check(not ctx.dev&ctx.test and len(ctx.test)==11520+4*1152+576,'test overlap')
    t['DISJOINT'].append(dict(dev=len(ctx.dev),test=len(ctx.test),dev_sha=signed(ctx.dev),test_sha=signed(ctx.test),overlap=len(ctx.dev&ctx.test)))
    gates=decisions(ctx,t)
    publish(t,write)
    content=encoded(gates)
    if write:Path('DECISIONS.json').write_bytes(content)
    else:
        match(Path('DECISIONS.json').read_bytes(),content,'decisions')
        check({p.stem for p in Path('.').glob('*.csv')}==set(t),'derived inventory')
    return t,gates

if __name__=='__main__':print(json.dumps(build(True)[1],indent=2))
