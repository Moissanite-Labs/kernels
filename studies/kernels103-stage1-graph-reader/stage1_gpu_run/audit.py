"""Offline post-run verification and added diagnostics. Run with python3 -I -B audit.py."""
import sys, json, hashlib, gzip
from collections import defaultdict, Counter
from pathlib import Path
D = Path(__file__).resolve().parent
H = D.parent / "stage1_harness"
sys.path.insert(0, str(H))
from benchmark_gen import evaluation, Output
from training_data import batches
from graph_ledger import Ledger, Event
from causal_span_tokenizer import clauses
from run_gpu_stage1 import score, verdict, fingerprint
from arms_spec import ARMS, SEEDS
from telemetry import integrate

def need(condition, *why):
    if not condition:
        raise ValueError(why)

def read(file):
    return json.loads(file.read_bytes())

def training_context(seed):
    cnt=Counter()
    for batch,idx,_ in batches(seed,384):
        text,g,_=batch[idx-1]
        if b'second mentor' not in text: continue
        ledger=Ledger()
        for _,ev,_ in batch[:idx-1]: ledger.apply(ev)
        cnt['cross']+=1
        cnt[g.op]+=1
        cnt['live_key']+=g.triple[:2] in ledger.rows
        cnt['exact_delete']+=g.op=='RETRACT' and ledger.get(*g.triple[:2])==g.o
        cnt['second']+=[x for x in ledger.snapshot() if x[1]==0][1][:2]==g.triple[:2]
        cnt['sixteen']+=len(ledger.rows)==16
    return cnt

def cat(g,p):
    if not p.valid():
        return 'empty'
    if g.triple == p.triple:
        return 'exact'
    if (g.o,g.r,g.s) == p.triple:
        return 'reverse'
    if (g.s,g.o) == (p.s,p.o):
        return 'relation'
    if g.s == p.s and g.r == p.r:
        return 'object'
    if g.o == p.o and g.r == p.r:
        return 'subject'
    return 'other'

def analyse(c, out, arm, m, lines):
    z = Counter(m)
    q, rel = out.query
    if arm == 'B':
        z['empty_target' if not c.target else 'named_target']+=1
        z['empty_spell' if not out.answer else 'named_spell']+=1
        z['empty_hit' if not c.target else 'named_hit']+=m['correct']
        z['same_length']+=len(out.answer)==len(c.target)
        z['char_match']+=sum(a==b for a,b in zip(c.target,out.answer))
        z['target_letters']+=len(c.target)
        return z, 'match' if m['correct'] else ('miss_name' if c.target else 'miss_empty'), []
    qt = ('invalid' if not q else 'exact' if out.query==c.query else
          'source' if rel==c.query[1] else 'relations' if q==c.query[0] else 'both')
    z['query_'+qt]+=1
    tab=Ledger()
    # Additional diagnostic with all background actions suppressed on the frozen tape.
    quiet=Ledger()
    origin={}
    live_del=quiet_del=False
    path=list(c.chain)
    last=path[-1]
    edits=[]
    peak=0
    gold=Ledger()
    for j,(g,p,k) in enumerate(zip(c.labels,out.events,c.kinds,strict=True)):
        key=g.triple[:2]
        if k=='prose':
            if p.op in ('WRITE','RETRACT'): z['prose_'+p.op]+=1
            if not p.valid() or p.op not in ('WRITE','RETRACT'):
                continue
        else:
            chq=quiet.apply(p)
            if g.op=='RETRACT':
                quiet_del=(p.triple==g.triple and chq.effect=='DELETED' and chq.old==g.o)
            if arm=='3b':
                z['snap_count']+=1
                z['snap_equal']+=tab.snapshot()==gold.snapshot()
                if k!='fact':
                    z['tail_equal']+=tab.snapshot()==gold.snapshot()
                    z['tail_slots']+=len(tab.rows)
                    z['tail_gold_slots']+=len(gold.rows)
                    z['tail_gold_retained']+=len(set(tab.snapshot()) & set(gold.snapshot()))
                gold.apply(g)
        if k in ('cross_update','cross_retract'):
            before=tab.snapshot()
            mentors=[e for e in before if e[1]==0]
            z['second_mentor_key']+=len(mentors)>1 and mentors[1][:2]==key
            z['second_mentor_exact']+=len(mentors)>1 and mentors[1]==last
            z['key_present']+=key in tab.rows
            z['source_available']+=any(g.s in (s,o) for s,r,o in before)
            z['old_available']+=any(last[2] in (s,o) for s,r,o in before)
            z['source_copied']+=p.s==g.s
            z['object_copied']+=p.o==g.o
            z['from_endpoint']+=any(p.s in (s,o) for s,r,o in before)
            z['both_available']+=any(g.s in (s,o) for s,r,o in before) and (k=='cross_update' or any(g.o in (s,o) for s,r,o in before))
            z['available_but_inexact']+=z['both_available'] and p.triple!=g.triple
            z['live_but_inexact']+=tab.get(*key)==last[2] and p.triple!=g.triple
            z['second_but_inexact']+=len(mentors)>1 and mentors[1]==last and p.triple!=g.triple
            z['no_mentor']+=not mentors
            z['one_mentor']+=len(mentors)==1
            need(g.s.encode() not in lines[j] and (k!='cross_retract' or g.o.encode() not in lines[j]),c.key)
        prior=tab.get(*key)
        change=tab.apply(p)
        peak=max(peak,len(tab.rows))
        wrote=change.effect in ('INSERTED','UPDATED')
        deleted=change.effect=='DELETED'
        if change.evicted:
            origin[change.evicted[:2]]='evicted'
            z['evict_by_'+k]+=1
            if change.evicted in c.chain: z['evicted_original_path']+=1
        if wrote or deleted:
            origin[p.triple[:2]]='later_'+k
        if change.effect=='LOW': z['low_'+k]+=1
        if k=='prose': continue
        category=cat(g,p)
        z['op_'+g.op+'_'+p.op]+=1
        if g.op=='REJECT':
            z['unsafe_write_effect']+=wrote
            z['unsafe_retract_effect']+=deleted
            z['changed_truth']+=(wrote or deleted) and key==last[:2] and prior==last[2] and tab.get(*key)!=prior
        if g.valid():
            z['triple_'+category]+=1
            z[k+'_bind_'+category]+=1
            if k=='fact' and c.bank=='ood':
                form=lines[j].split(b' ')[0].decode()
                z[form+'_n']+=1
                z[form+'_'+category]+=1
                z[form+'_wrote_exact']+=category=='exact' and wrote
        if g.op in ('WRITE','RETRACT'):
            why=('bind_'+category if category!='exact' else 'policy_'+p.op if p.op!=g.op
                 else 'low' if change.effect=='LOW' else 'missing' if change.effect=='MISSING' else 'applied')
            origin[key]=why
            if g.op=='WRITE': z['required_'+why]+=1
            if k!='fact':
                live=prior==last[2]
                if not live: z['old_wrong' if prior else 'old_absent']+=1
                z['old_live']+=live
                z['tail_bound']+=category=='exact'
                z['tail_gate']+=p.op==g.op
                z['tail_live_bound']+=live and category=='exact'
                z['tail_live_gate']+=live and p.op==g.op
                if g.op=='WRITE':
                    path[-1]=g.triple
                else:
                    live_del=deleted and category=='exact' and change.old==g.o
                z['edit_'+('no_old' if not live else 'binding' if category!='exact'
                           else 'policy' if p.op!=g.op else 'ok' if wrote or deleted else 'admission')]+=1
        if k!='fact':
            edits.append([j,k,g[:4],p[:4],prior,change.effect])
    z['max_slots']=peak
    if not c.target:
        need(live_del==bool(m.get('deleted_live',0)),c.key)
    def check_path(ledger,del_ok):
        ans,broken=ledger.read(*c.query,path)
        good=(ans==c.target and (bool(c.target) or del_ok))
        strict=good and broken==(0 if c.target else len(path))
        return good, strict, broken
    hit, strict, br=check_path(tab,live_del)
    qhit,qstrict,_=check_path(quiet,quiet_del)
    z['fix_query_correct']+=hit
    z['fix_query_strict']+=strict
    z['quiet_strict']+=qstrict and qt=='exact'
    z['quiet_query_strict']+=qstrict
    z['quiet_gain']+=qstrict and not strict
    z['quiet_loss']+=strict and not qstrict
    need((qt=='exact' and strict)==bool(m['chain_correct']),c.key)
    outcome=('ok' if strict else 'edit' if not c.target and (not br or br==len(path)) and not live_del
             else origin.get(path[br-1][:2],'absent') if br else 'edit')
    z['path_'+outcome]+=1
    why='query' if qt!='exact' else outcome
    z['strict_'+why]+=1
    return z, why, edits

def run():
    config=read(D/'config.json')
    allres=read(D/'results.json')
    need(config['system_uj'] is None and read(D/'teardown.json')==dict(allocated_bytes=0,reserved_bytes=0))
    need(config['splits']==read(H/'fixtures/splits.json'))
    need(config['replay']==fingerprint(read(H/'fixtures/replay102.json')))
    need(config['source']=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in H.glob('*.py')})
    groups=defaultdict(Counter)
    common={}
    spell=defaultdict(Counter)
    paired={}
    n=0
    with gzip.GzipFile(str(D/'case_audit.jsonl.gz'),'wb',mtime=0) as dest:
        for seed in SEEDS:
            common.clear()
            cases=list(evaluation(seed))
            data=[list(clauses(c.text)) for c in cases]
            digests=[hashlib.sha256(c.text).hexdigest() for c in cases]
            for a in ARMS:
                name=f'{seed}-{a}'
                print(name,flush=True)
                recorded=read(D/(name+'.json'))
                need(recorded==allres['results'][str(seed)][a],name)
                split={}
                with gzip.open(D/(name+'.jsonl.gz'),'rt') as f:
                    for c,lines,digest,line in zip(cases,data,digests,f,strict=True):
                        n+=1
                        r=json.loads(line)
                        need((seed,a,c.key,digest)==(r['seed'],r['arm'],r['key'],r['input_sha256']),name,c.key)
                        unit=c.bank+'/'+str(c.tokens)
                        u=split.setdefault(unit,{'runtime':Counter(),'metrics':Counter(),'branches':{}})
                        ev,(s,rels),answer=r['output']
                        out=Output(tuple(Event(*e) for e in ev),(s,tuple(rels)),answer)
                        m=score(c,out,common,u,a)
                        need(dict(m)==r['metrics'],name,c.key)
                        u['metrics'].update(m)
                        u['branches'].setdefault(c.branch,Counter()).update(m)
                        t=u['runtime']
                        points=r['power_ns_mw']
                        area=integrate(points)
                        wall=points[-1][0]-points[0][0]
                        j=area/2e12
                        need(wall==r['wall_ns'] and j==r['board_j'] and r['nvml_samples']==len(points)
                             and r['system_j'] is r['system_j_per_correct'] is None
                             and r['nvml_avg_power_w']==j*1e9/wall
                             and r['energy_j_per_correct']==(j if m['correct'] else None)
                             and r['ns']['prefill_ns']==r['ns']['encoder_ns']+r['ns'].get('head_ledger_ns',0),c.key)
                        t.update(r['ns'])
                        t.update(dict(wall_ns=wall,twice_pj=area,samples=len(points),bytes=len(c.text),
                                      clauses=len(lines),native_tokens=c.tokens))
                        t['peak_bytes']=max(t['peak_bytes'],r['peak_bytes'])
                        z,why,edits=analyse(c,out,a,m,lines)
                        if a=='B': spell[c.bank, a, str(seed)][answer]+=1
                        peak=z.pop('max_slots',0)
                        z['samples_two']+=len(points)==2
                        for key in [(a,c.bank),(a,c.bank,c.branch),(a,str(seed),unit),(a,str(seed),unit,c.branch)]:
                            v=groups[' '.join(key)]
                            v.update(z)
                            if a!='B': v['max_slots']=max(v['max_slots'],peak)
                        row=[c.key,a,len(c.chain),c.target,answer,out.query,why,edits]
                        dest.write((json.dumps(row,separators=(',',':'))+'\n').encode())
                        paired.setdefault(c.key,{})[a]=[m['correct'],m.get('chain_correct')]
                for unit,u in split.items():
                    v=recorded[unit]
                    need(u=={k:w for k,w in v.items() if k!='serving'},name,unit)
                    rt=u['runtime']
                    serv=v['serving']
                    joules=rt['twice_pj']/2e12
                    hits=u['metrics']['correct']
                    need(serv['system_j'] is serv['system_j_per_correct'] is None and serv['board_j']==joules and
                         serv['energy_j_per_correct']==(joules/hits if hits else None) and
                         serv['nvml_avg_power_w']==joules*1e9/rt['wall_ns'] and
                         serv['peak_vram_mib']==rt['peak_bytes']/2**20,name,unit)
    need(n==8064 and len(paired)==1008)
    # Restore the harness Counter semantics lost in JSON. Absent system_uj fails the gate.
    for seedrow in allres["results"].values():
        for armrow in seedrow.values():
            for record in armrow.values():
                record["runtime"]=Counter(record["runtime"])
    need(verdict(allres['results'])==allres['gates'])
    for k,v in paired.items():
        for a,(ok,strict) in v.items():
            z=groups[a+' '+k.split('/')[0]]
            z['wins']+=ok>v['0'][0]
            z['losses']+=ok<v['0'][0]
            if a!='B':
                z['strict_wins']+=strict>v['0'][1]
                z['strict_losses']+=strict<v['0'][1]
    info={'cases':n,'groups':groups,'spellings':{' '.join(k):v for k,v in spell.items()},
          'training_context':{s:training_context(s) for s in SEEDS}}
    (D/'audit.json').write_text(json.dumps(info,sort_keys=True,separators=(',',':'))+'\n')
    print('PASS',n,'cases, 96 groups, timing, traces, online metrics, replay, gates and teardown')
if __name__=='__main__':
    run()
