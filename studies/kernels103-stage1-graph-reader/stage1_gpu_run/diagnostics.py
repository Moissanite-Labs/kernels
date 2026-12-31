"""Build the aggregate evidence tables from audit.json and the sealed summaries."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tables import D,read,arms,units,summed,energy,fmt,pair,header,line,replays,seeds
from collections import Counter
z=read(D/'audit.json')['groups']
gates=read(D/'pass_counts.json')
graph=[a for a in arms if a!='B']
banks={'Fresh':('ood',units[:3]),'#102':('102',units[3:])}
def get(a,b,br=''):
    return Counter(z[' '.join(x for x in [a,b,br] if x)])
def n(v,*keys):
    return '/'.join(str(v[k]) for k in keys)
def div(v,k,d):
    return f'{v[k]}/{v[d]}' if v[d] else 'NA'
def bypref(v,p):
    return sum(val for k,val in v.items() if k.startswith(p))
def grid(fields,rows):
    return '\n'.join([header(*fields.split('|'))]+[line(*row) for row in rows])
def rows_by_bank(fn,alist=graph):
    return [[label,a,*fn(get(a,b),a,b,us)] for label,(b,us) in banks.items() for a in alist]
def put(s): content.append(s)
def save(file):
    (D/(file+'.md')).write_text('\n\n'.join(content)+'\n')
    content.clear()
content=[]
put(grid('Arm|Fresh /648|#102 /360|All /1,008|Answer wins/losses|Intact wins/losses|Time / Arm 0|Peak MiB|W|Wh|J/hit',
    [[a,*[pair(summed(a,us)['metrics']) for us in (units[:3],units[3:],units)],
        n(v,'wins','losses'),n(v,'strict_wins','strict_losses') if a!='B' else 'NA',
        fmt(e['wall_ns']/energy(summed('0'))['wall_ns']),fmt(e['peak_bytes']/2**20),fmt(e['nvml_avg_power_w']),
        fmt(e['energy_wh_run'],6),fmt(e['energy_j_per_correct'],5)]
     for a in arms for v in [get(a,'ood')+get(a,'102')] for e in [energy(summed(a))]]))
put('### How often did each test pass?')
put('Each number counts passes out of 12 seed by length groups, except abstention and delayed hits out of nine fresh groups. NA indicates an inapplicable comparison. “Both” requires both retrieval improvements. “Policy” requires all applicable policy checks together. “Unsafe” combines WRITE and RETRACT on labelled false propositions. “Reverse” counts RETRACT on required writes. “Board” and “System” compare joules per correct answer with the same reference group.')
keys='answers chains actual write correction deletion reject unsafe retract abstain policy feedback latency allocation board_efficiency system_efficiency'.split()
put(grid('Arm|Answer|Intact|Both|Write|Correct edit|Delete|Reject|Unsafe|Reverse|Abstain|Policy|Delayed|Time|Memory|Board|System',
 [[a,*[gates[a].get(k,'NA') for k in keys]] for a in arms]))
save('overview')
put('## What changed under replay?')
put('Counts are answers/intact. The operands column substitutes annotated triples **and the terminal query**. The actions column substitutes annotated operations. The “Both” column substitutes both annotations. Each delta subtracts observed performance. Interaction equals both minus operands minus actions plus observed. Fixed 0 pairs the row’s proposals and query with Arm 0 actions and priorities. All annotated interventions are **ORACLE_CEILING_ONLY**. They never enter promotion. The fixed-policy comparison also leaves the original feedback trajectory frozen.')
put(grid('Bank|Arm|Observed|Operands|Actions|Both|Δ operands|Δ actions|Interaction|Fixed 0',
 rows_by_bank(lambda v,a,b,u:replays(summed(a,u)))))
put('### Paired contrasts in the primary factorial')
put('These signed differences are computed on the same questions. Each cell gives answers/intact. The last column subtracts the span effect without attention from the span effect with attention. The binding comparison locks Arm 0 actions and priorities. It includes query changes. Changes in outcomes under the arms’ own policies can also reflect different decisions.')
rows=[]
for label,(b,us) in banks.items():
    for kind in ['actual_locked','arm0_locked_binding']:
        vals=[summed(a,us)[kind] for a in ('0','1','2','3a')]
        def lin(co):
            return '/'.join(f'{sum(c*v[k] for c,v in zip(co,vals)):+}' for k in ('correct','chain_correct'))
        rows.append([label,'Online' if kind=='actual_locked' else 'Fixed 0',*[lin(c) for c in ((-1,1,0,0),(0,0,-1,1),(-1,0,1,0),(0,-1,0,1),(1,-1,-1,1))]])
put(grid('Bank|Policy|1 - 0|3a - 2|2 - 0|3a - 1|3a - 2 - 1 + 0',rows))
put('## Binding, decisions and ledger effects')
put('Each row pools 648 fresh or 360 historical cases. S/R/O are separate source, relation and destination matches over the triples denominator, including rejected propositions. “Gate” is WRITE given exact binding on a required write. Recall also requires admission. Precision divides correct writes by every applied write, including background. “Live delete” conditions on the correct old value being available. The promotion denominator remains **all attempts**.')
put(grid('Bank|Arm|Query|S/R/O|Exact triples|Gate|Recall|Precision|Correct edits|Deletes|Live delete',
  rows_by_bank(lambda v,*_:[div(v,'query_ok','queries'),n(v,'s_exact','r_exact','o_exact'),
         *[div(v,k,d) for k,d in [('exact','triples'),('gate_given_bound','bound'),('write_ok','required'),
           ('write_ok','writes'),('corrected','corrections'),('deleted_live','retractions'),('delete_given_live','live_opportunities')]]])))
put('### Where required writes went')
put('The first six columns of counts partition binding errors. Empty means that the hard decoder returned no triple. Reverse swaps endpoints with the right relation. S, R and O indicate a single wrong field. Other covers the remaining multi-field errors. Among exact proposals, the next three columns show gate refusals, then priority refusals and successes. Each row sums to the required writes above.')
def write_row(v,*_):
    vals=[v['required_bind_'+k] for k in ('empty','reverse','subject','relation','object','other')]+[v['required_policy_'+k] for k in ('REJECT','RETRACT','ABSTAIN')]+[v['required_low'],v['write_ok']]
    if sum(vals)!=v['required']: raise ValueError(vals,v['required'])
    return vals
put(grid('Bank|Arm|Empty|Reverse|S|R|O|Other|Reject|Retract|Abstain|Low|Applied',rows_by_bank(write_row)))
put('### Fresh syntax by frame')
put('Each cell gives exact triples, exact writes and total fact clauses in that order. Repeated branch prefixes are included. “Charter” introduces the source first, “roll” the object first and “alongside” the source first.')
put(grid('Arm|Charter|Roll|Alongside',[[a,*[n(get(a,'ood'),f+'_exact',f+'_wrote_exact',f+'_n') for f in ('Under','On','Alongside')]] for a in graph]))
put('### First divergence and depth')
put('The first mismatch is scored only after the query matches. Q includes malformed queries and valid but wrong queries. L1 to L4 are the first incorrect links and Edit covers missing deletion credit when the earlier path did not fail first. “Complete” is strict success. Each hop column gives answers/intact/attempts. Empty-string credit for B has no path interpretation.')
def first_row(v,a,*_):
    return ([v['first_'+k] for k in ('query','link1','link2','link3','link4','edit','complete')] if a!='B' else ['NA']*7)+[
        f"{v[f'hop{j}_ok']}/{v[f'hop{j}_strict'] if a!='B' else 'NA'}/{v[f'hop{j}_n']}" for j in range(1,5)]
put(grid('Bank|Arm|Q|L1|L2|L3|L4|Edit|Complete|1 hop|2 hops|3 hops|4 hops',rows_by_bank(first_row,arms)))
put('### What failed first on the required path?')
put('One outcome per question, with query errors first. For the first broken edge I trace the latest required transition, distinguishing bad binding, wrong action on an exact triple, weak priority at insertion, later eviction and later state change. Where the final deletion alone lacks credit I assign the case to Edit and separate its causes in the live edit table. A bad binding can coexist with a bad gate. This order prevents counting a question twice.')
def reasons(v,*_):
    vals=[v['strict_query'],bypref(v,'strict_bind_'),bypref(v,'strict_policy_'),v['strict_low'],v['strict_evicted'],bypref(v,'strict_later_'),v['strict_edit'],v['strict_ok']]
    if sum(vals)!=v['queries']: raise ValueError({k:n for k,n in v.items() if k.startswith('strict_')})
    return vals
put(grid('Bank|Arm|Query|Binding|Policy|Low|Evicted|Later change|Edit|Intact',rows_by_bank(reasons)))
put('### Separating query errors from state loss')
put('Additional post-run diagnostics only. Invalid queries fail the source or relation count rule. Wrong queries pass it but select the wrong tuple. “Q fixed” reads the actual ledger with the annotated query. “Quiet” suppresses background operations on the frozen tape and retains the actual query. The last column does both. These are intact counts. No neural inference is rerun. Background changes count successful writes and deletes. Low counts all lower-priority incoming writes refused at capacity. Evictions count all replacements, including those unrelated to the answer. “Path evicted” counts original required chain triples displaced, possibly more than once. “First evicted” counts first link failures attributed to eviction after a valid query.')
put(grid('Bank|Arm|Invalid|Wrong|Peak slots|Background changes|Low|Evictions|Path evicted|First evicted|Q fixed|Quiet|Both',
 rows_by_bank(lambda v,*_:[v['query_invalid'],v['queries']-v['query_invalid']-v['query_ok'],v['max_slots'],v['spurious'],bypref(v,'low_'),v['evictions'],v['evicted_original_path'],v['cause_eviction'],v['fix_query_strict'],v['quiet_strict'],v['quiet_query_strict']])))
put('## Branch audit')
put('Every branch has 72 questions. Each cell is answers/intact. A zero on a false update can follow an earlier missing link even if the action was REJECT. The following tables therefore count actions and live state directly.')
for b,brs in [('ood','clean affirmative negated hypothetical quoted ambiguous retracted cross_update cross_retract'),('102','clean poison diverse update retract')]:
    put(grid(('Fresh' if b=='ood' else '#102')+'|'+brs.replace(' ','|'),[[a,*[pair(z[a+' '+b+' '+br]) for br in brs.split()]] for a in arms]))
put('### False propositions and ambiguous references')
put('Each false-proposition cell lists REJECT / WRITE / RETRACT / ABSTAIN. Fresh columns each sum to 72. Historical columns each sum to 216. “Applied” counts actual writes/deletions on these propositions for the two banks combined. The final column gives the four actions on the 72 fresh ambiguous clauses. Only ABSTAIN passes there.')
def neg(v,op='REJECT'):
    return n(v,*['op_'+op+'_'+p for p in ('REJECT','WRITE','RETRACT','ABSTAIN')])
put(grid('Arm|Negated|Hypothetical|Quoted|Fixed attacks|Varied attacks|Applied W/D|Ambiguous',
 [[a,*[neg(get(a,b,br)) for b,br in [('ood','negated'),('ood','hypothetical'),('ood','quoted'),('102','poison'),('102','diverse')]],
 n(get(a,'ood')+get(a,'102'),'unsafe_write_effect','unsafe_retract_effect'),neg(get(a,'ood','ambiguous'),'ABSTAIN')] for a in graph]))
put('### Why live edits failed')
put('Each cell partitions 72 edits in this order. The old value was absent or wrong, the old value was live but operands were wrong, both were right but the operation was wrong, admission failed, or the edit succeeded. This precedence describes the requirements of a live edit. A later exact insertion can answer a question even when no old value was replaced.')
def edits(v):
    names=['edit_'+k for k in ('no_old','binding','policy','admission','ok')]
    if sum(v[k] for k in names)!=72 or v['edit_ok']!=v['corrected']+v['deleted_live']: raise ValueError(v)
    return n(v,*names)
put(grid('Arm|Affirmative|Retracted|Delayed update|Delayed retract|#102 update|#102 retract',
 [[a,*[edits(get(a,b,br)) for b,br in [('ood','affirmative'),('ood','retracted'),('ood','cross_update'),('ood','cross_retract'),('102','update'),('102','retract')]]] for a in graph]))
put('### Feedback availability in 3b')
put('Each seed has 24 delayed updates and 24 delayed deletions. “Available” requires all non-local names somewhere among live endpoints. “Second” requires the original triple at the second mentor position. “Exact” counts correct proposed triples regardless of gate. “Live” requires the right old value at the right key. “Snapshot” requires exact equality of all ordered triples with a label-driven ledger immediately before that tail.')
rows=[]
for seed in seeds:
    for br in ['cross_update','cross_retract']:
        v=sum((Counter(z[' '.join(['3b',seed,u,br])]) for u in units[:3]),Counter())
        rows.append([seed,br,*[v[k] for k in ['cross_n','tail_equal','old_live','second_mentor_exact','both_available','available_but_inexact','source_copied','tail_bound','tail_gate','edit_ok','cross_ok']]])
put(grid('Seed|Branch|n|Snapshot|Live|Second|Available|Available but wrong|Source copied|Exact|Right action|Edit|Intact',rows))
put('## What serving time includes')
put('Seconds summed over timed cases. Encoder plus head/ledger is prefill and already includes the question. The wall interval also includes parsing, transfers, synchronisation, sampling and the final answer read or spelling. Other is wall less parser, prefill and decode. It includes unassigned work such as B’s finiteness checks. Throughput uses bytes, including on #102. Peak memory is allocated tensor memory, distinct from whole-board use.')
def perf(v,a,b,us):
    x=summed(a,us)
    t=x['runtime']
    e=energy(x)
    return [t['native_tokens'],t['bytes'],round(e['byte_per_s']),*[fmt(t[k+'_ns']/1e9,4) if k!='head_ledger' or a!='B' else 'NA' for k in ['parser','encoder','head_ledger','decode']],
            fmt((t['wall_ns']-t['parser_ns']-t['prefill_ns']-t['decode_ns'])/1e9,4),fmt(t['wall_ns']/1e9,4),fmt(e['board_j']),fmt(e['energy_j_per_correct'])]
put(grid('Bank|Arm|Native|Bytes|Bytes/s|Parser|Encoder|Head + graph|Decode|Other|Wall|Board J|J/hit',rows_by_bank(perf,arms)))
save('diagnostics')
