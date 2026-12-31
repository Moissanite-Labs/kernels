"""Token-exact paired prefill benchmark. Inputs prepared once, no model evaluation cached."""

from core58 import *
from fixtures48 import *


def prepare(enc, ss, lens):
    groups = []
    h = hashlib.sha256()
    for i in range(0, len(ss), WINDOW):
        part = ss[i : i + WINDOW]
        es = enc.encode(part)
        check([lens[s] for s in part] == [len(e.ids) for e in es], "token counts")
        h.update(np.array([x for e in es for x in e.ids], dtype="<i8").tobytes())
        groups.append((part, list(batches(part, es))))
    return groups, h.hexdigest()


def serving_features(enc,p,groups,n):
    out=[None]*n
    for js,(a,b,c,d) in groups:
        x=enc.embed(cuda(a),cuda(b),True)
        cand=candidates(p['ptr'],x,cuda(c))[:len(js)].tolist()
        for j,v in zip(js,cand,strict=True):
            out[j]=(operand(v),None,None)
        del x
    return out
def complete(enc,p,items):
    texts=[anonymize(s,ev) for s,_,_,ev in items]
    values=semantic(enc,texts,p['arm'],p['w'])
    for (_,_,_,ev),z in zip(items,values,strict=True):
        ev[4]=decide(*score(p['arm'],z),p['w'])
def evaluate(enc, chunks, p):
    state = empty(1) if p else None
    proposals = 0
    prompt_ns = 0
    initial = enc.calls
    events = []
    pending = []
    tape = hashlib.sha256()

    def flush():
        nonlocal prompt_ns
        if pending:
            t0 = time.monotonic_ns()
            complete(enc, p, pending)
            prompt_ns += time.monotonic_ns() - t0
            pending.clear()
        if events:
            tape.update(np.asarray(events, dtype="<i8").tobytes())
            scan_chunks(state, events)
            events.clear()

    for ss, groups in chunks:
        if p:
            for text, (op, first, aux) in zip(
                ss, serving_features(enc, p, groups, len(ss)), strict=True
            ):
                ev = op + [1]
                events.append(ev)
                if op[2]:
                    proposals += 1
                    pending.append((text, first, aux, ev))
                if len(pending) == 16 or len(events) == 4 * WINDOW:
                    flush()
        else:
            for js, (a, b, c, d) in groups:
                for j, h in enc.layers(cuda(a)):
                    pass
                enc.net.norm(h)
                del h
    flush()
    return state, proposals, prompt_ns, enc.calls - initial, tape.hexdigest()


@torch.inference_mode()
def run(stage,board,label):
    enc=Frozen('instruct',label)
    seed=SEEDS[0]
    rows=[]
    for part in PARTS:
        select(part)
        ss=corpus(seed)
        lens=dict(zip(ss,[len(e.ids) for e in enc.encode(ss)],strict=True))
        by=partitions(lens)
        for j,n in enumerate(LENGTHS):
            seq=next(episodes(trial(seed,n,3),lens,by))[1]
            size,pin=encoded_identity(seq,lens)
            check(n==size,'length')
            chunks,tokens=prepare(enc,seq,lens)
            padded=sum(data[0].size for ss,groups in chunks for js,data in groups)
            pair=['LOCAL','WINNER']
            for mode in pair if (j+PARTS.index(part))%2==0 else pair[::-1]:
                name=part+'_'+mode+'_'+str(n)
                gc.collect()
                torch.cuda.empty_cache()
                p=chosen(seed) if mode!='LOCAL' else None
                warm=prepare(enc,seq[:256],lens)[0]
                evaluate(enc,warm,p)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                state,proposed,prompt_ns,calls,tape=board.measure(name,n,lambda:evaluate(enc,chunks,p))
                row=dict(bank=BANK[part],n=n,event_sha=tape,key=name,mode=mode,clauses=len(seq),
                       padded=padded,proposed=proposed,prompt_ns=prompt_ns,prompt_batches=calls,
                       allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                       pin=pin,token_sha=tokens,result=sha(state.cpu().numpy().tobytes()) if p else '')
                rows.append(row)
                dump('raw/serving.json',rows)
                print(name,row['allocated']/1048576,'MiB',len(seq),'clauses',proposed,'proposals',flush=True)
                del p,state,warm
            del chunks
    enc.finish()
    del enc.net,enc
