"""Frozen orthogonal interfaces, recurrent reads and counted transport."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from runtime import check, now, save

D, T, COUNT = 32, 8, 256
ALPHA = .625


def orthogonal(device):
    q,r = torch.linalg.qr(torch.randn(D,D,device=device,dtype=torch.float64))
    return q*r.diagonal().sign()


def gap(scores):
    z = scores.topk(2).values
    return z[...,0]-z[...,1]


def fit(symbols,frame,batches,device):
    # All executors see the same training transitions. Learn query and value
    # maps in a fixed interface, with route and final readout supervision.
    query = torch.nn.Linear(D,D,bias=False,device=device)
    read = torch.nn.Linear(D,D,bias=False,device=device)
    halt = torch.nn.Linear(2,1,device=device)
    opt = torch.optim.Adam(list(query.parameters())+list(read.parameters())+
                           list(halt.parameters()),lr=.045)
    book = (symbols@frame).float()
    for i,(src,dst) in enumerate(batches):
        q = F.normalize(query(book[src]),dim=-1)
        scores = q@book.T*18
        w = scores.softmax(-1)
        # A fresh permutation table for every update.
        retrieved = w@book[dst]
        target = F.normalize(read(retrieved),dim=-1)
        label = dst[src]
        start = book[src]
        t = (torch.arange(len(src),device=device)%T+1).float()[:,None]
        mix = ALPHA**t
        s = mix*start+(1-mix)*target
        delta = (1-ALPHA)/ALPHA*mix*(start-target).norm(dim=1,keepdim=True)
        logits = s@book.T
        features = torch.cat([gap(logits)[:,None],delta],1).detach()
        ready = (logits.argmax(-1)==label).float()
        loss = (F.cross_entropy(scores,src)+F.cross_entropy(18*(target@book.T),label)
                + F.binary_cross_entropy_with_logits(halt(features).flatten(),ready,
                    weight=1+4*(1-ready)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if not i:
            before = loss.item()
    frozen = [m.requires_grad_(False).eval().double() for m in (query,read,halt)]
    return (symbols@frame,*frozen),dict(initial=before,final=loss.item(),updates=i+1)


def hidden(k,device):
    # Independent uniform outputs per orbit. Querying any unseen orbit
    # reveals log2(K) bits, requerying an observed orbit reveals zero.
    groups = k//4
    ids = torch.arange(k,device=device)
    secrets = torch.randint(k,(2,groups),device=device)
    return (secrets[:,ids%groups]+(ids//groups)*groups)%k


def write(book,oracle):
    k = len(book)
    addresses = torch.arange(k,device=book.device)
    records = []
    for r in (0,1):
        seen = []
        for i in range(k//4):
            seen.append(oracle(r,i))
        vals = (torch.stack(seen)[addresses%(k//4)]+addresses//(k//4)*(k//4))%k
        records.append(torch.stack([book,book[vals]]))
    return torch.stack(records)


def migrate(a,b,cart,count):
    torch.cuda.synchronize()
    begin = now()
    # Each calibration query discloses one code vector per executor.
    x,y = a[:count].clone(),b[:count].clone()
    u,s,vh = torch.linalg.svd(x.T@y,driver='gesvd' if x.is_cuda else None)
    q = u@vh
    moved = cart@q
    torch.cuda.synchronize()
    elapsed = now()-begin
    return moved,dict(anchors=count,encoder_calls=2*count,svds=1,adapter_bytes=q.numel()*8,
                      align_us=elapsed*1e6,rank=int((s>1e-9).sum().item()),
                      residual=(x@q-y).norm().item())


def queries(table,depth):
    k,device = table.size(1),table.device
    # A random offset between reads supplies the composition program.
    offsets = torch.randint(k,(depth,2*COUNT),device=device)
    choice = torch.randint(2,offsets.shape,device=device)
    choice[:,:COUNT] = choice[:1,:COUNT].clone()
    choice[1,COUNT:] = 1-choice[0,COUNT:]
    state = torch.zeros(2*COUNT,device=device,dtype=torch.long)
    truth = []
    for delta,which in zip(offsets,choice):
        state = table[which,(state+delta)%k]
        truth.append(state)
    return offsets,choice,torch.stack(truth)


def solve(model,cart,program):
    book,query,read,halt = model
    offsets,choice,truth = program
    k = len(book)
    keys,values = cart.unbind(1)
    scores = F.normalize(query(book),dim=-1)@keys.transpose(1,2)
    target = F.normalize(read((18*scores).softmax(-1)@values),dim=-1)
    check(bool(torch.isfinite(target).all()) and float(book.norm(dim=1).max())<1.000001,
          'invalid certificate input')
    policies = ['full','clock','l2','halt','residual']
    state = torch.zeros(len(policies),truth.size(1),dtype=torch.long,device=book.device)
    used = torch.zeros_like(state)
    joint = torch.ones_like(state,dtype=torch.bool)
    for add,side,expected in zip(offsets,choice,truth):
        addr = (state+add)%k
        goal = target[side,addr]
        s = book[addr]
        active = torch.ones_like(joint)
        for t in range(1,T+1):
            new = ALPHA*s+(1-ALPHA)*goal
            change = new-s
            s = torch.where(active[...,None],new,s)
            used += active
            logits = s@book.T
            win = logits.argmax(-1)
            if t==T:
                state = win
                break
            margin = gap(logits)
            rate = change.norm(dim=-1)
            # The maximum possible gain of any challenger over the current
            # winner is bounded by summing a geometric series in logit space.
            drift = change[1]@book.T
            lead = drift.gather(1,win[1,:,None]).squeeze(-1)
            bound = (drift.max(-1).values-lead)*ALPHA/(1-ALPHA)
            active[1] &= margin[1]<=bound+1e-9
            active[2] &= margin[2]<=2.00001*ALPHA/(1-ALPHA)*rate[2]+1e-9
            active[3] &= halt(torch.stack([margin[3],rate[3]],-1)).squeeze(-1)<=0
            active[4] &= rate[4]>.5
        joint &= (state==expected)
    out = []
    for j,label in enumerate(policies):
        for part,sl in [('single',slice(None,COUNT)),('cross',slice(COUNT,None))]:
            out.append(dict(policy=label,composition=part,queries=COUNT,
                joint=int(joint[j,sl].sum()),answers=int((state[j,sl]==truth[-1,sl]).sum()),
                flips=int((state[j,sl]!=state[0,sl]).sum()),steps=int(used[j,sl].sum()),
                budget=T*len(truth)*COUNT))
    return out


def experiment(seed,k,device,rows,training,alignment):
    torch.manual_seed(1000*k+seed)
    canonical = torch.eye(D,dtype=torch.float64,device=device)
    symbols = torch.cat([canonical,orthogonal(device)])[:k]
    batches = [(torch.randint(k,(256,),device=device),torch.randperm(k,device=device))
               for _ in range(192)]
    models = []
    for name,frame in zip(('A','B','A0','B0'),(orthogonal(device),orthogonal(device),canonical,canonical)):
        model,stats = fit(symbols,frame,batches,device)
        training.append(dict(seed=seed,k=k,executor=name,**stats))
        models.append(model)
    a,b,a0,b0 = models
    table = hidden(k,device)
    tasks = [(d,queries(table,d)) for d in (4,8)]
    with torch.no_grad():
        calls = []
        def probe(side,i):
            calls.append((side,i))
            return table[side,i]
        raw = write(a[0],probe)
        shared = write(a0[0],probe)
        probes = len(calls)//2
        check(probes==k//2 and probes<=32,'probe budget')
        arms = [('self',a,raw),('raw',b,raw),('shared',b0,shared)]
        for n in [8,16,32]:
            moved,cost = migrate(a[0],b[0],raw,n)
            alignment.append(dict(seed=seed,k=k,write_probes=probes,**cost))
            arms.append((f'fit{n}',b,moved))
        null = raw@orthogonal(device)
        null[:,1] = null[:,1,torch.randperm(k,device=device)]
        arms.append(('shuffle',b,null))
        for arm,executor,cart in arms:
            trace = (cart[:,0]*executor[0]).sum(-1).mean().item()
            for depth,program in tasks:
                for measures in solve(executor,cart,program):
                    rows.append(dict(seed=seed,k=k,depth=depth,arm=arm,trace=trace,
                                     write_probes=probes,**measures))


def run(meter,lib):
    rows,training,alignment = [],[],[]
    for seed in range(5):
        for k in (32,64):
            experiment(seed,k,'cuda',rows,training,alignment)
            save('triad.csv',rows)
            save('training.csv',training)
            save('alignment.csv',alignment)
            print(seed,k,len(rows),flush=True)
    return sum(r['queries'] for r in rows if r['policy']=='full')
