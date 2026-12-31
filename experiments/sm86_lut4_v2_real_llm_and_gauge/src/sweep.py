import random
from time import perf_counter as now
from common import Args, P, S, c, np, torch, check, write, library, device, signs, book
from fixture import packet

SHAPES=[(4096,4096),(4096,11008),(11008,4096),(4096,14336),(14336,4096)]
NAMES=['scalar','v1','A','B','gemm','linear']

def measure(meter,op,b,flush):
    for _ in range(20):
        op()
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(96)]
    for a,z in events:
        if flush is not None:
            flush.add_(1)
        a.record()
        op()
        z.record()
    torch.cuda.synchronize()
    lo,us,hi=map(float,np.percentile([a.elapsed_time(z)*1000 for a,z in events],[10,50,90]))
    check(us>0,'invalid event')
    loops=max(4,min(256,int(16000/us)))
    start=now()
    count=0
    while True:
        for _ in range(loops):
            if flush is not None:
                flush.add_(1)
            op()
        torch.cuda.synchronize()
        count+=loops
        end=now()
        if end-start>=(.62 if b in (1,2,4,8,16) else .12):
            break
    return dict(us=us,p10=lo,p90=hi,**meter.window(start,end,b*count))

def parity(cpu,x,out,pack):
    _,_,rot,z,sign,dense=pack
    inp=x.cpu().float().numpy()
    ref=np.empty((len(x),64),dtype='f')
    check(cpu(*(a.ctypes.data for a in (z,rot,sign,inp,ref)),x.shape[1],len(x))==0,'ordered')
    actual=out.cpu().numpy().reshape(len(x),-1,64)
    diffs=int((actual.view('i')!=ref[:,None,:].view('i')).sum())
    exact=(inp.astype(float)@dense.T)[:,None,:]
    err=actual-exact
    return dict(bitdiff=diffs,l2=float((np.linalg.norm(err,axis=2)/np.linalg.norm(exact,axis=2)).max()),
                linf=float((abs(err).max(2)/abs(exact).max(2)).max()))

def shape(meter,lib,cpu,rows,n,k,flush):
    packs=[packet(k,t) for t in (False,True)]
    weights=[(device(p[0]).repeat(n//64,1),device(p[1]).repeat(n//64,1)) for p in packs]
    dense=device(packs[1][-1].astype('e')).repeat(n//64,1)
    sign=device(packs[1][4])
    tab=device(book('adaptive'))
    handle=torch.cuda.current_blas_handle()
    stream=torch.cuda.current_stream().cuda_stream
    extra=0
    for b in (1,2,4,8,16,3,5,6,7,9,10,11,12,13,14,15):
        x=torch.randn((b,k),dtype=torch.half,device='cuda')
        y=torch.empty((b,n),device='cuda')
        out=torch.empty_like(y,dtype=x.dtype)
        planes=torch.empty((2,b,k),device='cuda')
        def args(w,m):
            return Args(*(a.data_ptr() for a in (w,m,x,sign,tab,planes,y)),n,k)
        def kernel(a,mode):
            def call():
                check(lib.launch(a,b,mode,stream)==0,'launch')
                return y
            return call
        methods={name:kernel(args(*weights[int(mode!=0)]),mode) for name,mode in zip(NAMES,(0,2,3,4))}
        dense_args=args(dense,tab)
        def gemm():
            check(lib.dense(handle,dense_args,b,out.data_ptr())==0,'gemm')
            return out
        methods.update(gemm=gemm,linear=lambda:torch.nn.functional.linear(x,dense))
        errors={t:parity(cpu,x,methods[t](),packs[int(t!='scalar')]) for t in NAMES[:4]}
        baseline=methods['linear']()
        check(torch.allclose(gemm(),baseline,rtol=.01,atol=.01),'dense layout')
        for cache,evict in [('hot',None),('flush',flush)]:
            order=list(methods)
            random.Random(n+k+b+int(evict is None)).shuffle(order)
            stats={t:measure(meter,methods[t],b,evict) for t in order}
            best=min(stats[t]['us'] for t in NAMES[-2:])
            for t,s in stats.items():
                packed=t in errors
                size=n*k*(34/64 if packed else 2)+b*(2*k+n*(4 if packed else 2))
                rows.append(dict(n=n,k=k,b=b,cache=cache,method=t,**s,**errors.get(t,{}),
                                 gb_s=size/s['us']/1000,ratio=best/s['us']))
            write('grid'+str(SHAPES.index((n,k)))+'.json',rows)
            print(n,k,b,cache,{t:round(s['us'],2) for t,s in stats.items()},errors['A'])
        if n==k and b in (1,4):
            extra+=sample(methods,b)
    return extra

def run(meter,stage):
    lib=library()
    cpu=c.CDLL('./build/ordered.so').ordered
    cpu.argtypes=[P]*5+[S]*2
    flush=torch.zeros(8*1024*1024,device='cuda')
    rows=[]
    for n,k in [SHAPES[int(stage[-1])]]:
        print("begin shape",n,k)
        extra=shape(meter,lib,cpu,rows,n,k,flush)
        torch.cuda.empty_cache()
    return extra+sum(r['units'] for r in rows)

def sample(methods,b):
    profiler=c.CDLL('./build/stalls.so')
    profiler.reason.restype=c.c_char_p
    work_type=c.CFUNCTYPE(None)
    emit_type=c.CFUNCTYPE(None,c.c_char_p,c.c_uint64)
    profiler.profile.argtypes=[work_type,emit_type]
    reports={}
    units=0
    for t in NAMES[:4]:
        counters={}
        errors=[]
        @work_type
        def work():
            try:
                for _ in range(256):
                    methods[t]()
                torch.cuda.synchronize()
            except Exception as problem:
                errors.append(str(problem))
        @emit_type
        def emit(k,n):
            key=k.decode()
            counters[key]=counters.get(key,0)+n
        rc=profiler.profile(work,emit)
        check(not errors,str(errors))
        reports[t]=dict(code=rc,status=profiler.reason(rc).decode(),counts=counters)
        if rc:
            break
        units+=256*b
    print('sampling',b,reports)
    write('stalls'+str(b)+'.json',reports)
    return units
