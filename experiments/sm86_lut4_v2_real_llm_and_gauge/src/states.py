import numpy as np
from decoder import Decoder,corpus
from common import check,torch,Path,os,write

def audit_clock(net,ids):
    # Eight disjoint prompts in document order. Reduce logits in chunks.
    stats=[]
    for start in range(0,4096,512):
        p=ids[start:start+128][None]
        layers=[]
        net.hidden(p,capture=layers)
        prev=net.embed[p[0]]
        data=[]
        for i,h in enumerate(layers):
            x=h[0]
            residual=(x.float()-prev.float()).norm(dim=-1)/prev.float().norm(dim=-1)
            prev=x
            pieces=[]
            for offset in range(0,128,32):
                sl=slice(offset,offset+32)
                z=net.head(x[sl]).float()
                end=net.head(layers[-1][0,sl]).float()
                top=z.topk(2).values
                lp=z.log_softmax(-1)
                pieces.append(torch.stack([top[:,0]-top[:,1],(z-end).abs().amax(-1),
                    -(lp.exp()*lp).sum(-1),residual[sl],z.argmax(-1).float(),end.argmax(-1).float()],1))
            data.append(torch.cat(pieces))
        stats.append(torch.stack(data).cpu().numpy())
        print('clock prompt',start)
    stats=np.concatenate(stats,axis=1).astype(float)
    m,d,e,r,t,y=stats.transpose(2,0,1)
    calib=slice(0,512)
    factor=(d[:,calib]/np.maximum(r[:,calib],1e-30)).max(1)
    # Strictest observed error defines the empirical zero-error region.
    def threshold(a):
        return np.where(t[:,calib]!=y[:,calib],a[:,calib],np.inf).min(axis=1)
    re,he=threshold(r),threshold(e)
    rules=dict(oracle=m>2*d,calibrated=m>2*factor[:,None]*r,
               residual=r<re[:,None],entropy=e<he[:,None])
    out={}
    for name,eligible in rules.items():
        eligible[-1]=True
        layer=eligible.argmax(0)
        wrong=t[layer,np.arange(1024)]!=y[-1]
        def metric(sl):
            counts=np.bincount(layer[sl],minlength=28)
            flips=np.bincount(layer[sl],weights=wrong[sl],minlength=28).astype(int)
            saved=int((27-layer[sl]).sum())
            return dict(flips=int(flips.sum()),total=512,skipped=saved,saved_pct=100*saved/(512*28),
                        stops=counts.tolist(),wrong_by_layer=flips.tolist())
        out[name]=dict(calibration=metric(calib),heldout=metric(slice(512,None)))
    check(out['oracle']['heldout']['flips']==0,'certificate')
    finite=lambda v:[float(a) if np.isfinite(a) else None for a in v]
    write('clock_inputs.json',dict(margin=m.tolist(),delta=d.tolist(),entropy=e.tolist(),
         residual=r.tolist(),changed=(t!=y).astype(int).tolist()))
    write('clock.json',dict(metrics=out,factor=finite(factor),entropy=finite(he),residual=finite(re),
        observed_overruns=(d[:,512:]>factor[:,None]*r[:,512:]).sum(1).tolist(),
        forced_exit_flips=(t[:,512:]!=y[:,512:]).sum(1).tolist()))
    print('held out',[(name,row['heldout']['flips'],row['heldout']['skipped']) for name,row in out.items()])

def gauge(net,ids):
    # Disjoint probe and cartridge contexts. Keys are post-block residuals.
    h=torch.cat([net.hidden(ids[i:i+512][None])[0] for i in range(0,4096,512)]).double().cpu().numpy()
    spectrum=np.linalg.svd(h,compute_uv=False)
    v=spectrum**2
    rank=float(v.sum()**2/(v@v))
    r99=int(np.searchsorted(np.cumsum(v),v.sum()*.99)+1)
    centered=np.linalg.svd(h-h.mean(0),compute_uv=False)
    energy=centered**2
    centered_pr=float(energy.sum()**2/(energy@energy))
    centered_r99=int(np.searchsorted(np.cumsum(energy),energy.sum()*.99)+1)
    probes=h[:1536]
    indices={}
    for j,key in enumerate(ids[2048:4096].tolist()):
        indices.setdefault(key,2048+j)
        if len(indices)==128:
            break
    check(len(indices)==128,'distinct keys')
    keys=h[list(indices.values())]
    keys/=np.linalg.norm(keys,axis=1,keepdims=True)
    def basis(x):
        q,r=np.linalg.qr(x.T,mode='complete')
        q[:,:len(x)]*=np.where(np.diag(r)<0,-1.,1.)
        return q
    def haar(rng):
        return basis(rng.standard_normal((1536,1536)))
    rows=[]
    def score(seed,method,query,n=0,targets=np.arange(128),bank=keys):
        picks=np.argsort(-(query@bank.T),axis=1)[:,:5]
        hits=picks==targets[:,None]
        rows.append(dict(seed=seed,method=method,n=n,top1=int(hits[:,0].sum()),top5=int(hits.sum()),total=128))
    sizes=[16,32,64,128,256,512,1024,1536]
    # A full QR's prefix columns span all nested anchor sets. Fit the
    # unseen complement independently at each size to avoid tail leakage.
    bases={n:basis(probes[:n]) for n in sizes}
    w0=haar(np.random.default_rng(123))
    for seed in range(5):
        rng=np.random.default_rng(seed)
        transform=haar(rng)
        peer=keys@transform
        score(seed,'self',keys)
        score(seed,'raw',peer)
        score(seed,'shared',peer@(transform.T@w0),bank=keys@w0)
        score(seed,'shuffle',keys,targets=rng.permutation(128))
        mapped=probes@transform
        for n in sizes:
            qb=basis(mapped[:n])
            aligned=(peer@qb)@bases[n].T
            score(seed,'fit',aligned,n)
            err=np.linalg.norm(mapped[:n]@qb-probes[:n]@bases[n])/np.linalg.norm(probes[:n])
            rows[-1]['probe_residual']=float(err)
            check(err<1.e-8,'probe fit')
        print('retrieval',seed,[r['top1'] for r in rows[-12:]])
    write('gauge.json',dict(positions=len(h),layer=27,d=1536,pr=rank,r99=r99,spectrum=spectrum.tolist(),rows=rows,
                            key_positions=list(indices.values()),centered_pr=centered_pr,
                            centered_r99=centered_r99,centered_spectrum=centered.tolist()))

def run(meter,stage):
    root=Path(os.environ['SMALL_CKPT_DIR'])
    net=Decoder(root,'fp16')
    ids=corpus(root)
    audit_clock(net,ids)
    gauge(net,ids)
    return 1024+4096
