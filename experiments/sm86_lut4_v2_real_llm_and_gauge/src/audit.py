import json
from collections import defaultdict
from safetensors import safe_open
from tokenizers import Tokenizer
from common import torch,Path,os,check,write,R,device
from quant import Codec

def select(root):
    cfg=json.loads((root/'config.json').read_text())
    names=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    groups=defaultdict(list)
    out={}
    for key in sorted(names):
        if not key.endswith('.weight') or 'embed_tokens' in key:
            continue
        with safe_open(root/names[key],framework='pt',device='cpu') as f:
            shape=f.get_slice(key).get_shape()
        if len(shape)!=2:
            continue
        if '.layers.' in key:
            layer=int(key.split('.')[2])
            group='adapter' if 'loop_conditioning' in key else cfg['layer_types'][layer]
            groups[group,tuple(key.split('.')[4:])].append((layer,key))
        else:
            out[key]='head' if key.startswith('lm_head') else 'loop'
    for (group,_),seq in groups.items():
        seq.sort()
        for i in (0,len(seq)//2,-1):
            out[seq[i][1]]=group
    return names,sorted(out.items(),key=lambda x:int(x[0].split('.')[2]) if '.layers.' in x[0] else 99)

def probe_bank(root,names):
    key='model.embed_tokens.weight'
    t=Tokenizer.from_file(str(root/'tokenizer.json'))
    ids=t.encode((R/'eval_corpus.txt').read_text(),add_special_tokens=False).ids
    with safe_open(root/names[key],framework='pt',device='cpu') as f:
        e=f.get_slice(key)
        x=torch.cat([e[i:i+1] for i in ids[:4096:32]]).to('cuda',dtype=torch.float32)
    x=x*torch.rsqrt(x.square().mean(1,keepdim=True)+1.e-8)
    return torch.linalg.qr(torch.randn((128,128),device='cuda')).Q@x

def evaluate(root,file,key,family,bank,codecs):
    with safe_open(root/file,framework='pt',device='cpu') as f:
        src=f.get_slice(key)
        n,k=src.get_shape()
        check(k%64==0,'incompatible matrix '+key)
        x=torch.cat([bank.roll(i*31,0) for i in range((k+3071)//3072)],1)[:,:k].contiguous()
        totals=torch.zeros((4,5),dtype=torch.float64,device='cuda')
        hits=torch.zeros(4,dtype=torch.long,device='cuda')
        norms=torch.zeros((4,3,len(x)),dtype=torch.float64,device='cuda')
        for lo in range(0,n,128):
            w=src[lo:min(n,lo+128)].to('cuda',dtype=torch.float32)
            y=x@w.T
            for i,c in enumerate(codecs):
                data,meta=c.pack(w)
                if i==0:
                    hits+=torch.stack([(((meta.int()>>14)&3)==j).sum() for j in range(4)])
                q=c.unpack(data,meta)
                z=x@q.T
                totals[i]+=torch.stack([v.square().sum(dtype=torch.float64) for v in (w,q-w,y,z-y,q)])
                norms[i]+=torch.stack([v.sum(1,dtype=torch.float64) for v in (y*y,z*z,y*z)])
        scores={}
        for i,c in enumerate(codecs):
            a,e,b,g,_=totals[i].tolist()
            u,v,d=norms[i]
            scores[c.kind]=dict(weight_rel=(e/a)**.5 if a else None,output_rel=(g/b)**.5 if b else None,
                cosine=float((d/(u*v).clamp_min(1.e-40).sqrt()).mean()) if b else None,
                bpw=4.25,bytes=n*k*34//64)
        return dict(key=key,family=family,n=n,k=k,scores=scores,mode_groups=hits.tolist(),
                    best=min(scores,key=lambda a:scores[a]['output_rel'] if scores[a]['output_rel'] is not None else float('inf')))

def run(meter,stage):
    root=Path(os.environ['LARGE_CKPT_DIR'])
    names,selection=select(root)
    bank=probe_bank(root,names)
    codecs=[Codec(t) for t in ('adaptive','v3','nf4','uniform')]
    rows=[]
    for key,group in selection:
        row=evaluate(root,names[key],key,group,bank,codecs)
        rows.append(row)
        print(len(rows),key,row['best'],row['scores']['adaptive'])
        write('blueprint.json',dict(matrices=rows,group_size=64,scale_bits=14,mode_bits=2,
            rule='Use adaptive groups for sampled projections. Keep the head, embeddings, biases, norms, convolution and dynamics in source precision. Validate unsampled layers before deployment.',
            proxy='128 orthogonally mixed normalised token embeddings, width cropped or tiled with row shifts. Surrogate second moments only.'))
        torch.cuda.empty_cache()
    return 128*len(rows)*4
