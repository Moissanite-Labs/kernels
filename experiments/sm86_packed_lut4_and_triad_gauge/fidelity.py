"""Full attention matrix interventions on a tokenised local Qwen sequence."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from safetensors import safe_open
from tokenizers import Tokenizer
import numpy as np
import torch
import torch.nn.functional as F
from weights import HUB, SOURCES, baseline, sm, sp, tensors, tile
from runtime import save, check

TEXT = """A brass compass lay beside the map. From the station, walk east for three blocks,
turn north at the library, then cross the river. What colour was the bridge?
The engineer recorded the temperature every hour and found that the water cooled
faster in the shallow pan. A second trial began at noon. For each observation,
subtract the starting temperature and divide by the elapsed time.
def square(x):
    return x * x
The sum of the first five positive integers is fifteen. In the garden the apple
trees lost their leaves before the pears. On Friday we collected the last fruit.
When the train reached the coast, the conductor opened the doors and a crowd
of children stepped onto the platform. The next stop was"""


def codecs(w):
    for name in ('v3','NF4','RTN-INT4'):
        yield name,baseline(w,name)
    d = np.tile(sm.signs(w.shape[1]),(len(w),1))
    yield 'W80',sp._read(*sp._w80_fit(w.reshape(-1,64),4,d),'W80',4,d,None).reshape(w.shape)
    for mixed in (False,True):
        yield ('Mixed-4' if mixed else 'LUT-4'),sm.dequantize(sm.quantize(w,mixed=mixed))


def forward(model,ids,capture=None):
    def norm(x,w):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*model[w+'.weight']
    embedding = model['model.embed_tokens.weight']
    h = embedding[ids]
    n = len(h)
    pos = torch.arange(n,device=h.device)[:,None]
    phase = pos*1e6**(-torch.arange(32,device=h.device)/32)
    co,si = phase.cos(),phase.sin()
    def rope(z):
        a,b = z.chunk(2,-1)
        return torch.cat((a*co-b*si,b*co+a*si),dim=-1)
    for layer in range(24):
        prefix = f'model.layers.{layer}.'
        def proj(x,name):
            key = prefix+name+'_proj'
            if capture is not None and layer in (0,12,23):
                capture[key+'.weight'] = x
            return F.linear(x,model[key+'.weight'],model.get(key+'.bias'))
        x = norm(h,prefix+'input_layernorm')
        q,k,v = [proj(x,'self_attn.'+r).reshape(n,-1,64).transpose(0,1) for r in 'qkv']
        a = F.scaled_dot_product_attention(rope(q),rope(k).repeat_interleave(7,0),
            v.repeat_interleave(7,0),is_causal=True)
        h = h + proj(a.transpose(0,1).reshape(n,896),'self_attn.o')
        x = norm(h,prefix+'post_attention_layernorm')
        h = h + proj(F.silu(proj(x,'mlp.gate'))*proj(x,'mlp.up'),'mlp.down')
    return (norm(h,'model.norm') @ embedding.T).argmax(-1)


def rel(x,y):
    return ((y-x).norm()/x.norm()).item()


def tiles():
    rows = []
    for desc,raw in tensors():
        w = (tile(raw).astype('<u4')<<16).view('<f4').astype(float)
        for name,q in codecs(w):
            rows.append(dict(model=desc['model'],key=desc['key'],codec=name,
                             frob=float(np.linalg.norm(w-q)/np.linalg.norm(w))))
    check(len(rows)==240,'cache inventory')
    save('tiles.csv',rows)


@torch.no_grad()
def run(meter,lib):
    path = HUB/SOURCES['Qwen2.5-0.5B']
    ids = Tokenizer.from_file(str(path/'tokenizer.json')).encode(TEXT).ids[:128]
    ids = torch.tensor(ids,device='cuda')
    with safe_open(path/'model.safetensors',framework='pt',device='cpu') as f:
        model = {key:f.get_tensor(key).to('cuda',dtype=torch.float32) for key in f.keys()}
    xs = {}
    base = forward(model,ids,xs)
    rows = []
    for key,x in xs.items():
        if 'self_attn' not in key:
            continue
        original = model[key]
        target = x @ original.T
        for name,decoded in codecs(original.cpu().numpy().astype(float)):
            q = torch.tensor(decoded,dtype=torch.float32,device='cuda')
            y = x @ q.T
            model[key] = q
            pred = forward(model,ids)
            model[key] = original
            rows.append(dict(key=key,codec=name,rows=len(q),cols=q.size(1),tokens=len(ids),
                frob=rel(original,q),output_l2=rel(target,y),
                cosine=F.cosine_similarity(target,y).mean().item(),
                channel_hits=(target.argmax(-1)==y.argmax(-1)).sum().item(),
                logit_hits=(base==pred).sum().item()))
        save('fidelity.csv',rows)
        print(key,len(rows),flush=True)
    check(len(rows)==72 and torch.equal(base,forward(model,ids)),'model restoration')
    del model,xs
    torch.cuda.empty_cache()
    tiles()
    return (len(rows)+2)*len(ids)
