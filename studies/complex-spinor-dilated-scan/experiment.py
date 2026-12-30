"""Paired WikiText and joint experiments for the dilated scan study.

Training entry point. Requires CUDA, PyTorch, Triton, and the WikiText-2
parquet splits available locally. Not needed for offline verification;
see verify_audit.py for the portable CPU verifier.
"""
import gc
import hashlib
import math
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from triton_complex_dilated_scan import dilated_scan, ring_step


BANKS = [(1,2),(4,8),(16,32),(1,1)]


class Block(nn.Module):
    def __init__(self,arm,index):
        super().__init__()
        self.attn = arm==0 or (arm==3 and index==3)
        self.real = arm==1
        self.ds = BANKS[index]
        self.pre = nn.LayerNorm(128)
        self.qkv = nn.Linear(128,384)
        self.mix = nn.Linear(128,128)
        self.mid = nn.LayerNorm(128)
        self.up = nn.Linear(128,256)
        self.down = nn.Linear(256,128)

    def allocate(self,b,limit):
        if self.attn:
            return torch.empty(2,b,4,limit,32,device='cuda',dtype=torch.bfloat16)
        return torch.zeros(b,128,max(self.ds),device='cuda')

    def attention(self,packed,rot,cache,pos):
        b,t,_ = packed.shape
        # Adjacent coordinate pairs within a head share a RoPE frequency.
        qk = packed[...,:256].float().reshape(b,t,2,4,16,2)
        rotated = torch.view_as_complex(qk)*rot
        q,k = torch.view_as_real(rotated).flatten(-2).bfloat16().permute(2,0,3,1,4).unbind()
        v = packed[...,256:].view(b,t,4,32).transpose(1,2)
        if cache is not None:
            cache[0,:,:,pos:pos+t].copy_(k)
            cache[1,:,:,pos:pos+t].copy_(v)
        if pos:
            if t!=1 or cache is None:
                raise RuntimeError('non-incremental decode')
            # Only the current and earlier positions have been written.
            k,v = cache[:,:,:,:pos+1].unbind()
            ctx = F.scaled_dot_product_attention(q,k,v,is_causal=False)
        else:
            ctx = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return ctx.transpose(1,2).reshape(b,t,128)

    def recurrent(self,packed,cache,pos):
        q,k,v = packed.float().chunk(3,-1)
        if self.real:
            w = .999*torch.sigmoid(1+k)
        else:
            rho = .999*torch.sigmoid(1+k[...,0::2])
            theta = math.pi*torch.tanh(k[...,1::2])
            w = torch.stack((rho*theta.cos(),rho*theta.sin()),dim=-1).flatten(-2)
        if pos:
            z = ring_step(v[:,0].contiguous(),w[:,0].contiguous(),cache,pos,self.ds,self.real)[:,None]
        else:
            history = dilated_scan(v.transpose(1,2).contiguous(),w.transpose(1,2).contiguous(),self.ds,self.real)
            z = history.transpose(1,2)
            if cache is not None:
                # At position t the previous sample in this chain lives in slot t % d.
                t = history.size(-1)
                for i,d in enumerate(self.ds):
                    n = min(t,d)
                    sl = slice(64*i,64*(i+1))
                    cache[:,sl,:n].copy_(history[:,sl,-n:].roll(t % d,-1))
        return F.silu(q)*z

    def forward(self,x,rot,cache,pos):
        packed = self.qkv(self.pre(x))
        h = self.attention(packed,rot,cache,pos) if self.attn else self.recurrent(packed,cache,pos)
        x = x+self.mix(h)
        return x+self.down(F.silu(self.up(self.mid(x))))


class Model(nn.Module):
    def __init__(self,arm,joint):
        super().__init__()
        self.emb = nn.Embedding(288 if joint else 256,128)
        self.layers = nn.ModuleList(Block(arm,i) for i in range(4))
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128,256)
        if joint:
            self.aux = nn.Linear(128,32)
        angles = torch.outer(torch.arange(1056),10000.**(-torch.arange(16)/16.))
        self.register_buffer('rope',torch.polar(torch.ones_like(angles),angles)[:,None,None,:])

    def allocate(self,b,limit):
        return [layer.allocate(b,limit) for layer in self.layers]

    def forward(self,ids,cache=None,pos=0):
        x = self.emb(ids)
        rot = self.rope[pos:pos+ids.size(1)]
        for i,layer in enumerate(self.layers):
            x = layer(x,rot,None if cache is None else cache[i],pos)
        return self.norm(x)


def digest(tensors):
    h = hashlib.sha256()
    for a in tensors:
        h.update(a.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def load_corpora(splits_dir):
    """Load newline-joined UTF-8 byte strings per split from a local directory.

    Expects train.txt, validation.txt, test.txt (blank rows removed).
    The original study used the official WikiText-2 raw v1 parquet splits.
    """
    corpora = {}
    for split in ('train','validation','test'):
        text = (splits_dir/f'{split}.txt').read_text(encoding='utf-8')
        corpora[split] = '\n'.join(line for line in text.splitlines() if line.strip()).encode('utf-8')
    return corpora


def samples(corpora,seed,t,joint,plan):
    rng = random.Random(1000*seed+(7 if joint else t))
    def draw(split,n,length):
        data = corpora[split]
        starts = [rng.randrange(len(data)-length) for _ in range(n)]
        buf = bytearray().join(data[s:s+length+1] for s in starts)
        return torch.frombuffer(buf,dtype=torch.uint8).long().reshape(n,length+1)
    rows = {'train':draw('train',8192 if joint else 128*2048//t,t)}
    for length in plan['joint']['test_lengths'] if joint else [t]:
        rows['val'+str(length)] = draw('validation',32,length)
        rows['test'+str(length)] = draw('test',64,length)
    if joint:
        rng = random.Random(seed+10000)
        def osc(pairs,length):
            a,s = torch.tensor(pairs).T
            return (a[:,None]+s[:,None]*torch.arange(length+1))%32
        rows['osc'] = osc([(rng.randrange(32),2*rng.randrange(8)+1) for _ in range(8192)],64)
        rows['grid'] = osc([(a,s) for a in range(32) for s in range(1,16,2)],512)
    pins = {k:digest([a]) for k,a in rows.items()}
    return {k:a.cuda() for k,a in rows.items()},pins


def ce(logits,y,reduction='mean'):
    return F.cross_entropy(logits.float().flatten(0,1),y.reshape(-1),reduction=reduction)


def train(seed,arm,joint,rows,steps,meter,key):
    def initialize():
        torch.manual_seed(seed)
        net = Model(arm,joint).cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=True)
        return net,opt
    batches = rows['train'].split(16 if joint else 2048//(rows['train'].size(1)-1))
    if joint:
        osc = rows['osc'].split(16)
    def updates(net,opt,n):
        losses=[]
        for j in range(n):
            opt.zero_grad(set_to_none=True)
            x=batches[j]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if joint:
                    y=osc[j]
                    h=net(torch.cat([x[:,:-1],y[:,:-1]+256]))
                    loss=ce(net.head(h[:16]),x[:,1:])+ce(net.aux(h[16:]),y[:,1:])
                else:
                    loss=ce(net.head(net(x[:,:-1])),x[:,1:])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        return torch.stack(losses)
    updates(*initialize(),4)
    net,opt=initialize()
    info=dict(initial=digest(net.parameters()),embedding=digest([net.emb.weight]),
              params=sum(x.numel() for x in net.parameters()))
    losses=meter.measure(key,steps*2048,lambda:updates(net,opt,steps))
    info.update(losses=losses.tolist(),final=digest(net.parameters()))
    if not torch.isfinite(losses).all().item():
        raise RuntimeError('nonfinite training loss')
    return net.eval(),info


def wiki_eval(net,rows,t):
    losses=[]
    for x in rows.split(2048//t):
        loss=ce(net.head(net(x[:,:-1])),x[:,1:],'none')
        losses.extend(loss.view(-1,t).mean(1).tolist())
    return losses


def benchmark(net,test,t,meter,key):
    ids=test[:1,:t]
    cache=net.allocate(1,t+31)
    net(ids[:,:-1],cache)
    snapshots=[(c,c.clone()) for c in cache if c.ndim==3]
    def reset():
        for state,initial in snapshots:
            state.copy_(initial)
    def block():
        x=ids[:,-1:]
        stream=[]
        for pos in range(t-1,t+31):
            logits=net.head(net(x,cache,pos))
            if pos==t-1:
                first=logits
            x=logits.argmax(-1)
            stream.append(x)
        return first,torch.cat(stream,1)
    full=net.head(net(ids))[:,-1:]
    first,decoded=block()
    _,again=meter.measure(key+'/decode',32,block,reset)
    if not torch.equal(decoded,again):
        raise RuntimeError('decode changed between repetitions')
    return dict(first=first[0,0].float().tolist(),parallel=full[0,0].float().tolist(),
                bytes=decoded[0].tolist(),cache_bytes=[c.numel()*c.element_size() for c in cache])


def joint_eval(net,rows,plan):
    grid=rows['grid']
    # Greedy continuation from phase and one increment. Reuse every prefix
    # to score all four endpoints without ever feeding a teacher target.
    cache=net.allocate(256,512)
    net(grid[:,:1]+256,cache)
    x=grid[:,1:2]
    rollout=[]
    for pos in range(1,512):
        x=net.aux(net(x+256,cache,pos)).argmax(-1)
        rollout.append(x)
    greedy=torch.cat(rollout,1)
    result={}
    for t in plan['joint']['test_lengths']:
        scores=[]
        teacher=[]
        for x in grid[:,:t+1].split(2048//t):
            pred=net.aux(net(x[:,:-1]+256))
            scores.extend(ce(pred,x[:,1:],'none').view(-1,t).mean(1).tolist())
            teacher.append(pred.argmax(-1))
        tf=torch.cat(teacher)
        result[t]=dict(osc=scores,teacher=tf.cpu().byte().numpy().tobytes().hex(),
                       valid=wiki_eval(net,rows['val'+str(t)],t),
                       test=wiki_eval(net,rows['test'+str(t)],t))
    return result,greedy.cpu().byte().numpy().tobytes().hex()


def run(name,plan,board,splits_dir):
    joint=name=='JOINT'
    corpora=load_corpora(splits_dir)
    output=[]
    steps=plan['joint' if joint else 'wiki']['steps']
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for index,t in ([(5,64)] if joint else enumerate(plan['lengths'])):
            for j,seed in enumerate(plan['seeds']):
                rows,pins=samples(corpora,seed,t,joint,plan)
                for i in range(4):
                    arm=(i+j+index)%4
                    key=f"{name}/{t}/{seed}/{plan['arms'][arm]}"
                    print('start',key)
                    net,record=train(seed,arm,joint,rows,steps,board,key)
                    record.update(t=t,seed=seed,arm=plan['arms'][arm],data=pins,key=key)
                    if record['params']!=plan['params_per_arm']['joint' if joint else 'wiki']:
                        raise RuntimeError('parameter count')
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                        if joint:
                            record['scores'],record['greedy']=joint_eval(net,rows,plan)
                            test=record['scores'][512]['test']
                        else:
                            record['valid']=wiki_eval(net,rows['val'+str(t)],t)
                            test=record['test']=wiki_eval(net,rows['test'+str(t)],t)
                            if t in plan['decode']['lengths']:
                                record['decode']=benchmark(net,rows['test'+str(t)],t,board,key)
                    output.append(record)
                    start,end=board.spans[key]['intervals'][0]
                    print('done',key,record['params'],sum(test)/len(test),(end[0]-start[0])/1e6/steps)
                    del net
                    gc.collect()
                    torch.cuda.empty_cache()
    return output
