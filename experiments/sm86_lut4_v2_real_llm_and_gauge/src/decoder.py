import gc,hashlib,math
from time import perf_counter as now
from safetensors import safe_open
from tokenizers import Tokenizer
import torch.nn.functional as F
from common import Args,torch,device,library,check,Path,os,R,write,read
from quant import Codec

def corpus(root):
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    ids=tok.encode((R/'eval_corpus.txt').read_text(),add_special_tokens=False).ids
    check(len(ids)>=4097,'short corpus')
    return device(ids)

def size(x):
    return x.numel()*x.element_size()

def event():
    return torch.cuda.Event(enable_timing=True)

def norm(h,w):
    t=h.float()
    return w*(t*torch.rsqrt(t.square().mean(-1,keepdim=True)+1.e-6)).half()

class Decoder:
    def __init__(self,root,kind):
        self.w={}
        self.kind=kind
        self.launch=library('./build/decode.so').launch
        if kind!='fp16':
            self.codec=Codec(kind)
            self.mode={'adaptive':3,'nf4':5,'uniform':0}[kind]
            self.work=torch.empty((2,16,8960),device='cuda')
        self.count=self.stored=0
        with safe_open(root/'model.safetensors',framework='pt',device='cpu') as f:
            for name in f.keys():
                t=f.get_tensor(name).to('cuda',dtype=torch.float16)
                if name.endswith('_proj.weight'):
                    self.count+=1
                    if kind!='fp16':
                        t=self.codec.pack(t)
                self.w[name]=t
                self.stored+=sum(map(size,t)) if isinstance(t,tuple) else size(t)
        check(self.count==196,'projection count')
        self.embed=self.w['model.embed_tokens.weight']
        self.book_bytes=0 if kind=='fp16' else size(self.codec.tab)+sum(map(size,self.codec.signs.values()))
        self.positions=torch.arange(1024,device='cuda')
        freq=1./(1.e6**(torch.arange(64,device='cuda').float()/64))
        phase=(self.positions[:,None]*freq).repeat(1,2)
        self.cos=phase.cos().half()
        self.sin=phase.sin().half()
        self.profile=None
    def mark(self,tag):
        if self.profile is not None:
            e=event()
            e.record()
            self.profile.append((tag,e))
    def proj(self,x,key):
        w=self.w[key+'.weight']
        bias=self.w.get(key+'.bias')
        if self.kind=='fp16':
            return F.linear(x,w,bias)
        data,meta=w
        n,k=data.shape[0],x.shape[-1]
        src=x.reshape(-1,k).contiguous()
        out=torch.empty((len(src),n),device='cuda')
        sign=self.codec.sign(k)
        stream=torch.cuda.current_stream().cuda_stream
        for i in range(0,len(src),16):
            args=Args(*(a.data_ptr() for a in (data,meta,src[i:],sign,self.codec.tab,self.work,out[i:])),n,k)
            check(self.launch(args,min(16,len(src)-i),self.mode,stream)==0,'projection')
        if bias is not None:
            out.add_(bias)
        return out.half().view(*x.shape[:-1],n)
    def head(self,h):
        return F.linear(norm(h,self.w['model.norm.weight']),self.embed)
    def hidden(self,ids,cache=None,pos=None,capture=None):
        b,t=ids.shape
        h=F.embedding(ids,self.embed)
        idx=self.positions[:t] if pos is None else pos
        co=self.cos.index_select(0,idx)
        si=self.sin.index_select(0,idx)
        mask=None if pos is None else (self.positions[:cache.size(-2)]<=pos)[None,None,None,:]
        def rope(x):
            a,z=x.chunk(2,-1)
            return x*co+torch.cat((-z,a),-1)*si
        for i in range(28):
            p=f'model.layers.{i}.'
            x=norm(h,self.w[p+'input_layernorm.weight'])
            self.mark('other')
            q,k,v=[self.proj(x,p+'self_attn.'+r+'_proj').view(b,t,-1,128).transpose(1,2) for r in 'qkv']
            self.mark('proj')
            q,k=rope(q),rope(k)
            if cache is not None:
                ck,cv=cache[i].unbind(0)
                if pos is None:
                    ck[:,:,:t].copy_(k)
                    cv[:,:,:t].copy_(v)
                else:
                    ck.index_copy_(2,pos,k)
                    cv.index_copy_(2,pos,v)
                    k,v=ck,cv
            a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=pos is None,enable_gqa=True)
            a=a.transpose(1,2).reshape(b,t,-1)
            self.mark('attention')
            o=self.proj(a,p+'self_attn.o_proj')
            self.mark('proj')
            h=h+o
            x=norm(h,self.w[p+'post_attention_layernorm.weight'])
            self.mark('other')
            g=self.proj(x,p+'mlp.gate_proj')
            u=self.proj(x,p+'mlp.up_proj')
            self.mark('proj')
            x=F.silu(g)*u
            self.mark('other')
            y=self.proj(x,p+'mlp.down_proj')
            self.mark('proj')
            h=h+y
            if capture is not None:
                capture.append(h)
        return h

def contexts(net,ids):
    return torch.cat([net.hidden(ids[i:i+512][None])[0] for i in range(0,4096,512)])

def quality(net,ids,base,h):
    totals=torch.zeros(5,dtype=torch.double,device='cuda')
    for i in range(0,4096,64):
        y=ids[i+1:i+65,None]
        a=net.head(base[i:i+64]).double().log_softmax(-1)
        z=net.head(h[i:i+64]).double().log_softmax(-1)
        p,q=a.topk(5).indices,z.topk(5).indices
        totals+=torch.stack((-z.gather(1,y).sum(),(a.exp()*(a-z)).sum(),
                    (p[:,0]==q[:,0]).sum(),(p[:,:,None]==q[:,None,:]).sum()/5.,
                    (p[:,0:1]==q).sum()))
    loss,kl,one,five,hit=(totals/4096).tolist()
    return dict(tokens=4096,ppl=math.exp(loss),nll=loss,kl=kl,top1=100*one,top5_overlap=100*five,
                teacher_in_top5=100*hit,weight_bytes=net.stored,auxiliary_bytes=net.book_bytes,
                packed_layers=0 if net.kind=='fp16' else net.count)

def decode(net,ids,b,p,meter):
    cache=torch.zeros((28,2,b,2,p+64,128),device='cuda',dtype=torch.half)
    prompts=torch.stack([ids[i*800:i*800+p] for i in range(b)])
    net.hidden(prompts[:,:-1],cache)
    pos=device([p-1])
    token=prompts[:,-1:].clone().contiguous()
    def reset():
        token.copy_(prompts[:,-1:])
        pos.fill_(p-1)
        cache[:,:,:,:,p-1:].zero_()
    def step():
        h=net.hidden(token,cache,pos)
        net.mark('other')
        logits=net.head(h)
        net.mark('head')
        token.copy_(logits.argmax(-1))
        pos.add_(1)
        net.mark('other')
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    net.profile=[]
    net.mark('start')
    start=now()
    for _ in range(4):
        step()
    host_ms=1000*(now()-start)/4
    torch.cuda.synchronize()
    detail={}
    for (_,a),(key,z) in zip(net.profile,net.profile[1:]):
        detail[key]=detail.get(key,0)+a.elapsed_time(z)/4
    net.profile=None
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    def time_steps(mode,call):
        reset()
        result=torch.empty((64,b,1),device='cuda',dtype=torch.long)
        torch.cuda.synchronize()
        a,z=event(),event()
        t0=now()
        a.record()
        for dst in result.unbind(0):
            call()
            dst.copy_(token)
        z.record()
        z.synchronize()
        t1=now()
        units=64*b
        stats=meter.window(t0,t1,units)
        data=result.cpu().numpy()
        row=dict(b=b,p=p,mode=mode,wall_tps=units/(t1-t0),event_tps=1000*units/a.elapsed_time(z),
                 event_ms_tok=a.elapsed_time(z)/units,kv_bytes=size(cache),profile_ms_step=detail,
                 profiled_host_submit_ms=host_ms,digest=hashlib.sha256(data.tobytes()).hexdigest(),**stats)
        print(net.kind,b,p,mode,row['wall_tps'],stats['energy_tok_per_j'],detail,flush=True)
        return row,data
    a,x=time_steps('eager',step)
    z,y=time_steps('graph',graph.replay)
    check((x==y).all(),'graph sequence mismatch')
    return [a,z]

def run(meter,stage):
    root=Path(os.environ['SMALL_CKPT_DIR'])
    ids=corpus(root)
    net=Decoder(root,'fp16')
    base=contexts(net,ids)
    print('teacher ready',torch.cuda.memory_allocated())
    if stage!='fp16':
        del net
        gc.collect()
        torch.cuda.empty_cache()
        net=Decoder(root,stage.removesuffix('_B'))
        if stage.endswith('_B'):
            net.mode+=1
        h=contexts(net,ids)
    else:
        h=base
    q=quality(net,ids,base,h)
    print(stage,q,flush=True)
    write(stage+'.quality.json',q)
    del base,h
    torch.cuda.empty_cache()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    rows=[]
    with torch.cuda.stream(stream):
        for b in (1,4):
            for p in (128,512):
                rows+=decode(net,ids,b,p,meter)
                write(stage+'.decode.json',rows)
                gc.collect()
                torch.cuda.empty_cache()
    stream.synchronize()
    return sum(t['units'] for t in rows)
