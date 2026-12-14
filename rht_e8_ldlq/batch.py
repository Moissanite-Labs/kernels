"""Batched teacher forcing with native INT8 arithmetic, never used for speed."""
import ctypes as ct
import hashlib, math
from common import check, np, ptr, ROOT, SHAPES, weight
from codec import read, settings
from rotation import signs

dll=ct.CDLL(str(ROOT/'build/batch.so'))

def evaluate(method,table,ids):
    fmt,side,b,_=settings(method)
    n=ids.size
    check(ids.shape==(32,128),'context policy')
    theta=np.outer(np.arange(128),100000.**(-np.arange(32)/32))
    trig=np.column_stack((np.cos(theta),np.sin(theta))).astype('f4')
    h=table[ids.reshape(-1)]
    x=np.empty_like(h)
    def norm(name):
        w=weight(name+'.weight')
        dll.normalize(n,ptr(x),ptr(h),ptr(w))
    def project(a,*names):
        k=a.shape[1]
        tick=np.empty((n,k),'i1')
        bias=np.empty(n,'i4')
        step=np.empty(n,'f8')
        ok=dll.activate(n,k,b if side!='i' else 0,ptr(a),ptr(signs(l,names[0])),ptr(tick),ptr(bias),ptr(step))
        check(ok==1,'activation quantization')
        for name in names:
            y,s,c=read(method,l,name)
            m=len(y)
            wt=np.ascontiguousarray((y+8).reshape(m//16,16,k//4,4).transpose(0,2,1,3))
            out=np.empty((n,m),'f4')
            dll.multiply(n,k,m,b if side=='d' else 0,ptr(tick),ptr(bias),ptr(step),ptr(wt),ptr(s),
                         len(c),ptr(c),ptr(signs(l,name,True)),ptr(out),s.ndim)
            yield out
    for l in range(30):
        key=f'model.layers.{l}.'
        norm(key+'input_layernorm')
        q,k,v=project(x,'q','k','v')
        dll.attend(n,ptr(x),ptr(q),ptr(k),ptr(v),ptr(trig))
        del q,k,v
        h+=next(project(x,'o'))
        norm(key+'post_attention_layernorm')
        g,u=project(x,'gate','up')
        dll.silu(g.size,ptr(g),ptr(u))
        del u
        h+=next(project(g,'down'))
        del g
    norm('model.norm')
    check(np.isfinite(x).all(),'nonfinite final states')
    dig=hashlib.sha256()
    losses=np.empty((32,127),'f8')
    logits=np.empty((128,len(table)),'f4')
    for i,row in enumerate(ids):
        dll.vocab(ptr(table),ptr(x[i*128:]),ptr(logits))
        dig.update(logits[:-1])
        if i==0: prefix=hashlib.sha256(logits[:2]).hexdigest()
        for t in range(0,127,16):
            z=logits[:-1][t:t+16].astype('f8')
            z-=z.max(axis=1,keepdims=True)
            target=z[np.arange(len(z)),row[t+1:t+1+len(z)]]
            np.exp(z,out=z)
            losses[i,t:t+16]=np.log(z.sum(axis=1))-target
    return dict(prefix2_sha256=prefix,logits_sha256=dig.hexdigest(),token_loss_sha256=hashlib.sha256(losses).hexdigest(),
                seq_nll=losses.mean(axis=1).tolist(),tokens=losses.size,nll=float(losses.mean()),
                ppl=math.exp(losses.mean()))
