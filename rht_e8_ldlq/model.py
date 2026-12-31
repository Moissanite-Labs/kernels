"""FP32 Llama with a streaming weight loader and optional Gram capture."""
import sys, hashlib, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (np, CACHE, SHAPES, weight, original, check, rss, sha, writejson,
                    RESULTS, book, projection, path, MODEL, SHA)
from codec import read, settings
from rotation import signs, SOURCES
from common import ptr, ROOT
import ctypes as ct

def unpack(method,layer,n):
    y,s,c=read(method,layer,n)
    w=y*(s[:,None]/32) if s.ndim==1 else (y.reshape(len(y),2,-1)*(s[:,:,None]/32)).reshape(y.shape)
    if len(c):
        w.flat[c['pos']]=c['value']/32
    return w

def transform(lib,x,s,b,inverse=False):
    out=np.empty(x.shape,'f4')
    x=np.ascontiguousarray(x)
    lib.transform(*x.shape,b,ptr(x),ptr(s),int(inverse),ptr(out))
    return out

def norm(x,w):
    return (x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-5))*w

def attention(q,k,v,length):
    theta=1/(np.float32(100000.)**(np.arange(0,64,2,dtype='f4')/64))
    theta=np.arange(length,dtype='f4')[:,None]*theta
    c,s=np.cos(theta),np.sin(theta)
    def heads(x,h):
        return x.reshape(-1,length,h,64).transpose(0,2,1,3)
    def rope(x):
        a,b=x[:,:,:,:32],x[:,:,:,32:]
        return np.concatenate([a*c-b*s,b*c+a*s],axis=-1)
    q=rope(heads(q,9))
    k=np.repeat(rope(heads(k,3)),3,axis=1)
    v=np.repeat(heads(v,3),3,axis=1)
    z=q@k.swapaxes(-1,-2)
    z*=0.125
    z+=np.triu(np.full((length,length),-np.inf,'f4'),1)
    z-=z.max(axis=-1,keepdims=True)
    np.exp(z,out=z)
    z/=z.sum(axis=-1,keepdims=True)
    return (z@v).transpose(0,2,1,3).reshape(-1,576)

def gram_file(split,l,n):
    return CACHE/'grams'/f'{split}.{l}.{n}.npy'

def save_gram(x,split,l,n):
    # Last row is the training or held-out mean. No evaluation input is read by the fitter.
    g=x.T@x/len(x)
    g=(g+g.T)*.5
    np.save(gram_file(split,l,n),np.vstack([g,x.mean(axis=0,dtype='f8').astype('f4')]))

def forward(ids,embedding,method='fp32',capture=None):
    length=ids.shape[1]
    x=embedding[ids.reshape(-1)]
    _,side,b,_=settings(method)
    if side!='i':
        lib=ct.CDLL(str(ROOT/'build/batch.so'))
    def linear(u,n):
        nonlocal rotated
        if capture and n in ('q','o','gate','down'):
            save_gram(u,capture,l,n)
        w=original(l,n) if method=='fp32' else unpack(method,l,n)
        if side!='i':
            if SOURCES[n]==n:
                rotated=transform(lib,u,signs(l,n),b)
            u=rotated
        z=u@w.T
        return transform(lib,z,signs(l,n,True),b,True) if side=='d' else z
    rotated=None
    for l in range(30):
        key=f'model.layers.{l}.'
        h=norm(x,weight(key+'input_layernorm.weight'))
        a=attention(linear(h,'q'),linear(h,'k'),linear(h,'v'),length)
        x+=linear(a,'o')
        h=norm(x,weight(key+'post_attention_layernorm.weight'))
        g=linear(h,'gate')
        with np.errstate(over='ignore'):
            g/=1+np.exp(-g)
        g*=linear(h,'up')
        x+=linear(g,'down')
        check(np.isfinite(x).all(),f'nonfinite state {l}')
    return norm(x,weight('model.norm.weight'))

def score(h,ids,embedding,prefix=False):
    losses=[]
    for i,row in enumerate(ids):
        logits=h[i*len(row):(i+1)*len(row)]@embedding.T
        if prefix and i==0:
            np.save(CACHE/'prefix.npy',logits[:16])
        z=logits[:-1]
        z-=z.max(axis=1,keepdims=True)
        true=z[np.arange(len(row)-1),row[1:]].astype('f8')
        np.exp(z,out=z)
        losses.append(np.log(z.sum(axis=1,dtype='f8'))-true)
    loss=np.array(losses)
    check(np.isfinite(loss).all(),'nonfinite nll')
    return dict(nll=loss.mean(),ppl=np.exp(loss.mean()),tokens=loss.size,
                seq_nll=loss.mean(axis=1).tolist(),token_loss_sha256=hashlib.sha256(loss).hexdigest())

def run(methods,dest):
    check(sha(MODEL)==SHA,'model')
    e=weight('model.embed_tokens.weight')
    ids=np.load(CACHE/'eval.npy')
    output={}
    for method in methods:
        t=time.monotonic()
        if method=='capture':
            (CACHE/'grams').mkdir(exist_ok=True)
            for split in ('cal','eval'):
                h=forward(np.load(CACHE/(split+'.npy')),e,capture=split)
            result=score(h,ids,e,True)
            for split in ('cal','eval'):
                digest=hashlib.sha256()
                for file in sorted((CACHE/'grams').glob(split+'.*.npy')):
                    digest.update(file.read_bytes())
                result[split+'_grams_sha256']=digest.hexdigest()
        else:
            raise ValueError('Use score.py for PPL evaluation')
        print(method,result['ppl'],round(time.monotonic()-t,2),rss(),flush=True)
        output[method]=result
        writejson(dest,dict(scores=output,rss_kib=rss()))
if __name__=='__main__':
    run(sys.argv[2:], Path(sys.argv[1]))
