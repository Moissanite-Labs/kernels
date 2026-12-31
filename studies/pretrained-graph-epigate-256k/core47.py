"""The serving path has no access to templates, entity lists, gold operands or queries."""
import ctypes as C
from engine47 import *
from ledger47 import pack
lib=C.CDLL(str(Path('build/ledger47.so').resolve()))
lib.classify.argtypes=[C.c_void_p]*5+[C.c_int,C.c_double,C.c_double,C.c_void_p]
lib.apply_events.argtypes=[C.c_void_p]*3+[C.c_int]*3+[C.c_void_p]
lib.classify.restype=lib.apply_events.restype=None
def ptrs(*tensors):
    check(all(x.is_contiguous() and x.is_cuda for x in tensors),'device layout')
    return [x.data_ptr() for x in tensors]
def scan(state,events,mode=2):
    b,n,width=events.shape
    check(width==5 and state.shape==(b,640) and state.dtype==torch.uint8 and events.dtype==torch.int64,'ledger')
    out=torch.empty(b,n,2,device='cuda',dtype=torch.int64)
    lib.apply_events(*ptrs(state,events,out),b,n,mode,torch.cuda.current_stream().cuda_stream)
    return out
def empty(b):return torch.zeros(b,640,device='cuda',dtype=torch.uint8)
def prep(ss,es,width=None):
    n=len(ss)
    lens=[len(e.ids) for e in es]
    w=width or max(lens)
    check(max(lens)<=w<=256 and min(lens)>0,'window')
    meta=np.zeros((n,24,3),dtype='int64')
    idx=np.zeros((n,24),dtype='int64')
    ids=np.zeros((n,w),dtype='int64')
    for i,(s,e) in enumerate(zip(ss,es,strict=True)):
        offset=max(0,len(e.ids)-w)
        ids[i,:len(e.ids)]=e.ids[offset:]
        for j,(a,b,k) in enumerate(wordspans(s,e)):
            meta[i,j]=[pack(s[a:b]) if b-a<=7 else 0,a,b]
            idx[i,j]=k+1
    return (ids,np.array(lens,dtype='int64'),idx,meta,np.array([len(s) for s in ss],dtype='int64'))
def classify(enc,params,inputs,full=False,save=False):
    pick,z,net=params
    ids,lens,idx,meta,extent=inputs
    ix=torch.arange(ids.size(0),device='cuda')
    for j,h in enc.layers(ids,999 if full else max(pick['layer'],8)):
        if j==8:px=F.pad(h,(0,0,1,0))[ix[:,None],idx]
        if j==pick['layer']:
            if pick['variant']<2:x=h[ix,lens-1].float()
            else:x=(h*(torch.arange(h.size(1),device='cuda')[None,:]<lens[:,None])[:,:,None]).sum(1,dtype=torch.float32)/lens[:,None]
    if full:enc.net.norm(h)
    logits=pred(z,x).contiguous()
    scores=net(px).contiguous()
    events=torch.empty(len(ids),5,device='cuda',dtype=torch.int64)
    lib.classify(*ptrs(scores,logits,meta,extent,events),len(ids),pick['a'],pick['d'],torch.cuda.current_stream().cuda_stream)
    if save:return events,x,scores,logits,px
    return events
def chunks(enc,params,ss,width=None,bs=128,save=False):
    for i in range(0,len(ss),bs):
        group=ss[i:i+bs]
        inputs=tuple(cuda(a) for a in prep(group,enc.encode(group),width))
        yield classify(enc,params,inputs,save=save)
