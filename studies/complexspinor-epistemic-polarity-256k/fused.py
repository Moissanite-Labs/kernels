"""Direct ctypes launch on the current CUDA stream. No host routing."""
import ctypes as ct
import struct
from pathlib import Path
import torch
from models import require
from inference import tensor

lib=ct.CDLL(str(Path('build/nl5.so').resolve()))
P,I,F=ct.c_void_p,ct.c_int,ct.c_float
lib.launch.argtypes=[P,I,P,I,P,P,I,P,P,P,P,P,P,I,P,I,F,I]
lib.scan.argtypes=[P,I,I,P,P,P,P,P,P,P,P,I,F,I]
lib.force.argtypes=[P,P,P,I,P,I,P,I]

def stream():
    return torch.cuda.current_stream().cuda_stream

def word(v):
    return (v&((1<<56)-1)).to_bytes(7,'little').rstrip(b'\0').decode('ascii')

def unpack(row):
    x,y,r,s,j=row
    chain=[]
    while r:
        chain.append(r%4-1)
        r//=4
    return [word(x),chain,word(y),struct.unpack('f',struct.pack('i',s))[0] if y else 0,j]

class Reader:
    def __init__(self,head,b,arm,delta=0,limit=4):
        self.b=b
        self.cap=c=int(arm.split('-')[-1])
        self.mode=7 if arm.startswith('DEV') else 6 if arm.startswith('CONT') else delta['mode'] if 'SPAN' in arm else 0
        self.delta=delta['gate_tau'] if self.mode==6 else delta['tau'] if arm.startswith('TAU') else -1e20
        epi=arm.startswith("EPIGATE")
        if epi:
            self.mode=8 if delta['kind']=='linear' else 9
            self.delta=delta['threshold']
        self.limit=limit
        require(c in (32,128) and not head.training,'config')
        layers=(head.W_mem,head.local,head.refine,head.pointer,head.event[0],head.event[2])
        self.p=torch.cat([x.detach().flatten() for layer in layers for x in layer.parameters()])
        require(self.p.dtype==torch.float32 and self.p.numel()==19689 and self.p.is_cuda,'ABI')
        if self.mode==6:
            weights=torch.tensor(delta['weights'],device='cuda',dtype=torch.float32)
            require(weights.numel()==1923,'gate')
            self.p=torch.cat([self.p[:19270],weights])
        if epi:
            w=torch.tensor(delta['weights'],device='cuda',dtype=torch.float32)
            require(w.numel()==(641 if self.mode==8 else 15409),'epi ABI')
            self.p=torch.cat([self.p,w])
        self.hist=torch.zeros(b,33 if epi else 31,256,device='cuda')
        self.meta=torch.zeros(b,77+2*c+int(epi),dtype=torch.long,device='cuda')
        self.meta[:,77:77+c]=-1
        self.state=[self.hist,self.meta]
        self.pri=None
        if 1<=self.mode<=6 or epi and 'SPAN' in arm:
            self.pri=torch.zeros(b,c,device='cuda')
            self.state.append(self.pri)
        self.extra=(None if self.pri is None else self.pri.data_ptr(),c,self.delta,self.mode)

    def scan(self,ids,h,trace=False):
        b,t=ids.shape
        require(ids.is_contiguous() and ids.dtype==torch.long and h.shape==(b,t,256)
            and h.is_contiguous() and h.dtype==torch.float32 and self.b==b,'scan ABI')
        tape=torch.empty((b,t,3),device='cuda',dtype=torch.uint8)
        operands=torch.empty((b,t,21 if self.mode==7 else 6 if self.mode>=8 else 5),device='cuda',dtype=torch.long) if trace else None
        rc=lib.scan(stream(),b,t,ids.data_ptr(),h.data_ptr(),self.p.data_ptr(),
                    self.hist.data_ptr(),self.meta.data_ptr(),tape.data_ptr(),
                    operands.data_ptr() if trace else None,*self.extra)
        require(rc==0,'scan launch '+str(rc))
        return tape,operands

    def step(self,x,h,logits):
        b=len(x)
        require(x.shape==(b,1) and x.dtype==torch.int64 and h.dtype==torch.float32 and
                h.shape==logits.shape==(b,1,256) and logits.dtype in (torch.bfloat16,torch.float32)
                and self.b==b and x.device==h.device==logits.device==self.hist.device,'step ABI')
        h=h.contiguous()
        logits=logits.contiguous()
        out=torch.empty_like(h)
        copy=torch.empty_like(x,memory_format=torch.contiguous_format)
        event=torch.empty_like(copy)
        rc=lib.launch(stream(),b,x.data_ptr(),x.stride(0),h.data_ptr(),logits.data_ptr(),
                      int(logits.dtype==torch.bfloat16),self.p.data_ptr(),self.hist.data_ptr(),
                      self.meta.data_ptr(),out.data_ptr(),copy.data_ptr(),event.data_ptr(),self.limit,*self.extra)
        require(rc==0,'CUDA launch '+str(rc))
        return out,copy,event

    def force(self,rows,keep=False):
        x=tensor(rows)
        slots=torch.empty(len(rows),device='cuda',dtype=torch.long)
        require(self.b==1 and x.shape==(len(rows),3),'force')
        rc=lib.force(stream(),self.meta.data_ptr(),self.extra[0],self.cap,x.data_ptr(),len(rows),slots.data_ptr(),int(keep))
        require(rc==0,'intervention')
        return slots.tolist()

    def tables(self):
        result=[]
        c=self.cap
        scores=self.pri.tolist() if self.pri is not None else [None]*self.b
        for m,pri in zip(self.meta.tolist(),scores):
            tab=[]
            for j,k in enumerate(m[77:77+c]):
                if k<0: continue
                v=m[77+c+j]
                tab.append([word(k//4),k%4,word(v),pri[j] if pri else 0,v>>56])
            result.append(tab)
        return result

def extract(tape,ops,events,offset=0):
    i,j=torch.nonzero(tape[:,:,1],as_tuple=True)
    for b,pos,row in zip(i.tolist(),j.tolist(),ops[i,j].tolist()):
        events[b].append([pos+offset,*unpack(row[:5])])
