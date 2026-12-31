"""Independent CPU ordering check for each input in the timing grid."""
import ctypes as c
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from fast import packet, source, Params, SHAPES, BATCH, NAMES, errors
from runtime import save,check
from weights import sm,sp


def decoded(w,mode):
    # Start with canonical packets, before the device layout permutation.
    if mode==1:
        d = np.tile(sm.signs(512),(64,1))
        m,code = sp._w80_fit(w.reshape(-1,64),4,d)
        ids = code[:,:16]
        shell = sp.W80[ids%80]*sp._RADII[ids//80,None]
        residual = sp._RESIDUAL[2][sm.unpack(code[:,16:],2)]
        z = shell.reshape(-1,64).astype('f')+residual.astype('f')
        rotated = np.ones(len(m),dtype=np.uint8)
    else:
        p = sm.quantize(w,modes=(0,) if mode==0 else (0,1,2,3))
        m = p.meta.ravel()
        rotated = ((m>>14)&1).astype('u1')
        z = sm.levels(4)[sm.unpack(p.data,4)].reshape(-1,64).astype('f')
        sel = m>=32768
        z[sel] = sm.panels(4)[p.data.reshape(-1,32)[sel]].reshape(-1,64)
    return z*sm.gain(m&16383,9).astype('f')[:,None],rotated


def run(meter,lib):
    launch = c.CDLL(lib).launch
    launch.argtypes = [Params,c.c_int,c.c_int,c.c_void_p]
    cpu = c.CDLL(str(Path(lib).with_name('ordered.so'))).ordered
    cpu.argtypes = [c.c_void_p]*5+[c.c_size_t]*2
    w = source()
    rows = []
    signs = sm.signs(512).ravel().astype('f')
    for mode,name in enumerate(NAMES):
        tile,rot = decoded(w,mode)
        codes,meta,_,book = packet(w,mode)
        tab = torch.tensor(book,dtype=torch.float,device='cuda')
        for n,k in SHAPES:
            def expand(data):
                return torch.tensor(data,device='cuda').repeat(n//64,(k+511)//512)[:,:k*data.shape[1]//512].contiguous()
            raw,headers = expand(codes),expand(meta)
            sign = torch.tensor(np.tile(signs,(k+511)//512)[:k],device='cuda')
            for b in BATCH:
                torch.manual_seed(42+b)
                x = torch.randn((b,k),device='cuda',dtype=torch.half)
                y = torch.empty((b,n),device='cuda')
                planes = torch.empty((2,b,k),device='cuda')
                args = Params(*(a.data_ptr() for a in (raw,headers,x,sign,tab,planes,y)),n,k)
                check(launch(args,b,mode,torch.cuda.current_stream().cuda_stream)==0,'dispatch')
                inp = x.cpu().float().numpy()
                ref = np.empty((b,64),dtype='f')
                check(cpu(*(a.ctypes.data for a in (tile,rot,signs,inp,ref)),k,b)==0,'reference')
                out = y.cpu()
                expected = torch.from_numpy(ref).repeat(1,n//64)
                err = errors(out,expected)
                mismatches = int((out.view(torch.int32)!=expected.view(torch.int32)).sum())
                check(mismatches==0, ('ordered CPU bit parity',name,n,k,b,mismatches))
                rows.append(dict(n=n,k=k,batch=b,codec=name,**err,mismatches=mismatches))
        print(name,len(rows),max(r['max_pointwise'] for r in rows),flush=True)
        save('parity.csv',rows)
    return sum(r['batch'] for r in rows)
