"""Read-only local BF16 cache access and baseline codecs."""
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import sphere as sm
import spherical as sp

def _hub_cache():
    if os.environ.get('HF_HUB_CACHE'):
        return Path(os.environ['HF_HUB_CACHE'])
    if os.environ.get('MODEL_CACHE_DIR'):
        return Path(os.environ['MODEL_CACHE_DIR'])
    home = os.environ.get('HF_HOME') or os.path.expanduser('~/.cache/huggingface')
    return Path(home)/'hub'

HUB = _hub_cache()
SOURCES = {
    'Qwen2.5-1.5B':'models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323',
    'Qwen2.5-0.5B':'models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987',
    'Dory2.0-4B':'models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/snapshots/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be'}
NF4 = np.array([-1., -.6961928009986877, -.5250730514526367, -.39491748809814453,
 -.28444138169288635, -.18477343022823334, -.09105003625154495, 0.,
 .07958029955625534, .16093020141124725, .24611230194568634,
 .33791524171829224, .44070982933044434, .5626170039176941, .7229568362236023, 1.])

def tensors():
    for model, directory in SOURCES.items():
        inventory={}
        for file in sorted((HUB/directory).glob('model*.safetensors')):
            with file.open('rb') as handle:
                length=int.from_bytes(handle.read(8),'little')
                if not 1 <= length < 100000000:
                    raise ValueError(file.name)
                for key,meta in json.loads(handle.read(length)).items():
                    inventory[key]=(file,8+length,meta)
        qwen=model.startswith('Qwen')
        stress=model=="Qwen2.5-1.5B"
        for layer,mlp in ([(15,15)] if stress else [(0,0),(12,12),(23,23)] if qwen else [(0,1),(26,27),(50,51)]):
            for role in ('q','k','v','o','gate','up','down'):
                if stress and role!='q': continue
                att=role in ('q','k','v','o')
                if not qwen and role=='gate':
                    continue
                name=('self_attn' if att else 'mlp') if qwen else 'mixer'
                proj='out' if role=='o' and not qwen and layer!=26 else role
                key=f'model.layers.{layer if att else mlp}.{name}.{proj}_proj.weight'
                file,base,meta=inventory[key]
                shape=tuple(meta['shape'])
                a,b=meta['data_offsets']
                if meta['dtype']!='BF16' or len(shape)!=2 or b-a!=2*np.prod(shape) or base+b>file.stat().st_size:
                    raise ValueError(key)
                yield dict(model=model,key=key,role=role,shape=list(shape),file=file.name), np.memmap(
                    file,mode='r',offset=base+a,shape=shape,dtype='<u2')

def tile(raw):
    r,c=raw.shape
    rows=np.linspace(0,r-1,64,dtype=int)
    blocks=np.linspace(0,c//128-1,4,dtype=int)
    if raw.shape==(1536,1536):
        i,j=np.unravel_index((raw & 32767).argmax(),raw.shape)
        rows[np.abs(rows-i).argmin()]=i
        blocks[np.abs(blocks-j//128).argmin()]=j//128
    return raw[np.ix_(rows,(128*blocks[:,None]+np.arange(128)).ravel())]

def baseline(w,name):
    a=w.reshape(-1,64)
    signs=np.tile(sm.signs(w.shape[1]),(len(w),1))
    if name=='v3':
        z=(a*signs)@sm.H
        lut=sm.levels(4)
        scale=np.sqrt(np.mean(z*z,axis=1))
    else:
        z=a
        lut=NF4 if name=='NF4' else np.arange(-7.,8.)
        scale=np.max(abs(z),axis=1)/lut[-1]
    for step in range(4 if name=='v3' else 1):
        s=scale.astype(np.float16).astype(float)[:,None]
        code=lut[np.searchsorted((lut[1:]+lut[:-1])/2,z/np.maximum(s,1.e-8))]
        if step<3 and name=='v3':
            scale=(z*code).sum(1)/(code*code).sum(1)
    q=s*code
    return (((q@sm.H)*signs) if name=='v3' else q).reshape(w.shape)

