"""Literal little-endian code streams. The shared model fixes all offsets."""
import numpy as np
from common import check, SHAPES, book, projection, path, COO

# Per-layer substitutions from five trits per byte to binary or INT2.
MIX={'mix12':(1,836,100),'mix15':(2,3138,390)}

def settings(method):
    fmt,_,suffix=method.partition('_')
    if suffix[:1] in ('r','d','i'):
        return fmt,suffix[0],int(suffix[1:-1]),suffix[-1]
    return fmt,'i',0,''

def formats(fmt,n):
    m,k=SHAPES[n]
    if fmt in MIX:
        alt,short,long=MIX[fmt]
        start=0
        for name,(rows,cols) in SHAPES.items():
            if name==n: break
            if k==cols: start+=rows
        pick,total=(short,4608) if k==576 else (long,576)
        mask=np.diff((np.arange(start,start+m+1)*pick+total//2)//total)
        return np.where(mask,alt,3).astype('u1')
    bits={'int2':2,'trit':3,'e12zero':12,'e15zero':15}[fmt]
    return np.full(m,bits,'u1')

def stride(width,bits):
    if bits==3: return (width+4)//5
    if bits<=2: return width*bits//8
    return width*bits//64

def pack(bits,y,ids):
    m,k=y.shape
    if bits==3:
        trits=np.pad(y+1,((0,0),(0,-k%5))).reshape(m,-1,5)
        buf=(trits@np.array([1,3,9,27,81],'i2')).astype('u1')
    elif bits<=2:
        c=(y+((1<<bits)-1))//2
        buf=(c.reshape(m,-1,8//bits)@(1<<np.arange(0,8,bits,dtype='u1'))).astype('u1')
    else:
        arr=(ids[:,:,None]>>np.arange(bits,dtype='u2'))&1
        buf=np.packbits(arr.reshape(m,-1).astype('u1'),axis=1,bitorder='little')
    check(buf.shape==(m,stride(k,bits)),'stride')
    return buf

def unpack_codes(bits,b,k):
    m=len(b)
    if bits==3:
        check(b.max()<243 and (k%5==0 or b[:,-1].max()<3**(k%5)),'invalid trits')
        return np.ascontiguousarray(((b[:,:,None]//np.array([1,3,9,27,81],'u1'))%3).reshape(m,-1)[:,:k].astype('i1')-1)
    if bits<=2:
        c=(b[:,:,None]>>np.arange(0,8,bits,dtype='u1'))&((1<<bits)-1)
        return c.reshape(m,k).astype('i1')*2-((1<<bits)-1)
    pos=np.arange(k//8)*bits
    j=pos//8
    t=np.pad(b,((0,0),(0,2))).astype('u4')
    rank=((t[:,j]+(t[:,j+1]<<8)+(t[:,j+2]<<16)) >> (pos%8).astype('u4'))&((1<<bits)-1)
    check(rank.max()<(3985 if bits==12 else 31361),'rank')
    return book()[rank].reshape(m,k)

def read(method,l,n):
    fmt=method.split('_')[0]
    m,k=SHAPES[n]
    if fmt in MIX:
        size=0
        for name,(r,d) in SHAPES.items():
            if name==n: offset=size
            a=formats(fmt,name)
            size+=4*r+sum(int((a==bits).sum())*stride(d,bits) for bits in (3,MIX[fmt][0]))
        y=np.empty((m,k),'i1')
        s=np.empty(m,'f4')
        a=formats(fmt,n)
        with path(method).open('rb') as f:
            f.seek(l*size+offset)
            for bits in (3,MIX[fmt][0]):
                sel=a==bits
                count=int(sel.sum())
                data=np.fromfile(f,'u1',count*stride(k,bits)).reshape(count,-1)
                y[sel]=unpack_codes(bits,data,k)
                s[sel]=np.fromfile(f,'<f4',count)
        c=np.empty(0,COO)
    else:
        b,s,c=projection(method,l,n)
        bits=int(fmt[1:3]) if fmt.startswith('e') else 3 if fmt=='trit' else 2
        y=unpack_codes(bits,b,k)
    if method.endswith(('G','P')):
        s=s.view('<f2').reshape(m,2).astype('f4')
    check(np.all(np.isfinite(s)) and np.all(s>0),'row scales')
    return y,s,c
