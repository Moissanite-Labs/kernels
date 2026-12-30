"""Pure Python semantic replay, independent of packed GPU slots."""
import math,struct
def pack(s):return int.from_bytes(s.encode(),'little')
def decode(x):return x.to_bytes(8,'little').rstrip(b'\0').decode('ascii')
def chain(code):
    out=[]
    while code:
        out.append((code&3)-1);code>>=2
    return out
def bits(x):return struct.unpack('<f',struct.pack('<I',x))[0]
def event(row):
    a,code,b,priority,gate=row
    return decode(a),chain(code),decode(b),bits(priority),gate
class Ledger:
    def __init__(self,policy='GATE'):
        self.policy=policy
        self.entries={}
        self.clock=0
    def query(self,x,rs):
        for r in rs:
            if (x,r) not in self.entries:return ''
            x=self.entries[x,r][0]
        return x
    def step(self,x,rs,y,s,gate):
        self.clock+=1
        if not x:return -3,''
        if not y:return -2,self.query(x,rs)
        key=x,rs[0]
        old=self.entries.get(key)
        if self.policy=='GATE':
            if gate==1:return -4,''
            if gate==2:
                if not old:return -5,''
                del self.entries[key]
                return -6-old[-1],''
        if old:slot=old[-1]
        elif len(self.entries)<32:
            used={z[-1] for z in self.entries.values()}
            slot=min(set(range(32))-used)
        else:
            victim=min(self.entries,key=lambda k:self.entries[k][1:3])
            _,v,t,slot=self.entries[victim]
            if self.policy!='FIFO' and s<v:return -1,''
            del self.entries[victim]
        when=old[2] if old and self.policy=='FIFO' else self.clock
        self.entries[key]=(y,s if self.policy!='FIFO' else 0.,when,slot)
        return slot,''
    def packed(self):
        buf=bytearray(640)
        for rank,((x,r),(y,s,_,i)) in enumerate(sorted(self.entries.items(),key=lambda z:z[1][2])):
            struct.pack_into('<Q',buf,i*8,pack(x)|((r+1)<<56))
            struct.pack_into('<Q',buf,256+i*8,pack(y)|(rank<<56))
            struct.pack_into('<f',buf,512+i*4,s)
        return bytes(buf)
