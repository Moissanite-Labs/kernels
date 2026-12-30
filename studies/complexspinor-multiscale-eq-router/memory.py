"""Reference finite memory. Only completed alphabetic words can become operands."""
import random

CAP=32
WINDOW=96
ENDS=b'.?!\n'


def pack(s):
    b=s.encode('ascii')
    if not 1<=len(b)<=7 or not b.isalpha():
        raise ValueError('operand')
    return int.from_bytes(b,'little')


class Table:
    def __init__(self,first=False):
        self.first=first
        self.entries={}
        self.overwrites=0

    def write(self,x,r,y):
        key=(x,r)
        if key in self.entries:
            self.overwrites+=1
            if self.first:
                return
        elif len(self.entries)==CAP:
            del self.entries[next(iter(self.entries))]
        self.entries[key]=y

    def read(self,x,chain,shuffle=None):
        d=self.entries
        if shuffle is not None:
            dest=list(d.values())
            random.Random(shuffle).shuffle(dest)
            d=dict(zip(d,dest))
        for r in chain:
            x=d.get((x,r),'')
            if not x:
                break
        return x

    def arrays(self):
        k=[-1]*CAP
        v=[0]*CAP
        for i,((s,r),y) in enumerate(self.entries.items()):
            k[i]=4*pack(s)+r
            v[i]=pack(y)
        return k,v,len(self.entries)%CAP


def replay(events,first=False,shuffle=None):
    tab=Table(first)
    reads={}
    for pos,x,chain,y in events:
        if y:
            tab.write(x,chain[0],y)
        else:
            span=tab.read(x,chain,shuffle if shuffle is None else shuffle+pos)
            if span:
                reads[pos]=span
    return tab,reads


def patches(reads,n):
    return {t+j:c for t,w in reads.items() for j,c in enumerate(w.encode()) if t+j<n}
