"""GPU transition unit tests, never counted as retrieval examples."""
import random,struct
from ledger48 import pack
def pressure(seed):
    g=random.Random(seed)
    def move(x,s,gate=0,y=True):
        a=pack('Item'+chr(65+x//26)+chr(65+x%26))
        op=pack('Val'+str(g.randrange(1000))) if y else 0
        score=struct.unpack('<I',struct.pack('<f',s))[0]
        return a,1+x%3,op,score,gate
    events=[move(j,1+j%4) for j in range(32)]
    events+=[move(32,-5),move(32,1),move(5,.25),move(5,0,2),move(35,-3),move(35,-3,0,False)]
    for _ in range(474):events.append(move(g.randrange(48),g.randint(-4,4),g.choices([0,1,2],[7,1,2])[0],g.random()>.12))
    return events
