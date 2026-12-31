import os
import sys
from itertools import product
sys.path.insert(0,os.getcwd())
import graph_det_layer as g
import verify_graph_det_independent as h
mismatch = 0
checks = 0
for edges in product(((0,1,2),(1,0,-2),(0,1,3),(1,2,3),(2,0,-5),(0,0,1)), repeat=4):
    a,b = g.Graph(3,1),h.Graph(3,1)
    for e in edges:
        ready = a.link(*e)
        local = b.link(*e)
        mismatch += int(ready != local)
        if ready != (b.diff(e[0],e[0])==0):
            raise RuntimeError(edges)
        checks+=1
        for i in range(3):
            w=a.witness(i)
            if (w[0] if w else None)!=b.component_bad_seq(i):
                raise RuntimeError(edges)
            checks+=1
            for j in range(3):
                v=b.diff(i,j)
                if a.diff(i,j)!=(None if v=="null" else v):
                    raise RuntimeError(edges)
                checks+=1
print("component checks",checks,"raw return differences",mismatch)
