"""Change only the row tiling of cached inference. Reuse existing parameters."""
import torch

def tile_64(net,ops):
    for block in net.layers:
        for op in ops:
            layer=getattr(block,op)
            def apply(x,fn=layer.forward):
                if x.shape[:2]==(128,1):
                    return torch.cat([fn(a) for a in x.split(64)],0)
                return fn(x)
            layer.forward=apply
    return net
