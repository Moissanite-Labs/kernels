"""Identical BF16 affine operands for both backbones, retain FP32 masters."""
import torch
from torch.nn import functional as F
from precision import tile_64
from models import require

def install(net,precast=True):
    count=0
    if precast:
        for layer in net.modules():
            if isinstance(layer,torch.nn.Linear):
                require(not layer.weight.requires_grad and layer.weight.dtype==torch.float32,'frozen')
                w=layer.weight.detach().bfloat16()
                b=layer.bias.detach().bfloat16()
                count+=w.nbytes+b.nbytes
                def apply(x,w=w,b=b):
                    return F.linear(x,w,b)
                layer.forward=apply
    tile_64(net,['qkv'])
    return count
