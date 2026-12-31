"""the unrotated baseline independent Q2_K decoding for parity with the local the packed kernel baseline."""
import numpy as np


def _decode(data, k, dtype):
    data = np.asarray(data)
    nb = (k+255)//256
    if k <= 0 or data.ndim != 2 or data.shape[1] != 84*nb or data.dtype != np.uint8:
        raise ValueError("invalid Q2_K dimensions or dtype")
    blocks = np.ascontiguousarray(data).reshape(len(data), nb, 84)
    d = blocks[..., 80:84].view('<f2').astype(dtype)
    if not np.isfinite(d).all():
        raise ValueError("invalid Q2_K scales")
    sc = (blocks[..., :16] & 15) * d[..., :1]
    mn = (blocks[..., :16] >> 4) * d[..., 1:]
    # Decode by column index, independently of the packer's group reshaping.
    j = np.arange(256)
    stripe = blocks[..., 16 + j//128*32 + j%32]
    code = (stripe >> (2*(j//32 % 4)).astype(np.uint8)) & 3
    w = code.reshape(*blocks.shape[:2], 16, 16)*sc[..., None] - mn[..., None]
    return np.ascontiguousarray(w.reshape(len(data), nb*256)[:, :k])


def unpack(data, k):
    return _decode(data, k, np.float32)


def matvec(data, x):
    """Return binary64 outputs in the packed kernel's Q5 units, before dynamic rescaling."""
    x = np.asarray(x)
    if x.ndim != 1 or x.dtype != np.int8:
        raise ValueError("expected unpadded int8 ticks")
    return _decode(data, len(x), np.float64) @ (x.astype(np.float64) / 32)
