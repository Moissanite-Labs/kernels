from books import H, signs
from common import P, S, book, c, check, device, torch


class Codec:
    def __init__(self, kind):
        self.kind = kind
        self.number = ["uniform", "nf4", "adaptive", "v3"].index(kind)
        self.fit = c.CDLL(__import__("os").environ["NATIVE_LIB"]).fit
        self.fit.argtypes = [P] * 5 + [S] * 3 + [P]
        self.tab = device(book(kind))
        self.signs = {}

    def sign(self, k):
        if k not in self.signs:
            self.signs[k] = device(signs(k).astype("f").ravel())
        return self.signs[k]

    def pack(self, w):
        n, k = w.shape
        x = w.float().contiguous()
        data = torch.empty((n, k // 2), dtype=torch.uint8, device="cuda")
        meta = torch.empty((n, k // 64), dtype=torch.int16, device="cuda")
        sign = self.sign(k)
        check(
            self.fit(
                *(a.data_ptr() for a in (x, sign, self.tab, data, meta)),
                n,
                k,
                self.number,
                torch.cuda.current_stream().cuda_stream,
            )
            == 0,
            "fit",
        )
        return data, meta

    def unpack(self, data, meta):
        n, k = data.shape[0], data.shape[1] * 2
        raw = data.long().view(-1, 32)
        ids = torch.stack((raw & 15, raw >> 4), -1).view(-1, 64)
        z = self.tab[ids]
        if self.number == 2:
            m = meta.flatten().int() & 65535
            scale = ((m & 16383) << 1).short().view(torch.float16)
            polar = self.tab[16:].view(-1, 2)[raw].view(-1, 64)
            z = torch.where((m >= 32768)[:, None], polar, z)
        else:
            scale = meta.view(torch.float16).flatten()
        z = z * scale.float()[:, None]
        if self.number >= 2:
            rot = ((z @ device(H.astype("f"))).view(n, k) * self.sign(k)).view(-1, 64)
            z = (
                rot
                if self.number == 3
                else torch.where(((m & 16384) > 0)[:, None], rot, z)
            )
        return z.view(n, k)
