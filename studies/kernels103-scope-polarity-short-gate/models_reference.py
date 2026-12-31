"""Architectural reference for the two decision heads compared in this study.

This module is documentation in executable form. It defines the two learned
action heads side by side so readers can inspect the exact bottleneck
contrast. It is not needed to run verify_study.py or mutate_study.py, and it
never downloads weights. If PyTorch is unavailable the module still imports
and reports that the definitions are skipped.

Head A, LinearProbeHead (13,831 parameters): a linear probe over the full
1,536-dimensional whitened representation. It reads the frozen encoder
hidden states at three layers (10, 17 and 22) taken at the last token and
pooled over predicted word spans, whitens each with stored means and scales,
mixes the three layers with a learned softmax, applies attention pooling over
spans, and classifies the concatenated term and pooled vector into four
action logits (write, retract, reject, abstain) with 0.35 dropout.

Head B, LocalScopeHead (124,618 parameters): a small local transformer that
taps a single mid-layer (layer 17) through a randomly initialized,
unwhitened, dropout-free 1,536 -> 24 -> 64 bottleneck. Pooled span vectors
and three ledger match flags form a candidate query, two 64-wide blocks with
four causal attention heads and a 151-wide feed-forward module process the
sequence, and a linear head produces the four action logits.
"""

PROBE_PARAMETERS = 13831
SCOPE_PARAMETERS = 124618
PROBE_LAYERS = (10, 17, 22)
SCOPE_LAYER = 17
HIDDEN = 1536
BOTTLENECK = (1536, 24, 64)
DROPOUT = 0.35

try:
    import torch
    from torch import nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


if _HAS_TORCH:

    def _moments(x, mask):
        avg = (x * mask).sum(0) / mask.sum(0)
        var = ((x - avg).square() * mask).sum(0) / mask.sum(0)
        return avg, var.sqrt().clamp_min(1e-5)


    class LinearProbeHead(nn.Module):
        """Full-width whitened linear probe over frozen layers (10, 17, 22)."""

        def __init__(self, d=HIDDEN):
            super().__init__()
            self.mix = nn.Parameter(torch.zeros(3))
            self.att = nn.Linear(d, 1, bias=False)
            nn.init.zeros_(self.att.weight)
            self.cls = nn.Linear(2 * d, 4)
            self.register_buffer("mean", torch.zeros(3, 2, d))
            self.register_buffer("scale", torch.ones_like(self.mean))

        @torch.no_grad()
        def adapt(self, x, m):
            """Store whitening statistics. x holds the three layer states."""
            for j in range(3):
                a = x[:, j].float()
                self.mean[j, 0], self.scale[j, 0] = _moments(
                    a[:, 0], torch.ones_like(a[:, :1, 0])
                )
                self.mean[j, 1], self.scale[j, 1] = _moments(
                    a[:, 1:].flatten(0, 1), m.flatten()[:, None]
                )

        def forward(self, x, m):
            mix = self.mix.softmax(0)[:, None, None]
            term = (((x[:, :, 0].float() - self.mean[:, 0]) / self.scale[:, 0]) * mix[:, 0]).sum(1)
            h = (((x[:, :, 1:].float() - self.mean[:, 1:]) / self.scale[:, 1:]) * mix).sum(1).clamp(-6, 6)
            alpha = (self.att(h).squeeze(-1) * 0.25).masked_fill(~m, -1.0e4).softmax(1)
            pool = (h * alpha[:, :, None]).sum(1)
            return self.cls(F.dropout(torch.cat((term.clamp(-6, 6), pool), 1), DROPOUT, self.training))


    class ScopeBlock(nn.Module):
        """One 64-wide causal attention block with a 151-wide feed-forward."""

        def __init__(self):
            super().__init__()
            self.pre = nn.LayerNorm(64)
            self.mid = nn.LayerNorm(64)
            self.qkv = nn.Linear(64, 192)
            self.out = nn.Linear(64, 64)
            self.ff = nn.Sequential(nn.Linear(64, 151), nn.GELU(), nn.Linear(151, 64))

        def forward(self, x, mask):
            b, t, _ = x.shape
            y = self.pre(x)
            q, k, v = self.qkv(y).view(b, t, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind()
            h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + self.out(h.transpose(1, 2).reshape(b, t, 64))
            return x + self.ff(self.mid(x))


    class LocalScopeHead(nn.Module):
        """Single layer-17 tap through an unwhitened 1536 -> 24 -> 64 bottleneck."""

        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(1536, 24), nn.GELU(), nn.Linear(24, 64))
            self.marker = nn.Embedding(6, 64)
            self.ask = nn.Linear(195, 64, bias=False)
            self.blocks = nn.ModuleList([ScopeBlock() for _ in range(2)])
            self.norm = nn.LayerNorm(64)
            self.head = nn.Linear(64, 4)
            theta = torch.arange(257)[:, None] * torch.exp(
                -torch.log(torch.tensor(10000.0)) * torch.arange(32) / 32
            )
            self.register_buffer("pos", torch.cat([theta.sin(), theta.cos()], 1))
            self.register_buffer(
                "flags", torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
            )

        def forward(self, frozen, types, pool, last, live):
            n, t = frozen.shape[:2]
            tokens = (
                self.proj(F.layer_norm(frozen.float(), (1536,)))
                + self.marker(types)
                + self.pos[:t]
            )
            feat = pool.float() @ tokens / pool.sum(2, keepdim=True).clamp_min(1)
            q = self.ask(torch.cat([feat.flatten(1), self.flags[live]], 1))
            x = torch.cat([tokens, q[:, None, :]], 1)
            col = torch.arange(t + 1, device=x.device)
            mask = ((col <= last[:, None]) | (col == t))[:, None, None, :] & (
                col <= col[:, None]
            )
            for block in self.blocks:
                x = block(x, mask)
            return self.head(self.norm(x[:, -1]))


def parameter_counts():
    """Return the trainable parameter counts of both heads, if torch exists."""
    if not _HAS_TORCH:
        return None
    probe = LinearProbeHead()
    scope = LocalScopeHead()
    return (
        sum(p.numel() for p in probe.parameters()),
        sum(p.numel() for p in scope.parameters()),
    )


if __name__ == "__main__":
    counts = parameter_counts()
    if counts is None:
        print("PyTorch not available; architectural definitions skipped.")
        print("documented budgets: probe", PROBE_PARAMETERS, "scope", SCOPE_PARAMETERS)
    else:
        print("LinearProbeHead parameters:", counts[0], "documented:", PROBE_PARAMETERS)
        print("LocalScopeHead parameters:", counts[1], "documented:", SCOPE_PARAMETERS)
