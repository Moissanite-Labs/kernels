"""Door 26 ordered word products and crossed input controls, independent of the model."""
import itertools
import math

import torch

CLASSES = 24
NTEST = CLASSES**2


def _require(ok, message):
    if not ok:
        raise ValueError(message)


class _Words:
    def __init__(self, atoms, table):
        self.atoms = atoms
        self.table = table
        self.complete = self.table.argsort(1)
        letters = torch.arange(CLASSES).expand(CLASSES, CLASSES)
        _require(torch.equal(table.sort(1).values, letters) and
                 torch.equal(table.T.sort(1).values, letters), "invalid Cayley table")
        _require(not torch.equal(table, table.T), "expected noncommuting elements")

    def product(self, ids):
        """Multiply g[0] g[1] ... in that order. Input indices and table live on CPU."""
        _require(ids.ndim == 2 and ids.size(1) > 0, "empty or malformed word batch")
        while ids.size(1) > 1:
            n = ids.size(1)
            pairs = self.table[ids[:, :n-1:2], ids[:, 1::2]]
            ids = torch.cat((pairs, ids[:, -1:]), 1) if n % 2 else pairs
        return ids[:, 0]

    def train(self, seed, steps, length, batch, device):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        ids = torch.randint(CLASSES, (steps * batch, length), generator=rng)
        labels = self.product(ids).view(steps, batch)
        return self.atoms[ids].view(steps, batch, length, 4).to(device), labels.to(device)

    def test(self, seed, length, device):
        """Cross all true labels with all replacement products, one example per pair."""
        rng = torch.Generator(device="cpu").manual_seed(seed)
        order = torch.randperm(NTEST, generator=rng)
        labels, other = order // CLASSES, order % CLASSES

        def conditional(target):
            prefix = torch.randint(CLASSES, (NTEST, length-1), generator=rng)
            last = self.complete[self.product(prefix), target]
            ids = torch.cat((prefix, last[:, None]), 1)
            _require(torch.equal(self.product(ids), target), "incorrect product")
            return self.atoms[ids].to(device)

        return conditional(labels), conditional(other), labels.to(device)


class S4Words(_Words):
    """Identify each proper cube rotation by its action on four unoriented diagonals."""
    def __init__(self):
        axes = torch.eye(4, dtype=torch.float64)
        lifts = list(axes)
        lifts += [torch.tensor((1, *t), dtype=torch.float64)/2
                  for t in itertools.product((-1, 1), repeat=3)]
        lifts += [(axes[i] + s*axes[j])/math.sqrt(2)
                  for i, j in itertools.combinations(range(4), 2) for s in (-1, 1)]
        lines = torch.tensor([(1, *t) for t in itertools.product((-1, 1), repeat=2)],
                             dtype=torch.float64)
        lookup = {}
        for q in lifts:
            v = q[1:].expand_as(lines)
            cross = torch.linalg.cross(v, lines)
            rotated = lines + 2*(q[0]*cross + torch.linalg.cross(v, cross))
            dots = (rotated @ lines.T).abs()
            _require(bool((dots.amax(1) - 3).abs().max() < 1e-12), "invalid cube action")
            lookup[tuple(dots.argmax(1).tolist())] = q
        perms = list(itertools.permutations(range(4)))
        _require(set(lookup) == set(perms), "missing permutation")
        # Labels are composed as permutations p[q[i]], independently of the scan.
        table = torch.tensor([[perms.index(tuple(p[i] for i in q)) for q in perms]
                              for p in perms])
        super().__init__(torch.stack([lookup[p] for p in perms]).float(), table)


class TetraWords(_Words):
    """Binary tetrahedral group in SU(2). Opposite lifts have distinct labels."""
    def __init__(self):
        atoms = torch.cat((torch.eye(4), -torch.eye(4),
                           torch.tensor(list(itertools.product((-0.5, 0.5), repeat=4)))))
        a, b = atoms[:, None], atoms[None, :]
        u, v = a[..., 1:], b[..., 1:]
        scalar = a[..., :1]*b[..., :1] - (u*v).sum(-1, keepdim=True)
        vector = a[..., :1]*v + b[..., :1]*u + torch.linalg.cross(u, v)
        words = torch.cat((scalar, vector), dim=-1)
        table = (words @ atoms.T).argmax(-1)
        _require(torch.equal(atoms[table], words), "binary tetrahedral closure")
        super().__init__(atoms, table)
