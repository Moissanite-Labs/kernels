"""Loader for Bronze Dial v2.1. Every input is a v2 artifact, pinned to the hash v2 recorded. Nothing outside v2 is read."""
import csv
import gzip
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIT_N = (1, 16, 64)
PINS = {'sass_tapes_main.txt.gz': 'e1511074d30262c2b3415882a49eebba27b218bc1ef76c72f76256078f334639',
        'sass_tapes_iso.txt.gz': '70e7e1804cbcb054eace4b3da911d771d3f01857fdc4677a85567d5e78710bce',
        'predictions_v2.csv': 'a8f63668ef4e025ebd44ff0772d20766ef52f97411a09b37c4acfb2aecdfe879'}
U = 8                                               # integer time unit: 1/8 cycle


class CheckError(Exception):
    pass


def need(ok, msg):
    """Runtime check that survives -O. No bare asserts anywhere."""
    if not ok:
        raise CheckError(msg)


def verify_inputs():
    for name, dig in PINS.items():
        need(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == dig, 'changed input ' + name)
    return len(PINS)


def split_of(arm, n):
    """T36: the 36 training rows. H: static holdout. D64: v2's N=64 depth diagnostics. W: sweep off N=64."""
    if arm == 'static':
        return 'T36' if n in FIT_N else 'H'
    return {'fence': 'F', 'depth': 'D64', 'sweep': 'W64' if n == 64 else 'W'}[arm]


def rows(splits):
    """Rows of the requested splits only. Measured times of other splits are never returned."""
    out = []
    with (HERE / 'predictions_v2.csv').open(newline='') as fh:
        for x in csv.DictReader(fh):
            s = split_of(x['arm'], int(x['n']))
            if s in splits:
                out.append(dict(split=s, arm=x['arm'], id=int(x['id']), n=int(x['n']), b=int(x['b']), order=x['order'],
                                param=int(x['param']), kernel=int(x['kernel']), measured=int(x['measured']), v2=float(x['S_primary'])))
    return out


def tapes(name='sass_tapes_main.txt.gz'):
    """kernel -> tuple of (class, stall, write barrier, read barrier, wait mask, k)."""
    out = {}
    with gzip.open(HERE / name, 'rt') as fh:
        for line in fh:
            uid, *toks = line.split()
            t = []
            for tok in toks:
                c, *v = tok.split('.')
                need(c in 'BEACGSQ', 'token class')
                v = [int(x) for x in v] + [0] * (5 - len(v))
                t.append((c, *v))
            need(t[0][0] == 'B' and t[-1][0] == 'E', 'clock window')
            out[int(uid)] = tuple(t)
    return out


def program(tape, n):
    """Recover the tile-level program from machine code: order string over R/W, wait literals, and the merged op string."""
    g, s = sum(x[0] == 'G' for x in tape), sum(x[0] == 'S' for x in tape)
    need(g % n == 0 and s % n == 0 and sum(x[0] == 'C' for x in tape) == n, 'tile shape')
    g, s, ng, ns, ops = g // n, s // n, 0, 0, []
    for x in tape:
        if x[0] == 'G':
            ng += 1
            if ng % g == 0:
                ops.append('R')
        elif x[0] == 'S':
            ns += 1
            if ns % s == 0:
                ops.append('W')
        elif x[0] == 'Q':
            ops.append(str(x[5]))
    merged = ''.join(ops)
    return ''.join(c for c in merged if c in 'RW'), ''.join(c for c in merged if c not in 'RW'), merged, g * 512, s * 512
