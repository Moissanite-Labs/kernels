"""Check quant.c against direct conditional solves and exhaustive finite books."""
import ctypes as ct
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, ROOT, book, check, np, original, ptr
from rotation import signs

QUANT = ROOT / 'build/quant.so'
E8_DIR = ROOT.parent / 'e8-wishart-codebook/studies/e8-wishart-strataflux/c11'
MUTATIONS = {
    'ldlq_sign': ('w[pos+h]+shift[h][u]', 'w[pos+h]-shift[h][u]'),
    'omit_adjacent_block': ('for(int i=j+8;i<k;i++)', 'for(int i=j+16;i<k;i++)'),
    'unscaled_residual': ('w[pos+h]-scale[row]*y[pos+h]', 'w[pos+h]-y[pos+h]'),
    'wrong_parity_cost': ('dot-=2.0*a[7]', 'dot-=2.0*a[0]'),
    'wrong_odd_orbit': ('best==5 || best==15', 'best==15'),
    'truncate_orbits': ('bits==12 ? 9 : 17', 'bits==12 ? 6 : 9'),
    'halve_dot': ('scale - 2*dot', 'scale - dot'),
}


def sylvester(width=64):
    h = np.ones((1, 1))
    while len(h)<width:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(width)


def fixture():
    # Take a principal subproblem BEFORE computing feedback. The independent
    # Sylvester construction avoids calling the FWHT implementation under test.
    transform = signs(0, 'q')[:64, None] * sylvester()
    w = original(0, 'q')[:16, :64].astype('f8') @ transform
    gram = np.load(CACHE / 'grams/cal.0.q.npy')[:64, :64]
    g = transform.T @ gram @ transform + .01 * np.eye(64)
    scales = np.concatenate([w.std(axis=1) * factor for factor in (.75, .6)]).astype('f4')
    return (np.tile(w, (2, 1)).astype('f4'), scales, np.repeat([12, 15], 16).astype('u1'), g)


def schur(g, feedback):
    """Freeze suffix errors, solve all free lanes, retain last eight of prefix."""
    k = len(g)
    check(feedback.shape == (k//8, k, 8) and feedback.dtype == np.float32, 'LDLQ shape')
    result = np.zeros_like(feedback)
    differences = []
    for j in range(0, k-8, 8):
        p = j + 8
        # e_free = -e_suffix G_sf inv(G_ff), so the shifted target has + sign.
        exact = np.linalg.solve(g[:p, :p], g[:p, p:])[-8:].T
        result[j//8, p:] = exact
        differences.append(float(np.max(abs(exact - feedback[j//8, p:]))))
    check(max(differences) < 1e-6, 'LDLQ direct solve')
    return result, max(differences)


def exhaustive(w, scale, bits, y, ids, direct):
    """Accept all finite-book ties. Reproduce single-round FMA in the shift."""
    _, k = w.shape
    lattice = book().astype('f8')
    squared = (lattice*lattice).sum(axis=1)
    residual = (w - scale[:, None] * y).astype('f8')
    for j in range(k-8, -1, -8):
        target = w[:, j:j+8].copy()
        if direct is not None:
            shift = np.zeros_like(target)
            for i in range(j+8, k):
                f = direct[j//8, i].astype('f8')
                shift[:] = residual[:, i:i+1] * f + shift
            target += shift
        for width, count in ((12, 3985), (15, 31361)):
            rows = np.flatnonzero(bits == width)
            rank = ids[rows, j//8]
            if np.any(rank >= count) or not np.array_equal(lattice[rank], y[rows, j:j+8]):
                return False
            # Omit constant ||target||² and divide scores by the positive scale.
            scores = target[rows].astype('f8') @ lattice[:count].T
            scores *= -2
            scores += scale[rows, None] * squared[:count]
            chosen = scores[np.arange(len(rows)), rank]
            if np.any(chosen != scores.min(axis=1)):
                return False
    return True


def accepts(encode, inputs, feedback, direct):
    w, scale, bits = inputs
    m, k = w.shape
    y = np.empty((m, k), 'i1')
    ids = np.empty((m, k//8), 'u2')
    ok = encode(m, k, ptr(w), ptr(scale), None if feedback is None else ptr(feedback),
                ptr(bits), ptr(y), ptr(ids))
    return ok == 1 and exhaustive(w, scale, bits, y, ids, direct)


def compile_mutants(dest):
    """Compile all edits together, renaming symbols to isolate each variant."""
    source = (ROOT / 'quant.c').read_text()
    variants = [source]
    for name, (old, new) in MUTATIONS.items():
        check(source.count(old) == 1, ('ambiguous quantization mutation', name))
        symbols = ('pattern', 'norm2', 'nearest', 'encode')
        variants.extend(f'#define {s} {s}_{name}' for s in symbols)
        variants.append(source.replace(old, new))
        variants.extend(f'#undef {s}' for s in symbols)
    subprocess.run(['gcc', '-O3', '-Wall', '-Wextra', '-Werror', '-std=c11', '-fPIC',
                    '-shared', '-march=native', '-ffp-contract=off', '-fopenmp', '-I', E8_DIR,
                    '-x', 'c', '-', '-x', 'none', QUANT, '-lm', '-o', dest],
                   input='\n'.join(variants), text=True, check=True)
    return ct.CDLL(str(dest))


def grouped_sample():
    """Check sixteen slope pairs in the high-leverage layer-11 down projection."""
    from common import projection
    from codec import unpack_codes
    from groups import GROUPED, WIDE
    from rotation import basis

    layer, name, row = 11, 'down', 159
    check(len(GROUPED+WIDE) == 16, 'grouped inventory')
    gram = np.load(CACHE / 'grams/cal.11.down.npy')[:-1].astype('f8')
    k = len(gram)
    gram.flat[::k+1] += 1e-4
    lower = np.linalg.cholesky(gram)
    del gram
    w = original(layer, name)
    targets = {(s,b): basis(w, layer, name, s, b)[row].copy() for s in 'rd' for b in (64,128)}
    edges = 0
    for method in GROUPED+WIDE:
        width=128 if method in WIDE else 64
        codes, packed, _ = projection(method, layer, name)
        source = method[:-1] + ('D' if method.endswith('G') else 'N')
        check(np.array_equal(codes, projection(source, layer, name)[0]), 'grouped changed codes')
        y = unpack_codes(int(method[1:3]), codes[row:row+1], k)[0]
        z = np.zeros((3, k))
        z[0, :k//2], z[1, k//2:] = y[:k//2], y[k//2:]
        z[2] = targets[method.split('_')[1][0],width]
        # Undo the input transform and solve in the original teacher basis.
        # This avoids the production solver's 2x2 normal equations.
        original_basis = (z.reshape(3, -1, width) @ sylvester(width)).reshape(3, k) * signs(layer, name)
        first, second, target = original_basis @ lower
        design = np.column_stack((first, second))
        lo = 2.0**-29
        opt = np.linalg.lstsq(design, target, rcond=None)[0]
        if min(opt) < lo:
            edges += 1
            choices = []
            for i in (0, 1):
                candidate = np.full(2, lo)
                rhs = target - lo * design[:, 1-i]
                candidate[i] = max(lo, np.linalg.lstsq(design[:, [i]], rhs, rcond=None)[0][0])
                choices.append(candidate)
            opt = min(choices, key=lambda x: np.linalg.norm(design @ x - target))
        stored = packed.view('<f2').reshape(-1, 2)[row]
        check(np.array_equal(stored, (opt * 32).astype('<f2')), ('grouped scales', method))
    check(0 < edges < len(GROUPED+WIDE), 'need both edge and interior scale solutions')
    return dict(pairs=len(GROUPED+WIDE), boundary=edges)


def verify():
    from rht import feedback
    dll = ct.CDLL(str(QUANT))
    check(dll.init_book() == 1, 'finite E8 book')
    w, scale, bits, g = fixture()
    inputs = w, scale, bits
    f = feedback(g.copy())
    direct, discrepancy = schur(g, f)
    check(accepts(dll.encode, inputs, None, None), 'finite nearest without feedback')
    check(accepts(dll.encode, inputs, f, direct), 'finite nearest with feedback')
    killed = []
    with tempfile.TemporaryDirectory(dir=ROOT / 'build') as tmp:
        mutants = compile_mutants(Path(tmp) / 'mutants.so')
        check(accepts(mutants.encode, inputs, f, direct), 'recompiled quantizer control')
        for name in MUTATIONS:
            encode = getattr(mutants, 'encode_' + name)
            check(not accepts(encode, inputs, f, direct), ('surviving quantization mutation', name))
            killed.append(name)
    return dict(blocks_per_book=2 * int(np.count_nonzero(bits == 12)) * (w.shape[1]//8),
                direct_solves=len(g)//8-1, max_abs_feedback=discrepancy, killed=killed,
                grouped=grouped_sample())


if __name__ == '__main__':
    print(verify())
