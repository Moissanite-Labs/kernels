"""CPU-only mathematical, causal and integration tests."""
import os
import sys
from pathlib import Path
import json
from fractions import Fraction as F
from itertools import product
import ast

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1')

import torch
import graph_cases
import scan_checks
from braid import (ADJ, ROPE, RQ, MIX, FULL, HEAD, RANKQ, parameter_table, relative,
                     convert, expanded, structured, fresh, perturbation)
from data import require
from scan import prefill, step, byte_diagnostics
from graph import GraphSidecar
from routing import commit, read_prefixes
from verify_projections import check_cpu
from runtime import energy


def algebra():
    values = (F(1,32), F(1,2), F(1))
    tests = 0
    for p, pp, f, q, r in product((F(0), F(1,7), F(99)), values, values, values, values):
        v, w = f*f*p+q, f*f*pp+q
        a, b = v*r/(v+r), w*r/(w+r)
        require(a-b == f*f*r*r*(p-pp)/((v+r)*(w+r)), 'Riccati perturbation')
        require(0 < a < r and abs(a-b) <= f*f*abs(p-pp), 'Riccati bound')
        tests += 1
    # Rational quaternions: opposite left transports change a signed state without
    # any change in rho,Q,R. Positive second observation noise, z2=0.
    p1 = F(1,2)
    p2 = (p1+1)/(p1+2)
    left = (1-p2)*F(1,2)
    require(left == F(1,5) and left != -left, 'signed counterexample')
    return dict(secant_identities=tests, common_p2=str(p2), signed_states=[str(left),str(-left)])


@torch.no_grad()
def braid_checks():
    rows = {}
    g = torch.Generator().manual_seed(404)
    x = torch.randint(256, (2, 261), generator=g)
    base = fresh(ADJ, 2303)
    ref = byte_diagnostics(base, x)
    for mode in (HEAD, MIX, FULL, RQ, RANKQ):
        src = fresh(ROPE, 2303) if mode == RQ else structured(2303,'cpu') if mode == RANKQ else base
        m, proof = convert(src, mode)
        logits, state, _ = prefill(m, x[:, :256])
        y = m(x)
        leak = (y[:, :256]-m(torch.cat((x[:, :256], (x[:, 256:]+1)%256), 1))[:, :256]).abs().max()
        require(leak.item() == 0., 'future byte leakage')
        e = relative(logits, y[:,255])
        for j in range(256,261):
            logits, state, _ = step(m, x[:,j:j+1], state)
            e = max(e, relative(logits, y[:,j]))
        require(e < 1.e-5 and state.n == 261, 'converted cache')
        rows[mode] = dict(max_rel=e, leak=leak.item(), packed_layers=len(proof))
        if mode not in (RQ, RANKQ):
            delta = perturbation(byte_diagnostics(m, x), ref)
            rows[mode]['delta'] = delta
            for key in ('p','beta'):
                if mode == HEAD:
                    require(delta[key]['max_abs'] == 0., 'readout touched observer')
                if mode == MIX:
                    require(delta[key]['by_layer_max_abs'][0] == 0., 'first observer changed')
                if mode == FULL:
                    require(delta[key]['max_abs'] > 1e-5, 'missing gate intervention')
        if mode == RANKQ:
            err = relative(src(x), expanded(src)(x))
            require(err < 1e-5, 'rank expansion')
            rows[mode]['before_lut_relative'] = err
    return rows


def router_checks():
    cases = graph_cases.cases(402007,256,1)
    prefixes = [c.tokens for c in cases]
    model = fresh(ADJ,2303)
    raw = read_prefixes(model, prefixes)
    signals = [x['nis'] for x in raw]
    cut = sorted(signals)[len(raw)//2]
    require(min(signals)<cut, 'degenerate gate')
    ask = [s >= cut for s in signals]
    one = commit(prefixes, raw, ask)
    strict = commit(prefixes, raw, ask, True)
    require(0 < one['calls'] == sum(ask) < len(raw) == strict['calls'], 'ineffective abstention')
    require(strict['answers'] == [x.label for x in cases], 'verification failed')
    require(commit([b'plain stream'], [dict(pred=97)], [True], True) ==
            dict(answers=[97], calls=0, corrections=0), 'untyped query reached sidecar')
    # Reversing all neural commitments cannot change a strictly verified answer.
    bad = [dict(pred=255-v['pred']) for v in raw]
    require(commit(prefixes,bad,ask,True)['answers'] == strict['answers'], 'unverified answer')
    for f in ('graph.py', 'routing.py'):
        tree = ast.parse((ROOT/f).read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import,ast.ImportFrom)):
                names = [node.module] if isinstance(node,ast.ImportFrom) else [n.name for n in node.names]
                require(not set(names) & {'graph_cases','graph_trial'}, 'oracle import')
    return dict(n=len(raw), calls=one['calls'], strict_correct=len(raw), passthrough=True,
                corrections=strict['corrections'])


def verify():
    synthetic = [(i/10, 60.+i, 1) for i in range(6)]
    require(energy(synthetic,0.,.5,125)['energy_tok_per_j'] == 4., 'integrator')
    try:
        energy(synthetic[:4],0.,.5,125)
    except ValueError as exc:
        require('insufficient' in str(exc), 'unexpected energy failure')
    else:
        raise ValueError('sparse telemetry accepted')
    return dict(architecture=parameter_table(), algebra=algebra(), scan=scan_checks.cpu_checks(),
                projection=check_cpu(), graph=graph_cases.verify(), routing=router_checks(),
                braid=braid_checks(), meter_test=True, result='PASS')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = verify()
    require(not torch.cuda.is_initialized(), 'CUDA initialized')
    print(json.dumps(dict(**data,cuda_initialized=False), sort_keys=True, indent=2, allow_nan=False))
