"""Door 45 KG-2. Full Door 40 signed-word and byte mixes from frozen CPU fits.

Calibration and reporting use the exact same target grids in both modes.
There is no rank training. Word inputs contain only single-letter features.
"""
import ctypes as ct
import functools
import json
import math
from pathlib import Path
import subprocess
import tempfile

import torch
import torch.nn.functional as F

from braid40 import ADJ, MIX, TRANS, TokenLocal2T, convert
from door30_data import corpus, digest, require
from door30_groups import TetraWords
from door30_models import D, HEADS, fresh, hamilton, conj, unit
from training40 import LM_SEEDS, WORD_SEEDS

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'quality_assets'
LM_LENGTHS = (128, 512, 1024)
WORD_LENGTHS = (256, 1024)
TARGETS = 60 * 1024
EXAMPLES = 24 * 24


def load_model(seed):
    """Fresh CPU object per invocation, with only trained FP32 parameters."""
    require(seed in (*LM_SEEDS, *WORD_SEEDS), 'unknown quality checkpoint')
    model = fresh(ADJ, seed, group='2T' if seed in WORD_SEEDS else False)
    wire = (ASSETS/f'{seed}.f32').read_bytes()
    require(digest(wire) == _training()['models'][str(seed)]['sha256'], 'checkpoint drift')
    flat = torch.frombuffer(bytearray(wire), dtype=torch.float32)
    require(flat.numel() == sum(p.numel() for p in model.parameters()), 'checkpoint size')
    torch.nn.utils.vector_to_parameters(flat, model.parameters())
    return model.eval().requires_grad_(False)


@functools.lru_cache(maxsize=1)
def _training():
    rec = json.loads((ASSETS/'training.json').read_bytes())
    require(set(rec['models']) == set(map(str, (*LM_SEEDS, *WORD_SEEDS))), 'missing models')
    for s, r in rec['models'].items():
        require((r['task'], r['train']['steps'], r['train']['batch']) ==
                (('LM', 192, 16) if int(s) in LM_SEEDS else ('2T', 208, 64)), 'curriculum')
    return rec


@functools.lru_cache(maxsize=1)
def _terminal():
    # Independent CPU-only sequential implementation for full R4. No GPU toolchain.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'word_ref45.so'
        subprocess.run(['cc', '-O3', '-std=c11', '-ffp-contract=off', '-shared',
                        '-fPIC', str(ROOT/'word_ref45.c'), '-o', str(path)], check=True)
        fn = ct.CDLL(str(path)).word_terminal
        fn.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
        fn.restype = None
        return fn


def _cpu_logits(local, letters):
    # Exact coordinates on {−1,−1/2,0,1/2,1} identify a single letter in base 5.
    def index(x):
        a, b, c, d = (2*x+2).int().unbind(-1)
        return ((a*5+b)*5+c)*5+d
    lookup = torch.full((625,), 255, dtype=torch.uint8)
    lookup[index(local.alphabet)] = torch.arange(24, dtype=torch.uint8)
    ids = lookup[index(letters)].contiguous()
    require(int(ids.max()) < 24 and torch.equal(local.alphabet[ids.long()], letters), 'letter lookup')
    z, gates = local.v.split((D, 3*HEADS), -1)
    z = unit(z.view(-1, HEADS, 4))
    u = unit(local.u.view(-1, HEADS, 4))
    a, b, c = gates.sigmoid().chunk(3, -1)
    rho = 1.-.0002*a

    def features(q, r):
        return torch.cat((u.transpose(1, 2), z.transpose(1, 2), torch.stack((rho,q,r), 1)), 1)
    table = torch.cat((features(.5+b, (1.+c)*2.**-12), features((1.+b)*2.**-20, 2.+4.*c)))
    require(table.shape == (48, 11, 16) and table.is_contiguous() and table.dtype == torch.float32
            and table.device.type == ids.device.type == 'cpu' and ids.ndim == 2, 'word table')
    m = torch.empty(len(ids), HEADS, 4, dtype=torch.float32)
    _terminal()(*ids.shape, ids.data_ptr(), table.data_ptr(), m.data_ptr())
    model = local.model
    signed = hamilton(m, conj(unit(model.frame)))
    return model.output(model.norm(signed.flatten(-2)))


def _words(local, inputs):
    true, crossed, labels = inputs
    all_inputs = torch.cat((true, crossed))
    if true.is_cuda:
        # Match Door 40's M=1 token-local maps, direct M=16 final classifier.
        logits = torch.cat([local(b) for b in all_inputs.split(16)])
    else:
        logits = _cpu_logits(local, all_inputs)
    require(bool(torch.isfinite(logits).all()), 'nonfinite predictions')
    # Cross-check the first genuine and crossed probes using inherited pair-tree/Triton.
    probe = torch.cat((true[:8], crossed[:8]))
    ref = local(probe)
    discrepancy = float((ref - torch.cat((logits[:8], logits[EXAMPLES:EXAMPLES+8]))).abs().max())
    require(discrepancy <= .001, 'word implementation disagreement')
    pred, null = logits.argmax(-1).chunk(2)
    return dict(examples=len(labels), correct=int((pred == labels).sum()),
                null_correct=int((null == labels).sum()), probe_max_abs=discrepancy,
                predictions=bytes(pred.tolist()).hex(), null_predictions=bytes(null.tolist()).hex())


def _nll(model, val, n):
    x = val[:, :1024].reshape(-1, n)
    y = val[:, 1:1025].reshape(-1, n)
    costs = []
    for ids, labels in zip(x.split(8192//n), y.split(8192//n), strict=True):
        costs.append(float(F.cross_entropy(model(ids).flatten(0, 1), labels.flatten(), reduction='sum')))
    return dict(nll_nats=costs, targets=x.numel(), bpb=math.fsum(costs)/(x.numel()*math.log(2)))


def _arms(seed):
    model = load_model(seed)
    arms = {ADJ: model}
    for arm in ((MIX, TRANS) if seed in WORD_SEEDS else (MIX,)):
        converted, proof = convert(model, arm)
        prefix = ('encoder.0', 'encoder.1') if seed in WORD_SEEDS else ('blocks.0.ff', 'blocks.1.ff')
        expected = {'output'} | {f'{k}.{j}' for k in prefix for j in ('up', 'down')}
        require(set(proof) == (expected if arm == MIX else {'transition'}), 'wrong quantized maps')
        arms[arm] = converted
    # Pack on CPU before transfer, identical codes and scales on both devices.
    return arms.items()


@torch.no_grad()
def run_quality(device):
    _, val, data = corpus()
    require(data == _training()['data'], 'training split mismatch')
    val = val.long().to(device)
    lm, words = {}, {}
    for seed in LM_SEEDS:
        row = lm[str(seed)] = {}
        for arm, model in _arms(seed):
            model.to(device)
            scores = {str(n): _nll(model, val, n) for n in LM_LENGTHS}
            row[arm] = dict(scores=scores, drift=max(0., scores['1024']['bpb']-scores['128']['bpb']))
    group = TetraWords()
    alphabet = torch.unique(group.atoms, dim=0).to(device)
    for seed in WORD_SEEDS:
        inputs = {str(n): group.test(seed+20000+10*n, n, device) for n in WORD_LENGTHS}
        row = words[str(seed)] = {}
        for arm, model in _arms(seed):
            local = TokenLocal2T(model.to(device), alphabet)
            row[arm] = {n: _words(local, batch) for n, batch in inputs.items()}
    result = dict(lm=lm, words=words, training_sha256=digest((ASSETS/'training.json').read_bytes()),
                  validation_sha256=data['validation_windows_sha256'])
    result['sha256'] = _evidence_hash(result)
    return result


def _evidence_hash(result):
    evidence = {k:v for k,v in result.items() if k != 'sha256'}
    return digest(json.dumps(evidence, sort_keys=True, allow_nan=False, separators=(',', ':')).encode())


def _finite(x, lo, hi):
    return type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi


def replay_quality(result):
    """Rebuild hit counts from raw predictions and labels, and bpb from nats."""
    require(set(result) == {'lm','words','training_sha256','validation_sha256','sha256'} and
            result['sha256'] == _evidence_hash(result) and
            result['training_sha256'] == digest((ASSETS/'training.json').read_bytes()) and
            result['validation_sha256'] == _training()['data']['validation_windows_sha256'],
            'wrong quality inputs')
    require(set(result['lm']) == set(map(str, LM_SEEDS)) and
            set(result['words']) == set(map(str, WORD_SEEDS)), 'missing quality seed')
    byte_summary, word_summary = {}, {}
    valid = True
    for seed in LM_SEEDS:
        row = result['lm'][str(seed)]
        require(set(row) == {ADJ, MIX}, 'missing byte arm')
        score = {}
        for arm, d in row.items():
            require(set(d) == {'scores', 'drift'} and set(d['scores']) == set(map(str, LM_LENGTHS)),
                    'missing byte length')
            for n, cell in d['scores'].items():
                costs = cell['nll_nats']
                require(set(cell) == {'nll_nats', 'targets', 'bpb'} and len(costs) == 8 and
                        all(_finite(x, 1.e-12, 1.e7) for x in costs) and cell['targets'] == TARGETS and
                        math.fsum(costs)/(TARGETS*math.log(2)) == cell['bpb'], 'wrong byte loss')
            score[arm] = d['scores']['1024']['bpb']
            require(d['drift'] == max(0., score[arm]-d['scores']['128']['bpb']), 'wrong drift')
            valid &= d['drift'] <= .001
        delta = score[MIX]-score[ADJ]
        valid &= delta <= .015
        byte_summary[str(seed)] = dict(bpb_1024=score, delta_bpb=delta,
                                       fp32_drift=row[ADJ]['drift'], mixed_drift=row[MIX]['drift'])
    for seed in WORD_SEEDS:
        row = result['words'][str(seed)]
        require(set(row) == {ADJ, MIX, TRANS} and all(set(d) == set(map(str, WORD_LENGTHS))
                                                     for d in row.values()), 'missing word arm/length')
        summary = word_summary[str(seed)] = {}
        for n in WORD_LENGTHS:
            gen = torch.Generator(device='cpu').manual_seed(seed+20000+10*n)
            labels = (torch.randperm(EXAMPLES, generator=gen)//24).tolist()
            counts = {}
            for arm, d in row.items():
                cell = d[str(n)]
                require(set(cell) == {'examples','correct','null_correct','probe_max_abs',
                                      'predictions','null_predictions'} and cell['examples'] == EXAMPLES
                        and _finite(cell['probe_max_abs'], 0., .001), 'wrong word evidence')
                for prefix in ('', 'null_'):
                    pred = bytes.fromhex(cell[prefix+'predictions'])
                    hits = cell[prefix+'correct']
                    require(len(pred) == EXAMPLES and max(pred) < 24 and type(hits) is int and
                            hits == sum(x == y for x, y in zip(labels, pred, strict=True)),
                            'word hit count drift')
                counts[arm] = cell['correct']
                if arm in (ADJ, MIX):
                    valid &= cell['correct'] == EXAMPLES and cell['null_correct'] == 24
            lost = counts[ADJ]-counts[TRANS]
            valid &= lost >= (144 if n == 1024 else 1)
            summary[str(n)] = dict(hits=counts, transport_lost=lost)
    return {'pass': valid, 'lm': byte_summary, 'words': word_summary}
