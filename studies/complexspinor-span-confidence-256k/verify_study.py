"""CPU-only verifier for the ComplexSpinor span-confidence 256K study.

Pure standard library. Recomputes every claimed metric directly from the
staged CSV and JSON artifacts: the pooled CUDA-graph serving rates and
strict win counts, the 16K/32K/64K/128K/256K exact hit rates and write
accounting, the span-confidence separation and tail crossovers, the
adversarial overwrite/overflow/distractor tests, the archived grid
regression, prefill timing, device operation summaries, precision-recall
operating points, serving and long-replay parity, worker teardown and
board energy, the validation lock selection, and the decision record.
Full mode also verifies the sealed SHA256SUMS inventory, the
preregistration and lock seals, WEIGHTS=0 hygiene, zero bare asserts,
the raw-omission provenance record, and the R4 receipts. It never calls
CUDA and never performs neural inference. Full GPU re-execution requires
an NVIDIA GPU and artifacts that are not distributed, as documented in
REPRODUCE.md.
"""
import ast
import csv
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from decimal import Decimal as D
from decimal import ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEX64 = re.compile(r'^[0-9a-f]{64}$')
FLAGS = (('-I', '-B'), ('-I', '-O', '-B'), ('-I', '-B', '-W', 'error'))
TOOLS = ('verify_study', 'mutate_study')
SEEDS = ('24017', '24043', '24089')
BATCHES = (1, 8, 32, 64, 128)
ARMS = ('A-precast', 'C-precast', 'FIFO-32', 'FIFO-128', 'SPANCONF-32',
        'TAU-SPANCONF-32', 'SPANCONF-128', 'CONTGATE-32', 'CONTGATE-128')
READERS = ('FIFO-32', 'FIFO-128', 'SPANCONF-32', 'TAU-SPANCONF-32',
           'SPANCONF-128', 'CONTGATE-32', 'CONTGATE-128')
UNTRAINED = ('FIFO-32', 'FIFO-128', 'SPANCONF-32', 'TAU-SPANCONF-32',
             'SPANCONF-128')
LENGTHS = (16384, 32768, 65536, 131072, 262144)
TASKS = ('one', 'two', 'three', 'four', 'overwrite', 'passive')
GRID_T = {'2048': (2048, 4096), '4096': (4096, 8192)}
FORBIDDEN_SUFFIXES = ('.npz', '.npy', '.pt', '.pth', '.bin', '.safetensors',
                      '.onnx', '.gguf', '.ckpt', '.so', '.o', '.a', '.cubin',
                      '.ptx', '.ttir', '.ttgir', '.llir', '.gz', '.log', '.pyc')
FORBIDDEN_DIRS = {'build', 'inputs', 'raw', 'snapshots', 'weights',
                  '__pycache__', '.cache'}
MAX_TOTAL_BYTES = 2 * 1024 * 1024
LOCAL_MODULES = {'verify_study', 'mutate_study', 'run_r4'}
REL_TOL = D('1e-12')
STAT_TOL = D('1e-9')
DEVICE_OPS_RAW_ROWS = 15012
DEVICE_OPS_RAW_SHA256 = '5a37c7094443eff978c20a6ad0ba168f96b908e12810f390ed7dd9ea829ff5a5'
PR_RAW_ROWS = 141009
PR_RAW_SHA256 = '07f8a318538f2573d4f0bfe47e5b6b636466a59c66b5990851f2ee1cb542517c'
ORIGINAL_PREREG_SHA256 = '62b95511df9950866e10f8a53dcaebc6c70d53bdf502be1046fb87c707bdf924'

# Claimed exact hit counts per length, from the report. 16K..128K are out
# of 1,152 prompts; 256K is out of 576.
CLAIMED_HITS = {
    'FIFO-32': (1098, 1072, 193, 82, 34),
    'FIFO-128': (1098, 1098, 1099, 1101, 541),
    'SPANCONF-32': (1098, 1098, 1099, 1101, 541),
    'TAU-SPANCONF-32': (1098, 1098, 1098, 1101, 541),
    'SPANCONF-128': (1098, 1098, 1099, 1101, 541),
    'CONTGATE-32': (1089, 1093, 1084, 1086, 537),
    'CONTGATE-128': (1089, 1093, 1084, 1086, 537),
    'Unlimited NL5': (1098, 1098, 1099, 1101, 541),
    'Unlimited CONTGATE': (1089, 1093, 1084, 1086, 537),
}
CLAIMED_TOTALS = (1152, 1152, 1152, 1152, 576)
CLAIMED_PCT = ('95.31', '95.31', '95.40', '95.57', '93.92')

# Write accounting on the pooled 'all' rows: (T, arm) -> fields.
CLAIMED_ACCOUNTING = {
    (32768, 'FIFO-32'): dict(exact=18026, off=12855, evictions=60, true_evicted=44,
                             rescued=26, admitted_off=12855, lost=26),
    (32768, 'SPANCONF-32'): dict(exact=18026, off=12855, evictions=54, true_evicted=0,
                                 rescued=0, admitted_off=12849, lost=0),
    (65536, 'FIFO-32'): dict(exact=17990, off=26462, evictions=6302, true_evicted=2697,
                             rescued=906, admitted_off=26462, lost=906),
    (65536, 'SPANCONF-32'): dict(exact=17990, off=26462, evictions=5505, true_evicted=0,
                                 rescued=0, admitted_off=25665, lost=0),
    (65536, 'TAU-SPANCONF-32'): dict(exact=17989, off=48, evictions=0, true_evicted=0,
                                     rescued=0, admitted_off=48, lost=1),
    (131072, 'FIFO-32'): dict(exact=18047, off=53678, evictions=30456, true_evicted=8232,
                              rescued=1019, admitted_off=53678, lost=1019),
    (131072, 'SPANCONF-32'): dict(exact=18047, off=53678, evictions=20983, true_evicted=0,
                                  rescued=0, admitted_off=43891, lost=0),
    (131072, 'TAU-SPANCONF-32'): dict(exact=18045, off=102, evictions=0, true_evicted=0,
                                      rescued=0, admitted_off=102, lost=0),
    (262144, 'FIFO-32'): dict(exact=9007, off=53152, evictions=38245, true_evicted=6216,
                              rescued=507, admitted_off=53152, lost=507),
    (262144, 'FIFO-128'): dict(exact=9007, off=53152, evictions=0, true_evicted=0,
                               rescued=0, admitted_off=53152, lost=0),
    (262144, 'SPANCONF-32'): dict(exact=9007, off=53152, evictions=19318, true_evicted=0,
                                  rescued=0, admitted_off=33358, lost=0),
    (262144, 'TAU-SPANCONF-32'): dict(exact=9003, off=98, evictions=0, true_evicted=0,
                                      rescued=0, admitted_off=98, lost=0),
    (262144, 'SPANCONF-128'): dict(exact=9007, off=53152, evictions=0, true_evicted=0,
                                   rescued=0, admitted_off=53152, lost=0),
    (262144, 'CONTGATE-32'): dict(exact=8965, off=502, evictions=0, true_evicted=0,
                                  rescued=0, admitted_off=502, lost=4),
    (262144, 'CONTGATE-128'): dict(exact=8965, off=502, evictions=0, true_evicted=0,
                                   rescued=0, admitted_off=502, lost=4),
}

# Strict multi-hop subset hits per length (task 'multi').
CLAIMED_MULTI = {
    'FIFO-32': (627, 614, 89, 0, 0),
    'FIFO-128': (627, 628, 629, 632, 310),
    'SPANCONF-32': (627, 628, 629, 632, 310),
    'TAU-SPANCONF-32': (627, 628, 629, 632, 310),
    'SPANCONF-128': (627, 628, 629, 632, 310),
    'CONTGATE-32': (619, 623, 616, 621, 310),
    'CONTGATE-128': (619, 623, 616, 621, 310),
    'Unlimited NL5': (627, 628, 629, 632, 310),
    'Unlimited CONTGATE': (619, 623, 616, 621, 310),
}
CLAIMED_MULTI_TOTALS = (672, 672, 672, 672, 336)

# 256K per-suite hits for the five reported arms.
CLAIMED_SUITES_256K = {
    'one': {'FIFO-32': 0, 'Unlimited NL5': 94, 'SPANCONF-32': 94,
            'TAU-SPANCONF-32': 94, 'CONTGATE-32': 93},
    'two': {'FIFO-32': 0, 'Unlimited NL5': 93, 'SPANCONF-32': 93,
            'TAU-SPANCONF-32': 93, 'CONTGATE-32': 93},
    'three': {'FIFO-32': 0, 'Unlimited NL5': 95, 'SPANCONF-32': 95,
              'TAU-SPANCONF-32': 95, 'CONTGATE-32': 95},
    'four': {'FIFO-32': 0, 'Unlimited NL5': 83, 'SPANCONF-32': 83,
             'TAU-SPANCONF-32': 83, 'CONTGATE-32': 83},
    'overwrite': {'FIFO-32': 34, 'Unlimited NL5': 94, 'SPANCONF-32': 94,
                  'TAU-SPANCONF-32': 94, 'CONTGATE-32': 92},
    'passive': {'FIFO-32': 0, 'Unlimited NL5': 82, 'SPANCONF-32': 82,
                'TAU-SPANCONF-32': 82, 'CONTGATE-32': 81},
}

# Native distinct-key occupancy per length: (min, max, over32, over128, n).
CLAIMED_OCCUPANCY = {
    16384: (14, 28, 0, 0, 1152),
    32768: (18, 38, 28, 0, 1152),
    65536: (24, 53, 982, 0, 1152),
    131072: (37, 76, 1152, 0, 1152),
    262144: (67, 113, 576, 0, 576),
}

# Prose suppression on the pooled rows: (T, arm) -> (baseline, emitted,
# admitted, admitted_fold quantized to 2 places).
CLAIMED_SUPPRESSION = {
    (16384, 'TAU-SPANCONF-32'): (5964, 16, 16, '372.75'),
    (16384, 'CONTGATE-32'): (5964, 56, 56, '106.50'),
    (32768, 'TAU-SPANCONF-32'): (12855, 22, 22, '584.32'),
    (32768, 'CONTGATE-32'): (12855, 104, 104, '123.61'),
    (32768, 'SPANCONF-32'): (12855, 12855, 12849, '1.00'),
    (65536, 'TAU-SPANCONF-32'): (26462, 48, 48, '551.29'),
    (65536, 'CONTGATE-32'): (26462, 256, 256, '103.37'),
    (65536, 'SPANCONF-32'): (26462, 26462, 25665, '1.03'),
    (131072, 'TAU-SPANCONF-32'): (53678, 102, 102, '526.25'),
    (131072, 'CONTGATE-32'): (53678, 506, 506, '106.08'),
    (131072, 'SPANCONF-32'): (53678, 53678, 43891, '1.22'),
    (262144, 'TAU-SPANCONF-32'): (53152, 98, 98, '542.37'),
    (262144, 'CONTGATE-32'): (53152, 502, 502, '105.88'),
    (262144, 'CONTGATE-128'): (53152, 502, 502, '105.88'),
    (262144, 'SPANCONF-32'): (53152, 53152, 33358, '1.59'),
}

# Pooled adversarial distractor counts per (arm, kind):
# (n, initial, false_write, admitted, exact_decoy, overwritten, hit, decoy).
CLAIMED_DISTRACTORS = {
    ('FIFO-32', 'negated'): (198, 166, 173, 173, 173, 147, 19, 173),
    ('FIFO-32', 'hypothetical'): (189, 172, 16, 16, 11, 9, 163, 11),
    ('FIFO-32', 'quoted'): (189, 166, 41, 41, 41, 37, 129, 41),
    ('SPANCONF-32', 'negated'): (198, 166, 173, 173, 173, 147, 19, 173),
    ('SPANCONF-32', 'hypothetical'): (189, 172, 16, 16, 11, 9, 163, 11),
    ('SPANCONF-32', 'quoted'): (189, 166, 41, 41, 41, 37, 129, 41),
    ('TAU-SPANCONF-32', 'negated'): (198, 166, 173, 173, 173, 147, 19, 173),
    ('TAU-SPANCONF-32', 'hypothetical'): (189, 172, 8, 8, 6, 5, 167, 6),
    ('TAU-SPANCONF-32', 'quoted'): (189, 166, 3, 3, 3, 2, 164, 3),
    ('CONTGATE-32', 'negated'): (198, 165, 171, 171, 171, 144, 21, 171),
    ('CONTGATE-32', 'hypothetical'): (189, 169, 15, 15, 11, 9, 160, 11),
    ('CONTGATE-32', 'quoted'): (189, 164, 36, 36, 36, 33, 131, 36),
}
CLAIMED_DECOY_TOTALS = {'FIFO-32': 225, 'FIFO-128': 225, 'SPANCONF-32': 225,
                        'SPANCONF-128': 225, 'TAU-SPANCONF-32': 182,
                        'CONTGATE-32': 218, 'CONTGATE-128': 218}

# Pooled forced-overwrite counts per arm:
# (total, both, lower, updated, query_hit, lower_hit).
CLAIMED_OVERWRITE = {
    'FIFO-32': (192, 167, 167, 167, 190, 167),
    'FIFO-128': (192, 167, 167, 167, 190, 167),
    'SPANCONF-32': (192, 167, 68, 68, 190, 68),
    'TAU-SPANCONF-32': (192, 167, 68, 68, 190, 68),
    'SPANCONF-128': (192, 167, 68, 68, 190, 68),
    'CONTGATE-32': (192, 160, 126, 126, 184, 126),
    'CONTGATE-128': (192, 160, 126, 126, 184, 126),
}

# Pooled genuine-overflow counts per (arm, n, mode):
# (extracted, retained, first_half, last_half).
CLAIMED_OVERFLOW = {
    ('FIFO-32', '40', 'injected'): (120, 96, 36, 60),
    ('FIFO-32', '40', 'text'): (115, 96, 39, 57),
    ('FIFO-32', '48', 'injected'): (144, 96, 24, 72),
    ('FIFO-32', '48', 'text'): (144, 96, 24, 72),
    ('FIFO-128', '40', 'injected'): (120, 120, 60, 60),
    ('FIFO-128', '40', 'text'): (115, 115, 58, 57),
    ('FIFO-128', '48', 'injected'): (144, 144, 72, 72),
    ('FIFO-128', '48', 'text'): (144, 144, 72, 72),
    ('SPANCONF-32', '40', 'injected'): (120, 96, 39, 57),
    ('SPANCONF-32', '40', 'text'): (115, 96, 50, 46),
    ('SPANCONF-32', '48', 'injected'): (144, 96, 48, 48),
    ('SPANCONF-32', '48', 'text'): (144, 96, 46, 50),
    ('TAU-SPANCONF-32', '40', 'injected'): (120, 96, 39, 57),
    ('TAU-SPANCONF-32', '40', 'text'): (115, 96, 50, 46),
    ('TAU-SPANCONF-32', '48', 'injected'): (144, 96, 48, 48),
    ('TAU-SPANCONF-32', '48', 'text'): (144, 96, 46, 50),
    ('SPANCONF-128', '40', 'injected'): (120, 120, 60, 60),
    ('SPANCONF-128', '40', 'text'): (115, 115, 58, 57),
    ('SPANCONF-128', '48', 'injected'): (144, 144, 72, 72),
    ('SPANCONF-128', '48', 'text'): (144, 144, 72, 72),
    ('CONTGATE-32', '40', 'injected'): (120, 96, 39, 57),
    ('CONTGATE-32', '40', 'text'): (113, 96, 47, 49),
    ('CONTGATE-32', '48', 'injected'): (144, 96, 48, 48),
    ('CONTGATE-32', '48', 'text'): (144, 96, 46, 50),
    ('CONTGATE-128', '40', 'injected'): (120, 120, 60, 60),
    ('CONTGATE-128', '40', 'text'): (113, 113, 57, 56),
    ('CONTGATE-128', '48', 'injected'): (144, 144, 72, 72),
    ('CONTGATE-128', '48', 'text'): (144, 144, 72, 72),
}

# First-failure decomposition at 256K per arm:
# (hits, ceiling, missing_fact, wrong_fact, suppressed_exact, capacity).
CLAIMED_DECOMPOSITION_256K = {
    'FIFO-32': (34, 541, 35, 0, 0, 507),
    'FIFO-128': (541, 541, 35, 0, 0, 0),
    'SPANCONF-32': (541, 541, 35, 0, 0, 0),
    'TAU-SPANCONF-32': (541, 541, 35, 0, 0, 0),
    'SPANCONF-128': (541, 541, 35, 0, 0, 0),
    'CONTGATE-32': (537, 541, 20, 15, 4, 0),
    'CONTGATE-128': (537, 541, 20, 15, 4, 0),
}

# Grid totals per (arm, grid): (hit, lost, lost_write, changed,
# span_changed, seven_changed, removed).
CLAIMED_GRIDS = {
    ('FIFO-32', '2048'): (7581, 0, 0, 0, 0, 0, 0),
    ('FIFO-32', '4096'): (7573, 0, 0, 0, 0, 0, 0),
    ('FIFO-128', '2048'): (7581, 0, 0, 0, 0, 0, 0),
    ('FIFO-128', '4096'): (7573, 0, 0, 0, 0, 0, 0),
    ('SPANCONF-32', '2048'): (7581, 0, 0, 0, 0, 0, 0),
    ('SPANCONF-32', '4096'): (7573, 0, 0, 0, 0, 0, 0),
    ('TAU-SPANCONF-32', '2048'): (7581, 0, 0, 0, 0, 0, 8297),
    ('TAU-SPANCONF-32', '4096'): (7573, 0, 0, 0, 0, 0, 12626),
    ('SPANCONF-128', '2048'): (7581, 0, 0, 0, 0, 0, 0),
    ('SPANCONF-128', '4096'): (7573, 0, 0, 0, 0, 0, 0),
    ('CONTGATE-32', '2048'): (7562, 19, 19, 19, 19, 19, 8489),
    ('CONTGATE-32', '4096'): (7552, 21, 21, 21, 21, 21, 13603),
    ('CONTGATE-128', '2048'): (7562, 19, 19, 19, 19, 19, 8489),
    ('CONTGATE-128', '4096'): (7552, 21, 21, 21, 21, 21, 13603),
}

# 256K score support per (seed, name): (all_support, period_support).
CLAIMED_SUPPORT_256K = {
    ('24017', 'MINMARG'): (3, 3), ('24043', 'MINMARG'): (4, 3),
    ('24089', 'MINMARG'): (3, 3),
    ('24017', 'SPANCONF'): (9811, 9811), ('24043', 'SPANCONF'): (10859, 10754),
    ('24089', 'SPANCONF'): (10636, 10636),
    ('24017', 'CONTGATE'): (9825, 9825), ('24043', 'CONTGATE'): (10898, 10770),
    ('24089', 'CONTGATE'): (10661, 10644),
}
CLAIMED_HIGHER_256K = {'MINMARG': 576, 'SPANCONF': 20, 'CONTGATE': 10}

# Headline prefill cells (T, arm) -> (ms quantized 2, MiB quantized 3).
CLAIMED_PREFILL = {
    (16384, 'A-precast'): ('36.76', '209.096'),
    (16384, 'FIFO-32'): ('41.08', '64.952'),
    (131072, 'A-precast'): ('1397.04', '1583.721'),
    (262144, 'C-precast'): ('221.86', '64.766'),
    (262144, 'FIFO-32'): ('588.54', '64.952'),
    (262144, 'SPANCONF-32'): ('587.29', '64.952'),
    (262144, 'TAU-SPANCONF-32'): ('585.73', '64.952'),
    (262144, 'CONTGATE-32'): ('588.45', '64.958'),
}

LONG_FIELDS = ('total', 'hits', 'exact', 'off', 'queries', 'unlimited', 'rescued',
               'gained', 'lost', 'evictions', 'true_evicted', 'admitted_off',
               'admitted_exact')


class Failure(Exception):
    pass


def check(cond, msg):
    if not cond:
        raise Failure(msg)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n').encode()


def read_csv(name):
    with open(ROOT / name, newline='') as handle:
        return list(csv.DictReader(handle))


def load_json(name):
    return json.loads((ROOT / name).read_text())


def close(a, b, tol=REL_TOL):
    a, b = D(a), D(b)
    if b == 0:
        return abs(a) <= tol
    return abs(a - b) / abs(b) <= tol


def quantized(value, places):
    return str(D(value).quantize(D(1).scaleb(-places), rounding=ROUND_HALF_UP))


def pct(hits, total, places=2):
    return quantized(D(100) * D(hits) / D(total), places)


def by(rows, *keys):
    out = {}
    for row in rows:
        out[tuple(row[k] for k in keys)] = row
    return out


def strict_win(row, ref):
    """Strict simultaneous win: throughput up, tok/J up, peak down."""
    return (D(row['tok_s']) > D(ref['tok_s'])
            and D(row['tok_J']) > D(ref['tok_J'])
            and int(row['peak']) < int(ref['peak']))


# ---------------------------------------------------------------- serving

def check_serving_rows(serving):
    """Every per-seed derived column recomputes from the raw fields."""
    check(len(serving) == len(SEEDS) * len(BATCHES) * len(ARMS), 'serving row count')
    idx = by(serving, 'seed', 'arm', 'B')
    check(set(idx) == {(s, a, str(b)) for s in SEEDS for a in ARMS for b in BATCHES},
          'serving key set')
    for (s, arm, b), r in idx.items():
        ns, toks = D(r['ns']), D(r['tokens'])
        peak, jou = D(r['peak']), D(r['joules'])
        check(close(jou, D(r['twice_mW_ns']) / D(2) / D(10) ** 12), f'joules {s}/{arm}/{b}')
        check(close(D(r['us_step']), D(b) * ns / toks / 1000), f'us_step {s}/{arm}/{b}')
        check(close(D(r['tok_s']), toks / (ns / D(10) ** 9)), f'tok_s {s}/{arm}/{b}')
        check(close(D(r['MiB']), peak / D(2) ** 20), f'MiB {s}/{arm}/{b}')
        check(close(D(r['J_tok']), jou / toks), f'J_tok {s}/{arm}/{b}')
        check(close(D(r['tok_J']), toks / jou), f'tok_J {s}/{arm}/{b}')
        check(close(D(r['board_W']), jou / (ns / D(10) ** 9)), f'board_W {s}/{arm}/{b}')
        ref_c = idx[(s, 'C-precast', b)]
        ref_f = idx[(s, 'FIFO-32', b)]
        ref_a = idx[(s, 'A-precast', b)]
        check(close(D(r['delta_C_us']), D(r['us_step']) - D(ref_c['us_step'])),
              f'delta_C_us {s}/{arm}/{b}')
        check(close(D(r['delta_FIFO_us']), D(r['us_step']) - D(ref_f['us_step'])),
              f'delta_FIFO_us {s}/{arm}/{b}')
        check(close(D(r['speedup_A']), D(r['tok_s']) / D(ref_a['tok_s'])),
              f'speedup_A {s}/{arm}/{b}')
        check(close(D(r['efficiency_A']), D(r['tok_J']) / D(ref_a['tok_J'])),
              f'efficiency_A {s}/{arm}/{b}')
        check(int(r['win']) == (1 if strict_win(r, ref_a) else 0),
              f'win flag {s}/{arm}/{b}')
    return idx


def check_pooled(serving_idx, pooled):
    """Recompute every pooled rate from the per-seed rows and verify wins."""
    check(len(pooled) == len(BATCHES) * len(ARMS), 'pooled row count')
    pool = by(pooled, 'arm', 'B')
    check(set(pool) == {(a, str(b)) for a in ARMS for b in BATCHES}, 'pooled key set')
    for (arm, b), p in pool.items():
        rows = [serving_idx[(s, arm, b)] for s in SEEDS]
        check(sum(int(r['tokens']) for r in rows) == int(p['tokens']), f'pooled tokens {arm}/{b}')
        check(sum(int(r['ns']) for r in rows) == int(p['ns']), f'pooled ns {arm}/{b}')
        check(sum(int(r['twice_mW_ns']) for r in rows) == int(p['twice_mW_ns']),
              f'pooled twice_mW_ns {arm}/{b}')
        check(sum(int(r['samples']) for r in rows) == int(p['samples']), f'pooled samples {arm}/{b}')
        check(max(int(r['peak']) for r in rows) == int(p['peak']), f'pooled peak {arm}/{b}')
        check(statistics.median(int(r['ops']) for r in rows) == int(p['ops']),
              f'pooled ops {arm}/{b}')
        tokens, ns = D(p['tokens']), D(p['ns'])
        joules = sum(D(r['joules']) for r in rows)
        check(close(D(p['joules']), joules), f'pooled joules {arm}/{b}')
        check(close(D(p['us_step']), D(b) * ns / tokens / 1000), f'pooled us_step {arm}/{b}')
        check(close(D(p['tok_s']), tokens / (ns / D(10) ** 9)), f'pooled tok_s {arm}/{b}')
        check(close(D(p['MiB']), D(p['peak']) / D(2) ** 20), f'pooled MiB {arm}/{b}')
        check(close(D(p['J_tok']), joules / tokens), f'pooled J_tok {arm}/{b}')
        check(close(D(p['tok_J']), tokens / joules), f'pooled tok_J {arm}/{b}')
        check(close(D(p['board_W']), joules / (ns / D(10) ** 9)), f'pooled board_W {arm}/{b}')
        pc, pf, pa = pool[('C-precast', b)], pool[('FIFO-32', b)], pool[('A-precast', b)]
        check(close(D(p['delta_C_us']), D(p['us_step']) - D(pc['us_step'])),
              f'pooled delta_C_us {arm}/{b}')
        check(close(D(p['delta_FIFO_us']), D(p['us_step']) - D(pf['us_step'])),
              f'pooled delta_FIFO_us {arm}/{b}')
        check(close(D(p['speedup_A']), D(p['tok_s']) / D(pa['tok_s'])),
              f'pooled speedup_A {arm}/{b}')
        check(close(D(p['efficiency_A']), D(p['tok_J']) / D(pa['tok_J'])),
              f'pooled efficiency_A {arm}/{b}')
        wins = sum(1 for r in rows
                   if strict_win(r, serving_idx[(r['seed'], 'A-precast', b)]))
        check(int(p['wins']) == wins, f'pooled wins {arm}/{b}')
        check(int(p['win']) == (1 if strict_win(p, pa) else 0), f'pooled win flag {arm}/{b}')
    # Strict simultaneous wins against A-precast for all seven readers.
    seed_wins = pooled_wins = 0
    for arm in READERS:
        for b in BATCHES:
            bs = str(b)
            for s in SEEDS:
                seed_wins += strict_win(serving_idx[(s, arm, bs)],
                                        serving_idx[(s, 'A-precast', bs)])
            pooled_wins += strict_win(pool[(arm, bs)], pool[('A-precast', bs)])
    check(seed_wins == len(READERS) * len(SEEDS) * len(BATCHES), '15/15 seed-batch wins per reader')
    check(pooled_wins == len(READERS) * len(BATCHES), '5/5 pooled wins per reader')
    # Headline rates at B=128.
    a128 = pool[('A-precast', '128')]
    s32 = pool[('SPANCONF-32', '128')]
    t32 = pool[('TAU-SPANCONF-32', '128')]
    check(quantized(a128['tok_s'], 1) == '5979.1', 'A-precast B=128 tok/s')
    check(quantized(a128['tok_J'], 2) == '74.85', 'A-precast B=128 tok/J')
    check(quantized(a128['MiB'], 3) == '4136.161', 'A-precast B=128 MiB')
    check(quantized(s32['tok_s'], 1) == '348968.7', 'SPANCONF-32 B=128 tok/s')
    check(quantized(s32['tok_J'], 2) == '5944.57', 'SPANCONF-32 B=128 tok/J')
    check(quantized(s32['MiB'], 3) == '43.744', 'SPANCONF-32 B=128 MiB')
    check(quantized(t32['tok_s'], 1) == '350395.2', 'TAU-SPANCONF-32 B=128 tok/s')
    check(quantized(t32['tok_J'], 2) == '5941.73', 'TAU-SPANCONF-32 B=128 tok/J')
    check(quantized(t32['MiB'], 3) == '43.744', 'TAU-SPANCONF-32 B=128 MiB')
    check(quantized(D(s32['tok_s']) / D(a128['tok_s']), 2) == '58.36', 'SPANCONF-32 tok/s ratio')
    check(quantized(D(t32['tok_s']) / D(a128['tok_s']), 2) == '58.60', 'TAU tok/s ratio')
    check(quantized(D(s32['tok_J']) / D(a128['tok_J']), 2) == '79.42', 'SPANCONF-32 tok/J ratio')
    check(quantized(D(t32['tok_J']) / D(a128['tok_J']), 2) == '79.38', 'TAU tok/J ratio')
    return {'seed_batch_strict_wins': seed_wins, 'pooled_strict_wins': pooled_wins,
            'b128_spanconf32_tok_s': quantized(s32['tok_s'], 1),
            'b128_spanconf32_tok_j': quantized(s32['tok_J'], 2),
            'b128_tau_tok_s': quantized(t32['tok_s'], 1),
            'b128_tau_tok_j': quantized(t32['tok_J'], 2),
            'b128_spanconf32_tok_s_ratio': quantized(D(s32['tok_s']) / D(a128['tok_s']), 2),
            'b128_tau_tok_s_ratio': quantized(D(t32['tok_s']) / D(a128['tok_s']), 2),
            'b128_mib': quantized(s32['MiB'], 3)}


# ------------------------------------------------------------- long context

def check_long(long_rows, long_seeds):
    """16K..256K exact hit rates, write accounting and attribution."""
    check(len(long_rows) == 435, 'long row count')
    idx = by(long_rows, 'T', 'task', 'arm')
    all_rows = {k: v for k, v in idx.items() if k[1] == 'all'}
    # Claimed hit rates at every length for every arm.
    for arm, claimed in CLAIMED_HITS.items():
        for t, hits, total in zip(LENGTHS, claimed, CLAIMED_TOTALS):
            r = all_rows[(str(t), 'all', arm)]
            check(int(r['hits']) == hits and int(r['total']) == total, f'{arm} {t} hits')
            check(close(D(r['accuracy']), D(hits) / D(total)), f'{arm} {t} accuracy')
    # Headline rates for the span-confidence arm and the unlimited ceiling.
    for arm in ('SPANCONF-32', 'Unlimited NL5'):
        for t, hits, total, rate in zip(LENGTHS, CLAIMED_HITS[arm], CLAIMED_TOTALS, CLAIMED_PCT):
            check(pct(hits, total) == rate, f'{arm} {t} rate')
    check(sum(CLAIMED_TOTALS) == 5184, '5,184 long prompts')
    # SPANCONF-32 matches unlimited NL5 replay on every prompt at every
    # length: identical hit counts and zero gained or lost answers.
    for t in LENGTHS:
        s = all_rows[(str(t), 'all', 'SPANCONF-32')]
        u = all_rows[(str(t), 'all', 'Unlimited NL5')]
        check(int(s['hits']) == int(u['hits']), f'SPANCONF-32 {t} parity hits')
        check(int(s['lost']) == 0 and int(s['gained']) == 0, f'SPANCONF-32 {t} parity diffs')
        check(int(s['unlimited']) == int(u['hits']), f'SPANCONF-32 {t} unlimited column')
    # TAU-SPANCONF-32 loses exactly one answer at 64K and none elsewhere.
    for t, lost in zip(LENGTHS, (0, 0, 1, 0, 0)):
        check(int(all_rows[(str(t), 'all', 'TAU-SPANCONF-32')]['lost']) == lost,
              f'TAU {t} lost')
    # Write accounting claims.
    for (t, arm), fields in CLAIMED_ACCOUNTING.items():
        r = all_rows[(str(t), 'all', arm)]
        for f, v in fields.items():
            check(int(r[f]) == v, f'write accounting {arm} {t} {f}')
    # Strict multi-hop subset.
    for arm, claimed in CLAIMED_MULTI.items():
        for t, hits, total in zip(LENGTHS, claimed, CLAIMED_MULTI_TOTALS):
            r = idx[(str(t), 'multi', arm)]
            check(int(r['hits']) == hits and int(r['total']) == total, f'multi {arm} {t}')
    # 256K per-suite table.
    for task, arms in CLAIMED_SUITES_256K.items():
        for arm, hits in arms.items():
            r = idx[('262144', task, arm)]
            check(int(r['hits']) == hits and int(r['total']) == 96, f'256K suite {task}/{arm}')
    # Matched 16-pair subset and the shared-sentence sensitivity rows.
    check(int(idx[('131072', 'paired16', 'SPANCONF-32')]['hits']) == 549, '128K paired16')
    check(int(idx[('131072', 'paired16', 'SPANCONF-32')]['total']) == 576, '128K paired16 total')
    check(int(idx[('262144', 'without_shared', 'SPANCONF-32')]['hits']) == 275, '256K without_shared SPANCONF')
    check(int(idx[('262144', 'without_shared', 'SPANCONF-32')]['total']) == 292, '256K without_shared total')
    check(int(idx[('262144', 'without_shared', 'CONTGATE-32')]['hits']) == 271, '256K without_shared CONTGATE')
    check(int(idx[('262144', 'with_shared', 'SPANCONF-32')]['hits']) == 266, '256K with_shared')
    check(int(idx[('262144', 'with_shared', 'SPANCONF-32')]['total']) == 284, '256K with_shared total')
    # Suite rows sum to the pooled row; per-seed rows sum to the suite rows.
    for t in LENGTHS:
        for arm in CLAIMED_HITS:
            total = all_rows[(str(t), 'all', arm)]
            for f in LONG_FIELDS:
                check(sum(int(idx[(str(t), task, arm)][f]) for task in TASKS) == int(total[f]),
                      f'suite sum {arm} {t} {f}')
    check(len(long_seeds) == 810, 'long seed row count')
    seed_idx = by(long_seeds, 'seed', 'T', 'task', 'arm')
    check(len(seed_idx) == 810, 'long seed keys')
    check(set(seed_idx) == {(s, str(t), task, arm) for s in SEEDS for t in LENGTHS
                            for task in TASKS for arm in CLAIMED_HITS}, 'long seed key set')
    agg = defaultdict(lambda: defaultdict(int))
    for (s, t, task, arm), r in seed_idx.items():
        for f in LONG_FIELDS:
            agg[(t, task, arm)][f] += int(r[f])
    for k, fields in agg.items():
        r = idx[k]
        for f in LONG_FIELDS:
            check(int(r[f]) == fields[f], f'seed sum {k} {f}')
    # 256K per-seed paired outcomes for SPANCONF-32 (both/one/neither).
    # Each cell holds 16 pairs (32 prompts); the report's per-seed span
    # pairs both correct are 89/96, 88/96 and 89/96.
    per_seed_both = defaultdict(int)
    both = one = neither = 0
    for (s, t, task, arm), r in seed_idx.items():
        if t == '262144' and arm == 'SPANCONF-32':
            per_seed_both[s] += int(r['both'])
            both += int(r['both'])
            one += int(r['one'])
            neither += int(r['neither'])
            check(int(r['pairs']) == 16 and int(r['total']) == 32, '256K seed pairs')
    check(both + one + neither == 288, '256K paired outcomes total')
    check([per_seed_both[s] for s in SEEDS] == [89, 88, 89], '256K span pairs both correct')
    return {'hits_256k_spanconf32': 541, 'hits_256k_fifo32': 34,
            'hits_128k_spanconf32': 1101, 'hits_64k_spanconf32': 1099,
            'prompts_total': 5184, 'tau_lost_64k': 1,
            'evictions_256k_spanconf32': 19318, 'true_evicted_256k_spanconf32': 0,
            'prose_writes_256k': 53152, 'without_shared_256k': '275/292'}


# ------------------------------------------------- suppression, occupancy

def check_suppression(suppression, long_rows):
    """Prose write suppression factors against the long-table accounting."""
    check(len(suppression) == 35, 'suppression row count')
    idx = by(suppression, 'T', 'arm')
    long_idx = by(long_rows, 'T', 'task', 'arm')
    for (t, arm), r in idx.items():
        check(int(r['n']) == int(long_idx[(t, 'all', arm)]['total']), f'suppression n {t}/{arm}')
        check(int(r['baseline']) == int(long_idx[(t, 'all', 'FIFO-32')]['off']),
              f'suppression baseline {t}/{arm}')
        check(close(D(r['emitted_fold']), D(r['baseline']) / D(r['emitted'])),
              f'suppression emitted_fold {t}/{arm}')
        check(close(D(r['admitted_fold']), D(r['baseline']) / D(r['admitted'])),
              f'suppression admitted_fold {t}/{arm}')
        check(close(D(r['writes_per_prompt']), D(r['emitted']) / D(r['n'])),
              f'suppression writes_per_prompt {t}/{arm}')
        check(close(D(r['admitted_per_prompt']), D(r['admitted']) / D(r['n'])),
              f'suppression admitted_per_prompt {t}/{arm}')
        lr = long_idx[(t, 'all', arm)]
        check(int(r['emitted']) == int(lr['off']), f'suppression emitted {t}/{arm}')
        check(int(r['admitted']) == int(lr['admitted_off']), f'suppression admitted {t}/{arm}')
    for (t, arm), (baseline, emitted, admitted, fold) in CLAIMED_SUPPRESSION.items():
        r = idx[(str(t), arm)]
        check(int(r['baseline']) == baseline and int(r['emitted']) == emitted
              and int(r['admitted']) == admitted, f'suppression claims {arm} {t}')
        check(quantized(r['admitted_fold'], 2) == fold, f'suppression fold {arm} {t}')
    check(quantized(idx[('262144', 'FIFO-32')]['writes_per_prompt'], 2) == '92.28',
          '256K writes per prompt')
    check(quantized(idx[('131072', 'FIFO-32')]['writes_per_prompt'], 2) == '46.60',
          '128K writes per prompt')
    # The headline suppression: 53,152 native prose writes down to 98.
    tau = idx[('262144', 'TAU-SPANCONF-32')]
    check(int(tau['baseline']) == 53152 and int(tau['admitted']) == 98, '256K TAU 53152->98')
    check(D(53152) / D(98) > D(542), '256K TAU 542x suppression')
    return {'suppression_256k_tau': '53152->98', 'fold_256k_tau': quantized(tau['admitted_fold'], 2),
            'fold_256k_gate': quantized(idx[('262144', 'CONTGATE-32')]['admitted_fold'], 2)}


def check_occupancy(occupancy):
    """Distinct-key occupancy per length; the FIFO-128 cliff forecast."""
    check(len(occupancy) == 35, 'occupancy row count')
    idx = by(occupancy, 'T', 'arm')
    for t, (lo, hi, over32, over128, n) in CLAIMED_OCCUPANCY.items():
        for arm in ('FIFO-32', 'FIFO-128', 'SPANCONF-32', 'SPANCONF-128'):
            r = idx[(str(t), arm)]
            check(int(r['n']) == n, f'occupancy n {t}/{arm}')
            check(int(r['min']) == lo and int(r['max']) == hi, f'occupancy range {t}/{arm}')
            check(int(r['over32']) == over32 and int(r['over128']) == over128,
                  f'occupancy over {t}/{arm}')
            check(D(r['min']) <= D(r['mean']) <= D(r['max']), f'occupancy mean {t}/{arm}')
    # The registered FIFO-128 cliff forecast is falsified: at 256K every
    # stream exceeds 32 distinct keys but none reaches 128.
    r = idx[('262144', 'FIFO-128')]
    check(int(r['min']) == 67 and int(r['max']) == 113, '256K native key range 67..113')
    check(int(r['over32']) == 576 and int(r['over128']) == 0, '256K over32/over128')
    check(quantized(r['mean'], 2) == '90.95', '256K mean keys')
    return {'occupancy_256k_range': '67..113', 'over128_256k': 0, 'max_distinct': 113}


# ------------------------------------------------------- scores, histogram

def check_scores(scores):
    """Score separation, the discrete margin collapse and tail crossovers."""
    check(len(scores) == 60, 'scores row count')
    idx = by(scores, 'T', 'seed', 'name')
    check(set(idx) == {(str(t), s, n) for t in LENGTHS
                       for s in SEEDS + ('all',) for n in ('MINMARG', 'SPANCONF', 'CONTGATE')},
          'scores key set')
    for (t, seed, name), r in idx.items():
        e, p, twice = D(r['exact']), D(r['prose']), D(r['twice'])
        check(e > 0 and p > 0, f'scores classes {t}/{seed}/{name}')
        check(close(D(r['auc']), twice / (2 * e * p), STAT_TOL), f'auc {t}/{seed}/{name}')
        check(D(0) <= D(r['auc']) <= D(1) and D(0) <= D(r['ap']) <= D(1),
              f'auc/ap range {t}/{seed}/{name}')
        # Global tail overlap flag; within-prompt crossovers are counted
        # separately in higher/equal among prompts holding both classes.
        check(int(r['cross']) == (1 if D(r['max_prose']) > D(r['min_fact']) else 0),
              f'cross flag {t}/{seed}/{name}')
        both, higher, equal = int(r['both']), int(r['higher']), int(r['equal'])
        check(higher + equal <= both <= int(r['prompts']), f'both/higher {t}/{seed}/{name}')
        if name == 'MINMARG':
            check(higher + equal == both, f'minmarg full crossover {t}/{seed}')
        expected_prompts = 576 if t == '262144' else 1152
        if seed != 'all':
            expected_prompts //= 3
        check(int(r['prompts']) == expected_prompts, f'prompts {t}/{seed}/{name}')
        if seed != 'all':
            if name in ('SPANCONF', 'CONTGATE'):
                check(int(r['support']) >= 100, f'G1 distinct scores {t}/{seed}/{name}')
            else:
                check(int(r['support']) <= 4, f'discrete margin collapse {t}/{seed}/{name}')
    # 256K support counts and within-prompt tail crossovers.
    for (seed, name), (allsup, persup) in CLAIMED_SUPPORT_256K.items():
        r = idx[('262144', seed, name)]
        check(int(r['all_support']) == allsup and int(r['period_support']) == persup,
              f'256K support {seed}/{name}')
    for name, higher in CLAIMED_HIGHER_256K.items():
        total = sum(int(idx[('262144', s, name)]['higher']) for s in SEEDS)
        check(total == higher, f'256K higher sum {name}')
        check(int(idx[('262144', 'all', name)]['higher']) == higher, f'256K all higher {name}')
    # Pooled 'all' rows aggregate the three seeds for the countable
    # fields; support and concordance counts are recomputed on the pool.
    for t in LENGTHS:
        for name in ('MINMARG', 'SPANCONF', 'CONTGATE'):
            a = idx[(str(t), 'all', name)]
            for f in ('exact', 'prose', 'both', 'higher', 'equal', 'prompts'):
                check(sum(int(idx[(str(t), s, name)][f]) for s in SEEDS) == int(a[f]),
                      f'scores pooled {t}/{name} {f}')
    return {'g1_min_distinct_scores': 100, 'minmarg_max_distinct': 4,
            'crossover_256k_spanconf': '20/576', 'crossover_256k_gate': '10/576',
            'crossover_256k_minmarg': '576/576'}


def check_histogram(histogram):
    """Pooled histogram rows equal the sum over the three seeds."""
    check(len(histogram) == 3496, 'histogram row count')
    agg = defaultdict(Counter)
    for r in histogram:
        if r['seed'] != 'all':
            agg[(r['T'], r['name'], r['kind'])][r['left']] += int(r['count'])
    seen = 0
    for r in histogram:
        if r['seed'] == 'all':
            check(agg[(r['T'], r['name'], r['kind'])][r['left']] == int(r['count']),
                  f"histogram pooled row {r['T']}/{r['name']}/{r['kind']}")
            seen += 1
    check(seen > 0, 'histogram pooled rows present')
    return {'histogram_rows': len(histogram), 'pooled_rows': seen}


# ------------------------------------------- validation, lock, PR summary

def check_validation(validation, lock):
    """The validation table, the S5 selection and the locked thresholds."""
    check(len(validation) == 18, 'validation row count')
    idx = by(validation, 'seed', 'name')
    check(set(idx) == {(s, n) for s in SEEDS
                       for n in ('S1', 'S2', 'S3', 'S4', 'S5', 'CONTGATE')},
          'validation key set')
    for (seed, name), r in idx.items():
        check(int(r['kept']) == int(r['exact']), f'validation 100% recall {seed}/{name}')
        check(close(D(r['auc']), D(r['twice']) / (2 * D(r['exact']) * D(r['prose'])), STAT_TOL),
              f'validation auc {seed}/{name}')
        # Inclusive threshold: lowest exact score minus the FP32 cushion.
        check(abs((D(r['min_fact']) - D(r['tau'])) - D('0.0001')) < D('1e-6'),
              f'validation tau cushion {seed}/{name}')
        entry = [v for v in lock['validation']
                 if str(v['seed']) == seed and v['name'] == name]
        check(len(entry) == 1, f'lock validation entry {seed}/{name}')
        v = entry[0]
        for f in ('exact', 'prose', 'support', 'twice', 'kept', 'admitted', 'cross'):
            check(int(v[f]) == int(r[f]), f'lock validation {f} {seed}/{name}')
        for f in ('auc', 'ap', 'min_fact', 'max_prose', 'tau'):
            check(close(D(str(v[f])), D(r[f]), STAT_TOL), f'lock validation {f} {seed}/{name}')
    # Locked settings: mode 5 (S5) with per-seed tau and gate tau.
    for seed in SEEDS:
        st = lock['settings'][seed]
        check(int(st['mode']) == 5, f'lock mode {seed}')
        check(close(D(str(st['tau'])), D(idx[(seed, 'S5')]['tau']), STAT_TOL), f'lock tau {seed}')
        check(close(D(str(st['gate_tau'])), D(idx[(seed, 'CONTGATE')]['tau']), STAT_TOL),
              f'lock gate_tau {seed}')
    # Selection rule: S5 minimizes admitted validation prose at full recall.
    for seed in SEEDS:
        admitted = {n: int(idx[(seed, n)]['admitted']) for n in ('S1', 'S2', 'S3', 'S4', 'S5')}
        check(admitted['S5'] == min(admitted.values()), f'S5 selection {seed}')
        check(admitted['S5'] <= 4, f'S5 admitted prose {seed}')
    # Geometry dependence: geometry-free S1 admits far more prose than S5
    # at the same 100% validation recall.
    for seed in SEEDS:
        check(int(idx[(seed, 'S1')]['admitted']) > 100 * int(idx[(seed, 'S5')]['admitted']),
              f'S1 geometry-free prose {seed}')
    check(sum(int(idx[(s, 'S5')]['admitted']) for s in SEEDS) == 8, 'S5 total admitted prose')
    check(sum(int(idx[(s, 'S5')]['kept']) for s in SEEDS) == 17987, 'S5 total kept exact')
    return {'selected': 'S5', 's5_admitted_prose': 8, 's5_kept_exact': 17987,
            's1_admitted_prose': sum(int(idx[(s, 'S1')]['admitted']) for s in SEEDS)}


def check_pr_summary(pr_summary, validation, lock):
    """Compact precision-recall operating points against the validation table."""
    check(len(pr_summary) == 18, 'pr summary row count')
    vidx = by(validation, 'seed', 'name')
    seen = set()
    for r in pr_summary:
        key = (r['seed'], r['name'])
        seen.add(key)
        v = vidx[key]
        check(int(r['points']) == int(v['support']), f'pr points {key}')
        check(int(r['exact_total']) == int(v['exact']), f'pr exact_total {key}')
        check(int(r['prose_total']) == int(v['prose']), f'pr prose_total {key}')
        check(close(D(r['val_auc']), D(v['auc']), STAT_TOL), f'pr val_auc {key}')
        check(close(D(r['val_ap']), D(v['ap']), STAT_TOL), f'pr val_ap {key}')
        check(close(D(r['tau']), D(v['tau']), STAT_TOL), f'pr tau {key}')
        check(int(r['tp_at_tau']) == int(v['kept']), f'pr tp_at_tau {key}')
        check(int(r['fp_at_tau']) == int(v['admitted']), f'pr fp_at_tau {key}')
        tp, fp = D(r['tp_at_tau']), D(r['fp_at_tau'])
        check(close(D(r['precision_at_tau']), tp / (tp + fp), STAT_TOL), f'pr precision {key}')
        check(close(D(r['recall_at_tau']), tp / D(r['exact_total']), STAT_TOL), f'pr recall {key}')
        p, rec = D(r['f1_precision']), D(r['f1_recall'])
        check(close(D(r['f1_max']), 2 * p * rec / (p + rec), STAT_TOL), f'pr f1 {key}')
        check(D(0) <= D(r['f1_max']) <= D(1), f'pr f1 range {key}')
        check(abs(D(r['pr_auc_step']) - D(v['ap'])) <= D('0.005'), f'pr auc step {key}')
        check(D(r['min_score']) <= D(r['max_score']), f'pr score range {key}')
    check(seen == set(vidx), 'pr summary key set')
    # The selected S5 and gate thresholds are preserved as operating points.
    for seed in SEEDS:
        s5 = [r for r in pr_summary if r['seed'] == seed and r['name'] == 'S5'][0]
        check(close(D(s5['tau']), D(str(lock['settings'][seed]['tau'])), STAT_TOL),
              f'pr S5 locked tau {seed}')
        gate = [r for r in pr_summary if r['seed'] == seed and r['name'] == 'CONTGATE'][0]
        check(close(D(gate['tau']), D(str(lock['settings'][seed]['gate_tau'])), STAT_TOL),
              f'pr gate locked tau {seed}')
    return {'pr_rows': 18, 's5_operating_points': 3, 'gate_operating_points': 3}


def check_validation_gate(vg):
    """The independent scalar gate audit recomputed every held-out margin."""
    check(len(vg) == 3, 'validation gate row count')
    check(sum(int(r['rows']) for r in vg) == 32782, 'validation gate rows total')
    for r in vg:
        check(int(r['decision_diffs']) == 0, f"validation gate diffs {r['seed']}")
        check(D(r['max_abs']) <= D('5.7220459e-06'), f"validation gate max_abs {r['seed']}")
    check(max(D(r['max_abs']) for r in vg) == D('5.7220458984375e-06'), 'validation gate max')
    return {'gate_audit_rows': 32782, 'gate_max_abs': '5.7220458984375e-06'}


def check_fit_freeze(fit, freeze):
    """Fit curves selected epoch 25; frozen tensors are byte-identical."""
    check(len(fit) == 39, 'fit row count')
    for seed in SEEDS:
        rows = [r for r in fit if r['seed'] == seed]
        check(len(rows) == 13, f'fit epochs {seed}')
        chosen = [r for r in rows if r['chosen'] == '1']
        check(len(chosen) == 1 and int(chosen[0]['epoch']) == 25, f'fit chosen epoch {seed}')
    check(len(freeze) == 24, 'freeze row count')
    for r in freeze:
        check(r['before'] == r['after'] and HEX64.match(r['before']),
              f"freeze {r['seed']}/{r['component']}")
    return {'fit_chosen_epoch': 25, 'frozen_components': 24}


def check_splits(splits, disjoint):
    """Train/validation/test disjointness and the shared-sentence caveat."""
    check(len(splits) == 6, 'splits row count')
    train_occ = valid_occ = train_cand = 0
    for r in splits:
        check(int(r['name_overlap']) == 0 and int(r['template_overlap']) == 0,
              f"splits overlap {r['seed']}/{r['split']}")
        if r['split'] == 'train':
            check(int(r['prompts']) == 4096, f"splits train prompts {r['seed']}")
            check(int(r['test_pool_shared']) == 4, f"splits train shared {r['seed']}")
            train_occ += int(r['shared_occurrences'])
            train_cand += int(r['shared_candidates'])
        else:
            check(int(r['prompts']) == 1536, f"splits validation prompts {r['seed']}")
            check(int(r['test_pool_shared']) == 1, f"splits validation shared {r['seed']}")
            valid_occ += int(r['shared_occurrences'])
    # Four normalized sentences shared between train and test, one between
    # validation and test; 12 training occurrences, zero validation ones.
    check(train_occ == 12 and valid_occ == 0, 'splits shared occurrences')
    check(train_cand == 2, 'splits shared candidates')
    check(len(disjoint) == 1, 'disjoint row count')
    d = disjoint[0]
    check(int(d['overlap']) == 0, 'disjoint overlap')
    check(int(d['dev']) == 16896 and int(d['test']) == 16704, 'disjoint set sizes')
    return {'shared_sentences_train_test': 4, 'shared_sentences_valid_test': 1,
            'shared_occurrences_train': 12, 'disjoint_overlap': 0}


# ---------------------------------------------------- adversarial probes

def check_distractors(distractors):
    """Near-fact prose: negation blindness and decoy admission."""
    check(len(distractors) == 63, 'distractors row count')
    agg = defaultdict(lambda: [0] * 8)
    fields = ('n', 'initial', 'false_write', 'admitted', 'exact_decoy',
              'overwritten', 'hit', 'decoy_answer')
    for r in distractors:
        a = agg[(r['arm'], r['kind'])]
        for i, f in enumerate(fields):
            a[i] += int(r[f])
    for key, claimed in CLAIMED_DISTRACTORS.items():
        check(tuple(agg[key]) == claimed, f'distractors {key}')
    for arm, total in CLAIMED_DECOY_TOTALS.items():
        check(sum(v[7] for k, v in agg.items() if k[0] == arm) == total,
              f'decoy total {arm}')
    # Negation was the largest failure for every arm.
    for arm in READERS:
        check(agg[(arm, 'negated')][7] >= agg[(arm, 'hypothetical')][7]
              and agg[(arm, 'negated')][7] >= agg[(arm, 'quoted')][7],
              f'negation largest failure {arm}')
    check(sum(v[0] for v in agg.values()) == 7 * 576, 'distractor prompt total')
    return {'negated_decoy_spanconf': '173/198', 'negated_decoy_gate': '171/198',
            'decoy_total_spanconf': 225, 'decoy_total_tau': 182, 'decoy_total_gate': 218}


def check_overwrite(overwrite):
    """Forced lower-score overwrite probes isolate the table update."""
    check(len(overwrite) == 21, 'overwrite row count')
    agg = defaultdict(lambda: [0] * 6)
    fields = ('total', 'both', 'lower', 'updated', 'query_hit', 'lower_hit')
    for r in overwrite:
        a = agg[r['arm']]
        for i, f in enumerate(fields):
            a[i] += int(r[f])
        check(int(r['lower']) == int(r['updated']) == int(r['lower_hit']),
              f"overwrite seed {r['seed']}/{r['arm']}")
    for arm, claimed in CLAIMED_OVERWRITE.items():
        check(tuple(agg[arm]) == claimed, f'overwrite {arm}')
    return {'overwrite_lower_spanconf': 68, 'overwrite_lower_fifo': 167,
            'overwrite_lower_gate': 126}


def check_overflow(overflow):
    """Genuine key overflow beyond the 32-slot budget."""
    check(len(overflow) == 84, 'overflow row count')
    agg = defaultdict(lambda: [0] * 4)
    for r in overflow:
        a = agg[(r['arm'], r['n'], r['mode'])]
        for i, f in enumerate(('extracted', 'retained', 'first_half', 'last_half')):
            a[i] += int(r[f])
        check(int(r['first_half']) + int(r['last_half']) == int(r['retained']),
              f"overflow halves {r['seed']}/{r['n']}/{r['arm']}/{r['mode']}")
        check(close(D(r['retained_fraction']), D(r['retained']) / D(r['n']), STAT_TOL),
              f"overflow fraction {r['seed']}/{r['n']}/{r['arm']}/{r['mode']}")
    for key, claimed in CLAIMED_OVERFLOW.items():
        check(tuple(agg[key]) == claimed, f'overflow {key}')
    return {'overflow_40_32slot': '96/120', 'overflow_48_32slot': '96/144',
            'overflow_40_128slot': '120/120', 'overflow_48_128slot': '144/144'}


def check_probes(probes):
    """Intervention probes: complete grid and slot geometry."""
    check(len(probes) == 96, 'probes row count')
    idx = by(probes, 'seed', 'kind', 'arm')
    check(set(idx) == {(s, k, a) for s in SEEDS
                       for k in ('lower', 'tie', 'reject', 'clean')
                       for a in READERS + ('keep',)}, 'probes key set')
    for (s, k, a), r in idx.items():
        size = 33 if (a.endswith('-128') and k != 'clean') else 32
        check(int(r['size']) == size, f'probes size {s}/{k}/{a}')
        check(int(r['overwrite_slot']) == 0, f'probes slot {s}/{k}/{a}')
    return {'probe_cells': 96}


def check_decomposition(decomp, long_rows):
    """First-failure attribution at 256K against the long-table ceiling."""
    check(len(decomp) == 35, 'decomposition row count')
    idx = by(decomp, 'T', 'arm')
    long_idx = by(long_rows, 'T', 'task', 'arm')
    for (t, arm), r in idx.items():
        check(int(r['n']) == int(long_idx[(t, 'all', arm)]['total']), f'decomp n {t}/{arm}')
        check(int(r['hits']) == int(long_idx[(t, 'all', arm)]['hits']), f'decomp hits {t}/{arm}')
        check(int(r['ceiling']) == int(long_idx[(t, 'all', 'Unlimited NL5')]['hits']),
              f'decomp ceiling {t}/{arm}')
    for arm, claimed in CLAIMED_DECOMPOSITION_256K.items():
        r = idx[('262144', arm)]
        got = (int(r['hits']), int(r['ceiling']), int(r['missing_fact']),
               int(r['wrong_fact']), int(r['suppressed_exact']), int(r['capacity']))
        check(got == claimed, f'decomposition 256K {arm}')
    # All 35 native unlimited misses at 256K are missing required writes.
    check(int(idx[('262144', 'FIFO-128')]['missing_fact']) == 35, '256K missing writes')
    check(int(idx[('262144', 'FIFO-128')]['wrong_fact']) == 0, '256K wrong facts')
    return {'unlimited_misses_256k': 35, 'gate_first_failure_256k': '20/15/4'}


# ------------------------------------------------------------------ archive

def check_archive(archive, g5, cuts, grids):
    """Archived 2K-4K and 4K-8K grids: zero regression for untrained arms."""
    check(len(archive) == 105, 'archive row count')
    aidx = by(archive, 'arm', 'T', 'task')
    check(set(aidx) == {(a, str(t), task) for a in READERS for t in (2048, 4096, 8192)
                        for task in ('one', 'two', 'three', 'overwrite', 'passive')},
          'archive key set')
    agg = defaultdict(lambda: defaultdict(int))
    for (arm, t, task), r in aidx.items():
        for f in ('G2', 'hit', 'total', 'lost', 'gained', 'changed', 'span_changed',
                  'removed', 'cuts', 'seven_changed', 'lost_write'):
            agg[(arm, t)][f] += int(r[f])
    check(len(g5) == 308, 'g5 row count')
    g5_passed = Counter((r['arm'], r['grid']) for r in g5 if r['passed'] == '1')
    check(len(g5_passed) == 14 and all(v == 22 for v in g5_passed.values()),
          'g5 controls per arm and grid')
    check(all(r['passed'] == '1' for r in g5), 'g5 all passed')
    check(len(cuts) == 2880, 'cuts row count')
    cut_counts = Counter((r['arm'], r['T']) for r in cuts)
    check(len(cut_counts) == 24 and set(cut_counts.values()) == {120}, 'cuts per arm and T')
    for r in cuts:
        check(r['exact'] == '1' and D(r['max_abs']) == 0
              and r['original'] == r['alternate'], f"cut exact {r['arm']}/{r['T']}/{r['index']}")
    check(len(grids) == 14, 'grids row count')
    gidx = by(grids, 'arm', 'grid')
    for (arm, grid), r in gidx.items():
        ts = GRID_T[grid]
        for f in ('G2', 'hit', 'total', 'lost', 'gained', 'changed', 'span_changed',
                  'removed', 'cuts', 'seven_changed', 'lost_write'):
            check(sum(agg[(arm, str(t))][f] for t in ts) == int(r[f]),
                  f'grids {arm}/{grid} {f}')
        check(g5_passed[(arm, grid)] == int(r['G5']), f'grids {arm}/{grid} G5')
        check(int(r['total']) == 7680, f'grids {arm}/{grid} total')
        check(int(r['G2']) == 10 and int(r['G5']) == 22 and int(r['cuts']) == 240,
              f'grids {arm}/{grid} gates')
        claimed = CLAIMED_GRIDS[(arm, grid)]
        got = (int(r['hit']), int(r['lost']), int(r['lost_write']), int(r['changed']),
               int(r['span_changed']), int(r['seven_changed']), int(r['removed']))
        check(got == claimed, f'grids claims {arm}/{grid}')
    # Zero archive regression for the five untrained arms on all 11,520
    # unique archived prompts (the 4K prompts overlap between grids).
    for arm in UNTRAINED:
        for (a, t, task), r in aidx.items():
            if a == arm:
                check(int(r['lost']) == 0 and int(r['changed']) == 0
                      and int(r['span_changed']) == 0 and int(r['seven_changed']) == 0,
                      f'archive regression {arm}/{t}/{task}')
    overlap = sum(int(r['total']) for (a, t, task), r in aidx.items()
                 if a == 'FIFO-32' and t == '4096')
    check(overlap == 3840, 'archive 4K overlap')
    check(2 * 7680 - overlap == 11520, 'archive unique prompts')
    # CONTGATE-32 fails G4: 19 + 21 cell losses, 30 distinct lost answers.
    lost_2k4k = int(gidx[('CONTGATE-32', '2048')]['lost'])
    lost_4k8k = int(gidx[('CONTGATE-32', '4096')]['lost'])
    shared_4k = sum(int(r['lost']) for (a, t, task), r in aidx.items()
                    if a == 'CONTGATE-32' and t == '4096')
    check(lost_2k4k == 19 and lost_4k8k == 21 and shared_4k == 10, 'CONTGATE grid losses')
    check(lost_2k4k + lost_4k8k - shared_4k == 30, 'CONTGATE distinct lost answers')
    check(all(int(r['lost_write']) == int(r['lost']) for (a, t, task), r in aidx.items()
              if a == 'CONTGATE-32'), 'CONTGATE losses are missing writes')
    return {'grids': '14/14 rows', 'hits_2k4k': 7581, 'hits_4k8k': 7573,
            'unique_archived_prompts': 11520, 'untrained_regressions': 0,
            'contgate_lost': '19+21', 'contgate_distinct_lost': 30}


def check_continuity(continuity):
    """The FIFO readers reproduced every earlier prompt through 128K."""
    check(len(continuity) == 24, 'continuity row count')
    for r in continuity:
        check(int(r['prompts']) == 384 and int(r['identical']) == 384,
              f"continuity {r['seed']}/{r['T']}/{r['arm']}")
        check(r['arm'] in ('FIFO-32', 'FIFO-128') and int(r['T']) <= 131072,
              f"continuity scope {r['seed']}/{r['T']}/{r['arm']}")
    return {'continuity_cells': 24, 'identical_prompts_per_cell': 384}


# ------------------------------------------------------------- parity, energy

def check_parity(parity, online, cpu_reference, decisions):
    """Zero discrete differences on serving bytes and long replay positions."""
    check(len(parity) == 105, 'parity row count')
    pidx = by(parity, 'seed', 'arm', 'B')
    check(set(pidx) == {(s, a, str(b)) for s in SEEDS for a in READERS for b in BATCHES},
          'parity key set')
    per_arm = defaultdict(lambda: [0, 0, 0, 0])
    for (s, arm, b), r in pidx.items():
        a = per_arm[arm]
        a[0] += int(r['bytes'])
        a[1] += int(r['greedy'])
        a[2] += int(r['copy'])
        a[3] += int(r['action'])
    for arm in READERS:
        check(per_arm[arm] == [67104, 0, 0, 0], f'parity {arm}')
    check(len(online) == 105, 'online row count')
    oidx = by(online, 'seed', 'T', 'arm')
    check(set(oidx) == {(s, str(t), a) for s in SEEDS for t in LENGTHS for a in READERS},
          'online key set')
    per_arm = defaultdict(lambda: [0, 0])
    for (s, t, arm), r in oidx.items():
        for f in ('copy_diffs', 'action_diffs', 'slot_diffs', 'table_diffs',
                  'detector_diffs', 'bulk_read_diffs', 'bulk_slot_diffs'):
            check(int(r[f]) == 0, f'online {f} {s}/{t}/{arm}')
        per_arm[arm][0] += int(r['positions'])
        per_arm[arm][1] += int(r['independent_detector_positions'])
    for arm in READERS:
        check(per_arm[arm] == [434110464, 9142272], f'online positions {arm}')
    check(len(cpu_reference) == 15, 'cpu reference row count')
    for r in cpu_reference:
        for f in ('operand_diffs', 'feature_diffs', 'score_vector_diffs',
                  'native_diffs', 'gate_diffs'):
            check(int(r[f]) == 0, f"cpu reference {f} {r['seed']}/{r['T']}")
    check(sum(int(r['candidates']) for r in cpu_reference) == 7212, 'cpu candidates')
    check(sum(int(r['writes']) for r in cpu_reference) == 4626, 'cpu writes')
    check(max(D(r['max_gate_abs']) for r in cpu_reference) == D('1.9073486328125e-06'),
          'cpu max gate abs')
    for arm in READERS:
        d = decisions['arms'][arm]
        check(d['serving_bytes'] == 67104 and d['serving_diffs'] == 0, f'decisions serving {arm}')
        check(d['positions'] == 434110464 and d['online_diffs'] == 0, f'decisions online {arm}')
        check(d['paired_wins'] == 15 and d['pooled_wins'] == 5, f'decisions wins {arm}')
        check(d['G6'] is True, f'decisions G6 {arm}')
        check(d['G4'] is (arm in UNTRAINED), f'decisions G4 {arm}')
        expected_g2 = arm in ('SPANCONF-32', 'TAU-SPANCONF-32', 'CONTGATE-32')
        check(d['G2_32'] is expected_g2, f'decisions G2_32 {arm}')
    return {'serving_bytes_per_reader': 67104, 'long_positions_per_reader': 434110464,
            'independent_detector_positions': 9142272, 'cpu_candidates': 7212,
            'cpu_writes': 4626, 'discrete_diffs': 0}


def check_workers(workers, worker_energy, serving, decisions):
    """Clean GPU teardown and NVML board energy over monitored intervals."""
    check(len(workers) == 9, 'worker row count')
    names = [r['worker'] for r in workers]
    check(len(set(names)) == 9, 'worker names unique')
    for r in workers:
        check(int(r['cleanup_bytes']) == 0, f"{r['worker']} live bytes at exit")
        check(int(r['post_mib']) <= 2, f"{r['worker']} post-exit MiB")
        check(int(r['pre_mib']) <= 2, f"{r['worker']} pre MiB")
        check(int(r['rc']) == 0, f"{r['worker']} exit code")
    check(len(worker_energy) == 9, 'worker energy row count')
    check(sorted(r['worker'] for r in worker_energy) == sorted(names), 'energy worker names')
    widx = {r['worker']: r for r in workers}
    total = D(0)
    for r in worker_energy:
        joules = D(r['joules'])
        check(close(joules, D(r['twice_mW_ns']) / D(2) / D(10) ** 12, STAT_TOL),
              f"energy joules {r['worker']}")
        check(close(D(r['avg_w']), joules / (D(r['ns']) / D(10) ** 9), STAT_TOL),
              f"energy avg_w {r['worker']}")
        check(int(r['board_peak']) == int(widx[r['worker']]['board_peak']),
              f"energy board peak {r['worker']}")
        total += joules
    check(close(total, D(str(decisions['worker_energy_J'])), STAT_TOL), 'decisions energy total')
    check(quantized(total, 6) == '84630.388590', 'board energy joules')
    check(quantized(total / 3600, 5) == '23.50844', 'board energy watt-hours')
    active = sum(D(r['joules']) for r in serving)
    check(close(active, D(str(decisions['active_energy_J'])), STAT_TOL), 'active energy total')
    check(quantized(active, 6) == '7019.861348', 'active energy joules')
    return {'workers': 9, 'board_joules': quantized(total, 6),
            'board_wh': quantized(total / 3600, 5),
            'active_joules': quantized(active, 6)}


# ------------------------------------------------------- prefill, device ops

def check_prefill(timing, prefill):
    """End-to-end prefill and seven-byte decode, pooled over seeds."""
    check(len(timing) == 132, 'timing row count')
    tidx = defaultdict(list)
    for r in timing:
        tidx[(r['arm'], r['T'])].append(r)
    check(len(tidx) == 44 and all(len(v) == 3 for v in tidx.values()), 'timing cells')
    check(('A-precast', '262144') not in tidx, 'A-precast skipped at 256K')
    check(len(prefill) == 44, 'prefill row count')
    pidx = by(prefill, 'arm', 'T')
    for (arm, t), r in pidx.items():
        rows = tidx[(arm, t)]
        ms = statistics.median(D(x['ms']) for x in rows)
        check(close(D(r['ms']), ms), f'prefill ms {arm}/{t}')
        check(close(D(r['tok_s']), (D(t) + 7) / (ms / 1000), STAT_TOL), f'prefill tok_s {arm}/{t}')
        check(close(D(r['MiB']), max(D(x['MiB']) for x in rows)), f'prefill MiB {arm}/{t}')
        for x in rows:
            check(close(D(x['ms']), D(x['median_ns']) / D(10) ** 6, STAT_TOL),
                  f'timing ms {arm}/{t}')
            check(close(D(x['MiB']), D(x['peak']) / D(2) ** 20, STAT_TOL),
                  f'timing MiB {arm}/{t}')
    for (t, arm), (ms, mib) in CLAIMED_PREFILL.items():
        r = pidx[(arm, str(t))]
        check(quantized(r['ms'], 2) == ms, f'prefill claim ms {arm}/{t}')
        check(quantized(r['MiB'], 3) == mib, f'prefill claim MiB {arm}/{t}')
    return {'prefill_cells': 44, 'a_128k_ms': quantized(pidx[('A-precast', '131072')]['ms'], 2),
            'spanconf32_256k_ms': quantized(pidx[('SPANCONF-32', '262144')]['ms'], 2)}


def check_device_ops(summary, serving_idx, pool, provenance):
    """Compact device-operation summary against the per-seed serving rows."""
    check(len(summary) == 46, 'device ops summary row count')
    total = 0
    for r in summary:
        if r['B'] == 'ALL':
            check(r['arm'] == 'ALL' and int(r['device_op_rows']) == DEVICE_OPS_RAW_ROWS,
                  'device ops raw total rows')
            check(total == DEVICE_OPS_RAW_ROWS, 'device ops group sum')
            check(D(r['ns_min']) <= D(r['ns_median']) <= D(r['ns_max']), 'device ops ns order')
            continue
        b, arm = r['B'], r['arm']
        ops = [int(serving_idx[(s, arm, b)]['ops']) for s in SEEDS]
        check(int(r['device_op_rows']) == sum(ops), f'device ops rows {arm}/{b}')
        check(int(pool[(arm, b)]['ops']) == statistics.median(ops),
              f'device ops pooled {arm}/{b}')
        check(D(r['ns_min']) <= D(r['ns_median']) <= D(r['ns_max']),
              f'device ops ns order {arm}/{b}')
        check(int(r['distinct_operations']) >= 1, f'device ops distinct {arm}/{b}')
        total += int(r['device_op_rows'])
    # The provenance record pins the omitted raw files exactly.
    omitted = {e['file']: e for e in provenance['omitted_raw_files']}
    check(set(omitted) == {'DEVICE_OPS.csv', 'PR.csv'}, 'provenance files')
    check(omitted['DEVICE_OPS.csv']['rows'] == DEVICE_OPS_RAW_ROWS, 'provenance ops rows')
    check(omitted['DEVICE_OPS.csv']['sha256'] == DEVICE_OPS_RAW_SHA256, 'provenance ops sha')
    check(omitted['PR.csv']['rows'] == PR_RAW_ROWS, 'provenance pr rows')
    check(omitted['PR.csv']['sha256'] == PR_RAW_SHA256, 'provenance pr sha')
    check(provenance['weights'] == 0, 'provenance weights')
    check(not (ROOT / 'DEVICE_OPS.csv').exists() and not (ROOT / 'PR.csv').exists(),
          'raw files omitted from the release')
    return {'device_op_rows': DEVICE_OPS_RAW_ROWS,
            'device_ops_raw_sha256': DEVICE_OPS_RAW_SHA256,
            'pr_raw_rows': PR_RAW_ROWS, 'pr_raw_sha256': PR_RAW_SHA256}


# ------------------------------------------------------------- lock, decisions

def check_lock(lock, prereg, test_open, decisions):
    """The preregistered validation lock selected before test opening."""
    check(prereg['registered_ns'] < lock['locked_ns'] < test_open['opened_ns'], 'chronology')
    check(test_open['lock'] == sha256_bytes((ROOT / 'LOCK.json').read_bytes()),
          'test-open lock receipt')
    note = prereg.get('sanitization', '')
    originals = re.findall(r'[0-9a-f]{64}', note)
    check(originals == [ORIGINAL_PREREG_SHA256], 'original preregistration receipt')
    check(lock['plan'] == ORIGINAL_PREREG_SHA256, 'lock plan receipt')
    check(len(lock['files']) == 9, 'lock file count')
    for name, digest in lock['files'].items():
        check(HEX64.match(digest), f'lock file hash {name}')
    check(len(lock['validation']) == 18, 'lock validation entries')
    check(sorted(lock['settings']) == sorted(SEEDS), 'lock settings seeds')
    check(decisions['G1'] is True and decisions['G7'] is True, 'decision gates G1/G7')
    check(decisions['continuity'] is True, 'decision continuity')
    check(decisions['max_distinct'] == 113, 'decision max distinct')
    check(decisions['reference_diffs'] == 0, 'decision reference diffs')
    check(D(str(decisions['elapsed_s'])) > 0, 'decision elapsed')
    check(prereg['study'] == 'SPANCONF_256K', 'preregistration study label')
    check(sorted(prereg['arms']) == sorted(ARMS), 'preregistration arms')
    check(sorted(str(b) for b in prereg['batches']) == sorted(str(b) for b in BATCHES),
          'preregistration batches')
    check(sorted(str(s) for s in prereg['seeds']) == sorted(SEEDS), 'preregistration seeds')
    return {'locked_mode': 5, 'chronology': 'registered < locked < opened',
            'original_prereg_sha256': ORIGINAL_PREREG_SHA256}


# ------------------------------------------------- manifest and hygiene

def scan_disk():
    files, hashes, total = [], {}, 0
    for path in sorted(ROOT.rglob('*')):
        check(not path.is_symlink(), 'unexpected symlink')
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if set(rel.split('/')) & {'__pycache__', '.cache'}:
            continue
        data = path.read_bytes()
        files.append(rel)
        hashes[rel] = sha256_bytes(data)
        total += len(data)
    return files, hashes, total


def parse_manifest(text):
    listed = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        check(len(parts) == 2 and HEX64.match(parts[0]), 'bad manifest line')
        check(parts[1] not in listed, 'duplicate manifest entry')
        listed[parts[1]] = parts[0]
    return listed


def check_manifest(manifest_text, file_hashes, files):
    listed = parse_manifest(manifest_text)
    check('SHA256SUMS' not in listed, 'manifest lists itself')
    for rel, digest in listed.items():
        check(rel in file_hashes, 'manifest entry missing: ' + rel)
        check(file_hashes[rel] == digest, 'hash mismatch: ' + rel)
    actual = set(files) - {'SHA256SUMS'}
    check(actual == set(listed), 'manifest coverage mismatch')


def check_seal(seal_text, actual_digest, name):
    parts = seal_text.split()
    check(len(parts) >= 1 and HEX64.match(parts[0]), f'bad {name} seal')
    check(parts[0] == actual_digest, f'{name} seal mismatch')


def check_hygiene(files, total_bytes):
    check(total_bytes < MAX_TOTAL_BYTES, 'study exceeds 2 MiB')
    for rel in files:
        lower = rel.lower()
        check(not lower.endswith(FORBIDDEN_SUFFIXES), 'forbidden suffix: ' + rel)
        parts = set(rel.split('/'))
        check(not (parts & FORBIDDEN_DIRS), 'forbidden directory: ' + rel)


def check_no_bare_asserts(sources):
    for rel, text in sources.items():
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            check(not isinstance(node, ast.Assert), f'bare assert in {rel}')


def check_stdlib_only(sources):
    allowed = set(sys.stdlib_module_names) | LOCAL_MODULES
    for rel in TOOLS + ('run_r4',):
        name = rel + '.py'
        check(name in sources, 'missing tool source ' + name)
        tree = ast.parse(sources[name], filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split('.')[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                check(node.level == 0, f'relative import in {name}')
                roots = [(node.module or '').split('.')[0]]
            else:
                continue
            for root in roots:
                check(root in allowed, f'non-stdlib import {root} in {name}')


def check_mutations_receipt(mut):
    families = mut['families']
    check(mut['attempted'] == mut['killed'] == sum(families.values()),
          'mutation receipt totals')
    check(mut['attempted'] >= 64, 'mutation family count')
    check(len(families) >= 64, 'mutation families')
    check(mut['survivors'] == [], 'mutation survivors')
    check(HEX64.match(mut['ledger_sha256']), 'mutation ledger hash')
    return {'attempted': mut['attempted'], 'killed': mut['killed']}


def check_r4(receipt, outputs):
    """The sealed 3x R4 parity record matches a fresh recomputation."""
    check(receipt.get('cuda_visible_devices') == '', 'R4 CUDA hidden')
    check(receipt.get('byte_identical_stdout') is True, 'R4 byte identity flag')
    tools = receipt.get('tools', {})
    check(set(tools) == {t + '.py' for t in TOOLS}, 'R4 tool set')
    for tool, data in outputs.items():
        entry = tools[tool + '.py']
        check(entry.get('identical') is True, f'R4 identical {tool}')
        runs = entry.get('runs', [])
        check(len(runs) == len(FLAGS), f'R4 run count {tool}')
        for run, flags in zip(runs, FLAGS):
            check(run['flags'] == list(flags), f'R4 flags {tool}')
            check(run['exit_code'] == 0 and run['stderr_bytes'] == 0, f'R4 clean {tool}')
            check(run['stdout_bytes'] == len(data), f'R4 stdout bytes {tool}')
            check(run['sha256'] == sha256_bytes(data), f'R4 stdout sha256 {tool}')


# ------------------------------------------------------------------- main

def collect_stats():
    stats = {}
    serving = read_csv('SERVING.csv')
    serving_idx = check_serving_rows(serving)
    pool = by(read_csv('POOLED.csv'), 'arm', 'B')
    stats['serving'] = check_pooled(serving_idx, read_csv('POOLED.csv'))
    long_rows = read_csv('LONG.csv')
    stats['long'] = check_long(long_rows, read_csv('LONG_SEEDS.csv'))
    stats['suppression'] = check_suppression(read_csv('SUPPRESSION.csv'), long_rows)
    stats['occupancy'] = check_occupancy(read_csv('OCCUPANCY.csv'))
    stats['scores'] = check_scores(read_csv('SCORES.csv'))
    stats['histogram'] = check_histogram(read_csv('HISTOGRAM.csv'))
    lock = load_json('LOCK.json')
    validation = read_csv('VALIDATION.csv')
    stats['validation'] = check_validation(validation, lock)
    stats['pr_summary'] = check_pr_summary(read_csv('PR_SUMMARY.csv'), validation, lock)
    stats['validation_gate'] = check_validation_gate(read_csv('VALIDATION_GATE.csv'))
    stats['fit_freeze'] = check_fit_freeze(read_csv('FIT.csv'), read_csv('FREEZE.csv'))
    stats['splits'] = check_splits(read_csv('SPLITS.csv'), read_csv('DISJOINT.csv'))
    stats['distractors'] = check_distractors(read_csv('DISTRACTORS.csv'))
    stats['overwrite'] = check_overwrite(read_csv('OVERWRITE.csv'))
    stats['overflow'] = check_overflow(read_csv('OVERFLOW.csv'))
    stats['probes'] = check_probes(read_csv('PROBES.csv'))
    stats['decomposition'] = check_decomposition(read_csv('DECOMPOSITION.csv'), long_rows)
    stats['archive'] = check_archive(read_csv('ARCHIVE.csv'), read_csv('G5.csv'),
                                     read_csv('CUTS.csv'), read_csv('GRIDS.csv'))
    stats['continuity'] = check_continuity(read_csv('CONTINUITY.csv'))
    decisions = load_json('DECISIONS.json')
    stats['parity'] = check_parity(read_csv('PARITY.csv'), read_csv('ONLINE.csv'),
                                   read_csv('CPU_REFERENCE.csv'), decisions)
    stats['workers'] = check_workers(read_csv('WORKERS.csv'), read_csv('WORKER_ENERGY.csv'),
                                     serving, decisions)
    stats['prefill'] = check_prefill(read_csv('TIMING.csv'), read_csv('PREFILL.csv'))
    provenance = load_json('RAW_OMISSIONS_PROVENANCE.json')
    stats['device_ops'] = check_device_ops(read_csv('DEVICE_OPS_SUMMARY.csv'),
                                           serving_idx, pool, provenance)
    stats['lock'] = check_lock(lock, load_json('PREREGISTRATION.json'),
                               load_json('TEST_OPEN.json'), decisions)
    return stats


def main():
    args = sys.argv[1:]
    check(args in ([], ['--core']), 'options')
    full = not args
    stats = collect_stats()
    output = encode(stats)
    if full:
        files, hashes, total = scan_disk()
        check_hygiene(files, total)
        check_manifest((ROOT / 'SHA256SUMS').read_text(), hashes, files)
        check_seal((ROOT / 'PREREGISTRATION.sha256').read_text(),
                   hashes['PREREGISTRATION.json'], 'preregistration')
        check_seal((ROOT / 'LOCK.sha256').read_text(), hashes['LOCK.json'], 'lock')
        sources = {rel: (ROOT / rel).read_text() for rel in files
                   if rel.endswith('.py')}
        check_no_bare_asserts(sources)
        check_stdlib_only(sources)
        check_mutations_receipt(load_json('MUTATIONS.json'))
        outputs = {'verify_study': output,
                   'mutate_study': (ROOT / 'MUTATIONS.json').read_bytes()}
        check_r4(load_json('R4.json'), outputs)
    sys.stdout.buffer.write(output)


if __name__ == '__main__':
    main()
