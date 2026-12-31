"""Frozen width, depth, context, resource and gate constants."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent
ROPE = 'Control_RoPE_Transformer_CUDAGraph'
KALMAN = 'Kalman_CSp1_FP32_CUDAGraph'
ZORN = 'Kalman_CSp1_Zorn8D_CUDAGraph'
ARMS = (ROPE, KALMAN, ZORN)
WIDTHS = (256, 1024, 2048, 4096)
CONTEXT = (256, 1024, 2048)
CELLS = [(d, 4, l) for d in WIDTHS for l in CONTEXT] + [(2048, z, 2048) for z in (8, 12)]
STEPS = 8
WARM, WINDOW = 1., 1.1
BATCHES = {256:16, 1024:8, 2048:2, 4096:1}
GATES = [f'KG-{i}' for i in range(1, 7)]
GPU_RSS_KIB, CPU_RSS_KIB = 6*2**20, 2**21
BOARD_LIMIT, ALLOC_LIMIT = 4*2**30, 2560*2**20
GPU = 'NVIDIA GeForce RTX 3080 Laptop GPU'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(d, depth, length):
    return f'd{d}_layers{depth}_L{length}'


def manifest():
    files = [ROOT/f for f in ('PREREG_DOOR45.md', 'GRAPH_PROTOCOL.md', 'verify.sh', 'launch45.sh')]
    for pattern in ('*.py', '*.c', '*.json', 'data/*.parquet', 'quality_assets/**/*', 'graph_assets/**/*'):
        files.extend(p for p in ROOT.glob(pattern) if p.is_file())
    return ''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n'
                   for f in sorted(files)).encode()


def seal():
    raw = manifest()
    require(raw == (ROOT/'PREREG_SHA256SUMS').read_bytes(), 'preregistration mismatch')
    return hashlib.sha256(raw).hexdigest()

SMOKE_CELLS = [cell for cell in CELLS if cell[0] == 256]
MUTATIONS = ('seal', 'missing_arm', 'missing_width', 'cache_growth', 'wrong_logits',
             'word_hit', 'byte_drift', 'graph_label', 'pointer', 'matched_swap',
             'decoy', 'energy_sample', 'energy_window', 'rss', 'gate', 'exit_allocation',
             'trace_order', 'batch_count')
