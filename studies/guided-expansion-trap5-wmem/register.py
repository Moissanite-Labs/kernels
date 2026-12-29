"""Create the local pre-run seal once, refusing overwrites."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import ast

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

seeds = [101, 202, 303]
corpus = 'corpus.txt'  # local training corpus, not redistributed
files = ['train_trap5_rtx3080.py', 'byte_a.py', 'group_b.py', 'memory_c.py',
         'run_guarded.sh', 'register.py', 'spec_b.json', 'spec_c.json']
for p in Path('.').glob('*.py'):
    if any(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(p.read_text()))):
        raise ValueError(p)

a = dict(corpus=corpus, seeds=seeds, seconds=24, arms=[0, 1, 2, 3],
         split='Train only [0,2000000) bytes. Validate 512 blocks at offsets 2100000+1000i for i=0..511. Each uses 72 bytes, 64 next-byte targets with eight preceding bytes each. Repeated phrases possible. No selection.',
         model='FP32. Vocab 256. 8 ordered embeddings of 32 dims concatenated, input linear 256->4C, recurrent 4C->4C, output 4C->256. No biases. Independent centered Gaussian std 0.5,1/16,0.55/sqrt(4C),1/sqrt(4C) respectively. torch seed. Full scratch includes identical cohort gates.',
         dynamics='K=3. S3 pole p=(0,0,0,1). x=s-p and v start zero. q=tanh(W_in e+W_o x), x_next=normalize(p+0.20 x+beta q)-p, v_next=x_next-x. Cohorts ending j=48,64,96 use beta=sigmoid(.6 C/j T+.4 C/j V2-.1), T,V2 sums of squared norms of x,v over first j divided by C. Logits read x.',
         training='CE (nats) + lambda mean channel ||v_K||²; lambda=.05, boosted to 1.2 for .08T from each birth only arms 2 and 3. Batches of 2048 uniform replacement training targets, CUDA seed+9090. AdamW beta=(.9,.99), eps=1e-8, wd=.01, bias correction and moments preserved on inherited entries; new counters zero. Peak .003 per step. No warmup except one no-update backward pass on first batch.',
         growth='0 scratch C=96. 1,2,3 C=48->64->96 first synchronized loop at u>=.30 and .55. Copy inherited entries, zero outgoing old-by-new and readout new, all other new incoming at full scale. Diagnostics and growth on clock. Probe first 512 training windows, task CE bpb shock, max absolute S3 norm error at K, task-only gradient L2 over all added entries including outgoing vs identical copy with new incoming rows scaled by .001.',
         schedule='u=elapsed/T; all use peak*(1+cos(pi*u))/2 except 1 freezes old postbirth and 3 postbirth gives old .35 peak, fresh peak*cos(pi*(u-b)/(2*(1-b))) from most recent completed birth b; previous fresh becomes old at next birth. In 2 and 3 additionally divide inherited rate by 1+.35K_g, K_g=I1(E)/I0(E), E=100 times sum of squares of last pre-birth gradient per matrix, newborn K_g=0.',
         metrics='bpb = mean CE/ln(2). fp = RMS channel norm of last displacement. 2K stability by absolute bpb drift K to 2K. OOD AUROC on 512 paired 64-target mean surprises, reverse final three context bytes, higher means OOD, ties half. Kick ratio = RMS perturbed/unperturbed distance after K further steps divided by initial distance after adding .1e1 to s_K and renormalizing with velocity fixed. Lower contracts more.')
b = json.loads(Path('spec_b.json').read_text())
c = json.loads(Path('spec_c.json').read_text())
runs = []
for i, seed in enumerate(seeds):
    for arm in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1])[i]:
        runs.append(dict(id=f'A-{seed}-{arm}', regime='A', seed=seed, arm=arm, seconds=24))
for i, seed in enumerate(seeds):
    for added in (2, 4):
        for j in range(3):
            arm = [0, 2, 3][(i+j+added//2)%3]
            runs.append(dict(id=f'B-{seed}-{added}-{arm}', regime='B', seed=seed, arm=arm,
                             added=added, seconds=6))
for i, seed in enumerate(seeds):
    for w, width in enumerate(c['widths']):
        for j in range(3):
            method = c['methods'][(i+j+w)%3]
            runs.append(dict(id=f'C-{seed}-{width}-{method}', regime='C', seed=seed,
                             method=method, width=width, seconds=3))

gates = {
    'gate_1': 'Every A birth: task shock <1e-5 bpb, max norm error <=1e-5, active gradient >10 times passive.',
    'gate_2': 'A: 3 strictly lower bpb than 2 on 3/3 paired seeds AND either strict target mean bpb3<=mean bpb0 OR fallback: positive mean gap bpb2-bpb0, (mean bpb2-mean bpb3)/gap>=.80 AND strictly smaller mean absolute 2K bpb drift AND strictly higher mean OOD AUROC than 0. Report strict inequality 3<0 too.',
    'gate_3': 'B: at L32 mean over seeds: growth +4 arm3>=.95 AND +4 arm2<.50 AND +2 arm3<.40. Also report all seed values.',
    'gate_4': 'C: one same candidate (linear OR df) at D1024 has mean over seeds recall>=.90 AND recall minus fixed mean>=.15 AND perfect needles every seed and every length. Report both separately. Also report across-width performance.',
    'gate_5': 'All 57 runs real positive NVML power with endpoint samples and >=2 samples/s, peak allocated, reserved and sampled board usage <5632 MiB, no OOMs, final torch allocation 0, clean guard exit and post nvidia-smi <50 MiB. All trials reach target duration with <=1% terminal overshoot. Total process <=900s. Both independent verifiers R4 identical and adversarial rejections pass.'
}
plan = dict(registered=datetime.now(timezone.utc).isoformat(), seeds=seeds, A=a, B=b, C=c,
            gates=gates, runs=runs, files={x:sha(x) for x in files},
            design='N0, local exploratory. One run per listed cell. All means unweighted over three seeds. Fail closed on absent evidence. No hyperparameter tuning, no outcome-driven reruns. No external theorem prover. Clock triggers are fixed proxies for saturation.',
            telemetry='One guarded RTX 3080 Laptop process, 0.70 allocation fraction, 477 s total scheduled, each run synchronized perf_counter window incl per-step batch sampling, training and live expansion, excluding setup, evaluation and cleanup. Poll pynvml board mW at 50 ms nominal plus endpoints. Trapezoids of power over actual times, no idle subtraction. Device sensor smoothing/lag, overhead, and window spill possible. Token units are regime-specific.')
if Path('results/raw').exists() or Path('PREREGISTRATION.sha256').exists():
    raise SystemExit('Seal or raw runs already present')
with open('PREREGISTRATION.json', 'x') as f:
    f.write(json.dumps(plan, indent=2, sort_keys=True)+'\n')
with open('PREREGISTRATION.sha256', 'x') as f:
    f.write(sha('PREREGISTRATION.json')+'  PREREGISTRATION.json\n')
print(plan['registered'], len(runs), sum(s['seconds'] for s in runs))
