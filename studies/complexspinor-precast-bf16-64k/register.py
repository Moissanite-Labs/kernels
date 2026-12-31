"""One-time registration from prior metadata only. No CUDA or evaluation data."""
import hashlib,json,time
from pathlib import Path
def pin(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
prior=Path('../prior-study/PREREGISTRATION.json')
p=json.loads(prior.read_bytes())
plan={k:p[k] for k in ('guard_sha256','banks','seeds','cores','distances','wiki_steps','tokens_per_step','batches','expected_corpus','short_sha256','parquet_sha256','phase')}
plan.update(study='complexspinor-precast-bf16-64k',registered_ns=time.time_ns(),parent=pin(prior),
    inputs={f.name:pin(f) for f in sorted(Path('inputs').iterdir())},router={'family':'contrast'},
    nl={'corpus_sha256':p['nl']['corpus_sha256']},
    safety='Isolated -I -B offline 10 GiB guard lock, pre/post <=5 MiB, NVML ~5ms, 73% allocator cap, 7200 MiB ceiling. OOM clear, record failure and no win. No unguarded CUDA.',
    arms=['A','Ap','C','Cp','unfused','fused','np','cal','cp2'],
    meaning='p means retained BF16 weights+bias for every core Linear, FP32 originals kept. np=NL5-precast, cal=cal2 same fused standard, cp2=cal2-precast. Unfused=original torch. Router remains FP32 for all. No inference labels/lexicon. Standard = FP32 storage and BF16 autocast, not FP32 arithmetic. Also disclose separate all-FP32-affine sensitivity.',
    arena=p['decode']+' Uniform policy all nine arms. Warm >=1.1 s. NVML trapezoid over active synchronized intervals, pool by totals, peak max, overhead vs Cp. CUPTI single cached terminal step all B and arms seed 24017 outside replay timing. Verify counters by device traces.',
    parity='Require zero mismatches per head over 22368 greedy/copy/action positions, 699 initial copies vs archive, 7680 probe positions, 315 overlapping rows, fused vs torch, standard vs p streams for A,C,NL5,cal2. Report actual deviations including any full FP32 differences, no filtering.',
    factorial=dict(weights=[15,35,70],title=[0,1],auxiliary_zero=[0,1],seeds=[24017,24043,24089],
        train='Fresh synthetic grammar 0 via training_rows(seed+380000), 4096 episodes each, balanced active/passive. Diversify names on odd rows via independent title-case 4..7 ASCII words sampled from train only. Same normalized 188-byte train prose gaps. Separate identical train negatives for both levels taken from complete ordinary clauses. No test split or evaluation prompt reads. lambda = weight/100, 0 controls excluded from selection.',
        optimize='Start archived NL5, FP32 router only 19689, frozen C BF16 autocast. AdamW fused .01 weight decay default betas, 768 steps, cosine .0004 to .00002 inclusive. Same PRNG seed+385000, draws and dropout. 24 active +48 reversed +24 queries +8 synthetic negatives plus 32 ordinary negatives. Token CE + event CE + .25 mean softplus negative signed entity gap masked to writes. Add lambda times ordinary CE (tag and event). No early stop.',
        validation='Entire pinned validation file nonoverlap 8192 windows incl tail, independent synthetic validation: grammar 0, novel generated names, validation prose, 32 pairs per seed/suite/T, passive and 2/3/4 at 4096 and 8192, 16 writes, four-hop reader, seeds +480000. No gradient. Score exact retrieved answer (missing=wrong).',
        selection='Pooled passive >=96% and pooled multi (2..4) >=97%. Minimum pooled validation writes per byte, ties higher passive then multi then smaller weight then OFF. If none, mark gate failed, lock minimum sum of positive fractional shortfalls then same tiebreak for diagnostic only. Commit unique recipe and all three seed hashes before test. Never retune. Matched zero controls and six factorial rows allowed only on validation and after lock on Wiki and passive for attribution.',
        test='Only original and locked full grids. Pinned raw test 64x8192 per seed as parent, phases, two overlapping archive grids with 4096 scored once, same controls and suffix cuts (8 per cell/seed, 360 unique) as the prior study. Seven greedy bytes exact target prefix. Count off-gold by position. Also report matched passive and Wiki for attribution.'),
    long=dict(lengths=[16384,32768,65536],pairs=32,tasks=['one','two','three','four','overwrite','passive'],
        seed_offset=580000,protocol='Three independent paired evaluation streams families using the prior study design at new seeds +580000, new synthetic vocabulary RNG 380024, 16 writes. Four-hop traversal enabled equally. Zero state resets. Ap dense flash with analytic RoPE extension checked for overlap. Cp, np, cp2 fixed 4096-byte carried scan chunks, fused sequential router every byte. Exact target prefix of seven greedy bytes. Evictions count new insertions at capacity; FIFO miss iff wrong and unlimited replay of same detections answers correctly. Also record stricter no-filler rescue.',
        timing='B=1 synchronized warm then 5 prefill + seven byte greedy times per seed first one-hop example. Median and peak allocated per seed. Throughput (T+7)/s. Time bounded serving path separately from full-sequence validation. Disclose any failure including OOM and exact attempted peak. Short timing at 2/4/8K for chart.',
        parity='All prompt positions fused copy/action vs unfused bulk parse+replay. Additionally independent torch Online per byte on first prompt per suite/seed/length with seven neutral drain bytes. No oracle boundaries. Log hashes and differences.'),
    gates=dict(G1='np strictly beats both A and Ap on pooled tok/s, tok/J and peak allocated over all five batches. Also report per-seed. OOM is nonwin.',
        G2=p['gates']['G2'],G3=p['gates']['G3'],G5=p['gates']['G5'],
        G4='Zero serving and long discrete parity diffs as defined, no unreported failures. Long stress accuracy descriptive. No promotion on missed floor.',
        audit='Stdlib CPU raw reconstruction. No bare assertions. All mutations rejected. Three byte-identical runs per audit, empty stderr, SHA256SUMS.'))
path=Path('PREREGISTRATION.json')
with path.open('x') as f: json.dump(plan,f,sort_keys=True,indent=2);f.write('\n')
Path('PREREGISTRATION.sha256').write_text(pin(path)+'  PREREGISTRATION.json\n')
