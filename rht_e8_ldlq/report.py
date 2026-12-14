"""Render all primary and supplementary rows, including the poor results."""
import sys
from statistics import median
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import RESULTS, ROOT, check, writejson
from figure import draw
from study import (legacy, load, scores, ledger, csv_rows, peak, comparisons, BASE, METHODS,
                   GROUPED, WIDE, EXTRA, MATCH, GROUPS, SETTINGS)

def table(rows, names):
    lines=['| Stream | Linear B | Total B | bpw | FP32-act PPL | Δ from FP32 | F-MSE | OOD MSE | A8 PPL |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key in names:
        r=rows[key]
        a=f"{r['a8_ppl']:,.5f}" if r['a8_ppl'] is not None else '—'
        lines.append(f"| `{key}` | {r['linear_B']} | {r['total_B']} | {r['bpw']:.9f} | {r['ppl']:,.5f} | {r['delta']:+,.5f} | {r['f_mse']:.9f} | {r['ood_mse']:.8f} | {a} |")
    return '\n'.join(lines)

def render(rows,pairs):
    rotated=[k for k in METHODS+GROUPED+WIDE+EXTRA if k.startswith('e') and '_i' not in k]
    best=min(rotated,key=lambda k:rows[k]['ppl'])
    ba=min(rotated,key=lambda k:rows[k]['a8_ppl'])
    best12=min([k for k in rotated if k.startswith('e12')],key=lambda k:rows[k]['ppl'])
    p=lambda k:rows[k]['ppl']
    ratio=lambda a,b:p(a)/p(b)
    rr=rows[best]
    rec=load('ridge')
    resid=max(v['residual_ood_max_abs'] for v in rec['metrics'].values())
    dr=max(abs(v['residual']) for v in rec['differences'].values())
    rssfile,high=peak()
    cl=load('mechanism')['observations']
    aux={r['method'][-1]:r for r in cl if r['layer']==11 and '_r64' in r['method']}
    loaded=load('engine_loaded')['methods']
    quiet=load('engine_time')['methods']
    def rate(key,t,scope,stat='median'):
        return loaded[key]['threads'][str(t)][scope]['tokens_per_second'][stat]
    timed='e15zero_r64D'
    slow=load('profile_full')['methods']['e15c']['trace']['all']
    schedule_ratio=median(b[0]/a[0] for b,a in zip(loaded[timed]['static8']['ns'],loaded[timed]['threads']['8']['ns']))
    oldzero=legacy('ppl_zero')['scores']
    gtime=load('grouped_engine_time')['methods']['e15zero_r64G']['threads']
    wide=load('wide_engine_time')['methods']
    def wr(method,t,scope='full',key='median'):
        return wide[method]['threads'][str(t)][scope]['tokens_per_second'][key]
    ww='e15zero_r128G'
    def gramrate(t,scope,key='median'):
        return gtime[str(t)][scope]['tokens_per_second'][key]
    def fastest(db,m):
        return max(db[m]['threads'],key=lambda t:db[m]['threads'][t]['full']['tokens_per_second']['median'])
    direct=next(pt for pt in pairs if pt['first']==best and pt['second']=='e15w')
    parts=[f"""# SmolLM2-135M Hadamard-Rotated E8-LDLQ — Evaluation Report

**The lowest rotated E8 PPL is {p(best):,.4f}** on `{best}`, at {rr['bpw']:.9f} linear bits per weight, {rr['linear_B']:,} linear bytes and {rr['total_B']:,} total bytes. This is {ratio('e15w',best):.2f}× lower than the original unrotated E15-weight baseline and {ratio('q2k',best):.2f}× lower than local Q2_K. It remains **{ratio(best,'fp32'):.2f}× FP32**. The best E12 is `{best12}` at {p(best12):,.4f}. The lowest rotated native A8 PPL is {rows[ba]['a8_ppl']:,.4f} on `{ba}`. These are observed minima on a shared 32-context test set. They do not establish general deployment quality or a transferable optimum.

The winning model uses a signed right H128 rotation with H64 tails, no overrides, one right-to-left pass of 8-column LDLQ with absolute ridge 10⁻⁴, and two FP16 scales per output row optimized together on calibration inputs. Its OOD MSE is {rr['ood_mse']:.8f}. The [full table](results/all.csv) includes {len(rows)} models, each with 210 projections.

Against E15-weight it wins {direct['wins']}/32 windows. The paired PPL ratio is {direct['ratio']:.3f} with a descriptive 95% interval of {direct['interval'][0]:.3f}–{direct['interval'][1]:.3f}. On right H128 E15, nearest codes with two calibration scales give {p('e15zero_r128P'):,.2f} PPL. Adding feedback gives {p('e15zero_r128G'):.2f}. Keeping feedback but reverting to one fixed scale gives {p('e15zero_r128D'):.2f}. These changes have the same byte count.

**Waiting for the slowest worker hurt the original decoder.** In the unrotated E15-cost baseline replay, {slow['calls_over_100us']:,} of {slow['jobs']:,} parallel regions exceeded 100 μs and consumed {slow['fraction_wall_over_100us']:.2%} of measured region wall time. Reusing one team still left 210 waits per token. The new persistent workers share 120 activation conversions and let the leader repeat unfinished tiles. Under load, the median of seven paired static/adaptive 8T linear time ratios for H64 E15 D was {schedule_ratio:.2f}×. The original historical timings lack per-worker traces. [Profiling evidence and limits](PROFILE.md).

**Timing depends on the payload and host load.** Under concurrent study workloads, right H64 E15 D has PPL {p('e15zero_r64D'):.2f} and native A8 PPL {rows['e15zero_r64D']['a8_ppl']:.2f}. Its 1T → 8T linear rate went from {rate(timed,1,'linear'):.2f} to {rate(timed,8,'linear'):.2f} tok/s and its full rate from {rate(timed,1,'full'):.2f} to {rate(timed,8,'full'):.2f}. The 8T IQR widths were {rate(timed,8,'linear','iqr'):.2f} and {rate(timed,8,'full','iqr'):.2f} tok/s. Full 8T INT2 WS and Q2_K were {rate('int2ws',8,'full'):.2f} and {rate('q2k',8,'full'):.2f} tok/s in that run. Shared-host variance limits the ranking. E12 D peaked end to end at {fastest(loaded,'e12zero_r64D')}T. With study jobs paused, E15 L peaked end to end at {fastest(quiet,'e15zero_r64L')}T. The best score and the throughput measurements must be read separately.

In a separate [two-scale H64 run](GROUPED_ENGINE.md) on the `e15zero_r64G` stream, PPL was {p('e15zero_r64G'):.2f} with FP32 activations and {rows['e15zero_r64G']['a8_ppl']:.2f} with A8. Linear 1T → 8T was {gramrate(1,'linear'):.2f} → {gramrate(8,'linear'):.2f} tok/s. Full 1T → 8T was {gramrate(1,'full'):.2f} → {gramrate(8,'full'):.2f} tok/s. The 8T full IQR width was {gramrate(8,'full','iqr'):.2f} tok/s. Use that run's interleaved controls for comparisons. Two-sided rotations have no batch-one timings.

The [two-scale H128 run](WIDE_ENGINE.md) timed `{ww}` in another interleaved trial series. The 1T → 8T medians were **{wr(ww,1,'linear'):.2f} → {wr(ww,8,'linear'):.2f} linear** and **{wr(ww,1):.2f} → {wr(ww,8):.2f} full tok/s**. At 8T the full-model IQR width was {wr(ww,8,'full','iqr'):.2f} tok/s. The same run measured {wr('int2ws',8):.2f} full tok/s for INT2 WS and {wr('q2k',8):.2f} for Q2_K.

[All 1T / 2T / 4T / 8T measurements, IQRs and parity](ENGINE.md) · [Baseline OpenMP replay and attribution](PROFILE.md) · [Experimental design](README.md) · [All rows with hashes and unrounded values](results/all.csv)

![Fixed codes, different scales and thread counts](results/comparison.svg)

## Controlled changes

| Comparison | Before PPL | After PPL | Before / after | After wins out of 32 |
|---|---:|---:|---:|---:|"""]
    fp,_=scores()
    def point(label,a,b):
        wins=sum(x<y for x,y in zip(fp[b]['seq_nll'],fp[a]['seq_nll']))
        return f'| {label} · `{a}` → `{b}` | {p(a):,.3f} | {p(b):,.3f} | {ratio(a,b):.5g} | {wins} |'
    for label,a,b in [
        ('Rotation only, fixed scale rule','e15zero_i64D','e15zero_r64D'),
        ('Add output rotation','e15zero_r64D','e15zero_d64D'),
        ('Wider input tiles','e15zero_r64D','e15zero_r128D'),
        ('Feedback only','e15zero_r64N','e15zero_r64D'),
        ('Feedback only','e15zero_d128N','e15zero_d128D'),
        ('Frobenius scale','e15zero_r64D','e15zero_r64L'),
        ('Two Gram scales','e15zero_r64D','e15zero_r64G'),
        ('Two Gram scales','e15zero_d128D','e15zero_d128G'),
        ('Two Gram scales','e15zero_r128D','e15zero_r128G'),
        ('Feedback at two scales','e15zero_r128P','e15zero_r128G'),
        ('Zero ridge','e15zero_d64D','e15zero_d64Z'),
        ('Matched scalar to E12','mix12_r64D','e12zero_r64D'),
        ('Matched scalar to E15','mix15_r64D','e15zero_r64D'),
        ('Matched scalar to E15','mix15_d64D','e15zero_d64D'),
        ('Matched scalar to E15','mix15_r128D','e15zero_r128D'),
        ('Matched scalar to E15','mix15_d128D','e15zero_d128D'),
        ('Two-scale scalar to E12','mix12_r64G','e12zero_r64G'),
        ('Two-scale scalar to E12','mix12_r128G','e12zero_r128G'),
        ('Two-scale scalar to E15','mix15_r64G','e15zero_r64G'),
        ('Two-scale scalar to E15','mix15_r128G','e15zero_r128G')]:
        check(rows[a]['linear_B']==rows[b]['linear_B'],'matched payload')
        parts.append(point(label,a,b))
    parts.append(f"""
**The E8 advantage is conditional.** With right H64 and fixed scales, Mix15 scores {p('mix15_r64D'):.2f} and E15 scores {p('e15zero_r64D'):.2f}. With two fitted scales on the same H64 codes the ranking reverses, at {p('mix15_r64G'):.2f} and {p('e15zero_r64G'):.2f} respectively. At H128 with two fitted scales the corresponding PPLs are {p('mix15_r128G'):.2f} and {p('e15zero_r128G'):.2f}. Strong scalar feedback changes the comparison with the prior unrotated weak scalar reference.

Each comparison uses identical byte counts and all 210 projections. Rotating the output changes row RMS values. Scalar and lattice fits share the feedback rule and scale objective, with format-specific initial multipliers. These comparisons apply only to the tested codecs. [Paired NLL ratios](results/paired.json) use 20,000 resamples of the 32 contexts. The intervals do not correct for selection or multiple comparisons.

## R1 · Absolute ridge and centering

For E15-weight the lowest FP32-activation PPL is **391.29257** at 10⁻⁵, against 679.41411 at 0.15. For cost it is **2,319.89504** at 0.01. The uncentered local OOD MSE minimum occurs at **0.01 for all four arms**. F-MSE decreases monotonically in each arm. Centering worsens PPL in all 12 pairs without a compensating inference bias. The [ridge identity](RIDGE.md) separates fitted loss, off-block coupling, the ridge penalty, Hessian shift and mean restoration. Across 5,040 matrix observations the maximum absolute SSE residual was {resid:.3g}. Across 20 adjacent-ridge comparisons the maximum residual was {dr:.3g} in MSE units.

The reference and reused unrotated baseline anchors follow. The FP32 stream has no A8 variant. The exact reference is {p('fp32'):.9f}. All Δ values use that reference.""")
    parts.append('\n'+table(rows,BASE))
    parts.append("""
In the sweep, `c` uses the cost budget and `w` uses the larger weight budget. Suffixes 1e5, 1e4 and 1e3 mean 10⁻⁵, 10⁻⁴ and 10⁻³. The remaining suffixes are hundredths. Unsuffixed WS fits use 0.15. Both uncentered 0.15 rows appear in the anchor table above. [Full local diagnostics](results/ridge.json) include both centered and uncentered losses.""")
    parts.append('\n'+table(rows,[m for m in SETTINGS if m not in BASE]))
    parts.append(f"""
## R2 · Orthogonal transforms, block feedback and scales

The prior unrotated zero-escape WS controls gave E12 {oldzero['e12zero']['ppl']:,.2f} and E15 {oldzero['e15zero']['ppl']:,.2f} PPL at the same bytes as the new E12 and E15 streams. Both beat their cost-cap fits, while the bigger E15-weight budget still beat both. The new fixed-scale, no-rotation controls isolate the RHT change within the same quantizer.

All new E8 streams use zero overrides. A leading i means identity, r means right rotation and d means two-sided rotation. The number gives block length with a 64-point tail when necessary. N and S use nearest codes. D and L add one full-width block LDLQ pass. N and D keep the initial scales. S and L replace each with a row least-squares estimate using FP32 products and FP64 sums. P and G use the same N and D codes with **two FP16 group scales** optimized jointly on the damped calibration Gram before rounding. X and Z repeat L and D at zero ridge. Other feedback and Gram-scale fits use 10⁻⁴.

**Why the scale objective matters.** With identical right H64 E15 codes in layer 11 down, replacing D by L lowered squared weight error from {aux['D']['total_weight_sse']:,.0f} to {aux['L']['total_weight_sse']:,.0f}, yet raised local held-out SSE from {aux['D']['sse']:,.0f} to {aux['L']['sse']:,.0f}. The two-scale G fit recorded {aux['G']['sse']:,.1f}. For ΔE = Enew − Eold the change in output loss is 2⟨ΔE Htest, Eold⟩ + ⟨ΔE Htest, ΔE⟩. The [two outlier-layer decompositions](results/mechanism.json) show how rescaling can disturb feedback cancellation. As in R1, local projection error alone cannot predict PPL.

The group-scale and fixed-scale controls were added after seeing the reversal. The raw pre-quantization [orthogonality tests](results/orthogonal.json) covered 840 matrix/transform pairs and three probes each. The maximum absolute FP32 error was 1.431×10⁻⁶. All score rows count the same 4,064 targets.""")
    seen=[]
    for label,names in [
        ('Identity and zero-ridge checks',GROUPS['axis']+GROUPS['exact']+GROUPS['exact_double']+[m for m in EXTRA if '_i' in m or m.endswith('Z')]),
        ('Right H64',GROUPS['main']+[m for m in GROUPED if '_r' in m]),
        ('Double H64',GROUPS['double']+[m for m in GROUPED if '_d' in m]),
        ('Right H128',GROUPS['wide']+[m for m in WIDE if '_r' in m]),
        ('Double H128',GROUPS['both']+[m for m in WIDE if '_d' in m]),
        ('Rotated scalar controls',GROUPS['control']+[m for m in EXTRA if m.startswith('mix')]+MATCH)]:
        seen+=names
        parts.append('\n### '+label+'\n\n'+table(rows,sorted(names)))
    check(sorted(seen)==sorted(METHODS+GROUPED+WIDE+EXTRA+MATCH),'table coverage')
    parts.append(f"""
## Scope and evidence

The local input revision and all SHA-256 values are in [inputs.json](results/inputs.json). [R1](results/ridge_layers.csv), [R2](results/ood.csv), [64](results/grouped.csv) and [128](results/widegroups.csv) group scales, and [additional controls](results/fixed.csv) retain per-projection sums. The [two-scale mixed controls](results/matched.csv) apply the identical Gram scale solve to the fixed-scale scalar codes. The original code and cache stayed read-only. A pre-score inventory check found a duplicated zero-ridge right-side stream in the double-side slot. The double-sided stream was refit separately before measurement. The audit now rejects mixed basis batches and duplicate fitted digests.

The highest recorded process RSS was **{high:,} KiB ({high/1024:.2f} MiB)** in `{rssfile}`. The measurement is per process, with concurrent jobs. CPU only. [Isolated checks](results/checks.txt) and [verification details](results/check.log) cover 19 killed source mutants, including seven compiled quantizer edits and eight compiled decoder edits. The optimized and ASan+UBSan C decoders matched the independent NumPy oracle for the stated three-token traces at 1T and 8T. Zero observed bit mismatches, maximum 0 ULP. This is finite test evidence. No proof over all inputs or schedules is claimed.""")
    return '\n'.join(parts)+'\n'

if __name__=='__main__':
    rows=ledger(verify_hash=True)
    pairs=comparisons(rows)
    (RESULTS/'all.csv').write_text(csv_rows(rows))
    writejson(RESULTS/'paired.json',dict(seed=20261211,draws=20000,pairs=pairs))
    (RESULTS/'comparison.svg').write_text(draw(rows))
    (ROOT/'REPORT.md').write_text(render(rows,pairs))
