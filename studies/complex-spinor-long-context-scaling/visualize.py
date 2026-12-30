"""Write an offline, script-free scaling chart with a per-seed view."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = 'ACRH'
COLORS = dict(A='#35485d', C='#006d77', R='#b54e00', H='#7945ae')
T = [1024,2048,4096,8192]


def load(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def pooled(rows, field):
    def total(k):
        return math.fsum(float(r[k]) for r in rows)
    if field == 'energy_tok_per_j':
        return total('tokens') / total('joules')
    if field == 'ms_tok':
        return 1000 * total('seconds') / total('tokens')
    if field == 'cache_bytes':
        return total(field) / len(rows) / 1024
    if field in ('greedy_exact','exact'):
        return 100 * total(field) / total('sequences' if field == 'greedy_exact' else 'trials')
    return total(field) / len(rows)


def chart(records, field, heading, unit, digits, seed):
    grid = T[:3] if field == 'greedy_exact' else T
    data = {(a,t):pooled([r for r in records if r['arm']==a and int(r['T'])==t
                           and (not seed or int(r['seed'])==seed)], field)
            for a in ARMS for t in grid}
    logarithmic = field == 'cache_bytes'
    scale = math.log10 if logarithmic else float
    if logarithmic:
        ticks = [10,100,1000,10000,100000]
    elif field in ('greedy_exact','exact'):
        ticks = [0,25,50,75,100]
    else:
        low, high = min(data.values()), max(data.values())
        unit_step = (high-low)/4
        base = 10**math.floor(math.log10(unit_step))
        step = min(v*base for v in [1,1.5,2,2.5,3,4,5,6,8,10] if v*base >= unit_step)
        ticks = [step*i for i in range(math.floor(low/step), math.ceil(high/step)+1)]
    def y(v):
        return 174 - 154*(scale(v)-scale(ticks[0]))/(scale(ticks[-1])-scale(ticks[0]))
    xx = {t:64+i*268/(len(grid)-1) for i,t in enumerate(grid)}
    parts = [f'<article><h2>{heading}</h2><p>{unit}</p>',
             f'<svg viewBox="0 0 364 216" role="img" aria-label="{heading}">']
    for val in ticks:
        parts.append(f'<path d="M54 {y(val)}H344" stroke="#dce3e2"/><text x="47" y="{y(val)+4}" text-anchor="end">{val:g}</text>')
    for t in grid:
        parts.append(f'<text x="{xx[t]}" y="198" text-anchor="middle">{t}</text>')
    for a, dash in zip(ARMS,['','6 3','2 3','8 3 2 3']):
        line = ' '.join(f'{xx[t]},{y(data[a,t]):.2f}' for t in grid)
        parts.append(f'<polyline points="{line}" fill="none" stroke="{COLORS[a]}" stroke-width="2.6" stroke-dasharray="{dash}"/>')
        for t in grid:
            parts.append(f'<circle cx="{xx[t]}" cy="{y(data[a,t])}" r="3.6" fill="{COLORS[a]}" stroke="white"><title>{a} · {t} · {data[a,t]:,.{digits}f}</title></circle>')
    parts.append('</svg><details><summary>Values</summary><table><tr><th>Arm</th>'+
                 ''.join(f'<th>{t}</th>' for t in grid)+'</tr>')
    for a in ARMS:
        parts.append(f'<tr><th style="color:{COLORS[a]}">{a}</th>'+
                     ''.join(f'<td>{data[a,t]:,.{digits}f}</td>' for t in grid)+'</tr>')
    return ''.join(parts)+'</table></details></article>'


def render():
    tr, de, wi, ph, ne = map(load, ['TRAIN_SCALING','DECODE_SCALING','WIKITEXT_NLL',
                                    'EXTRAPOLATION','NEEDLE_RECALL'])
    far = [r for r in ne if int(r['distance']) == int(r['T'])-96]
    panels = [
        (tr,'ms_step','Training time','ms per 8,192 bytes ↓',3),
        (tr,'peak_mib','Peak allocation','MiB ↓',1),
        (tr,'energy_tok_per_j','Training efficiency','tokens per board joule ↑',0),
        (de,'ms_tok','Cached decode','ms per byte ↓',3),
        (de,'cache_bytes','Cache capacity','KiB · log scale ↓',2),
        (de,'energy_tok_per_j','Decode efficiency','tokens per board joule ↑',2),
        (wi,'test_nll','WikiText-2','test nats per byte ↓',5),
        (ph,'greedy_exact','Mod-32 continuation','exact trajectories (%) ↑ · through 4,096',2),
        (far,'exact','Far needle','exact bytes (%) ↑ · distance T − 96',2)]
    html = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Complex spinor · Long-context scaling</title>
<style>
*{box-sizing:border-box}body{max-width:1280px;margin:auto;padding:28px;background:#f5f7f5;font:15px/1.45 system-ui;color:#192e37}
h1{font-size:clamp(26px,4vw,44px);letter-spacing:-.04em;margin:0}h2{font-size:19px;margin:0}p{margin:.2rem 0 1.1rem;color:#53636d}
section{display:none;grid-template-columns:repeat(auto-fit,minmax(min(315px,100%),1fr));gap:15px}
article{background:white;padding:16px;border:1px solid #dde3df;border-radius:10px;min-width:0}
svg{width:100%;display:block}text{font-size:12px;fill:#5f7179;font-variant-numeric:tabular-nums}b{margin-right:1.1em;display:inline-block}
input{position:absolute;opacity:0}label{cursor:pointer;display:inline-block;border:1px solid #c1cece;border-radius:20px;padding:6px 13px;margin:0 5px 10px 0}
input:checked+label{background:#203945;color:white}input:focus-visible+label{outline:3px solid orange}
summary{cursor:pointer;color:#405665;font-weight:600}table{font-variant-numeric:tabular-nums;width:100%;font-size:12px;text-align:right}
legend{font-weight:600}fieldset{padding:0;border:0;margin:1em 0;min-width:0}footer{padding:16px 0}
#s0:checked~.s0,#s24017:checked~.s24017,#s24043:checked~.s24043,#s24089:checked~.s24089{display:grid}
</style><body><strong>Complex spinor study &nbsp; / &nbsp; RTX 3080 Laptop GPU</strong>
<h1>Long-context scaling</h1><p>Context length T on each horizontal axis. Arrows mark the better direction. Vertical scales vary by panel.</p>''']
    for a, name in zip(ARMS,['Flash SDPA','ComplexSpinor','RealDial','Hybrid']):
        html.append(f'<b style="color:{COLORS[a]}">{a} · {name}</b>')
    html.append('<fieldset><legend>Seed</legend>')
    seeds = [0,24017,24043,24089]
    for s in seeds:
        html.append(f'<input type="radio" name="seed" id="s{s}" {"checked" if not s else ""}><label for="s{s}">{s or "All three"}</label>')
    for s in seeds:
        html.append(f'<section class="s{s}">'+''.join(chart(*panel, s) for panel in panels)+'</section>')
    html.append('''</fieldset><footer>All three pools time and energy by total work. Other panels use equal seed weights. Lines join measured points only. The decision rule requires every seed to win at every remaining length. Board energy includes idle draw. See REPORT.md for gate definitions and limits.</footer></body></html>''')
    (ROOT/'SCALING.html').write_text('\n'.join(html))


if __name__ == '__main__':
    render()
