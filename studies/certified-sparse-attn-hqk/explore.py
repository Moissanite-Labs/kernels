"""Generate a dependency-free per-head comparison from the measured counts."""

from pathlib import Path
import json
import csv


def build():
    data = {}
    keys = ["mass", "peak", "ball", "box", "half", "massV"]
    with open("heads.csv") as f:
        for r in csv.DictReader(f):
            k = "/".join(r[x] for x in ("model", "T", "layout", "B"))
            a = data.setdefault(k, [])
            if int(r["layer"]) * (14 if r["model"] == "0.5B" else 12) + int(r["head"]) != len(a):
                raise ValueError("head order")
            a.append([int(r[f"{b}_{s}{i}"]) for b in keys for i in range(5) for s in "hg"])
    with open("corpus.csv") as f:
        corpus = list(csv.DictReader(f))
    if len(corpus) != 15:
        raise ValueError("corpus coverage")
    rows = "".join(
        f"<tr><td>{r['model']}</td><td>{r['eps']}</td><td>{float(r['pruned_pct']):.4f}%</td>"
        f"<td>{float(r['kl']):.9f}</td><td>{float(r['ppl_delta']):+.7f}</td>"
        f"<td>{float(r['top1_pct']):.4f}%</td></tr>" for r in corpus
    )
    screen = {}
    with open("hqk.csv") as f:
        for r in csv.DictReader(f):
            if r["case"] != "real":
                continue
            key = "/".join(r[k] for k in ("model", "T", "bits", "mode", "width", "bound", "eps"))
            screen.setdefault(key, [None, None])[int(r["hd"])] = [
                round(float(r[c]), 7) for c in ("slack", "pruned_pct", "shared_pct")
            ]
    if len(screen) != 1080 or any(None in pair for pair in screen.values()):
        raise ValueError("screen coverage")
    html = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pruning by layer and attention head</title>
<style>
* {box-sizing:border-box}
body {margin:0 auto;padding:32px 22px 48px;max-width:1220px;background:#f9faf7;color:#162b35;font:15px/1.45 system-ui,sans-serif}
header {border-top:4px solid #164a49;padding-top:16px}
h1 {font:600 clamp(26px,4vw,42px)/1.1 Georgia,serif;margin:8px 0}
p {max-width:840px;margin:9px 0 18px}
nav,section,.key {display:flex;flex-wrap:wrap;gap:12px}
label,small {display:block;font-size:12px;letter-spacing:.04em;font-weight:600;color:#476164}
select {display:block;border:1px solid #b2c4bf;padding:7px 24px 7px 9px;border-radius:4px;color:#172f32;background:white;font:15px system-ui;margin-top:3px}
section {margin:20px 0;gap:26px}
article {flex:1 1 380px}
h2 {font-size:18px;display:flex;justify-content:space-between;margin:0;padding:12px 0 6px;border-top:1px solid #a7b4b2}
.grid {display:grid;gap:2px;font:11px/1.2 ui-monospace,monospace;text-align:center;align-items:center}
button {width:100%;height:clamp(16px,2.2vh,26px);border:0;padding:0;font:inherit;cursor:pointer}
button.on {outline:2px solid #e46225;z-index:1}
.key {align-items:center;margin-top:18px;font-size:13px}
i {width:140px;height:9px;background:linear-gradient(to right,#f2f1e5,#7bc5b4,#064248)}
output {display:block;position:sticky;bottom:10px;z-index:2;border-left:4px solid #de733d;background:#153740;color:white;padding:12px 16px;font-variant-numeric:tabular-nums;box-shadow:0 2px 6px #0e302222}
@media(max-width:530px){body{padding:15px 10px}.grid{font-size:9px;gap:1px}}
table {border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td {text-align:right;padding:6px 10px;border-bottom:1px solid #d5deda}
tr:nth-child(5n+1) td {border-top:2px solid #476164}
</style>
<header><small>WIKITEXT-2 &nbsp; / &nbsp; LAST QUERY &nbsp; / &nbsp; BF16 INPUTS, FP64 DIAGNOSTICS</small>
<h1>How much can each head discard?</h1>
<p>Each cell shows the percentage of blocks that fit the selected budget. Rows are layers and columns are query heads, both zero-based. Select a cell for precise counts. The first block and last 128 tokens stay protected.</p></header>
<nav id="controls"></nav>
<div class="key">0% <i></i> 100% &nbsp; · &nbsp; Darker cells allow more pruning. Panel means include protected blocks.</div>
<section><article><h2>Per head <span id="mean0"></span></h2><div class="grid" id="panel0"></div></article>
<article><h2>Shared GQA mask <span id="mean1"></span></h2><div class="grid" id="panel1"></div></article></section>
<output id="detail" aria-live="polite"></output>
<p id="note"></p>
<small>Measured frontiers for the indicated rule. The group keeps the union of sibling selections. Kernel rounding margins, tie handling and dense fallback can reduce actual pruning.</small>
<h2 style="margin-top:30px">Packed key screening · final query</h2>
<p>Compare raw keys with the same keys after the signed Hadamard transform. Slack is mean excess over the true peak in logits. Shared pruning requires every sibling head to skip the block. These are CPU certificate results at B=16. GPU selection and timing are separate.</p>
<nav id="hqkControls"></nav>
<div style="overflow:auto;margin-top:12px"><table><thead><tr><th>Model</th><th>Tokens</th><th>Raw slack</th><th>Rotated slack</th><th>Raw pruned</th><th>Rotated pruned</th><th>Rotated shared</th></tr></thead><tbody id="hqkRows"></tbody></table></div>
<p><small>For 0.5B, one token has 64 coordinates, so both scale choices coincide. See FINDINGS_HQK_BRAID.md for the measured GPU costs.</small></p>
<h2 style="margin-top:28px">Full WikiText-2 test · causal quota</h2>
<p>Each model predicts 298,939 targets across 73 segments with context resets. The zero budget measures arithmetic drift. PPL change is relative to dense BF16. These runs use a separate policy from the head explorer above.</p>
<div style="overflow:auto"><table><thead><tr><th>Model</th><th>Budget</th><th>Pruned</th><th>KL (nats)</th><th>Δ PPL</th><th>Top-1 match</th></tr></thead><tbody>CORPUS_ROWS</tbody></table></div>
<script>
const data=RECORDS
const get=id=>document.getElementById(id)
function control(label,items){
 let el=document.createElement('label')
 el.textContent=label
 let sel=el.appendChild(document.createElement('select'))
 items.forEach(x=>sel.add(new Option(x)))
 get('controls').appendChild(el)
 sel.onchange=draw
 return sel
}
const model=control('Qwen2.5',['0.5B','1.5B']),lengthBox=control('Tokens',[16384,8192,4096])
const layout=control('Ordering',['Temporal','Semantic']),block=control('Block size',[16,64])
const bound=control('Bound',['True mass','Peak envelope','Ball','AABB','Two boxes','Value weighted'])
const eps=control('Budget',[.01,.005,.001,.0001,.000001])
let active=0
function draw(){
 const h=model.selectedIndex?12:14
 const a=data[[model.value,lengthBox.value,layout.selectedIndex?'semantic':'time',block.value].join('/')]
 const offset=bound.selectedIndex*10+eps.selectedIndex*2,m=lengthBox.value/block.value
 function pick(i){
  active=i
  document.querySelectorAll('.on').forEach(b=>b.classList.remove('on'))
  for(let s=0;s<2;s++)get('cell'+s+'x'+i).classList.add('on')
  const x=a[i][offset],y=a[i][offset+1]
  get('detail').textContent='Layer '+Math.floor(i/h)+' · Head '+i%h+'    |    Per head '+x+'/'+m+'    |    Shared '+y+'/'+m+'    |    GQA cost '+((x-y)*100/m).toFixed(2)+' percentage points'
 }
 for(let s=0;s<2;s++){
  const p=get('panel'+s)
  p.style.gridTemplateColumns='24px repeat('+h+',1fr)'
  p.replaceChildren()
  function tag(v){p.appendChild(document.createElement('span')).textContent=v}
  tag('L/H')
  for(let j=0;j<h;j++)tag(j)
  let total=0
  a.forEach((row,i)=>{
   if(i%h===0)tag(Math.floor(i/h))
   let value=row[offset+s]/m
   total+=value
   let b=p.appendChild(document.createElement('button'))
   b.id='cell'+s+'x'+i
   b.onclick=b.onfocus=b.onmouseenter=()=>pick(i)
   b.textContent=Math.round(value*100)
   let ramp=[[242,241,229],[123,197,180],[6,66,72]],idx=value>=.5?1:0
   b.style.background='rgb('+ramp[idx].map((v,j)=>Math.round(v+(2*value-idx)*(ramp[idx+1][j]-v))).join(',')+')'
   b.style.color=value>.79?'white':'#0d262a'
   b.title='Layer '+Math.floor(i/h)+', head '+i%h+', '+(value*100).toFixed(2)+'%'
   b.setAttribute('aria-label',b.title)
  })
  get('mean'+s).textContent=(100*total/a.length).toFixed(2)+'%'
 }
 get('note').textContent=bound.selectedIndex===5?'Value weighting caps absolute output error at twice the largest value norm times the budget. This can admit more removed mass.':'The mass budget limits the ratio of removed to retained softmax weight. The diagnostic uses the exact retained partition.'
 pick(active)
}
draw()
const hqk=SCREEN_DATA
function option(title,items) {
 const label=document.createElement('label')
 label.textContent=title
 const el=label.appendChild(document.createElement('select'))
 items.forEach(x=>el.add(new Option(x)))
 get('hqkControls').appendChild(label)
 el.onchange=screenTable
 return el
}
const bits=option('Bits',[4,3,2]),scheme=option('Quantizer',['Affine','Symmetric'])
const width=option('Scale',['Per 64','Per token']),method=option('Residual',['8D subspaces','Cauchy-Schwarz','Hölder'])
const budget=option('Mass budget',[.01,.005,.001])
function screenTable() {
 const elem=get('hqkRows')
 elem.replaceChildren()
 for(const m of ['0.5B','1.5B','3B'])for(const t of [4096,8192,16384,32768]) {
  const dim=width.selectedIndex&&m!=='0.5B'?128:64
  const rule=['sub8','CS','Holder'][method.selectedIndex]
  const key=[m,t,bits.value,scheme.value.toLowerCase(),dim,rule,budget.value].join('/')
  const [raw,rot]=hqk[key]
  const row=elem.insertRow()
  const pct=n=>n.toFixed(3)+'%'
  for(const value of [m,t,raw[0].toFixed(3),rot[0].toFixed(3),pct(raw[1]),pct(rot[1]),pct(rot[2])])
   row.insertCell().textContent=value
 }
}
screenTable()
</script></html>"""
    html = html.replace("SCREEN_DATA", json.dumps(screen, separators=(",", ":")))
    Path("explorer.html").write_text(html.replace("CORPUS_ROWS", rows).replace("RECORDS", json.dumps(data, separators=(",", ":"))))


if __name__ == "__main__":
    build()
