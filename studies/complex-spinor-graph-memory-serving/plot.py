"""Dependency-free log-scale serving plot. Thin traces are paired seeds."""
import csv
from math import log10,floor,ceil
from pathlib import Path

def load(file):
    with open(file,encoding='utf-8') as f:
        return {(r.get('seed','pooled'),r['arm'],int(r['batch'])):r for r in csv.DictReader(f)}

data=load('DECODE.csv')|load('DECODE_POOLED.csv')
colors={'A':'#ab461e','C':'#136396','C+G':'#078465'}
batches=[1,8,16,32,64,128]
seeds=['24017','24043','24089']
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="466" viewBox="0 0 1200 466" role="img" aria-labelledby="title desc">',
     '<title id="title">RTX 3080 Laptop GPU at 8192 bytes</title>',
     '<desc id="desc">Throughput, board energy efficiency and peak allocations for A, C and C plus graph memory over six batch sizes.</desc>',
     '<rect width="1200" height="466" fill="#f9faf8"/>',
     '<g font-family="DejaVu Sans, sans-serif" fill="#183041">']
def text(x,y,value,size=14,anchor='start',bold=False):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{650 if bold else 400}">{value}</text>')
def line(x,y,a,b,stroke,width=1):
    svg.append(f'<path d="M{x} {y}L{a} {b}" stroke="{stroke}" stroke-width="{width}"/>')
text(32,40,'CUDA graph decode at 8,192 bytes',23,bold=True)
for j,(arm,color) in enumerate(colors.items()):
    x=824+110*j
    line(x,33,x+28,33,color,4)
    text(x+37,38,arm,16,bold=True)
for panel,(key,title,units) in enumerate([('tok_s','Throughput','tokens/s'),('energy_tok_per_j','Board efficiency','tokens/J'),('peak_mib','Peak allocation','MiB')]):
    left=82+392*panel
    text(left-48,91,title,18,bold=True)
    text(left+280,91,units,14,anchor='end')
    values=[log10(float(r[key])) for r in data.values()]
    low=floor(min(values)-.04)
    top=ceil(max(values)+.015)
    def yy(v):
        return round(349-225*(v-low)/(top-low),2)
    for level in range(low,top+1):
        y=yy(level)
        label=f'{10**level:,}'
        if level==6:
            label="1M"
        elif level>=3:
            label=f'{10**(level-3)}k'
        text(left-9,y+5,label,13,anchor='end')
        line(left,y,left+280,y,'#ccd7da')
    for j,b in enumerate(batches):
        text(left+j*56,375,b,14,anchor='middle')
    for arm,color in colors.items():
        for s in seeds+['pooled']:
            points=[(left+j*56,yy(log10(float(data[s,arm,b][key])))) for j,b in enumerate(batches)]
            coords=' '.join(f'{x},{y}' for x,y in points)
            big=s=='pooled'
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{3 if big else 1.2}" opacity="{1 if big else .32}"/>')
            if big:
                for x,y in points:
                    svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}" stroke="white"/>')
text(32,421,'Batch size B  ·  Equal spacing between measured batches, logarithmic vertical scales.',15)
text(32,446,'Bold lines show pooled rates or the largest peak. Thin lines show individual seeds.',15)
svg.append('</g></svg>')
Path('SERVING.svg').write_text('\n'.join(svg)+'\n')
