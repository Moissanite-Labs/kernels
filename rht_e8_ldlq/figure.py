"""An offline comparison of equal-byte scale choices and loaded decode."""
import math
from html import escape
from study import load

def draw(rows):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1152" height="458" viewBox="0 0 1152 458" role="img">',
         '<title>E15 right H64. Perplexity by scale objective and linear speed under contention</title>',
         '<rect width="1152" height="458" fill="#f8fafc"/>',
         '<g font-family="DejaVu Sans,sans-serif" fill="#14283e">']
    def label(x,y,text,size=15,weight=400,color='#14283e',align='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{escape(str(text))}</text>')
    def line(x,y,u,v,color='#d5dfe8',width=1):
        svg.append(f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{color}" stroke-width="{width}" fill="none"/>')
    def point(x,y,color):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.5" fill="{color}" stroke="#fff" stroke-width="1.5"/>')
    ink,green,gray,rust='#2453a5','#057c70','#52657a','#b14427'
    label(30,38,'E15  /  right H64',22,700)
    label(1120,38,'SmolLM2-135M    •    1.921875 bpw    •    zero escapes',16,600,gray,'end')
    line(30,60,1122,60)
    line(586,85,586,425)
    label(30,107,'Scale choice and feedback',20,700)
    label(30,136,'FP32-activation perplexity    ·    lower is better',15,400,gray)
    label(612,107,'Linear speed under load',20,700)
    label(612,136,'Fixed scale + LDLQ    ·    higher is better',15,400,gray)
    start=201
    methods=[('Nearest','N',gray),('LDLQ fixed','D',ink),('LDLQ row LS','L',rust),('LDLQ Gram','G',green)]
    logx=lambda v:start+68*(math.log10(v)-2)
    for v in (100,1000,10000,100000):
        x=logx(v)
        line(x,165,x,358)
        label(x,380,f'{v:,}',13,400,gray,'middle')
    for i,(name,s,color) in enumerate(methods):
        y=188+50*i
        val=rows['e15zero_r64'+s]['ppl']
        x=logx(val)
        label(30,y+5,name,15,600)
        line(start,y,x,y,color,3)
        point(x,y,color)
        label(564,y+5,f'{val:,.2f}',15,600,color,'end')
    label(30,421,'Log scale    ·    4,064 test labels    ·    25,505,280 linear B',14,400,gray)
    data=load('engine_loaded')['methods']['e15zero_r64D']
    stats=[data['threads'][str(n)] for n in (1,2,4,8)]+[data['static8']]
    vals=[s['linear']['tokens_per_second'] for s in stats]
    top=math.ceil(max(z['q3'] for z in vals)/100)*100
    for j in range(4):
        x=742+96*j
        line(x,165,x,358)
        label(x,380,round(top*j/3),13,400,gray,'middle')
    for i,(name,z) in enumerate(zip(['1 thread','2 threads','4 threads','8 threads','8 static'],vals)):
        y=180+41*i
        color=rust if i==4 else green if i==3 else ink
        a,m,b=[742+288*z[q]/top for q in ('q1','median','q3')]
        label(612,y+5,name,15,600)
        line(a,y,b,y,color,3)
        for x in (a,b): line(x,y-6,x,y+6,color,2)
        point(m,y,color)
        label(1120,y+5,format(z['median'],'.2f'),15,600,color,'end')
    label(612,421,'Linear tok/s    ·    median and Q1–Q3    ·    seven trials',14,400,gray)
    return '\n'.join(svg+['</g></svg>',''])
