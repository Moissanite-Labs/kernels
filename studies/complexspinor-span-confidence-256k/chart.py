"""Deterministic vector rendering. Read only canonical CSVs, no plot dependencies."""
from pathlib import Path
from html import escape
from collections import defaultdict
from math import log10,ceil
from dataio import records
from design import LONG,BATCHES
from storage import check

INK='#142D43'; SUB='#455F74'; LINE='#D7E1E6'; BG='#F4F8F9'; WHITE='#FFFFFF'
TEAL='#00796D'; BLUE='#325DB2'; GOLD='#D28A0F'; RED='#C44239'; PURPLE='#763F95'
COL={'FIFO-32':RED,'FIFO-128':GOLD,'Unlimited NL5':INK,'SPANCONF-32':TEAL,
    'TAU-SPANCONF-32':PURPLE,'CONTGATE-32':BLUE,'A-precast':RED}
def render():
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1660" height="1240" viewBox="0 0 1660 1240" role="img" aria-labelledby="title desc">',
         '<title id="title">SPANCONF-256K GPU retrieval, confidence and serving</title>',
         '<desc id="desc">Exact retrieval over five lengths, score histograms of exact and prose writes, and synchronized throughput, energy efficiency and memory across five batch sizes.</desc>',
         '<g font-family="DejaVu Sans, sans-serif">']
    add=svg.append
    def txt(x,y,value,size=16,color=INK,bold=False,align='start'):
        add(f'<text x="{x:g}" y="{y:g}" fill="{color}" text-anchor="{align}" font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>')
    def rect(x,y,w,h,c,r=0):
        add(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" fill="{c}"/>')
    def line(x,y,a,b,color=LINE,w=1,dash=''):
        add(f'<path d="M{x:g},{y:g} L{a:g},{b:g}" fill="none" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
    def point(x,y,c,r=5,fill=WHITE,sw=2.8):
        add(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{fill}" stroke="{c}" stroke-width="{sw}"/>')
    def path(xy,c,w=3,dash=''):
        pts=' '.join(f'{x:.2f},{y:.2f}' for x,y in xy)
        add(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}" stroke-linejoin="round"/>')
    def key(x,y,k,dash=''):
        line(x,y-5,x+28,y-5,COL[k],3,dash)
        point(x+14,y-5,COL[k],4)
        txt(x+37,y,k,15,INK,True)
    def label(x,y,index,t):
        rect(x,y-24,33,33,INK,5)
        txt(x+16.5,y,index,20,WHITE,True,'middle')
        txt(x+47,y,t,23,INK,True)
    acc={(int(r['T']),r['arm']):float(r['accuracy'])*100 for r in records('LONG') if r['task']=='all'}
    pooled={(int(r['B']),r['arm']):r for r in records('POOLED')}
    hist=records('HISTOGRAM');scores=records('SCORES')
    rect(0,0,1660,1240,BG)
    rect(0,0,1660,126,INK)
    txt(44,36,'SPANCONF-256K     /     COMPLEXSPINOR + NL5     /     RTX 3080 LAPTOP',17,'#A4DAD3',True)
    txt(42,92,'32 slots recover the unlimited reader’s accuracy through 256K',39,WHITE,True)
    rect(30,150,890,563,WHITE,10)
    rect(940,150,690,563,WHITE,10)
    label(54,190,'A','Exact retrieval across six task suites')
    txt(54,222,'Three seeds  ·  1,152 prompts per length through 128K  ·  576 at 256K',17,SUB)
    keys=['FIFO-32','FIFO-128','Unlimited NL5','SPANCONF-32','CONTGATE-32']
    for x,k,d in zip((56,187,332,520,712),keys,('','','','', '6 4')):key(x,260,k,d)
    xx=[149+i*172 for i in range(5)]
    def yy(v):return 540-v*2.47
    for val in [0,25,50,75,90,100]:
        y=yy(val)
        line(xx[0],y,xx[-1],y,SUB if val==90 else LINE,1,'4 4' if val==90 else '')
        txt(102,y+5,str(val)+'%',15,SUB,False,'end')
    txt(480,339,'90% recovery criterion',14,SUB,False,'middle')
    for k,w,d in [('FIFO-32',3,''),('FIFO-128',10,''),('Unlimited NL5',6,''),('SPANCONF-32',3,''),('CONTGATE-32',2.7,'6 4')]:
        xy=[(x,yy(acc[t,k])) for x,t in zip(xx,LONG)]
        path(xy,COL[k],w,d)
        for x,y in xy:
            if k=='CONTGATE-32':rect(x-3,y-3,6,6,BLUE)
            else:point(x,y,COL[k],{'FIFO-128':9,'Unlimited NL5':6,'SPANCONF-32':3.5}.get(k,5),COL[k] if k!='FIFO-32' else WHITE,2)
    for x,t in zip(xx,LONG):
        txt(x,564,f'{t//1024}K',16,INK,True,'middle')
    rect(53,582,846,104,BG,5)
    for i,(k,name) in enumerate([('SPANCONF-32','Span'),('CONTGATE-32','Gate'),('FIFO-32','FIFO')]):
        y=608+i*31
        txt(66,y,name,14,COL[k],True)
        for x,t in zip(xx,LONG):txt(x,y,f'{acc[t,k]:.2f}%',16,COL[k],True,'middle')
    txt(54,705,'FIFO-128, SPANCONF-32 and unlimited NL5 coincide at all five lengths.',15,SUB)
    label(965,190,'B','Confidence before admission')
    txt(965,221,'256K  ·  seed 24017  ·  mass normalized within each class',16,SUB)
    for x,c,name in [(967,TEAL,'Exact fact'),(1112,RED,'Prose')]:
        rect(x,237,17,14,c,2);txt(x+25,250,name,15,INK,True)
    txt(1598,250,'Dashed line shows locked cutoff',14,SUB,False,'end')
    import json
    conf=json.loads(Path('LOCK.json').read_text())['settings']['24017']
    for i,(name,xlo,xhi,xt,threshold) in enumerate([
        ('MINMARG',8.8,9.55,[8.8,9.0,9.2,9.4],None),
        ('SPANCONF',-55,15,[-50,-40,-30,-20,-10,0,10],conf['tau']),
        ('CONTGATE',-17,13,[-15,-10,-5,0,5,10],conf['gate_tau'])]):
        base=373+i*145;left=1025;right=1594
        def xp(v):return left+(v-xlo)/(xhi-xlo)*(right-left)
        valid=lambda r:r['T']=='262144' and r['seed']=='24017' and r['name']==name
        counts=[r for r in hist if valid(r)]
        support=next(r for r in scores if valid(r))
        txt(966,base-91,name,17,INK,True)
        txt(1596,base-91,f"{int(support['support']):,} scores    ·    AUROC {float(support['auc']):.7f}",15,SUB,False,'end')
        groups=[]
        for category in ('fact','prose'):
            pairs=[(float(r['left']),int(r['count'])) for r in counts if r['kind']==category]
            n=sum(v for _,v in pairs)
            groups.append([(x,v/n) for x,v in pairs])
        ymax=ceil(10*max(v for g in groups for _,v in g))/10
        line(left,base-74,right,base-74);line(left,base,right,base,SUB)
        txt(left-9,base-69,f'{ymax:.0%}',13,SUB,False,'end');txt(left-9,base+3,'0',13,SUB,False,'end')
        for j,g in enumerate(groups):
            for x,v in g:
                width=9 if i==0 else xp(.5)-xp(0)
                pos=xp(x)+(j-1)*11 if i==0 else xp(x)
                h=max(.7,74*v/ymax)
                rect(pos,base-h,width-.25,h,(TEAL,RED)[j])
        if threshold is not None:line(xp(threshold),base-79,xp(threshold),base,INK,1.8,'4 3')
        for v in xt:txt(xp(v),base+18,f'{v:g}',13,SUB,False,'middle')
    txt(965,704,'Exact spikes for MINMARG. Continuous scores use 0.5-wide bins.',14,SUB)
    rect(30,730,1600,445,WHITE,10)
    label(54,773,'C','CUDA graph serving at an 8K prefix')
    for x,k,d in [(836,'A-precast',''),(1025,'FIFO-32','4 3'),(1180,'SPANCONF-32',''),(1394,'CONTGATE-32','6 4')]:
        if k=='FIFO-32':
            line(x,768,x+28,768,SUB,3,d);point(x+14,768,SUB,4);txt(x+37,773,k,15,INK,True)
        else:key(x,773,k,d)
    txt(54,806,'32 greedy steps per replay  ·  rates pooled by tokens  ·  maximum live allocation across seeds  ·  logarithmic vertical axes',16,SUB)
    for i,(metric,title,ticks,lo,hi) in enumerate([
        ('tok_s','Throughput  /  tokens per second',[3000,10000,30000,100000,300000,600000],1900,850000),
        ('tok_J','Board efficiency  /  tokens per joule',[50,100,300,1000,3000,10000],28,17000),
        ('MiB','Peak CUDA memory  /  MiB',[16,32,100,300,1000,4000],12,6000)]):
        left=120+i*520;right=left+401
        if i:line(left-95,837,left-95,1148)
        txt(left-53,851,title,18,INK,True)
        def my(v):return 1076-196*(log10(v)-log10(lo))/(log10(hi)-log10(lo))
        def mx(j):return left+j*(right-left)/4
        for tick in ticks:
            y=my(tick);line(left,y,right,y)
            txt(left-10,y+5,str(tick//1000)+'k' if tick>=1000 else str(tick),14,SUB,False,'end')
        for j,b in enumerate(BATCHES):txt(mx(j),1100,b,15,INK,True,'middle')
        for k,c,d,w,r in [('A-precast',RED,'',3,5),('FIFO-32',SUB,'5 4',4,7),
                            ('SPANCONF-32',TEAL,'',3,4.5),('CONTGATE-32',BLUE,'6 4',2,2)]:
            values=[float(pooled[b,k][metric]) for b in BATCHES]
            xy=[(mx(j),my(v)) for j,v in enumerate(values)]
            path(xy,c,w,d)
            for x,y in xy:point(x,y,c,r,c if k=='CONTGATE-32' else WHITE,2)
        txt((left+right)/2,1124,'Batch size',14,SUB,False,'middle')
        a=float(pooled[128,'A-precast'][metric]);s=float(pooled[128,'SPANCONF-32'][metric])
        note=f'{s/a:.1f}× at B = 128' if i!=2 else f'{s:.1f} vs {a:,.1f} MiB at B = 128'
        txt((left+right)/2,1155,'Span / A     '+note,16,TEAL,True,'middle')
    txt(44,1212,'Board joules use NVML integration over synchronized active intervals. CPU power, prefill and resets are excluded.',16,SUB)
    txt(1610,1212,'SPANCONF-256K   /   256K',16,INK,True,'end')
    add('</g></svg>')
    return ('\n'.join(svg)+'\n').encode()

if __name__=='__main__':Path('SPAN_CONFIDENCE_256K.svg').write_bytes(render())
