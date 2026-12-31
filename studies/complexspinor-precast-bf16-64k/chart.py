"""Standalone vector figure. Axes and data labels are derived from the same audited rows."""
import math
from html import escape

INK='#122a40'
SUB='#466079'
COL=dict(A='#43546b',Ap='#236cc3',unfused='#947243',fused='#9a53ac',np='#007a68',cp2='#df5e28',C='#4b578d',nl5='#007a68',cal='#df5e28')
LABEL=dict(A='A',Ap='A precast',unfused='NL5 unfused',fused='NL5 fused',np='NL5 precast',cp2='cal2 precast',C='C precast',nl5='NL5 precast',cal='cal2 precast')
DASH=dict(A='7 5',unfused='3 5',fused='8 4',C='4 4',cp2='2 5',cal='6 4')

def draw(arena,scale):
    buf=['<svg xmlns="http://www.w3.org/2000/svg" width="1480" height="1110" viewBox="0 0 1480 1110" role="img" aria-labelledby="title desc">',
        '<title id="title">ComplexSpinor precast BF16 · Cached decoding and retrieval on RTX 3080 Laptop</title>',
        '<desc id="desc">Three-seed serving rates and NVML efficiency by batch, plus exact retrieval accuracy and peak allocated GPU memory from two to sixty-four KiB.</desc>',
        '<rect width="1480" height="1110" fill="#fff"/>','<g font-family="DejaVu Sans, sans-serif">']
    def text(x,y,s,sz=16,color=INK,wt=400,anchor='start'):
        buf.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{sz}" font-weight="{wt}" text-anchor="{anchor}">{escape(str(s))}</text>')
    def line(x1,y1,x2,y2,color='#d9e2ea',width=1,dash='none'):
        buf.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    def mark(x,y,k):
        col=COL[k]
        if k in ['cp2','cal','Ap']:
            buf.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.9" fill="{col}" stroke="white" stroke-width="1"/>')
        elif k=='C':
            buf.append(f'<rect x="{x-8:.2f}" y="{y-8:.2f}" width="16" height="16" fill="white" stroke="{col}" stroke-width="2.4"/>')
        elif k in ['A','unfused']:
            buf.append(f'<rect x="{x-5:.2f}" y="{y-5:.2f}" width="10" height="10" fill="white" stroke="{col}" stroke-width="2.4"/>')
        else:
            buf.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.5" fill="white" stroke="{col}" stroke-width="3"/>')
    def legend(x,y,ks):
        for k in ks:
            line(x,y,x+34,y,COL[k],3,DASH.get(k,'none'))
            mark(x+17,y,k)
            text(x+43,y+5,LABEL[k],15,INK,500)
            x+=57+len(LABEL[k])*8.5
    def pane(x,y,title,units,rows,arms,field,steps,xticks,ys,low,high,log):
        w,h=558,265
        text(x-6,y-30,title,21,INK,700)
        text(x+w,y-30,units,15,SUB,400,'end')
        def X(n):
            return x+w*steps.index(n)/(len(steps)-1)
        fn=math.log if log else float
        def Y(v):
            return y+h*(fn(high)-fn(v))/(fn(high)-fn(low))
        if rows is scale:
            mid=(X(8)+X(16))/2
            buf.append(f'<rect x="{mid}" y="{y}" width="{x+w-mid}" height="{h}" fill="#f0f6fb"/>')
            line(mid,y,mid,y+h,'#9ab1c6',1.2,'5 4')
        for val,label in ys:
            yy=Y(val)
            line(x,yy,x+w,yy)
            text(x-14,yy+5,label,15,SUB,400,'end')
        for n,lab in zip(steps,xticks):
            xx=X(n)
            line(xx,y+h,xx,y+h+6,SUB)
            text(xx,y+h+26,lab,15,SUB,400,'middle')
        line(x,y+h,x+w,y+h,'#8ba1b5')
        paths={}
        def style(k):
            return 'Ap' if k=='A' and rows is scale else k
        for k in arms:
            pts=[]
            for n in steps:
                data=rows[k,n]
                v=float(data[field]) if field!='accuracy' else 100*int(data['hits'])/int(data['total'])
                if not low<=v<=high:
                    raise ValueError((k,n,v,field))
                pts.append((X(n),Y(v),v))
            paths[k]=pts
            for i,((u,v,_),(a,b,_)) in enumerate(zip(pts,pts[1:])):
                if field=='accuracy' and steps[i]==8:
                    continue  # The number of suites and prompt distribution both change.
                line(u,v,a,b,COL[style(k)],3.1,DASH.get(style(k),'none'))
        for k in arms:
            for n,(xx,yy,val) in zip(steps,paths[k]):
                tick=f'{n}K' if rows is scale else f'B = {n}'
                buf.append('<g><title>'+escape(f'{LABEL[style(k)]} · {tick} · {val:,.3f}')+'</title>')
                mark(xx,yy,style(k))
                buf.append('</g>')
        if field=='accuracy':
            for k,offset in [('nl5',19),('cal',-13)]:
                xx,yy,val=paths[k][-1]
                text(xx-11,yy+offset,f'{val:.2f}%',15,COL[k],700,'end')
            text(x+14,y+h-22,'A and C · 0 hits at every length',14,SUB,500)
        if field=='MiB':
            for k,dx,dy in [('A',-105,22),('nl5',-10,-35)]:
                xx,yy,val=paths[k][-1]
                text(xx+dx,yy+dy,f'{LABEL[style(k)]} · {val:.2f} MiB',15,COL[style(k)],700,'end')
    top=['A','Ap','unfused','fused','np','cp2']
    bot=['C','A','nl5','cal']
    text(54,50,'NL5 precast',17,COL['np'],700)
    text(54,94,'Cached decoding and continuous retrieval',35,INK,700)
    text(1420,56,'RTX 3080 Laptop  /  SM 86',16,SUB,500,'end')
    text(1420,86,'BF16  ·  three paired seeds',16,SUB,400,'end')
    line(54,120,1425,120,INK,2)
    text(54,161,'A    Serving at an 8K prefix',23,INK,700)
    legend(495,154,top)
    b=[1,8,32,64,128]
    pane(129,243,'Throughput','tok/s   ·   log scale',arena,top,'tok_s',b,b,
        [(1000,'1k'),(3000,'3k'),(10000,'10k'),(30000,'30k'),(100000,'100k'),(300000,'300k')],950,560000,True)
    pane(837,243,'Energy efficiency','tok/J   ·   log scale',arena,top,'energy_tok_per_j',b,b,
        [(30,'30'),(100,'100'),(300,'300'),(1000,'1k'),(3000,'3k'),(10000,'10k')],18,10500,True)
    text(738,566,'Batch size   ·   32 greedy steps per replay   ·   pooled active time and energy',16,SUB,400,'middle')
    line(54,596,1425,596,INK,2)
    text(54,637,'B    Continuous context',23,INK,700)
    text(425,637,'All arms precast',16,SUB,400)
    legend(685,630,['Ap','C','nl5','cal'])
    ticks=[2,4,8,16,32,64]
    labs=[str(n)+'K' for n in ticks]
    pane(129,710,'Exact retrieval','pooled hits   ·   %',scale,bot,'accuracy',ticks,labs,
        [(k,str(k)) for k in range(0,101,20)],-3,103,False)
    pane(837,710,'Peak allocation','B = 1   ·   MiB   ·   log scale',scale,bot,'MiB',ticks,labs,
        [(20,'20'),(40,'40'),(100,'100'),(200,'200'),(400,'400'),(800,'800')],12,1050,True)
    text(738,1033,'Prompt bytes   ·   shading marks the six-suite stress set including four hops',16,SUB,400,'middle')
    line(54,1053,1425,1053)
    text(54,1086,'The 2-8K archive has five suites. The 16-64K set uses fresh prompts. No calibration recipe qualified. cal2 is diagnostic.',16,SUB)
    text(1420,1086,'Precast   /   64K',15,INK,700,'end')
    buf.append('</g></svg>')
    return ('\n'.join(buf)+'\n').encode()
