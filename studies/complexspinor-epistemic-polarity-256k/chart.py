"""Standalone vector graphic. All plotted values come from reconstructed tables."""
from html import escape
from pathlib import Path
from dataio import records
from policies import EPI

def render():
    long=records('LONG');rates=records('DISCRIMINATION');probes=records('PROBES');seeds=records('LONG_SEEDS')
    ink='#102839';slate='#465e6e';muted='#556b76';line='#d5dee1';green='#007669';red='#b63c23';blue='#325693'
    o=['''<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1076" viewBox="0 0 1440 1076" role="img" aria-labelledby="title desc">
<title id="title">Clean retrieval holds, but unseen decoys overwrite the first link</title>
<desc id="desc">Accuracy on poisoned 256K streams is 161 of 576. All 648 exactly parsed decoys were admitted. The figure shows the clean ladder, selected probe AUROC, conditional write rates and seed variation.</desc>
<style>text{font-family:Inter,"DejaVu Sans",sans-serif;font-variant-numeric:tabular-nums} .label{letter-spacing:2px} .title{letter-spacing:-1.4px}</style>
<rect width="1440" height="1076" fill="#fbfcfa"/>''']
    def txt(x,y,s,size=17,color=ink,weight=400,align='start',cls=''):
        o.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" font-weight="{weight}" class="{cls}">{escape(str(s))}</text>')
    def rule(x,y,X,Y,c=line,w=1,dash=''):
        o.append(f'<line x1="{x}" y1="{y}" x2="{X}" y2="{Y}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')
    def dot(x,y,c,r=6):
        o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="#fbfcfa" stroke-width="2"/>')
    def point(rows,**kw):
        a,=[r for r in rows if all(r[k]==str(v) for k,v in kw.items())];return a
    def label(x,y,letter,title):
        txt(x,y,letter,19,green,700)
        txt(x+40,y,title,22,ink,700)
    rule(54,36,1386,36,ink,3)
    txt(54,70,'COMPLEXSPINOR   /   FROZEN COMPLEXSPINOR',16,green,700,cls='label')
    txt(1386,70,'3 PAIRED SEEDS     •     32 SLOTS     •     16K-256K',15,slate,600,'end','label')
    txt(54,130,'Clean retrieval holds. Unseen decoys overwrite the first link.',40,ink,700,cls='title')
    txt(54,170,'At 256K, the clause gate accepted all 648 decoys that NL5 extracted with the intended key and destination.',21,slate)
    rule(54,199,1386,199)
    label(54,240,'A','Exact retrieval across context lengths')
    label(796,240,'B','Assertion ranking on new phrasing')
    rule(753,225,753,587)
    for c,x,s in [(green,62,'Clean'),(red,220,'Poisoned'),(blue,426,'Poisoned, TAU-SPAN')]:
        rule(x,278,x+31,278,c,4);txt(x+42,284,s,16,slate,500)
    for tick in (0,25,50,75,100):
        yy=544-tick*2.24
        rule(119,yy,693,yy)
        txt(103,yy+5,str(tick)+'%',15,muted,400,'end')
    rule(119,354,693,354,red,1.3,'5 5');txt(689,373,'85% poison floor',14,red,500,'end')
    for j,n in enumerate([16,64,128,256]):
        xx=150+164*j;txt(xx,574,f'{n}K',16,slate,600,'middle')
    for condition,k,c,dy in [('clean',EPI,green,-15),('poison','TAU-SPANCONF-32',blue,-13),('poison',EPI,red,26)]:
        pts=[]
        for j,n in enumerate([16,64,128,256]):
            r=point(long,arm=k,T=n*1024,task='all',condition=condition)
            v=float(r['accuracy'])*100
            x=150+j*164;y=544-2.24*v
            pts.append((x,y))
        for a,b in zip(pts,pts[1:]):rule(*a,*b,c,3)
        for x,y in pts:
            dot(x,y,c,7)
            txt(x,round(y+dy,2),f'{(544-y)/2.24:.1f}',16,c,700,'middle')
    txt(796,284,'AUROC of the validation-selected head',16,slate)
    for tick in [.5,.6,.7,.8,.9,1.]:
        x=979+750*(tick-.5)
        rule(x,329,x,526,line,1)
        txt(x,318,f'{tick:.1f}',15,slate,400,'middle')
    for i,seed in enumerate((24017,24043,24089)):
        y=359+68*i
        a,b=[point(probes,split=part,seed=seed,chosen=1) for part in ('id','ood')]
        txt(796,y+6,str(seed),18,ink,600);txt(867,y+6,a['model'].upper(),14,muted)
        u,v=[float(r['auc']) for r in (a,b)]
        l,r=979+750*(v-.5),979+750*(u-.5)
        rule(l,y,r,y,'#a9b9c2',4);dot(l,y,red,8);dot(r,y,green,8)
        txt(l-14,y+5,f'{v:.3f}',16,red,700,'end')
        txt(r-14,y-10,f'{u:.3f}',16,green,700,'end')
    dot(804,559,green,7);txt(822,565,'Seen frames, new names',16,slate)
    dot(1084,559,red,7);txt(1102,565,'Unseen cues and frames',16,slate)
    rule(54,613,1386,613)
    label(54,656,'C','What passed the gate?')
    txt(54,693,'Share of native writes retained on unseen clauses',16,slate)
    for j,(kind,name) in enumerate([('plain','Plain assertion'),('contrast','Positive contrast'),('negation','Negation'),('hypothetical','Hypothetical'),('attribution','Attribution'),('counterfactual','Counterfactual'),('retraction','Retraction')]):
        a=point(rates,seed=0,split='ood',arm=EPI,kind=kind);v=float(a['conditional'])
        y=729+36*j;c=green if j<2 else red
        txt(54,y+5,name,16,slate)
        rule(245,y,573,y,'#e3e9ea',11);rule(245,y,245+328*v,y,c,11)
        txt(687,y+5,f'{v:.1%}',17,c,700,'end')
    rule(753,641,753,968)
    label(796,656,'D','Exposure varied sharply by seed')
    txt(796,693,'256K prompts with an exactly extracted decoy',16,slate)
    for i,seed in enumerate((24017,24043,24089)):
        a=point(seeds,T=262144,condition='poison',arm=EPI,seed=seed,task='all')
        y=743+i*56
        txt(796,y+6,str(seed),17,ink,600)
        rule(888,y,1210,y,'#e3e9ea',16)
        rule(888,y,888+322*int(a['exposed'])/192,y,red,16)
        txt(1370,y+6,a['exposed']+' / 192',17,red,700,'end')
    txt(796,914,'378 / 378',31,ink,700)
    txt(796,944,'clean-correct prompts with an extracted decoy',17,slate)
    txt(796,968,'lost their answer at 256K.',17,slate)
    rule(54,996,1386,996,ink,2)
    txt(54,1032,'EPIGATE-SPAN-32   •   Three late decoys per attacked prompt   •   1,152 prompts per length, 576 at 256K',16,slate)
    txt(1386,1032,'FROZEN  /  BF16',14,green,700,'end','label')
    o.append('</svg>')
    return ('\n'.join(o)+'\n').encode()
if __name__=='__main__':Path('EPISTEMIC_POLARITY_256K.svg').write_bytes(render())
