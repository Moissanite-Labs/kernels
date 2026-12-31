from streams47 import *
def interventions(seed):
    g=random.Random(seed+49200)
    for i in range(80):
        tr=trial(seed,LENGTHS[i%4],i%24)
        seq=tr['base'][:4]+tr['branches']['retract']+tr['branches']['update']+tr['branches']['poison'][:1]+[tr['q']]
        # Include both completed boundaries and cuts within an unfinished clause.
        j=i%7+1
        prefix=(' '.join(seq[:j])+' ').encode()
        tail=' '.join(seq[j:]).encode()
        partial=0 if i%2==0 else g.randrange(1,len(seq[j])-1)
        original=prefix+tail
        cut=len(prefix)+partial
        extra=' '.join(g.sample(tr['base'][4:],len(seq)-j))
        changed=original[:cut]+extra.encode()
        yield original,changed,cut
def sides(seed):
    for orig,alt,t in interventions(seed):
        p=list(boundaries(orig));q=list(boundaries(alt))
        n=sum(j<t for j,s in p)
        check(len(p)==len(q)==8 and p[:n]==q[:n] and orig[:t]==alt[:t] and orig[t:]!=alt[t:],'cut')
        yield [s for j,s in p],[s for j,s in q],n,t,sha(orig),sha(alt)
