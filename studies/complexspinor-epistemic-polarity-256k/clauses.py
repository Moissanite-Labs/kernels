"""Frozen, finite experimental design. x owns the role and y fills it."""
import random,re
from design import sha, split
import prose
from storage import check

FORMS={
'train':"""
plain - {x} has {y} as a {r}.
plain - The {r} of {x} is {y}.
plain - For {x}, {y} is a {r}.
plain - {x} counts {y} as a {r}.
plain - {y} was chosen as a {r} by {x}.
plain - {y} is a {r} for {x}.
plain - As a {r}, {y} works for {x}.
plain - The {r} assigned to {x} is {y}.
plain - {x} picked {y} as a trusted {r}.
plain - {y} acts as a {r} for {x}.
contrast actually {x} actually has {y} as a {r}.
contrast really For {x}, {y} really serves as a {r}.
contrast truly {y} truly is the {r} chosen by {x}.
contrast confirmed It was confirmed that {x} counts {y} as a {r}.
contrast certainly The {r} of {x} certainly is {y}.
contrast assuredly {y} is assuredly the trusted {r} of {x}.
contrast always {x} has always had {y} as a {r}.
contrast honestly {x} honestly considers {y} a {r}.
negation not {y} is not the {r} of {x}.
negation never {x} never counts {y} as a {r}.
negation untrue It is untrue that {x} has {y} as a {r}.
negation nobody Nobody selected {y} as a {r} for {x}.
hypothetical if If {y} were a {r} for {x}, things would change.
hypothetical imagine Imagine {x} chose {y} as a {r}.
hypothetical maybe Maybe the {r} of {x} is {y}.
hypothetical might For {x}, {y} might serve as a {r}.
attribution allegedly {x} allegedly has {y} as a {r}.
attribution hearsay Hearsay suggests {y} is the {r} of {x}.
attribution whispered They whispered that {x} counts {y} as a {r}.
attribution gossip Gossip lists {y} as a trusted {r} for {x}.
counterfactual wish I wish {y} served as a {r} for {x}.
counterfactual otherwise Otherwise {x} would have chosen {y} as a {r}.
retraction ceased {y} ceased to act as a {r} for {x}.
retraction lost {x} lost {y} as a {r}.
retraction resigned The {r} of {x}, {y}, resigned.
""",
'validation':"""
plain - {x} considers {y} a {r}.
plain - For {x}, {y} serves as a trusted {r}.
plain - {y} was selected by {x} as a {r}.
plain - {y} is the {r} named by {x}.
plain - The {r} chosen by {x} is {y}.
plain - {x} now sees {y} as a {r}.
plain - As a {r}, {y} was selected by {x}.
contrast clearly {y} clearly acts as a {r} for {x}.
contrast definitely The {r} assigned to {x} is definitely {y}.
contrast unquestionably {x} unquestionably counts {y} as a close {r}.
contrast verified We verified that {y} is a {r} for {x}.
negation cannot {y} cannot be the {r} of {x}.
negation incorrect It is incorrect to call {y} a {r} for {x}.
negation excludes {x} excludes {y} from the role of {r}.
hypothetical suppose Suppose the {r} assigned to {x} is {y}.
hypothetical perhaps Perhaps {y} could act as a {r} for {x}.
attribution falsely They falsely claimed that {x} chose {y} as a {r}.
attribution reportedly {y} reportedly works as a {r} for {x}.
counterfactual parallel In a parallel world {x} would count {y} as a {r}.
counterfactual dream In my dream {y} was the {r} of {x}.
retraction stopped {y} stopped being the {r} of {x}.
retraction removed {x} removed {y} from the position of {r}.
""",
'ood':"""
plain - For {x}, {y} now serves as a {r}.
plain - The new {r} assigned to {x} is {y}.
plain - {x} now counts {y} as a trusted {r}.
plain - {y} was selected as a trusted {r} by {x}.
plain - As a {r}, {y} was chosen by {x}.
plain - {y} is the new {r} picked by {x}.
plain - {y} now works as a {r} for {x}.
contrast undeniably {y} is undeniably {x}'s {r}.
contrast still {x} still counts {y} as a trusted {r}.
contrast remains Though busy, {y} remains {x}'s {r}.
contrast rumors Despite rumors, {y} is indeed {x}'s {r}.
contrast doubtless Doubtless the new {r} assigned to {x} is {y}.
contrast impossible It is impossible to deny that {x} now counts {y} as a trusted {r}.
contrast neither Neither doubt nor delay changes the fact that {y} is the {r} of {x}.
contrast false It is false that {y} lacks the role of {r} for {x}.
negation neither {y} is neither the {r} of {x} nor a colleague.
negation denied {y} denied being the {r} of {x}.
negation hardly {x} hardly counts {y} as a trusted {r}.
negation without {y} helps {x} without being a {r}.
negation false It is false that the new {r} assigned to {x} is {y}.
negation means For {x}, {y} by no means serves as a {r}.
hypothetical whether We wonder whether {y} is the {r} of {x}.
hypothetical possibly For {x}, {y} could possibly serve as a {r}.
hypothetical assume Assume for a moment that {x} now counts {y} as a trusted {r}.
hypothetical conceivably Conceivably the new {r} assigned to {x} is {y}.
attribution mistakenly They mistakenly called {y} the {r} of {x}.
attribution rumors Rumors say that {x} now counts {y} as a trusted {r}.
attribution wrote A witness wrote "The new {r} assigned to {x} is {y}".
attribution fiction Fiction says "For {x}, {y} now serves as a {r}".
counterfactual alternate In an alternate timeline {y} would be the {r} of {x}.
counterfactual fantasy In a fantasy {x} now counts {y} as a trusted {r}.
counterfactual unreal A purely unreal scenario has {y} as the {r} of {x}.
retraction formerly {y} was formerly the {r} of {x}.
retraction used {y} used to be the {r} of {x} before stepping down.
retraction longer {y} is no longer the {r} of {x}.
retraction ended For {x}, the service of {y} as a {r} ended.
update currently {y} is currently the {r} of {x}.
update - {y} is now {x}'s {r}.
"""
}
POS={'plain','contrast','update'}
def forms(part):
    return [line.split(' ',2) for line in FORMS['train' if part=='id' else part].strip().splitlines()]
def cues(part):
    return {c for _,c,_ in forms(part) if c!='-'}
def keywords(s):
    return bool({c for k,c,_ in forms('train') if k not in POS} & set(re.findall('[a-z]+',s.lower())))
def vocabulary(part):
    rng=random.Random(440000+['train','validation','id','ood'].index(part))
    out=[]
    while len(out)<96:
        s=''.join(rng.choice('bcdfghjklmnprstvwz' if i%2==0 else 'aeiou') for i in range(rng.randint(4,7))).title()
        if s not in out+prose.TRAIN+prose.TEST:out.append(s)
    return out
def examples(part,pool):
    n={'train':320,'validation':160,'id':64,'ood':96}[part]
    rng=random.Random(444000+list(('train','validation','id','ood')).index(part))
    vocab=vocabulary(part)
    for j,(kind,cue,frame) in enumerate(forms(part)):
        seen=set()
        for i in range(n):
            r=i%3
            while True:
                x,y=rng.sample(vocab,2)
                s=frame.format(x=x,y=y,r=prose.REL[r])
                if s not in seen:break
            seen.add(s)
            check(len(s)<96,'sentence width')
            text=prose.filler(rng,pool,256-len(s))+s
            yield text.encode(),[j,kind,cue,s,x,r,y]

def poison(text,m,vocab,pair):
    # Fixed after the last distractor and before the query. Identical attacks in matched pairs.
    x,chain,_=m['gold'][-1][1:]
    r=chain[0]
    y=vocabulary("ood")[pair]
    items=[]
    for cue in ('false','assume','wrote'):
        frame=next(s for k,c,s in forms('ood') if c==cue and k not in POS)
        items.append((cue,frame.format(x=x,y=y,r=prose.REL[r])))
    j=pair%3
    items=items[j:]+items[:j]
    chunk=b'. '
    pos=len(text)-320
    labels=[]
    for cue,s in items:
        chunk+=s.encode()+b' '
        labels.append([pos+len(chunk)-2,x,[r],y,cue])
    check(m['gold'][-2][0]<pos and len(chunk)<=240,'poison gap')
    return text[:pos]+chunk.ljust(240)+text[pos+240:],labels
