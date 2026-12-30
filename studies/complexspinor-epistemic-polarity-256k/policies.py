"""Policy counterfactuals on the pre-veto trace of a frozen native detector."""
from clauses import keywords
ARMS=['FIFO-32','FIFO-128','SPANCONF-32','TAU-SPANCONF-32','EPIGATE-32','EPIGATE-SPAN-32','KEYWORDS-32']
EPI=ARMS[5]

def keep(arm,tau,threshold,y,score,logit,sentence):
    if not y:return True
    if arm.startswith('TAU'):return score>=tau
    if arm.startswith('EPI'):return logit>=threshold
    if arm.startswith('KEY'):return not keywords(sentence)
    return True

def select(events,k,delta,text):
    out=[]
    for j,a,r,y,s,slot,l in events:
        sent=''
        if k=='KEYWORDS-32' and y:
            start=max(text.rfind(bytes([z]),0,j) for z in b'.?!\n')+1
            sent=text[start:j+1].decode()
        if keep(k,delta['tau'],delta['threshold'],y,s,l,sent):out.append([j,a,r,y,s,slot])
    return out
