from engine55 import *
from design48 import REL
def supervision(data,k):
    truth=[];targets=[];intent=[]
    for a,b,s in data:
        ws=[s[l:r] for l,r in spans(s)]
        tags=[0 if not a else 1 if w in (a,b) else 2+REL.index(w) if w in REL else 0 for w in ws]
        targets.append(tags+[-100]*(k-len(ws)))
        truth.append(1+(max(tags)-2)*k*k+ws.index(a)*k+ws.index(b) if b else 0)
        intent.append(1 if b else 2 if a else 0)
    return cuda(truth),cuda(targets),cuda(intent)
def optimize(net,n,epochs,lr,lossfn):
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    for epoch in range(epochs):
        for ix in torch.randperm(n,device='cuda').split(128):
            loss=lossfn(ix)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    print(type(net).__name__,'final batch loss',loss.detach().item())
    net.eval()
