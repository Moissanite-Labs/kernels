"""Fresh joint phase fits inherited from the prior long-context scaling study. Attach the trained cartridge to saved histories in reduce.py."""
import gc
import torch
import stimuli
from models import train, sdpa_kernel, SDPBackend

def sample(net):
    grid = torch.from_numpy(stimuli.phase_grid(4096)).long().cuda()
    cache = net.allocate(256,4096)
    net(grid[:,:1],cache)
    x = grid[:,1:2]
    stream = []
    for pos in range(1,4096):
        x = net.head(net(x,cache,pos)).argmax(-1)
        stream.append(x)
        if pos % 256 == 0:
            if not (torch.cat(stream,1)==grid[:,2:pos+2]).all(1).any().item():
                break
    answer = torch.cat(stream,1)
    exact = (answer==grid[:,2:answer.size(1)+2]).all(1)
    return dict(generated=len(stream), exact=int(exact.sum()),
                rollout=answer.byte().cpu().numpy().tobytes().hex())

def run(name, plan, board):
    seed=int(name[1:])
    data=stimuli.joint(seed,plan['joint_steps'])
    rows={k:torch.from_numpy(v).long().cuda() for k,v in data.items()}
    order=['ACR','CRA','RAC'][plan['seeds'].index(seed)]
    out={}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for arm in order:
            print('joint',seed,arm)
            net,info=train(seed,arm,rows,plan,board,arm,True)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                info.update(sample(net))
            print('phase',arm,info['exact'])
            out[arm]=info
            del net
            gc.collect()
            torch.cuda.empty_cache()
    return dict(seed=seed,data={k:stimuli.pin(v) for k,v in data.items()},arms=out)
