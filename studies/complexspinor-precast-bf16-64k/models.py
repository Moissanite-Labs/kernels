"""Paired byte models. Run through guard.sh, one worker at a time."""
import gc
import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kernel_scan import dilated_scan, ring_step, continued
import stimuli


def require(value, message):
    if not value:
        raise RuntimeError(message)


class Block(nn.Module):
    def __init__(self, arm, index, ds):
        super().__init__()
        self.hybrid = arm == 'H' and index == 1
        self.attn = arm == 'A' or self.hybrid
        self.real = arm == 'R'
        self.ds = tuple(ds)
        self.pre = nn.LayerNorm(256)
        self.qkv = nn.Linear(256, 768)
        self.mix = nn.Linear(256, 256)
        self.mid = nn.LayerNorm(256)
        self.up = nn.Linear(256, 512)
        self.down = nn.Linear(512, 256)

    def allocate(self, b, limit):
        def kv(heads, capacity):
            return torch.empty(2, b, heads, capacity, 64, dtype=torch.bfloat16, device='cuda')
        if self.hybrid:
            return (kv(3, 256), kv(1, limit))
        if self.attn:
            return (kv(4, limit),)
        return (torch.zeros(b, 256, max(self.ds), device='cuda'),)

    @staticmethod
    def attend(q, k, v, buf, pos, local):
        b, h, t, _ = q.shape
        start = pos % 256 if local else pos
        if buf is not None:
            n = 1 + (t-1) % 256 if local else t
            buf[0, :, :, start:start+n].copy_(k[:, :, -n:])
            buf[1, :, :, start:start+n].copy_(v[:, :, -n:])
        if pos:
            require(t == 1 and buf is not None, 'non-incremental decode')
            k, v = buf[:, :, :, :start+1].unbind()
            return F.scaled_dot_product_attention(q, k, v, is_causal=False)
        if local and t > 256:
            def split(a):
                if t % 256:
                    a = F.pad(a, (0, 0, 0, 256 - t % 256))
                return a.transpose(1, 2).reshape(-1, 256, h, 64).transpose(1, 2)
            y = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=True)
            return y.transpose(1, 2).reshape(b, -1, h, 64)[:, :t].transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def attention(self, packed, rot, cache, pos):
        b, t, _ = packed.shape
        q, k, v = packed.view(b, t, 3, 4, 64).permute(2, 0, 3, 1, 4).unbind()
        heads = 3 if self.hybrid else 4
        pairs = packed[..., :512].view(b, t, 2, 4, 32, 2)[:, :, :, :heads].float()
        rotated = torch.view_as_complex(pairs) * rot
        qr, kr = torch.view_as_real(rotated).flatten(-2).bfloat16().permute(2, 0, 3, 1, 4).unbind()
        y = self.attend(qr, kr, v[:, :heads], None if cache is None else cache[0], pos, self.hybrid)
        if self.hybrid:
            global_out = self.attend(q[:, 3:], k[:, 3:], v[:, 3:],
                                     None if cache is None else cache[1], pos, False)
            y = torch.cat((y, global_out), dim=1)
        return y.transpose(1, 2).reshape(b, t, 256)

    def recurrent(self, packed, cache, pos):
        q, k, v = packed.float().chunk(3, -1)
        if self.real:
            w = .999 * torch.sigmoid(1 + k)
        else:
            rho = .999 * torch.sigmoid(1 + k[..., 0::2])
            theta = math.pi * torch.tanh(k[..., 1::2])
            w = torch.stack((rho * theta.cos(), rho * theta.sin()), dim=-1).flatten(-2)
        if pos and packed.size(1)==1:
            z = ring_step(v[:, 0].contiguous(), w[:, 0].contiguous(),
                          cache[0], pos, self.ds, self.real)[:, None]
        else:
            vv,ww=v.transpose(1,2).contiguous(),w.transpose(1,2).contiguous()
            history = (continued(vv,ww,cache[0],pos,self.ds) if pos else
                       dilated_scan(vv,ww,self.ds,self.real))
            z = history.transpose(1, 2)
            if cache is not None:
                t = history.size(-1)
                for i, d in enumerate(self.ds):
                    n = min(t, d)
                    sl = slice(128*i, 128*(i+1))
                    cache[0][:, sl, :n].copy_(history[:, sl, -n:].roll(t % d, -1))
        return F.silu(q) * z

    def forward(self, x, rot, cache, pos):
        packed = self.qkv(self.pre(x))
        mixer = self.attention if self.attn else self.recurrent
        x = x + self.mix(mixer(packed, rot, cache, pos) if self.attn else mixer(packed, cache, pos))
        return x + self.down(F.silu(self.up(self.mid(x))))


class Model(nn.Module):
    def __init__(self, arm, banks):
        super().__init__()
        self.emb = nn.Embedding(256, 256)
        self.layers = nn.ModuleList(Block(arm, i, ds) for i, ds in enumerate(banks))
        self.norm = nn.LayerNorm(256)
        self.head = nn.Linear(256, 256)
        angles = torch.outer(torch.arange(8192+32), 10000. ** (-torch.arange(32)/32.))
        self.register_buffer('rope', torch.polar(torch.ones_like(angles), angles)[:, None, None, :])

    def allocate(self, b, limit):
        return [layer.allocate(b, limit) for layer in self.layers]

    def forward(self, ids, cache=None, pos=0):
        x = self.emb(ids)
        rot = self.rope[pos:pos+ids.size(1)]
        for i, layer in enumerate(self.layers):
            x = layer(x, rot, None if cache is None else cache[i], pos)
        return self.norm(x)


def dataset(plan):
    if 'WIKITEXT2_DIR' in os.environ:
        roots = [Path(os.environ['WIKITEXT2_DIR'])]
    else:
        hub = Path.home()/'.cache/huggingface/hub'
        roots = sorted(hub.glob('datasets--*--wikitext/snapshots/*/wikitext-2-raw-v1'))
    splits = {}
    for split, expected in plan['parquet_sha256'].items():
        for root in roots:
            file = root / (split + '-00000-of-00001.parquet')
            if file.exists() and hashlib.sha256(file.read_bytes()).hexdigest() == expected:
                lines = pq.read_table(file, columns=['text']).column(0).to_pylist()
                splits[split] = '\n'.join(s for s in lines if s.strip()).encode()
                break
        require(split in splits, 'missing pinned parquet ' + split)
    return splits


def digest(net):
    h = hashlib.sha256()
    for a in net.parameters():
        h.update(a.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def project(net, h, y, predictions=False):
    losses, preds = [], []
    for x, target in zip(h.reshape(-1, 256).split(1024), y.reshape(-1).split(1024)):
        logits = net.head(x).float()
        losses.append(F.cross_entropy(logits, target, reduction='none'))
        if predictions:
            preds.append(logits.argmax(-1))
    ce = torch.cat(losses).view_as(y)
    return (ce, torch.cat(preds).view_as(y)) if predictions else ce


def train(seed, arm, rows, plan, board, key, joint):
    def initialize():
        torch.manual_seed(seed)
        net = Model(arm, plan['banks']).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01, fused=True)
        return net, opt

    steps = plan['joint_steps' if joint else 'wiki_steps']
    batches = {k: v.chunk(steps) for k, v in rows.items() if k not in ('validation', 'test')}

    def updates(net, opt, n):
        losses = []
        for j in range(n):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if joint:
                    osc = batches['phase'][j]
                    h = net(torch.cat((osc[:, :-1], batches['needle'][j])))
                    loss = (project(net, h[:32], osc[:, 1:]).mean()
                            + project(net, h[32:, -8:], batches['answers'][j]).mean())
                else:
                    x = batches['train'][j]
                    loss = project(net, net(x[:, :-1]), x[:, 1:]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            losses.append(loss.detach())
        return torch.stack(losses)

    updates(*initialize(), 6)
    gc.collect()
    net, opt = initialize()
    info = dict(initial=digest(net), params=sum(x.numel() for x in net.parameters()))
    require(info['params'] == plan['params'][arm], 'parameter count')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    losses = board.measure(key, steps*plan['tokens_per_step'], lambda: updates(net, opt, steps))
    info.update(peak=torch.cuda.max_memory_allocated(), losses=losses.tolist(), final=digest(net))
    require(torch.isfinite(losses).all().item(), 'nonfinite training loss')
    return net.eval(), info


def wiki_eval(net, rows, t):
    losses = []
    for x in rows.split(8192//t):
        ce = project(net, net(x[:, :-1]), x[:, 1:])
        losses.extend(ce.mean(1).tolist())
    return losses


def benchmark(net, test, t, meter, key):
    ids = test[:1, :t]
    cache = net.allocate(1, t+31)
    net(ids[:, :-1], cache)
    buffers = [a for layer in cache for a in layer]
    snapshots = [(a, a.clone()) for a in buffers if a.ndim == 3 or a.shape[-2] == 256]

    def reset():
        for state, initial in snapshots:
            state.copy_(initial)

    def block():
        x = ids[:, -1:]
        stream = []
        for pos in range(t-1, t+31):
            logits = net.head(net(x, cache, pos))
            if pos == t-1:
                first = logits
            x = logits.argmax(-1)
            stream.append(x)
        return first, torch.cat(stream, 1)

    full = net.head(net(ids)[:, -1:])
    first, decoded = block()
    _, again = meter.measure(key+'/decode', 32, block, reset)
    require(torch.equal(decoded, again), 'decode changed between repetitions')
    return dict(first=first[0, 0].float().tolist(), parallel=full[0, 0].float().tolist(),
                stream=decoded[0].tolist(), cache_bytes=[a.numel()*a.element_size() for a in buffers])


def synthetic_eval(net, seed, plan):
    grid = torch.from_numpy(stimuli.phase_grid(8192)).long().cuda()
    recall = []
    for t, d, x, y in stimuli.probes(seed, plan['lengths']):
        answer = []
        for part in torch.from_numpy(x).long().cuda().split(8192//t):
            answer.extend(net.head(net(part)[:, -1]).argmax(-1).tolist())
        recall.append(dict(t=t, d=d, prompts=stimuli.pin(x), targets=y.tolist(), pred=answer))
    # One causal pass yields all parallel prefixes. Ignore the ambiguous x1.
    teacher = []
    for row in grid:
        h = net(row[None, :-1])
        ce, pred = project(net, h[:, 1:], row[None, 2:], True)
        miss = (pred[0] != row[2:]).nonzero()
        teacher.append(dict(first=int(miss[0, 0])+2 if len(miss) else 8193,
                            means=[float(ce[:, :t-1].mean()) for t in plan['lengths']],
                            errors=[int((miss < t-1).sum()) for t in plan['lengths']]))
    print('parallel complete', [sum(r['first'] > t for r in teacher) for t in plan['lengths']])
    # Genuine cached free-running trajectory. Stop the batch only when all
    # trajectories have failed. Retain the first incorrect byte as a witness.
    cache = net.allocate(256, 4096)
    net(grid[:, :1], cache)
    x = grid[:, 1:2]
    stream = []
    for pos in range(1, 4096):
        x = net.head(net(x, cache, pos)).argmax(-1)
        stream.append(x)
        if pos % 256 == 0:
            live = (torch.cat(stream, 1) == grid[:, 2:pos+2]).all(1)
            if not live.any().item():
                break
    return dict(teacher=teacher, recall=recall, rollout=torch.cat(stream, 1).byte().cpu().numpy().tobytes().hex(),
                generated=len(stream))


def run(name, plan, board):
    joint = name.startswith('J')
    t = 128 if joint else int(name[1:])
    index = 4 if joint else plan['lengths'].index(t)
    output = []
    corpora = {} if joint else dataset(plan)
    sizes = {k: len(v) for k, v in corpora.items()}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for j, seed in enumerate(plan['seeds']):
            if joint and name != 'J' + str(seed):
                continue
            if joint:
                offsets, inputs = {}, stimuli.joint(seed, plan['joint_steps'])
            else:
                offsets, inputs = stimuli.wiki(seed, t, plan, sizes, corpora)
            pins = {k: stimuli.pin(x) for k, x in inputs.items()}
            rows = {k: torch.from_numpy(x).long().cuda() for k, x in inputs.items()}
            for i in range(4):
                arm = plan['arms'][(i+j+index) % 4]
                key = f'{name}/{seed}/{arm}'
                print('start', key)
                record = dict(t=t, seed=seed, arm=arm, data=pins, offsets=offsets, key=key)
                net = None
                try:
                    net, train_info = train(seed, arm, rows, plan, board, key, joint)
                    record.update(train_info)
                    print('trained', key, record['losses'][-1], round(record['peak']/2**20, 1))
                    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                        if joint:
                            record.update(synthetic_eval(net, seed, plan))
                        else:
                            record['valid'] = wiki_eval(net, rows['validation'], t)
                            record['test'] = wiki_eval(net, rows['test'], t)
                            record['decode'] = benchmark(net, rows['test'], t, board, key)
                            print('test', key, sum(record['test'])/64)
                except torch.cuda.OutOfMemoryError:
                    record['oom'] = 'evaluation' if net is not None else 'training'
                    print('OOM', key, record['oom'])
                output.append(record)
                del net
                gc.collect()
                torch.cuda.empty_cache()
            del rows
    return dict(sizes=sizes, corpus={k: stimuli.pin(x) for k, x in corpora.items()}, cells=output)
