"""Guarded projection, prefix and stopping experiments."""
from statistics import mean, median

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from data import check, digest, hub, save, timed, wiki
from quality import free, logits, scores
from models import Source
from profile_run import setup

SITE = "model.layers.51.mixer.down_proj"
QREV = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def windows(root, report, part, offset, count, width):
    text, filehash = wiki(part)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = torch.tensor(tok.encode(text, add_special_tokens=False).ids[offset:offset+count*width])
    check(ids.numel() == count*width, "short split")
    report.setdefault("inputs", []).append([part, offset, count, width, filehash,
                                             digest(ids.numpy().tobytes())])
    return ids.reshape(count, width)


def fit_temperature(z, target):
    # Keep the vocabulary axis off the device except for one tile.
    lo, hi = .25, 4.
    for _ in range(22):
        beta = (lo+hi)/2
        derivative = 0.
        for q, y in zip(z.split(32), target.flatten().split(32), strict=True):
            a = q.cuda().float()
            derivative += ((a*beta).softmax(-1)*a).sum().item()-a.gather(1, y.cuda()[:, None]).sum().item()
        if derivative > 0:
            hi = beta
        else:
            lo = beta
    return 2/(lo+hi)


def quality(z, teacher, y, temp, width):
    sc = scores(z, teacher, y, temp)
    rows = torch.tensor(sc["observations"], dtype=torch.double)
    sc["windows"] = rows.view(-1, width, 4).mean(1).tolist()
    return sc


def rotation(names, i):
    j = i % len(names)
    return names[j:] + names[:j]


def finish(report, mode, main, controls):
    paired = {}
    trials = report["runs"]
    for key in controls:
        def pick(name):
            return [r for r in trials if r["arm"] == name]
        pairs = list(zip(pick(main), pick(key), strict=True))
        check(all(a["round"] == b["round"] for a, b in pairs), "unpaired")
        paired[key] = {
            "latency": median(b["tps"]/a["tps"] for a, b in pairs),
            "tok_per_j": median(a["energy_tok_per_j"]/b["energy_tok_per_j"] for a, b in pairs),
            "speed": median(a["tps"]/b["tps"] for a, b in pairs),
        }
    report["paired"] = paired
    save("experiment-"+mode+".json", report)
    print("paired", paired)


def reduced(y, e, rank=8):
    gram = y.T @ y
    gram.diagonal().add_(.01*gram.diagonal().mean())
    l = torch.linalg.cholesky(gram)
    b = torch.linalg.solve_triangular(l, y.T @ e, upper=False)
    vals, vec = torch.linalg.eigh(b.T @ b)
    u = vec[:, -rank:].contiguous()
    v = torch.linalg.solve_triangular(l.T, b @ u, upper=True)
    return v, u, float(vals[-rank:].sum()/vals.sum())


def calibrate_lens(s, source, model, data, report):
    layer = model.get_submodule(SITE)
    check(layer.mode == 0 and layer.bias is None, "LUT4 site")
    gold = source.base[SITE+".weight"].cuda()
    samples = []

    def tap(_, args, out):
        samples.append((out.flatten(0, 1).cpu(), F.linear(args[0], gold).flatten(0, 1).cpu()))

    handle = layer.register_forward_hook(tap)
    for x in data.split(2):
        model.model(input_ids=F.pad(x[:, :-1], (1, 0), value=1).cuda(), num_loops=4)
    handle.remove()
    y, x = (torch.cat(group).double() for group in zip(*samples))
    check(y.shape == (data.numel(), 3072), "site count")
    s.tokens += len(y)
    gain = ((x*y).sum(0)/y.square().sum(0).clamp_min(1e-20)).clamp(.9, 1.1)
    e = x-y
    my, me = y.mean(0), e.mean(0)
    y, e = y-my, e-me
    v, u, fraction = reduced(y, e)
    rng = torch.Generator().manual_seed(411)
    vs, us, _ = reduced(y, e[torch.randperm(len(y), generator=rng)])
    vs *= v.norm()/vs.norm()
    perm = torch.randperm(len(u), generator=rng)
    sign = torch.randint(0, 2, (len(u),), generator=rng)*2-1
    report.update(captured=fraction, bias_energy=float(me.square().sum()),
                  centered_energy=float(e.square().sum()/len(e)))
    plans = {}
    for name, left, right, bias in (
        ("rank8", v, u, me), ("orth", v, u[perm]*sign[:, None], me),
        ("scramble", vs, us, me), ("dark", v*0, u, me),
        ("shuffle", v*0, u, me[perm]*sign)):
        offset = bias-(my @ left) @ right.T
        plans[name] = tuple(a.contiguous().bfloat16().cuda() for a in (left.T, right, offset))
    return gain.float().cuda(), plans


def install(layer, name, plans):
    if name in ("raw", "gain"):
        return None
    v, u, b = plans[name]

    def apply(_, args, y):
        if name in ("dark", "shuffle"):
            return y+b
        return y + F.linear(F.linear(y, v), u, b)
    return layer.register_forward_hook(apply)


def lens(s):
    report = dict(runs=[], quality={})
    src = Source("hybrid")
    cal, dev, test = [windows(src.base.root, report, part, start, n, 256)
                      for part, start, n in (("train", 32768, 16), ("validation", 24576, 2),
                                             ("test", 212992, 8))]
    teacher, _ = src.load("bf16")
    ref = logits(s, src, teacher, test)
    del teacher
    free()
    model, _ = src.load("v4")
    gain, plans = calibrate_lens(s, src, model, cal, report)
    layer = model.get_submodule(SITE)
    names = ["raw", "gain", *plans]
    report["local_mse"] = {}
    gold = src.base[SITE+".weight"].cuda()
    original = layer.parts
    scaled = (original[0], (original[1].float()*gain.cpu()[:, None]).half(), *original[2:])
    for name in names:
        layer.parts = scaled if name == "gain" else original
        handle = install(layer, name, plans)
        local = []
        def compare(_, args, out):
            local.append((out.float()-F.linear(args[0], gold).float()).square().mean().item())
        monitor = layer.register_forward_hook(compare)
        temp = fit_temperature(logits(s, src, model, dev), dev)
        monitor.remove()
        report["local_mse"][name] = mean(local)
        report["quality"][name] = quality(logits(s, src, model, test), ref, test, temp, 256)
        if handle is not None:
            handle.remove()
        save("experiment-lens.partial.json", report)
    del model, layer, original, scaled, ref, gold
    free()
    model, _ = src.load("v4", True)
    layer = model.get_submodule(SITE)
    original = layer.parts
    scaled = (original[0], (original[1].float()*gain[:, None]).half(), *original[2:])
    for rep in range(len(names)):
        prompt = torch.cat((torch.tensor([1]), test[rep, :32])).cuda()[None]
        for name in rotation(names, rep):
            layer.parts = scaled if name == "gain" else original
            handle = install(layer, name, plans)
            runner = setup(src, model, prompt, 68)
            for _ in range(4):
                runner.step()
            tokens = []
            row = timed(s, 64, lambda: tokens.extend(runner.step() for _ in range(64)))
            row.update(arm=name, round=rep, ids=torch.cat(tokens).tolist())
            report["runs"].append(row)
            if handle is not None:
                handle.remove()
            del runner, tokens
            free()
    finish(report, "lens", "rank8", names)


def quant_v(x):
    step = x.abs().amax(-1, keepdim=True).clamp_min(1e-6)/7
    return (x/step).round().clamp(-7, 7)*step


class Pilot:
    """One V projection. Only prefix rows get rounded. Decode stores BF16."""
    def __init__(self):
        self.mode = "teacher"
        self.residuals = []
        self.index = torch.arange(0, 192, 6, device="cuda")
        self.rest = torch.arange(192, device="cuda").reshape(32, 6)[:, 1:].flatten()

    def __call__(self, _, args, v):
        if self.mode == "teacher" or v.shape[1] == 1:
            return v
        x = v.float()
        q = quant_v(x)
        if self.mode == "collect":
            self.residuals.append((x-q).squeeze(0).cpu())
            return v
        check(x.shape[1] == 192, "prefill only")
        if self.mode == "raw":
            return q.to(v.dtype)
        if self.mode == "neutral":
            return (q+self.neutral).to(v.dtype)
        if self.mode in ("dark", "shuffle"):
            correction = self.mu if self.mode == "dark" else self.false_mu
        else:
            a = (x.index_select(1, self.index)-q.index_select(1, self.index)).mean(1, keepdim=True)
            correction = self.mu + (a-self.ma)*self.gains[self.mode]
        return (q+correction).to(v.dtype)

    def train(self, report):
        e = torch.stack(self.residuals).double()
        a, b = e[:, self.index.cpu()].mean(1), e[:, self.rest.cpu()].mean(1)
        ma, mu = a.mean(0), b.mean(0)
        a, b = a-ma, b-mu
        ridge = .1*a.square().mean()
        gain = lambda t: (a*t).mean(0)/(a.square().mean(0)+ridge)
        g = gain(b)
        rng = torch.Generator().manual_seed(411)
        gs = gain(b[torch.randperm(len(b), generator=rng)])
        p = torch.randperm(len(mu), generator=rng)
        self.mu, self.ma = mu.float().cuda(), ma.float().cuda()
        self.false_mu = mu[p].float().cuda()
        self.gains = {key: val.float().cuda() for key, val in (
            ("pilot", g), ("orth", g[p]), ("scramble", gs*(g.norm()/gs.norm())),
            ("iso", torch.ones_like(g)*((a*b).mean()/(a.square().mean()+ridge))))}
        report.update(probe_bias=float(mu.norm()), pilot_gain=float(g.norm()))
        self.residuals.clear()

    def transfer(self):
        e = torch.stack(self.residuals)
        a = e[:, self.index.cpu()].mean(1)-self.ma.cpu()
        b = e[:, self.rest.cpu()].mean(1)-self.mu.cpu()
        self.residuals.clear()
        out = {}
        for key, val in self.gains.items():
            error = (b-a*val.cpu()).square().reshape(len(b), 2, -1)
            base = b.square().reshape_as(error)
            out[key] = dict(ratio=float(error.sum()/base.sum()),
                            head=(error.sum((0, 2))/base.sum((0, 2))).tolist())
        return out


def pilot(s):
    from transformers import AutoModelForCausalLM
    report = dict(runs=[], quality={})
    root = next(hub.glob("models--*/snapshots/" + QREV))
    model = AutoModelForCausalLM.from_pretrained(str(root), local_files_only=True,
                                                dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
    layer = model.model.layers[-1].self_attn.v_proj
    check(layer.out_features == 128, "two 64-wide value heads")
    op = Pilot()
    handle = layer.register_forward_hook(op)
    cal, dev, test = [windows(root, report, part, start, n, 257).cuda()
                      for part, start, n in (("train", 65536, 128), ("validation", 32768, 8),
                                             ("test", 131072, 32))]
    def collect(data):
        op.mode = "collect"
        for row in data:
            model.model(input_ids=row[None, :192], use_cache=False)
    space = Tokenizer.from_file(str(root/"tokenizer.json")).encode(" ", add_special_tokens=False).ids
    check(len(space) == 1, "single space")
    collect(torch.full((1, 192), space[0], device="cuda", dtype=torch.long))
    op.neutral = op.residuals.pop().mean(0).cuda()
    collect(cal)
    op.train(report)
    collect(test)
    report["transfer"] = op.transfer()

    def evaluate(data, name):
        out = []
        for row in data:
            op.mode = name
            cache = model.model(input_ids=row[None, :192], use_cache=True).cache
            op.mode = "teacher"
            h = model.model(input_ids=row[None, 192:256], cache=cache, use_cache=True)
            out.append(model.lm_head(h.last_hidden_state[0]).cpu())
            s.tokens += 64
        return torch.cat(out)
    ref = evaluate(test, "teacher")
    names = ["raw", "dark", "neutral", "shuffle", *op.gains]
    for name in names:
        temp = fit_temperature(evaluate(dev, name), dev[:, 193:].cpu())
        report["quality"][name] = quality(evaluate(test, name), ref, test[:, 193:].cpu(), temp, 64)
    del ref
    free()

    def generate(prompt, n):
        result = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
        ids = [result.logits[:, -1].argmax(-1, keepdim=True)]
        for _ in range(n-1):
            result = model(input_ids=ids[-1], use_cache=True, logits_to_keep=1,
                           cache=result.cache)
            ids.append(result.logits[:, -1].argmax(-1, keepdim=True))
        return torch.cat(ids, 1)

    for name in names:
        op.mode = name
        generate(dev[:1, :192], 8)
    for rep in range(len(names)):
        for name in rotation(names, rep):
            op.mode = name
            generated = []
            row = timed(s, 64, lambda: generated.append(generate(test[rep:rep+1, :192], 64)))
            row.update(arm=name, round=rep, ids=generated[0].flatten().tolist())
            report["runs"].append(row)
    handle.remove()
    finish(report, "pilot", "pilot", names)


def features(model, data):
    out = []
    for x in data[0].split(64):
        path = model.path(x, 4)
        out.append(torch.stack([model.read(path[i][:, -1]) for i in (0, 1, 3)]))
    return torch.cat(out, 1).unbind()


def innovation_fit(z, variant):
    first, second, late = [a.double().cpu() for a in z]
    earlier = first-first.mean(0)
    change = second-first
    error = late-second
    if variant == "scramble":
        error = error[torch.randperm(len(error), generator=torch.Generator().manual_seed(411))]
    reg = lambda gram: gram + .01*gram.diagonal().mean().clamp_min(1e-12)*torch.eye(len(gram))
    mom = torch.linalg.solve(reg(earlier.T @ earlier), earlier.T)
    h = change-change.mean(0)
    e = error-error.mean(0)
    a, b = mom @ h, mom @ e
    v, r = h-earlier @ a, e-earlier @ b
    gram = reg(v.T @ v/len(v))
    if variant == "iso":
        gram = gram.diagonal().mean()*torch.eye(len(gram), dtype=gram.dtype)
    if variant == "perm":
        perm = torch.randperm(len(gram), generator=torch.Generator().manual_seed(411))
        gram = gram[perm][:, perm]
    precision = torch.linalg.inv(gram)
    k = precision @ (v.T @ r/len(v))
    nis = ((v @ precision)*v).sum(-1)
    cuts = torch.quantile(nis, torch.tensor([.25, .5, .75], dtype=nis.dtype))
    bins = (nis[:, None] > cuts).sum(1)
    remaining = (r-v @ k).square().sum(1)
    post = torch.stack([remaining[bins == j].mean() if (bins == j).any() else remaining.mean()
                        for j in range(4)])
    info = dict(kappa=float(torch.linalg.cond(gram)), before=float(r.square().sum(1).mean()),
                after=float(remaining.mean()), cuts=cuts.tolist(), post=post.tolist())
    params = [first.mean(0), change.mean(0), error.mean(0), a, b, precision, k, cuts, post]
    return [p.contiguous().float().cuda() for p in params], info


def score(params, first, second):
    m, d, u, a, b, precision, k, cuts, post = params
    x = first-m
    v = second-first-d-x @ a
    nis = ((v @ precision)*v).sum(-1)
    pred = u+x @ b+v @ k
    return -(pred.square().sum(-1)+post[(nis[:, None] > cuts).sum(1)])


class Policy:
    def __init__(self, model, name, params=None):
        self.model, self.name, self.params = model, name, params
        self.step, self.read = model.step, model.read

    def path(self, x, depth):
        states = self.model.path(x, depth)
        if self.name != "margin":
            self.first = self.read(states[0][:, -1])
        return states

    def confidence(self, z):
        if self.name == "margin":
            return self.model.confidence(z)
        if self.name == "small":
            return -(z-self.first).square().sum(-1)
        return score(self.params, self.first, z)


def limit_for(policy, z, labels):
    first, second, late = z
    policy.first = first
    value = policy.confidence(second)
    early, deep = [F.cross_entropy(a, labels, reduction="none") for a in (second, late)]
    limits = torch.cat([value.quantile(torch.linspace(0, 1, 101, device=value.device)),
                        value.max().reshape(1)+1e5])
    stops = value[:, None] >= limits
    losses = torch.where(stops, early[:, None], deep[:, None]).mean(0)
    feasible = losses <= 1.005*deep.mean()
    check(feasible.any().item(), "no feasible threshold")
    ix = int(feasible.int().argmax())
    return float(limits[ix]), float(stops[:, ix].float().mean())


def depth_run(s, seed):
    import depth
    from dispatch import Runner
    train = depth.samples(1000+seed, 25600)
    cal, dev, test = [depth.samples(base+seed, 2048) for base in (41000, 42000, 43000)]
    hashes = [data[-1] for data in (train, cal, dev, test)]
    histories = {bytes(row) for data in (train, cal, dev, test) for row in data[0].cpu().numpy()}
    check(len(histories) == 25600+3*2048, "duplicate")
    report = dict(runs=[], splits=hashes, fit={}, quality={}, thresholds={})
    models = {key: depth.train(key, seed, train, s)[0] for key in "ABC"}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        c = models["C"]
        f, h, _ = features(c, cal)
        report["clean_hard_zero_fraction"] = float(((f-h).abs().sum(-1)[cal[2] > 2] == 0).float().mean())
        # Fixed leakage of a literal into every pointer. Equal intervention for A, B, C.
        for model in models.values():
            model.embed.weight[0].copy_(model.embed.weight[1]/32)
        zcal, zdev = features(c, cal), features(c, dev)
        x, y, hops, _ = test
        report.update(labels=y.tolist(), hops=hops.tolist())
        runners = {key: Runner(models[key], x, passes, None, stream)
                   for key, passes in (("A", 2), ("B", 4), ("C", 4))}
        policies = {}
        for name in ("margin", "small", "iso", "perm", "scramble", "innovation"):
            params = None
            if name not in ("margin", "small"):
                params, report["fit"][name] = innovation_fit(zcal, name)
            policy = Policy(c, name, params)
            limit, coverage = limit_for(policy, zdev, dev[1])
            report["thresholds"][name] = [limit, coverage]
            policies[name] = policy
            runners[name] = Runner(policy, x, 2, limit, stream)
        names = list(runners)
        for name, runner in runners.items():
            _, observed, flags = runner.measure(s, x[:512], 1)
            for j in range(16):
                impl = policies[name] if name in policies else models[name]
                path = impl.path(x[j:j+1], 4 if name in ("B", "C") else 2)
                expected = impl.read(path[-1][:, -1])
                if name in policies:
                    deep = impl.confidence(expected).item() < report["thresholds"][name][0]
                    check(int(deep) == int(flags[j]), "flag mismatch")
                    if deep:
                        expected = c.read(c.step(c.step(path[-1], x[j:j+1]), x[j:j+1])[:, -1])
                check(torch.equal(expected, observed[j:j+1]), "graph mismatch")
        for rep in range(len(names)):
            for name in rotation(names, rep):
                row, z, flags = runners[name].measure(s, x, 1)
                record = dict(loss=F.cross_entropy(z, y, reduction="none").tolist(),
                              pred=z.argmax(-1).tolist(), hash=digest(z.cpu().numpy().tobytes()))
                if flags is not None:
                    record["deep"] = flags.tolist()
                check(report["quality"].setdefault(name, record) == record, "repeat drift")
                row.update(arm=name, round=rep)
                report["runs"].append(row)
        finish(report, str(seed), "innovation", names)


def run(s, mode):
    s.tokens = 0
    if mode == "lens":
        lens(s)
    elif mode == "pilot":
        pilot(s)
    else:
        check(mode in ("11", "22", "33"), "stage")
        depth_run(s, int(mode))
