"""Regime C: external memory salience. Import only from the guarded CUDA campaign.

The generated English records are pre-encoded once per run. The salience fit is
a linear ridge solve. InfoNCE and alignment then fit the diagonal retrieval gate.
All controlled conditions see identical data, orders and frozen representations.
"""
import math
import random
import time

import torch
import torch.nn.functional as F


_NAMES = """Ada Alan Alma Amir Ana Asha Avi Bea Ben Beth Bram Carl Chen Cleo Cole Cora
Dana Dawn Eli Ella Emir Evan Finn Flo Gail Gus Hank Hugo Ian Ida Iris Ivan
Jade Jane Joel June Kai Kim Leo Lia Liam Lily Lina Luca Luis Luna Maya Max
Mia Mila Mira Neil Nina Noel Nora Omar Owen Paul Rafi Rosa Sam Tara Uma Vera""".split()

# Canonical item, synonym. The frozen encoder is given this lexicon.
_PAIRS = """parcel package
coat jacket
sofa couch
bike bicycle
picture image
cup mug
purse handbag
rug carpet
torch flashlight
truck lorry
cap hat
sack bag
book volume
cable cord
pan skillet
pen marker
soother pacifier
sweater jumper
cookie biscuit
mail post
can tin
desk table
drum barrel
basket hamper
box carton
plane airplane
vest waistcoat
boot trunk
diaper nappy
wrench spanner
eraser rubber
watch timepiece
pail bucket
stroller pram
stove cooker
cushion pillow
note memo
poster placard
gift present
broom brush""".splitlines()
_ALIASES = dict(line.split() for line in _PAIRS)
_REVERSE = {v: k for k, v in _ALIASES.items()}
_FRESH = ("current", "active", "latest", "valid")
_STALE = ("outdated", "retired", "former", "expired")
_VERBS = ("stored", "placed", "left", "put", "set", "kept", "deposited", "stashed")
_DEVICE = "cuda:0"


def _corpus(seed):
    """Keys, template paraphrases and shuffled evaluation orders, all on CPU."""
    rng = random.Random(seed + 6107)
    keys = [(owner, item) for owner in _NAMES for item in _ALIASES]
    rng.shuffle(keys)
    keys = keys[:32 + 128 + 32 + 2032]
    if len(set(keys)) != 2224:
        raise RuntimeError("insufficient unique owner-item pairs")
    places = rng.sample(range(10000), 2 * len(keys))
    words = [list(status) * (len(keys) // 4) for status in (_FRESH, _STALE)]
    for pool in words:
        # Balance status synonyms separately in each split.
        for start, end in ((0, 32), (32, 160), (160, 192), (192, 2224)):
            part = pool[start:end]
            rng.shuffle(part)
            pool[start:end] = part
    questions = []
    records = []
    for i, (owner, item) in enumerate(keys):
        if i < 32:
            questions.append(f"Where does {owner} keep the {item} these days")
        elif i < 192:
            phrase = _ALIASES[item] if i < 160 else item
            questions.append(f"Which berth now holds {owner}'s {phrase} for safekeeping")
        for j in (0, 1):
            verb = rng.choice(_VERBS)
            records.append(f"{owner} {verb} the {words[j][i]} {item} at berth S{places[2*i+j]:04d}")
    if any(len(s.split()) != 8 for s in questions + records):
        raise RuntimeError("all sentences must be exactly eight whitespace tokens")
    orders = {}
    for n in (64, 256, 1024, 2048, 4096):
        order = list(range(n))
        rng.shuffle(order)
        orders[n] = order
    return questions, records, orders


def _encode(seed, width):
    """Fixed slot-aware random features. No target or order enters the encoder."""
    questions, records, orders = _corpus(seed)
    qwords = [s.replace("'s", "").split() for s in questions]
    rwords = [s.split() for s in records]
    vocab = sorted({w for row in qwords + rwords for w in row}.union(_ALIASES))
    indices = {w: i for i, w in enumerate(vocab)}
    # Draw at full width first, so narrower arms are exact feature prefixes.
    gen = torch.Generator(device="cpu").manual_seed(seed + 6203)
    emb = torch.randn(len(vocab), 1024, generator=gen, dtype=torch.float32)
    emb = emb[:, :width].contiguous().to(_DEVICE)

    def vectors(tokens):
        ids = torch.tensor([indices[x] for x in tokens], device=_DEVICE)
        return emb.index_select(0, ids)

    owner = vectors([q[2] if q[0] == "Where" else q[4] for q in qwords])
    item = [q[5] for q in qwords]
    raw = vectors(item)
    alias = torch.tensor([word in _REVERSE for word in item], device=_DEVICE)
    item_vec = torch.where(alias[:, None],
                           .8 * vectors([_REVERSE.get(w, w) for w in item]) + .6 * raw, raw)
    query_key = (owner + item_vec) / math.sqrt(2)
    query_context = vectors([q[0] for q in qwords])
    record_key = (vectors([r[0] for r in rwords]) + vectors([r[4] for r in rwords])) / math.sqrt(2)
    status = vectors([r[3] for r in rwords])
    status[:, 64:] = 0
    verb = vectors([r[1] for r in rwords])
    site = vectors([r[7] for r in rwords])
    body = status + .5 * (verb + site)
    # Each 8-word memory record stores a retrieval key and the original berth value.
    # Half of the dimensions mix in the record's lexical context.
    mask = (torch.arange(width, device=_DEVICE) % 2).float()
    q = query_key + mask * query_context
    m = record_key + mask * body
    x = .1 * torch.cat((record_key, body, record_key * body,
                       F.cosine_similarity(record_key, body)[:, None],
                       body.norm(dim=1, keepdim=True) / math.sqrt(width)), dim=1)
    if x.shape != (4448, 3 * width + 2):
        raise RuntimeError("wrong salience feature shape")
    return q, m, x, {n: torch.tensor(order, device=_DEVICE) for n, order in orders.items()}


def _fit(x, y, method, width):
    # Minimize mean_i (x_i q_sal - y_i)^2 + wd_q ||q_sal||^2.
    # GPU double precision, with only scalar root-finding on the host.
    n = x.shape[0]
    gram = (x @ x.T) / n
    eig = torch.linalg.eigvalsh(gram).tolist()
    if len(eig) != 64 or min(eig) <= 0 or not all(math.isfinite(v) for v in eig):
        raise RuntimeError("salience Gram matrix is not positive definite")

    def degrees(lam):
        return math.fsum(v / (v + lam) for v in eig)

    if method == "df":
        lo, hi = 0., math.fsum(eig)
        for _ in range(64):
            mid = .5 * (lo + hi)
            if degrees(mid) > 16:
                lo = mid
            else:
                hi = mid
        lam = .5 * (lo + hi)
        if abs(degrees(lam) - 16.) > 1e-9:
            raise RuntimeError("ridge calibration failed")
    elif method == "fixed":
        lam = .04
    elif method == "linear":
        lam = .04 * width / 256.
    else:
        raise ValueError("unknown salience method")
    reg = gram + lam * torch.eye(n, device=x.device, dtype=x.dtype)
    coef = torch.linalg.solve(reg, y)
    q_sal = (x.T @ coef) / n
    residual = (reg @ coef - y).abs().max().item()
    if not math.isfinite(residual) or residual > 1e-9:
        raise RuntimeError("ridge residual beyond tolerance")
    return q_sal, {"ridge_lambda": lam, "wd_q": lam,
                   "df_eff": degrees(lam), "ridge_residual": residual}


def _similarities(queries, memory, gate):
    weight = torch.sigmoid(gate)
    return F.normalize(queries * weight) @ F.normalize(memory * weight).T


def _objective(queries, memory, salience, gate, target):
    sim = _similarities(queries, memory, gate)
    logits = sim / .08 + 2 * salience[None, :]
    align = 1 - sim.gather(1, target[:, None]).mean()
    loss = F.cross_entropy(logits, target) + .2 * align
    return loss, logits


def run(seed: int, method: str, width: int, seconds: float, meter):
    """One timed C run. Caller owns CUDA initialization and process cleanup."""
    if width not in (256, 512, 1024) or seconds <= 0:
        raise ValueError("invalid C trial configuration")
    questions, memory, x, orders = _encode(seed, width)
    # Only the training entries enter the salience fit or the channel gate updates.
    order = orders[64]
    train_q, train_m = questions[:32], memory[order]
    train_x = x[order].double()
    targets = order.argsort()[::2]
    labels = (1 - 2 * (order % 2)).double()
    gate = torch.nn.Parameter(torch.zeros(width, device=_DEVICE))
    opt = torch.optim.Adam([gate], lr=.01, foreach=False)
    # Warm the kernels, with no fit on labels and no optimizer update.
    eye = torch.eye(64, dtype=torch.float64, device=_DEVICE)
    torch.linalg.eigvalsh(eye)
    torch.linalg.solve(eye, torch.ones_like(labels))
    _objective(train_q, train_m, labels.float() * 0, gate, targets)[0].backward()
    opt.zero_grad(set_to_none=True)

    t0 = meter.start()
    if method == "df":
        train_x = F.normalize(train_x)
    q_sal, metrics = _fit(train_x, labels, method, width)
    train_sal = (train_x @ q_sal).float()
    steps = 0
    while True:
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            loss, _ = _objective(train_q, train_m, train_sal, gate, targets)
            if steps == 0:
                first = loss.detach()
            loss.backward()
            opt.step()
            steps += 1
        torch.cuda.synchronize()
        if time.perf_counter() - t0 >= seconds:
            break
    elapsed = meter.stop()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        loss, pred = _objective(train_q, train_m, train_sal, gate, targets)
        metrics.update(steps=steps, train_seconds=elapsed, tokens=512 + 768 * steps,
                       train_recall=(pred.argmax(1) == targets).float().mean().item(),
                       loss_initial=first.item(), loss_final=loss.item(),
                       recall_n=128, needle_n=32)
        all_x = x.double()
        if method == "df":
            all_x = F.normalize(all_x)
        scores = (all_x @ q_sal).float()

        def hits(query, ids, correct, name):
            shuffled = ids[orders[len(ids)]]
            sims = _similarities(query, memory[shuffled], gate)
            logits = sims / .08 + 2 * scores[shuffled][None, :]
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("nonfinite external memory scores")
            # Every record has a distinct site. Top-1 ID and retrieved value agree.
            count = (shuffled[logits.argmax(1)] == correct).sum().item()
            metrics[name + "_hits"] = count
            metrics[name] = count / len(correct)

        ids = torch.arange(64, 320, device=_DEVICE)
        hits(questions[32:160], ids, ids[::2], "recall")
        # Each literal needle has one record. Other keys can have stale conflicts.
        needles = torch.arange(320, 384, 2, device=_DEVICE)
        for n in (1024, 2048, 4096):
            filler = torch.arange(384, 384 + n - len(needles), device=_DEVICE)
            hits(questions[160:192], torch.cat((needles, filler)), needles, f"needle{8*n}")
    return metrics
