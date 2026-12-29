"""Length-six training of coupled matrix heads for the cube rotation group × C2."""
import math
import time

import torch

# Row i of the signed permutation has the indicated signed 1-based column index.
IDENTITY = (1, 2, 3, 4)
GENERATORS = (
    (1, 2, -3, -4),
    (-1, 3, -2, -4),
    (2, 1, 3, -4),
    (2, 3, 1, 4),
    (-3, 1, -2, 4),
    (3, 2, -1, 4),
)
LENGTHS = (16, 32, 64, 128)
EVAL_N = 4096
BATCH = 512
DEVICE = "cuda:0"


def _multiply(first, second):
    return tuple(second[i - 1] if i > 0 else -second[-i - 1] for i in first)


def _states_and_table():
    reached = {IDENTITY}
    for _ in range(5):
        reached = {_multiply(p, g) for p in reached for g in GENERATORS}
    if len(reached) != 48 or IDENTITY not in reached:
        raise RuntimeError("The six input symbols must generate all 48 labels by length five.")
    states = sorted(reached)
    index = {state: i for i, state in enumerate(states)}
    table = [[index[_multiply(p, g)] for g in GENERATORS] for p in states]
    return states, table, index


def _matrix(state):
    return [[int(k == j) - int(k == -j) for j in range(1, 5)] for k in state]


def _data(seed):
    states, lookup, index = _states_and_table()
    table = torch.tensor(lookup, dtype=torch.long, device=DEVICE)
    basis = torch.tensor([_matrix(g) for g in states], dtype=torch.float32, device=DEVICE)
    # Enumerate all 6^6 words. Group multiplication in the label oracle uses
    # signed integers, independently of the floating-point recurrent model.
    ids = torch.arange(6**6, device=DEVICE)
    words = torch.stack([(ids // (6**k)) % 6 for k in range(6)], dim=1)
    label = torch.full_like(ids, index[IDENTITY])
    path = [label]
    for token in words.unbind(1):
        label = table[label, token]
        path.append(label)
    targets = basis[torch.stack(path, 1)]
    tests = {}
    for length in LENGTHS:
        generator = torch.Generator(device=DEVICE).manual_seed(100000 + seed + length)
        item = torch.randint(6, (EVAL_N, length), generator=generator, device=DEVICE)
        label = torch.full_like(item[:, 0], index[IDENTITY])
        for token in item.unbind(1):
            label = table[label, token]
        tests[length] = (item, label)
    route_rng = torch.Generator(device="cpu").manual_seed(seed)
    routing = torch.linalg.qr(torch.randn((6, 6), dtype=torch.float64, generator=route_rng)).Q
    return words, targets, routing.float().to(DEVICE), basis, tests


def _gradient(bank, route, text, path, samples):
    transition = (route[:, :bank.size(0)] @ bank).view(6, 4, 4)
    labels = path[samples]
    events = transition[text[samples]]
    teacher = labels[:, :-1] @ events
    predicted = []
    state = labels[:, 0]
    for current in events.unbind(1):
        state = torch.bmm(state, current)
        predicted.append(state)
    gold = labels[:, 1:]
    teacher_loss = (teacher - gold).square().sum()
    sequence_loss = (torch.stack(predicted, 1) - gold).square().sum()
    loss = (0.75 * teacher_loss + 0.25 * sequence_loss) / (2 * BATCH)
    return torch.autograd.grad(loss, bank)[0]


@torch.no_grad()
def _evaluate(bank, route, basis, tests):
    # Normalization by a positive scalar at each reduction preserves the
    # maximum-inner-product classifier and prevents exponential underflow.
    transition = (route[:, :bank.size(0)] @ bank).reshape(6, 4, 4).double()
    references = basis.flatten(1).double().T
    answers = {"eval_n": EVAL_N}
    for length, (item, truth) in tests.items():
        state = transition[item]
        while state.size(1) > 1:
            state = state[:, 0::2] @ state[:, 1::2]
            norm = torch.linalg.vector_norm(state, dim=(-1, -2), keepdim=True)
            state = state / norm.clamp_min(1e-280)
        scores = state.flatten(1) @ references
        if not torch.isfinite(scores).all().item():
            raise FloatingPointError("Non-finite group product.")
        correct = int((scores.argmax(dim=1) == truth).sum().item())
        answers[f"correct{length}"] = correct
        answers[f"acc{length}"] = correct / EVAL_N
    return answers


def run(seed, arm, added, seconds, meter):
    """Train one arm. The caller supplies a synchronized, NVML-backed timer."""
    if arm not in (0, 2, 3) or added not in (2, 4) or seconds != 6:
        raise ValueError("Unregistered group arm or duration")
    text, path, route, basis, tests = _data(seed)
    width = 2 + added
    rng = torch.Generator(device=DEVICE).manual_seed(seed + 50000)
    # Compile/initialize ordinary eager kernels, with zero parameter updates.
    samples = torch.arange(BATCH, device=DEVICE)
    for h in (2, width):
        trial = torch.zeros((h, 16), device=DEVICE, requires_grad=True)
        _gradient(trial, route, text, path, samples)
    del trial
    bank = torch.zeros((width if arm == 0 else 2, 16), device=DEVICE, requires_grad=True)
    energy = torch.zeros((), device=DEVICE)
    _ = torch.special.i1e(energy) / torch.special.i0e(energy)
    steps = before = 0
    exposure_old = exposure_last = stiffness = birth_s = 0.0
    peak = math.log(100) * math.pi / (0.75 * seconds)
    start = meter.start()
    previous = start
    while True:
        wall = time.perf_counter() - start
        if wall >= seconds:
            break
        u = wall / seconds
        if arm and not birth_s and u >= 0.5:
            birth_s = wall
            stiffness = float((torch.special.i1e(energy) / torch.special.i0e(energy)).item())
            bank = torch.cat((bank.detach(), bank.new_zeros((added, 16))), dim=0).requires_grad_()
        if not birth_s and arm:
            before += 1
        samples = torch.randint(text.size(0), (BATCH,), device=DEVICE, generator=rng)
        gradient = _gradient(bank, route, text, path, samples)
        if arm and not birth_s:
            energy.lerp_(gradient.square().mean(), 0.05)
        torch.cuda.synchronize()
        now = time.perf_counter()
        dt = min(0.010, min(now, start + seconds) - previous)
        previous = now
        global_rate = peak * 0.5 * (1 + math.cos(math.pi * u))
        old = last = global_rate
        if birth_s:
            if arm == 3:
                old = 0.35 * peak
                last = peak * math.cos(math.pi * (u - 0.5))
            old /= 1 + 0.35 * stiffness
        with torch.no_grad():
            if birth_s:
                bank[:2].add_(gradient[:2], alpha=-dt * old)
                bank[2:].add_(gradient[2:], alpha=-dt * last)
            else:
                bank.add_(gradient, alpha=-dt * old)
        exposure_old += old * dt
        if birth_s or arm == 0:
            exposure_last += last * dt
        steps += 1
        torch.cuda.synchronize()
    elapsed = meter.stop()
    if arm and not (0 < before < steps):
        raise RuntimeError("Incomplete late-birth timing window")
    return dict(steps=steps, tokens=steps * BATCH * 6, train_seconds=elapsed,
                b_birth_s=birth_s, b_pre_steps=before, b_stiffness=stiffness,
                b_phi_old=exposure_old, b_phi_last=exposure_last,
                **_evaluate(bank, route, basis, tests))
