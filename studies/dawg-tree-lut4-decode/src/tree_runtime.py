"""Fixed-address tree replay for the release's per-loop Dory2Cache.

Only the outer runner imports the CUDA-enabled torch build. The CPU test runs
this same gather, recurrence and commit code against CPU-only PyTorch.
"""

from contextlib import contextmanager
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from dawg_tree import DAWG, walk
from workloads import EOS, POLICY


def kernels():
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp) / "tree.so"
        subprocess.run(
            ["bash", str(Path(__file__).with_name("build_check.sh")), str(output)],
            check=True,
        )
        lib = ct.CDLL(str(output))
    ptr = ct.c_void_p
    lib.tree_rotate.argtypes = [ptr] * 3 + [ct.c_uint] * 2 + [ptr]
    lib.tree_multi.argtypes = [ptr] * 5 + [ct.c_uint] * 3 + [ptr]
    return lib


def project(lib, layer, x):
    x = x.contiguous()
    n, k = layer.out_features, layer.in_features
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.shape[-1] != k:
        raise ValueError("packed projection needs CUDA BF16")
    width = x.numel() // k
    y = x.new_empty((*x.shape[:-1], n))
    stream = torch.cuda.current_stream().cuda_stream
    levels = None
    if layer.signs is not None:
        buf = x.new_empty(x.shape, dtype=torch.float32)
        if lib.tree_rotate(
            x.data_ptr(), layer.signs.data_ptr(), buf.data_ptr(), k, width, stream
        ):
            raise RuntimeError("tree rotation")
        x = buf
        levels = layer.levels.data_ptr()
    if lib.tree_multi(
        x.data_ptr(),
        layer.data.data_ptr(),
        layer.scales.data_ptr(),
        levels,
        y.data_ptr(),
        n,
        k,
        width,
        stream,
    ):
        raise RuntimeError("tree projection")
    return y if layer.bias is None else y + layer.bias


class Branches:
    def __init__(self, cache, width):
        self.cache, self.width = cache, width
        self.cols = min(width, POLICY["max_depth"] + 1)
        self.inputs = cache.position.new_zeros((1, width))
        self.parents = cache.position.new_zeros(width)
        self.paths = cache.position.new_zeros((width, self.cols))
        self.depth = cache.position.new_zeros(width)
        self.selected = cache.position.new_zeros(1)
        self.verified = cache.position.new_zeros(width)
        self.offsets = cache.axis[: self.cols]
        self.hist = {
            (kind, slot): t.new_zeros((width, *t.shape))
            for kind, store in enumerate((cache.conv_states, cache.recurrent_states))
            for slot, t in store.items()
        }
        self.kv = {
            (kind, slot): t.new_zeros((1, t.size(1), width, t.size(3)))
            for kind, store in enumerate((cache.key_cache, cache.value_cache))
            for slot, t in store.items()
        }

    def stage(self, tree):
        # Pad unused lanes as independent root queries. Never walk them.
        pad = self.width - len(tree)
        if pad < 0 or max(tree.depth) >= self.cols:
            raise ValueError("tree exceeds graph")
        paths = []
        for mask in tree.tree_mask:
            path = [j for j, yes in enumerate(mask) if yes]
            paths.append(path + [0] * (self.cols - len(path)))
        paths.extend([[0] * self.cols] * pad)
        self.inputs.copy_(
            torch.tensor([tree.tokens + (tree.tokens[0],) * pad], device="cpu")
        )
        self.parents.copy_(
            torch.tensor((0,) + tree.parent[1:] + (0,) * pad, device="cpu")
        )
        self.paths.copy_(torch.tensor(paths, device="cpu"))
        self.depth.copy_(torch.tensor(tree.pos_delta + (0,) * pad, device="cpu"))

    def _write_path(self, slot, path, depth):
        # Place each ancestor at the same physical offset as scalar decode.
        # Future columns are zero and masked, including padded lanes.
        active = (self.offsets <= depth).view(1, 1, -1, 1)
        index = self.cache.position + self.offsets
        for kind, store in enumerate((self.cache.key_cache, self.cache.value_cache)):
            data = self.kv[kind, slot].index_select(2, path)
            store[slot].index_copy_(2, index, data.masked_fill_(~active, 0))

    def attend(self, layer, x, slot):
        def heads(op, n):
            return op(x).view(1, self.width, n, layer.head_dim).transpose(1, 2)

        q = heads(layer.q_proj, layer.num_heads)
        self.kv[0, slot].copy_(heads(layer.k_proj, layer.num_kv_heads))
        self.kv[1, slot].copy_(heads(layer.v_proj, layer.num_kv_heads))
        out = []
        for i in range(self.width):
            self._write_path(slot, self.paths[i], self.depth[i : i + 1])
            mask = (
                self.cache.axis <= self.cache.position + self.depth[i : i + 1]
            ).view(1, 1, 1, -1)
            out.append(
                F.scaled_dot_product_attention(
                    q[:, :, i : i + 1].contiguous(),
                    self.cache.key_cache[slot],
                    self.cache.value_cache[slot],
                    attn_mask=mask,
                    scale=layer.scale,
                    enable_gqa=True,
                )
            )
        return layer.o_proj(
            torch.cat(out, 2).transpose(1, 2).reshape(1, self.width, -1)
        )

    def delta(self, layer, x, slot, original, kwargs):
        ops = [getattr(layer, k + "_proj") for k in ("z", "v", "k", "q", "b", "a")]
        projected = [op(x) for op in ops]
        outputs = []
        live = [self.cache.conv_states[slot], self.cache.recurrent_states[slot]]
        with patches() as patch:
            patch(layer.out_proj, lambda t: t)
            for i, row in enumerate(x.split(1, dim=1)):
                if i:
                    for kind, dst in enumerate(live):
                        dst.copy_(
                            self.hist[kind, slot].index_select(
                                0, self.parents[i : i + 1]
                            )[0]
                        )
                for op, values in zip(ops, projected):
                    patch(op, lambda _, v=values[:, i : i + 1]: v)
                outputs.append(original(row, slot=slot, **kwargs))
                for kind, dst in enumerate(live):
                    self.hist[kind, slot][i].copy_(dst)
        return layer.out_proj(torch.cat(outputs, dim=1))

    def commit(self, current):
        for kind, store in enumerate(
            (self.cache.conv_states, self.cache.recurrent_states)
        ):
            for slot, t in store.items():
                t.copy_(self.hist[kind, slot].index_select(0, self.selected)[0])
        depth = self.depth.index_select(0, self.selected)
        path = self.paths.index_select(0, self.selected)[0]
        for slot in self.cache.key_cache:
            self._write_path(slot, path, depth)
        self.cache.position.add_(depth + 1)
        current.copy_(self.verified.index_select(0, self.selected).view(1, 1))


@contextmanager
def patches():
    """Override only instance forwards, including any prior native bindings."""
    old = {}

    def patch(layer, fn):
        if layer not in old:
            old[layer] = vars(layer).get("forward")
        layer.forward = fn

    try:
        yield patch
    finally:
        for layer, fn in old.items():
            if fn is None:
                del layer.forward
            else:
                layer.forward = fn


@contextmanager
def batched(model, buf, native, runtime, lib):
    net = model.model
    width = buf.width

    def adapter(layer, x):
        # Shipped BF16 MMA has N=8. Keep its reduction order for every row.
        return torch.cat(
            [native.linear(t, layer.weight, layer.bias) for t in x.split(8, dim=1)],
            dim=1,
        )

    def norm(original, x):
        if x.ndim == 3 and x.size(1) == width:
            return torch.cat([original(t) for t in x.split(1, dim=1)], dim=1)
        return original(x)

    with patches() as patch:
        adapters = projections = 0
        for name, layer in model.named_modules():
            if type(layer) is runtime.PackedLinear:
                patch(layer, lambda x, l=layer: project(lib, l, x))
                projections += 1
            elif name.endswith(
                (
                    "loop_conditioning.down_proj",
                    "loop_conditioning.up_proj",
                    "state_update.proj",
                )
            ):
                patch(layer, lambda x, l=layer: adapter(l, x))
                adapters += 1
            elif type(layer) is type(net.norm_f):
                patch(layer, lambda x, f=layer.forward: norm(f, x))
        if (adapters, projections) != (77, 232):
            raise RuntimeError("adapter or projection inventory changed")
        for block in net.layers:
            m = block.mixer
            if block.layer_type == "linear_attention":
                patch(
                    m,
                    lambda x, *, slot, l=m, f=m.forward, **kw: buf.delta(
                        l, x, slot, f, kw
                    ),
                )
            elif block.layer_type == "full_attention":
                patch(m, lambda x, *, slot, l=m, **kw: buf.attend(l, x, slot))
            elif block.layer_type != "mlp":
                raise ValueError("unsupported mixer")
        yield


def capture_tree(session, width, native, runtime, lib):
    buf = Branches(session.cache, width)

    def verify():
        with batched(session.model, buf, native, runtime, lib):
            scores = session.logits(buf.inputs)
            buf.verified.copy_(
                scores.argmax(-1).masked_fill(~scores.isfinite().all(-1), -1)
            )

    block = session.capture(verify)
    restore = session.capture(lambda: buf.commit(session.current))
    return buf, block, restore


def generate_tree(session, graphs, synchronize=None):
    import time

    if synchronize is None:
        synchronize = torch.cuda.synchronize
    buf, block, restore = graphs
    session.reset()
    ids = []
    steps = blocks = branched = 0
    synchronize()
    start = time.monotonic()
    automaton = DAWG(session.ids)
    while len(ids) < session.limit:
        remaining = session.limit - len(ids)
        tree = (
            automaton.draft_tree(max_nodes=buf.width, **POLICY)
            if remaining >= buf.width
            else None
        )
        if tree is None or len(tree) == 1:
            session.full.replay()
            emitted = (session.current.item(),)
        else:
            buf.stage(tree)
            block.replay()
            preds = buf.verified.tolist()
            if min(preds) < 0:
                raise ArithmeticError("nonfinite tree logit")
            commit = walk(tree, preds.__getitem__, EOS, remaining)
            emitted = commit.emitted
            buf.selected.fill_(commit.accepted_node_indices[-1])
            restore.replay()
            blocks += 1
            branched += int(len(set(tree.parent[1:])) < len(tree) - 1)
        if min(emitted) < 0:
            raise ArithmeticError("nonfinite scalar logit")
        steps += 1
        ids.extend(emitted)
        for token in emitted:
            automaton.extend(token)
        if ids[-1] in EOS:
            break
    synchronize()
    end = time.monotonic()
    if (
        session.pos.item() != len(session.ids) + len(ids) - 1
        or session.current.item() != ids[-1]
    ):
        raise RuntimeError("tree cache cursor")
    return dict(
        ids=ids,
        tokens=len(ids),
        start=start,
        end=end,
        tok_s=len(ids) / (end - start),
        blocks=blocks,
        branched=branched,
        steps=steps,
        accepted=len(ids) - steps,
        bypass_rate=1 - blocks / steps,
        snapshot_bytes=sum(x.nbytes for x in buf.hist.values()),
    )
