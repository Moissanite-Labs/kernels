"""Tiny hidden dimensions, entire release layer schedule. No CUDA-linked torch."""

import ast
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from workloads import RELEASE, sha
from dawg_tree import draft_tree

tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
wheel = next(
    Path.home().glob(
        f".cache/uv/wheels-v*/index/*/torch/2.15.0+cpu-{tag}-{tag}-manylinux_2_28_x86_64"
    ),
    None,
)
folder = Path(os.environ["CPU_TORCH_ROOT"]) if "CPU_TORCH_ROOT" in os.environ else wheel
if (
    folder is None
    or "+cpu" not in (folder / "torch/version.py").read_text()
    or any((folder / "torch/lib").glob("*cuda*"))
):
    raise RuntimeError("provide CPU_TORCH_ROOT containing a CPU-only torch wheel")
sys.path.insert(0, str(folder))
import torch
from torch import nn
import torch.nn.functional as F
import tree_runtime as impl


def check(ok, why):
    if not ok:
        raise ValueError(why)


class StandIn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg


def architecture():
    # Execute actual release functions and classes without loading transformers,
    # the Triton backend, any checkpoint tensors or any GPU-enabled libraries.
    path = RELEASE / "modeling_dory2.py"
    check(
        sha(path) == "4c7ebd4c2aabe2d48fea9739d20a683c63bdd0052a24197946f8eeba18f6cecf",
        "source",
    )
    code = ast.parse(path.read_text())
    code.body = [
        s
        for s in code.body
        if isinstance(s, (ast.ClassDef, ast.FunctionDef, ast.Assign))
        or isinstance(s, ast.ImportFrom)
        and s.module == "__future__"
        or isinstance(s, ast.Import)
        and s.names[0].name == "math"
    ]
    ns = dict(
        nn=nn,
        F=F,
        torch=torch,
        Dory2Config=SimpleNamespace,
        PreTrainedModel=StandIn,
        GenerationMixin=object,
    )
    exec(compile(code, "release-model", "exec"), ns)
    return SimpleNamespace(**ns)


def linear(x, w, b):
    return torch.cat([F.linear(t, w, b) for t in x.split(1, dim=1)], 1)


class Packed(nn.Linear):
    def forward(self, x):
        return linear(x, self.weight, self.bias)


def control_test():
    """Drive the real graph orchestration with a CPU prefix oracle."""
    from workloads import cases, LIMIT
    from run_gpu_bench import ARMS, compare, summary

    records = []
    exercises = 0
    blocks = 0
    for name, regime, ids, target in cases(True):
        rows = {}
        for arm in ARMS:
            if arm.startswith("tree"):
                pos = torch.tensor([len(ids) - 1])
                empty = SimpleNamespace(
                    position=pos,
                    axis=torch.arange(len(ids) + LIMIT),
                    conv_states={},
                    recurrent_states={},
                    key_cache={},
                    value_cache={},
                )
                buf = impl.Branches(empty, int(arm[4:]))
                current = torch.tensor([[ids[-1]]])

                def offset():
                    return pos.item() - (len(ids) - 1)

                def scalar():
                    current.fill_(target[offset()])
                    pos.add_(1)

                def classify():
                    start = offset()
                    check(buf.inputs[0, 0].item() == current.item(), "pending root")
                    for j, d in enumerate(buf.depth.tolist()):
                        # Give off-path branches a distinct legal prediction.
                        ancestry = buf.paths[j, 1 : d + 1]
                        correct = (
                            buf.inputs[0, ancestry].tolist()
                            == target[start : start + d]
                        )
                        tok = (
                            target[start + d]
                            if correct and start + d < len(target)
                            else 0
                        )
                        buf.verified[j] = tok

                session = SimpleNamespace(
                    ids=ids,
                    pos=pos,
                    current=current,
                    limit=LIMIT,
                    reset=lambda: None,
                    full=SimpleNamespace(replay=scalar),
                )
                graphs = (
                    buf,
                    SimpleNamespace(replay=classify),
                    SimpleNamespace(replay=lambda: buf.commit(current)),
                )
                result = impl.generate_tree(session, graphs, synchronize=lambda: None)
                actual = result["ids"]
                exercises += 1
                blocks += result["blocks"]
            else:
                actual = target
            rows[arm] = dict(
                ids=actual,
                cache_sha256="test",
                tokens=len(actual),
                start=0,
                end=1,
                tok_s=len(actual),
                energy=dict(energy_wh_run=1.0),
            )
        compare(rows)
        records.append(dict(name=name, regime=regime, runs=rows))
    check(summary(records)["cold"]["tree16"]["cold_pass"], "valid control")
    for field, bad in (("ids", []), ("cache_sha256", "changed")):
        broken = copy.deepcopy(rows)
        broken["tree8"][field] = bad
        try:
            compare(broken)
        except RuntimeError:
            continue
        raise ValueError("missing parity gate")
    for item in records:
        item["runs"]["tree12"]["end"] = 1.02
    check(
        not summary(records)["cold"]["tree12"]["cold_pass"], "missing regression gate"
    )
    return dict(controllers=exercises, blocks=blocks)


@torch.inference_mode()
def test():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    arch = architecture()
    cfg = json.loads((RELEASE / "config.json").read_text())
    cfg.update(
        hidden_size=16,
        initializer_range=0.0162,
        head_dim=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=32,
        linear_num_value_heads=4,
        linear_value_head_dim=4,
        linear_num_key_heads=2,
        linear_key_head_dim=4,
        loop_conditioning_hidden_size=8,
        loop_adapter_rank=8,
        vocab_size=32,
        use_analytic_kv_gauge_adapter=False,
    )
    model = nn.Module()
    net = model.model = arch.Dory2Model(SimpleNamespace(**cfg))
    for block in net.layers:
        block.mixer.use_triton_gdp = False
        for name, m in list(block.mixer.named_children()):
            if isinstance(m, nn.Linear):
                m.__class__ = Packed
    model.lm_head = Packed(16, 32, bias=False)
    model.apply(net._init_weights)
    model.bfloat16().eval()
    net.precompute_loop_conditioning(4)
    impl.project = lambda lib, layer, x: layer.__class__.forward(layer, x)
    baseline = arch.Dory2Cache()
    net(input_ids=torch.tensor([[5, 6, 7, 8]]), past_key_values=baseline)
    baseline.tokens = 4
    baseline.position = torch.tensor([4])
    baseline.axis = torch.arange(24)
    for store in (baseline.key_cache, baseline.value_cache):
        for slot, k in store.items():
            store[slot] = F.pad(k, (0, 0, 0, 20))
    check(
        (
            len(baseline.conv_states),
            len(baseline.recurrent_states),
            len(baseline.key_cache),
        )
        == (56, 56, 15),
        "slots",
    )
    total = 0
    noncontiguous = 0

    def run(cache, ids):
        return model.lm_head(net(input_ids=ids, past_key_values=cache)[0])

    for width in (8, 12, 16):
        tree = draft_tree(
            [1, 2, 3, 4, 1, 2, 5, 7, 1, 2, 5, 8, 1, 2], max_nodes=width, max_depth=4
        )
        cache = copy.deepcopy(baseline)
        buf = impl.Branches(cache, width)
        buf.stage(tree)
        with impl.batched(
            model,
            buf,
            SimpleNamespace(linear=linear),
            SimpleNamespace(PackedLinear=Packed),
            None,
        ):
            outputs = run(cache, buf.inputs)
        check(bool(outputs.isfinite().all()), "finite")
        buf.verified.copy_(outputs[0].argmax(-1))
        for i in range(len(tree)):
            path = []
            j = i
            while j >= 0:
                path.insert(0, j)
                j = tree.parent[j]
            noncontiguous += int(path != list(range(len(path))))
            scalar = copy.deepcopy(baseline)
            for j in path:
                expected = run(scalar, torch.tensor([[tree.tokens[j]]]))
                scalar.position += 1
            check(
                torch.equal(outputs[:, i : i + 1], expected),
                f"logits width {width}, row {i}",
            )
            buf.selected.fill_(i)
            cache.position.fill_(4)
            current = torch.zeros((1, 1), dtype=torch.long)
            buf.commit(current)
            check(
                torch.equal(scalar.position, cache.position)
                and torch.equal(current, expected.argmax(-1)),
                "cursor",
            )
            for key in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
                for slot, t in getattr(scalar, key).items():
                    check(
                        torch.equal(t, getattr(cache, key)[slot]),
                        f"{key} {slot} row {i}",
                    )
            total += 1
    check(noncontiguous > 0, "missing branch")
    ctrl = control_test()
    check(
        not any(
            lib in Path("/proc/self/maps").read_text()
            for lib in ("libcuda.so", "libcudart", "libtorch_cuda")
        ),
        "CUDA loaded",
    )
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                simulation=ctrl,
                rows=total,
                noncontiguous=noncontiguous,
                slots_per_row=142,
                widths=[8, 12, 16],
                mismatches=0,
                cuda_libraries=False,
            )
        )
    )


if __name__ == "__main__":
    test()
