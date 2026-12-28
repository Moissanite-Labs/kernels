import sys, torch
from common import *

sys.path.insert(0, str(A))
import gemma4_lut4 as rt
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from transformers.cache_utils import KVSharingDict
from torch.nn import functional as F

BF = torch.bfloat16


def batch(windows):
    y = torch.tensor(windows, dtype=torch.long)
    return F.pad(y[:, :-1], (1, 0), value=2), y


def teacher():
    m = rt.architecture(A, "cpu")
    with safe_open(T / FILE, framework="pt") as f:
        state = {
            k: f.get_tensor(k.replace("model.", "model.language_model.", 1))
            for k in m.state_dict()
            if k != "lm_head.weight"
        }
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    m.load_state_dict(state, strict=True, assign=True)
    return m.eval()


def packed():
    return rt.load_packed(A, "cpu")


def push(mod):
    mod.cuda()
    for m in mod.modules():
        if isinstance(m, rt.PackedLinear):
            m.fast = True


def pop(mod):
    mod.to("meta")


def embed(core, ids):
    # Both lookup tables remain mapped on CPU. Round the gather as in the runtime.
    def lookup(emb):
        if isinstance(emb, rt.PackedEmbedding):
            emb.embed_scale = emb.embed_scale.cuda()
            return emb(ids)
        return F.embedding(ids, emb.weight).cuda() * emb.embed_scale.cuda()

    return lookup(core.embed_tokens), lookup(core.embed_tokens_per_layer).view(
        *ids.shape, 42, 256
    )


def rope(core, x):
    pos = torch.arange(x.shape[1], device="cuda")[None]
    core.rotary_emb.cuda()
    return pos, {k: core.rotary_emb(x, pos, k) for k in core.unique_layer_types}


def step(layer, i, x, ple, kv, pos, pe):
    a = layer.self_attn
    kind = a.layer_type
    check(
        a.is_kv_shared_layer == (i >= 24) and a.store_full_length_kv == (i in (22, 23)),
        "KV mode",
    )
    if i >= 24:
        check(
            not hasattr(a, "k_proj")
            and not hasattr(a, "v_proj")
            and reference["sharing"]["reuse"][str(i)]
            == dict(sliding_attention=22, full_attention=23)[kind],
            "KV routing",
        )
        before = kv[kind]
    check(x.shape[1] <= 512, "within sliding window")
    out = layer(
        x,
        ple[:, :, i, :],
        shared_kv_states=kv,
        position_embeddings=pe[kind],
        attention_mask=None,
        position_ids=pos,
        cache=None,
        use_cache=False,
    )
    if i in (22, 23):
        check(kind in kv, "missing kv")
    if i >= 24:
        check(kv[kind] is before, "overwrote shared KV")
    return out


def capped(head, x):
    return torch.tanh(head(x) / 30) * 30


def changes(label):
    return load_file(str(TMP / (label + ".safetensors")))


def install(model, delta):
    for k, v in delta.items():
        if k == NORM:
            model.model.norm.weight.copy_(v)
        else:
            model.get_submodule(k.removesuffix(".scales_f16")).scales.copy_(v)


def hash_tensor(x):
    return digest(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
