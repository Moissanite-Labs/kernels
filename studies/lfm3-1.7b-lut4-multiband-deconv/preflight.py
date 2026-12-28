"""Check the pinned offline teacher with the installed native LFM3 implementation."""

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = "f72dfe953f534820b0cbbbff63b003fd2d43ced5"
DEFAULT_SNAPSHOT = (
    Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    / "models--LiquidAI--LFM3-1.7B/snapshots"
    / REVISION
)
SOURCE = Path(os.environ.get("LFM3_BASE_MODEL", DEFAULT_SNAPSHOT))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not sys.flags.isolated:
        raise RuntimeError("Run offline under guard.sh")
    path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else SOURCE
    cache = {
        f.name: {"bytes": f.stat().st_size, "sha256": sha(f)}
        for f in sorted(path.iterdir())
        if f.is_file()
    }
    cfg = json.loads((path / "config.json").read_text())
    report = {
        "repo": "LiquidAI/LFM3-1.7B",
        "revision": path.name,
        "files": cache,
        "layers": cfg["layer_types"],
        "bos": cfg["bos_token_id"],
        "python": sys.version.split()[0],
    }
    print(report, flush=True)

    def probe(key, func):
        try:
            obj = func()
        except (
            OSError,
            ValueError,
            RuntimeError,
            ImportError,
            TypeError,
            AttributeError,
        ) as exc:
            report[key] = {
                "ok": False,
                "error": type(exc).__name__,
                "message": str(exc)
                .replace(str(path), "<snapshot>")
                .replace(str(Path.home()), "~")[:1200],
            }
            print(key, report[key], flush=True)
            return None
        report[key] = {"ok": True, "cls": type(obj).__name__}
        print(key, report[key], flush=True)
        return obj

    def libraries():
        import torch
        import transformers

        report.update(torch=torch.__version__, transformers=transformers.__version__)
        return transformers

    tf = probe("libraries", libraries)
    if tf:
        kw = {"local_files_only": True, "trust_remote_code": False}
        config = probe("config", lambda: tf.AutoConfig.from_pretrained(path, **kw))

        def skeleton():
            import torch

            with torch.device("meta"):
                m = tf.AutoModelForCausalLM.from_config(config, trust_remote_code=False)
            linears = {
                n: [l.out_features, l.in_features]
                for n, l in m.model.named_modules()
                if isinstance(l, torch.nn.Linear)
            }
            report.update(
                linears=linears,
                parameters=sum(p.numel() for p in m.parameters()),
                final_norm="model.embedding_norm.weight"
                if hasattr(m.model, "embedding_norm")
                else None,
            )
            return m

        if config is not None:
            probe("native_meta", skeleton)
        tok = probe("tokenizer", lambda: tf.AutoTokenizer.from_pretrained(path, **kw))
        if tok is not None:
            probe("encode", lambda: tok.encode("A short offline check."))

        def teacher():
            import torch

            return tf.AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.bfloat16, **kw
            ).eval()

        probe("teacher", teacher)
    out = HERE / "results/preflight.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0 if all(report.get(k, {}).get("ok") for k in ("encode", "teacher")) else 1


if __name__ == "__main__":
    sys.exit(main())
