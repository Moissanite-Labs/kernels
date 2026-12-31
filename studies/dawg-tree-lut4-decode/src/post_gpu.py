"""Run the same six arms and telemetry with only the tree runtime optimized."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import live_gpu
from live_gpu import b

original = live_gpu.extended


def optimized(tasks, out, uid, torch):
    import fast_tree
    from v4_turbo import native

    probe = b.kernel_probe

    def probes(model, runtime, tree, lib, torch):
        shapes = probe(model, runtime, tree, lib, torch)
        fast_tree.install(tree, model, runtime, native, lib, torch, out)
        return shapes

    b.kernel_probe = probes
    return original(tasks, out, uid, torch)


if __name__ == "__main__":
    live_gpu.HERE = HERE
    live_gpu.extended = optimized
    live_gpu.main()
