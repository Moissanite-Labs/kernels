import ctypes as ct
import os
import torch
import triton
import triton.language as tl
from data import check, timed


@triton.jit
def _gate(A, H, OUT, N: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    i = row * N + lane
    delta = tl.load(H + i, lane < N, other=0).to(tl.float32) - tl.load(
        A + i, lane < N, other=0
    ).to(tl.float32)
    tl.store(OUT + row, tl.sum(delta * delta, axis=0) >= LIMIT * N)


def capture(fn, stream):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = fn()
    return graph, result


class Runner:
    """The first graph owns the intermediates referenced by the second."""

    def __init__(self, m, inputs, batch, policy, limit, stream, single=False):
        self.single = single
        self.late = None
        check(not single or batch == 1, "single stream")
        self.stream = stream
        self.x = x = inputs[:batch].clone()
        self.host = host = torch.empty(1, pin_memory=True, dtype=torch.int32)
        self.flags = flags = torch.empty(
            batch, device="cuda", dtype=torch.int32 if single else torch.uint8
        )
        self.second = None

        def prefix():
            args = m.encode(x)
            a = m.step(torch.zeros_like(args[1]), *args)
            h = m.step(a, *args)
            if policy == "adaptive":
                n = h[0].numel()
                _gate[(batch,)](
                    a.contiguous(),
                    h.contiguous(),
                    flags,
                    n,
                    limit,
                    triton.next_power_of_2(n),
                )
                count = flags if single else flags.sum(dtype=torch.int32).view(1)
                host.copy_(count, non_blocking=True)
            elif policy in ("fixed", "eight"):
                for _ in range(3 if policy == "eight" else 1):
                    h = m.step(m.step(h, *args), *args)
            return m.answer(h).contiguous(), h, args

        self.first, self.keep = capture(prefix, stream)
        self.out, h, args = self.keep
        if policy == "adaptive":
            self.first.replay()

            def suffix():
                if batch == 1:
                    z = m.answer(m.step(m.step(h, *args), *args))
                    if single:
                        return z
                    self.out.copy_(z)
                else:
                    # Fixed capacity for the balanced test blocks. The host checks
                    # overflow. Mask padding if fewer than half need another step.
                    active = flags.topk(batch // 2, sorted=False).indices
                    partial = m.encode(x.index_select(0, active))
                    z = h.index_select(0, active)
                    y = m.answer(m.step(m.step(z, *partial), *partial))
                    take = flags.index_select(0, active).bool()
                    self.out.index_copy_(
                        0,
                        active,
                        torch.where(take, y, self.out.index_select(0, active)),
                    )

            self.second, self.late = capture(suffix, stream)
        self.lib = ct.CDLL(os.environ["NATIVE_LIB"])
        self.call = self.lib.single if single else self.lib.dispatch
        self.call.argtypes = [ct.c_void_p] * 10 + [ct.c_size_t] * 4
        self.call.restype = ct.c_int

    def measure(self, s, inputs, repeats):
        b = len(self.x)
        check(inputs.is_contiguous() and len(inputs) % b == 0, "batch")
        n = len(inputs) * repeats
        outputs = self.out.new_empty((n, *self.out.shape[1:]))
        flags = (
            torch.empty(n, dtype=torch.uint8)
            if self.single
            else self.flags.new_empty(n)
        )
        base = [
            self.stream.cuda_stream,
            self.first.raw_cuda_graph_exec(),
            self.second.raw_cuda_graph_exec() if self.second else None,
            self.host.data_ptr(),
            inputs.data_ptr(),
            self.x.data_ptr(),
            self.out.data_ptr(),
        ]
        calls = [
            base
            + [
                outputs[i].data_ptr(),
                (self.late if self.late is not None else self.flags).data_ptr(),
                flags[i].data_ptr(),
                len(inputs) // b,
                self.x.nbytes,
                self.out.nbytes,
                b,
            ]
            for i in range(0, n, len(inputs))
        ]

        def run():
            for args in calls:
                rc = self.call(*args)
                check(rc == 0, f"dispatch {rc}")

        row = timed(s, n, run)

        def reduced(v):
            a = v.view(repeats, len(inputs), *v.shape[1:])
            check(torch.equal(a, a[:1].expand_as(a)), "repeated query mismatch")
            return a[0]

        return (
            row,
            reduced(outputs),
            reduced(flags).to(inputs.device) if self.second else None,
        )
