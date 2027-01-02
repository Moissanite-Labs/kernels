import ctypes as ct
import os
import torch
from data import check, timed


def capture(fn, stream):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = fn()
    return graph, result


class Runner:
    def __init__(self, model, inputs, passes, limit, stream):
        self.single = True
        self.stream = stream
        self.host = torch.empty(1, pin_memory=True, dtype=torch.int32)
        self.flags = torch.empty(1, device="cuda", dtype=torch.int32)
        self.x = inputs[:1].clone()
        self.second = self.late = None

        def prefix():
            path = model.path(self.x, passes)
            logits = model.read(path[-1][:, -1])
            if limit is not None:
                score = model.confidence(logits)
                self.flags.copy_(score < limit)
                self.host.copy_(self.flags, non_blocking=True)
            return logits, path[-1]

        self.first, self.keep = capture(prefix, stream)
        self.out, h = self.keep
        if limit is not None:
            self.first.replay()

            def suffix():
                return model.read(model.step(model.step(h, self.x), self.x)[:, -1])

            self.second, self.late = capture(suffix, stream)
        self.lib = ct.CDLL(os.environ["NATIVE_LIB"])
        self.call = self.lib.single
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
        if n == 512:
            s.warmups = getattr(s, "warmups", []) + [row]

        def reduced(v):
            a = v.view(repeats, len(inputs), *v.shape[1:])
            check(torch.equal(a, a[:1].expand_as(a)), "repeated query mismatch")
            return a[0]

        return (
            row,
            reduced(outputs),
            reduced(flags).to(inputs.device) if self.second else None,
        )
