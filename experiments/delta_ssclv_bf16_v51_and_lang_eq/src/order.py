"""Record the reference GEMV launch geometry for the three adapter shapes."""

import torch
from data import save


def run(s, mode):
    stream = torch.cuda.Stream()
    result = {}
    s.tokens = 0
    with torch.cuda.stream(stream):
        for n, k in [(256, 3072), (3072, 256), (3072, 3072)]:
            w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
            b = torch.randn(n, dtype=w.dtype, device="cuda") if n == k else None
            x = torch.randn(1, 1, k, dtype=w.dtype, device="cuda")
            for _ in range(3):
                torch.nn.functional.linear(x, w, b)
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(g, stream=stream):
                torch.nn.functional.linear(x, w, b)
            g.instantiate()
            g.replay()
            s.tokens += 4
            result[str(n) + "x" + str(k)] = [
                {
                    field: node[field]
                    for field in (
                        "kernel_name",
                        "grid_dim",
                        "block_dim",
                        "shared_mem_bytes",
                    )
                }
                for node in g.get_graph_data()["nodes"]
            ]
            # The unit survives only if the two large terms cancel first.
            x.fill_(1)
            if b is not None:
                b.zero_()
            for j in (
                1,
                2,
                3,
                4,
                7,
                8,
                15,
                16,
                24,
                32,
                48,
                64,
                96,
                128,
                192,
                256,
                512,
                1024,
                2048,
                2816,
            ):
                if j >= k:
                    continue
                outputs = []
                for offset in range(0, k, n):
                    w.zero_()
                    w[:, 0] = 2**28
                    w[:, j] = -(2**28)
                    w[:, offset : offset + n].diagonal().fill_(1)
                    outputs.append(torch.nn.functional.linear(x, w, b).view(-1))
                    s.tokens += 1
                small = torch.cat(outputs)[:k] == 0
                small[0] = True
                small[j] = True
                lost = small.nonzero().flatten().tolist()
                result[f"{n}x{k}-{j}"] = [len(lost), lost[:32], lost[-8:]]
    stream.synchronize()
    save("order-" + mode + ".json", result)
    print(result)
