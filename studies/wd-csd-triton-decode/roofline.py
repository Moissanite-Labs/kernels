"""Logical global-memory traffic per layer. Reproduce DESIGN_AND_BOUNDS.md tables."""
HQ, HKV, D, BC, SPLITS = 32, 8, 128, 32, 8


def traffic(n, active, streams):
    """All clusters full, active clusters per row, shared or independent GQA streams."""
    c = n // BC
    if n % BC or streams not in (HQ, HKV) or not 0 <= active <= c:
        raise ValueError("invalid roofline parameters")
    qkv = streams * active * BC * D
    dense = 4 * streams * n * D + 4 * HQ * D
    metadata = streams * c * (8 * D + 4)
    lists = HQ * (8 * c + 8 * active + 8)
    io = HQ * (8 * D + SPLITS * (8 * D + 8))
    split = HQ * 8 * SPLITS * (D + 2)
    fixed = metadata + lists + io + split
    return (dense, fixed + 4 * qkv, fixed + 2 * qkv + 8 * streams * active,
            fixed + 2 * qkv + 8 * streams * active * BC)


if __name__ == "__main__":
    print("streams | N | dense BF16 | sparse BF16 | INT8/cluster | INT8/token")
    for streams in (HKV, HQ):
        for size in (8, 32, 64, 128):
            n = size * 1024
            counts = traffic(n, n // (4 * BC), streams)
            times = " | ".join(f"{x:,} / {x / 448000:.2f}" for x in counts)
            print(f"{streams} | {size}K | {times}")
