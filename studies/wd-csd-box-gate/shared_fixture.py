"""Deterministic cross-screen inputs for #56 and #57. One KV head, four query heads."""
import argparse
import hashlib
import json

D, BC, N = 128, 32, 1037
LENGTHS = [0, 31, 32, 511, 512, 513, 1024, 1025, N]


def fixture():
    # Four orthogonal signed queries. All coordinates and stored keys are
    # exactly representable in BF16 and K8. Constant coordinate 127 forces KS=1.
    queries = [[0] + [(-1)**((h & i).bit_count()) for i in range(64)] + [0]*63
               for h in range(4)]
    keys = []
    for token in range(N):
        c, t = divmod(token, BC)
        x = [2 * v for v in queries[c % 4]]
        x[-1] = 127
        sign = 1 if t % 2 == 0 else -1
        if c < 32:
            for d in range(1 + 8 * (t // 2), min(9 + 8 * (t // 2), 127)):
                x[d] += sign
        if c >= 16 and not (c == 32 and t == 12):
            x[0] = sign * 64
        keys.append(x)

    # First tile has radius <= sqrt(8). The second adds large deviations
    # orthogonal to every query. The last cluster has 13 keys and no visible
    # deviation. All full stored means and box midpoints equal the centers.
    for start in range(0, N, BC):
        block = keys[start:start + BC]
        expected = [2 * v for v in queries[(start // BC) % 4]]
        expected[-1] = 127
        for d, (column, m) in enumerate(zip(zip(*block), expected)):
            if sum(column) != len(block)*m or max(column) + min(column) != 2*m:
                raise ValueError("center mismatch between layouts")
            if max(column) - m > (64 if d == 0 else 1):
                raise ValueError("bad extent")
        if start < 16*BC and any(sum((x-m)**2 for x, m in zip(row, expected)) > 8 for row in block):
            raise ValueError("first tile radius")
    cases = []
    for length in LENGTHS:
        masks = []
        for h, q in enumerate(queries):
            maxima = []
            for start in range(0, length, BC):
                scores = [sum(a*b for a, b in zip(q, key))
                          for key in keys[start:min(start + BC, length)]]
                center = 128 if start // BC % 4 == h else 0
                if any(abs(v - center) > 8 for v in scores):
                    raise ValueError("unexpected stored-key logit")
                maxima.append(max(scores))
            # The gap also leaves the padded hybrid certificate unambiguous.
            # When a target exists, one is in the first tile. Mode A supplies
            # >= 104 there. Either mode has anchor <= 136, hence tau in [84,116].
            # Non-target U <= 65 and target U >= 128. Without a target,
            # anchor <= 8 so every visible cluster stays. No live keys at 0.
            active = [i for i, m in enumerate(maxima) if m >= max(maxima) - 20]
            targets = [c for c in range(len(maxima)) if c % 4 == h]
            if active != (targets or list(range(len(maxima)))):
                raise ValueError("unexpected mask")
            masks.append(active)
        cases.append({"length": length, "hybrid_ids_by_head": masks})
    return {"D": D, "BC": BC, "N": N, "scale": 1, "margin": 20,
            "q": queries, "stored_k": keys, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true", help="write the portable JSON fixture to stdout")
    args = parser.parse_args()
    payload = json.dumps(fixture(), separators=(",", ":"), sort_keys=True) + "\n"
    digest = hashlib.sha256(payload.encode("ascii")).hexdigest()
    if digest != "ff5ecfa0a403ca1c55207782d325777aaedc3056c261660dc5644cc3bb46754c":
        raise ValueError("fixture drift")
    if args.emit:
        print(payload, end="")
    else:
        print(f"shared fixture lengths={len(LENGTHS)} sha256={digest}")
