def index(prompt, w):
    table = {}
    for stop in range(4, len(prompt) - w + 2):
        for size in range(4, min(12, stop) + 1):
            table[tuple(prompt[stop - size : stop])] = prompt[stop : stop + w - 1]
    return table


def draft(table, history):
    for size in range(min(12, len(history)), 3, -1):
        p = table.get(tuple(history[-size:]))
        if p:
            return p
    return None


def commit_length(proposal, predictions):
    """Include the target's correction or the bonus token after a full match."""
    if len(predictions) != len(proposal) + 1:
        raise ValueError("Expected one extra target prediction")
    return next(
        (i + 1 for i, x in enumerate(proposal) if x != predictions[i]), len(predictions)
    )


def check_parity(left, right):
    if left != right:
        i = next(
            (i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
            min(len(left), len(right)),
        )
        raise RuntimeError(f"Greedy token mismatch at offset {i}")
