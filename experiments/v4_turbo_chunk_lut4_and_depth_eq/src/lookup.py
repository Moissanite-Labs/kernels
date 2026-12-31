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
