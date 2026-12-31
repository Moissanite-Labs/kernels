"""Exact directed-fabric trace for independent, single-writer graph updates.

One burst at slot zero. A record occupies one arc for one slot. All outgoing
arcs can operate concurrently. Each arc has a finite FIFO sized for the whole
burst, so no backpressure or circular wait is possible. The router can enqueue
all arrivals, breaking ties by record index. Headers, placement, energy, local
writes and delivery acknowledgements are outside this transport model.
"""

from collections import deque
from hashlib import sha256
import json
import sys

N = 432
RECORD = 16
# Foundation-0/math0 at 2cdcd754, d_3_6.json. Digest covers compact JSON adj.
GENERATORS = (
    (0, 1, 2, 4, 5, 3, 8, 6, 7),
    (6, 3, 0, 1, 7, 4, 5, 2, 8),
    (0, 3, 6, 4, 7, 1, 8, 2, 5),
)
ADJ_SHA = "d9345dbc79dc17fb40ca2f555ade0c53856378bc260c8c24c1adedb5fe9db2fd"


def cayley():
    group = [tuple(range(9))]
    index = {group[0]: 0}
    adj = []
    for p in group:
        row = []
        for g in GENERATORS:
            q = tuple(g[i] for i in p)
            if q not in index:
                index[q] = len(group)
                group.append(q)
            row.append(index[q])
        adj.append(row)
    if sha256(json.dumps(adj, separators=(",", ":")).encode()).hexdigest() != ADJ_SHA:
        raise ValueError("Cayley adjacency drift")
    return adj


def shortest_paths(adj):
    """Use ascending neighbor IDs to resolve BFS ties on each fabric."""
    for start in range(N):
        path = {start: (start,)}
        todo = deque([start])
        while todo:
            u = todo.popleft()
            for v in sorted(adj[u]):
                if v not in path:
                    path[v] = path[u] + (v,)
                    todo.append(v)
        if len(path) != N:
            raise ValueError("unreachable rank")
        yield path


def trace(skew):
    """Trace rows are (origin, unique key). The owner is key modulo N."""
    for j in range(4 * N):
        wave, origin = divmod(j, N)
        owner = (37 * origin + 53 * wave + 11) % N
        if skew and wave != 0:
            owner = 0
        yield origin, j * N + owner


def simulate(adj, paths, events, relay):
    """Return byte counts, delivery slots, peak FIFO depth and routes."""
    routes = []
    for s, key in events:
        t = key % N
        routes.append(paths[s][0] + paths[0][t][1:] if relay else paths[s][t])
    loads = {(u, v): 0 for u in range(N) for v in adj[u]}
    queues = {}
    ready = list(range(len(events)))
    pos = [0] * len(events)
    arrival = [-1] * len(events)
    slot = peak = 0
    while ready or queues:
        for j in sorted(ready):
            p = pos[j]
            if p + 1 == len(routes[j]):
                arrival[j] = slot
                continue
            arc = routes[j][p:p + 2]
            queue = queues.setdefault(arc, deque())
            queue.append(j)
            peak = max(peak, len(queue))
        ready = []
        for arc, queue in list(queues.items()):
            j = queue.popleft()
            if not queue:
                del queues[arc]
            loads[arc] += RECORD
            pos[j] += 1
            ready.append(j)
        slot += 1
    hops = sum(len(path) - 1 for path in routes)
    if min(arrival) < 0 or peak > len(events) or sum(loads.values()) != RECORD * hops:
        raise ValueError("packet conservation")
    if max(arrival) * RECORD < max(loads.values()):
        raise ValueError("link capacity")
    return loads, arrival, peak, routes


def main():
    kautz = [[(-3 * u - i) % N for i in (1, 2, 3)] for u in range(N)]
    print("fabric workload schedule payload_B arc_B peak_arc_B peak_fifo p50 p99 makespan")
    for name, adj in (("cayley", cayley()), ("kautz", kautz)):
        paths = list(shortest_paths(adj))
        for workload in ("uniform", "skew"):
            events = list(trace(workload == "skew"))
            for schedule in ("direct", "relay0"):
                tag = (name, workload, schedule)
                loads, times, peak, routes = simulate(adj, paths, events, schedule == "relay0")
                order = sorted(times)
                n = len(order)
                print(*tag, RECORD * n, sum(loads.values()), max(loads.values()), peak,
                      order[(50 * n - 1) // 100], order[(99 * n - 1) // 100], order[-1])
                if "--detail" in sys.argv:
                    for (u, v), count in sorted(loads.items()):
                        print("arc", *tag, u, v, count)
                    for j, (s, key) in enumerate(events):
                        print("packet", *tag, j, s, key, RECORD, times[j], *routes[j])


if __name__ == "__main__":
    main()
