# How a full-rate prefix hides backpressure

Every cell fires on each of the first 4,096 ticks, and each FIFO can sustain one
transfer per tick in isolation. The limitation appears when two branches of the
array have to make progress together.

```text
A → B
↓   ↓
C → D
```

The source stays valid and the sink stays ready. A cell issues once per tick
whenever every input has data and every output has a credit. Each FIFO of
capacity `c` starts with `m` ready items and `c−m` ready credits. A firing
reserves its outputs immediately, delivers data after the issuing cell's pipeline
delay and returns input credits after one tick. In-flight items and credits count
towards capacity. Each cell has a unit-delay, one-token issue loop.

For a data or credit edge `u → v` with initial marking `m` and delay `d`, the
zero-based firing times obey

```text
t_v(k) = max({0} ∪ {t_u(k−m) + d for incoming edges with k ≥ m}).
```

## The critical square

Use cell order A, B, C, D and FIFO order AB, BD, AC, CD. For a prefix length
`L` and deficit `g`, take delays `(2,L+g,1,1)`, fills `(2,L,2,1)` and
capacities `(3,L+g+1,3,2)`. Only BD has fewer initial data items than ticks
of latency. D consumes those L items before the first new one can arrive,
then the missing credits propagate up the other branch.

Let M and D be total marking and delay on a circuit. AB and BD forward,
then CD and AC in reverse, give M = L+4 and D = L+4+g. The opposite
square has M = 5+g and D = 5. All four two-edge circuits and all four
issue loops have M = D. The final row uses delays `(1,2,2,1)`, fills
`(0,0,2,3)` and capacities `(2,3,2,3)`.

| First tick with a stall | Critical M/D | Rate | Minimum D/M for M > 0 | Added CD slots |
|---:|---:|---:|---:|---:|
| 4096 | 4100/4101 | 4100/4101 | 5/6 | 1 |
| 8192 | 8196/8199 | 2732/2733 | 5/8 | 3 |
| 0 | 0/5 | 0 | 1/2 | 5 |

Each new slot supplies at most one credit to the deficient circuit. Consequently
D−M slots are necessary for peak rate. Placing them on CD suffices because it
raises the critical M to D without reducing any other marking. Both programs
search all smaller budgets and give the first optimum in lexicographic order.
In the last case one slot already breaks the deadlock. Five restore full rate.
After repair the minimum D/M values are 2/3, 2/5 and 3/8 respectively.
Adding credits can only decrease that minimum or leave it unchanged.
The limiting M/D reaches one in all three cases, even where startup
still contains stalls.

## Why the bound holds

Following the recurrence round a circuit gives `t(k+M) ≥ t(k)+D`. Hence the
period is at least `P = max D/M` and the rate at most `min M/D`. The
separate minimum D/M column measures the fastest circuit. To see that the
bound is attained when all M are positive, weight each edge by `d−Pm`.
No cycle has positive weight, so longest paths from a zero-cost super-source
give finite offsets `h_v ≥ h_u+d−Pm`. Induction on k, resolving edges
with m = 0 in topological order, gives `t_v(k) ≤ Pk+h_v`. The critical
circuit bounds every cell because the graph is strongly connected. This
certifies the asymptotic rate for saturated, work-conserving execution.
Deliberate idling or external stalls can lower it.

A zero-marked circuit preserves its marking on every firing, counting items
in flight. Its cells are already blocked at reset. The C kernel finds these
strongly connected components by transitive closure of the zero-marked wait
edges. A delayed first failure here must involve a throughput loss if all
cells have already fired.

## Independent checks

The C solver starts with the issue-loop rate p/q = 1 and applies
[Karp's minimum cycle mean](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1977/29121.html)
to weights `qm−pd`. With F(k,v) the minimum cost of k edges ending at v
from any start, it takes the minimum over v of the maximum over k < 4 of
`(F(4,v)−F(k,v))/(4−k)`. At a minimising v, removing a repeated-vertex
cycle from an optimal four-edge path shows its mean is at most this value,
hence equal to it. A negative mean supplies a strictly smaller M/D. Zero
certifies optimality. There are only ten elementary cycles. Swapping m and d
gives the diagnostic minimum D/M, with zero denominators unable to improve
any finite candidate.

Python enumerates elementary circuits with rational arithmetic and schedules
individual FIFO arrivals, checking the recurrence at each firing. C uses
delayed cumulative firing counts. The transcript preserves three critical
delay windows before and after each repair as hexadecimal firing masks and
run lengths, with bits 0 through 3 in cell order. Both implementations check
the 100, 1,000 and 4,096 tick prefixes and sweep all 144 fills of the last
array, including both deadlock orientations.

One timed check solves the minimum M/D on the four-cell graph with a varying
BD fill, delay and return credit count and checks the answer against the
square ratio. Timing excludes simulation and capacity search. The long
delays and preloaded FIFOs are synthetic stress cases for handshake timing.
This model carries no payloads or alignment tags and measures no device.
