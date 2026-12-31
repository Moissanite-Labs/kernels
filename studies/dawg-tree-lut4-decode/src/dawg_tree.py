"""Online integer SAM and target-only tree decoding. No tensor dependencies.

A prefix endpoint is stored once in the inverse suffix-link tree. Its ancestors
are exactly the classes that receive the endpoint. Thus updates are amortized
constant under the usual hash table assumption, including clone splits. Counts
and maxima are lazy subtree aggregates, never stale. Reading an uncached
aggregate costs O(subtree size), cached reads O(1) until the next extend.
"""

from heapq import heappop, heappush
from math import exp, isfinite
from typing import NamedTuple


class Tree(NamedTuple):
    tokens: tuple
    parent: tuple
    depth: tuple
    pos_delta: tuple
    tree_mask: tuple

    def __len__(self):
        return len(self.tokens)


class Commit(NamedTuple):
    emitted: tuple
    accepted_node_indices: tuple  # Includes pending root. Excludes final prediction.


class State:
    __slots__ = ("length", "link", "edges", "children", "end", "epoch", "aggregate")

    def __init__(self, length, end=None):
        self.length = length
        self.link = -1
        self.edges = {}
        self.children = {}
        self.end = end
        self.epoch = -1
        self.aggregate = None


class DAWG:
    __slots__ = ("states", "last", "size", "token")

    def __init__(self, context=()):
        self.states = [State(0, -1)]
        self.last = self.size = 0
        self.token = None
        for token in context:
            self.extend(token)

    def _attach(self, child, parent):
        states = self.states
        old = states[child].link
        if old >= 0:
            del states[old].children[child]
        states[child].link = parent
        states[parent].children[child] = None

    def extend(self, tok_id):
        if type(tok_id) is not int:
            raise TypeError("expected integer token")
        states = self.states
        p, cur = self.last, len(states)
        states.append(State(self.size + 1, self.size))
        while p >= 0 and tok_id not in states[p].edges:
            states[p].edges[tok_id] = cur
            p = states[p].link
        target = 0
        if p >= 0:
            q = states[p].edges[tok_id]
            target = q
            if states[p].length + 1 < states[q].length:
                target = len(states)
                clone = State(states[p].length + 1)
                clone.edges = states[q].edges.copy()
                states.append(clone)
                self._attach(target, states[q].link)
                self._attach(q, target)
                while p >= 0 and states[p].edges.get(tok_id) == q:
                    states[p].edges[tok_id] = target
                    p = states[p].link
        self._attach(cur, target)
        self.size += 1
        self.last, self.token = cur, tok_id
        return cur

    def find(self, pattern):
        u = 0
        for tok in pattern:
            u = self.states[u].edges.get(tok)
            if u is None:
                return None
        return u

    def stats(self, u):
        """(endpos count, zero-based last position). Empty word includes -1."""
        states, version = self.states, self.size
        if u == 0:
            return version + 1, version - 1
        if states[u].epoch != version:
            order = [u]
            for i in order:
                order.extend(
                    j for j in states[i].children if states[j].epoch != version
                )
            for i in reversed(order):
                s = states[i]
                count = int(s.end is not None)
                last = s.end if count else -1
                for j in s.children:
                    n, pos = states[j].aggregate
                    count += n
                    last = max(last, pos)
                s.aggregate = (count, last)
                s.epoch = version
        return states[u].aggregate

    def endpos_count(self, u):
        return self.stats(u)[0]

    def last_pos(self, u):
        return self.stats(u)[1]

    def transition_counts(self, u):
        return {tok: self.endpos_count(v) for tok, v in self.states[u].edges.items()}

    def longest_suffix(self, context):
        """Return state and actual matched length, which can be below maxlen."""
        u = length = 0
        for tok in context:
            while u and tok not in self.states[u].edges:
                u = self.states[u].link
                length = self.states[u].length
            u = self.states[u].edges.get(tok, 0)
            length = length + 1 if u else 0
        return u, length

    def draft_tree(
        self, context=None, max_nodes=8, max_depth=8, max_branch=3, min_match=2
    ):
        """With context omitted use the live stream in O(1) on a miss.

        The pending token is already in the DAWG, but has no target KV yet.
        At each frontier use the longest match with an observed continuation.
        Best-first priority is path likelihood times a per-edge depth discount.
        """
        if min_match < 2 or max_nodes < 1 or max_depth < 0 or max_branch < 1:
            raise ValueError("invalid tree bounds")
        if context is None:
            root, u, length = self.token, self.last, self.size
        else:
            if not context:
                raise ValueError("missing pending token")
            root = context[-1]
            u, length = self.longest_suffix(context)
        if root is None:
            raise ValueError("missing pending token")
        states = self.states
        while length >= min_match and not states[u].edges:
            u = states[u].link
            length = states[u].length
        if length < min_match or max_nodes == 1 or max_depth == 0:
            return Tree((root,), (-1,), (0,), (0,), ((True,),))

        frontier = []
        tokens, parent, depths = [root], [-1], [0]

        def offer(i, state, matched, mass):
            if depths[i] >= max_depth:
                return
            while matched >= min_match and not states[state].edges:
                state = states[state].link
                matched = states[state].length
            if matched < min_match:
                return
            choices = []
            total = 0
            for token, dest in states[state].edges.items():
                count, recent = self.stats(dest)
                choices.append((-count, -recent, token, dest))
                total += count
            for neg, stamp, token, dest in sorted(choices)[:max_branch]:
                score = mass * 0.90 * (-neg / total)
                heappush(frontier, (-score, stamp, token, i, dest, matched + 1))

        offer(0, u, length, 1.0)
        while frontier and len(tokens) < max_nodes:
            cost, _, token, p, state, length = heappop(frontier)
            parent.append(p)
            tokens.append(token)
            depths.append(depths[p] + 1)
            if len(tokens) < max_nodes:
                offer(len(tokens) - 1, state, length, -cost)
        mask = []
        for i, p in enumerate(parent):
            row = list(mask[p]) if i else [False] * len(tokens)
            row[i] = True
            mask.append(tuple(row))
        depth = tuple(depths)
        return Tree(tuple(tokens), tuple(parent), depth, depth, tuple(mask))


def draft_tree(context, max_nodes=8, max_depth=8, max_branch=3, min_match=2):
    return DAWG(context).draft_tree(None, max_nodes, max_depth, max_branch, min_match)


def walk(tree, predict, eos=(), limit=None):
    """One target draw per visited node, including the correction or bonus."""
    if limit is not None and limit < 1:
        raise ValueError("empty output budget")
    u, indices, output = 0, [], []
    children = {(p, tree.tokens[i]): i for i, p in enumerate(tree.parent) if i}
    while u is not None:
        indices.append(u)
        token = predict(u)
        output.append(token)
        if token in eos or len(output) == limit:
            break
        u = children.get((u, token))
    return Commit(tuple(output), tuple(indices))


def _row(logits, i):
    row = tuple(map(float, logits[i]))
    if (
        not row
        or not all(isfinite(x) or x == -float("inf") for x in row)
        or not isfinite(max(row))
    ):
        raise ValueError("invalid logit distribution")
    return row


def verify_greedy_tree(tree, logits, eos=(), limit=None):
    def predict(i):
        row = _row(logits, i)
        return row.index(max(row))

    return walk(tree, predict, eos, limit)


def verify_stochastic_tree(tree, logits, rng, eos=(), limit=None, temperature=1.0):
    """Couple to sequential target softmax with the same RNG and summation order."""
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("expected positive finite temperature")

    def predict(i):
        row = _row(logits, i)
        peak = max(row)
        weights = [exp((x - peak) / temperature) for x in row]
        cumulative = []
        total = 0.0
        for weight in weights:
            total += weight
            cumulative.append(total)
        threshold = rng.random() * total
        for j, end in enumerate(cumulative):
            if threshold < end:
                return j
        return max(j for j, w in enumerate(weights) if w)

    return walk(tree, predict, eos, limit)
