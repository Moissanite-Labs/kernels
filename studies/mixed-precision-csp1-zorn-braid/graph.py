"""Deterministic coprocessor. The sole inference argument is a public byte prefix."""

from collections import deque
from struct import iter_unpack

MAGIC = b'G40!'
EDGE, SET, COPY, A, B = range(224, 229)
REACH, DISTANCE, CYCLE, PARITY, ORDER, CARRY, BINDING = range(240, 247)
BANKS, NODES, DIGITS = 4, 32, 12
MISSING = 255


def is_query(tokens: bytes) -> bool:
    """Cheap public framing test. Only answer() validates and executes a program."""
    return (type(tokens) is bytes and len(tokens) >= 8 and len(tokens) % 4 == 0
            and tokens.startswith(MAGIC) and REACH <= tokens[-4] <= BINDING)


def decimal_sum(left, right):
    """Little-endian base-ten column addition. Retain the carry-out."""
    digits, carry = [], 0
    for a, b in zip(left, right, strict=True):
        carry, digit = divmod(a+b+carry, 10)
        digits.append(digit)
    digits.append(carry)
    return digits


def _distance(graph, source, target, cycle=False):
    if source == target and not cycle:
        return 0
    pending, seen = deque([(source, 0)]), {source}
    while pending:
        node, depth = pending.popleft()
        for child in graph[node]:
            if child == target:
                return depth+1
            if child not in seen:
                seen.add(child)
                pending.append((child, depth+1))
    return MISSING


class GraphSidecar:
    """Consume one well-framed stream. No model, evaluator, seed or cross-example state."""

    __slots__ = ()

    def answer(self, tokens: bytes) -> int:
        if not is_query(tokens):
            raise ValueError('expected framed query')
        graphs = [[set() for _ in range(NODES)] for _ in range(BANKS)]
        values, writes = [{} for _ in range(BANKS)], [{} for _ in range(BANKS)]
        numbers = [[[0]*DIGITS, [0]*DIGITS] for _ in range(BANKS)]
        for step, (op, bank, i, j) in enumerate(iter_unpack('BBBB', memoryview(tokens)[4:-4])):
            if bank >= BANKS or i >= NODES:
                raise ValueError('invalid bank or location')
            if op == EDGE and j < NODES:
                graphs[bank][i].add(j)
            elif op == SET or (op == COPY and j in values[bank]):
                values[bank][i] = j if op == SET else values[bank][j]
                writes[bank][i] = step
            elif op in (A, B) and i < DIGITS and j < 10:
                numbers[bank][op-A][i] = j
            else:
                raise ValueError('unknown instruction, bad operand or unbound source')
        op, bank, i, j = tokens[-4:]
        if bank >= BANKS or max(i, j) >= NODES:
            raise ValueError('invalid query')
        if op in (REACH, DISTANCE, CYCLE, PARITY):
            if op == CYCLE and i != j:
                raise ValueError('cycle must be anchored')
            distance = _distance(graphs[bank], i, j, op == CYCLE)
            if op == DISTANCE:
                return distance
            if op == PARITY:
                return MISSING if distance == MISSING else distance % 2
            return int(distance != MISSING)
        if op == CARRY and i <= DIGITS and j == 0:
            return decimal_sum(*numbers[bank])[i]
        if op == ORDER and i in writes[bank] and j in writes[bank]:
            return int(writes[bank][i] < writes[bank][j])
        if op == BINDING and i in values[bank] and j == 0:
            return values[bank][i]
        raise ValueError('unbound or malformed query')
