"""Frozen comparison design. Counts include biases where used, no padding parameters."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Arm:
    mode: str
    mixer: str
    graph: bool = True
    feedback: bool = False


ARMS = {
    "0": Arm("byte", "head"),
    "1": Arm("typed", "head"),
    "2": Arm("byte", "local"),
    "3a": Arm("typed", "local"),
    "3b": Arm("typed", "local", feedback=True),
    "A": Arm("typed", "full"),
    "B": Arm("byte", "head", graph=False),
    "pool": Arm("pool", "head"),
}
PRIMARY = ("0", "1", "2", "3a", "3b", "A", "B")
SEEDS = (24017, 24043, 24089)
LENGTHS = (4096, 8192, 16384)
D = 64
STEPS = 384
BLOCK = 32
# 3-way word relation tags, source, destination, background. Four gate classes.
# B uses seven lower-case letters or a stop symbol, in parallel.
LETTERS = 7
ALPHABET = 27


def budget(name, d=D):
    a = ARMS[name]
    embed = 256*d
    gru = 2*(6*d*d+6*d)
    mixer = (8*d*d if a.mixer == "head" else 4*d*d+4*d*d) + 4*d
    pointer = 6*d*d + d + (d+1)*6
    gate = (d+1)*4
    answer = 0 if a.graph else (d+1)*LETTERS*ALPHABET
    return embed + gru + mixer + pointer + gate + answer
