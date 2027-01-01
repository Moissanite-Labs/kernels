#!/usr/bin/env python3
"""CPU-only regression of the public input-domain guards (no CUDA import)."""
import ast
from pathlib import Path
from fractions import Fraction

source = Path(__file__).with_name("nsorbit_certified_kernels_sm8x.py").read_text()
tree = ast.parse(source)
names = {"require", "validate_rns_parameters", "validate_norm_entries"}
funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
# Omit annotations so the actual scalar guards can run without importing torch.
for node in funcs:
    for arg in node.args.args:
        arg.annotation = None
    node.returns = None
module = ast.Module(body=funcs, type_ignores=[])
import math
class Scalar:
    def __init__(self, value): self.value = value
    def abs(self): return Scalar(abs(self.value))
    def __eq__(self, other): return Scalar(self.value == other)
    def __ge__(self, other): return Scalar(self.value >= other)
    def __or__(self, other): return Scalar(self.value or other.value)
    def all(self): return self.value
class MockTorch:
    @staticmethod
    def isfinite(x): return Scalar(math.isfinite(x.value))
ns = {"torch": MockTorch}
exec(compile(ast.fix_missing_locations(module), "<guard extraction>", "exec"), ns)
def reject(action):
    try:
        action()
    except RuntimeError:
        return
    raise RuntimeError("expected refusal")
guard = ns["validate_norm_entries"]
param = ns["validate_rns_parameters"]
for value in (1e-200, 2.0 ** -512, float("nan"), float("inf")):
    reject(lambda: guard(Scalar(value), "entry"))
for value in (0.0, 2.0 ** -511, 1.0):
    guard(Scalar(value), "entry")
for value in (23, 91, 109, 110):
    reject(lambda: param(value))
for alpha in (0.0, 3.0, float("nan")):
    reject(lambda: param(62, alpha))
param(24, 1.0)
param(90, -1.0)
# Review's positive definite matrix has positive determinant; do not infer
# actual negative inertia from the shifted pivot count.
t = Fraction(1, 10**10)
ns["require"](1 - (1 - t)**2 > 0, "positive determinant")
print("CPU guard regressions PASS; device code not executed")
