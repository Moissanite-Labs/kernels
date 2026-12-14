"""Run the five exact reports, kernel replay, mutation and throughput gates."""

import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
REPORT_SHA256 = "9c15a0dd073084624883434f3de527cd0f990d30991e7bf1d644aa396d5d84b5"


def require(test, message):
    if not test:
        raise SystemExit(message)


def run(*args):
    return subprocess.run(args, cwd=HERE, check=True, stdout=subprocess.PIPE).stdout


def peak_kib():
    # Linux records the largest single child's high-water mark, in KiB.
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss


def proofs(build):
    source = (HERE / "Guard.lean").read_text()
    require(re.findall(r"^import (.*)$", source, re.M) == ["Init.Data.Int.Basic"], "imports")
    require(not re.search(r"\b(sorry|admit|axiom|unsafe)\b", source), "proof shortcut")
    names = re.findall(r"^theorem (\w+)", source, re.M)
    require({"cacheInjective", "evictPreserves", "issueAfterEviction", "staleReload",
             "singlePass", "secondPass", "linearises", "noReplay", "successfulDrain",
             "bankBijection", "swizzledWord", "planeSeparation", "tileBound", "naiveFaults",
             "dispatch", "nonExpansive", "depthWitnesses"} <= set(names), "missing theorem")
    os.environ["LEAN_PATH"] = str(build)
    log = run("lean", "-j1", "-o", build / "Guard.olean", "Guard.lean").decode()
    expected = [f"'Guard.{name}' does not depend on any axioms" for name in names]
    require(log.splitlines() == expected, "axiom audit failed\n" + log)
    run("leanchecker", "--fresh", "Guard")
    peak = peak_kib()
    require(peak < 250 * 1024, f"Lean peak {peak} KiB")
    print(f"Guard passed fresh replay, {len(names)} theorems, axioms [], peak {peak} KiB")


def parity(build):
    for path in HERE.glob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        require(not any(isinstance(n, ast.Assert) for n in ast.walk(tree)), f"bare assert in {path}")
    outputs = [run(sys.executable, "-I", *flags, "verify.py")
               for flags in (("-B",), ("-O", "-B"), ("-B", "-W", "error"))]
    cc = os.environ.get("CC", "cc")
    flags = ["-std=c11", "-pedantic", "-Wall", "-Wextra", "-Werror"]
    fast, san = build / "fast", build / "san"
    run(cc, *flags, "-O3", "verify.c", "-o", fast)
    run(cc, *flags, "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        "-fno-omit-frame-pointer", "verify.c", "-o", san)
    outputs.extend([run(fast), run(san)])
    require(all(out == outputs[0] for out in outputs), "reports differ\n" + repr(outputs))
    print(outputs[0].decode().strip())
    digest = sha256(outputs[0]).hexdigest()
    require(digest == REPORT_SHA256, f"unexpected report {digest}")
    data = json.loads(outputs[0])
    n = sum(group["mutants"] for group in data.values())
    print(f"Five identical reports, SHA-256 {digest}, killed {n}/{n} with {n} controls")
    return fast, san


def throughput(fast, san):
    checks, _, digest = map(int, run(san, "--bench").split())
    require(checks == 16_000_000, "unexpected workload")
    times = []
    for _ in range(3):
        count, ns, checksum = map(int, run(fast, "--bench").split())
        require((count, checksum) == (checks, digest) and ns > 0, "benchmark mismatch")
        times.append(ns)
    median = sorted(times)[1]
    print(f"{checks} checks, {times} ns, median {checks * 10**9 // median} checks/s")
    require(checks * 10**9 >= 30_000_000 * median, "throughput below 30M checks/s")


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      PYTHONDONTWRITEBYTECODE="1", ASAN_OPTIONS="halt_on_error=1:detect_leaks=1",
                      UBSAN_OPTIONS="halt_on_error=1")
    with TemporaryDirectory() as directory:
        build = Path(directory)
        proofs(build)
        throughput(*parity(build))
        peak = peak_kib()
        print(f"Peak child RSS {peak} KiB")
        require(peak < 350 * 1024, "memory limit exceeded")


if __name__ == "__main__":
    main()
