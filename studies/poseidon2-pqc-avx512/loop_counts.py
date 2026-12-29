"""Count executed permutation instructions from public loop trip counts.

This additional check targets the measured GCC ABI and register assignment.
It rejects memory operands other than the original input, final output, and
read-only constants. No scratch array is permitted, including via an alias.
"""
import csv
from pathlib import Path
import re
import sys
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import audit
import params


def verify(profile, variant):
    name = profile['name']+'_'+variant
    width, rp = profile['t'], profile['rp']
    rows = audit.instructions(ROOT/'libposeidon2_pqc.so', name)
    def check(ok, detail):
        if not ok:
            raise ArithmeticError((name, detail))
    listing = subprocess.check_output(
        ["objdump", "-d", "-w", "-M", "intel", "--no-show-raw-insn", "--disassemble="+name,
         str(ROOT/"libposeidon2_pqc.so")], text=True)
    addresses = re.findall(r"^\s*([0-9a-f]+):\s+", listing, re.M)
    check(len(addresses) == len(rows), "alignment")
    # The two LEAs are the only nonargument pointer initializations.
    for i, ptr in enumerate(('rax', 'rdx')):
        check(rows[i][0] == 'lea' and rows[i][1].startswith(ptr+',[rip+'), rows[i])
    check(rows[2] == ('mov','ecx,0xaaaa'), "odd mask")
    loads, stores, starts, ends = [], [], [], []
    for i, (op, args) in enumerate(rows[3:], 3):
        if op == "vmovdqu32":
            if args.startswith("ZMMWORD"):
                stores.append((i, args))
            else:
                loads.append((i, args))
        elif op == "mov":
            j = len(starts)
            count = (4, rp, 4)[j]
            check(args == f"ecx,{count:#x}", args)
            starts.append(i+1)
        elif op == "add":
            inc = (4*width, 4, 4*width)[len(ends)]
            check(args == f"rax,{inc:#x}", args)
            check(rows[i+1] == ('dec', 'ecx') and rows[i+2][0] == 'jne', i)
        elif op == 'jne':
            check(rows[i-1] == ('dec', 'ecx') and rows[i-2][0] == 'add', args)
            check(args.split()[0] == addresses[starts[-1]], "branch destination")
            ends.append(i+1)
        elif op not in ('ret', 'dec'):
            check(op.startswith(('v', 'k')), op)
            if audit.memory(op, args):
                check(re.search(r',(QWORD|DWORD) (PTR|BCST) \[(rax|rdx)(\+0x[\da-f]+)?\]', args), args)
    check(len(starts) == len(ends) == 3, "loops")
    check(len(loads) == len(stores) == width, "state access count")
    for i in range(width):
        offset = f"+{64*i:#x}" if i else ""
        check(loads[i][0] < starts[0] and loads[i][1] == f"zmm{i},ZMMWORD PTR [rsi{offset}]", i)
        check(stores[i][0] >= ends[2] and stores[i][1] == f"ZMMWORD PTR [rdi{offset}],zmm{i}", i)
    bodies = [b-a for a, b in zip(starts, ends)]
    check(bodies[0] == bodies[2], "external loop symmetry")
    dynamic = len(rows) + sum(n*(k-1) for n,k in zip(bodies, (4,rp,4)))
    return dict(symbol=name, loads=width, stores=width, loop_state_memory=0,
                external_body=bodies[0], internal_body=bodies[1],
                fixed=len(rows)-sum(bodies), static=len(rows), dynamic_per_16=dynamic)


if __name__ == '__main__':
    data = [verify(c, v) for c in params.load() for v in ('eager','delayed')]
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
