"""Inspect `cuobjdump -sass` text of sm86_compile_check.cu. Usage: check_sm86.py SASS. CPU only, nothing is executed on a GPU."""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import need

fn, cur = {}, None
for line in Path(sys.argv[1]).read_text().splitlines():
    m = re.search(r'Function : (\w+)', line)
    if m:
        cur = fn.setdefault(m[1], [])
        continue
    m = re.match(r'\s+/\*[0-9a-f]{4,}\*/\s+(.*?);', line)
    if m and cur is not None:
        cur.append(m[1])
need(set(fn) == {'lag_2048', 'lag_512', 'transpose32'}, 'functions')
for name, (copies, depth) in {'lag_2048': (256, 6), 'lag_512': (64, 8)}.items():
    v = fn[name]
    body = v[:next(i for i, x in enumerate(v) if re.search(r'\bEXIT\b', x))]
    k = [int(m[1], 16) for x in body for m in [re.search(r'DEPBAR\.LE SB0, (0x\w+)', x)] if m]
    need(k == [depth - 1] * (64 - depth + 1) + list(range(depth - 2, -1, -1)), name + ' wait literals')
    need(sum('LDGSTS' in x for x in body) == copies and sum('LDGDEPBAR' in x for x in body) == 64, name + ' copies')
    need(not any(re.search(r'\b(BRA|BRX|JMP|JMX|CALL|RET)\b', x) for x in body), name + ' has a branch')
    print(f'{name}: {copies} LDGSTS, 64 commits, 64 literal DEPBAR.LE, depth {depth}, 0 branches')
print('transpose32:', sum('LOP3' in x for x in fn['transpose32']), 'LOP3 in', len(fn['transpose32']), 'instructions')
