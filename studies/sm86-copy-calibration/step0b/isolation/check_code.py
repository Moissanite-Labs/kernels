"""Check the copy and wait instructions in the isolation executable."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from diagnose import cases,need

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
args = parser.parse_args()
code = subprocess.check_output(["cuobjdump", "-sass", str(args.binary.resolve())], text=True)
parts=re.split(r'Function : probe_(\d+)',code)
kernels=dict(zip(map(int,parts[1::2]),parts[2::2]))
need(len(kernels)==182,'missing functions')
for i,(meta,(_,r,w,ops)) in enumerate(cases()):
    start,timed,end=kernels[i].split('SR_CLOCKLO')
    need('BPT.TRAP' in timed and timed.count('BRA ')==1,'unexpected branches')
    tokens=re.findall(r'LDGSTS\.E\.BYPASS\.128|LDS\.128|DEPBAR\.LE SB0, 0x[0-7]',timed)
    sequence=''.join('R' if x.startswith('LDG') else 'W' if x.startswith('LDS') else x[-1] for x in tokens)
    expected=''.join('R'*r if op[0]=='read' else 'W'*w if op[0]=='sink' else str(op[1]) for op in ops)
    need(sequence==expected and timed.count('LDGDEPBAR')==meta[0],f'bad instructions for {meta}')
print('Matched diagnostic issue order, widths and waits for all',len(kernels),'kernels')
