"""Check copy, wait and shared load order in the compiled sm_86 code."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from generate import design, need, ROOT

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("binary", type=Path)
args = parser.parse_args()
programs,keys=design()
need(programs==(ROOT / 'programs.csv').read_text(encoding='utf-8'),'programs')
seen={}
waits=Counter()
def verify(uid,lines):
    b,r,w,ops=keys[uid]
    need(uid not in seen,'duplicate kernel')
    ticks=[i for i,s in enumerate(lines) if 'SR_CLOCKLO' in s]
    need(len(ticks)==2,'clock count')
    body=lines[ticks[0]+1:ticks[1]]
    # The only allowed branch skips the trap guarding the final clock dependency.
    jumps=[i for i,s in enumerate(body) if re.search(r'\b(BRA|BRX|JMP|CALL|RET|EXIT)\b',s)]
    need(len(jumps)==1 and 'BRA ' in body[jumps[0]] and 'BPT.TRAP' in body[jumps[0]+1], f'branch {uid}')
    need(not any(re.search(r'\b(LDL|STL|STG|LDG)\b',s) for s in body),f'local/global {uid}')
    actual=[]
    groups=0
    for s in body:
        if 'LDGSTS.' in s:
            need('LDGSTS.E.BYPASS.128' in s,'copy width')
            actual.append('R')
        elif 'LDS.128' in s:
            actual.append('W')
        elif 'LDGDEPBAR' in s:
            groups+=1
        elif 'DEPBAR.' in s:
            match=re.search(r'DEPBAR.LE SB0, 0x([0-7])\b',s)
            need(match is not None,'unexpected wait')
            actual.append(match[1])
            waits[match[1]]+=1
    expected=''.join('R'*r if x[0]=='read' else 'W'*w if x[0]=='sink' else str(x[1]) for x in ops)
    actual=''.join(actual)
    need(actual==expected and groups*r==actual.count('R'),f'issue mismatch {uid} {actual[:110]} {expected[:110]}')
    seen[uid]=(uid,len(body),groups,actual.count('R'),actual.count('W'),''.join(c for c in actual if c.isdigit()))

with subprocess.Popen(['cuobjdump', '-sass', str(args.binary.resolve())],stdout=subprocess.PIPE,text=True) as proc:
    uid=None
    lines=[]
    for line in proc.stdout:
        if 'Function :' in line:
            if uid is not None: verify(uid,lines)
            uid=int(line.split('probe_')[1])
            lines=[]
        elif ';' in line:
            lines.append(line.split(';')[0])
    verify(uid,lines)
    need(proc.wait()==0,'disassembly failed')
need(set(seen)==set(range(len(keys))) and set(waits)==set('01234567'),'kernel or wait coverage')
print("Verified sm_86 kernels", len(seen), "waits", sorted(waits.items()))
print("SASS order and width match. Timed code has no local memory or operation dispatch.")
