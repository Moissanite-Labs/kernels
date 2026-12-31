"""Cross-check arbitrary clock profiles and test invalid inputs."""
from pathlib import Path
import csv
import io
import random
import runpy
import subprocess
import sys
import tempfile

oracle=runpy.run_path('src/oracle.py')
clock,check=oracle['clock'],oracle['check']
gen=random.Random(44)
exe=sys.argv[1]
def launch(params,ok):
    p=subprocess.run([exe,*map(str,params)],capture_output=True,text=True,check=False)
    check(p.returncode==(0 if ok else 2))
    if ok:
        return [list(map(int,r)) for r in list(csv.reader(io.StringIO(p.stdout)))[1:]]

for i in range(144):
    w=2**gen.randrange(8)
    pack=gen.choice([1,8])
    r=gen.randint(1,8)*max(1,32//w)
    n=w*pack
    tiles,lat,write,lut,mma=gen.randint(1,12),gen.randrange(64),gen.randint(1,5),gen.randrange(5),gen.randint(1,10)
    stride,metal,age,shared=gen.choice(range(1,32,2)),gen.randint(1,3),gen.randint(1,32),gen.randrange(2)
    args=[r,n,pack,tiles,lat,write,lut,mma,stride,metal,age,shared]
    trace=clock(r,n,pack,'coprime',lat,shared,tiles,lut,mma,write,stride,metal,age)[1]
    check(launch(args,True)==trace,'profile '+str(args))
for i,x in enumerate([0,7,4,0,-1,0,-1,0,12,0,33,2]):
    bad=args.copy()
    bad[i]=x
    launch(bad,False)

rejected=0
with tempfile.TemporaryDirectory(dir=sys.argv[2]) as d:
    for f in sorted(Path('circuits').glob('*.slp')):
        path=Path(d)/'bad.slp'
        lines=f.read_text().splitlines()
        for which in range(3):
            copy=lines.copy()
            if which==0:
                copy[2]='0 1 1'
            elif which==1:
                row=copy[-1].split()
                row[0]=row[1]
                copy[-1]=' '.join(row)
            else:
                copy.append('9')
            path.write_text('\n'.join(copy)+'\n')
            try:
                oracle['circuit'](path,False)
            except ValueError:
                rejected+=1
            else:
                raise ValueError('accepted damaged '+f.stem)
print('random clocks=144 invalid configurations=12 rejected circuit changes='+str(rejected))
