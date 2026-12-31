"""Render the exact same signed wires as Init-only Lean and unrolled C++17."""
from pathlib import Path
import sys
def program(path):
    lines = iter(path.read_text().splitlines())
    def row():
        return list(map(int, next(lines).split()))
    m,k,n,s,p,r,scale,den=row()
    a,b=(10,10) if s else (m*k,k*n)
    stages=[]
    for size,out in ((a,r),(b,r),(r,m*n)):
        gates=[]
        for j in range(row()[0]):
            x,y,d=row()
            if not (0<abs(x)<=size+j and 0<abs(y)<=size+j and d in (1,2)):
                raise ValueError(path)
            gates.append((x,y,d))
        taps=row()
        if len(taps)!=out or any(not 0<abs(x)<=size+len(gates) for x in taps):
            raise ValueError(path)
        stages.append((gates,taps))
    if next(lines,None) is not None:
        raise ValueError(path)
    return m,k,n,s,p,r,scale,den,a,b,stages

def render(path,lean):
    m,k,n,s,p,r,scale,den,a,b,stages=program(path)
    name=path.stem
    lines=[]
    wr=lines.append
    if lean:
        wr(f'def {name} (i j : Nat) : List Int × Bool :=')
    else:
        wr(f'// {r} products. {sum(len(g) for g,_ in stages)} additions. Inputs {a},{b}. Outputs {m*n}.')
        wr(f'inline void {name}(const int64_t *a, const int64_t *b, int64_t *c) {{')
    def put(v,expr):
        wr(f'  let {v} : Int := {expr}' if lean else f'  const int64_t {v} = {expr};')
    for h,sz in enumerate([a,b]):
        for u in range(sz):
            array='ab'[h]
            expr=f'if {"ij"[h]} == {u} then {scale} else 0' if lean else f'{array}[{u}]'
            if not lean and scale>1:
                expr=f'{scale} * {expr}'
            if p and not lean:
                expr=f'({expr} & 1)'
            put(array+str(u+1),expr)
    halves=[]
    outputs=[]
    for h,(g,t) in enumerate(stages):
        prefix='abz'[h]
        def val(i):
            return ('-' if i<0 and not p else '')+prefix+str(abs(i))
        for u,(x,y,d) in enumerate(g,[a,b,r][h]+1):
            expr=f'{val(x)} + ({val(y)})'
            if p:
                expr=f'({expr}) % 2' if lean else f'{val(x)} ^ {val(y)}'
            if d==2:
                halves.append('('+expr+') % 2 == 0')
                expr=f'({expr}) / 2'
            put(prefix+str(u),expr)
        outputs.append([val(i) for i in t])
        if h==1:
            for u,(x,y) in enumerate(zip(*outputs),1):
                op='&' if p and not lean else '*'
                put('z'+str(u),f'{x} {op} {y}')
    if not lean:
        for u,z in enumerate(outputs[2]):
            wr(f'  c[{u}] = '+z+(f' / {den}' if den>1 else '')+';')
        wr('}')
    else:
        wr('  (['+', '.join(outputs[2])+'], '+(' && '.join(halves) or 'true')+')')
        args=f'{m} {k} {n} {"true" if s else "false"} {den}'
        wr(f'theorem {name}_exact : ∀ i j : Nat, i < {a} → j < {b} →\n'
           f'    {name} i j = (target {args} i j, true) := by\n'
           f'  apply certified\n  decide +kernel\n#print axioms {name}_exact')
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    dest=Path(sys.argv[1])
    paths=sorted(Path('circuits').glob('*.slp'))
    (dest/'Circuits.lean').write_text(Path('src/Prelude.in').read_text()+'\n'.join(render(f,True) for f in paths)+'\nend Circuits\n')
    (dest/'exact.hpp').write_text('#pragma once\n#include <stdint.h>\nnamespace exact44 {\n'+'\n'.join(render(f,False) for f in paths)+'}\n')
