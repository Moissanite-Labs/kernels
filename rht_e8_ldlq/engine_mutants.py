"""Build source mutants and require the same 8T NumPy oracle to reject each."""
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import cm, native, constants, read_model, prompt_ids, reference, run, identical

# Wrong CAS expectation simulates lost publication without inducing a C data race.
MUTATIONS = {
    'fwht_norm': ('_mm512_set1_ps(0.125f)','_mm512_set1_ps(0.25f)'),
    'sign': ('_mm512_loadu_ps(s+16*i)','-_mm512_loadu_ps(s+16*i)'),
    'butterfly': ('(b[i]-b[i+2])*factor','(b[i]+b[i+2])*factor'),
    'a8_rounding': ('_mm512_cvtpd_epi32','_mm512_cvttpd_epi32'),
    'lut_corrupt': ('    return 1;\n}\n\nstatic uint64_t ns',
                    '    for(int i=0;i<E8_LARGE;i++) book.biased[i][0]^=1;\n'
                    '    return 1;\n}\n\nstatic uint64_t ns'),
    'tile_last_row': ('part.rows=job->tile;', 'part.rows=job->tile-1;'),
    'group_sign': ('s ? s+2*D : NULL', 's ? s+D : NULL'),
    'lost_publication': ('int unclaimed=0;', 'int unclaimed=1;'),
}


def build():
    src=(cm.ROOT/'engine.c').read_text()
    files={}
    for i,(label,(old,new)) in enumerate(MUTATIONS.items()):
        cm.check(src.count(old)==1,label)
        f=cm.ROOT/'build'/f'engine_mut{i}.c'
        f.write_text(src.replace(old,new))
        files[label]=f.with_suffix('.so')
    subprocess.run(['make','-s','-f','engine.mk',*(str(v.relative_to(cm.ROOT)) for v in files.values())],
                   cwd=cm.ROOT,check=True)
    return files


def main():
    files=build()
    method='e12zero_r64L'
    shared=constants()
    dll=native()
    model=read_model(dll,method,shared)
    prompt=prompt_ids()[:1]
    oracle=reference(method,model,prompt,len(prompt))
    def compare(lib):
        actual,_,_=run(lib,model,prompt,8,len(prompt),True)
        for key in oracle:
            identical(actual[key],oracle[key],key)
    compare(dll)
    killed={}
    for label,path in files.items():
        lib=native(path.name)
        try:
            compare(lib)
        except ArithmeticError as exc:
            killed[label]=str(exc)
        except ValueError as exc:
            if label!='lost_publication' or exc.args!=(('native error',8),):
                raise
            killed[label]='rejected unowned tile'
        cm.check(label in killed,('surviving mutant',label))
    print('Engine mutants killed',len(killed),'of',len(files))
    cm.writejson(cm.RESULTS/'engine_mutants.json',
                 dict(killed=killed,total=len(files),method=method,
                      sha256=cm.sha(cm.path(method)),threads=8,rss_kib=cm.rss()))


if __name__=='__main__':
    main()
