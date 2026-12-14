"""Specialize the independent engine.py oracle for contiguous half-row scales."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import engine
import common as cm

PACKS={'e12zero_r64G':12,'e15zero_r64G':15}
CONTROL={'int2ws':2,'q2k':3}


def main(action,wide=False):
    cm.check(action in ('check','sanitize','time'),'action')
    cm.check(cm.sha(cm.MODEL)==cm.SHA,'model hash')
    packs=wide_packs() if wide else PACKS
    engine.BITS=packs|CONTROL
    stem='wide_engine' if wide else 'grouped_engine'
    lib=stem+('_san.so' if action=='sanitize' else '.so')
    dll=engine.native(lib)
    shared=engine.constants()
    prompt=engine.prompt_ids()
    if action=='time':
        result=engine.benchmark(dll,shared,prompt,5,12)
    else:
        result=dict(methods={},asan_ubsan=action=='sanitize')
        for m in packs:
            result['methods'][m]=engine.parity(dll,shared,m,prompt)
            print(m,action,'1T/8T parity exact',flush=True)
    result.update(checkpoint_sha256=cm.SHA,prompt=prompt.tolist(),rss_kib=cm.rss())
    cm.writejson(cm.RESULTS/f'{stem}_{action}.json',result)


def wide_packs():
    return {m.replace('64','128'):b for m,b in PACKS.items()}

if __name__=='__main__':
    main(sys.argv[1],'--wide' in sys.argv)
