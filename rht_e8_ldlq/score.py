"""Teacher-forced evaluation. Use a separate process from fitting."""
import sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import check, np, path, sha, rss, writejson, weight, CACHE, RESULTS, MODEL, SHA
from model import score, forward

def evaluate(methods, native=False, wait=False):
    check(sha(MODEL)==SHA,'checkpoint')
    table=weight('model.embed_tokens.weight')
    ids=np.load(CACHE/'eval.npy')
    if native:
        import batch
    for method in methods:
        out=RESULTS/(('a8-' if native else 'fp-')+method+'.json')
        if wait:
            while not path(method).exists():
                time.sleep(3)
        start=time.monotonic()
        if native:
            result=batch.evaluate(method,table,ids)
        else:
            result=score(forward(ids,table,method),ids,table)
        result.update(weights_sha256=sha(path(method)),rss_kib=rss())
        writejson(out,result)
        print(method,result['ppl'],round(time.monotonic()-start,2),rss(),flush=True)

if __name__=='__main__':
    from ridge import SETTINGS
    methods=[m for m in sys.argv[1:] if not m.startswith('--')]
    if '--ridge' in sys.argv:
        # Reuse only the identical, pinned the unrotated baseline measurements.
        previous={'e15w','e15c'}
        if '--native' not in sys.argv:
            previous.update(('e15c_01','e15c_cent01','e15c_cent15'))
        methods+=sorted(set(SETTINGS)-previous,key=lambda x:(not path(x).exists(),x))
    if '--rotation' in sys.argv:
        from rht import GROUPS
        methods += [key for g in GROUPS for key in sorted(GROUPS[g],key=lambda m:(m[-1]!='L','15' not in m))]
    if '--grouped' in sys.argv:
        from groups import GROUPED, WIDE
        from extra import EXTRA
        from matched import MATCH
        methods+=GROUPED+WIDE+EXTRA+MATCH
    evaluate(methods,'--native' in sys.argv,'--wait' in sys.argv)
