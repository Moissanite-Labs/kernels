"""Force every helper to attempt one stale completion. No timing code edits."""
from pathlib import Path
import json
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import BITS, cm, constants, digest, native, prompt_ids, read_model, run

# The first job has 15 tiles. Hold all seven helpers before the first
# publication CAS and let the leader observe and recompute those tiles.
# Once a new job starts the seven stale CAS operations must all fail.
HOOKS = [
    ('static Job stop;', '''static Job stop;
static atomic_uint entered, rejected;
void reset_probe(void) {
    atomic_store(&entered,0);
    atomic_store(&rejected,0);
}
int stale_mask(void) { return atomic_load(&rejected); }
static void deadline(uint64_t started) {
    if (ns()-started > UINT64_C(10000000000)) abort();
}'''),
    ('    ++self->tiles;', '''    int hold=self->id>0 && self->tiles==0;
    if (hold) {
        uint64_t started=ns();
        atomic_fetch_or(&entered,1u<<self->id);
        while (atomic_load(&self->pool->active)==job) {
            deadline(started);
            _mm_pause();
        }
    }
    ++self->tiles;'''),
    ('    atomic_compare_exchange_strong_explicit(',
     '    int accepted=atomic_compare_exchange_strong_explicit('),
    ('self->id+1,memory_order_release,memory_order_relaxed);',
     '''self->id+1,memory_order_release,memory_order_relaxed);
    if (hold) {
        if (accepted) abort();
        atomic_fetch_or(&rejected,1u<<self->id);
    }'''),
    ('    drain(j,pool->workers);', '''    if (!pool->workers[0].tiles) {
        uint64_t started=ns();
        while (atomic_load(&entered)!=254) {
            deadline(started);
            _mm_pause();
        }
    }
    drain(j,pool->workers);'''),
]


def build():
    src=(cm.ROOT/'engine.c').read_text()
    for before,after in HOOKS:
        cm.check(src.count(before)==1,before)
        src=src.replace(before,after)
    f=cm.ROOT/'build/engine_mut_stall.c'
    f.write_text(src)
    out=f.with_suffix('.so')
    subprocess.run(['make','-s','-f','engine.mk',str(out.relative_to(cm.ROOT))],
                   cwd=cm.ROOT,check=True)
    return out.name


def main():
    dll=native(build())
    dll.reset_probe.restype=None
    shared=constants()
    prompt=prompt_ids()
    ref=json.loads((cm.RESULTS/'engine.json').read_text())['methods']
    evidence={}
    for method in BITS:
        model=read_model(dll,method,shared)
        dll.reset_probe()
        actual,_,stats=run(dll,model,prompt,8,3,True)
        mask=dll.stale_mask()
        hashes={k:digest(v) for k,v in actual.items()}
        cm.check(mask==254 and stats[0]>=7,'worker stalls')
        cm.check(hashes==ref[method]['hashes'],'delayed publication')
        evidence[method]=dict(stale_rejected_mask=mask,hashes=hashes,
                              rescue_and_worker_tiles=stats.tolist())
        del model
    cm.writejson(cm.RESULTS/'engine_stall.json',dict(methods=evidence,rss_kib=cm.rss()))
    print('Seven late publications rejected per model, all traces exact')


if __name__=='__main__':
    main()
