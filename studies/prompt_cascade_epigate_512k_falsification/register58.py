import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bank55 import *
FIXED='bank55.py design48.py engine55.py fit_utils.py prompts55.py ledger48.py ledger48.cu compile.sh workload48.py fixtures48.py streams48.py causes48.py MODELS.json pressure48.py guard.sh worker58.py fit58.py semantic58.py register58.py'.split()
def plan():
    return dict(name='PURE-PROMPT-CASCADE-v1',quarantine=g0(),
        inputs={str(p):digest(p) for p in sorted([*map(Path,FIXED),*Path('inputs').rglob('*')]) if p.is_file()},
        methods=['HYBRID-55','PROMPT-ONLY-CASCADE','PROMPT-VERIFIED-CASCADE'],
        validation='Leave each ID negative family out, select by constrained out-of-fold utility, refit global two thresholds using worst group NP <= .015. No test results used.',
        folds=['single','fiction','hypothesis','attribution'],pointer_threshold=0,
        targets=dict(auc=.985,retraction=.95,false_A=.03,exact=.99,prose=0,clean=65,poison=65,diverse=62,overwrite=65,branches=35,cuts=240,GiB=3.5,wall_pct=4))
if __name__=='__main__':
    Path('inputs/english.gz').write_bytes(gzip.compress(json.dumps(english(),sort_keys=True).encode(),mtime=0))
    dump('PREREGISTRATION.json',dict(plan(),registered_ns=time.time_ns()),True)
