"""Fixed-scale controls for the large scale-refinement reversal in R2."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rht
from grouped_metrics import table

ARMS={
    'fixed_axis':['e15zero_i64D','e12zero_i64D'],
    'fixed_right':['mix12_r64D','mix15_r64D'],
    'fixed_double':['mix12_d64D','mix15_d64D'],
    'undamped_right':['e15zero_r64Z'],
    'undamped_double':['e15zero_d64Z'],
    'fixed_wide':['mix12_r128D','mix15_r128D'],
    'fixed_both':['mix12_d128D','mix15_d128D'],
}
EXTRA=sum(ARMS.values(),[])

if __name__=='__main__':
    if sys.argv[1]=='fit':
        for group,methods in ARMS.items():
            rht.fit(group,methods)
    elif sys.argv[1]=='measure':
        table('fixed',EXTRA)
    else:
        raise ValueError('fit or measure')
