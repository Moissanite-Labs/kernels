"""Held-out metrics for the distinct, grouped FP16 scale streams."""
import sys, csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import RESULTS, sha, writejson, rss
from measure import measure
from groups import GROUPED, WIDE

def table(label,methods):
    ledger=[]
    metrics={}
    for method in methods:
        rows=list(measure(method))
        metrics[method]=dict(f_mse=sum(row['f'] for row in rows)/106168320,
                             ood_mse=sum(row['ood'] for row in rows)/155520)
        ledger.extend(rows)
        print(method,metrics[method],flush=True)
    file=RESULTS/(label+'.csv')
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(ledger[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(ledger)
    writejson(RESULTS/(label+'.json'),dict(metrics=metrics,sha256=sha(file),rss_kib=rss()))

if __name__=='__main__':
    if '--wide-only' not in sys.argv: table('grouped',GROUPED)
    table('widegroups',WIDE)
