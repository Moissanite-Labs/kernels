"""Cross-check the staged report, completeness and structural invariants."""
from pathlib import Path
import sys, re, csv, json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tables import D, energy, summed, units, arms, gates, seeds, read, pair

def require(ok, description):
    if not ok: raise ValueError(description)

def table_check(markdown):
    columns=0
    for line in markdown.splitlines():
        if not line.startswith('|'):
            columns=0
            continue
        if columns==0: columns=line.count('|')
        require(line.endswith('|') and line.count('|')==columns,line)
report=(D.parent/'STAGE1_GPU_BENCHMARK_REPORT.md').read_text()
table_check(report)
for target in re.findall(r'\]\(([^)]+)\)',report):
    if not target.startswith('#'): require((D.parent/target).exists(),target)
require(len(list(D.glob('24*-*.jsonl.gz')))==24,'run files')
require(len(list(D.glob('24*-*.json')))==24,'arm summaries')
for file,n in [('gate_matrix',96),('replays',84),('branches',768),('paired_negatives',1512)]:
    with (D/(file+'.csv')).open() as f:
        require(len(list(csv.DictReader(f)))==n,file)
for ext in ['.pt','.pth','.bin','.ckpt','.safetensors']:
    require(not any(p.suffix.lower()==ext for p in D.parent.rglob('*') if p.is_file()),ext)
require((D/'appendix.md').read_text().strip() in report,'complete appendix')
require('PARTIAL_DIAGNOSTIC_WIN' in report and not any(x['advance'] for x in read(D/'results.json')['gates'].values()),'verdict')
print('PASS structural checks, links, table widths, 24 raw logs, 24 summaries, 96 group rows, 84 replay rows, 768 branch rows, 1512 pairs, no weights')
