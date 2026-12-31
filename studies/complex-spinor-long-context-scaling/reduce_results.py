"""Re-derive the shipped tables and decisions from the primary artifacts.

The public bundle ships the five CSVs and the sealed JSON summaries, not the
raw worker outputs, so this rebuilds every derived table from the shipped
CSVs, recomputes the verdicts and confirms each file round-trips byte for
byte. It refuses to write anything that would change a shipped artifact.
"""
import csv
import io
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import verify_audit as audit


if __name__ == '__main__':
    plan, env, corpus, tables, numeric, summary, verdict = audit.evaluate()
    for name, rows in zip(audit.TABLES, tables):
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        audit.check(buffer.getvalue().encode() == audit.raw(name+'.csv'),
                    'CSV round-trip ' + name)
    for name, data in [('CPU_REPLAY', numeric), ('VERDICTS', verdict), ('NVML', summary)]:
        rendered = json.dumps(data, indent=2, allow_nan=False).encode()+b'\n'
        audit.check(rendered == audit.raw(name+'.json'), 'JSON round-trip ' + name)
    print(json.dumps(verdict['gates'], sort_keys=True))
