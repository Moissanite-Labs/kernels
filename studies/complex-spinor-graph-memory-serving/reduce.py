"""Re-derive the pooled decode table and gate verdicts from the primary CSVs."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_audit as audit

tables, gates = audit.evaluate()
pooled = audit.derive_pooled(tables['DECODE'])
audit.check_pooled(tables['DECODE_POOLED'], pooled)
audit.need(Path('DECODE_POOLED.csv').read_bytes() == audit.csv_text(pooled).encode(),
           'pooled table reproduction')
expected = json.dumps(gates, indent=2, sort_keys=True)+'\n'
audit.need(Path('VERDICTS.json').read_text() == expected, 'verdict reproduction')
print(json.dumps(gates['gates'], sort_keys=True))
