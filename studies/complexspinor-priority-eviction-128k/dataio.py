"""Canonical serialization shared by publisher and audit."""
from pathlib import Path
import json,csv,io
from storage import check

def encoded(data):
    return (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()

def csvbytes(rows):
    buf=io.StringIO()
    fields=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n',restval=0)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()

def match(actual,expected,name):
    check(actual==expected,'mismatch '+name)

def publish(tables,write):
    for name,rows in tables.items():
        path=Path(name+'.csv')
        content=csvbytes(rows)
        if write:path.write_bytes(content)
        else:match(path.read_bytes(),content,str(path))

def records(name):
    with Path(name+'.csv').open(newline='') as f:
        return list(csv.DictReader(f))
