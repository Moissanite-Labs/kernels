"""Text-only ordering for the learned grid. Raw byte triggers are replayed separately."""
from streams48 import *
def tasks(m,seed):
    return [tr for tr in cases(seed) if tr['t']<=262144 or m==obj('LOCK.json')['winner']]
def textbank(m,seed):
    check(Path('TEST_OPEN.json').exists(),'closed')
    return list(dict.fromkeys(prose_list()+[s for tr in tasks(m,seed) for s in strings(tr)]))
def store(f,items):
    with gzip.GzipFile(f,'wb',compresslevel=4,mtime=0) as fp:
        for item in items:fp.write(json.dumps(item,separators=(',',':')).encode()+b'\n')
def load(f):
    with gzip.open(f,'rb') as fp:
        for row in fp:yield json.loads(row)
def root(m,seed):return work()+m+str(seed)
