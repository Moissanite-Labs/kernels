"""Link immutable the unrotated baseline assets, rejecting any cache or revision drift."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import os, hashlib, json, subprocess, numpy as np
if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or not (sys.flags.isolated and sys.dont_write_bytecode):
    raise ValueError('use CUDA_VISIBLE_DEVICES="" and -I -B')
old = Path.home()/'.cache/huggingface/w3b'
here = old.with_name('w3i')
here.mkdir(exist_ok=True)
legacy_packs=['e15base','e15c','e15w','e15c_01','e15w_01','e15c_cent01','e15c_cent15',
              'q2k','int2ws','e12c']
for name in ['model.safetensors','cal.npy','eval.npy','info.json']+[m+'.bin' for m in legacy_packs]:
    path=old/name
    new = here/path.name
    if not new.exists():
        new.symlink_to(path)
    if not new.samefile(path):
        raise ValueError(new)
from common import check, SHA, sha, writejson, RESULTS, rss

def verify_inputs():
    commits = {}
    for name,rev in [('e8-unrotated-baseline','a2d01ee5030357a381941025d8f1a0ae82cefb8d'),
                     ('..','1a1d3e191c1b69f6b83ff1bd76c6044d4152302d'),
                     ('e8-wishart-codebook','47b272b63d87559e109b234ce73f3ffd499193dd')]:
        commits[name] = subprocess.check_output(['git','-C','../'+name,'rev-parse','HEAD'],text=True).strip()
        check(commits[name] == rev, name)
    revision=json.loads((old/'info.json').read_text())['sha']
    check(revision=='93efa2f097d58c2a74874c7e644dbc9b0cee75a2','revision')
    check(sha(old/'model.safetensors')==SHA,'model')
    sibling=Path('../e8-unrotated-baseline')
    check(sha(sibling/'SHA256SUMS')=='a369978d20793e73d6ab0f046c3715930c7cb842a63af9feb4acb81d5b7f5007','the unrotated baseline manifest')
    for file in (sibling/'SHA256SUMS',sibling/'sources.txt'):
        for line in file.read_text().splitlines():
            if '  ' in line:
                h,name=line.split('  ',1)
                check(sha(sibling/name)==h,('source',name))
    meta=json.loads((sibling/'results/splits.json').read_text())
    hashes={}
    npy={}
    for split,h in [('cal','3ad26b10d6cbc5fd34818a16a10a3be0c6c076e013fb9fc5e7378ead0d06f8ac'),
                    ('eval','1d570a1d9282cf0dcdd8729222353ccca7db3cd50389da054d6b780f0870fc97')]:
        npy[split]=sha(old/(split+'.npy'))
        check(npy[split]==meta[split]['npy_sha256'],split+' file')
        a=np.load(old/(split+'.npy'))
        hashes[split]=hashlib.sha256(a.astype('<u4').tobytes()).hexdigest()
        check(a.shape==(32,128) and hashes[split]==h,split)
    return dict(commits=commits,revision=revision,weights=SHA,token_hashes=hashes,npy_sha256=npy)
if __name__=='__main__':
    info=verify_inputs()
    print(info,flush=True)
    writejson(RESULTS/'inputs.json',dict(**info,rss_kib=rss()))
