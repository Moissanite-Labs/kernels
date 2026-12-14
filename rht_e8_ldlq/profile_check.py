"""Check the raw latency samples and the per-round timing partitions."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import ROOT, RESULTS, check, np, sha


def check_summary(summary,x):
    lo,mid,hi = np.percentile(x,[25,50,75])
    expected = dict(q1=lo,median=mid,q3=hi,iqr=hi-lo)
    check(summary.keys()==expected.keys() and
          all(abs(summary[k]-v)<1e-10 for k,v in expected.items()),'timing quartiles')


def verify_profiles():
    legacy = ROOT.parent/'e8-unrotated-baseline/results/decode.json'
    prior = json.loads(legacy.read_text())['methods']
    digests = {}
    for full in (False,True):
        filename = RESULTS/('profile_full.json' if full else 'profile.json')
        digests[filename.stem] = sha(filename)
        data = json.loads(filename.read_text())
        check(data['rss_kib']<819200 and set(data['methods'])==set(prior),'profile formats')
        n,replays = (5,12) if full else (11,3)
        check(data['rounds']==n and data['spin_count']==5000,'OpenMP timing rounds')
        for name,report in data['methods'].items():
            check(report['sha256']==prior[name]['sha256'],'different the unrotated baseline pack')
            if full:
                check(report['logits_sha256']==prior[name]['full_logits_sha256'],'logit hash')
                for mode in ('old1','old8','wall8'):
                    samples = np.array([row['ns'] for row in report['trials'][mode]])
                    check(samples.shape==(n,replays,2) and (samples[:,:,0]>0).all() and
                          (samples[:,:,0]<samples[:,:,1]).all(),'full timing samples')
                    for j,scope in enumerate(('linear_ms','full_ms')):
                        check_summary(report['summary'][mode][scope],
                                      samples[:,:,j].mean(axis=1)/1e6)
                budget = samples[:,:,0].sum(axis=1)  # wall8
            else:
                for mode,rows in report['sweep_ns'].items():
                    samples = np.array(rows)
                    check(samples.shape==(n,replays) and (samples>0).all(),'replay samples')
                    check_summary(report['sweep_ms'][mode],samples.mean(axis=1)/1e6)
                budget = np.array(report['sweep_ns']['trace']).sum(axis=1)
            part = np.array(report['trace_rounds_ns'])
            check(part.shape==(n,5) and (part>=0).all() and
                  (part.sum(axis=1)<=budget).all(),'clock partition overrun')
            all_rows = report['trace']['all']
            check(all_rows['jobs']==n*replays*210,'incomplete projection trace')
            ms = part/replays/1e6
            check_summary(all_rows['wall_ms'],ms.sum(axis=1))
            for j,k in enumerate(data['terms']):
                measured = all_rows['pooled_ms'][k]
                pieces = sum(v['pooled_ms'][k] for shape,v in report['trace'].items()
                             if shape!='all')
                check(abs(ms[:,j].mean()-measured)<1e-10 and abs(pieces-measured)<1e-10,
                      'mean and per-shape attribution')
    return digests


if __name__=='__main__':
    print(json.dumps(verify_profiles(),sort_keys=True))
