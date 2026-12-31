"""Second gate calculation from the five human-readable tables alone (G2 through G6)."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(table):
    with (ROOT/(table+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def independent():
    plan = json.loads((ROOT/'PREREGISTRATION.json').read_text())
    lengths = plan['lengths']
    primary = lengths[:-1]
    seeds = plan['seeds']
    index = {}
    # All coordinates oriented so that a positive difference is favorable.
    for table, columns in [
        ('TRAIN_SCALING', [('train_ms_step','ms_step',-1),('train_peak_mib','peak_mib',-1),
                           ('train_energy_tok_per_j','energy_tok_per_j',1)]),
        ('DECODE_SCALING',[('decode_ms_tok','ms_tok',-1),('decode_cache_bytes','cache_bytes',-1),
                           ('decode_energy_tok_per_j','energy_tok_per_j',1)]),
        ('WIKITEXT_NLL',[('test_nll','test_nll',-1)]),
        ('EXTRAPOLATION',[('greedy_exact','greedy_exact',1)]),
        ('NEEDLE_RECALL',[('needle','exact',1)])]:
        for row in load(table):
            t = int(row['T'])
            cell = index.setdefault((t,int(row['seed']),row['arm']), {})
            for name, field, direction in columns:
                if name == 'needle':
                    name = {64:'near',t//2:'middle',t-96:'far'}[int(row['distance'])]
                if name in cell:
                    raise ValueError('duplicate metric')
                if row[field]:
                    cell[name] = direction * float(row[field])
    system = list(index[primary[0],seeds[0],'A'])[:6]
    seven = system + ['test_nll']
    behavioral = ['greedy_exact','near','middle','far']

    def compare(grid, arms, fields, base='A'):
        failed = [t for t in grid for s in seeds for arm in arms for col in fields
                  if index[t,s,arm][col] <= index[t,s,base][col]]
        return min((t for t in grid if t > max(failed, default=0)), default=None)

    verdict = json.loads((ROOT/'VERDICTS.json').read_text())
    for arms in ['C','R','H','CH']:
        results = {col:compare(lengths,arms,[col]) for col in seven}
        results.update(train=compare(lengths,arms,system[:3]),decode=compare(lengths,arms,system[3:]),
                       systems=compare(lengths,arms,system), systems_wiki=compare(lengths,arms,seven),
                       all_with_recall_phase_primary=compare(primary,arms,seven+behavioral))
        if results != verdict['T_star'][arms]:
            raise ValueError(arms)
    minima = [min(index[t,s,'H'][f] for t in primary for s in seeds) for f in behavioral]
    gates = dict(G2=compare(lengths,'CH',system[:3]) is not None,
                 G3=compare(lengths,'CH',system[3:]) is not None,
                 G4=compare(primary,'CH',['test_nll']) == primary[0],
                 G5=minima[0] >= 244 and min(minima[1:]) >= 122,
                 G6=compare(primary,'C',['test_nll','greedy_exact'],'R') == primary[0])
    for name, passed in gates.items():
        if verdict['gates'][name] != passed:
            raise ValueError(name)
    return gates


if __name__ == '__main__':
    print(json.dumps(independent(), sort_keys=True))
