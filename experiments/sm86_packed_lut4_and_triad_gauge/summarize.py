"""Print Markdown tables from a completed run, with independent baseline gates."""
from pathlib import Path
import sys
import csv
import json
from statistics import mean, median


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def select(rows,**where):
    return [r for r in rows if all(r[k]==str(v) for k,v in where.items())]


def total(rows,key):
    return sum(int(r[key]) for r in rows)


def table(head,lines):
    def row(data):
        print('| '+' | '.join(map(str,data))+' |')
    row(head)
    row(['---']+['---:']*(len(head)-1))
    for line in lines:
        row(line)
    print()


def speed(row):
    return min(float(row[k]) for k in ('vs_linear','vs_matmul'))


def sweep(root):
    packed = select(read(root/'fast.csv'),method='packed')
    print('## Speed and energy by batch\n')
    print('Each entry gives the speed ratio and integrated energy ratio against the better FP16 result for that metric. Both must exceed one for a joint win. The last column gives the first tested batch where an FP16 call was faster. A tie earns no win.\n')
    summary = []
    for cache in ('hot','flush'):
        print('### '+('Repeated inputs' if cache=='hot' else 'L2 flush control')+'\n')
        grid = []
        for codec in ('Scalar-4','W80','LUT-4'):
            rows = select(packed,codec=codec,cache=cache)
            for n,k in dict.fromkeys((r['n'],r['k']) for r in rows):
                group = sorted(select(rows,n=n,k=k),key=lambda r:int(r['batch']))
                crossover = next((r['batch'] for r in group if speed(r)<1),'none')
                cells = [f"{speed(r):.3f} / {float(r['energy_ratio']):.3f}" for r in group]
                grid.append([codec,f'{n} × {k}',*cells,crossover])
            summary.append([cache,codec,len(rows),sum(speed(r)>1 for r in rows),
                sum(float(r['energy_ratio'])>1 for r in rows),
                sum(speed(r)>1 and float(r['energy_ratio'])>1 for r in rows),
                sum(float(r['max_pointwise'])<1e-4 for r in rows),
                sum(speed(r)>1 and float(r['energy_ratio'])>1 and float(r['max_pointwise'])<1e-4 for r in rows)])
        table(['Format','Rows × columns',1,2,4,8,16,'First loss'],grid)
    print('### Gates\n')
    print('Parity here means maximum pointwise relative error below 0.0001 against dense PyTorch FP32. The all column requires speed, integrated energy and parity together.\n')
    table(['Cache','Format','Cells','Speed','Energy','Both','Parity','All'],summary)
    print('### Integer batch crossover\n')
    print('B* is the first strictly faster FP16 median against either API. The intermediate batches use a separate timing run. Only the full stage energy is available for these extra timings. No profiler identified the internal cuBLAS instruction path.\n')
    extra = select(read(root/'boundary.csv'),method='packed')
    cells = []
    for cache in ('hot','flush'):
        for codec in ('Scalar-4','W80','LUT-4'):
            q = select(packed+extra,codec=codec,cache=cache)
            for n,k in dict.fromkeys((r['n'],r['k']) for r in q):
                group = sorted(select(q,n=n,k=k),key=lambda r:int(r['batch']))
                first = next((r['batch'] for r in group if speed(r)<1),'none')
                cells.append([cache,codec,f'{n} × {k}',*[f'{speed(r):.3f}' for r in group if int(r['batch'])<=8],first])
    table(['Cache','Format','Shape',1,2,3,4,5,6,7,8,'B*'],cells)
    for metric in ('relative_inf','max_vector_l2','max_pointwise'):
        print(f"* Maximum `{metric}` was {max(float(r[metric]) for r in packed):.9g}.")
    print()
    if (root/'parity.csv').exists():
        ordered = read(root/'parity.csv')
        print(f"The ordered CPU check had {total(ordered,'mismatches')} bit differences over {len(ordered)} cases. Its maximum pointwise relative error was {max(float(r['max_pointwise']) for r in ordered):.9g}.\n")


def fidelity(root):
    layers,tiles = read(root/'fidelity.csv'),read(root/'tiles.csv')
    print('## Real weight error and vocabulary decisions\n')
    print('The first error column averages 40 tiles. The remaining columns cover twelve full Qwen2.5 0.5B attention projections. Hits count agreements with the unmodified model across all interventions.\n')
    lines = []
    for codec in dict.fromkeys(r['codec'] for r in layers):
        q = select(layers,codec=codec)
        tiny = select(tiles,codec=codec)
        lines.append([codec,f"{mean(float(r['frob']) for r in tiny):.6f}",
            *[f'{mean(float(r[key]) for r in q):.6f}' for key in ('frob','output_l2','cosine')],
            total(q,'channel_hits'),total(q,'logit_hits'),total(q,'tokens')])
    table(['Format','Tile error','Weight error','Output error','Cosine','Channel hits','Logit hits','Total'],lines)


def transfer(root):
    rows = read(root/'triad.csv')
    arms = ['self','raw','fit8','fit16','fit32','shared','shuffle']
    print('## Five seed cartridge exchange\n')
    print('Counts pool both record counts and both depths. Joint requires all hops. Cross counts joint success on programs that switch tables. Trace is the mean key inner product with the receiving frame.\n')
    lines = []
    for arm in arms:
        q = select(rows,arm=arm,policy='full')
        cross = select(q,composition='cross')
        lines.append([arm,total(q,'answers'),total(q,'joint'),total(q,'queries'),total(cross,'joint'),
                      total(cross,'queries'),f"{mean(float(r['trace']) for r in q):.5f}"])
    table(['Arm','Answers','Joint','Total','Cross','Cross total','Trace'],lines)
    align = read(root/'alignment.csv')
    print('Each fitted transport includes anchor reads, one FP64 SVD and both memory planes. The first CUDA library call can affect the mean. Write probes are separate.\n')
    table(['Anchors','Encoder calls','Median µs','Mean µs','Worst residual'],
          [[n,2*n,f"{median(float(r['align_us']) for r in q):.3f}",
            f"{mean(float(r['align_us']) for r in q):.3f}",f"{max(float(r['residual']) for r in q):.3g}"]
           for n in (8,16,32) for q in [select(align,anchors=n)]])
    print('### Early exit\n')
    print('Flips compare final answers against the full eight updates per hop within each arm. A preserved answer can be wrong.\n')
    lines = []
    for arm in ['all']+arms:
        for policy in ('clock','l2','halt','residual'):
            q = select(rows,policy=policy)
            if arm!='all':
                q = select(q,arm=arm)
            used,budget = total(q,'steps'),total(q,'budget')
            lines.append([arm,policy,total(q,'queries'),total(q,'flips'),used,budget,
                          f'{100*(1-used/budget):.3f}'])
    table(['Arm','Policy','Queries','Flips','Active','Budget','Saved %'],lines)


def report(root):
    print('## Laptop GPU board readings\n')
    print('Board energy excludes host CPU and RAM. The throughput unit changes by stage as described in the README.\n')
    lines = []
    for stage in ('initial/original','original','fast','fidelity','triad','parity','boundary'):
        path = root/(stage+'_device.json')
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        lines.append([stage,*[f'{r[key]:.6g}' for key in ('seconds','nvml_avg_power_w','energy_wh_run',
                      'energy_j_per_tok','energy_tok_per_j','board_peak_mib')],
                      (root/(stage+'.teardown_mib.txt')).read_text().strip()])
    table(['Stage','s','W','Wh','J per unit','Units per J','Peak MiB','Exit MiB'],lines)
    print('## Original fixtures\n')
    print('Projection vectors count once per batch element. Attention vectors count once per query. For attention the FP32 column uses the rounded double reference.\n')
    table(['Case','µs','GB/s','W','mJ per vector','FP32 max','FP64 max'],
          [[r['case'],*[f'{float(r[k]):.7g}' for k in ('us','GB_s','nvml_avg_power_w',
           'energy_mj_per_vec','abs_fp32','abs_fp64')]] for r in read(root/'original.csv')])
    sweep(root)
    fidelity(root)
    transfer(root)


if __name__=='__main__':
    if sys.argv[1:]!=['--check']:
        report(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results')
