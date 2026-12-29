"""Reconstruct effects and gates from window, prediction and trial evidence."""
import hashlib
import json
import math
import statistics

import decode45
from runtime45 import energy, summarize
from spec45 import (ARMS, ROPE, KALMAN, ZORN, CELLS, SMOKE_CELLS, WIDTHS, CONTEXT, GATES,
                    GPU_RSS_KIB, CPU_RSS_KIB, BOARD_LIMIT, ALLOC_LIMIT, GPU, STEPS, MUTATIONS,
                    require, key)
from quality45 import replay_quality
from symbolic45 import replay_graph


def digest(obj):
    return hashlib.sha256(json.dumps(obj, allow_nan=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def spill_fit(widths, deltas, capacity):
    """OLS for incremental time saved, using excess bytes of the largest GEMV."""
    x = [max(0., (12*d*d-capacity)/2**20) for d in widths]
    xm, ym = statistics.mean(x), statistics.mean(deltas)
    slope = sum((v-xm)*(w-ym) for v,w in zip(x,deltas,strict=True))/sum((v-xm)**2 for v in x)
    intercept = ym-slope*xm
    predicted = [intercept+slope*v for v in x]
    ss = sum((w-ym)**2 for w in deltas)
    error = sum((a-b)**2 for a,b in zip(deltas,predicted,strict=True))
    return dict(us_intercept=intercept, us_per_MiB=slope, predicted_us=predicted,
                r_squared=1-error/ss if ss else None, observed_us=deltas,
                fitted_zero_d=math.sqrt((capacity-2**20*intercept/slope)/12)
                if slope > 0 and intercept < 0 else None)


def crossover(rates, capacity):
    curves = {}
    for l in CONTEXT:
        rows = [rates[key(d,4,l)] for d in WIDTHS]
        curves[str(l)] = [r[ZORN]['tok_s']/r[KALMAN]['tok_s'] for r in rows]
    speed = [statistics.geometric_mean(v) for v in zip(*curves.values(), strict=True)]
    gain = [statistics.mean(1.e6*(1/r[KALMAN]['tok_s']-1/r[ZORN]['tok_s'])
                            for r in (rates[key(d,4,l)] for l in CONTEXT)) for d in WIDTHS]
    fit = spill_fit(WIDTHS, gain, capacity)
    first = next((i for i,s in enumerate(speed) if s > 1), len(speed))
    lower = WIDTHS[first-1] if first else None
    upper = WIDTHS[first] if first < len(speed) else None
    interp = None
    if lower and upper:
        fraction = -math.log(speed[first-1])/math.log(speed[first]/speed[first-1])
        interp = lower*(upper/lower)**fraction
    return dict(widths=list(WIDTHS), L2_bytes=capacity, L2_up_gate_d=math.sqrt(capacity/12),
                L2_square_d=math.sqrt(capacity/2), L2_down_d=math.sqrt(capacity/6),
                speedup_by_length=curves, geometric_speedup=speed,
                monotone=all(a < b for a,b in zip(speed, speed[1:])),
                d_star_bracket=[lower, upper], first_tested_win=upper,
                log_interpolated_d_star=interp, fit=fit)


def contrasts(rates, windows):
    result = {}
    for name, base in (('joint', ROPE), ('incremental', KALMAN)):
        metrics = {}
        for metric, field in (('tok_s', 'tok_s'), ('tok_j', 'energy_tok_per_j')):
            metrics[metric] = rates[ZORN][metric]/rates[base][metric]
            metrics['paired_'+metric] = [a[field]/b[field] for a,b in
                                        zip(windows[ZORN], windows[base], strict=True)]
        result[name] = metrics
    return result


def hardware(resources, elapsed):
    r = resources
    h = r['hardware']
    require(h['name'] == GPU and h['sm'] == [8, 6] and 7.5 <= h['memory_bytes']/2**30 <= 8.1
            and 0 < h['l2_bytes'] <= 12*2**20 and r['uuid'].startswith('GPU-')
            and r['power_source'] == 'NVML', 'wrong hardware')
    trace = r['raw_s_w_bytes']
    require(len(trace) == r['power_samples'] >= 50 and
            all(a[0] < b[0] for a,b in zip(trace,trace[1:])) and
            0 < trace[0][0] < trace[-1][0] <= r['suite_wall_s'] <= elapsed and
            all(0 < w < 1000 and 0 < mem < BOARD_LIMIT for _,w,mem in trace) and
            max(p[2] for p in trace) == r['peak_sampled_board_bytes'], 'NVML telemetry')
    replay = energy(trace, trace[0][0], trace[-1][0], 1)
    require(replay['energy_j_per_tok'] == r['suite_joules'], 'integrated suite energy')
    cap = min(ALLOC_LIMIT, BOARD_LIMIT-trace[0][2]-128*2**20)
    require(0 < r['peak_allocated_bytes'] <= r['peak_reserved_bytes'] <= r['allocator_cap_bytes']
            == cap and 0 <= r['before_workspace_clear_bytes'] <= r['peak_allocated_bytes']
            and r['exit_allocated_bytes'] == 0, 'allocator cleanup')
    return trace


def replay_decode(d):
    gpu = d['device'] == 'cuda'
    cells = CELLS if gpu else SMOKE_CELLS
    require(set(d['decode']) == {key(*cell) for cell in cells}, 'decode grid')
    rates, speedups = {}, {}
    if gpu:
        trace = hardware(d['resources'], d['wall_s'])
        last = trace[0][0]
    for index, (width, depth, length) in enumerate(cells):
        name = key(width, depth, length)
        cell = d['decode'][name]
        expected = decode45.layout(width, depth, length)
        require(all(cell[k] == v for k,v in expected.items()) and
                0 <= cell['matched_input_max_relative'] < .03 and set(cell['probes']) == set(ARMS)
                and cell['resident_weight_bytes'] < ALLOC_LIMIT, 'decode footprint or parity')
        if length == 256:
            require(set(cell['step_vs_reprefill']) == set(ARMS) and
                    all(0 <= v < .03 for v in cell['step_vs_reprefill'].values()), 'cache append')
        for p in cell['probes'].values():
            require(len(p['generated']) == STEPS and p['graph'] is gpu and
                    all(type(t) is int and 0 <= t < width for t in [p['first'], *p['generated']])
                    and (not gpu or 0 <= p['replay_max_relative'] < .001), 'decode graph probe')
        require(cell['probes'][KALMAN]['first'] == cell['probes'][ZORN]['first'], 'unmatched input')
        if gpu:
            require(cell['resident_weight_bytes']+max(cell['cache_bytes'].values())
                    <= cell['peak_allocated_bytes'] <= cell['peak_reserved_bytes']
                    <= d['resources']['peak_reserved_bytes'] and
                    cell['peak_allocated_bytes'] <= d['resources']['peak_allocated_bytes'], 'cell VRAM')
            rates[name], last = summarize(cell['windows'], trace, index, last, width)
            speedups[name] = contrasts(rates[name], cell['windows'])
        else:
            require('windows' not in cell and cell['probes'][ZORN] == cell['probes'][KALMAN],
                    'invalid CPU smoke')
    return rates, speedups


def scale_pass(speedups, metric, incremental):
    for width, depth, length in CELLS:
        v = speedups[key(width, depth, length)]
        if length == 2048 and v['joint'][metric] < 2.:
            return False
        if width >= 2048 and (v['incremental'][metric] < incremental or v['joint'][metric] <= 1.):
            return False
    return True


def graph_pass(summary):
    return all(v['accuracy'] >= .95 and v['accuracy']-v['innovation'] >= .25-1.e-12
               and v['false_trigger'] < .05 and v['swap'] < .05 for v in summary.values())


def check_rss(gpu, peak):
    require(type(peak) is int and 0 < peak < (GPU_RSS_KIB if gpu else CPU_RSS_KIB), 'host RSS cap')


def decide(d, sealed):
    require(d['prereg_sha256'] == sealed and d['phase'] == 'complete' and
            d['device'] in ('cpu', 'cuda') and d['smoke'] is (d['device'] == 'cpu'), 'identity')
    require(d['audit']['rejected'] == list(MUTATIONS) and d['audit']['replay'] is True,
            'missing audit')
    gpu = not d['smoke']
    quality = replay_quality(d['quality'])
    graph = replay_graph(d['graph'])
    rates, speedups = replay_decode(d)
    stats = dict(quality=quality, symbolic=graph, meets_symbolic_thresholds=graph_pass(graph),
                 rates=rates, speedups=speedups)
    if not gpu:
        require(d['cuda_initialized'] is False and d['resources']['power_samples'] == 0
                and d['resources']['peak_allocated_bytes'] is None, 'CPU telemetry')
        return dict(gates=dict.fromkeys(GATES,'UNMEASURED_CPU'), verdict='CPU_SMOKE_ONLY', effects=stats)
    check_rss(True, d['peak_host_rss_kib'])
    stats['crossover'] = c = crossover(rates, d['resources']['hardware']['l2_bytes'])
    tests = [scale_pass(speedups, 'tok_s', 1.25), quality['pass'],
             scale_pass(speedups, 'tok_j', 1.20), graph_pass(graph),
             c['monotone'] and c['first_tested_win'] is not None and c['fit']['us_per_MiB'] > 0,
             d['wall_s'] <= 280 and d['resources']['peak_sampled_board_bytes'] < 4.5*2**30
             and d['resources']['exit_allocated_bytes'] == 0 and len(d['audit']['rejected']) >= 8]
    gates = dict(zip(GATES, ('PASS' if x else 'KILL' for x in tests), strict=True))
    return dict(gates=gates, verdict='PASS' if all(tests) else 'KILL', effects=stats)
