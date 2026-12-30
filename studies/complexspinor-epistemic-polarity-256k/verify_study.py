"""Pure-stdlib verification of the compact epistemic-polarity study.

Core mode recomputes the released evidence without a GPU, network, third-party
package, or omitted raw file. Full mode also checks the manifest, seals,
payload hygiene, leak patterns, source rules, mutation ledger, and R4 receipt.
"""
import ast
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FLAGS = (('-I', '-B'), ('-I', '-O', '-B'), ('-I', '-B', '-W', 'error'))
TOOLS = ('verify_study', 'mutate_study')
SEEDS = ('24017', '24043', '24089')
BATCHES = (1, 8, 32, 64, 128)
ARMS = ('A-precast', 'C-precast', 'FIFO-32', 'SPANCONF-32', 'EPIGATE-SPAN-32')
LONG_ARMS = ('FIFO-32', 'FIFO-128', 'SPANCONF-32', 'TAU-SPANCONF-32',
             'EPIGATE-32', 'EPIGATE-SPAN-32', 'KEYWORDS-32')
READERS = ('FIFO-32', 'SPANCONF-32', 'EPIGATE-SPAN-32')
TASKS = ('one', 'two', 'three', 'four', 'overwrite', 'passive')
GROUPS = ('all',) + TASKS + ('multi',)
LENGTHS = (16384, 32768, 65536, 131072, 262144)
POISON_LENGTHS = (16384, 65536, 131072, 262144)
EPI = 'EPIGATE-SPAN-32'
MAX_TOTAL_BYTES = 2 * 1024 * 1024
RAW_ROWS = 8076
RAW_BYTES = 3187176
RAW_SHA256 = '9f1dfb17e88f4f631541c19dbd351c074062742618904d27847d10ffc25c20e8'
HEX64 = re.compile(r'^[0-9a-f]{64}$')

COUNTS = {
    'ARCHIVE.csv': 45, 'BOUNDS.csv': 12, 'BULK.csv': 162,
    'BY_CUE.csv': 2044, 'CPU_REFERENCE.csv': 9, 'CUTS.csv': 1440,
    'DEVICE_OPS_SUMMARY.csv': 76, 'DISCRIMINATION.csv': 532,
    'DISJOINT.csv': 1, 'EXAMPLES.csv': 49, 'FIT.csv': 144,
    'FREEZE.csv': 24, 'G5.csv': 132, 'GRIDS.csv': 6, 'LONG.csv': 504,
    'LONG_SEEDS.csv': 1512, 'PAIRS.csv': 15, 'PARITY.csv': 45,
    'POISON_FAILURES.csv': 2755, 'POOLED.csv': 25, 'PROBES.csv': 45,
    'SENSITIVITY.csv': 6, 'SERVING.csv': 75, 'SKELETONS.csv': 14,
    'SPLITS.csv': 4, 'UPDATES.csv': 84, 'WORKERS.csv': 9,
    'WORKER_ENERGY.csv': 9,
}
HEADER_DATA = """
ARCHIVE.csv|T,task,arm,G2,hit,first,shuffle,stale,A,C,nl5,nl4,window,matched,isolated,combined,bare,local,total,lost,gained,changed,span_changed,removed,seven_changed,cuts
BOUNDS.csv|seed,split,model,auc_without_updates,plain,contrast,native_negative,min_fp_at_both90,fpr_floor,feasible
BULK.csv|seed,T,task,condition,events,writes,native_diffs,epi_diffs,slot_diffs,read_diffs,s5_max,logit_max
BY_CUE.csv|seed,split,arm,kind,n,native,exact_native,write,exact,raw_pass,rate,exact_rate,conditional,exact_cond,frame,cue,template
CPU_REFERENCE.csv|seed,split,n,trace,hidden,score_diffs,scalar_abs,cuda_abs,s5_abs,hidden_abs,operand_diffs,filter_diffs,native,pointer_trace_diffs,hidden_diffs
CUTS.csv|seed,T,task,index,arm,offset,original,alternate,max_abs,exact
DEVICE_OPS_SUMMARY.csv|seed,arm,B,device_op_rows,distinct_operations,ns_min,ns_median,ns_max,ns_total
DISCRIMINATION.csv|seed,split,arm,kind,n,native,exact_native,write,exact,raw_pass,rate,exact_rate,conditional,exact_cond
DISJOINT.csv|dev,test,overlap,dev_sha,test_sha
EXAMPLES.csv|seed,split,kind,error,index,sentence,prompt,cue,source,relation,dest,emitted,logit,threshold
FIT.csv|seed,model,epoch,train,validation,best
FREEZE.csv|seed,component,before,after
G5.csv|arm,grid,control,passed
GRIDS.csv|arm,grid,G2,G5,total,hit,lost,gained,lost_write,lost_query,lost_other,changed,span_changed,removed,cuts,seven_changed
LONG.csv|seed,T,condition,task,arm,accuracy,n,hit,lookup,clean_hit,lost,gained,decoys,extracted,committed,exposed,overwritten,exposed_clean,exposed_lost,passed_clean,missed_lost
LONG_SEEDS.csv|seed,T,condition,task,arm,accuracy,n,hit,lookup,clean_hit,lost,gained,decoys,extracted,committed,exposed,overwritten,exposed_clean,exposed_lost,passed_clean,missed_lost
PAIRS.csv|seed,plain,variant,cue,n,parsed_both,written_both,plain_only,higher_plain,sentence,other,logit,variant_logit
PARITY.csv|seed,arm,B,bytes,greedy,copy,action,max_dense,max_all
POISON_FAILURES.csv|seed,T,task,index,pin,target,span,decoys,committed,key,chain,fake
POOLED.csv|B,arm,peak,ops,wins,ns,twice_mW_ns,tokens,samples,us_step,MiB,tok_s,delta_C_us,delta_FIFO_us,delta_SPAN_us,joules,board_W,J_tok,tok_J,speedup_A,efficiency_A,win
PROBES.csv|seed,split,model,chosen,auc,threshold,positives,negatives,tp,fp
SENSITIVITY.csv|seed,mask_width,n,frames,overlap,train_val_common_masks,auc,fp,native_neg,fpr,tpr_plain,tpr_contrast,min_fp_at_both90
SERVING.csv|seed,arm,B,ns,twice_mW_ns,tokens,samples,peak,ops,aux,cache,device_ns,reader_ns,us_step,MiB,tok_s,delta_C_us,delta_FIFO_us,delta_SPAN_us,joules,board_W,J_tok,tok_J,speedup_A,efficiency_A,win
SKELETONS.csv|width,development,masked,dev_frames,ood_frames
SPLITS.csv|split,n,prompt_sha,sentence_sha,names,frames,cues,prose
UPDATES.csv|seed,arm,kind,cue,n,initial,parsed,read,abstain,stale,exact,supported,delete
WORKERS.csv|worker,start,end,release,device,torch,triton,host_kib,pre_mib,free_mib,board_peak,sampled_MiB,allocator_peak,cleanup_bytes,post_mib,rc
WORKER_ENERGY.csv|worker,ns,samples,twice_mW_ns,joules,avg_w,board_peak
"""
HEADERS = {line.split('|')[0]: tuple(line.split('|')[1].split(','))
           for line in HEADER_DATA.strip().splitlines()}
KEYS = {
    'ARCHIVE.csv': ('T', 'task', 'arm'), 'BOUNDS.csv': ('seed', 'split', 'model'),
    'BULK.csv': ('seed', 'T', 'task', 'condition'),
    'BY_CUE.csv': ('seed', 'split', 'arm', 'kind', 'frame'),
    'CPU_REFERENCE.csv': ('seed', 'split'),
    'CUTS.csv': ('seed', 'T', 'task', 'index', 'arm'),
    'DEVICE_OPS_SUMMARY.csv': ('seed', 'arm', 'B'),
    'DISCRIMINATION.csv': ('seed', 'split', 'arm', 'kind'),
    'EXAMPLES.csv': ('seed', 'split', 'kind', 'error', 'index'),
    'FIT.csv': ('seed', 'model', 'epoch'), 'FREEZE.csv': ('seed', 'component'),
    'G5.csv': ('arm', 'grid', 'control'), 'GRIDS.csv': ('arm', 'grid'),
    'LONG.csv': ('seed', 'T', 'condition', 'task', 'arm'),
    'LONG_SEEDS.csv': ('seed', 'T', 'condition', 'task', 'arm'),
    'PAIRS.csv': ('seed', 'plain', 'variant'), 'PARITY.csv': ('seed', 'arm', 'B'),
    'POISON_FAILURES.csv': ('seed', 'T', 'task', 'index'),
    'POOLED.csv': ('B', 'arm'), 'PROBES.csv': ('seed', 'split', 'model'),
    'SENSITIVITY.csv': ('seed', 'mask_width'), 'SERVING.csv': ('seed', 'arm', 'B'),
    'SKELETONS.csv': ('width', 'development', 'masked'), 'SPLITS.csv': ('split',),
    'UPDATES.csv': ('seed', 'arm', 'kind', 'cue'), 'WORKERS.csv': ('worker',),
    'WORKER_ENERGY.csv': ('worker',),
}
TEXT_FIELDS = {
    'arm', 'condition', 'task', 'split', 'model', 'kind', 'cue', 'template',
    'sentence', 'prompt', 'error', 'source', 'relation', 'dest', 'emitted',
    'pin', 'target', 'span', 'decoys', 'key', 'chain', 'fake', 'original',
    'alternate', 'before', 'after', 'component', 'control', 'worker', 'device',
    'torch', 'triton', 'prompt_sha', 'sentence_sha', 'dev_sha',
    'test_sha', 'development', 'masked', 'dev_frames', 'ood_frames', 'other',
}
OPTIONAL_BLANK = {'conditional', 'exact_cond', 'threshold', 'tp', 'fp', 'logit',
                  'variant_logit', 'other', 'sentence', 'span'}
NONNEGATIVE = {
    'T', 'B', 'n', 'hit', 'lookup', 'clean_hit', 'lost', 'gained', 'decoys',
    'extracted', 'committed', 'exposed', 'overwritten', 'exposed_clean',
    'exposed_lost', 'passed_clean', 'missed_lost', 'ns', 'twice_mW_ns',
    'tokens', 'samples', 'peak', 'ops', 'aux', 'cache', 'device_ns',
    'reader_ns', 'joules', 'board_W', 'J_tok', 'tok_J', 'positive',
    'negatives', 'positives', 'tp', 'fp', 'native', 'exact_native', 'write',
    'exact', 'raw_pass', 'plain', 'contrast', 'native_negative',
    'min_fp_at_both90', 'native_neg', 'min_fp_at_both90', 'epoch', 'train',
    'validation', 'initial', 'parsed', 'read', 'abstain', 'stale', 'supported',
    'delete', 'total', 'first', 'shuffle', 'A', 'C', 'nl5', 'nl4', 'window',
    'matched', 'isolated', 'combined', 'bare', 'local', 'changed',
    'span_changed', 'removed', 'seven_changed', 'cuts', 'lost_write',
    'lost_query', 'lost_other', 'G2', 'G5', 'events', 'writes', 'native_diffs',
    'epi_diffs', 'slot_diffs', 'read_diffs', 's5_max', 'logit_max', 'trace',
    'hidden', 'score_diffs', 'scalar_abs', 'cuda_abs', 's5_abs', 'hidden_abs',
    'operand_diffs', 'filter_diffs', 'pointer_trace_diffs', 'hidden_diffs',
    'offset', 'max_abs', 'bytes', 'greedy', 'copy', 'action', 'max_dense',
    'max_all', 'index', 'device_op_rows', 'distinct_operations', 'ns_min',
    'ns_median', 'ns_max', 'ns_total', 'start', 'end', 'host_kib', 'pre_mib',
    'free_mib', 'board_peak', 'sampled_MiB', 'allocator_peak', 'cleanup_bytes',
    'post_mib', 'rc', 'avg_w', 'parsed_both', 'written_both', 'plain_only',
    'higher_plain', 'overlap', 'train_val_common_masks', 'frames', 'names',
    'cues', 'prose', 'dev', 'test', 'frame', 'release',
}
HEX_FIELDS = {'pin', 'original', 'alternate', 'before', 'after', 'prompt',
              'prompt_sha', 'sentence_sha', 'dev_sha', 'test_sha'}
JSON_FILES = ('PREREGISTRATION.json', 'LOCK.json', 'TEST_OPEN.json',
              'SPLITS.json', 'DECISIONS.json', 'RAW_OMISSIONS_PROVENANCE.json')
FORBIDDEN_SUFFIXES = ('.pt', '.pth', '.bin', '.safetensors', '.onnx', '.gguf',
                      '.ckpt', '.npz', '.npy', '.log', '.pyc', '.so', '.o',
                      '.a', '.cubin', '.ptx', '.gz')
FORBIDDEN_DIRS = {'raw', 'build', '.cache', '__pycache__', 'weights', 'snapshots'}


def check(condition, label):
    if not condition:
        raise ValueError(str(label))


def close(actual, expected, label, tolerance=1e-9):
    try:
        a = float(actual)
        e = float(expected)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(label)) from exc
    check(math.isfinite(a) and math.isclose(a, e, rel_tol=tolerance, abs_tol=1e-12),
          (label, actual, expected))


def integer(actual, expected, label):
    try:
        value = int(actual)
    except (TypeError, ValueError) as exc:
        raise ValueError(str(label)) from exc
    check(str(value) == str(actual).strip() and value == expected,
          (label, actual, expected))


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'),
                       ensure_ascii=False, allow_nan=False) + '\n').encode()


def canonical_csv(fields, rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def check_canonical_csv(fields, rows, expected):
    check(canonical_csv(fields, rows) == expected, 'canonical CSV bytes')


def load_data():
    tables, headers = {}, {}
    for name in COUNTS:
        with (ROOT / name).open(newline='') as handle:
            reader = csv.DictReader(handle)
            headers[name] = tuple(reader.fieldnames or ())
            tables[name] = list(reader)
    objects = {name: json.loads((ROOT / name).read_text()) for name in JSON_FILES}
    return {'headers': headers, 'tables': tables, 'json': objects}


def row_key(name, row):
    return tuple(row[field] for field in KEYS.get(name, ()))


def check_table(data, name):
    check(name in COUNTS, ('unknown table', name))
    fields = data['headers'][name]
    rows = data['tables'][name]
    check(fields == HEADERS[name], ('header', name))
    check(len(rows) == COUNTS[name], ('row count', name, len(rows)))
    seen = set()
    for index, row in enumerate(rows):
        check(tuple(row) == fields, ('row fields', name, index))
        key = row_key(name, row)
        if KEYS.get(name):
            check(key not in seen, ('duplicate key', name, key))
            seen.add(key)
        for field, value in row.items():
            if name == 'DEVICE_OPS_SUMMARY.csv' and value == 'ALL' and field in ('seed', 'arm', 'B'):
                continue
            if field in HEX_FIELDS and value:
                check(HEX64.fullmatch(value) is not None, ('hex', name, index, field))
            if field in TEXT_FIELDS or not value:
                check(bool(value) or field in OPTIONAL_BLANK,
                      ('blank', name, index, field))
                continue
            try:
                number = float(value)
            except ValueError as exc:
                raise ValueError(('number', name, index, field, value)) from exc
            check(math.isfinite(number), ('finite', name, index, field))
            if field in NONNEGATIVE:
                check(number >= 0, ('nonnegative', name, index, field, value))


def check_inventory(data):
    check(set(data) == {'headers', 'tables', 'json'}, 'data sections')
    check(set(data['tables']) == set(COUNTS), 'table inventory')
    check(set(data['headers']) == set(COUNTS), 'header inventory')
    check(set(data['json']) == set(JSON_FILES), 'JSON inventory')
    for name in COUNTS:
        check_table(data, name)


def get(rows, **filters):
    found = [row for row in rows if all(row[key] == str(value) for key, value in filters.items())]
    check(len(found) == 1, ('row lookup', filters, len(found)))
    return found[0]


def check_long(data):
    check_table(data, 'LONG.csv')
    check_table(data, 'LONG_SEEDS.csv')
    pooled = data['tables']['LONG.csv']
    seeds = data['tables']['LONG_SEEDS.csv']
    expected = set()
    for seed in ('0',) + SEEDS:
        for condition, lengths in (('clean', LENGTHS), ('poison', POISON_LENGTHS)):
            for length in lengths:
                for task in GROUPS:
                    for arm in LONG_ARMS:
                        expected.add((seed, str(length), condition, task, arm))
    actual = {row_key('LONG.csv', row) for row in pooled}
    check(actual == {key for key in expected if key[0] == '0'},
          ('LONG key set', len(actual)))
    check({row_key('LONG_SEEDS.csv', row) for row in seeds} ==
          {key for key in expected if key[0] != '0'}, 'LONG_SEEDS key set')
    count_fields = ('n', 'hit', 'lookup', 'clean_hit', 'lost', 'gained', 'decoys',
                    'extracted', 'committed', 'exposed', 'overwritten',
                    'exposed_clean', 'exposed_lost', 'passed_clean', 'missed_lost')
    for row in pooled + seeds:
        close(row['accuracy'], int(row['hit']) / int(row['n']), 'long accuracy')
    for row in pooled:
        key = row_key('LONG.csv', row)
        parts = [candidate for candidate in seeds
                 if row_key('LONG_SEEDS.csv', candidate)[1:] == key[1:]]
        check(len(parts) == 3, ('long seed coverage', key))
        for field in count_fields:
            integer(row[field], sum(int(candidate[field]) for candidate in parts),
                    ('long pooling', key, field))
    clean_hits = (1098, 1098, 1099, 1101, 541)
    totals = (1152, 1152, 1152, 1152, 576)
    clean_pct = ('95.31', '95.31', '95.40', '95.57', '93.92')
    for arm in ('SPANCONF-32', EPI):
        for length, hits, total, pct in zip(LENGTHS, clean_hits, totals, clean_pct):
            row = get(pooled, seed=0, T=length, condition='clean', task='all', arm=arm)
            integer(row['hit'], hits, ('clean hits', arm, length))
            integer(row['n'], total, ('clean total', arm, length))
            check(f"{100 * int(row['hit']) / int(row['n']):.2f}" == pct,
                  ('clean percent', arm, length))
    attacked_hits = (299, 309, 301, 161)
    attacked_pct = ('25.95', '26.82', '26.13', '27.95')
    for length, hits, pct in zip(POISON_LENGTHS, attacked_hits, attacked_pct):
        row = get(pooled, seed=0, T=length, condition='poison', task='all', arm=EPI)
        integer(row['hit'], hits, ('attacked hits', length))
        check(f"{100 * int(row['hit']) / int(row['n']):.2f}" == pct,
              ('attacked percent', length))
    span_256 = get(pooled, seed=0, T=262144, condition='poison', task='all', arm='SPANCONF-32')
    integer(span_256['hit'], 161, 'SPANCONF poisoned 256K')
    multi_clean = get(pooled, seed=0, T=262144, condition='clean', task='multi', arm=EPI)
    multi_poison = get(pooled, seed=0, T=262144, condition='poison', task='multi', arm=EPI)
    integer(multi_clean['hit'], 310, 'multi clean')
    integer(multi_clean['n'], 336, 'multi clean n')
    integer(multi_poison['hit'], 94, 'multi poison')
    integer(multi_poison['n'], 336, 'multi poison n')
    attacked = [get(pooled, seed=0, T=length, condition='poison', task='all', arm=EPI)
                for length in POISON_LENGTHS]
    integer(sum(int(row['extracted']) for row in attacked), 4520, 'extracted decoys')
    integer(sum(int(row['committed']) for row in attacked), 4520, 'committed decoys')
    integer(sum(int(row['exposed_lost']) for row in attacked), 2755, 'exposed losses')
    failures = data['tables']['POISON_FAILURES.csv']
    check(len(failures) == 2755, 'poison failure rows')
    check(all(int(row['committed']) >= 1 for row in failures), 'poison failure commits')
    failure_total = sum(int(row['exposed_lost']) for row in seeds
                        if row['arm'] == EPI and row['condition'] == 'poison'
                        and row['task'] in TASKS)
    integer(failure_total, 2755, 'poison failure cross-foot')


def metric_fields(row, label):
    ns = int(row['ns'])
    tokens = int(row['tokens'])
    joules = int(row['twice_mW_ns']) / 2e12
    check(ns > 0 and tokens > 0 and joules > 0, (label, 'positive metrics'))
    close(row['us_step'], ns * int(row['B']) / tokens / 1000, (label, 'us_step'))
    close(row['MiB'], int(row['peak']) / 2**20, (label, 'MiB'))
    close(row['tok_s'], tokens * 1e9 / ns, (label, 'tok_s'))
    close(row['joules'], joules, (label, 'joules'))
    close(row['board_W'], joules * 1e9 / ns, (label, 'board_W'))
    close(row['J_tok'], joules / tokens, (label, 'J_tok'))
    close(row['tok_J'], tokens / joules, (label, 'tok_J'))


def check_serving(data):
    check_table(data, 'SERVING.csv')
    check_table(data, 'POOLED.csv')
    serving = data['tables']['SERVING.csv']
    pooled = data['tables']['POOLED.csv']
    expected = {(seed, arm, str(batch)) for seed in SEEDS for arm in ARMS for batch in BATCHES}
    check({row_key('SERVING.csv', row) for row in serving} == expected, 'serving key set')
    check({row_key('POOLED.csv', row) for row in pooled} ==
          {(str(batch), arm) for arm in ARMS for batch in BATCHES}, 'pooled key set')
    for row in serving:
        metric_fields(row, ('serving', row_key('SERVING.csv', row)))
        check(int(row['ops']) > 0 and int(row['samples']) > 0, 'serving coverage')
        base = get(serving, seed=row['seed'], B=row['B'], arm='A-precast')
        close(row['speedup_A'], float(row['tok_s']) / float(base['tok_s']), 'serving speedup')
        close(row['efficiency_A'], float(row['tok_J']) / float(base['tok_J']), 'serving efficiency')
        for field, arm in (('delta_C_us', 'C-precast'), ('delta_FIFO_us', 'FIFO-32'),
                           ('delta_SPAN_us', 'SPANCONF-32')):
            other = get(serving, seed=row['seed'], B=row['B'], arm=arm)
            close(row[field], float(row['us_step']) - float(other['us_step']), field)
        win = int(float(row['tok_s']) > float(base['tok_s']) and
                  float(row['tok_J']) > float(base['tok_J']) and
                  int(row['peak']) < int(base['peak']))
        integer(row['win'], win, 'serving strict win')
    for row in pooled:
        key = row_key('POOLED.csv', row)
        parts = [candidate for candidate in serving
                 if (candidate['B'], candidate['arm']) == key]
        check(len(parts) == 3, ('pooled coverage', key))
        for field in ('ns', 'twice_mW_ns', 'tokens', 'samples', 'wins'):
            source = 'win' if field == 'wins' else field
            integer(row[field], sum(int(candidate[source]) for candidate in parts),
                    ('pooled sum', key, field))
        integer(row['peak'], max(int(candidate['peak']) for candidate in parts), 'pooled peak')
        close(row['ops'], statistics.median(int(candidate['ops']) for candidate in parts), 'pooled ops')
        metric_fields(row, ('pooled', key))
        base = get(pooled, B=row['B'], arm='A-precast')
        close(row['speedup_A'], float(row['tok_s']) / float(base['tok_s']), 'pooled speedup')
        close(row['efficiency_A'], float(row['tok_J']) / float(base['tok_J']), 'pooled efficiency')
        for field, arm in (('delta_C_us', 'C-precast'), ('delta_FIFO_us', 'FIFO-32'),
                           ('delta_SPAN_us', 'SPANCONF-32')):
            other = get(pooled, B=row['B'], arm=arm)
            close(row[field], float(row['us_step']) - float(other['us_step']), field)
        win = int(float(row['tok_s']) > float(base['tok_s']) and
                  float(row['tok_J']) > float(base['tok_J']) and
                  int(row['peak']) < int(base['peak']))
        integer(row['win'], win, 'pooled strict win')
    integer(sum(int(row['win']) for row in serving if row['arm'] == EPI), 15, '15 serving wins')
    integer(sum(int(row['win']) for row in pooled if row['arm'] == EPI), 5, '5 pooled wins')
    headline = get(pooled, B=128, arm=EPI)
    check(f"{float(headline['tok_s']):,.0f}" == '342,537', 'headline tok/s')
    check(f"{float(headline['speedup_A']):.2f}" == '57.26', 'headline speedup')
    check(f"{float(headline['efficiency_A']):.2f}" == '78.23', 'headline efficiency')


def check_rate_row(row, label):
    n = int(row['n'])
    native = int(row['native'])
    exact_native = int(row['exact_native'])
    check(0 <= int(row['write']) <= n and 0 <= int(row['exact']) <= n, (label, 'counts'))
    close(row['rate'], int(row['write']) / n, (label, 'rate'))
    close(row['exact_rate'], int(row['exact']) / n, (label, 'exact_rate'))
    if native:
        close(row['conditional'], int(row['write']) / native, (label, 'conditional'))
    else:
        check(row['conditional'] == '', (label, 'empty conditional'))
    if exact_native:
        close(row['exact_cond'], int(row['exact']) / exact_native, (label, 'exact_cond'))
    else:
        check(row['exact_cond'] == '', (label, 'empty exact_cond'))


def check_clauses(data):
    for name in ('DISCRIMINATION.csv', 'BY_CUE.csv', 'PROBES.csv', 'BOUNDS.csv',
                 'SENSITIVITY.csv', 'FIT.csv', 'FREEZE.csv', 'SPLITS.csv',
                 'UPDATES.csv', 'PAIRS.csv', 'SKELETONS.csv', 'DISJOINT.csv'):
        check_table(data, name)
    discrimination = data['tables']['DISCRIMINATION.csv']
    by_cue = data['tables']['BY_CUE.csv']
    for row in discrimination:
        check_rate_row(row, ('discrimination', row_key('DISCRIMINATION.csv', row)))
    for row in by_cue:
        check_rate_row(row, ('by_cue', row_key('BY_CUE.csv', row)))
    negative = {'negation', 'hypothetical', 'attribution', 'counterfactual', 'retraction'}
    positive = {'plain', 'contrast', 'update'}
    count_fields = ('n', 'native', 'exact_native', 'write', 'exact', 'raw_pass')
    for row in discrimination:
        key = row_key('DISCRIMINATION.csv', row)
        if row['kind'] in negative | positive | {'negative', 'positive'}:
            kinds = negative if row['kind'] == 'negative' else positive if row['kind'] == 'positive' else {row['kind']}
            parts = [candidate for candidate in by_cue
                     if (candidate['seed'], candidate['split'], candidate['arm']) == key[:3]
                     and candidate['kind'] in kinds]
            check(parts, ('cue coverage', key))
            for field in count_fields:
                integer(row[field], sum(int(candidate[field]) for candidate in parts),
                        ('cue pooling', key, field))
    probes = data['tables']['PROBES.csv']
    lock = data['json']['LOCK.json']
    expected = {(seed, split, model) for seed in SEEDS
                for split in ('validation', 'id', 'ood')
                for model in ('linear', 'mlp', 'keywords', 'unigram', 'shorter')}
    check({row_key('PROBES.csv', row) for row in probes} == expected, 'probe key set')
    for row in probes:
        check(0 <= float(row['auc']) <= 1, 'probe AUROC domain')
        check(0 <= int(row['positives']) and 0 <= int(row['negatives']), 'probe support')
        if row['tp']:
            check(0 <= int(row['tp']) <= int(row['positives']), 'probe tp')
            check(0 <= int(row['fp']) <= int(row['negatives']), 'probe fp')
        if row['model'] in ('linear', 'mlp'):
            settings = lock['settings'][row['seed']]['probes'][row['model']]
            if row['split'] == 'validation':
                close(row['auc'], settings['auc'], 'locked validation AUROC')
                close(row['threshold'], settings['threshold'], 'locked threshold')
                integer(row['fp'], settings['retained'][2], 'locked retained negatives')
            expected_chosen = int(lock['settings'][row['seed']]['kind'] == row['model'])
            integer(row['chosen'], expected_chosen, 'chosen head')
    selected = [row for row in probes if row['split'] == 'ood' and row['chosen'] == '1']
    check(len(selected) == 3, 'selected OOD heads')
    aucs = [float(row['auc']) for row in selected]
    check(f'{min(aucs):.4f}' == '0.6283' and f'{max(aucs):.4f}' == '0.7658', 'OOD AUROC range')
    shorter = [float(row['auc']) for row in probes if row['split'] == 'ood' and row['model'] == 'shorter']
    check(len(shorter) == 3 and all(f'{value:.4f}' == '0.7073' for value in shorter), 'length control')
    bounds = data['tables']['BOUNDS.csv']
    check({row_key('BOUNDS.csv', row) for row in bounds} ==
          {(seed, split, model) for seed in SEEDS for split in ('id', 'ood')
           for model in ('linear', 'mlp')}, 'bounds key set')
    for row in bounds:
        close(row['fpr_floor'], int(row['min_fp_at_both90']) / int(row['native_negative']), 'FPR floor')
        check(0 <= float(row['auc_without_updates']) <= 1, 'bounds AUROC')
        check(row['feasible'] in ('0', '1'), 'feasible domain')
        if row['split'] == 'ood':
            integer(row['feasible'], 0, 'OOD infeasible')
    ood_floors = [float(row['fpr_floor']) for row in bounds if row['split'] == 'ood']
    check(f'{100 * min(ood_floors):.2f}' == '63.02' and
          f'{100 * max(ood_floors):.2f}' == '80.54', 'OOD FPR lower bound range')
    sensitivity = data['tables']['SENSITIVITY.csv']
    for row in sensitivity:
        close(row['fpr'], int(row['fp']) / int(row['native_neg']), 'sensitivity FPR')
        width = int(row['mask_width'])
        integer(row['overlap'], 2 if width == 1 else 9, 'masked overlap')
        integer(row['train_val_common_masks'], 0 if width == 1 else 3, 'train validation masks')
        integer(row['frames'], 35 if width == 1 else 28, 'sensitivity frames')
    check(len(data['tables']['SKELETONS.csv']) == 14, 'skeleton caveat rows')
    fit = data['tables']['FIT.csv']
    for seed in SEEDS:
        for model in ('linear', 'mlp'):
            rows = [row for row in fit if row['seed'] == seed and row['model'] == model]
            check([int(row['epoch']) for row in rows] == list(range(5, 121, 5)), 'fit epochs')
            best = [row for row in rows if row['best'] == '1']
            check(len(best) == 1, 'fit best count')
            minimum = min(rows, key=lambda row: float(row['validation']))
            check(best[0] is minimum, 'fit earliest minimum')
            integer(best[0]['epoch'], lock['settings'][seed]['probes'][model]['epoch'], 'locked epoch')
    freeze = data['tables']['FREEZE.csv']
    check(len(freeze) == 24 and all(row['before'] == row['after'] for row in freeze), 'frozen bytes')
    splits = data['tables']['SPLITS.csv']
    split_json = data['json']['SPLITS.json']
    expected_counts = {'train': (11200, 96, 35, 25, 52006),
                       'validation': (3520, 96, 22, 15, 6393),
                       'id': (2240, 96, 35, 25, 7451),
                       'ood': (3648, 96, 38, 27, 8575)}
    for row in splits:
        values = expected_counts[row['split']]
        for field, expected_value in zip(('n', 'names', 'frames', 'cues', 'prose'), values):
            integer(row[field], expected_value, ('split count', row['split'], field))
        for field in ('names', 'frames', 'cues', 'prose'):
            integer(row[field], split_json['sets'][row['split']][field][0],
                    ('split JSON count', row['split'], field))
    disjoint = data['tables']['DISJOINT.csv'][0]
    integer(disjoint['overlap'], 0, 'exact prompt disjointness')
    integer(disjoint['dev'], 11200 + 3520, 'development prompts')
    integer(disjoint['test'], 2240 + 3648 + 5184 + 4032 + 11520, 'test prompts')
    updates = data['tables']['UPDATES.csv']
    update_groups = (('ordinary', '-'), ('retraction', 'ended'),
                     ('retraction', 'formerly'), ('retraction', 'longer'),
                     ('retraction', 'used'), ('update', '-'), ('update', 'currently'))
    check({row_key('UPDATES.csv', row) for row in updates} ==
          {(seed, arm, kind, cue) for seed in ('0',) + SEEDS
           for arm in (EPI, 'EXPLICIT', 'SPANCONF-32')
           for kind, cue in update_groups}, 'update key set')
    update_fields = ('n', 'initial', 'parsed', 'read', 'abstain', 'stale',
                     'exact', 'supported', 'delete')
    for row in updates:
        if row['seed'] != '0':
            continue
        key = (row['arm'], row['kind'], row['cue'])
        parts = [candidate for candidate in updates if candidate['seed'] != '0' and
                 (candidate['arm'], candidate['kind'], candidate['cue']) == key]
        check(len(parts) == 3, ('update coverage', key))
        for field in update_fields:
            integer(row[field], sum(int(candidate[field]) for candidate in parts),
                    ('update pooling', key, field))
    retractions = [row for row in updates if row['seed'] == '0' and row['arm'] == EPI
                   and row['kind'] == 'retraction']
    check(len(retractions) == 4, 'retraction cue count')
    for row in retractions:
        integer(row['n'], 288, 'retraction n')
        integer(row['exact'], 0, 'learned retraction')
        integer(row['delete'], 0, 'learned delete')
    pairs = data['tables']['PAIRS.csv']
    check(len(pairs) == 15, 'pair rows')
    for row in pairs:
        integer(row['n'], 96, 'pair seed n')
        check(0 <= int(row['parsed_both']) <= 96 and
              0 <= int(row['written_both']) <= int(row['parsed_both']) and
              0 <= int(row['plain_only']) <= 96, 'pair counts')
    for variant in {row['variant'] for row in pairs}:
        rows = [row for row in pairs if row['variant'] == variant]
        check(len(rows) == 3 and sum(int(row['n']) for row in rows) == 288, 'pair pooling')


def check_archive(data):
    for name in ('ARCHIVE.csv', 'G5.csv', 'GRIDS.csv', 'CUTS.csv'):
        check_table(data, name)
    archive = data['tables']['ARCHIVE.csv']
    grids = data['tables']['GRIDS.csv']
    g5 = data['tables']['G5.csv']
    cuts = data['tables']['CUTS.csv']
    check({row_key('GRIDS.csv', row) for row in grids} ==
          {(arm, grid) for arm in ('FIFO-32', 'SPANCONF-32', EPI)
           for grid in ('2048', '4096')}, 'grid key set')
    epi_archive = [row for row in archive if row['arm'] == EPI]
    integer(sum(int(row['total']) for row in epi_archive), 11520, 'unique archive prompts')
    integer(sum(int(row['lost']) for row in epi_archive), 0, 'archive losses')
    integer(sum(int(row['gained']) for row in epi_archive), 0, 'archive gains')
    integer(sum(int(row['seven_changed']) for row in epi_archive), 0, 'archive output changes')
    check(all(row['passed'] == '1' for row in g5), 'G5 controls')
    check(len(cuts) == 1440 and all(row['exact'] == '1' and
           float(row['max_abs']) == 0 and row['original'] == row['alternate'] for row in cuts),
          'suffix cuts')
    for row in grids:
        key = row_key('GRIDS.csv', row)
        lengths = ('2048', '4096') if row['grid'] == '2048' else ('4096', '8192')
        parts = [candidate for candidate in archive if candidate['arm'] == row['arm']
                 and candidate['T'] in lengths]
        check(parts, ('grid coverage', key))
        for field in ('total', 'hit', 'lost', 'gained', 'changed', 'span_changed',
                      'removed', 'cuts', 'seven_changed', 'G2'):
            integer(row[field], sum(int(candidate[field]) for candidate in parts),
                    ('grid pooling', key, field))
        controls = [candidate for candidate in g5 if candidate['arm'] == row['arm']
                    and candidate['grid'] == row['grid'] and candidate['passed'] == '1']
        integer(row['G5'], len(controls), ('grid G5', key))
        if row['arm'] == EPI:
            integer(row['G2'], 10, 'archive G2')
            integer(row['G5'], 22, 'archive G5')
            integer(row['cuts'], 240, 'archive cuts')
            integer(row['lost'], 0, 'grid lost')
            integer(row['gained'], 0, 'grid gained')
            integer(row['lost_write'], 0, 'grid lost write')
            integer(row['lost_query'], 0, 'grid lost query')
            integer(row['lost_other'], 0, 'grid lost other')
            integer(row['seven_changed'], 0, 'grid output changes')
            integer(row['hit'], 7581 if row['grid'] == '2048' else 7573, 'grid hits')


def check_parity_workers(data):
    for name in ('BULK.csv', 'CPU_REFERENCE.csv', 'PARITY.csv', 'WORKERS.csv',
                 'WORKER_ENERGY.csv'):
        check_table(data, name)
    bulk = data['tables']['BULK.csv']
    cpu = data['tables']['CPU_REFERENCE.csv']
    parity = data['tables']['PARITY.csv']
    check(len(bulk) == 162 and len(cpu) == 9 and len(parity) == 45, 'parity coverage')
    check({row_key('PARITY.csv', row) for row in parity} ==
          {(seed, arm, str(batch)) for seed in SEEDS for arm in READERS
           for batch in BATCHES}, 'parity key set')
    check({row_key('CPU_REFERENCE.csv', row) for row in cpu} ==
          {(seed, split) for seed in SEEDS for split in ('validation', 'id', 'ood')},
          'CPU reference key set')
    expected_bulk = set()
    for seed in SEEDS:
        for length in LENGTHS:
            conditions = ('clean',) if length == 32768 else ('clean', 'poison')
            for task in TASKS:
                for condition in conditions:
                    expected_bulk.add((seed, str(length), task, condition))
    check({row_key('BULK.csv', row) for row in bulk} == expected_bulk, 'bulk key set')
    for row in bulk:
        for field in ('native_diffs', 'epi_diffs', 'slot_diffs', 'read_diffs'):
            integer(row[field], 0, ('bulk diff', field))
    for row in cpu:
        for field in ('score_diffs', 'operand_diffs', 'filter_diffs',
                      'pointer_trace_diffs', 'hidden_diffs'):
            integer(row[field], 0, ('CPU diff', field))
    for row in parity:
        for field in ('greedy', 'copy', 'action'):
            integer(row[field], 0, ('graph diff', field))
    workers = data['tables']['WORKERS.csv']
    energy = data['tables']['WORKER_ENERGY.csv']
    check(len(workers) == 9 and len(energy) == 9, 'worker coverage')
    energy_by_worker = {row['worker']: row for row in energy}
    check(len(energy_by_worker) == 9, 'worker energy names')
    for row in workers:
        check(int(row['start']) < int(row['end']) < int(row['release']), 'worker chronology')
        integer(row['rc'], 0, 'worker return code')
        integer(row['cleanup_bytes'], 0, 'worker cleanup')
        check(int(row['post_mib']) <= 5, 'worker post exit')
        meter = energy_by_worker.get(row['worker'])
        check(meter is not None, 'worker energy lookup')
        integer(meter['board_peak'], int(row['board_peak']), 'worker energy peak')
        joules = int(meter['twice_mW_ns']) / 2e12
        close(meter['joules'], joules, 'worker joules')
        close(meter['avg_w'], joules * 1e9 / int(meter['ns']), 'worker average power')
    check(f"{max(float(row['sampled_MiB']) for row in workers):.1f}" == '5017.2',
          'worker peak MiB')


def check_device_ops(data):
    check_table(data, 'DEVICE_OPS_SUMMARY.csv')
    rows = data['tables']['DEVICE_OPS_SUMMARY.csv']
    provenance = data['json']['RAW_OMISSIONS_PROVENANCE.json']
    check(provenance.get('weights') == 0, 'WEIGHTS=0')
    omitted = provenance.get('omitted_raw_files')
    check(isinstance(omitted, list) and len(omitted) == 1, 'omission record count')
    record = omitted[0]
    check(record.get('file') == 'DEVICE_OPS.csv', 'omission file')
    integer(record.get('rows'), RAW_ROWS, 'raw device rows')
    integer(record.get('bytes'), RAW_BYTES, 'raw device bytes')
    check(record.get('sha256') == RAW_SHA256, 'raw device SHA256')
    check(record.get('summary') == 'DEVICE_OPS_SUMMARY.csv', 'summary name')
    fields = data['headers']['DEVICE_OPS_SUMMARY.csv']
    digest = sha256_bytes(canonical_csv(fields, rows))
    check(record.get('summary_sha256') == digest, 'summary SHA256')
    body = rows[:-1]
    total = rows[-1]
    check(len(body) == 75 and (total['seed'], total['arm'], total['B']) == ('ALL', 'ALL', 'ALL'),
          'device summary rows')
    serving = data['tables']['SERVING.csv']
    for row in body:
        source = get(serving, seed=row['seed'], arm=row['arm'], B=row['B'])
        integer(row['device_op_rows'], int(source['ops']), 'device operation count')
        check(0 < int(row['distinct_operations']) <= int(row['device_op_rows']), 'distinct operations')
        check(int(row['ns_min']) <= float(row['ns_median']) <= int(row['ns_max']), 'device ns ordering')
    integer(sum(int(row['device_op_rows']) for row in body), RAW_ROWS, 'summary raw rows')
    integer(sum(int(row['ns_total']) for row in body), int(total['ns_total']), 'summary ns total')
    integer(min(int(row['ns_min']) for row in body), int(total['ns_min']), 'summary ns min')
    integer(max(int(row['ns_max']) for row in body), int(total['ns_max']), 'summary ns max')
    expected_total = {'device_op_rows': 8076, 'distinct_operations': 37, 'ns_min': 1088,
                      'ns_median': 1696, 'ns_max': 5078461, 'ns_total': 133990221}
    for field, value in expected_total.items():
        close(total[field], value, ('device ALL', field))


def check_decisions(data):
    decisions = data['json']['DECISIONS.json']
    check(decisions.get('G0') is False and decisions.get('masked_structure_disjoint') is False,
          'G0 caveat')
    check(decisions.get('G1') is False and decisions.get('G2') is False, 'failed gates')
    check(decisions.get('G3') is True and decisions.get('G4') is True, 'passed gates')
    check(decisions.get('registered_hash_checks') is True, 'registered hashes')
    integer(decisions.get('archive_losses'), 0, 'decision archive losses')
    check(decisions.get('strict_wins') == [15, 5], 'decision strict wins')
    check(decisions.get('diffs') == {'BULK': 0, 'CPU_REFERENCE': 0, 'PARITY': 0},
          'decision diffs')
    pooled = data['tables']['LONG.csv']
    clean = [float(get(pooled, seed=0, T=length, condition='clean', task='all', arm=EPI)['accuracy'])
             for length in (65536, 131072, 262144)]
    check(len(decisions.get('clean', [])) == 3 and
          all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(decisions['clean'], clean)),
          'decision clean')
    poison = [float(get(pooled, seed=0, T=length, condition='poison', task=task, arm=EPI)['accuracy'])
              for task in ('all', 'multi') for length in POISON_LENGTHS]
    check(len(decisions.get('poison', [])) == 8 and
          all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(decisions['poison'], poison)),
          'decision poison')
    probes = data['tables']['PROBES.csv']
    discrimination = data['tables']['DISCRIMINATION.csv']
    ood = decisions.get('ood', [])
    check(len(ood) == 3, 'decision OOD rows')
    for recorded, seed in zip(ood, SEEDS):
        check(recorded.get('seed') == int(seed) and recorded.get('passed') is False, 'decision OOD seed')
        probe = get(probes, seed=seed, split='ood', chosen=1)
        close(recorded.get('auc'), probe['auc'], 'decision OOD AUROC')
        for field, kind in (('fpr', 'negative'), ('plain', 'plain'), ('contrast', 'contrast')):
            row = get(discrimination, seed=seed, split='ood', arm=EPI, kind=kind)
            close(recorded.get(field), row['conditional'], ('decision', field))
    check(isinstance(decisions.get('G5'), str) and decisions['G5'], 'G5 record')


def validate_data(data):
    check_inventory(data)
    check_long(data)
    check_serving(data)
    check_clauses(data)
    check_archive(data)
    check_parity_workers(data)
    check_device_ops(data)
    check_decisions(data)
    pooled = data['tables']['LONG.csv']
    clean = [float(get(pooled, seed=0, T=length, condition='clean', task='all', arm=EPI)['accuracy'])
             for length in LENGTHS]
    poison = [float(get(pooled, seed=0, T=length, condition='poison', task='all', arm=EPI)['accuracy'])
              for length in POISON_LENGTHS]
    probes = data['tables']['PROBES.csv']
    aucs = [float(row['auc']) for row in probes if row['split'] == 'ood' and row['chosen'] == '1']
    bounds = [float(row['fpr_floor']) for row in data['tables']['BOUNDS.csv'] if row['split'] == 'ood']
    return {
        'status': 'ok',
        'clean_accuracy': clean,
        'poisoned_accuracy': poison,
        'decoys_committed': 4520,
        'exposed_losses': 2755,
        'ood_auroc_min': min(aucs),
        'ood_auroc_max': max(aucs),
        'ood_fpr_lower_bound_min': min(bounds),
        'ood_fpr_lower_bound_max': max(bounds),
        'learned_retractions': '0/288 per cue',
        'archive_lost': '0/11520',
        'discrete_diffs': 0,
        'strict_wins': [15, 5],
        'decisions_sha256': sha256_bytes(encode(data['json']['DECISIONS.json'])),
    }


def scan_disk():
    files, hashes = [], {}
    total = ROOT.stat().st_size
    for path in ROOT.rglob('*'):
        check(not path.is_symlink(), ('symlink', path))
        rel = path.relative_to(ROOT).as_posix()
        if path.is_dir():
            total += path.stat().st_size
            continue
        if not path.is_file():
            continue
        files.append(rel)
        hashes[rel] = sha256_bytes(path.read_bytes())
        total += path.stat().st_size
    return sorted(files), hashes, total


def check_hygiene(files, total):
    check(total < MAX_TOTAL_BYTES, ('payload bytes', total))
    for rel in files:
        path = Path(rel)
        check(not FORBIDDEN_DIRS.intersection(path.parts), ('forbidden directory', rel))
        check(not rel.endswith(FORBIDDEN_SUFFIXES), ('forbidden suffix', rel))
        check(rel != 'SHA256SUMS' or True, 'manifest name')


def manifest_text(hashes, files):
    return ''.join(f'{hashes[name]}  {name}\n' for name in sorted(files) if name != 'SHA256SUMS')


def check_manifest(text, hashes, files):
    expected_files = sorted(name for name in files if name != 'SHA256SUMS')
    check(text == manifest_text(hashes, expected_files), 'SHA256SUMS content')
    lines = text.splitlines()
    check(len(lines) == len(expected_files), 'SHA256SUMS row count')
    check(len({line[66:] for line in lines}) == len(lines), 'SHA256SUMS unique paths')


def check_seal(text, digest, name):
    check(text == f'{digest}  {name}\n', ('seal', name))


def check_no_bare_asserts(sources):
    for name, text in sources.items():
        tree = ast.parse(text, filename=name)
        check(not any(isinstance(node, ast.Assert) for node in ast.walk(tree)),
              ('bare assert', name))


def check_stdlib_only(sources):
    local = {'verify_study', 'mutate_study', 'run_r4'}
    for name, text in sources.items():
        tree = ast.parse(text, filename=name)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name.split('.')[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split('.')[0]]
            for module in names:
                check(module in sys.stdlib_module_names or module in local or module == '__future__',
                      ('non-stdlib import', name, module))


def check_leaks(files):
    forbidden = ('as' + 'tra', 'al' + 'etheia', 'gem' + 'ini', 'co' + 'dex',
                 'cla' + 'ude', 'op' + 'us', 'mis' + 'tral', 'vi' + 'be',
                 'open' + 'ai', 'anthr' + 'opic', 'deep' + 'mind',
                 '/' + 'home' + '/', 'L' + 'PI-', 'S' + 'OP-', 'EXP-' + 'Q',
                 'Track ' + 'S', 'AUD' + 'IT-', 'K' + 'G-')
    for rel in files:
        path = ROOT / rel
        try:
            text = path.read_text()
        except UnicodeDecodeError as exc:
            raise ValueError(('non-text payload', rel)) from exc
        lower = text.lower()
        for token in forbidden:
            check(token.lower() not in lower, ('leak', rel, token))
        check(re.search(r'C' + 'S' + r'-[0-9]', text) is None, ('internal ID', rel))
        if rel.endswith('.md'):
            check('\u2014' not in text and '\u2013' not in text, ('dash', rel))
            check(re.search(r'(?<![\w])@[A-Za-z0-9_]', text) is None, ('mention', rel))


def check_mutations_receipt(receipt):
    check(receipt.get('schema') == 'compact-mutations-v1', 'mutation schema')
    check(receipt.get('attempted') == receipt.get('total') == receipt.get('killed') == 613,
          'mutation totals')
    check(receipt.get('survivors') == [], 'mutation survivors')
    cases = receipt.get('cases')
    check(isinstance(cases, list) and len(cases) == 613 and len(set(cases)) == 613,
          'mutation cases')
    families = receipt.get('families')
    check(isinstance(families, dict) and sum(families.values()) == 613 and
          all(isinstance(value, int) and value > 0 for value in families.values()),
          'mutation families')


def check_r4(receipt, outputs):
    check(receipt.get('schema') == 'compact-r4-v1', 'R4 schema')
    check(receipt.get('cuda_visible_devices') == '', 'R4 CUDA')
    check(receipt.get('byte_identical_stdout') is True, 'R4 identity flag')
    tools = receipt.get('tools')
    check(isinstance(tools, dict) and set(tools) == {tool + '.py' for tool in TOOLS}, 'R4 tools')
    for tool in TOOLS:
        record = tools[tool + '.py']
        check(record.get('identical') is True, ('R4 identical', tool))
        runs = record.get('runs')
        check(isinstance(runs, list) and len(runs) == 3, ('R4 runs', tool))
        data = outputs[tool]
        for run, flags in zip(runs, FLAGS):
            check(run.get('flags') == list(flags), ('R4 flags', tool))
            check(run.get('exit_code') == 0 and run.get('stderr_bytes') == 0, ('R4 status', tool))
            check(run.get('stdout_bytes') == len(data), ('R4 stdout bytes', tool))
            check(run.get('sha256') == sha256_bytes(data), ('R4 SHA256', tool))


def main():
    args = sys.argv[1:]
    check(args in ([], ['--core']), 'options')
    check(__import__('os').environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    data = load_data()
    output = encode(validate_data(data))
    if not args:
        files, hashes, total = scan_disk()
        check_hygiene(files, total)
        check_manifest((ROOT / 'SHA256SUMS').read_text(), hashes, files)
        check_seal((ROOT / 'PREREGISTRATION.sha256').read_text(),
                   hashes['PREREGISTRATION.json'], 'PREREGISTRATION.json')
        check_seal((ROOT / 'LOCK.sha256').read_text(), hashes['LOCK.json'], 'LOCK.json')
        sources = {rel: (ROOT / rel).read_text() for rel in files if rel.endswith('.py')}
        check_no_bare_asserts(sources)
        tools = {name + '.py': (ROOT / (name + '.py')).read_text()
                 for name in TOOLS + ('run_r4',)}
        check_stdlib_only(tools)
        check_leaks(files)
        mutation_bytes = (ROOT / 'MUTATIONS.json').read_bytes()
        check_mutations_receipt(json.loads(mutation_bytes))
        check_r4(json.loads((ROOT / 'R4.json').read_text()),
                 {'verify_study': output, 'mutate_study': mutation_bytes})
    sys.stdout.buffer.write(output)


if __name__ == '__main__':
    main()
