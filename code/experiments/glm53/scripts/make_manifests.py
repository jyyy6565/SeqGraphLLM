from __future__ import annotations
import json, os, random, sys, time, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_common import GLM_DIR, CODE_DIR, count_tokens, now_iso
import vd_prompts as vp

SEED = 20260903
BUDGET_32K = 29433
MAN = os.path.join(GLM_DIR, 'manifests')
CONDS = ['code', 'cfg', 'dfg', 'ast']

def _tok(tid):
    out = {}
    for part in ('before', 'after'):
        for c in CONDS:
            try:
                out[f'{part}_{c}'] = vp.raw_graph_tokens(tid, part, c) if c != 'code' else \
                    vp.build_messages(tid, part, 'code', 32768)[1]['prompt_tokens_est']
            except FileNotFoundError:
                out[f'{part}_{c}'] = None
    try:
        cwe = vp.get_answer(tid, 'before')['CWE_ID']
    except Exception:
        cwe = None
    return tid, out, cwe

def length_bucket(n):
    if n is None: return 'NA'
    if n <= 32_768: return 'L1<=32K'
    if n <= 131_072: return 'L2<=128K'
    if n <= 262_144: return 'L3<=256K'
    return 'L4>256K'

def main():
    os.makedirs(MAN, exist_ok=True)
    ids = [int(l) for l in open(os.path.join(CODE_DIR, 'ids_subset.txt')) if l.strip()]
    assert len(ids) == 6342, len(ids)
    with mp.Pool(min(64, os.cpu_count() or 8)) as p:
        rows = p.map(_tok, ids, chunksize=16)
    info = {tid: {'tokens': t, 'cwe': cwe} for tid, t, cwe in rows}
    rng = random.Random(SEED)
    order = ids[:]
    rng.shuffle(order)
    records = []
    for tid in order:
        t = info[tid]['tokens']
        dfg_max = max([x for x in (t['before_dfg'], t['after_dfg']) if x is not None] or [None]) \
            if any(x is not None for x in (t['before_dfg'], t['after_dfg'])) else None
        records.append({'id': tid, 'cwe': info[tid]['cwe'], 'tokens_cl100k': t,
                        'dfg_max_tokens': dfg_max, 'dfg_bucket': length_bucket(dfg_max),
                        'dfg_over_32k_budget': (dfg_max is not None and dfg_max > BUDGET_32K)})
    main_manifest = {'name': 'bigvul_main_order', 'seed': SEED, 'created': now_iso(), 'n_ids': len(order),
                     'protocol': {'window': 32768, 'input_budget': BUDGET_32K, 'conditions': CONDS,
                                  'unit': 'ID (before+after x 4 conditions enqueued together)',
                                  'note': 'run in this order; completed prefix = random paired subsample'},
                     'records': records}
    json.dump(main_manifest, open(os.path.join(MAN, f'bigvul_main_order_seed{SEED}.json'), 'w'), indent=1)
    open(os.path.join(MAN, f'bigvul_main_order_seed{SEED}.txt'), 'w').write('\n'.join(str(r['id']) for r in records) + '\n')

    rng2 = random.Random(SEED + 1)
    long_ids = [r['id'] for r in records if r['dfg_over_32k_budget']]
    short_ids = [r['id'] for r in records if not r['dfg_over_32k_budget'] and r['dfg_max_tokens'] is not None]
    abl = rng2.sample(long_ids, 222) + rng2.sample(short_ids, 222)
    rng2.shuffle(abl)
    abl_records = [next(r for r in records if r['id'] == tid) for tid in abl]
    est_1m = sum(min(v, 899942) for r in abl_records for k, v in r['tokens_cl100k'].items() if v is not None)
    abl_manifest = {'name': 'bigvul_ablation_1m_444', 'seed': SEED + 1, 'created': now_iso(), 'n_ids': len(abl),
                    'strata': {'dfg_over_32k_budget': 222, 'dfg_within_32k_budget': 222},
                    'pool_sizes': {'long': len(long_ids), 'short': len(short_ids)},
                    'protocol': {'window': 1_000_000, 'input_budget': 899942,
                                 'note': 'same IDs also run under 32K in main; paired Δwindow per (id, part, condition)'},
                    'est_input_tokens_1m_cl100k': est_1m, 'records': abl_records}
    json.dump(abl_manifest, open(os.path.join(MAN, 'bigvul_ablation_1m_444.json'), 'w'), indent=1)
    open(os.path.join(MAN, 'bigvul_ablation_1m_444.txt'), 'w').write('\n'.join(str(i) for i in abl) + '\n')

    sel = json.load(open(os.path.join(CODE_DIR, 'dataset', 'manytypes4py', 'selected_files_new.json')))['selected_files']
    files = [(f['repo_name'], f['file_path']) for f in sel if f.get('repo_name') and f.get('file_path')]
    rng3 = random.Random(SEED + 2)
    rng3.shuffle(files)
    json.dump({'name': 'mt4py_order', 'seed': SEED + 2, 'created': now_iso(), 'n_files': len(files),
               'dataset': 'ManyTypes4Py (selected_files_new.json)', 'graph_format': 'GraphText-v2',
               'conditions': ['code', 'cfg', 'ddg', 'ast'], 'records': [{'repo': r, 'file': f} for r, f in files]},
              open(os.path.join(MAN, f'mt4py_order_seed{SEED+2}.json'), 'w'), indent=1)

    tot = {c: sum(min(r['tokens_cl100k'][f'{p}_{c}'] or 0, BUDGET_32K) for r in records for p in ('before', 'after')) for c in CONDS}
    summary = {'n_ids': len(records), 'n_long_dfg_ids': len(long_ids), 'n_short_dfg_ids': len(short_ids),
               'buckets': {b: sum(1 for r in records if r['dfg_bucket'] == b) for b in ['L1<=32K', 'L2<=128K', 'L3<=256K', 'L4>256K', 'NA']},
               'est_32k_input_tokens_cl100k_by_cond': tot, 'est_32k_input_total': sum(tot.values()),
               'ablation_est_1m_input_tokens_cl100k': est_1m, 'n_ti_files': len(files)}
    json.dump(summary, open(os.path.join(MAN, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))

if __name__ == '__main__':
    main()
