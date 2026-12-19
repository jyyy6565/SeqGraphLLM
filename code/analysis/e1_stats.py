from __future__ import annotations

import argparse
import csv
import math
import sqlite3
import sys
from collections import defaultdict

try:
    from scipy import stats as sps
except ImportError:
    sps = None
    print('警告: 未安装 scipy，Wilcoxon/McNemar 精确 p 值不可用', file=sys.stderr)

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from e2_vd_metrics import parse_pred
from e3_ti_metrics import grade

def load_vd(db, table=None):
    conn = sqlite3.connect(db)
    if table is None:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'") if not r[0].endswith('_legacy')]
        if len(names) != 1:
            raise SystemExit(f'请用 --table 指定表: {names}')
        table = names[0]
    data = defaultdict(lambda: defaultdict(dict))
    for tc, part, gf, seed, truth, ans in conn.execute(
            f'SELECT testcase_id, part, graph_format, seed, is_vul, llm_answer FROM {table}'):
        pred = parse_pred(ans)
        data[gf][seed][(str(tc), part)] = (pred is not None and pred == int(truth))
    return data

def load_ti(db, graph_type, level='exact', baseline='Code'):
    conn = sqlite3.connect(db)
    idx = {'exact': 0, 'relaxed': 1, 'compat': 2}[level]
    data = defaultdict(lambda: defaultdict(dict))
    for gf, gt, seed, df, fp, cn, fn, vn, orig, pred in conn.execute(
            'SELECT graph_format, graph_type, seed, dataset_file, file_path, class_name,'
            ' function_name, variable_name, original_type, inferred_type FROM type_inference'):
        if graph_type and gt != graph_type and gf != baseline:
            continue
        key = (df, fp, cn, fn, vn)
        data[gf][seed][key] = grade(orig, pred)[idx]
    return data

def accuracy(d):
    return sum(d.values()) / len(d) if d else 0.0

def wilcoxon_paired(xs, ys):
    diffs = [x - y for x, y in zip(xs, ys)]
    if all(abs(d) < 1e-12 for d in diffs):
        return 1.0, 0.0
    if sps is None:
        return float('nan'), float('nan')
    try:
        res = sps.wilcoxon(xs, ys, zero_method='wilcox', method='exact')
        p = float(res.pvalue)
    except Exception:
        p = float('nan')
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    rb = (pos - neg) / max(pos + neg, 1)
    return p, rb

def mcnemar(config_items, base_items):
    keys = config_items.keys() & base_items.keys()
    b = sum(1 for k in keys if config_items[k] and not base_items[k])
    c = sum(1 for k in keys if not config_items[k] and base_items[k])
    if b + c == 0:
        return 1.0, b, c
    if sps is None:
        return float('nan'), b, c
    p = float(sps.binomtest(min(b, c), b + c, 0.5).pvalue)
    return p, b, c

def holm(pvals):
    items = sorted((p, name) for name, p in pvals.items() if not math.isnan(p))
    m = len(items)
    adj = {}
    running = 0.0
    for i, (p, name) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running = max(running, val)
        adj[name] = running
    for name, p in pvals.items():
        adj.setdefault(name, float('nan'))
    return adj

def analyze(data, baseline):
    if baseline not in data:
        raise SystemExit(f'基线 {baseline!r} 不在数据中；可选: {sorted(data)}')
    base = data[baseline]
    seeds = sorted(base.keys())
    rows = []
    wilcoxon_ps = {}
    for gf in sorted(data):
        per_seed_acc = [accuracy(data[gf].get(s, {})) for s in seeds]
        mean = sum(per_seed_acc) / len(per_seed_acc)
        std = (sum((a - mean) ** 2 for a in per_seed_acc) / max(len(per_seed_acc) - 1, 1)) ** 0.5
        row = {'graph_format': gf, 'seeds': len(seeds),
               'mean': mean, 'std': std}
        if gf != baseline:
            base_acc = [accuracy(base.get(s, {})) for s in seeds]
            p_w, rb = wilcoxon_paired(per_seed_acc, base_acc)
            row['wilcoxon_p'] = p_w
            row['rank_biserial'] = rb
            wilcoxon_ps[gf] = p_w
            mc = [mcnemar(data[gf].get(s, {}), base.get(s, {})) for s in seeds]
            ps = sorted(p for p, _, _ in mc)
            row['mcnemar_p_median'] = ps[len(ps) // 2] if ps else float('nan')
            row['mcnemar_all'] = ';'.join(f'{p:.2g}' for p, _, _ in mc)
        rows.append(row)
    adj = holm(wilcoxon_ps)
    for row in rows:
        if row['graph_format'] in adj:
            row['wilcoxon_p_holm'] = adj[row['graph_format']]
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=['vd', 'ti'])
    ap.add_argument('--db', required=True)
    ap.add_argument('--table', default=None)
    ap.add_argument('--graph-type', default=None, help='ti 任务：ast/cfg/ddg/code')
    ap.add_argument('--level', default='exact', choices=['exact', 'relaxed', 'compat'])
    ap.add_argument('--baseline', default=None)
    ap.add_argument('--csv', default=None)
    args = ap.parse_args()

    if args.task == 'vd':
        data = load_vd(args.db, args.table)
        baseline = args.baseline or 'code'
    else:
        baseline = args.baseline or 'Code'
        data = load_ti(args.db, args.graph_type, args.level, baseline)

    rows = analyze(data, baseline)
    cols = ['graph_format', 'seeds', 'mean', 'std', 'wilcoxon_p',
            'wilcoxon_p_holm', 'rank_biserial', 'mcnemar_p_median', 'mcnemar_all']
    print(' | '.join(f'{c:>16s}' for c in cols))
    for r in rows:
        print(' | '.join(
            f"{r.get(c, ''):>16.4f}" if isinstance(r.get(c), float) else f"{str(r.get(c, '')):>16s}"
            for c in cols))
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        print(f'\nCSV 已写入 {args.csv}')

if __name__ == '__main__':
    main()
