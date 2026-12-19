from __future__ import annotations

import argparse
import ast as pyast
import csv
import json
import math
import re
import sqlite3
import sys
from collections import defaultdict

IS_VUL_RE = re.compile(r'"?is_vul"?\s*[:=]\s*"?(true|false|yes|no|1|0)"?', re.IGNORECASE)
TRUE_SET = {'yes', 'true', '1'}
FALSE_SET = {'no', 'false', '0', 'none', 'null'}

def parse_pred(llm_answer):
    if llm_answer is None:
        return None
    if isinstance(llm_answer, (int, float)):
        return None
    text = str(llm_answer).strip()
    if not text or text.startswith('No valid response') or text == '-1':
        return None
    obj = None
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        try:
            obj = pyast.literal_eval(text)
        except Exception:
            m = IS_VUL_RE.search(text)
            if m:
                return 1 if m.group(1).lower() in TRUE_SET else 0
            return None
    if not isinstance(obj, dict) or 'is_vul' not in obj:
        return None
    v = str(obj['is_vul']).strip().lower()
    if v in TRUE_SET:
        return 1
    if v in FALSE_SET:
        return 0
    return None

def mcc(tp, tn, fp, fn):
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return ((tp * tn - fp * fn) / denom) if denom else 0.0

def compute_group_metrics(rows):
    n = len(rows)
    tp = tn = fp = fn = invalid = correct_all = 0
    by_case = defaultdict(dict)
    for tc, part, truth, pred in rows:
        by_case[tc][part] = (truth, pred)
        if pred is None:
            invalid += 1
            continue
        if pred == truth:
            correct_all += 1
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 0:
            tn += 1
        elif truth == 0 and pred == 1:
            fp += 1
        else:
            fn += 1
    valid = n - invalid
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    pair_n = pair_ok = 0
    for tc, parts in by_case.items():
        if 'before' in parts and 'after' in parts:
            pair_n += 1
            ok = all(pred is not None and pred == truth for truth, pred in parts.values())
            pair_ok += ok
    return {
        'n': n, 'invalid_rate': invalid / n if n else 0.0,
        'accuracy_all': correct_all / n if n else 0.0,
        'accuracy_valid': (tp + tn) / valid if valid else 0.0,
        'precision': precision, 'recall': recall, 'f1': f1,
        'mcc': mcc(tp, tn, fp, fn),
        'pair_n': pair_n,
        'pair_accuracy': pair_ok / pair_n if pair_n else 0.0,
    }

def detect_table(conn, table):
    if table:
        return table
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    names = [r[0] for r in rows if not r[0].endswith('_legacy')]
    if len(names) == 1:
        return names[0]
    raise SystemExit(f'库中有多张表，请用 --table 指定: {names}')

def load_rows(conn, table, subset_ids=None, exclude_parts=None):
    cols = {r[1] for r in conn.execute(f'PRAGMA table_info({table})')}
    has_kept = 'graph_kept_fraction' in cols
    has_trunc = 'truncation_rate' in cols
    sel = ('testcase_id, part, graph_format, seed, is_vul, llm_answer'
           + (', graph_kept_fraction' if has_kept else ', 1.0')
           + (', truncation_rate' if has_trunc else ', 0.0'))
    cur = conn.execute(f'SELECT {sel} FROM {table}')
    groups = defaultdict(list)
    kept = {}
    trunc = {}
    for row in cur:
        tc, part, gf, seed, truth, ans = row[:6]
        k = float(row[6]) if row[6] is not None else 1.0
        t = float(row[7]) if row[7] is not None else 0.0
        if subset_ids is not None and str(tc) not in subset_ids:
            continue
        if exclude_parts and (str(tc), part) in exclude_parts:
            continue
        groups[(gf, seed)].append((str(tc), part, int(truth), parse_pred(ans)))
        kept[(str(tc), part, gf, seed)] = k
        trunc[(str(tc), part, gf, seed)] = t
    return groups, kept, trunc

def core_parts(groups, kept):
    bad = set()
    seen = set()
    for (gf, seed), rows in groups.items():
        for tc, part, _, _ in rows:
            seen.add((tc, part))
            if gf != 'code' and kept.get((tc, part, gf, seed), 1.0) < 1.0:
                bad.add((tc, part))
    return seen - bad

def untruncated_parts(groups, trunc):
    bad = set()
    seen = set()
    for (gf, seed), rows in groups.items():
        for tc, part, _, _ in rows:
            seen.add((tc, part))
            if trunc.get((tc, part, gf, seed), 0.0) > 0:
                bad.add((tc, part))
    return seen - bad

def kept_bucket(k):
    if k >= 1.0:
        return 'full'
    if k >= 0.5:
        return 'kept>=0.5'
    if k >= 0.2:
        return 'kept0.2-0.5'
    return 'kept<0.2'

METRIC_COLS = ['n', 'invalid_rate', 'accuracy_all', 'accuracy_valid',
               'precision', 'recall', 'f1', 'mcc', 'pair_n', 'pair_accuracy']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True)
    ap.add_argument('--table', default=None)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--id-file', default=None, help='只统计该清单内的 testcase id')
    ap.add_argument('--exclude-part-file', action='append', default=[],
                    help='剔除清单（每行 "id\\tpart"，如 logs/bigvul/unrecoverable-final.txt）；可多次给，用于敏感性分析')
    ap.add_argument('--core-only', action='store_true',
                    help='只统计核心子集：所有图配置都完整放入窗口（graph_kept_fraction==1）的 (id, part)')
    ap.add_argument('--by-kept', action='store_true',
                    help='额外按 kept_fraction 分桶（full / >=0.5 / 0.2-0.5 / <0.2）输出每配置指标')
    ap.add_argument('--untruncated-only', action='store_true',
                    help='只统计未尾截子集：所有配置 truncation_rate==0 的 (id, part)。'
                         'E4（cfg_nl vs 图）必须给这一版——NL 不走 budget-fit，尾截率 7.05%%，'
                         '而带图配置只有 0.8%%，直接比会系统性压低 NL 一侧（见 untruncated_parts 注释）')
    args = ap.parse_args()

    subset = None
    if args.id_file:
        subset = set(l.strip() for l in open(args.id_file) if l.strip())
    exclude_parts = set()
    for fn in args.exclude_part_file:
        for line in open(fn):
            p = line.strip().split('\t')
            if len(p) == 2:
                exclude_parts.add((p[0], p[1]))

    conn = sqlite3.connect(args.db)
    table = detect_table(conn, args.table)
    groups, kept, trunc = load_rows(conn, table, subset, exclude_parts or None)
    if not groups:
        raise SystemExit('无数据')
    if exclude_parts:
        print(f'已剔除 {len(exclude_parts)} 个 (id, part)')

    if args.untruncated_only:
        keep = untruncated_parts(groups, trunc)
        all_parts = {(tc, part) for rows in groups.values() for tc, part, _, _ in rows}
        print(f'未尾截子集（所有配置 truncation_rate==0）：{len(keep)}/{len(all_parts)} (id,part) '
              f'= {len(keep) / max(1, len(all_parts)):.1%}')
        groups = {k: [r for r in rows if (r[0], r[1]) in keep] for k, rows in groups.items()}

    if args.core_only:
        core = core_parts(groups, kept)
        all_parts = {(tc, part) for rows in groups.values() for tc, part, _, _ in rows}
        print(f'核心子集（所有图配置 kept==1）：{len(core)}/{len(all_parts)} (id,part) = {len(core) / max(1, len(all_parts)):.1%}')
        groups = {k: [r for r in rows if (r[0], r[1]) in core] for k, rows in groups.items()}

    results = []
    for (gf, seed), rows in sorted(groups.items()):
        m = compute_group_metrics(rows)
        results.append({'graph_format': gf, 'seed': seed, **m})
        if args.by_kept:
            buckets = defaultdict(list)
            for r in rows:
                buckets[kept_bucket(kept.get((r[0], r[1], gf, seed), 1.0))].append(r)
            for b, brows in sorted(buckets.items()):
                mb = compute_group_metrics(brows)
                results.append({'graph_format': f'{gf}[{b}]', 'seed': seed, **mb})

    hdr = ['graph_format', 'seed'] + METRIC_COLS
    print(' | '.join(f'{h:>14s}' for h in hdr))
    for r in results:
        print(' | '.join(
            f"{r[h]:>14.4f}" if isinstance(r[h], float) else f"{str(r[h]):>14s}"
            for h in hdr))

    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=hdr)
            w.writeheader()
            w.writerows(results)
        print(f'\nCSV 已写入 {args.csv}')

if __name__ == '__main__':
    main()
