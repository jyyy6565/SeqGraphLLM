from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import random
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(SCRIPT_DIR)
VD_DIR = os.path.join(CODE_DIR, 'vulnerability_detection')
sys.path.insert(0, VD_DIR)

import yaml
import tiktoken
from vulnerability_detection import (
    ALL_GRAPH_FORMATS, parse_graph_format, get_text, get_code, build_query, input_budget,
)
from utils.build_prompt import BuildPrompt

_ENC = tiktoken.get_encoding('cl100k_base')
MAX_OUTPUT_TOKENS = 64
SAFETY_RATIO = 0.9
SECTION = {'cfg': 'CFG', 'dfg': 'DFG', 'ddg': 'DDG', 'ast': 'AST'}
HEADER = ('Given the following code, analyze it for vulnerabilities. If a vulnerability exists, output EXACTLY '
          'in the format {"is_vul": "true", "CWE_id": "CWE-xxx"}. If no vulnerability is found, output EXACTLY '
          '{"is_vul": "false", "CWE_id": null}. STRICT REQUIREMENTS: 1) Only output valid JSON 2) No code blocks '
          '3) No explanations 4) No additional text 5) No markdown formatting.\n')

def build_query_plain(datasets_path, sid, part, graph_format):
    q = HEADER + 'Code:\n' + get_code(datasets_path, sid, part) + '\n'
    graphs, gtype = parse_graph_format(graph_format)
    for g in graphs:
        q += f'{SECTION[g]}:\n' + get_text(datasets_path, sid, part, g, gtype) + '\n'
    return q

def _count(text):
    return len(_ENC.encode(text, disallowed_special=()))

def work(args):
    datasets_path, sid, configs, prefix_tokens = args
    out = {}
    for part in ('before', 'after'):
        for gf in configs:
            try:
                q = build_query_plain(datasets_path, sid, part, gf)
            except FileNotFoundError:
                out[(part, gf)] = None
                continue
            out[(part, gf)] = prefix_tokens + _count(q)
    return sid, out

def kept_work(args):
    datasets_path, sid, configs, prefix_tokens, uniq_windows = args
    out = {}
    for part in ('before', 'after'):
        try:
            code_part = HEADER + 'Code:\n' + get_code(datasets_path, sid, part) + '\n'
        except FileNotFoundError:
            continue
        code_tokens = _count(code_part)
        for w in uniq_windows:
            gb = max(1, input_budget(w) - prefix_tokens - code_tokens)
            for gf in configs:
                if gf == 'code':
                    continue
                try:
                    _, info = build_query(datasets_path, sid, part, gf, graph_budget=gb)
                except FileNotFoundError:
                    continue
                out.setdefault((gf, w), []).append(info['graph_kept_fraction'])
    return sid, {k: v for k, v in out.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['bigvul', 'primevul'], default='bigvul')
    ap.add_argument('--sample', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--configs', nargs='*', default=None)
    ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--out', default=None)
    ap.add_argument('--kept-sample', type=int, default=0,
                    help='另抽 N 个 id 实际跑 budget-fit（build_query），输出每配置×窗口的 kept_fraction 分布（较慢：约 0.1s/prompt）')
    args = ap.parse_args()

    datasets_path = os.path.join(CODE_DIR, 'dataset', args.dataset)
    ids = sorted(d for d in os.listdir(datasets_path) if d.isdigit())
    if args.dataset == 'bigvul':
        excl = set(l.strip() for l in open(os.path.join(CODE_DIR, 'ids.txt')) if l.strip())
        ids = [i for i in ids if i not in excl]
    if args.sample and args.sample < len(ids):
        random.seed(args.seed)
        ids = sorted(random.sample(ids, args.sample))
    configs = args.configs or [c for c in ALL_GRAPH_FORMATS]

    with open(os.path.join(VD_DIR, 'model.yaml')) as f:
        models = yaml.safe_load(f)['models']
    windows = {name: cfg['max_length'] for name, cfg in models.items()}

    prefix_msgs = BuildPrompt(current_file_path=VD_DIR, template_type='expertise', shot_number=0,
                              graph_type='cfg', datasets_name=args.dataset).build_prompt()
    prefix_tokens = sum(_count(m['content']) for m in prefix_msgs)

    print(f'dataset={args.dataset} ids={len(ids)} configs={len(configs)} prefix_tokens={prefix_tokens} '
          f'windows={windows}', file=sys.stderr)
    tokens = collections.defaultdict(list)
    missing = collections.Counter()
    with mp.Pool(args.procs) as pool:
        for n, (sid, out) in enumerate(pool.imap_unordered(work, [(datasets_path, i, configs, prefix_tokens) for i in ids],
                                                            chunksize=4)):
            for (part, gf), t in out.items():
                if t is None:
                    missing[gf] += 1
                else:
                    tokens[gf].append(t)
            if (n + 1) % 500 == 0:
                print(f'  {n + 1}/{len(ids)}', file=sys.stderr)

    result = {'dataset': args.dataset, 'n_ids': len(ids), 'prefix_tokens': prefix_tokens,
              'max_output_tokens': MAX_OUTPUT_TOKENS, 'safety_ratio': SAFETY_RATIO,
              'windows': windows, 'configs': {}}
    header = f'{"config":24s} {"n":>6s} {"p50":>7s} {"p95":>7s} {"max":>7s} ' + ' '.join(f'{m[:14]:>14s}' for m in windows)
    print('\n截断率（prompt tokens > (window-64)*0.9 的比例）\n' + header)
    for gf in configs:
        ts = sorted(tokens[gf])
        if not ts:
            print(f'{gf:24s} {"0":>6s}  (no data; missing={missing[gf]})')
            continue
        p50 = ts[len(ts) // 2]
        p95 = ts[int(len(ts) * 0.95) - 1]
        row = {'n': len(ts), 'missing': missing[gf], 'p50': p50, 'p95': p95, 'max': ts[-1], 'truncation_rate': {}}
        cells = []
        for m, w in windows.items():
            lim = int((w - MAX_OUTPUT_TOKENS) * SAFETY_RATIO)
            rate = sum(1 for t in ts if t > lim) / len(ts)
            row['truncation_rate'][m] = rate
            cells.append(f'{rate * 100:13.2f}%')
        result['configs'][gf] = row
        print(f'{gf:24s} {len(ts):6d} {p50:7d} {p95:7d} {ts[-1]:7d} ' + ' '.join(cells))

    if args.kept_sample:
        random.seed(args.seed + 1)
        kids = sorted(random.sample(ids, min(args.kept_sample, len(ids))))
        uniq_windows = sorted(set(windows.values()))
        print(f'\nbudget-fit kept_fraction 分布（{len(kids)} 个 id × before/after，窗口 {uniq_windows}）'
              '：pruned% = 需要裁剪的比例；其后为被裁样本的 kept 中位数 / 5% 分位')
        kept_stats = {}
        jobs = [(datasets_path, i, configs, prefix_tokens, uniq_windows) for i in kids]
        with mp.Pool(args.procs) as pool:
            for sid, res in pool.imap_unordered(kept_work, jobs, chunksize=1):
                for key, ks in res.items():
                    kept_stats.setdefault(key, []).extend(ks)
        result['kept_sample'] = {'n_ids': len(kids), 'configs': {}}
        for gf in configs:
            cells = []
            row = {}
            for w in uniq_windows:
                ks = kept_stats.get((gf, w), [])
                pruned = [k for k in ks if k < 1.0]
                share = len(pruned) / len(ks) if ks else 0.0
                med = sorted(pruned)[len(pruned) // 2] if pruned else None
                p5 = sorted(pruned)[max(0, int(len(pruned) * 0.05) - 1)] if pruned else None
                row[str(w)] = {'pruned_share': share, 'kept_median': med, 'kept_p5': p5, 'n': len(ks)}
                cells.append(f'{w // 1024}k: {share * 100:5.1f}% ' + (f'med={med:.3f} p5={p5:.3f}' if pruned else '            -   '))
            result['kept_sample']['configs'][gf] = row
            print(f'{gf:24s} ' + ' | '.join(cells))

    out = args.out or os.path.join(SCRIPT_DIR, f'token_precheck_{args.dataset}.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f'\nJSON 已写入 {out}')

if __name__ == '__main__':
    main()
