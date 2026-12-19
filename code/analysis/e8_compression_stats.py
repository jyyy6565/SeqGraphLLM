import argparse
import collections
import json
import os
import random
import re
import sys

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text):
        return len(_ENC.encode(text, disallowed_special=()))
    TOKENIZER = "cl100k_base"
except Exception:
    def count_tokens(text):
        return len(text) // 4
    TOKENIZER = "char/4 approx"

NODE_RE = re.compile(r'^- Node(\d+):', re.M)
EDGE_RE = re.compile(r'from Node(\d+) .*? to Node(\d+)', re.M)
EMPTY_NODE_RE = re.compile(r"^- Node\d+:.*'<empty>'", re.M)

def graph_stats(text):
    nodes = NODE_RE.findall(text)
    edges = EDGE_RE.findall(text)
    empty_nodes = EMPTY_NODE_RE.findall(text)
    deg = collections.Counter()
    for a, b in edges:
        deg[a] += 1
        deg[b] += 1
    return {
        'nodes': len(nodes),
        'edges': len(edges),
        'empty_nodes': len(empty_nodes),
        'chars': len(text),
        'tokens': count_tokens(text) if text else 0,
        'degrees': list(deg.values()) + [0] * (len(nodes) - len(deg)),
    }

class Agg:
    def __init__(self):
        self.n = 0
        self.files_empty = 0
        self.nodes = self.edges = self.chars = self.tokens = self.empty_nodes = 0
        self.degrees = collections.Counter()

    def add(self, s):
        self.n += 1
        if s['chars'] == 0 or s['nodes'] == 0:
            self.files_empty += 1
        self.nodes += s['nodes']
        self.edges += s['edges']
        self.chars += s['chars']
        self.tokens += s['tokens']
        self.empty_nodes += s['empty_nodes']
        for d in s['degrees']:
            self.degrees[d] += 1

    def row(self, name, base=None):
        if self.n == 0:
            return f"{name:22s} (no data)"
        avg_tok = self.tokens / self.n
        comp = ''
        if base is not None and base.tokens > 0:
            comp = f"{(1 - self.tokens / base.tokens) * 100:+6.1f}%"
        empty_pct = self.files_empty / self.n * 100
        hollow = self.empty_nodes / self.nodes * 100 if self.nodes else 0
        return (f"{name:22s} avg_tokens={avg_tok:9.0f}  compress={comp:>8s}  "
                f"empty_files={empty_pct:5.1f}%  hollow_nodes={hollow:5.1f}%  "
                f"avg_nodes={self.nodes/self.n:7.1f}  avg_edges={self.edges/self.n:7.1f}")

def degree_summary(agg, name):
    total = sum(agg.degrees.values())
    if not total:
        return f"{name}: no nodes"
    cum = 0
    out = []
    for thresh in (1, 2, 3, 5):
        below = sum(c for d, c in agg.degrees.items() if d < thresh)
        out.append(f"deg<{thresh}: {below/total*100:5.1f}%")
    return f"{name:6s} " + "  ".join(out)

REPS_V1 = ['GraphText', 'CDEP', 'DBP-1-GraphText', 'DBP-3-GraphText', 'DBP-5-GraphText']
REPS_V2 = ['GraphText-v2', 'DBC-v2-GraphText', 'DBP-light-v2-GraphText',
           'DBP-medium-v2-GraphText', 'DBP-heavy-v2-GraphText']

def _reps(mode):
    return REPS_V2 if mode == 'v2' else REPS_V1

def _summary(aggs, reps, graphs):
    base_rep = reps[0]
    out = {}
    for g in graphs:
        base = aggs[(base_rep, g)]
        for r in reps:
            a = aggs[(r, g)]
            out[f'{r}/{g}'] = {
                'files': a.n, 'files_empty': a.files_empty,
                'avg_nodes': a.nodes / a.n if a.n else None,
                'avg_edges': a.edges / a.n if a.n else None,
                'avg_tokens': a.tokens / a.n if a.n else None,
                'token_ratio_vs_base': (a.tokens / base.tokens) if base.tokens else None,
                'empty_node_share': (a.empty_nodes / a.nodes) if a.nodes else None,
            }
    return out

def analyze_bigvul(root, sample, seed, mode='v2', exclude=None):
    ids = sorted(d for d in os.listdir(root) if d.isdigit())
    if exclude:
        ids = [i for i in ids if i not in exclude]
    if sample and sample < len(ids):
        random.seed(seed)
        ids = random.sample(ids, sample)
    reps = _reps(mode)
    aggs = {(r, g): Agg() for r in reps for g in ('cfg', 'dfg', 'ast')}
    for i in ids:
        for r in reps:
            for g in ('cfg', 'dfg', 'ast'):
                p = os.path.join(root, i, f'{i}-{r}-out', 'before', g, f'{g}.txt')
                if not os.path.exists(p):
                    continue
                with open(p, encoding='utf-8', errors='replace') as f:
                    aggs[(r, g)].add(graph_stats(f.read()))
    print(f"\n===== Big-Vul（{len(ids)} 样本, before 部分, reps={mode}, tokenizer={TOKENIZER}）=====")
    base_rep = reps[0]
    for g in ('cfg', 'dfg', 'ast'):
        print(f"\n--- {g.upper()} ---")
        base = aggs[(base_rep, g)]
        for r in reps:
            print(aggs[(r, g)].row(r, base=None if r == base_rep else base))
    print(f"\n--- 原图({base_rep})节点度数分布 ---")
    for g in ('cfg', 'dfg', 'ast'):
        print(degree_summary(aggs[(base_rep, g)], g))
    return _summary(aggs, reps, ('cfg', 'dfg', 'ast'))

def analyze_manytypes4py(root, sample, seed, mode='v2'):
    reps = _reps(mode)
    gt_dir = os.path.join(root, reps[0])
    files = sorted(os.listdir(gt_dir))
    if sample and sample < len(files):
        random.seed(seed)
        files = random.sample(files, sample)
    aggs = {(r, g): Agg() for r in reps for g in ('cfg', 'ddg', 'ast')}
    for fn in files:
        per_rep = {}
        for r in reps:
            p = os.path.join(root, r, fn)
            if not os.path.exists(p):
                continue
            try:
                with open(p, encoding='utf-8') as f:
                    per_rep[r] = json.load(f)
            except Exception:
                continue
        for path in per_rep.get(reps[0], {}):
            for r, data in per_rep.items():
                graphs = data.get(path, {})
                for g in ('cfg', 'ddg', 'ast'):
                    if g in graphs:
                        aggs[(r, g)].add(graph_stats(graphs[g] or ''))
    print(f"\n===== ManyTypes4Py（{len(files)} 仓库文件, reps={mode}, tokenizer={TOKENIZER}）=====")
    base_rep = reps[0]
    for g in ('cfg', 'ddg', 'ast'):
        print(f"\n--- {g.upper()} ---")
        base = aggs[(base_rep, g)]
        for r in reps:
            print(aggs[(r, g)].row(r, base=None if r == base_rep else base))
    print(f"\n--- 原图({base_rep})节点度数分布 ---")
    for g in ('cfg', 'ddg', 'ast'):
        print(degree_summary(aggs[(base_rep, g)], g))
    return _summary(aggs, reps, ('cfg', 'ddg', 'ast'))

def main():
    ap = argparse.ArgumentParser()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--bigvul', default=os.path.join(script_dir, '..', 'dataset', 'bigvul'))
    ap.add_argument('--manytypes4py', default=os.path.join(script_dir, '..', 'dataset', 'manytypes4py'))
    ap.add_argument('--sample', type=int, default=0, help='抽样数量；0 表示全量')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--reps', choices=['v1', 'v2'], default='v2')
    ap.add_argument('--all-ids', action='store_true', help='Big-Vul 不排除 ids.txt')
    ap.add_argument('--json', default=None, help='把汇总另存为 JSON')
    args = ap.parse_args()
    exclude = set()
    ids_txt = os.path.join(script_dir, '..', 'ids.txt')
    if not args.all_ids and os.path.exists(ids_txt):
        exclude = set(l.strip() for l in open(ids_txt) if l.strip())
    result = {'tokenizer': TOKENIZER, 'reps': args.reps, 'sample': args.sample}
    if os.path.isdir(args.bigvul):
        result['bigvul'] = analyze_bigvul(args.bigvul, args.sample, args.seed, args.reps, exclude)
    else:
        print(f"跳过 Big-Vul（目录不存在: {args.bigvul}）", file=sys.stderr)
    if os.path.isdir(args.manytypes4py):
        result['manytypes4py'] = analyze_manytypes4py(args.manytypes4py, args.sample, args.seed, args.reps)
    else:
        print(f"跳过 ManyTypes4Py（目录不存在: {args.manytypes4py}）", file=sys.stderr)
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 已写入 {args.json}")

if __name__ == '__main__':
    main()
