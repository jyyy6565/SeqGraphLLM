from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
import random
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, 'data_processing'))

from cpg_parser import CPGParser
from graph_simplify_v2 import parse_dot
from regenerate_bigvul import atomic_write, nonempty

GRAPHS = ('cfg', 'dfg', 'ast')
PARTS = ('before', 'after')
SWAP_FACTOR = 10
_EDGE_HEAD_RE = re.compile(r'^\s*"[^"]+"\s*->\s*"[^"]+"\s*')

def shuffle_edges(edges, rng):
    pairs = [(s, t) for s, t, _ in edges]
    stmts = [stmt for _, _, stmt in edges]
    m = len(pairs)
    if m < 2:
        return edges
    existing = set(pairs)
    for _ in range(SWAP_FACTOR * m):
        i, j = rng.randrange(m), rng.randrange(m)
        if i == j:
            continue
        a, b = pairs[i]
        c, d = pairs[j]
        if a == d or c == b:
            continue
        if (a, d) in existing or (c, b) in existing:
            continue
        existing.discard((a, b))
        existing.discard((c, d))
        pairs[i], pairs[j] = (a, d), (c, b)
        existing.add((a, d))
        existing.add((c, b))
    return [(s, t, stmt) for (s, t), stmt in zip(pairs, stmts)]

def rewrite_edge_stmt(stmt: str, s: str, t: str) -> str:
    return _EDGE_HEAD_RE.sub(f'"{s}" -> "{t}" ', stmt, count=1)

def shuffled_dot(dot_text: str, seed: str) -> str:
    g = parse_dot(dot_text)
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))
    new_edges = shuffle_edges(g.edges, rng)
    lines = [f'digraph {g.name} {{']
    lines.extend(f'  {stmt};' for stmt in g.nodes.values())
    lines.extend(f'  {rewrite_edge_stmt(stmt, s, t)};' for s, t, stmt in new_edges)
    lines.append('}')
    return '\n'.join(lines) + '\n'

def process(args):
    root, sid, force = args
    sdir = os.path.join(root, sid)
    done = skipped = failed = 0
    for part in PARTS:
        for graph in GRAPHS:
            src = os.path.join(sdir, f'{sid}-GraphDot-v2-out', part, graph, f'{graph}.dot')
            out_dot = os.path.join(sdir, f'{sid}-Shuffled-v2-GraphDot-out', part, graph, f'{graph}.dot')
            out_txt = os.path.join(sdir, f'{sid}-Shuffled-v2-GraphText-out', part, graph, f'{graph}.txt')
            if not nonempty(src):
                failed += 1
                continue
            if not force and nonempty(out_dot) and nonempty(out_txt):
                skipped += 1
                continue
            try:
                dot = shuffled_dot(open(src, encoding='utf-8').read(), f'{sid}/{part}/{graph}')
                p = CPGParser()
                p.parse_dot(dot)
                txt = p.explain_in_natural_language()
                atomic_write(out_dot, dot)
                atomic_write(out_txt, txt)
                done += 1
            except Exception as e:
                print(f'[{sid} {part} {graph}] {type(e).__name__}: {e}', file=sys.stderr)
                failed += 1
    return done, skipped, failed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['bigvul', 'primevul'], default='bigvul')
    ap.add_argument('--ids', nargs='*')
    ap.add_argument('--id-file')
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    root = os.path.join(CODE_DIR, 'dataset', args.dataset)
    if args.ids:
        ids = args.ids
    elif args.id_file:
        ids = [l.strip() for l in open(args.id_file) if l.strip()]
    else:
        ids = sorted(d for d in os.listdir(root) if d.isdigit())
        if args.dataset == 'bigvul':
            excl = set(l.strip() for l in open(os.path.join(CODE_DIR, 'ids.txt')) if l.strip())
            ids = [i for i in ids if i not in excl]
    tot = [0, 0, 0]
    with mp.Pool(args.procs) as pool:
        for n, (d, s, f) in enumerate(pool.imap_unordered(process, [(root, i, args.force) for i in ids], chunksize=8)):
            tot[0] += d
            tot[1] += s
            tot[2] += f
            if (n + 1) % 500 == 0:
                print(f'  {n + 1}/{len(ids)} done={tot[0]} skipped={tot[1]} failed={tot[2]}', file=sys.stderr)
    print(f'ids={len(ids)} graphs done={tot[0]} skipped={tot[1]} failed/missing={tot[2]}')

if __name__ == '__main__':
    main()
