from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, 'data_processing'))

from cpg_parser import CPGParser
from gen_shuffled_graphs import shuffled_dot
from graph_simplify_v2 import parse_dot
from regenerate_bigvul import now_str

SRC_REP = 'GraphDot-v2'
OUT_DOT_REP = 'Shuffled-v2-GraphDot'
OUT_TXT_REP = 'Shuffled-v2-GraphText'
ALL_GRAPHS = ('cfg', 'ddg', 'ast')

def _write_json_atomic(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.tmp-', suffix='.json', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

def repo_complete(root: str, repo_file: str, src: dict, graphs) -> bool:
    for rep in (OUT_DOT_REP, OUT_TXT_REP):
        p = os.path.join(root, rep, repo_file)
        if not os.path.exists(p):
            return False
        try:
            data = json.load(open(p, encoding='utf-8'))
        except Exception:
            return False
        for path, entry in src.items():
            if not isinstance(entry, dict):
                continue
            for g in graphs:
                if isinstance(entry.get(g), str) and not data.get(path, {}).get(g):
                    return False
    return True

def process_repo(args) -> dict:
    root, repo_file, graphs, force = args
    res = {'repo': repo_file, 'entries': 0, 'skipped': False, 'failures': []}
    try:
        src = json.load(open(os.path.join(root, SRC_REP, repo_file), encoding='utf-8'))
    except Exception as e:
        res['failures'].append({'repo': repo_file, 'path': '', 'graph': '',
                                'reason': f'{SRC_REP} unreadable: {e}'})
        return res
    if not force and repo_complete(root, repo_file, src, graphs):
        res['skipped'] = True
        return res

    out_dot: dict = {}
    out_txt: dict = {}
    for path, entry in src.items():
        out_dot[path], out_txt[path] = {}, {}
        if not isinstance(entry, dict):
            res['failures'].append({'repo': repo_file, 'path': path, 'graph': '', 'reason': 'value not dict'})
            continue
        for graph in graphs:
            dot_text = entry.get(graph)
            if not isinstance(dot_text, str) or not dot_text.strip():
                res['failures'].append({'repo': repo_file, 'path': path, 'graph': graph,
                                        'reason': f'graph missing in {SRC_REP}'})
                continue
            try:
                shuf = shuffled_dot(dot_text, f'{repo_file}/{path}/{graph}')
                g = parse_dot(shuf)
                if len(g.nodes) != len(parse_dot(dot_text).nodes):
                    raise ValueError('node count changed by shuffling')
                for s, t, _ in g.edges:
                    if s not in g.nodes or t not in g.nodes:
                        raise ValueError(f'dangling edge {s}->{t}')
                p = CPGParser()
                p.parse_dot(shuf)
                if len(p.nodes) != len(g.nodes):
                    raise ValueError(f'serializer node count {len(p.nodes)} != dot {len(g.nodes)}')
                out_dot[path][graph] = shuf
                out_txt[path][graph] = p.explain_in_natural_language()
                res['entries'] += 1
            except Exception as e:
                res['failures'].append({'repo': repo_file, 'path': path, 'graph': graph,
                                        'reason': f'{type(e).__name__}: {e}'})

    _write_json_atomic(os.path.join(root, OUT_DOT_REP, repo_file), out_dot)
    _write_json_atomic(os.path.join(root, OUT_TXT_REP, repo_file), out_txt)
    return res

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-dir', default=os.path.join(CODE_DIR, 'dataset', 'manytypes4py'))
    ap.add_argument('--graphs', nargs='+', choices=list(ALL_GRAPHS), default=['ddg'])
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--repos', nargs='*', default=None, help='只处理这些 <repo>.json')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--log-dir', default=os.path.join(CODE_DIR, 'data_processing', 'logs', 'manytypes4py'))
    args = ap.parse_args()

    root = os.path.abspath(args.dataset_dir)
    os.makedirs(args.log_dir, exist_ok=True)
    progress_log = os.path.join(args.log_dir, 'shuffled-progress.log')
    failures_path = os.path.join(args.log_dir, 'shuffled-failures.jsonl')

    repos = sorted(f for f in os.listdir(os.path.join(root, SRC_REP)) if f.endswith('.json'))
    if args.repos:
        wanted = set(args.repos)
        repos = [r for r in repos if r in wanted]
    if args.limit:
        repos = repos[:args.limit]
    work = [(root, r, tuple(args.graphs), args.force) for r in repos]
    print(f'[{now_str()}] repos={len(repos)} graphs={args.graphs} procs={args.procs}',
          file=sys.stderr, flush=True)

    done = entries = skipped = 0
    t0 = time.time()
    with open(failures_path, 'a', encoding='utf-8') as ff, open(progress_log, 'a') as pf:
        with mp.Pool(args.procs) as pool:
            for res in pool.imap_unordered(process_repo, work, chunksize=1):
                done += 1
                entries += res['entries']
                skipped += int(res['skipped'])
                for fail in res['failures']:
                    ff.write(json.dumps(fail, ensure_ascii=False) + '\n')
                if res['failures']:
                    ff.flush()
                if done % 50 == 0 or done == len(work):
                    line = (f'[{now_str()}] {done}/{len(work)} repos  entries={entries}  '
                            f'skipped={skipped}  {time.time() - t0:.0f}s')
                    print(line, file=sys.stderr, flush=True)
                    pf.write(line + '\n')
                    pf.flush()
    print(f'[{now_str()}] 完成：{done} repos，{entries} 个 (path,graph)，跳过 {skipped}；'
          f'失败见 {failures_path}', file=sys.stderr, flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
