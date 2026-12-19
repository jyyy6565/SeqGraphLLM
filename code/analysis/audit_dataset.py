from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(SCRIPT_DIR)
DATASET_DIR = os.path.join(CODE_DIR, 'dataset')
sys.path.insert(0, os.path.join(CODE_DIR, 'data_processing'))
from graph_simplify_v2 import parse_dot

BIGVUL_REPS = [
    ('GraphText', 'txt'), ('GraphDot', 'dot'), ('GraphCode', 'graphcode.py'),
    ('CDEP', 'txt'),
    ('DBP-1-GraphText', 'txt'), ('DBP-1-GraphDot', 'dot'),
    ('DBP-3-GraphText', 'txt'), ('DBP-3-GraphDot', 'dot'),
    ('DBP-5-GraphText', 'txt'), ('DBP-5-GraphDot', 'dot'),
]
V2_REPS = [
    ('GraphText-v2', 'txt'), ('GraphDot-v2', 'dot'), ('GraphCode-v2', 'graphcode.py'),
    ('DBC-v2-GraphText', 'txt'), ('DBC-v2-GraphDot', 'dot'),
    ('DBP-light-v2-GraphText', 'txt'), ('DBP-light-v2-GraphDot', 'dot'),
    ('DBP-medium-v2-GraphText', 'txt'), ('DBP-medium-v2-GraphDot', 'dot'),
    ('DBP-heavy-v2-GraphText', 'txt'), ('DBP-heavy-v2-GraphDot', 'dot'),
]
C_GRAPHS = ('cfg', 'dfg', 'ast')
PARTS = ('before', 'after')

MT4PY_REPS = ['GraphText', 'GraphDot', 'GraphCode', 'CDEP',
              'DBP-1-GraphText', 'DBP-1-GraphDot', 'DBP-3-GraphText',
              'DBP-3-GraphDot', 'DBP-5-GraphText', 'DBP-5-GraphDot']
MT4PY_V2_REPS = ['GraphText-v2', 'GraphDot-v2', 'GraphCode-v2', 'DBC-v2-GraphText', 'DBC-v2-GraphDot',
                 'DBP-light-v2-GraphText', 'DBP-light-v2-GraphDot',
                 'DBP-medium-v2-GraphText', 'DBP-medium-v2-GraphDot',
                 'DBP-heavy-v2-GraphText', 'DBP-heavy-v2-GraphDot']
PAIRED_V2 = [('DBC-v2-GraphText', 'DBC-v2-GraphDot')] + [
    (f'DBP-{lv}-v2-GraphText', f'DBP-{lv}-v2-GraphDot') for lv in ('light', 'medium', 'heavy')]
MT4PY_GRAPHS = ('cfg', 'ddg', 'ast')

ERROR_MARKERS = ('发生错误', '压缩失败', '无法生成', '无法从CPG', '生成失败',
                 'CDEP 压缩失败', 'Error parsing DOT file', 'Error parsing GraphML',
                 'Command failed (')

TXT_NODE_RE = re.compile(r'^- Node(\d+):', re.M)
TXT_EDGE_RE = re.compile(r'from Node(\d+) .*? to Node(\d+)|between Node(\d+) .*? and Node(\d+)', re.M)
GC_NODE_RE = re.compile(r'^Node(\d+) = ', re.M)
GC_EDGE_RE = re.compile(r'^add_edge\(Node(\d+), .*?, Node(\d+)\)', re.M)
DOT_NODE_RE = re.compile(r'^\s*"[^"]+"\s*\[', re.M)
DOT_EDGE_RE = re.compile(r'"[^"]+"\s*->\s*"[^"]+"')

STUB_NODE_THRESHOLD = 5

def read_text(path):
    try:
        with open(path, 'rb') as f:
            raw = f.read()
    except OSError:
        return None, False
    bad_utf8 = False
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        bad_utf8 = True
        text = raw.decode('utf-8', errors='replace')
    return text, bad_utf8

def txt_counts(text):
    nodes = set(TXT_NODE_RE.findall(text))
    edge_refs = set()
    for m in TXT_EDGE_RE.finditer(text):
        for g in m.groups():
            if g:
                edge_refs.add(g)
    return nodes, edge_refs

def gc_counts(text):
    nodes = set(GC_NODE_RE.findall(text))
    edge_refs = set()
    for a, b in GC_EDGE_RE.findall(text):
        edge_refs.add(a)
        edge_refs.add(b)
    return nodes, edge_refs

def check_content(text, bad_utf8, fmt):
    findings = []
    if not text.strip():
        findings.append(('C2', 'empty file'))
        return findings, 0
    if bad_utf8:
        findings.append(('C6', 'invalid utf-8'))
    if '�' in text:
        findings.append(('C6', 'replacement char'))
    for marker in ERROR_MARKERS:
        if marker in text:
            findings.append(('C5', f'error string: {marker}'))
            break
    if fmt == 'txt':
        nodes, edge_refs = txt_counts(text)
        if not nodes:
            findings.append(('C3', 'zero nodes'))
        dangling = edge_refs - nodes
        if dangling:
            findings.append(('C8', f'{len(dangling)} dangling edge refs'))
        return findings, len(nodes)
    if fmt == 'graphcode':
        nodes, edge_refs = gc_counts(text)
        if not nodes:
            findings.append(('C3', 'zero nodes'))
        dangling = edge_refs - nodes
        if dangling:
            findings.append(('C8', f'{len(dangling)} dangling edge refs'))
        return findings, len(nodes)
    g = parse_dot(text)
    if not g.nodes:
        findings.append(('C3', 'zero nodes'))
    dangling = sum(1 for s_, t_, _ in g.edges if s_ not in g.nodes or t_ not in g.nodes)
    if dangling:
        findings.append(('C8', f'{dangling} dangling edges'))
    return findings, len(g.nodes)

def audit_c_sample(args):
    root, sid, has_graphson, reps_mode = args
    findings = []
    sdir = os.path.join(root, sid)

    def add(check, rep, part, graph, detail):
        findings.append((check, rep, part, graph, detail))

    label_path = os.path.join(sdir, f'{sid}.json')
    if not os.path.exists(label_path):
        add('C11', 'label', '', '', 'label json missing')
    else:
        text, bad = read_text(label_path)
        try:
            meta = json.loads(text)
            if str(meta.get('is_vul')) not in ('0', '1'):
                add('C11', 'label', '', '', f'is_vul={meta.get("is_vul")!r}')
            cwe = meta.get('CWE_ID')
            if cwe is None or (isinstance(cwe, float)):
                add('C11', 'label', '', '', f'CWE_ID={cwe!r}')
        except Exception as e:
            add('C11', 'label', '', '', f'unparseable: {e}')

    for part in PARTS:
        if not os.path.exists(os.path.join(sdir, f'{sid}-{part}.c')):
            add('C1', 'source', part, '', 'source .c missing')

    if reps_mode == 'v1':
        reps = list(BIGVUL_REPS)
    elif reps_mode == 'v2':
        reps = list(V2_REPS)
    else:
        reps = list(BIGVUL_REPS) + [r for r in V2_REPS
                                    if os.path.isdir(os.path.join(sdir, f'{sid}-{r[0]}-out'))]
    families = []
    if reps_mode in ('v1', 'all'):
        families.append(('GraphText', 'GraphCode', 'GraphDot', False))
    if reps_mode in ('v2', 'all'):
        families.append(('GraphText-v2', 'GraphCode-v2', 'GraphDot-v2', True))

    node_counts = {}
    part_alive = collections.defaultdict(set)

    for rep, suffix in reps:
        base = os.path.join(sdir, f'{sid}-{rep}-out')
        if not os.path.isdir(base):
            add('C1', rep, '', '', 'representation dir missing')
            continue
        fmt = 'graphcode' if suffix == 'graphcode.py' else ('dot' if suffix == 'dot' else 'txt')
        for part in PARTS:
            for graph in C_GRAPHS:
                path = os.path.join(base, part, graph, f'{graph}.{suffix}')
                if not os.path.exists(path):
                    add('C1', rep, part, graph, 'file missing')
                    continue
                text, bad = read_text(path)
                local, n = check_content(text, bad, fmt)
                for check, detail in local:
                    add(check, rep, part, graph, detail)
                node_counts[(rep, part, graph)] = n
                if n > 0:
                    part_alive[(rep, graph)].add(part)

    for gt, gc, gd, strict in families:
        for part in PARTS:
            cfg_n = node_counts.get((gt, part, 'cfg'))
            ast_n = node_counts.get((gt, part, 'ast'))
            if cfg_n is not None and ast_n is not None and 0 < cfg_n < STUB_NODE_THRESHOLD and ast_n < 15:
                add('C4', gt, part, '', f'stub CPG (cfg={cfg_n}, ast={ast_n})')

        for part in PARTS:
            for graph in C_GRAPHS:
                t = node_counts.get((gt, part, graph))
                c = node_counts.get((gc, part, graph))
                d = node_counts.get((gd, part, graph))
                if t is not None and c is not None and t != c:
                    add('C9', f'{gt}/{gc}', part, graph, f'{t} vs {c}')
                if t is not None and d is not None:
                    if strict:
                        if t != d:
                            add('C9', f'{gt}/{gd}', part, graph, f'{t} vs {d}')
                    elif t > 0 and abs(t - d) > max(2, 0.05 * t):
                        add('C9', f'{gt}/{gd}', part, graph, f'{t} vs {d}')

        for graph in C_GRAPHS:
            alive = part_alive.get((gt, graph), set())
            if len(alive) == 1:
                add('C10', gt, next(iter(alive)), graph, 'only one part has nodes')

        for part in PARTS:
            for graph in C_GRAPHS:
                key = (gt, part, graph)
                if node_counts.get(key, 0) > 0:
                    path = os.path.join(sdir, f'{sid}-{gt}-out', part, graph, f'{graph}.txt')
                    text, _ = read_text(path)
                    if text and 'Edges:' not in text:
                        add('C7', gt, part, graph, 'no Edges section')

    if reps_mode in ('v2', 'all'):
        for part in PARTS:
            for graph in C_GRAPHS:
                for rt, rd in PAIRED_V2:
                    t = node_counts.get((rt, part, graph))
                    d = node_counts.get((rd, part, graph))
                    if t is not None and d is not None and t != d:
                        add('C9', f'{rt}/{rd}', part, graph, f'{t} vs {d}')
                base = node_counts.get(('GraphDot-v2', part, graph))
                lv = [node_counts.get((f'DBP-{x}-v2-GraphDot', part, graph)) for x in ('light', 'medium', 'heavy')]
                if None not in lv and not (lv[0] >= lv[1] >= lv[2]):
                    add('C13', 'DBP-v2', part, graph, f'not monotone {lv}')
                if base is not None and lv[0] is not None and lv[0] > base:
                    add('C13', 'DBP-v2', part, graph, f'light {lv[0]} > base {base}')
                dbc = node_counts.get(('DBC-v2-GraphDot', part, graph))
                if base is not None and dbc is not None and dbc > base:
                    add('C13', 'DBC-v2', part, graph, f'dbc {dbc} > base {base}')

    if has_graphson:
        for part in PARTS:
            p = os.path.join(sdir, f'{sid}-GraphSON-out', part, 'all', 'export.json')
            if not os.path.exists(p):
                add('C1', 'GraphSON', part, '', 'export.json missing')
                continue
            text, bad = read_text(p)
            try:
                d = json.loads(text)
                dd = d.get('@value', d)
                edges = dd.get('edges', [])
                labels = collections.Counter()
                for e in edges:
                    ev = e.get('@value', e)
                    lab = ev.get('label')
                    if isinstance(lab, dict):
                        lab = lab.get('@value')
                    labels[lab] += 1
                if labels.get('REACHING_DEF', 0) == 0 and labels.get('CFG', 0) <= 3:
                    add('C4', 'GraphSON', part, '', f'stub CPG (edges={dict(labels)})')
            except Exception as e:
                add('C7', 'GraphSON', part, '', f'unparseable: {e}')

    return sid, findings

def _mt4py_fmt(rep):
    if 'GraphDot' in rep:
        return 'dot'
    if rep.startswith('GraphCode'):
        return 'graphcode'
    return 'txt'

def audit_mt4py_file(args):
    root, fname, reps_mode = args
    findings = []

    def add(check, rep, path, graph, detail):
        findings.append((check, rep, path, graph, detail))

    if reps_mode == 'v1':
        reps = list(MT4PY_REPS)
    elif reps_mode == 'v2':
        reps = list(MT4PY_V2_REPS)
    else:
        reps = list(MT4PY_REPS) + [r for r in MT4PY_V2_REPS
                                   if os.path.isdir(os.path.join(root, r))]
    per_rep = {}
    for rep in reps:
        p = os.path.join(root, rep, fname)
        if not os.path.exists(p):
            add('C1', rep, '', '', 'file missing')
            continue
        text, bad = read_text(p)
        if bad:
            add('C6', rep, '', '', 'invalid utf-8')
        try:
            per_rep[rep] = json.loads(text)
        except Exception as e:
            add('C7', rep, '', '', f'unparseable json: {e}')

    base_rep = 'GraphText' if reps_mode == 'v1' else ('GraphText-v2' if reps_mode == 'v2' else 'GraphText')
    base = per_rep.get(base_rep)
    if base is None:
        return fname, findings

    node_counts = {}
    for rep, data in per_rep.items():
        if not isinstance(data, dict):
            add('C12', rep, '', '', f'top-level not dict: {type(data).__name__}')
            continue
        fmt = _mt4py_fmt(rep)
        for path in base:
            graphs = data.get(path)
            if not isinstance(graphs, dict):
                add('C12', rep, path, '', 'path missing or value not dict')
                continue
            for graph in MT4PY_GRAPHS:
                if graph not in graphs:
                    add('C12', rep, path, graph, 'graph key missing')
                    continue
                content = graphs[graph]
                if not isinstance(content, str):
                    add('C12', rep, path, graph, f'value not str: {type(content).__name__}')
                    continue
                local, n = check_content(content, False, fmt)
                for check, detail in local:
                    add(check, rep, path, graph, detail)
                node_counts[(rep, path, graph)] = n

    families = []
    if reps_mode in ('v1', 'all'):
        families.append(('GraphText', 'GraphCode', 'GraphDot', False))
    if reps_mode in ('v2', 'all'):
        families.append(('GraphText-v2', 'GraphCode-v2', 'GraphDot-v2', True))
    for gt, gc, gd, strict in families:
        for path in base:
            for graph in MT4PY_GRAPHS:
                t = node_counts.get((gt, path, graph))
                c = node_counts.get((gc, path, graph))
                d = node_counts.get((gd, path, graph))
                if t is not None and c is not None and t != c:
                    add('C9', f'{gt}/{gc}', path, graph, f'{t} vs {c}')
                if t is not None and d is not None:
                    if strict:
                        if t != d:
                            add('C9', f'{gt}/{gd}', path, graph, f'{t} vs {d}')
                    elif t > 0 and abs(t - d) > max(2, 0.05 * t):
                        add('C9', f'{gt}/{gd}', path, graph, f'{t} vs {d}')
    if reps_mode in ('v2', 'all'):
        for path in base:
            for graph in MT4PY_GRAPHS:
                for rt, rd in PAIRED_V2:
                    t = node_counts.get((rt, path, graph))
                    d = node_counts.get((rd, path, graph))
                    if t is not None and d is not None and t != d:
                        add('C9', f'{rt}/{rd}', path, graph, f'{t} vs {d}')
                b = node_counts.get(('GraphDot-v2', path, graph))
                lv = [node_counts.get((f'DBP-{x}-v2-GraphDot', path, graph)) for x in ('light', 'medium', 'heavy')]
                if None not in lv and not (lv[0] >= lv[1] >= lv[2]):
                    add('C13', 'DBP-v2', path, graph, f'not monotone {lv}')
                if b is not None and lv[0] is not None and lv[0] > b:
                    add('C13', 'DBP-v2', path, graph, f'light {lv[0]} > base {b}')
                dbc = node_counts.get(('DBC-v2-GraphDot', path, graph))
                if b is not None and dbc is not None and dbc > b:
                    add('C13', 'DBC-v2', path, graph, f'dbc {dbc} > base {b}')

    return fname, findings

def audit_mt4py_selected(root):
    findings = []
    sel_path = os.path.join(root, 'selected_files_new.json')
    if not os.path.exists(sel_path):
        return [('C12', 'selected_files', '', '', 'selected_files_new.json missing')]
    try:
        data = json.load(open(sel_path, encoding='utf-8'))
    except Exception as e:
        return [('C12', 'selected_files', '', '', f'unparseable: {e}')]
    entries = data.get('selected_files', [])
    proc_dir = os.path.join(root, 'processed_projects_cleaned')
    n_missing_repo = n_missing_path = 0
    for ent in entries:
        repo = ent.get('repo_name', '')
        fpath = ent.get('file_path', '')
        repo_json = os.path.join(proc_dir, f'{repo}.json')
        if not os.path.exists(repo_json):
            n_missing_repo += 1
            continue
        try:
            d = json.load(open(repo_json, encoding='utf-8'))
            if fpath not in d:
                n_missing_path += 1
        except Exception:
            n_missing_repo += 1
    if n_missing_repo:
        findings.append(('C12', 'selected_files', '', '', f'{n_missing_repo} entries: repo json missing/bad'))
    if n_missing_path:
        findings.append(('C12', 'selected_files', '', '', f'{n_missing_path} entries: file_path not in repo json'))
    findings.append(('INFO', 'selected_files', '', '', f'total entries: {len(entries)}'))
    return findings

def load_unrecoverable(ds, prefix='unrecoverable'):
    unrec = set()
    log_dir = os.path.join(CODE_DIR, 'data_processing', 'logs', ds)
    if not os.path.isdir(log_dir):
        return unrec
    for fn in os.listdir(log_dir):
        if fn.startswith(prefix) and fn.endswith('.txt'):
            for line in open(os.path.join(log_dir, fn)):
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    unrec.add((parts[0], parts[1]))
    return unrec

def load_exclude_ids():
    p = os.path.join(CODE_DIR, 'ids.txt')
    if not os.path.exists(p):
        return set()
    return set(l.strip() for l in open(p) if l.strip())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'audit_report.json'))
    ap.add_argument('--procs', type=int, default=max(2, (os.cpu_count() or 4) - 2))
    ap.add_argument('--datasets', nargs='+',
                    default=['bigvul', 'primevul', 'manytypes4py'])
    ap.add_argument('--limit', type=int, default=0, help='每数据集最多样本数（调试用）')
    ap.add_argument('--reps', choices=['v1', 'v2', 'all'], default='all',
                    help='体检哪一代表示：v1 旧表示 / v2 重建表示 / all（v2 存在则一并）')
    ap.add_argument('--subset-only', action='store_true',
                    help='bigvul 只扫实验子集（排除 ids.txt）')
    ap.add_argument('--id-file', default=None, help='只扫这些 id（bigvul/primevul）')
    args = ap.parse_args()

    exclude = load_exclude_ids()
    report = {'summary': {}, 'findings': {}}

    for ds in args.datasets:
        findings_by_check = collections.defaultdict(list)
        if ds in ('bigvul', 'primevul'):
            root = os.path.join(DATASET_DIR, ds)
            ids = sorted(d for d in os.listdir(root) if d.isdigit())
            if args.id_file:
                wanted = set(l.strip() for l in open(args.id_file) if l.strip())
                ids = [i for i in ids if i in wanted]
            if ds == 'bigvul' and args.subset_only:
                ids = [i for i in ids if i not in exclude]
            if args.limit:
                ids = ids[:args.limit]
            has_gs = (ds == 'primevul') and args.reps != 'v2'
            unrec = load_unrecoverable(ds)
            partial = load_unrecoverable(ds, 'partial')
            work = [(root, sid, has_gs, args.reps) for sid in ids]
            with mp.Pool(args.procs) as pool:
                for i, (sid, fs) in enumerate(pool.imap_unordered(audit_c_sample, work, chunksize=16)):
                    in_subset = (ds == 'primevul') or (sid not in exclude)
                    for check, rep, part, graph, detail in fs:
                        exempt = (check in ('C3', 'C4', 'C10') and 'v2' in rep
                                  and ((sid, part) in unrec or (check == 'C10' and
                                       any((sid, p) in unrec for p in PARTS))))
                        if not exempt and check in ('C3', 'C10') and 'v2' in rep and graph == 'dfg':
                            exempt = ((sid, part) in partial
                                      or (check == 'C10' and any((sid, p) in partial for p in PARTS)))
                        findings_by_check[check].append(
                            {'id': sid, 'rep': rep, 'part': part, 'graph': graph,
                             'detail': detail, 'in_subset': in_subset, 'exempt': exempt})
                    if (i + 1) % 1000 == 0:
                        print(f'  [{ds}] {i + 1}/{len(ids)}', file=sys.stderr)
        elif ds == 'manytypes4py':
            root = os.path.join(DATASET_DIR, 'manytypes4py')
            gt = os.path.join(root, 'GraphText')
            files = sorted(os.listdir(gt)) if os.path.isdir(gt) else []
            if args.limit:
                files = files[:args.limit]
            work = [(root, f, args.reps) for f in files]
            with mp.Pool(args.procs) as pool:
                for i, (fname, fs) in enumerate(pool.imap_unordered(audit_mt4py_file, work, chunksize=8)):
                    for check, rep, path, graph, detail in fs:
                        findings_by_check[check].append(
                            {'id': fname, 'rep': rep, 'path': path, 'graph': graph,
                             'detail': detail, 'in_subset': True})
                    if (i + 1) % 200 == 0:
                        print(f'  [{ds}] {i + 1}/{len(files)}', file=sys.stderr)
            for check, rep, path, graph, detail in audit_mt4py_selected(root):
                findings_by_check[check].append(
                    {'id': 'selected_files', 'rep': rep, 'path': path,
                     'graph': graph, 'detail': detail, 'in_subset': True})
        else:
            print(f'未知数据集: {ds}', file=sys.stderr)
            continue

        report['findings'][ds] = dict(findings_by_check)
        summary = {}
        for check, items in sorted(findings_by_check.items()):
            n_sub = sum(1 for it in items if it['in_subset'])
            n_ids = len({it['id'] for it in items})
            n_ids_sub = len({it['id'] for it in items if it['in_subset']})
            n_exempt = sum(1 for it in items if it.get('exempt'))
            n_sub_nonexempt = sum(1 for it in items if it['in_subset'] and not it.get('exempt'))
            summary[check] = {'files': len(items), 'files_in_subset': n_sub,
                              'samples': n_ids, 'samples_in_subset': n_ids_sub,
                              'files_exempt': n_exempt, 'files_in_subset_nonexempt': n_sub_nonexempt}
        report['summary'][ds] = summary
        print(f'\n===== {ds} 汇总 =====')
        for check, s in sorted(summary.items()):
            print(f"  {check}: 文件级 {s['files']}（子集内 {s['files_in_subset']}，"
                  f"豁免 {s['files_exempt']}，子集内非豁免 {s['files_in_subset_nonexempt']}）"
                  f" / 样本级 {s['samples']}（子集内 {s['samples_in_subset']}）")

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False)
    print(f'\n报告已写入 {args.out}')

if __name__ == '__main__':
    main()
