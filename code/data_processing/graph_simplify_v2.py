from __future__ import annotations

import argparse
import re
import sys
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

NODE_RE = re.compile(r'^\s*"([^"]+)"\s*\[(.*)\]\s*$', re.DOTALL)
EDGE_RE = re.compile(r'^\s*"([^"]+)"\s*->\s*"([^"]+)"\s*(?:\[(.*)\])?\s*$', re.DOTALL)
CODE_ATTR_RE = re.compile(r'\bCODE\s*=\s*"((?:\\.|[^"\\])*)"', re.DOTALL)
LABEL_ATTR_RE = re.compile(r'\blabel\s*=\s*"((?:\\.|[^"\\])*)"', re.DOTALL)
LINE_ATTR_RE = re.compile(r'\bLINE_NUMBER\s*=\s*"([^"]*)"')

EMPTY_MARKERS = ('<empty>', '&lt;empty&gt;')

def _split_statements(dot_content: str) -> Iterable[str]:
    body_start = dot_content.find('{')
    body_end = dot_content.rfind('}')
    if body_start < 0:
        return
    body = dot_content[body_start + 1: body_end if body_end > body_start else None]
    current: List[str] = []
    quoted = False
    escaped = False
    for ch in body:
        if ch == '"' and not escaped:
            quoted = not quoted
        if ch == ';' and not quoted:
            stmt = ''.join(current).strip()
            if stmt:
                yield stmt
            current = []
            escaped = False
            continue
        current.append(ch)
        escaped = (ch == '\\' and not escaped)

@dataclass
class Graph:
    name: str = 'graph'
    nodes: 'OrderedDict[str, str]' = field(default_factory=OrderedDict)
    edges: List[Tuple[str, str, str]] = field(default_factory=list)

    def out_neighbors(self) -> Dict[str, Set[str]]:
        out: Dict[str, Set[str]] = defaultdict(set)
        for s, t, _ in self.edges:
            out[s].add(t)
        return out

    def in_neighbors(self) -> Dict[str, Set[str]]:
        inc: Dict[str, Set[str]] = defaultdict(set)
        for s, t, _ in self.edges:
            inc[t].add(s)
        return inc

    def undirected_degree(self) -> Dict[str, int]:
        nbr: Dict[str, Set[str]] = defaultdict(set)
        for s, t, _ in self.edges:
            if s != t:
                nbr[s].add(t)
                nbr[t].add(s)
        return {nid: len(nbr.get(nid, ())) for nid in self.nodes}

    def node_code(self, nid: str) -> str:
        stmt = self.nodes.get(nid, '')
        m = CODE_ATTR_RE.search(stmt)
        return m.group(1) if m else ''

    def is_empty_stub(self, nid: str) -> bool:
        code = self.node_code(nid)
        return any(marker in code for marker in EMPTY_MARKERS) or code == ''

def parse_dot(dot_content: str) -> Graph:
    g = Graph()
    m = re.search(r'digraph\s+"?([^"{\s]*)"?\s*\{', dot_content or '')
    if m and m.group(1):
        g.name = m.group(1)
    if not dot_content or '{' not in dot_content:
        return g
    for stmt in _split_statements(dot_content):
        em = EDGE_RE.match(stmt)
        if em:
            g.edges.append((em.group(1), em.group(2), stmt))
            continue
        nm = NODE_RE.match(stmt)
        if nm:
            g.nodes[nm.group(1)] = stmt
    return g

def rebuild_dot(g: Graph, keep_nodes: Set[str],
                extra_node_stmts: Optional[List[str]] = None,
                edge_stmts: Optional[List[str]] = None) -> str:
    lines = [f'digraph {g.name} {{']
    for nid, stmt in g.nodes.items():
        if nid in keep_nodes:
            lines.append(f'  {stmt};')
    for stmt in (extra_node_stmts or []):
        lines.append(f'  {stmt};')
    if edge_stmts is None:
        for s, t, stmt in g.edges:
            if s in keep_nodes and t in keep_nodes:
                lines.append(f'  {stmt};')
    else:
        for stmt in edge_stmts:
            lines.append(f'  {stmt};')
    lines.append('}')
    return '\n'.join(lines) + '\n'

DBP_LEVELS = {'light': 0.50, 'medium': 0.25, 'heavy': 0.10}
MIN_KEEP = 3

def dbp_v2(dot_content: str, keep_fraction: float) -> str:
    g = parse_dot(dot_content)
    n = len(g.nodes)
    if n == 0:
        return rebuild_dot(g, set())
    deg = g.undirected_degree()

    candidates = [nid for nid in g.nodes if not g.is_empty_stub(nid)]
    pool = candidates if candidates else list(g.nodes)
    quota = max(min(len(pool), MIN_KEEP), round(len(pool) * keep_fraction))
    ranked = sorted(pool, key=lambda nid: -deg.get(nid, 0))
    keep = set(ranked[:quota])
    return rebuild_dot(g, keep)

def _fold_leaves(g: Graph, fold_min_degree: int) -> Tuple[Set[str], Dict[str, int]]:
    merged: Set[str] = set()
    absorbed: Dict[str, int] = defaultdict(int)
    while True:
        nbr: Dict[str, Set[str]] = defaultdict(set)
        for s, t, _ in g.edges:
            if s in merged or t in merged or s == t:
                continue
            nbr[s].add(t)
            nbr[t].add(s)
        changed = False
        for nid in list(g.nodes):
            if nid in merged:
                continue
            neighbors = nbr.get(nid, set())
            if len(neighbors) != 1:
                continue
            neighbor = next(iter(neighbors))
            if neighbor in merged or len(nbr.get(neighbor, ())) < fold_min_degree:
                continue
            merged.add(nid)
            absorbed[neighbor] += 1 + absorbed.pop(nid, 0)
            changed = True
        if not changed:
            return merged, dict(absorbed)

def _annotate_merge_count(stmt: str, count: int) -> str:
    note = f' [{count} nodes merged]'

    def _append(match: re.Match) -> str:
        return match.group(0)[:-1] + note + '"'

    new_stmt, replaced = CODE_ATTR_RE.subn(_append, stmt, count=1)
    if replaced:
        return new_stmt
    new_stmt, replaced = LABEL_ATTR_RE.subn(_append, stmt, count=1)
    return new_stmt if replaced else stmt

def _contract_chains(g: Graph, alive: Set[str]) -> Tuple[Set[str], List[str], List[str]]:
    out_n = {k: {t for t in v if t in alive} for k, v in g.out_neighbors().items() if k in alive}
    in_n = {k: {s for s in v if s in alive} for k, v in g.in_neighbors().items() if k in alive}

    def is_internal(nid: str) -> bool:
        return len(out_n.get(nid, ())) == 1 and len(in_n.get(nid, ())) == 1

    visited: Set[str] = set()
    chains: List[List[str]] = []
    for nid in g.nodes:
        if nid not in alive or nid in visited or not is_internal(nid):
            continue
        head = nid
        while True:
            prev = next(iter(in_n[head]))
            if prev in alive and is_internal(prev) and prev not in visited and prev != nid:
                head = prev
            else:
                break
        chain = []
        cur = head
        while cur in alive and is_internal(cur) and cur not in visited:
            visited.add(cur)
            chain.append(cur)
            cur = next(iter(out_n[cur]))
            if cur == head:
                break
        if len(chain) >= 2:
            chains.append(chain)

    if not chains:
        return set(), [], []

    chain_of: Dict[str, str] = {}
    extra_stmts: List[str] = []
    removed: Set[str] = set()
    for idx, chain in enumerate(chains):
        block_id = f'blk{idx}'
        codes = [g.node_code(nid) or '<stmt>' for nid in chain]
        first_line_m = LINE_ATTR_RE.search(g.nodes[chain[0]])
        last_line_m = LINE_ATTR_RE.search(g.nodes[chain[-1]])
        attrs = [f'label="BLOCK"']
        joined = '\\n'.join(codes)
        attrs.append(f'CODE="{joined}"')
        if first_line_m:
            attrs.append(f'LINE_NUMBER="{first_line_m.group(1)}"')
        if last_line_m and (not first_line_m or last_line_m.group(1) != first_line_m.group(1)):
            attrs.append(f'LINE_NUMBER_END="{last_line_m.group(1)}"')
        attrs.append(f'MERGED="{len(chain)}"')
        extra_stmts.append(f'"{block_id}" [{" ".join(attrs)}]')
        for nid in chain:
            chain_of[nid] = block_id
            removed.add(nid)

    edge_stmts: List[str] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    for s, t, stmt in g.edges:
        if s not in alive or t not in alive:
            continue
        ns = chain_of.get(s, s)
        nt = chain_of.get(t, t)
        if ns == nt and (s in removed or t in removed):
            continue
        if ns == s and nt == t:
            edge_stmts.append(stmt)
            continue
        if (ns, nt) in seen_pairs:
            continue
        seen_pairs.add((ns, nt))
        lm = LABEL_ATTR_RE.search(stmt)
        label = lm.group(1) if lm else 'CFG'
        edge_stmts.append(f'"{ns}" -> "{nt}" [label="{label}"]')
    return removed, extra_stmts, edge_stmts

def dbc_v2(dot_content: str, graph_type: str, fold_min_degree: int = 5) -> str:
    g = parse_dot(dot_content)
    if not g.nodes:
        return rebuild_dot(g, set())

    merged, absorbed = _fold_leaves(g, fold_min_degree)
    alive = {nid for nid in g.nodes if nid not in merged}

    extra_stmts: List[str] = []
    edge_stmts: Optional[List[str]] = None
    if graph_type.lower() == 'cfg':
        chain_removed, extra_stmts, edge_stmts = _contract_chains(g, alive)
        alive -= chain_removed
    if edge_stmts is None:
        edge_stmts = [stmt for s, t, stmt in g.edges if s in alive and t in alive]

    lines = [f'digraph {g.name} {{']
    for nid, stmt in g.nodes.items():
        if nid not in alive:
            continue
        if nid in absorbed:
            stmt = _annotate_merge_count(stmt, absorbed[nid])
        lines.append(f'  {stmt};')
    for stmt in extra_stmts:
        lines.append(f'  {stmt};')
    for stmt in edge_stmts:
        lines.append(f'  {stmt};')
    lines.append('}')
    return '\n'.join(lines) + '\n'

def _count_tokens(text: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.get_encoding('cl100k_base')
        return len(enc.encode(text, disallowed_special=()))
    except Exception:
        return max(1, len(text) // 4)

def budget_prune(dot_content: str, token_budget: int) -> str:
    g = parse_dot(dot_content)
    if not g.nodes:
        return rebuild_dot(g, set())
    deg = g.undirected_degree()
    ranked = sorted(
        (nid for nid in g.nodes if not g.is_empty_stub(nid)),
        key=lambda nid: -deg.get(nid, 0),
    ) or list(g.nodes)

    edges_by_node: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    for e in g.edges:
        edges_by_node[e[0]].append(e)
        edges_by_node[e[1]].append(e)

    keep: Set[str] = set()
    used = _count_tokens(f'digraph {g.name} {{}}')
    counted_edges: Set[int] = set()
    for nid in ranked:
        cost = _count_tokens(g.nodes[nid])
        pending: List[int] = []
        for e in edges_by_node.get(nid, ()):
            eidx = id(e)
            other = e[1] if e[0] == nid else e[0]
            if eidx not in counted_edges and (other in keep or other == nid):
                cost += _count_tokens(e[2])
                pending.append(eidx)
        if used + cost > token_budget and len(keep) >= MIN_KEEP:
            continue
        keep.add(nid)
        counted_edges.update(pending)
        used += cost
        if used >= token_budget:
            break
    return rebuild_dot(g, keep)

def main() -> None:
    ap = argparse.ArgumentParser(description='图简化器 v2（DBP/DBC/BUDGET）')
    ap.add_argument('input', help='输入 DOT 文件路径，- 表示 stdin')
    ap.add_argument('--mode', choices=['dbp', 'dbc', 'budget'], required=True)
    ap.add_argument('--graph-type', choices=['cfg', 'dfg', 'ddg', 'ast'], required=True)
    ap.add_argument('--level', choices=list(DBP_LEVELS), default='medium',
                    help='dbp 档位：light=保50%% / medium=保25%% / heavy=保10%%')
    ap.add_argument('--keep-fraction', type=float, default=None,
                    help='dbp 自定义保留比例（覆盖 --level）')
    ap.add_argument('--fold-min-degree', type=int, default=5, help='dbc 叶子折叠的邻居度数下限')
    ap.add_argument('--budget', type=int, default=2048, help='budget 模式的 token 预算')
    ap.add_argument('-o', '--output', default='-', help='输出路径，- 表示 stdout')
    args = ap.parse_args()

    content = sys.stdin.read() if args.input == '-' else open(args.input, encoding='utf-8').read()
    if args.mode == 'dbp':
        frac = args.keep_fraction if args.keep_fraction is not None else DBP_LEVELS[args.level]
        result = dbp_v2(content, frac)
    elif args.mode == 'dbc':
        result = dbc_v2(content, args.graph_type, args.fold_min_degree)
    else:
        result = budget_prune(content, args.budget)

    if args.output == '-':
        sys.stdout.write(result)
    else:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(result)

if __name__ == '__main__':
    main()
