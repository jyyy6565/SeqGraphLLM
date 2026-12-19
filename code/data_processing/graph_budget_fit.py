from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from cpg_parser import CPGParser
from graph_simplify_v2 import MIN_KEEP, budget_prune, parse_dot

def _spec() -> str:
    return os.environ.get('SEQGRAPH_TOKENIZER', '')

FAST_ESTIMATE_CHARS = 400_000
_HF_CACHE = {}

def _hf_tokenizer():
    spec = _spec()
    tok = _HF_CACHE.get(spec)
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(spec, use_fast=True)
        tok.model_max_length = int(1e9)
        _HF_CACHE[spec] = tok
    return tok

try:
    import tiktoken
    _ENC = tiktoken.get_encoding('cl100k_base')

    def _count_exact(text: str) -> int:
        if _spec():
            return len(_hf_tokenizer()(text, add_special_tokens=False)['input_ids'])
        return len(_ENC.encode(text, disallowed_special=()))
except Exception:
    def _count_exact(text: str) -> int:
        if _spec():
            return len(_hf_tokenizer()(text, add_special_tokens=False)['input_ids'])
        return max(1, len(text) // 4)

def count_tokens(text: str) -> int:
    n = len(text)
    if n > FAST_ESTIMATE_CHARS:
        return max(1, n // 3)
    return _count_exact(text)

def encode(text: str):
    if _spec():
        return _hf_tokenizer()(text, add_special_tokens=False)['input_ids']
    return _ENC.encode(text, disallowed_special=())

def decode(ids) -> str:
    if _spec():
        return _hf_tokenizer().decode(ids, skip_special_tokens=True)
    return _ENC.decode(ids)

def tokenizer_name() -> str:
    return _spec() or 'tiktoken:cl100k_base'

FORMATS = ('text', 'dot', 'graphcode')
MAX_ITER = 8
SHRINK = 0.92
GROW = 0.97
FILL = 0.85

@dataclass
class FitResult:
    text: str
    tokens: int
    kept_fraction: float
    kept_nodes: int
    total_nodes: int
    pruned: bool

def serialize_dot(dot_text: str, fmt: str) -> str:
    if fmt == 'dot':
        return dot_text
    p = CPGParser()
    p.parse_dot(dot_text)
    if fmt == 'text':
        return p.explain_in_natural_language()
    if fmt == 'graphcode':
        return p.to_add_edge_script()
    raise ValueError(f'unknown fmt {fmt!r}')

def fit_graph(dot_text: str, fmt: str, budget_tokens: int,
              full_text: Optional[str] = None) -> FitResult:
    total_nodes = len(parse_dot(dot_text).nodes)
    if full_text is None:
        full_text = serialize_dot(dot_text, fmt)
    full_tokens = count_tokens(full_text)
    if full_tokens <= budget_tokens or total_nodes == 0:
        return FitResult(full_text, full_tokens, 1.0, total_nodes, total_nodes, False)

    dot_tokens = count_tokens(dot_text)
    ratio = dot_tokens / max(1, full_tokens)
    dot_budget = max(1, int(budget_tokens * ratio))
    best_fit: Optional[FitResult] = None
    last: Optional[FitResult] = None
    tried = set()
    for _ in range(MAX_ITER):
        if dot_budget in tried:
            break
        tried.add(dot_budget)
        pruned_dot = budget_prune(dot_text, dot_budget)
        text = serialize_dot(pruned_dot, fmt)
        toks = count_tokens(text)
        kept = len(parse_dot(pruned_dot).nodes)
        res = FitResult(text, toks, kept / total_nodes, kept, total_nodes, True)
        last = res
        if toks <= budget_tokens:
            if best_fit is None or res.kept_nodes > best_fit.kept_nodes:
                best_fit = res
            if toks >= FILL * budget_tokens or kept >= total_nodes:
                break
            dot_budget = max(dot_budget + 1, int(dot_budget * (budget_tokens / max(1, toks)) * GROW))
        else:
            if kept <= MIN_KEEP:
                break
            dot_budget = max(1, int(dot_budget * (budget_tokens / toks) * SHRINK))
    return best_fit if best_fit is not None else last

def fit_graphs(items: Sequence[Tuple[str, str, Optional[str]]], total_budget: int) -> List[FitResult]:
    fulls = []
    for dot_text, fmt, full_text in items:
        ft = full_text if full_text is not None else serialize_dot(dot_text, fmt)
        fulls.append(ft)
    sizes = [count_tokens(t) for t in fulls]
    total = sum(sizes)
    if total <= total_budget:
        return [fit_graph(d, f, total_budget, ft) for (d, f, _), ft in zip(items, fulls)]
    results = []
    for (dot_text, fmt, _), ft, sz in zip(items, fulls, sizes):
        share = int(total_budget * sz / max(1, total))
        results.append(fit_graph(dot_text, fmt, share, ft))
    return results
