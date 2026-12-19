import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graph_budget_fit import FitResult, count_tokens, fit_graph, fit_graphs, serialize_dot
from graph_simplify_v2 import parse_dot

def make_dot(n_nodes, n_edges_per=2, name='cfg'):
    lines = [f'digraph {name} {{']
    for i in range(n_nodes):
        lines.append(f'  "{i}" [label="CALL" CODE="call_{i}(arg_{i}, other_{i} + {i} * 17)" LINE_NUMBER="{i + 1}"];')
    for i in range(n_nodes):
        for k in range(1, n_edges_per + 1):
            j = (i * 7 + k * 13) % n_nodes
            if j != i:
                lines.append(f'  "{i}" -> "{j}" [label="CFG"];')
    lines.append('}')
    return '\n'.join(lines) + '\n'

def test_fits_returns_full():
    dot = make_dot(20)
    for fmt in ('text', 'dot', 'graphcode'):
        r = fit_graph(dot, fmt, 100000)
        assert not r.pruned and r.kept_fraction == 1.0 and r.text == serialize_dot(dot, fmt)

def test_budget_respected_and_deterministic():
    dot = make_dot(400)
    for fmt in ('text', 'dot', 'graphcode'):
        for budget in (300, 1500, 5000):
            r1 = fit_graph(dot, fmt, budget)
            r2 = fit_graph(dot, fmt, budget)
            assert r1.text == r2.text, 'nondeterministic'
            assert r1.tokens <= budget, (fmt, budget, r1.tokens)
            assert r1.tokens == count_tokens(r1.text)
            assert 0 < r1.kept_fraction < 1
            assert r1.pruned

def test_monotone_in_budget():
    dot = make_dot(400)
    prev = 0
    for budget in (300, 1000, 3000, 8000):
        r = fit_graph(dot, 'text', budget)
        assert r.kept_nodes >= prev, 'kept nodes should not decrease with larger budget'
        prev = r.kept_nodes

def test_fill_ratio_reasonable():
    dot = make_dot(600)
    r = fit_graph(dot, 'text', 4000)
    assert r.tokens >= 0.7 * 4000, f'under-filled: {r.tokens}/4000'

def test_output_is_valid_graph():
    dot = make_dot(300)
    r = fit_graph(dot, 'dot', 1500)
    g = parse_dot(r.text)
    ids = set(g.nodes)
    assert ids and all(s in ids and t in ids for s, t, _ in g.edges), 'dangling edges after prune'
    r2 = fit_graph(dot, 'text', 1500)
    assert r2.text.startswith('Nodes:') and 'Edges:' in r2.text

def test_multi_graph_split():
    a, b = make_dot(300, name='cfg'), make_dot(600, name='ast')
    rs = fit_graphs([(a, 'text', None), (b, 'text', None)], 5000)
    assert len(rs) == 2 and sum(r.tokens for r in rs) <= 5000
    assert abs(rs[0].kept_fraction - rs[1].kept_fraction) < 0.25, [r.kept_fraction for r in rs]

def test_empty_graph():
    r = fit_graph('digraph dfg {\n}\n', 'text', 10)
    assert r.kept_fraction == 1.0 and r.total_nodes == 0

if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f'  ✓ {fn.__name__}')
        except AssertionError as e:
            failed += 1
            print(f'  ✗ {fn.__name__}: {e}')
        except Exception as e:
            failed += 1
            print(f'  ✗ {fn.__name__}: {type(e).__name__}: {e}')
    print(f'\n{len(fns) - failed}/{len(fns)} passed')
    raise SystemExit(1 if failed else 0)
