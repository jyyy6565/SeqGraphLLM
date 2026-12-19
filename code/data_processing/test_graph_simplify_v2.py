import re
from graph_simplify_v2 import parse_dot, dbp_v2, dbc_v2, budget_prune, DBP_LEVELS

def make_node(nid, code, label='CALL', line=None):
    attrs = f'label="{label}" CODE="{code}"'
    if line:
        attrs += f' LINE_NUMBER="{line}"'
    return f'"{nid}" [{attrs}];'

def make_dot(nodes, edges, name='cfg'):
    lines = [f'digraph {name} {{']
    lines += [f'  {n}' for n in nodes]
    lines += [f'  "{s}" -> "{t}" [label="CFG"];' for s, t in edges]
    lines.append('}')
    return '\n'.join(lines)

def node_ids(dot):
    g = parse_dot(dot)
    return set(g.nodes)

def test_parse_multiline_code():
    dot = make_dot([make_node('1', 'a(x,\n  y)'), make_node('2', 'b')], [('1', '2')])
    g = parse_dot(dot)
    assert len(g.nodes) == 2 and len(g.edges) == 1, "多行 CODE 解析失败"
    assert 'a(x,' in g.node_code('1')

def test_dbp_quota_and_stub_exclusion():
    nodes = [make_node('hub', 'hub()')] + [make_node(f'l{i}', f'leaf{i}') for i in range(5)]
    nodes += [make_node('e1', '<empty>'), make_node('e2', '<empty>')]
    edges = [('hub', f'l{i}') for i in range(5)] + [('e1', 'l0'), ('e1', 'l1'), ('e1', 'l2'), ('e2', 'e1')]
    dot = make_dot(nodes, edges)
    out = dbp_v2(dot, 0.34)
    kept = node_ids(out)
    assert 'hub' in kept, "最高度数节点必须保留"
    assert 'e1' not in kept and 'e2' not in kept, "<empty> 桩不得保留"
    assert len(kept) >= 2

def test_dbp_never_empty():
    nodes = [make_node(str(i), f's{i}') for i in range(10)]
    edges = [(str(i), str(i + 1)) for i in range(9)]
    out = dbp_v2(make_dot(nodes, edges), DBP_LEVELS['heavy'])
    kept = node_ids(out)
    assert len(kept) >= 3, f"保底失败: {kept}"
    assert out.strip().startswith('digraph') and out.strip().endswith('}')

def test_dbp_empty_input():
    out = dbp_v2('digraph cfg {\n}', 0.5)
    assert out.strip() == 'digraph cfg {\n}'.strip() or 'digraph' in out, "空图必须输出骨架"
    assert len(out) > 0

def test_dbc_leaf_fold():
    nodes = [make_node('hub', 'f(a,b,c,d,e)')] + [make_node(f'l{i}', f'arg{i}') for i in range(5)]
    edges = [('hub', f'l{i}') for i in range(5)]
    out = dbc_v2(make_dot(nodes, edges, 'ast'), 'ast')
    kept = node_ids(out)
    assert kept == {'hub'}, f"应只剩 hub: {kept}"
    assert '[5 nodes merged]' in out, f"合并计数应为 5（旧版 bug 会标 6）: {out}"

def test_dbc_leaf_fold_respects_min_degree():
    nodes = [make_node('hub', 'f(a,b)'), make_node('l0', 'a'), make_node('l1', 'b')]
    edges = [('hub', 'l0'), ('hub', 'l1')]
    out = dbc_v2(make_dot(nodes, edges, 'ast'), 'ast')
    assert node_ids(out) == {'hub', 'l0', 'l1'}

def test_dbc_cfg_chain_contraction():
    nodes = [make_node(x, f'stmt_{x}()', line=str(i + 1)) for i, x in enumerate('abcde')]
    edges = [('a', 'b'), ('b', 'c'), ('c', 'd'), ('d', 'e')]
    out = dbc_v2(make_dot(nodes, edges, 'cfg'), 'cfg')
    g = parse_dot(out)
    assert 'a' in g.nodes and 'e' in g.nodes
    assert not {'b', 'c', 'd'} & set(g.nodes), f"链内部节点应被合并: {set(g.nodes)}"
    blocks = [nid for nid in g.nodes if nid.startswith('blk')]
    assert len(blocks) == 1, f"应有一个 BLOCK: {list(g.nodes)}"
    blk = g.nodes[blocks[0]]
    assert 'stmt_b()' in blk and 'stmt_d()' in blk, "BLOCK 应拼接链上代码"
    assert 'MERGED="3"' in blk
    pairs = {(s, t) for s, t, _ in g.edges}
    assert ('a', blocks[0]) in pairs and (blocks[0], 'e') in pairs, f"边未正确重定向: {pairs}"
    assert len(pairs) == 2

def test_dbc_cfg_branch_not_contracted():
    nodes = [make_node(x, f's_{x}') for x in 'abcd']
    edges = [('a', 'b'), ('a', 'c'), ('b', 'd'), ('c', 'd')]
    out = dbc_v2(make_dot(nodes, edges, 'cfg'), 'cfg')
    assert node_ids(out) == {'a', 'b', 'c', 'd'}, "菱形结构无直线链，不应收缩"

def test_dbc_cfg_cycle_safe():
    nodes = [make_node(x, f's_{x}') for x in 'abc']
    edges = [('a', 'b'), ('b', 'c'), ('c', 'a')]
    out = dbc_v2(make_dot(nodes, edges, 'cfg'), 'cfg')
    assert len(out) > 0

def test_budget_prune():
    nodes = [make_node('hub', 'hub()')] + [make_node(f'n{i}', f'x{i}' * 10) for i in range(20)]
    edges = [('hub', f'n{i}') for i in range(20)]
    dot = make_dot(nodes, edges)
    from graph_simplify_v2 import _count_tokens
    full = _count_tokens(dot)
    out = budget_prune(dot, full // 3)
    assert _count_tokens(out) <= full // 3 + 50, "预算约束失效"
    assert 'hub' in node_ids(out), "最高度数节点应最先保留"

def test_dbc_cfg_chain_with_escaped_quotes():
    nodes = [make_node('a', 's_a()'), make_node('b', 'printf(\\"x\\")'),
             make_node('c', 'y = \\"q\\"'), make_node('d', 's_d()'), make_node('e', 's_e()')]
    edges = [('a', 'b'), ('b', 'c'), ('c', 'd'), ('d', 'e')]
    out = dbc_v2(make_dot(nodes, edges, 'cfg'), 'cfg')
    g = parse_dot(out)
    ids = set(g.nodes)
    for s, t, _ in g.edges:
        assert s in ids and t in ids, f"悬空边 {s}->{t}: {out}"
    assert any(n.startswith('blk') for n in ids), out

def test_deterministic():
    nodes = [make_node(str(i), f's{i}') for i in range(8)]
    edges = [(str(i), str((i + 1) % 8)) for i in range(8)]
    dot = make_dot(nodes, edges)
    assert dbp_v2(dot, 0.5) == dbp_v2(dot, 0.5)
    assert dbc_v2(dot, 'cfg') == dbc_v2(dot, 'cfg')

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
