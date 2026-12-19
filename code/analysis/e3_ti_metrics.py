from __future__ import annotations

import argparse
import csv
import re
import sqlite3
from collections import defaultdict

ALIAS = {
    'list': 'List', 'dict': 'Dict', 'set': 'Set', 'tuple': 'Tuple',
    'frozenset': 'FrozenSet', 'type': 'Type', 'deque': 'Deque',
    'defaultdict': 'DefaultDict', 'ordereddict': 'OrderedDict',
    'counter': 'Counter', 'nonetype': 'None', 'text': 'str',
}

NUMERIC_TOWER = ['bool', 'int', 'float', 'complex']

ABSTRACT_PAIRS = {
    frozenset(p) for p in [
        ('List', 'Sequence'), ('List', 'MutableSequence'), ('List', 'Iterable'),
        ('List', 'Collection'), ('Tuple', 'Sequence'), ('Tuple', 'Iterable'),
        ('Dict', 'Mapping'), ('Dict', 'MutableMapping'),
        ('Set', 'AbstractSet'), ('Set', 'MutableSet'), ('Set', 'Iterable'),
        ('FrozenSet', 'AbstractSet'), ('FrozenSet', 'Iterable'),
        ('Sequence', 'Iterable'), ('Sequence', 'Collection'),
        ('Iterator', 'Iterable'), ('Generator', 'Iterator'),
        ('Generator', 'Iterable'), ('bytes', 'ByteString'),
        ('bytearray', 'ByteString'), ('str', 'AnyStr'), ('bytes', 'AnyStr'),
        ('Callable', 'FunctionType'),
    ]
}

def normalize(s: str) -> str:
    s = re.sub(r'\s+', '', s or '')
    s = re.sub(r'\b(builtins|typing|typing_extensions|collections\.abc|collections)\.', '', s)
    return s

def parse_type(s: str):
    s = s.strip()
    if not s:
        return '', []
    b = s.find('[')
    if b < 0 or not s.endswith(']'):
        return canon_base(s), []
    base = canon_base(s[:b])
    inner = s[b + 1:-1]
    parts, depth, cur = [], 0, []
    for ch in inner:
        if ch == '[':
            depth += 1
        elif ch == ']':
            depth -= 1
        if ch == ',' and depth == 0:
            parts.append(''.join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append(''.join(cur))
    return base, [p.strip() for p in parts]

def canon_base(b: str) -> str:
    b = b.strip()
    return ALIAS.get(b.lower(), b)

def union_members(t: str):
    base, params = parse_type(t)
    if base == 'Optional' and params:
        out = set()
        for p in params:
            out |= union_members(p)
        out.add('None')
        return out
    if base == 'Union' and params:
        out = set()
        for p in params:
            out |= union_members(p)
        return out
    if '|' in t and parse_type(t)[0] not in ('Callable',):
        parts, depth, cur = [], 0, []
        for ch in t:
            if ch == '[':
                depth += 1
            elif ch == ']':
                depth -= 1
            if ch == '|' and depth == 0:
                parts.append(''.join(cur))
                cur = []
            else:
                cur.append(ch)
        parts.append(''.join(cur))
        if len(parts) > 1:
            out = set()
            for p in parts:
                out |= union_members(p.strip())
            return out
    return {t}

def exact_match(orig: str, pred: str) -> bool:
    if orig == pred:
        return True
    return union_members(orig) == union_members(pred)

def relaxed_match(orig: str, pred: str) -> bool:
    if exact_match(orig, pred):
        return True
    ob, _ = parse_type(orig)
    pb, _ = parse_type(pred)
    return ob != '' and ob.lower() == pb.lower()

def compatible(orig: str, pred: str, depth: int = 0) -> bool:
    if depth > 6:
        return True
    if relaxed_match_shallow(orig, pred):
        pass
    o_norm, p_norm = orig, pred
    if not o_norm or not p_norm:
        return False
    if o_norm.lower() == 'any' or p_norm.lower() == 'any':
        return True
    o_set = union_members(o_norm)
    p_set = union_members(p_norm)
    if len(o_set) > 1 or len(p_set) > 1:
        return all(
            any(compatible(o, p, depth + 1) for o in o_set) for p in p_set
        ) or all(
            any(compatible(o, p, depth + 1) for p in p_set) for o in o_set
        )
    ob, op = parse_type(o_norm)
    pb, pp = parse_type(p_norm)
    if ob.lower() == 'any' or pb.lower() == 'any':
        return True
    base_ok = False
    if ob.lower() == pb.lower():
        base_ok = True
    elif frozenset((ob, pb)) in ABSTRACT_PAIRS:
        base_ok = True
    elif ob.lower() in NUMERIC_TOWER and pb.lower() in NUMERIC_TOWER:
        base_ok = NUMERIC_TOWER.index(pb.lower()) <= NUMERIC_TOWER.index(ob.lower())
    if not base_ok:
        return False
    if not op or not pp or len(op) != len(pp):
        return True
    return all(compatible(o, p, depth + 1) for o, p in zip(op, pp))

def relaxed_match_shallow(orig, pred):
    ob, _ = parse_type(orig)
    pb, _ = parse_type(pred)
    return ob != '' and ob.lower() == pb.lower()

def grade(original_type: str, inferred_type: str):
    if inferred_type in (None, '', '-1') or original_type in (None, '', '-1'):
        return False, False, False
    o = normalize(original_type)
    p = normalize(inferred_type)
    e = exact_match(o, p)
    r = e or relaxed_match(o, p)
    c = r or compatible(o, p)
    return e, r, c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', required=True)
    ap.add_argument('--csv', default=None)
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    cur = conn.execute(
        'SELECT graph_format, graph_type, seed, original_type, inferred_type FROM ('
        '  SELECT graph_format, graph_type, seed, original_type, inferred_type,'
        '         ROW_NUMBER() OVER ('
        '           PARTITION BY dataset_file, file_path, IFNULL(class_name, char(0)),'
        '                        IFNULL(function_name, char(0)), variable_name,'
        '                        graph_type, graph_format, seed'
        '           ORDER BY (CASE WHEN inferred_type IS NULL OR inferred_type IN (\'\', \'-1\')'
        '                          THEN 1 ELSE 0 END), rowid DESC) AS rn'
        '  FROM type_inference'
        ') WHERE rn = 1')
    groups = defaultdict(lambda: [0, 0, 0, 0, 0])
    for gf, gt, seed, orig, pred in cur:
        g = groups[(gf, gt, seed)]
        g[0] += 1
        if pred not in (None, '', '-1'):
            g[4] += 1
        e, r, c = grade(orig, pred)
        g[1] += e
        g[2] += r
        g[3] += c

    hdr = ['graph_format', 'graph_type', 'seed', 'n', 'exact', 'relaxed',
           'compat', 'answer_rate']
    rows = []
    print(' | '.join(f'{h:>13s}' for h in hdr))
    for (gf, gt, seed), (n, e, r, c, a) in sorted(groups.items()):
        row = {'graph_format': gf, 'graph_type': gt, 'seed': seed, 'n': n,
               'exact': e / n, 'relaxed': r / n, 'compat': c / n,
               'answer_rate': a / n}
        rows.append(row)
        print(' | '.join(
            f'{row[h]:>13.4f}' if isinstance(row[h], float) else f'{str(row[h]):>13s}'
            for h in hdr))
        assert row['exact'] <= row['relaxed'] <= row['compat'] + 1e-9

    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=hdr)
            w.writeheader()
            w.writerows(rows)
        print(f'\nCSV 已写入 {args.csv}')

if __name__ == '__main__':
    main()
