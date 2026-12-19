import argparse
import os
import shutil
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
from regenerate_bigvul import edge_label_counts, STUB_CFG_MAX_EDGES

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['bigvul', 'primevul'], required=True)
    ap.add_argument('--subset-only', action='store_true', help='bigvul 只扫实验子集（排除 ids.txt）')
    args = ap.parse_args()
    root = os.path.join(CODE_DIR, 'dataset', args.dataset)
    log_dir = os.path.join(SCRIPT_DIR, 'logs', args.dataset)
    ids = sorted(d for d in os.listdir(root) if d.isdigit())
    if args.dataset == 'bigvul' and args.subset_only:
        excl = set(l.strip() for l in open(os.path.join(CODE_DIR, 'ids.txt')) if l.strip())
        ids = [i for i in ids if i not in excl]
    unrec, partial, missing = [], [], []
    for sid in ids:
        for part in ('before', 'after'):
            p = os.path.join(root, sid, f'{sid}-CPG-v2-out', part, 'all', 'export.dot')
            if not os.path.exists(p):
                missing.append((sid, part))
                continue
            c = edge_label_counts(open(p, encoding='utf-8', errors='replace').read())
            if c.get('REACHING_DEF', 0) == 0:
                (unrec if c.get('CFG', 0) <= STUB_CFG_MAX_EDGES else partial).append((sid, part))
    archive = os.path.join(log_dir, 'archive')
    os.makedirs(archive, exist_ok=True)
    for fn in os.listdir(log_dir):
        if (fn.startswith('unrecoverable') or fn.startswith('partial')) and fn.endswith('.txt') \
                and not fn.endswith('-final.txt'):
            shutil.move(os.path.join(log_dir, fn), os.path.join(archive, fn))
    with open(os.path.join(log_dir, 'unrecoverable-final.txt'), 'w') as f:
        f.writelines(f'{s}\t{p}\n' for s, p in unrec)
    with open(os.path.join(log_dir, 'partial-final.txt'), 'w') as f:
        f.writelines(f'{s}\t{p}\n' for s, p in partial)
    n_parts = 2 * len(ids)
    print(f'{args.dataset}: ids={len(ids)} parts={n_parts} unrecoverable(stub)={len(unrec)} '
          f'({len(unrec) / n_parts:.2%}) partial(no dfg)={len(partial)} ({len(partial) / n_parts:.2%}) '
          f'missing export={len(missing)}')
    if missing:
        print('  missing:', missing[:10])
    by_part = {}
    for s, p in unrec:
        by_part[p] = by_part.get(p, 0) + 1
    print('  stub by part:', by_part)

if __name__ == '__main__':
    main()
