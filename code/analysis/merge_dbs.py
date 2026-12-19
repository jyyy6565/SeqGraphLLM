from __future__ import annotations

import argparse
import os
import sqlite3
import sys

def table_columns(conn, table):
    return [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]

def table_sql(conn, table):
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    return row[0] if row else None

def user_tables(conn):
    return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            if not r[0].startswith('sqlite_')]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('shards', nargs='+', help='分片库路径')
    ap.add_argument('--out', required=True, help='输出总库')
    ap.add_argument('--table', default=None, help='只合并该表（默认全部表）')
    ap.add_argument('--skip-legacy', action='store_true', default=True)
    ap.add_argument('--on-conflict', choices=['keep', 'replace', 'report'], default='keep')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    out = sqlite3.connect(args.out)
    total = {}
    conflicts = {}
    for shard in args.shards:
        if not os.path.exists(shard):
            print(f'跳过（不存在）：{shard}', file=sys.stderr)
            continue
        src = sqlite3.connect(f'file:{shard}?mode=ro', uri=True)
        for table in user_tables(src):
            if args.table and table != args.table:
                continue
            if args.skip_legacy and table.endswith('_legacy'):
                continue
            src_cols = table_columns(src, table)
            if table not in user_tables(out):
                out.execute(table_sql(src, table))
                out.commit()
            dst_cols = table_columns(out, table)
            cols = [c for c in src_cols if c in dst_cols]
            missing = set(src_cols) ^ set(dst_cols)
            if missing:
                print(f'  [列差异] {shard}:{table} 只按交集列合并，差异列={sorted(missing)}', file=sys.stderr)
            collist = ', '.join(f'"{c}"' for c in cols)
            ph = ', '.join('?' * len(cols))
            before = out.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            rows = list(src.execute(f'SELECT {collist} FROM "{table}"'))
            verb = 'INSERT OR REPLACE' if args.on_conflict == 'replace' else 'INSERT OR IGNORE'
            out.executemany(f'{verb} INTO "{table}" ({collist}) VALUES ({ph})', rows)
            out.commit()
            after = out.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            added = after - before
            skipped = len(rows) - added if args.on_conflict != 'replace' else 0
            total[table] = total.get(table, 0) + added
            if skipped:
                conflicts[table] = conflicts.get(table, 0) + skipped
            print(f'{os.path.basename(shard)}:{table} 读入 {len(rows)} 行 → 新增 {added}'
                  + (f'，主键已存在跳过 {skipped}' if skipped else ''))
        src.close()

    print('\n=== 合并结果 ===')
    for table in sorted(set(list(total) + list(conflicts))):
        n = out.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        print(f'{table}: 共 {n} 行（本次新增 {total.get(table, 0)}，冲突跳过 {conflicts.get(table, 0)}）')
    if conflicts:
        print('注意：出现主键冲突说明不同分片跑了同一 (样本, 配置, 种子)，检查分片划分是否重叠。')
    out.close()

if __name__ == '__main__':
    main()
