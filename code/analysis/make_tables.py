from __future__ import annotations

import argparse
import csv
import sys

def sig_mark(row):
    try:
        p = float(row.get('mcnemar_p_median', 'nan'))
    except (TypeError, ValueError):
        return ''
    if p < 0.01:
        return r'$^{**}$'
    if p < 0.05:
        return r'$^{*}$'
    return ''

def load_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

def table_mean_std(stats_rows, metrics_rows=None, caption='', label=''):
    extra_cols = ['precision', 'recall', 'f1', 'mcc']
    metrics_avg = {}
    if metrics_rows:
        agg = {}
        for r in metrics_rows:
            key = r['graph_format']
            agg.setdefault(key, []).append(r)
        for key, rows in agg.items():
            metrics_avg[key] = {
                c: sum(float(r[c]) for r in rows) / len(rows) for c in extra_cols}

    lines = [r'\begin{table}[t]', r'\centering', f'\\caption{{{caption}}}',
             f'\\label{{{label}}}']
    cols = 'lc' + ('cccc' if metrics_avg else '')
    lines.append(f'\\begin{{tabular}}{{{cols}}}')
    lines.append(r'\toprule')
    hdr = ['Configuration', 'Accuracy (mean$\\pm$std)']
    if metrics_avg:
        hdr += ['P', 'R', 'F1', 'MCC']
    lines.append(' & '.join(hdr) + r' \\')
    lines.append(r'\midrule')
    for r in stats_rows:
        gf = r['graph_format']
        cells = [gf.replace('_', r'\_'),
                 f"{float(r['mean']):.4f}$\\pm${float(r['std']):.4f}{sig_mark(r)}"]
        if metrics_avg:
            m = metrics_avg.get(gf)
            cells += [f'{m[c]:.4f}' if m else '--' for c in extra_cols]
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'

def table_e8(rows, caption='', label=''):
    lines = [r'\begin{table}[t]', r'\centering', f'\\caption{{{caption}}}',
             f'\\label{{{label}}}', r'\begin{tabular}{llrrr}', r'\toprule',
             r'Strategy & Graph & Avg.\ tokens & Compression & Empty rate \\',
             r'\midrule']
    for r in rows:
        lines.append(
            f"{r['strategy']} & {r['graph']} & {r['avg_tokens']} & "
            f"{r['compression']} & {r['empty_rate']} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'

def _agg(rows, keys, val):
    import statistics as st
    g = {}
    for r in rows:
        g.setdefault(tuple(r[k] for k in keys), []).append(float(r[val]))
    return {k: (st.mean(v), st.pstdev(v)) for k, v in g.items()}

def table_models(per_model, configs, val, caption='', label='', pct=True, note=''):
    fmt = (lambda m, s: f'{100*m:.2f}$\\pm${100*s:.2f}') if pct else (lambda m, s: f'{m:.4f}$\\pm${s:.4f}')
    lines = [r'\begin{table}[t]', r'\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             r'\begin{tabular}{l' + 'c' * len(configs) + '}', r'\toprule',
             'Model & ' + ' & '.join(c.replace('_', r'\_') for c in configs) + r' \\', r'\midrule']
    for name, rows in per_model:
        a = _agg(rows, ['graph_type'], val) if 'graph_type' in rows[0] else _agg(rows, ['graph_format'], val)
        cells = []
        for c in configs:
            v = a.get((c,))
            cells.append(fmt(*v) if v else '--')
        best = max((a[(c,)][0] for c in configs if (c,) in a), default=None)
        if best is not None:
            for i, c in enumerate(configs):
                if (c,) in a and abs(a[(c,)][0] - best) < 1e-12:
                    cells[i] = r'\textbf{' + cells[i] + '}'
        lines.append(name.replace('_', r'\_') + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    if note:
        lines.append(r'\\[2pt]{\footnotesize ' + note + '}')
    lines.append(r'\end{table}')
    return '\n'.join(lines) + '\n'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['table1', 'rq3', 'e8', 'models'])
    ap.add_argument('--stats', help='e1_stats.py 的 CSV 输出')
    ap.add_argument('--metrics', help='e2_vd_metrics.py 的 CSV 输出（可选）')
    ap.add_argument('--input', help='e8 统计 CSV')
    ap.add_argument('--model', action='append', default=[],
                    help="models 模式：'显示名=CSV路径'，可给多次（行的顺序即给出顺序）")
    ap.add_argument('--configs', default='code,ast,cfg,ddg',
                    help='models 模式：列（逗号分隔），按 graph_type 或 graph_format 取')
    ap.add_argument('--value', default='exact', help='models 模式：取 CSV 里的哪一列做指标')
    ap.add_argument('--note', default='', help='表下小字注')
    ap.add_argument('--where', action='append', default=[],
                    help="models 模式：先按 '列=值' 过滤行，可给多次。"
                         "E1-TI 那份 CSV 含 34 个配置，不过滤会把同一 graph_type 下 11 种序列化格式一起平均掉")
    ap.add_argument('--caption', default='')
    ap.add_argument('--label', default='')
    ap.add_argument('-o', '--output', default='-')
    args = ap.parse_args()

    if args.kind in ('table1', 'rq3'):
        stats = load_csv(args.stats)
        metrics = load_csv(args.metrics) if args.metrics else None
        tex = table_mean_std(stats, metrics, args.caption, args.label)
    elif args.kind == 'models':
        per_model = []
        conds = [w.split('=', 1) for w in args.where]
        for spec in args.model:
            name, path = spec.split('=', 1)
            rows = load_csv(path)
            for col, val in conds:
                if rows and col in rows[0]:
                    rows = [r for r in rows
                            if r[col] == val or r.get('graph_type') == 'code']
            per_model.append((name, rows))
        tex = table_models(per_model, args.configs.split(','), args.value,
                           args.caption, args.label, note=args.note)
    else:
        tex = table_e8(load_csv(args.input), args.caption, args.label)

    if args.output == '-':
        sys.stdout.write(tex)
    else:
        with open(args.output, 'w') as f:
            f.write(tex)
        print(f'已写入 {args.output}')

if __name__ == '__main__':
    main()
