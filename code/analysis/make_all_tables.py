from __future__ import annotations

import collections
import csv
import os
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
TAB = os.path.join(HERE, 'tables')
MT = os.path.join(HERE, 'make_tables.py')

VD_MODELS = [('Qwen2.5-Coder-32B', 'bigvul_Qwen2.5-Coder-32B-Instruct'),
             ('Qwen2.5-Coder-7B', 'bigvul_Qwen2.5-Coder-7B-Instruct'),
             ('Qwen2.5-7B', 'bigvul_Qwen2.5-7B-Instruct'),
             ('CodeLlama-34B', 'bigvul_CodeLlama-34b-Instruct-hf'),
             ('CodeLlama-7B', 'bigvul_CodeLlama-7b-Instruct-hf'),
             ('Llama-3-8B', 'bigvul_Llama-3-8B-Instruct')]
TI_MODELS = [('Qwen2.5-Coder-32B', 'ti_Qwen2.5-Coder-32B_E1'),
             ('Qwen2.5-Coder-7B', 'ti_Qwen2.5-Coder-7B_TABLEI'),
             ('Qwen2.5-7B', 'ti_Qwen2.5-7B_TABLEI'),
             ('CodeLlama-34B', 'ti_CodeLlama-34b_TABLEI'),
             ('CodeLlama-7B', 'ti_CodeLlama-7b_TABLEI'),
             ('Llama-3-8B', 'ti_Llama-3-8B_TABLEI')]

def rows(name):
    with open(os.path.join(OUT, name + '.csv'), newline='') as f:
        return list(csv.DictReader(f))

def ms(vals):
    return st.mean(vals), st.pstdev(vals)

def pick(rs, col, **eq):
    v = [float(r[col]) for r in rs if all(r.get(k) == x for k, x in eq.items())]
    return ms(v) if v else None

def run(args):
    r = subprocess.run([sys.executable, MT] + args, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)
    return r.stdout.strip()

def e4_table():
    vd = rows('e2_bigvul_CodeLlama-7b-Instruct-hf')
    ti_e1, ti_nl, ti_sh = rows('e3_ti_Qwen2.5-Coder-32B_E1'), rows('e3_ti_Qwen2.5-Coder-32B_NL'), rows('e3_ti_Qwen2.5-Coder-32B_SHUF')
    R = [
        ('Code only (baseline)',
         pick(vd, 'accuracy_all', graph_format='code'),
         pick(ti_e1, 'exact', graph_type='code')),
        ('Real graph',
         pick(vd, 'accuracy_all', graph_format='cfg'),
         pick(ti_e1, 'exact', graph_type='ddg', graph_format='GraphText-v2')),
        ('Shuffled graph (degree-preserving)',
         pick(vd, 'accuracy_all', graph_format='cfg_shuffled'),
         pick(ti_sh, 'exact', graph_type='ddg')),
        ('NL description (no graph)',
         pick(vd, 'accuracy_all', graph_format='cfg_nl'),
         pick(ti_nl, 'exact', graph_type='ddg')),
    ]
    L = [r'\begin{table}[t]', r'\centering',
         r'\caption{E4 ablation: is the gain from graph \emph{structure} or merely from the extra tokens?}',
         r'\label{tab:e4}', r'\begin{tabular}{lcc}', r'\toprule',
         r'Prompt content & VD accuracy (\%) & TI exact-match (\%) \\',
         r' & CodeLlama-7B, cfg & Qwen2.5-Coder-32B, ddg \\', r'\midrule']
    for name, a, b in R:
        f = lambda t: '--' if t is None else f'{100*t[0]:.2f}$\\pm${100*t[1]:.2f}'
        L.append(f'{name} & {f(a)} & {f(b)} \\\\')
    L += [r'\bottomrule', r'\end{tabular}',
          r'\\[2pt]{\footnotesize The shuffled graph keeps the exact degree sequence and token budget but destroys'
          r' the edge structure; it matches (VD) or slightly exceeds (TI) the real graph, so the gain'
          r' is not attributable to structure. The NL condition is tail-truncated for 7.05\% of samples'
          r' (vs.\ 0.76--0.84\% for graph conditions) because budget-fit cannot prune free text;'
          r' see the untruncated-subset numbers.}',
          r'\end{table}']
    return '\n'.join(L) + '\n'

def main():
    os.makedirs(TAB, exist_ok=True)
    made = []

    made.append(run(['table1', '--stats', f'{OUT}/e1_bigvul_CodeLlama-7b-Instruct-hf.csv',
                     '--metrics', f'{OUT}/e2_bigvul_CodeLlama-7b-Instruct-hf.csv',
                     '--caption', 'Vulnerability detection on the Big-Vul subset '
                     '(CodeLlama-7B-Instruct, 6{,}342 pairs, 5 seeds, single-request protocol)',
                     '--label', 'tab:vd-codellama7b', '-o', f'{TAB}/table_vd_codellama7b.tex']))
    made.append(run(['rq3', '--stats', f'{OUT}/e1_ti_E1_ddg.csv',
                     '--caption', 'RQ3: serialization and simplification strategies on type inference '
                     '(Qwen2.5-Coder-32B, ddg, 5 seeds)',
                     '--label', 'tab:rq3-ddg', '-o', f'{TAB}/table_rq3_ddg.tex']))

    a = ['models']
    for n, f in VD_MODELS:
        a += ['--model', f'{n}={OUT}/e2_{f}.csv']
    made.append(run(a + ['--configs', 'code,ast,cfg,dfg', '--value', 'accuracy_all',
                         '--caption', 'Vulnerability detection accuracy (\\%) on the Big-Vul subset '
                         '(6{,}342 pairs, 5 seeds, single-request protocol)',
                         '--label', 'tab:vd-models',
                         '--note', 'All configurations sit at chance level; see the protocol note on the '
                         'original pass@5 label-driven retry.',
                         '-o', f'{TAB}/table_vd_models.tex']))

    a = ['models']
    for n, f in TI_MODELS:
        a += ['--model', f'{n}={OUT}/e3_{f}.csv']
    made.append(run(a + ['--where', 'graph_format=GraphText-v2', '--configs', 'code,ast,cfg,ddg',
                         '--value', 'exact',
                         '--caption', 'Type inference exact-match accuracy (\\%) on ManyTypes4Py '
                         '(GraphText-v2, 5 seeds)', '--label', 'tab:ti-models',
                         '--note', 'Llama-3-8B has an 8K context window; after budget-fit its graphs retain '
                         'only 26--38\\% of nodes (see Threats).',
                         '-o', f'{TAB}/table_ti_models.tex']))
    made.append(run(a + ['--where', 'graph_format=GraphText-v2', '--configs', 'code,ast,cfg,ddg',
                         '--value', 'compat',
                         '--caption', 'Type inference type-compatibility accuracy (\\%) on ManyTypes4Py '
                         '(GraphText-v2, 5 seeds)', '--label', 'tab:ti-models-compat',
                         '-o', f'{TAB}/table_ti_models_compat.tex']))

    with open(f'{TAB}/table_e4_ablation.tex', 'w') as f:
        f.write(e4_table())
    made.append(f'已写入 {TAB}/table_e4_ablation.tex')

    for m in made:
        print(m)

if __name__ == '__main__':
    main()
