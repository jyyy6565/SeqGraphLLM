from __future__ import annotations
import glob, json, math, os, sqlite3, sys
from collections import defaultdict
import numpy as np
from scipy import stats as sps
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_common import GLM_DIR, CODE_DIR
sys.path.insert(0, os.path.join(CODE_DIR, 'analysis'))
from e2_vd_metrics import parse_pred
from e3_ti_metrics import grade
from e1_stats import holm

R = os.path.join(GLM_DIR, 'results'); RNG = np.random.default_rng(20260903)
CONDS = ['code', 'cfg', 'dfg', 'ast']; TI_CONDS = ['code', 'cfg', 'ddg', 'ast']
INVALID = 'No valid response after 1 attempt'

def mcnemar(a, b):
    keys = a.keys() & b.keys()
    x = sum(1 for k in keys if a[k] and not b[k]); y = sum(1 for k in keys if not a[k] and b[k])
    p = 1.0 if x + y == 0 else float(sps.binomtest(min(x, y), x + y, 0.5).pvalue)
    return p, x, y

def boot_ci(vals, n=2000, clusters=None):
    vals = np.asarray(vals, dtype=float)
    if clusters is None:
        idx = RNG.integers(0, len(vals), size=(n, len(vals)))
        m = vals[idx].mean(axis=1)
    else:
        cl = defaultdict(list)
        for v, c in zip(vals, clusters): cl[c].append(v)
        groups = [np.asarray(g) for g in cl.values()]; G = len(groups)
        m = np.empty(n)
        for i in range(n):
            pick = RNG.integers(0, G, size=G)
            cat = np.concatenate([groups[j] for j in pick]); m[i] = cat.mean()
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def vd_rows(db):
    conn = sqlite3.connect(db)
    rows = conn.execute('SELECT testcase_id, part, graph_format, is_vul, llm_answer, graph_kept_fraction, prompt_tokens, completion_tokens, reasoning_tokens_est, latency, finish_reason, raw_graph_tokens, graph_tokens FROM bigvul_glm_5_3').fetchall()
    conn.close(); return rows

def vd_metrics(rows):
    per = defaultdict(list); correct = defaultdict(dict)
    for tc, part, gf, truth, ans, kept, pt, ct, rt, lat, fin, raw, gt in rows:
        pred = parse_pred(ans)
        per[gf].append((str(tc), part, int(truth), pred, kept, pt or 0, ct or 0, rt or 0, lat or 0, fin, raw or 0, gt or 0))
        correct[gf][(str(tc), part)] = (pred is not None and pred == int(truth))
    out = {}
    for gf in CONDS:
        rs = per[gf]; n = len(rs)
        valid = [r for r in rs if r[3] is not None]
        tp = sum(1 for r in valid if r[2] == 1 and r[3] == 1); tn = sum(1 for r in valid if r[2] == 0 and r[3] == 0)
        fp = sum(1 for r in valid if r[2] == 0 and r[3] == 1); fn = sum(1 for r in valid if r[2] == 1 and r[3] == 0)
        acc_all = (tp + tn) / n; acc_valid = (tp + tn) / max(1, len(valid))
        prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn); f1 = 2 * prec * rec / max(1e-12, prec + rec)
        den = math.sqrt(max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))); mcc = (tp * tn - fp * fn) / den
        pair = defaultdict(dict)
        for r in rs: pair[r[0]][r[1]] = correct[gf][(r[0], r[1])]
        pairs = [p for p in pair.values() if len(p) == 2]
        pair_acc = sum(1 for p in pairs if p['before'] and p['after']) / max(1, len(pairs))
        item_correct = np.array([correct[gf][(r[0], r[1])] for r in rs], dtype=float)
        lo, hi = boot_ci(item_correct)
        pruned = [r for r in rs if r[4] < 1.0]
        kept_vals = np.array([r[4] for r in pruned]) if pruned else np.array([1.0])
        out[gf] = dict(n=n, n_pairs=len(pairs), invalid=n - len(valid), invalid_rate=(n - len(valid)) / n,
                       acc=acc_all, acc_valid=acc_valid, acc_ci=(lo, hi), prec=prec, rec=rec, f1=f1, mcc=mcc, pair_acc=pair_acc,
                       tp=tp, tn=tn, fp=fp, fn=fn, pred_pos_rate=(tp + fp) / max(1, len(valid)),
                       pruned_frac=len(pruned) / n, kept_median=float(np.median(kept_vals)), kept_p5=float(np.percentile(kept_vals, 5)),
                       avg_prompt_tok=np.mean([r[5] for r in rs]), avg_completion_tok=np.mean([r[6] for r in rs]),
                       avg_reasoning_tok=np.mean([r[7] for r in rs]), lat_p50=float(np.median([r[8] for r in rs])),
                       lat_p95=float(np.percentile([r[8] for r in rs], 95)), finish_length=sum(1 for r in rs if r[9] == 'length'),
                       avg_raw_graph_tok=np.mean([r[10] for r in rs]), avg_sent_graph_tok=np.mean([r[11] for r in rs]))
    tests = {}
    for gf in ('cfg', 'dfg', 'ast'):
        p, b, c = mcnemar(correct[gf], correct['code'])
        tests[gf] = dict(p=p, graph_right_code_wrong=b, graph_wrong_code_right=c, delta_pp=100 * (out[gf]['acc'] - out['code']['acc']))
    adj = holm({k: v['p'] for k, v in tests.items()})
    for k in tests: tests[k]['p_holm'] = adj[k]
    return out, tests, correct

def main_prefix_ids(rows):
    have = defaultdict(set)
    for r in rows: have[str(r[0])].add((r[1], r[2]))
    need = {(p, c) for p in ('before', 'after') for c in CONDS}
    comp = {tc for tc, s in have.items() if need <= s}
    order = [l.strip() for l in open(os.path.join(GLM_DIR, 'manifests', 'bigvul_main_order_seed20260903.txt')) if l.strip()]
    prefix = []
    for tid in order:
        if tid in comp: prefix.append(tid)
        else: break
    return prefix, comp

def ti_results(db):
    conn = sqlite3.connect(db)
    rows = conn.execute('SELECT dataset_file, file_path, class_name, function_name, variable_name, original_type, inferred_type, graph_type FROM type_inference WHERE seed=0').fetchall()
    req = conn.execute('SELECT graph_type, COUNT(*), SUM(ok), AVG(prompt_tokens), AVG(completion_tokens), AVG(reasoning_tokens_est), AVG(latency), SUM(finish_reason="length"), AVG(graph_kept_fraction<1.0), SUM(n_placeholders), SUM(n_answered) FROM ti_requests GROUP BY graph_type').fetchall()
    conn.close()
    per = {c: {} for c in TI_CONDS}
    for df, fp, cls, fn, var, orig, inf, gt in rows:
        key = (df, fp, cls or '', fn or '', var, orig)
        e, r, c = grade(orig, inf)
        per[gt][key] = dict(e=e, r=r, c=c, a=(inf not in (None, '', '-1')), file=(df, fp))
    common = set.intersection(*[set(per[c].keys()) for c in TI_CONDS])
    out = {}
    for c in TI_CONDS:
        d = [per[c][k] for k in common]
        ex = np.array([x['e'] for x in d], float); files = [x['file'] for x in d]
        out[c] = dict(n_vars=len(d), exact=ex.mean(), relaxed=np.mean([x['r'] for x in d]), compat=np.mean([x['c'] for x in d]),
                      answer_rate=np.mean([x['a'] for x in d]), exact_ci_cluster=boot_ci(ex, n=1000, clusters=files))
    for gt, n, ok, pt, ct, rt, lat, ln, pr, npl, nans in req:
        out[gt].update(n_req=n, ok=ok, avg_prompt_tok=pt, avg_completion_tok=ct, avg_reasoning_tok=rt, lat_mean=lat, finish_length=ln, pruned_frac=pr,
                       n_placeholders_total=npl, n_answered_total=nans)
    tests = {}
    for c in ('cfg', 'ddg', 'ast'):
        p, b, cc = mcnemar({k: per[c][k]['e'] for k in common}, {k: per['code'][k]['e'] for k in common})
        tests[c] = dict(p=p, graph_right_code_wrong=b, graph_wrong_code_right=cc, delta_pp=100 * (out[c]['exact'] - out['code']['exact']))
    adj = holm({k: v['p'] for k, v in tests.items()})
    for k in tests: tests[k]['p_holm'] = adj[k]
    return out, tests, len(common)

def ablation(rows32, rows1m):
    def by_id(rows):
        d = defaultdict(dict)
        for r in rows: d[str(r[0])][(r[1], r[2])] = r
        need = {(p, c) for p in ('before', 'after') for c in CONDS}
        return {k: v for k, v in d.items() if need <= set(v.keys())}
    a32, a1m = by_id(rows32), by_id(rows1m)
    ids = sorted(set(a32) & set(a1m))
    res = {'n_ids': len(ids), 'conds': {}, 'strata': {}}
    for gf in CONDS:
        c32 = {}; c1m = {}; pruned32 = {}
        for tid in ids:
            for part in ('before', 'after'):
                r32 = a32[tid][(part, gf)]; r1m = a1m[tid][(part, gf)]
                c32[(tid, part)] = parse_pred(r32[4]) == int(r32[3]); c1m[(tid, part)] = parse_pred(r1m[4]) == int(r1m[3])
                pruned32[(tid, part)] = r32[5] < 1.0
        p, b, c = mcnemar(c1m, c32)
        keys = list(c32.keys())
        res['conds'][gf] = dict(acc_32k=np.mean([c32[k] for k in keys]), acc_1m=np.mean([c1m[k] for k in keys]),
                                delta_pp=100 * (np.mean([c1m[k] for k in keys]) - np.mean([c32[k] for k in keys])), mcnemar_p=p, only_1m_right=b, only_32k_right=c,
                                n_items=len(keys), pruned_frac_32k=np.mean([pruned32[k] for k in keys]),
                                kept_median_32k_pruned=float(np.median([a32[k[0]][(k[1], gf)][5] for k in keys if pruned32[k]] or [1.0])),
                                avg_prompt_tok_32k=np.mean([a32[k[0]][(k[1], gf)][6] for k in keys]), avg_prompt_tok_1m=np.mean([a1m[k[0]][(k[1], gf)][6] for k in keys]),
                                lat_p50_32k=float(np.median([a32[k[0]][(k[1], gf)][9] for k in keys])), lat_p50_1m=float(np.median([a1m[k[0]][(k[1], gf)][9] for k in keys])),
                                pruned_1m_frac=np.mean([a1m[k[0]][(k[1], gf)][5] < 1.0 for k in keys]))
        for label, sel in (('pruned_at_32k', [k for k in keys if pruned32[k]]), ('not_pruned_at_32k', [k for k in keys if not pruned32[k]])):
            if not sel: continue
            pp, bb, cc = mcnemar({k: c1m[k] for k in sel}, {k: c32[k] for k in sel})
            res['strata'].setdefault(gf, {})[label] = dict(n=len(sel), acc_32k=np.mean([c32[k] for k in sel]), acc_1m=np.mean([c1m[k] for k in sel]), mcnemar_p=pp, only_1m_right=bb, only_32k_right=cc)
    gains = {}
    for win, src in (('32k', a32), ('1m', a1m)):
        cc = {gf: {(tid, part): parse_pred(src[tid][(part, gf)][4]) == int(src[tid][(part, gf)][3]) for tid in ids for part in ('before', 'after')} for gf in CONDS}
        gains[win] = {gf: dict(acc=np.mean(list(cc[gf].values())), delta_vs_code_pp=100 * (np.mean(list(cc[gf].values())) - np.mean(list(cc['code'].values()))), mcnemar_p=mcnemar(cc[gf], cc['code'])[0]) for gf in CONDS}
    res['graph_gain_by_window'] = gains
    return res

def cost():
    out = {}
    for f in sorted(glob.glob(os.path.join(GLM_DIR, 'ledgers', '*.jsonl'))):
        tag = os.path.basename(f).rsplit('_', 2)[0]
        d = out.setdefault(tag, dict(requests=0, ok=0, prompt=0, completion=0, total=0, cached=0, rate_limited=0, lat=[]))
        for line in open(f, encoding='utf-8'):
            r = json.loads(line)
            if r.get('dry_run'): continue
            d['requests'] += 1; d['ok'] += bool(r.get('ok')); d['prompt'] += r.get('prompt_tokens') or 0; d['completion'] += r.get('completion_tokens') or 0
            d['total'] += r.get('total_tokens') or 0; d['cached'] += r.get('cached_tokens') or 0; d['rate_limited'] += r.get('rate_limited') or 0; d['lat'].append(r.get('latency') or 0)
    for d in out.values():
        d['lat_p50'] = float(np.median(d['lat'])) if d['lat'] else 0; d['lat_p95'] = float(np.percentile(d['lat'], 95)) if d['lat'] else 0; del d['lat']
    return out

def f(x, nd=4): return f'{x:.{nd}f}'
def pct(x): return f'{100*x:.2f}%'

def main():
    rows32 = vd_rows(os.path.join(R, 'bigvul_glm-5.3_32k.db'))
    prefix, comp = main_prefix_ids(rows32)
    pset = set(prefix)
    vd, vd_tests, _ = vd_metrics([r for r in rows32 if str(r[0]) in pset])
    ti, ti_tests, n_common = ti_results(os.path.join(R, 'ti_glm-5.3_32k.db'))
    rows1m = vd_rows(os.path.join(R, 'bigvul_glm-5.3_1m.db')) if os.path.exists(os.path.join(R, 'bigvul_glm-5.3_1m.db')) else []
    abl = ablation(rows32, rows1m) if rows1m else None
    cst = cost()
    rep = dict(vd_prefix_ids=len(prefix), vd_complete_any=len(comp), vd=vd, vd_tests=vd_tests, ti=ti, ti_tests=ti_tests, ti_n_common_vars=n_common, ablation=abl, cost=cst)
    json.dump(rep, open(os.path.join(GLM_DIR, 'reports', 'glm53_results.json'), 'w'), indent=1, default=float)

    L = []
    L.append(f'### VD（Big-Vul，32K 同协议）— 主顺序完整前缀 {len(prefix)} 对 / {len(prefix)*2} 判定（另有 {len(comp)-len(prefix)} 个消融 ID 四条件齐全，不计入本表）\n')
    L.append('| 变体 | n | Accuracy [95% CI] | Precision | Recall | F1 | MCC | Pairwise Acc | 无效率 | 预测为正比例 | 被裁比例 | 被裁样本 kept 中位/5% |')
    L.append('|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for gf in CONDS:
        m = vd[gf]
        L.append(f"| {gf.upper() if gf!='code' else 'Code'} | {m['n']} | {f(m['acc'])} [{f(m['acc_ci'][0])}, {f(m['acc_ci'][1])}] | {f(m['prec'])} | {f(m['rec'])} | {f(m['f1'])} | {f(m['mcc'])} | {f(m['pair_acc'])} | {pct(m['invalid_rate'])} | {pct(m['pred_pos_rate'])} | {pct(m['pruned_frac'])} | {f(m['kept_median'],3)} / {f(m['kept_p5'],3)} |")
    L.append('\n| 对比 | Δacc (pp) | 图对·Code错 | 图错·Code对 | McNemar p | Holm p |')
    L.append('|---|---:|---:|---:|---:|---:|')
    for gf in ('cfg', 'dfg', 'ast'):
        t = vd_tests[gf]; L.append(f"| {gf.upper()} vs Code | {t['delta_pp']:+.2f} | {t['graph_right_code_wrong']} | {t['graph_wrong_code_right']} | {t['p']:.3g} | {t['p_holm']:.3g} |")
    L.append('\n| 变体 | 平均 prompt tok | 平均完整图 tok | 平均送入图 tok | 平均 completion tok | 平均思考 tok(est) | 延迟 p50 / p95 | finish=length |')
    L.append('|---|---:|---:|---:|---:|---:|---|---:|')
    for gf in CONDS:
        m = vd[gf]; L.append(f"| {gf} | {m['avg_prompt_tok']:.0f} | {m['avg_raw_graph_tok']:.0f} | {m['avg_sent_graph_tok']:.0f} | {m['avg_completion_tok']:.0f} | {m['avg_reasoning_tok']:.0f} | {m['lat_p50']:.1f}s / {m['lat_p95']:.1f}s | {m['finish_length']} |")

    L.append(f'\n### TI（ManyTypes4Py，32K 同协议）— 全部 2,262 文件，四条件共同变量 {n_common}\n')
    L.append('| 变体 | 变量数 | Exact [95% cluster CI] | Relaxed | Type-compat | Answer rate | 请求数 | 被裁比例 | 平均 prompt tok | 平均 completion tok | 平均思考 tok | finish=length |')
    L.append('|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for c in TI_CONDS:
        m = ti[c]; L.append(f"| {'Code' if c=='code' else c.upper()} | {m['n_vars']} | {f(m['exact'])} [{f(m['exact_ci_cluster'][0])}, {f(m['exact_ci_cluster'][1])}] | {f(m['relaxed'])} | {f(m['compat'])} | {f(m['answer_rate'])} | {m.get('n_req')} | {pct(m.get('pruned_frac') or 0)} | {m.get('avg_prompt_tok',0):.0f} | {m.get('avg_completion_tok',0):.0f} | {m.get('avg_reasoning_tok',0):.0f} | {m.get('finish_length')} |")
    L.append('\n| 对比（Exact） | Δ (pp) | 图对·Code错 | 图错·Code对 | McNemar p | Holm p |')
    L.append('|---|---:|---:|---:|---:|---:|')
    for c in ('cfg', 'ddg', 'ast'):
        t = ti_tests[c]; L.append(f"| {c.upper()} vs Code | {t['delta_pp']:+.2f} | {t['graph_right_code_wrong']} | {t['graph_wrong_code_right']} | {t['p']:.3g} | {t['p_holm']:.3g} |")

    if abl:
        L.append(f"\n### 上下文消融（同一批 {abl['n_ids']} 个嵌套 ID，1M vs 32K，四条件均齐全；每条件 {abl['n_ids']*2} 个配对 item）\n")
        L.append('| 变体 | Acc@32K | Acc@1M | Δwindow (pp) | 仅1M对 | 仅32K对 | McNemar p | 32K 被裁比例 | 32K 被裁 kept 中位 | 1M 被裁比例 | prompt tok 32K→1M | 延迟 p50 32K→1M |')
        L.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|')
        for gf in CONDS:
            m = abl['conds'][gf]; L.append(f"| {gf} | {f(m['acc_32k'])} | {f(m['acc_1m'])} | {m['delta_pp']:+.2f} | {m['only_1m_right']} | {m['only_32k_right']} | {m['mcnemar_p']:.3g} | {pct(m['pruned_frac_32k'])} | {f(m['kept_median_32k_pruned'],3)} | {pct(m['pruned_1m_frac'])} | {m['avg_prompt_tok_32k']:.0f}→{m['avg_prompt_tok_1m']:.0f} | {m['lat_p50_32k']:.1f}s→{m['lat_p50_1m']:.1f}s |")
        L.append('\n| 变体 | 分层 | n | Acc@32K | Acc@1M | 仅1M对 | 仅32K对 | McNemar p |')
        L.append('|---|---|---:|---:|---:|---:|---:|---:|')
        for gf in ('cfg', 'dfg', 'ast'):
            for lab, m in abl['strata'].get(gf, {}).items():
                L.append(f"| {gf} | {lab} | {m['n']} | {f(m['acc_32k'])} | {f(m['acc_1m'])} | {m['only_1m_right']} | {m['only_32k_right']} | {m['mcnemar_p']:.3g} |")
        L.append('\n| 窗口 | Code acc | CFG Δ vs Code (p) | DFG Δ vs Code (p) | AST Δ vs Code (p) |')
        L.append('|---|---:|---|---|---|')
        for win in ('32k', '1m'):
            g = abl['graph_gain_by_window'][win]
            L.append(f"| {win.upper()} | {f(g['code']['acc'])} | " + ' | '.join(f"{g[c]['delta_vs_code_pp']:+.2f} pp (p={g[c]['mcnemar_p']:.2g})" for c in ('cfg', 'dfg', 'ast')) + ' |')

    L.append('\n### 成本与吞吐（账本，按阶段）\n')
    L.append('| 账本 | 请求 | 成功 | prompt tok | completion tok | total tok | 缓存命中 tok | 限流重试 | 延迟 p50 / p95 |')
    L.append('|---|---:|---:|---:|---:|---:|---:|---:|---|')
    tot = dict(requests=0, ok=0, prompt=0, completion=0, total=0, cached=0, rate_limited=0)
    for tag, d in cst.items():
        for k in tot: tot[k] += d[k]
        L.append(f"| {tag} | {d['requests']} | {d['ok']} | {d['prompt']/1e6:.2f}M | {d['completion']/1e6:.3f}M | {d['total']/1e6:.2f}M | {d['cached']/1e6:.2f}M | {d['rate_limited']} | {d['lat_p50']:.1f}s / {d['lat_p95']:.1f}s |")
    L.append(f"| **合计** | {tot['requests']} | {tot['ok']} | {tot['prompt']/1e6:.2f}M | {tot['completion']/1e6:.3f}M | **{tot['total']/1e6:.2f}M** | {tot['cached']/1e6:.2f}M | {tot['rate_limited']} | |")
    md = '\n'.join(L)
    open(os.path.join(GLM_DIR, 'reports', 'glm53_results.md'), 'w').write(md)
    print(md)

if __name__ == '__main__':
    main()
