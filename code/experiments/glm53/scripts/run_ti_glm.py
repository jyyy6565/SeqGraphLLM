from __future__ import annotations
import argparse, asyncio, json, os, sqlite3, sys, time, statistics
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_common import (GLMClient, Ledger, AIMDController, DynamicSemaphore, load_api_key, count_tokens,
                        sha256, GLM_DIR, CODE_DIR, now_iso, MODEL_ID, unwrap_answer)
sys.path.insert(0, os.path.join(CODE_DIR, 'type_inference'))
os.environ.pop('SEQGRAPH_TOKENIZER', None)
import type_inference as ti

DATASET = os.path.join(CODE_DIR, 'dataset', 'manytypes4py')
GRAPH_FORMAT = 'GraphText-v2'
CONDS = ['code', 'cfg', 'ddg', 'ast']

_PROCS = {}

def _get_proc(cond, window, db):
    if cond not in _PROCS:
        gdir = None if cond == 'code' else os.path.join(DATASET, GRAPH_FORMAT)
        _PROCS[cond] = ti.TypeInferenceProcessor(api_key='x', model=MODEL_ID, api_base=None, graph_dir=gdir, graph_type=cond,
                                                 graph_format='Code' if cond == 'code' else GRAPH_FORMAT, db_path=db,
                                                 initialize_database=False, seed=0, max_model_len=window)
    return _PROCS[cond]

def _build_job(dataset_file, file_path, data, cond, window, db):
    p = _get_proc(cond, window, db)
    processed, placeholders = p.replace_types_with_placeholders(data)
    if not placeholders:
        return None
    code_graph = p.get_code_graph(dataset_file, file_path)
    if code_graph is None and cond != 'code':
        return None
    code_graph, ginfo = p.fit_code_graph(dataset_file, file_path, processed, placeholders, code_graph)
    prompt = p.create_prompt(file_path, processed, placeholders, code_graph)
    return placeholders, ginfo, prompt

def _worker_init():
    try:
        import ctypes, signal as _sig
        ctypes.CDLL('libc.so.6').prctl(1, _sig.SIGTERM)
    except Exception:
        pass

class Runner:
    def __init__(self, a):
        self.a = a
        self.client = GLMClient(load_api_key(), reasoning_effort=a.effort, temperature=a.temperature, top_p=a.top_p, timeout=a.timeout)
        self.ctl = AIMDController(start=a.start_concurrency, max_c=a.max_concurrency, min_c=a.min_concurrency, grow=a.grow,
                                  add=a.add_step, probe_every=a.probe_every, fixed=a.fixed_concurrency, tolerance=a.rl_tolerance)
        self.sem = DynamicSemaphore(self.ctl)
        os.makedirs(os.path.dirname(os.path.abspath(a.db)), exist_ok=True)
        self.procs = {}
        for c in CONDS:
            gdir = None if c == 'code' else os.path.join(DATASET, GRAPH_FORMAT)
            self.procs[c] = ti.TypeInferenceProcessor(api_key='x', model=MODEL_ID, api_base=None, graph_dir=gdir, graph_type=c,
                                                      graph_format='Code' if c == 'code' else GRAPH_FORMAT, db_path=a.db,
                                                      initialize_database=(c == 'code'), temperature=a.temperature,
                                                      top_p=a.top_p, seed=0, max_model_len=a.window)
        conn = ti.db_connect(a.db)
        conn.execute("CREATE TABLE IF NOT EXISTS ti_requests (dataset_file TEXT, file_path TEXT, graph_type TEXT, ts TEXT, ok INTEGER, "
                     "finish_reason TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, reasoning_tokens_est INTEGER, latency REAL, "
                     "graph_kept_fraction REAL, graph_tokens INTEGER, n_placeholders INTEGER, n_answered INTEGER, prompt_sha256 TEXT, "
                     "request_id TEXT, error TEXT, PRIMARY KEY (dataset_file, file_path, graph_type))")
        conn.commit()
        self.done = {(d, f, g) for d, f, g in conn.execute('SELECT dataset_file, file_path, graph_type FROM ti_requests WHERE ok=1')}
        conn.close()
        tag = f'ti_w{a.window}_{time.strftime("%Y%m%d_%H%M%S")}'
        self.ledger = Ledger(os.path.join(GLM_DIR, 'ledgers', f'{tag}.jsonl'))
        self.log_path = os.path.join(GLM_DIR, 'logs', f'{tag}.log')
        self.lat = []; self.n_done = 0; self.n_ok = 0; self.n_invalid = 0; self.n_len = 0; self.n_vars = 0; self.n_ans = 0; self.n_netfail = 0
        self.t0 = time.time(); self.deadline = self.t0 + a.deadline_min * 60 if a.deadline_min else None
        self.stop = False; self.db_lock = asyncio.Lock()
        self.pool = ProcessPoolExecutor(max_workers=a.build_workers, initializer=_worker_init)

    def log(self, m):
        line = f'[{time.strftime("%H:%M:%S")}] {m}'; print(line, flush=True)
        with open(self.log_path, 'a') as f: f.write(line + '\n')

    async def one(self, dataset_file, file_path, data, cond):
        key = (dataset_file, file_path, cond)
        if key in self.done:
            return
        p = self.procs[cond]
        built = await asyncio.get_running_loop().run_in_executor(self.pool, _build_job, dataset_file, file_path, data, cond,
                                                                 self.a.window, self.a.db)
        if built is None:
            return
        placeholders, ginfo, prompt = built
        msgs = [{'role': 'system', 'content': ti.TI_SYSTEM_PROMPT}, {'role': 'user', 'content': prompt}]
        psha = sha256(prompt)
        est = count_tokens(ti.TI_SYSTEM_PROMPT) + count_tokens(prompt)
        if self.a.dry_run:
            await self.ledger.write({'dry_run': True, 'file': file_path, 'cond': cond, 'prompt_tokens_est': est, **ginfo, 'ok': True,
                                     'n_placeholders': len(placeholders)})
            self.n_done += 1
            return
        async with self.sem:
            res = await self.client.chat(msgs, max_tokens=self.a.max_tokens, json_mode=True, on_rate_limit=self.ctl.on_rate_limit)
        inferred = ti.parse_type_response(unwrap_answer(res.content)) if (res.ok and res.content) else {}
        n_ans = sum(1 for ph, *_ in placeholders if inferred.get(ph, '-1') != '-1')
        result_ph = []
        for ph, orig, cls, fn, var, _ in placeholders:
            inf = inferred.get(ph, '-1')
            ic = p.is_type_correct(orig, inf) if inf != '-1' else -1
            result_ph.append((ph, orig, cls, fn, var, ic))
        best = {ph: inferred.get(ph, '-1') for ph, *_ in placeholders}
        p._last_graph_info = ginfo
        ok_resp = bool(res.ok and inferred)
        self.n_done += 1; self.n_vars += len(placeholders); self.n_ans += n_ans
        if ok_resp: self.n_ok += 1
        elif not res.ok: self.n_netfail += 1
        else: self.n_invalid += 1
        if res.ok and res.finish_reason == 'length': self.n_len += 1
        self.lat.append(res.latency); self.ctl.on_done(); await self.sem.poke()
        rec = {'ts': now_iso(), 'task': 'ti', 'dataset': 'manytypes4py', 'file': dataset_file, 'path': file_path, 'cond': cond,
               'window': self.a.window, 'model': MODEL_ID, 'reasoning_effort': self.a.effort, 'temperature': self.a.temperature,
               'max_tokens': self.a.max_tokens, 'prompt_sha256': psha, 'prompt_tokens_est': est, **ginfo,
               'n_placeholders': len(placeholders), 'n_answered': n_ans, 'ok': res.ok, 'http': res.http_status,
               'biz_code': res.biz_code, 'error': res.error, 'finish_reason': res.finish_reason, 'prompt_tokens': res.prompt_tokens,
               'completion_tokens': res.completion_tokens, 'total_tokens': res.total_tokens, 'cached_tokens': res.cached_tokens,
               'reasoning_tokens_est': count_tokens(res.reasoning or ''), 'latency': round(res.latency, 3), 'retries': res.retries,
               'rate_limited': res.rate_limited, 'request_id': res.request_id, 'concurrency': self.ctl.current,
               'content': res.content, 'reasoning': res.reasoning}
        await self.ledger.write(rec)
        if not res.ok:
            return
        async with self.db_lock:
            p.save_to_database(self.a.db, dataset_file, file_path, result_ph, best, cond, p.graph_format)
            conn = ti.db_connect(self.a.db)
            conn.execute('INSERT OR REPLACE INTO ti_requests VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                         (dataset_file, file_path, cond, rec['ts'], int(ok_resp), res.finish_reason, res.prompt_tokens,
                          res.completion_tokens, rec['reasoning_tokens_est'], res.latency, ginfo.get('graph_kept_fraction', 1.0),
                          ginfo.get('graph_tokens', 0), len(placeholders), n_ans, psha, res.request_id, res.error))
            conn.commit(); conn.close()
        if ok_resp: self.done.add(key)

    async def progress(self):
        last = 0
        while True:
            await asyncio.sleep(self.a.report_every)
            lat = sorted(self.lat[-500:]); p50 = lat[len(lat)//2] if lat else 0; p95 = lat[int(len(lat)*.95)] if lat else 0
            rate = (self.n_done - last) / self.a.report_every; last = self.n_done; t = self.ledger.totals
            self.log(f'done={self.n_done} ok={self.n_ok} invalid={self.n_invalid} netfail={self.n_netfail} len={self.n_len} vars={self.n_vars} answered={self.n_ans} '
                     f'conc={self.ctl.current} active={self.sem.active} rate={rate:.2f}/s p50={p50:.1f}s p95={p95:.1f}s '
                     f'rl={t["rate_limited"]} err={t["errors"]} tok: in={t["prompt_tokens"]/1e6:.2f}M out={t["completion_tokens"]/1e6:.3f}M '
                     f'total={t["total_tokens"]/1e6:.2f}M elapsed={(time.time()-self.t0)/60:.1f}min')
            if self.a.token_cap and t['total_tokens'] >= self.a.token_cap and not self.stop:
                self.log('TOKEN CAP reached → stop enqueue'); self.stop = True
            if self.deadline and time.time() >= self.deadline and not self.stop:
                self.log('DEADLINE reached → stop enqueue'); self.stop = True

    async def run(self):
        a = self.a
        order = json.load(open(a.order))['records']
        if a.max_files: order = order[:a.max_files]
        cache = {}
        self.log(f'start: window={a.window} effort={a.effort} T={a.temperature} max_tokens={a.max_tokens} files={len(order)} '
                 f'conds={a.conditions} already_done={len(self.done)} conc start={self.ctl.current} max={self.ctl.max_c} dry={a.dry_run}')
        prog = asyncio.create_task(self.progress()); pending = set()
        for r in order:
            if self.stop: break
            dataset_file = r['repo'] + '.json'
            if dataset_file not in cache:
                fp = os.path.join(DATASET, 'processed_projects_cleaned', dataset_file)
                try: cache[dataset_file] = json.load(open(fp, encoding='utf-8'))
                except Exception as e: self.log(f'读取失败 {fp}: {e}'); cache[dataset_file] = {}
            data = cache[dataset_file].get(r['file'])
            if data is None: self.log(f'缺 {dataset_file}[{r["file"]}]'); continue
            for c in a.conditions:
                if (dataset_file, r['file'], c) not in self.done:
                    pending.add(asyncio.create_task(self.one(dataset_file, r['file'], data, c)))
            while len(pending) >= max(2 * self.ctl.current, 64):
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for d in done:
                    if d.exception(): self.log(f'task error: {d.exception()!r}')
        if pending:
            done, _ = await asyncio.wait(pending)
            for d in done:
                if d.exception(): self.log(f'task error: {d.exception()!r}')
        prog.cancel(); t = self.ledger.totals
        self.log(f'FINISHED done={self.n_done} ok={self.n_ok} invalid={self.n_invalid} tokens={t["total_tokens"]} '
                 f'elapsed={(time.time()-self.t0)/60:.1f}min conc_history={[(round(x[0]-self.t0), x[1], x[2]) for x in self.ctl.history]}')
        json.dump({'finished': now_iso(), 'args': vars(a), 'totals': t, 'n_done': self.n_done, 'n_ok': self.n_ok, 'n_invalid': self.n_invalid,
                   'n_len': self.n_len, 'n_vars': self.n_vars, 'n_answered': self.n_ans, 'concurrency_history': self.ctl.history,
                   'latency_p50': statistics.median(self.lat) if self.lat else None},
                  open(self.log_path.replace('.log', '.summary.json'), 'w'), indent=1, default=str)
        self.ledger.close()
        self.pool.shutdown(wait=False, cancel_futures=True)

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', type=int, default=32768)
    ap.add_argument('--order', default=os.path.join(GLM_DIR, 'manifests', 'mt4py_order_seed20260905.json'))
    ap.add_argument('--db', required=True)
    ap.add_argument('--conditions', nargs='+', default=CONDS)
    ap.add_argument('--effort', default='low', choices=['low', 'high', 'max'])
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=1.0)
    ap.add_argument('--max-tokens', type=int, default=8192, help='含思考 token；TI 答案 JSON 本身可达 1–3K')
    ap.add_argument('--timeout', type=float, default=900)
    ap.add_argument('--start-concurrency', type=int, default=5, help='实测账号 glm-5.3 并发上限=5（2026-09-03）')
    ap.add_argument('--max-concurrency', type=int, default=6)
    ap.add_argument('--min-concurrency', type=int, default=3)
    ap.add_argument('--grow', type=float, default=1.2)
    ap.add_argument('--add-step', type=int, default=1)
    ap.add_argument('--probe-every', type=int, default=24)
    ap.add_argument('--rl-tolerance', type=float, default=0.02)
    ap.add_argument('--fixed-concurrency', action='store_true')
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--deadline-min', type=float, default=0)
    ap.add_argument('--token-cap', type=int, default=0)
    ap.add_argument('--report-every', type=int, default=30)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--build-workers', type=int, default=16)
    return ap.parse_args()

if __name__ == '__main__':
    asyncio.run(Runner(parse()).run())
