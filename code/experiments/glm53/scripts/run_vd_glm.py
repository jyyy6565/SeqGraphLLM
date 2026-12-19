from __future__ import annotations
import argparse, asyncio, json, os, sqlite3, sys, time, statistics
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glm_common import (GLMClient, Ledger, AIMDController, DynamicSemaphore, load_api_key, count_tokens,
                        sha256, GLM_DIR, now_iso, MODEL_ID, unwrap_answer)
import vd_prompts as vp

TABLE = 'bigvul_glm_5_3'
INVALID = 'No valid response after 1 attempt'
EXTRA_COLS = [('completion_tokens', 'INTEGER DEFAULT 0'), ('reasoning_tokens_est', 'INTEGER DEFAULT 0'),
              ('finish_reason', 'TEXT'), ('latency', 'REAL DEFAULT 0'), ('window', 'INTEGER'),
              ('request_id', 'TEXT'), ('prompt_sha256', 'TEXT'), ('raw_graph_tokens', 'INTEGER DEFAULT 0'),
              ('reasoning_effort', 'TEXT'), ('ts', 'TEXT')]

def db_connect(path):
    conn = sqlite3.connect(path, timeout=120)
    conn.execute('PRAGMA busy_timeout=120000'); conn.execute('PRAGMA journal_mode=WAL'); conn.execute('PRAGMA synchronous=NORMAL')
    return conn

def init_db(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = db_connect(path)
    conn.execute(f'''CREATE TABLE IF NOT EXISTS {TABLE}
        (testcase_id TEXT, part TEXT, graph_format TEXT, shot_number INTEGER, seed INTEGER,
         llm_answer TEXT, is_vul INTEGER, cwe_id TEXT, right INTEGER, truncation_rate REAL DEFAULT 0.0,
         graph_kept_fraction REAL DEFAULT 1.0, graph_tokens INTEGER DEFAULT 0, prompt_tokens INTEGER DEFAULT 0,
         PRIMARY KEY (testcase_id, part, graph_format, shot_number, seed))''')
    cols = {r[1] for r in conn.execute(f'PRAGMA table_info({TABLE})')}
    for c, t in EXTRA_COLS:
        if c not in cols:
            conn.execute(f'ALTER TABLE {TABLE} ADD COLUMN {c} {t}')
    conn.commit()
    return conn

def _build_job(tid, part, cond, window, budget_scale):
    msgs, info = vp.build_messages(tid, part, cond, window, budget_scale)
    raw = vp.raw_graph_tokens(tid, part, cond) if cond != 'code' else 0
    return msgs, info, raw

def existing_valid(conn):
    rows = conn.execute(f'SELECT testcase_id, part, graph_format, llm_answer FROM {TABLE}').fetchall()
    return {(str(t), p, g) for t, p, g, a in rows if a and a != INVALID and a != '-1'}

def _worker_init():
    try:
        import ctypes, signal as _sig
        ctypes.CDLL('libc.so.6').prctl(1, _sig.SIGTERM)
    except Exception:
        pass

class Runner:
    def __init__(self, args):
        self.args = args
        self.key = load_api_key()
        self.client = GLMClient(self.key, reasoning_effort=args.effort, temperature=args.temperature,
                                top_p=args.top_p, timeout=args.timeout)
        self.ctl = AIMDController(start=args.start_concurrency, max_c=args.max_concurrency, min_c=args.min_concurrency,
                                  grow=args.grow, add=args.add_step, probe_every=args.probe_every, fixed=args.fixed_concurrency,
                                  tolerance=args.rl_tolerance)
        self.sem = DynamicSemaphore(self.ctl)
        self.conn = init_db(args.db)
        self.done_keys = existing_valid(self.conn)
        tag = f'vd_w{args.window}_{time.strftime("%Y%m%d_%H%M%S")}'
        self.ledger = Ledger(os.path.join(GLM_DIR, 'ledgers', f'{tag}.jsonl'))
        self.log_path = os.path.join(GLM_DIR, 'logs', f'{tag}.log')
        self.latencies = []
        self.n_done = 0; self.n_ok = 0; self.n_invalid = 0; self.n_len = 0; self.n_overflow = 0; self.n_transport_fail = 0
        self.t_start = time.time()
        self.deadline = self.t_start + args.deadline_min * 60 if args.deadline_min else None
        self.stop_enqueue = False
        self.db_lock = asyncio.Lock()
        self.pool = ProcessPoolExecutor(max_workers=args.build_workers, initializer=_worker_init)

    def log(self, msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open(self.log_path, 'a') as f:
            f.write(line + '\n')

    def tokens_used(self):
        return self.ledger.totals['total_tokens']

    async def one(self, tid, part, cond):
        key = (str(tid), part, cond)
        if key in self.done_keys:
            return
        answer = vp.get_answer(tid, part)
        budget_scale = 1.0
        loop = asyncio.get_running_loop()
        msgs, info, raw_graph = await loop.run_in_executor(self.pool, _build_job, tid, part, cond, self.args.window, budget_scale)
        for attempt in range(3):
            async with self.sem:
                if self.args.dry_run:
                    res = None
                    break
                res = await self.client.chat(msgs, max_tokens=self.args.max_tokens, json_mode=True,
                                             on_rate_limit=self.ctl.on_rate_limit)
            if res.context_overflow and attempt < 2:
                budget_scale *= 0.8
                self.n_overflow += 1
                msgs, info, _ = await loop.run_in_executor(self.pool, _build_job, tid, part, cond, self.args.window, budget_scale)
                continue
            break
        prompt_sha = sha256('\n'.join(m['content'] for m in msgs))
        if self.args.dry_run:
            rec = {'ts': now_iso(), 'id': tid, 'part': part, 'cond': cond, 'window': self.args.window, 'dry_run': True,
                   'prompt_tokens_est': info['prompt_tokens_est'], 'graph_kept_fraction': info.get('graph_kept_fraction', 1.0),
                   'graph_tokens': info.get('graph_tokens', 0), 'raw_graph_tokens': raw_graph, 'prompt_sha256': prompt_sha, 'ok': True}
            await self.ledger.write(rec)
            self.n_done += 1
            return
        content = unwrap_answer(res.content) if (res.ok and res.content) else None
        fmt_ok, right = (False, False)
        if content:
            fmt_ok, right = vp.check_output_format_and_correctness(content, answer)
        if res.ok and res.finish_reason == 'length':
            self.n_len += 1
        if not res.ok:
            self.n_transport_fail += 1
        elif not (content and fmt_ok):
            self.n_invalid += 1
        else:
            self.n_ok += 1
        self.n_done += 1
        self.latencies.append(res.latency)
        self.ctl.on_done()
        await self.sem.poke()
        rec = {'ts': now_iso(), 'task': 'vd', 'dataset': 'bigvul', 'id': tid, 'part': part, 'cond': cond,
               'window': self.args.window, 'model': MODEL_ID, 'reasoning_effort': self.args.effort,
               'temperature': self.args.temperature, 'top_p': self.args.top_p, 'max_tokens': self.args.max_tokens,
               'prompt_sha256': prompt_sha, 'prompt_tokens_est': info['prompt_tokens_est'],
               'graph_kept_fraction': info.get('graph_kept_fraction', 1.0), 'graph_tokens': info.get('graph_tokens', 0),
               'raw_graph_tokens': raw_graph, 'budget_scale': budget_scale,
               'ok': res.ok, 'http': res.http_status, 'biz_code': res.biz_code, 'error': res.error,
               'finish_reason': res.finish_reason, 'prompt_tokens': res.prompt_tokens,
               'completion_tokens': res.completion_tokens, 'total_tokens': res.total_tokens,
               'cached_tokens': res.cached_tokens, 'reasoning_tokens_est': count_tokens(res.reasoning or ''),
               'latency': round(res.latency, 3), 'retries': res.retries, 'rate_limited': res.rate_limited,
               'request_id': res.request_id, 'concurrency': self.ctl.current,
               'content': res.content, 'reasoning': res.reasoning, 'format_ok': fmt_ok, 'right': right,
               'truth_is_vul': answer['is_vul']}
        await self.ledger.write(rec)
        if not res.ok:
            return
        async with self.db_lock:
            self.conn.execute(f'''REPLACE INTO {TABLE} (testcase_id, part, graph_format, shot_number, seed, llm_answer, is_vul, cwe_id,
                right, truncation_rate, graph_kept_fraction, graph_tokens, prompt_tokens, completion_tokens, reasoning_tokens_est,
                finish_reason, latency, window, request_id, prompt_sha256, raw_graph_tokens, reasoning_effort, ts)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (str(tid), part, cond, 0, 0, content if content else INVALID, 1 if answer['is_vul'] == '1' else 0,
                 answer['CWE_ID'], int(bool(content) and right), 0.0, info.get('graph_kept_fraction', 1.0),
                 info.get('graph_tokens', 0), res.prompt_tokens, res.completion_tokens, rec['reasoning_tokens_est'],
                 res.finish_reason, res.latency, self.args.window, res.request_id, prompt_sha, raw_graph,
                 self.args.effort, rec['ts']))
            self.conn.commit()
        if content and fmt_ok:
            self.done_keys.add(key)

    async def progress(self):
        last = 0
        while True:
            await asyncio.sleep(self.args.report_every)
            el = time.time() - self.t_start
            lat = sorted(self.latencies[-500:])
            p50 = lat[len(lat) // 2] if lat else 0; p95 = lat[int(len(lat) * 0.95)] if lat else 0
            rate = (self.n_done - last) / self.args.report_every; last = self.n_done
            t = self.ledger.totals
            self.log(f'done={self.n_done} ok={self.n_ok} invalid={self.n_invalid} netfail={self.n_transport_fail} len={self.n_len} overflow={self.n_overflow} '
                     f'conc={self.ctl.current} active={self.sem.active} rate={rate:.2f}/s '
                     f'p50={p50:.1f}s p95={p95:.1f}s rl={t["rate_limited"]} err={t["errors"]} '
                     f'tok: in={t["prompt_tokens"]/1e6:.2f}M out={t["completion_tokens"]/1e6:.3f}M total={t["total_tokens"]/1e6:.2f}M '
                     f'elapsed={el/60:.1f}min')
            if self.args.token_cap and self.tokens_used() >= self.args.token_cap and not self.stop_enqueue:
                self.log(f'TOKEN CAP {self.args.token_cap} reached → stop enqueue'); self.stop_enqueue = True
            if self.deadline and time.time() >= self.deadline and not self.stop_enqueue:
                self.log('DEADLINE reached → stop enqueue'); self.stop_enqueue = True

    async def run(self):
        a = self.args
        ids = [int(l) for l in open(a.order) if l.strip()]
        if a.max_ids:
            ids = ids[:a.max_ids]
        conds = a.conditions
        self.log(f'start: window={a.window} effort={a.effort} T={a.temperature} max_tokens={a.max_tokens} ids={len(ids)} '
                 f'conds={conds} already_done={len(self.done_keys)} conc start={self.ctl.current} max={self.ctl.max_c} '
                 f'fixed={a.fixed_concurrency} dry_run={a.dry_run}')
        prog = asyncio.create_task(self.progress())
        pending = set()
        for tid in ids:
            if self.stop_enqueue:
                break
            todo = [(tid, p, c) for p in ('before', 'after') for c in conds if (str(tid), p, c) not in self.done_keys]
            if not todo:
                continue
            for k in todo:
                pending.add(asyncio.create_task(self.one(*k)))
            while len(pending) >= max(2 * self.ctl.current, 64):
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for d in done:
                    if d.exception():
                        self.log(f'task error: {d.exception()!r}')
        if pending:
            done, _ = await asyncio.wait(pending)
            for d in done:
                if d.exception():
                    self.log(f'task error: {d.exception()!r}')
        prog.cancel()
        t = self.ledger.totals
        self.log(f'FINISHED done={self.n_done} ok={self.n_ok} invalid={self.n_invalid} tokens={t["total_tokens"]} '
                 f'elapsed={(time.time()-self.t_start)/60:.1f}min conc_history={[(round(x[0]-self.t_start), x[1], x[2]) for x in self.ctl.history]}')
        json.dump({'finished': now_iso(), 'args': vars(a), 'totals': t, 'n_done': self.n_done, 'n_ok': self.n_ok,
                   'n_invalid': self.n_invalid, 'n_len': self.n_len, 'n_overflow': self.n_overflow,
                   'concurrency_history': self.ctl.history,
                   'latency_p50': statistics.median(self.latencies) if self.latencies else None,
                   'latency_p95': sorted(self.latencies)[int(len(self.latencies) * 0.95)] if self.latencies else None},
                  open(self.log_path.replace('.log', '.summary.json'), 'w'), indent=1, default=str)
        self.ledger.close()
        self.pool.shutdown(wait=False, cancel_futures=True)

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', type=int, required=True, help='32768（主实验）或 1000000（消融）')
    ap.add_argument('--order', required=True, help='冻结顺序 ID 文件')
    ap.add_argument('--db', required=True)
    ap.add_argument('--conditions', nargs='+', default=['code', 'cfg', 'dfg', 'ast'])
    ap.add_argument('--effort', default='low', choices=['low', 'high', 'max'])
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=1.0)
    ap.add_argument('--max-tokens', type=int, default=4096, help='含思考 token 的输出上限（探测：max_tokens 包含 reasoning）')
    ap.add_argument('--timeout', type=float, default=900)
    ap.add_argument('--start-concurrency', type=int, default=5, help='实测账号 glm-5.3 并发上限=5（2026-09-03）')
    ap.add_argument('--max-concurrency', type=int, default=6)
    ap.add_argument('--min-concurrency', type=int, default=3)
    ap.add_argument('--grow', type=float, default=1.2, help='探测阶段每窗口无限流则并发乘以该系数')
    ap.add_argument('--add-step', type=int, default=1)
    ap.add_argument('--probe-every', type=int, default=24, help='每完成多少条请求评估一次并发')
    ap.add_argument('--rl-tolerance', type=float, default=0.02)
    ap.add_argument('--fixed-concurrency', action='store_true')
    ap.add_argument('--max-ids', type=int, default=0)
    ap.add_argument('--deadline-min', type=float, default=0)
    ap.add_argument('--token-cap', type=int, default=0, help='本次运行 total_tokens 上限，到达后停止入队')
    ap.add_argument('--report-every', type=int, default=30)
    ap.add_argument('--dry-run', action='store_true', help='只拼 prompt、写账本，不调 API')
    ap.add_argument('--build-workers', type=int, default=32, help='prompt 构建（budget-fit 裁图）进程池大小')
    return ap.parse_args()

if __name__ == '__main__':
    asyncio.run(Runner(parse()).run())
