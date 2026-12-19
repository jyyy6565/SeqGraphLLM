from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from openai import AsyncOpenAI, APIStatusError, APIConnectionError, APITimeoutError, RateLimitError
import httpx

import tiktoken

HERE = os.path.dirname(os.path.abspath(__file__))
GLM_DIR = os.path.dirname(HERE)
CODE_DIR = os.path.dirname(os.path.dirname(GLM_DIR))
REPO_DIR = os.path.dirname(CODE_DIR)
BASE_URL = 'https://open.bigmodel.cn/api/paas/v4/'
for _v in ('no_proxy', 'NO_PROXY'):
    _cur = os.environ.get(_v, '')
    if 'bigmodel.cn' not in _cur:
        os.environ[_v] = (_cur + ',' if _cur else '') + 'open.bigmodel.cn,.bigmodel.cn'
MODEL_ID = 'glm-5.3'

_ENC = tiktoken.get_encoding('cl100k_base')

def count_tokens(text: str) -> int:
    return len(_ENC.encode(text or '', disallowed_special=()))

def sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def load_api_key() -> str:
    for var in ('ZHIPU_API_KEY', 'GLM_API_KEY'):
        if os.environ.get(var):
            return os.environ[var].strip()
    raise SystemExit('Missing API key: set ZHIPU_API_KEY or GLM_API_KEY')

RETRYABLE_BIZ_CODES = {'1302', '1305', '1303', '1304'}
CONTEXT_OVERFLOW_MARKERS = ('too long', '过长', 'context length', 'max_tokens', 'exceed', '超过', '1261', '1214')

@dataclass
class GLMResult:
    ok: bool
    content: Optional[str] = None
    reasoning: Optional[str] = None
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    request_id: Optional[str] = None
    http_status: Optional[int] = None
    biz_code: Optional[str] = None
    error: Optional[str] = None
    latency: float = 0.0
    retries: int = 0
    rate_limited: int = 0
    context_overflow: bool = False
    raw: Optional[dict] = None

def _biz_code(err: Exception) -> Optional[str]:
    body = getattr(err, 'body', None)
    if isinstance(body, dict):
        e = body.get('error', body)
        if isinstance(e, dict) and e.get('code') is not None:
            return str(e.get('code'))
    m = re.search(r'"code"\s*:\s*"?(\d{3,4})"?', str(err))
    return m.group(1) if m else None

class GLMClient:
    def __init__(self, api_key: str, model: str = MODEL_ID, reasoning_effort: str = 'low',
                 temperature: float = 0.0, top_p: float = 1.0, timeout: float = 900.0,
                 max_retries: int = 12):
        tmo = httpx.Timeout(timeout, connect=15.0, pool=30.0)
        self.clients = [AsyncOpenAI(api_key=api_key, base_url=BASE_URL, timeout=tmo, max_retries=0)]
        proxy = os.environ.get('GLM_FALLBACK_PROXY', 'http://127.0.0.1:27890')
        if proxy:
            try:
                self.clients.append(AsyncOpenAI(api_key=api_key, base_url=BASE_URL, timeout=tmo, max_retries=0,
                                                http_client=httpx.AsyncClient(proxy=proxy, timeout=tmo)))
            except Exception:
                pass
        self.route = 0
        self.client = self.clients[0]
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.top_p = top_p
        self.max_retries = max_retries

    def request_params(self, max_tokens: int, json_mode: bool = True) -> dict:
        p = dict(model=self.model, max_tokens=max_tokens, temperature=self.temperature, top_p=self.top_p,
                 extra_body={'thinking': {'type': 'enabled'}, 'reasoning_effort': self.reasoning_effort})
        if json_mode:
            p['response_format'] = {'type': 'json_object'}
        return p

    async def chat(self, messages: list[dict], max_tokens: int, json_mode: bool = True,
                   on_rate_limit=None) -> GLMResult:
        res = GLMResult(ok=False)
        t0 = time.time()
        attempt = 0
        while True:
            client = self.clients[self.route % len(self.clients)]
            try:
                resp = await client.chat.completions.with_raw_response.create(
                    messages=messages, **self.request_params(max_tokens, json_mode))
                res.request_id = resp.headers.get('x-request-id') or resp.headers.get('request-id')
                res.http_status = resp.status_code
                comp = resp.parse()
                choice = comp.choices[0]
                msg = choice.message
                res.content = msg.content
                extra = getattr(msg, 'model_extra', None) or {}
                res.reasoning = extra.get('reasoning_content') or getattr(msg, 'reasoning_content', None)
                res.finish_reason = choice.finish_reason
                u = comp.usage
                if u is not None:
                    res.prompt_tokens = u.prompt_tokens or 0
                    res.completion_tokens = u.completion_tokens or 0
                    res.total_tokens = u.total_tokens or 0
                    ptd = getattr(u, 'prompt_tokens_details', None)
                    res.cached_tokens = (getattr(ptd, 'cached_tokens', 0) or 0) if ptd else 0
                res.raw = json.loads(comp.model_dump_json())
                res.ok = True
                break
            except (RateLimitError, APIStatusError) as e:
                code = _biz_code(e)
                res.http_status = getattr(e, 'status_code', None)
                res.biz_code = code
                res.error = str(e)[:500]
                msg_l = str(e).lower()
                if any(m in msg_l for m in CONTEXT_OVERFLOW_MARKERS) and res.http_status == 400:
                    res.context_overflow = True
                    break
                is_rl = isinstance(e, RateLimitError) or res.http_status == 429 or code in RETRYABLE_BIZ_CODES
                is_5xx = res.http_status is not None and res.http_status >= 500
                if res.http_status == 401 and attempt < 2:
                    is_5xx = True
                if is_rl:
                    res.rate_limited += 1
                    if on_rate_limit:
                        on_rate_limit(code)
                if not (is_rl or is_5xx) or attempt >= self.max_retries:
                    break
                attempt += 1
                await asyncio.sleep(min(60.0, (2 ** attempt) * 0.5 + (0.1 * attempt)))
            except (APIConnectionError, APITimeoutError, asyncio.TimeoutError) as e:
                res.error = f'{type(e).__name__}: {str(e)[:300]} (route={self.route % len(self.clients)})'
                if attempt >= self.max_retries:
                    break
                attempt += 1
                if len(self.clients) > 1:
                    self.route += 1
                await asyncio.sleep(2.0)
            except Exception as e:
                res.error = f'{type(e).__name__}: {str(e)[:300]}'
                break
        res.retries = attempt
        res.latency = time.time() - t0
        return res

class Ledger:

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self._f = open(path, 'a', encoding='utf-8')
        self._lock = asyncio.Lock()
        self.totals = {'requests': 0, 'ok': 0, 'prompt_tokens': 0, 'completion_tokens': 0,
                       'total_tokens': 0, 'rate_limited': 0, 'errors': 0}

    async def write(self, record: dict):
        async with self._lock:
            self._f.write(json.dumps(record, ensure_ascii=False) + '\n')
            self._f.flush()
            t = self.totals
            t['requests'] += 1
            t['ok'] += 1 if record.get('ok') else 0
            t['errors'] += 0 if record.get('ok') else 1
            t['prompt_tokens'] += record.get('prompt_tokens') or 0
            t['completion_tokens'] += record.get('completion_tokens') or 0
            t['total_tokens'] += record.get('total_tokens') or 0
            t['rate_limited'] += record.get('rate_limited') or 0

    def close(self):
        self._f.close()

def ledger_totals(paths: list[str]) -> dict:
    tot = {'requests': 0, 'ok': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tot['requests'] += 1
                tot['ok'] += 1 if r.get('ok') else 0
                for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    tot[k] += r.get(k) or 0
    return tot

@dataclass
class AIMDController:
    start: int = 16
    min_c: int = 2
    max_c: int = 512
    grow: float = 2.0
    add: int = 8
    shrink: float = 0.7
    probe_every: int = 24
    tolerance: float = 0.02
    cooldown: float = 20.0
    fixed: bool = False
    current: int = field(init=False)
    _window_done: int = field(default=0, init=False)
    _window_rl: int = field(default=0, init=False)
    _saw_rl: bool = field(default=False, init=False)
    _cool_until: float = field(default=0.0, init=False)
    history: list = field(default_factory=list, init=False)

    def __post_init__(self):
        self.current = max(self.min_c, min(self.start, self.max_c))
        self.history.append((time.time(), self.current, 'start'))

    def on_rate_limit(self, code=None):
        self._window_rl += 1
        self._saw_rl = True
        if self.fixed:
            return
        now = time.time()
        if now >= self._cool_until:
            new = max(self.min_c, int(self.current * self.shrink))
            if new != self.current:
                self.current = new
                self.history.append((now, new, f'shrink(code={code})'))
            self._cool_until = now + self.cooldown
            self._window_done = 0
            self._window_rl = 0

    def on_done(self):
        self._window_done += 1
        if self.fixed or self._window_done < self.probe_every:
            return
        now = time.time()
        if now < self._cool_until:
            return
        rl_frac = self._window_rl / max(1, self._window_done)
        if rl_frac <= self.tolerance:
            new = int(self.current * self.grow) if not self._saw_rl else self.current + self.add
            new = min(self.max_c, new)
            if new != self.current:
                self.current = new
                self.history.append((now, new, 'grow' if not self._saw_rl else 'add'))
        self._window_done = 0
        self._window_rl = 0

class DynamicSemaphore:

    def __init__(self, controller: AIMDController):
        self.ctl = controller
        self._active = 0
        self._cond = asyncio.Condition()

    async def __aenter__(self):
        async with self._cond:
            while self._active >= self.ctl.current:
                await self._cond.wait()
            self._active += 1

    async def __aexit__(self, *exc):
        async with self._cond:
            self._active -= 1
            self._cond.notify_all()

    async def poke(self):
        async with self._cond:
            self._cond.notify_all()

    @property
    def active(self):
        return self._active

def now_iso() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')

def unwrap_answer(content):
    if not isinstance(content, str):
        return content
    t = content.strip()
    try:
        obj = json.loads(t)
    except Exception:
        return content
    depth = 0
    while isinstance(obj, dict) and len(obj) == 1 and 'answer' in obj and depth < 3:
        inner = obj['answer']
        depth += 1
        if isinstance(inner, str):
            try:
                obj = json.loads(inner)
            except Exception:
                return inner
        else:
            obj = inner
    return json.dumps(obj, ensure_ascii=False) if depth else content
