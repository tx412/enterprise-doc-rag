# -*- coding: utf-8 -*-
"""两级缓存：进程内存 L1 + Redis L2，磁盘 JSON 作为冷数据层 L3。

为什么不能只用内存（数据来自 rag_eval_redis_cache.py 实测，这里只写口径）：
  1) 内存跟着进程死。uvicorn --reload 改一行代码、机器重启、进程被回收，
     OCR 页缓存就整块丢，下一份扫描件要重付近 8.7 s/页（中位）的推理。Redis 活着就还在。
  2) 内存不跨进程。多开一个 worker 就是两份互不相见的缓存：命中率被摊薄，
     而且 hits/misses、分段耗时各算各的，前端聚合出来的 p50/p95 是单进程的假数字。
  3) 内存/磁盘都没有 O(1) 的「多少条、多少字节」。磁盘版靠 listdir + getsize 现数，
     条目 10 -> 4000 时这一句从 0.241 ms 涨到 383.526 ms，而它原本写在
     「每落一页缓存」的路径上（旧 main.py:370）。Redis 侧 DBSIZE / INFO 恒为 O(1)：4000 键 0.229 ms。

诚实口径：单次 GET 的延迟 Redis（0.104 ms）并不比本地磁盘（0.082 ms）快，
本层换来的是「跨进程共享 + 重启不丢 + 元数据 O(1)」，不是「比磁盘更快」。

红线：缓存是加速器，不是数据源。Redis 连不上 / 超时 / 序列化失败，
一律降级走磁盘并隔 PROBE_INTERVAL 秒重试探测，绝不让上传或问答接口因为缓存报错。
"""

import asyncio
import json
import os
import threading
import time
from collections import OrderedDict

REDIS_ENABLED = os.environ.get("RAG_REDIS", "on").strip().lower() != "off"
REDIS_URL = os.environ.get("RAG_REDIS_URL", "redis://127.0.0.1:6379/0")
REDIS_PREFIX = os.environ.get("RAG_REDIS_PREFIX", "rag")
# 页缓存/答案缓存的键都由内容派生（同输入必同输出），所以不设 TTL，
# 交给服务端 allkeys-lru 淘汰；统计类键带 TTL，防止长期堆积。
OCR_TTL = int(os.environ.get("RAG_REDIS_OCR_TTL", "0"))          # 0 = 不过期
ANSWER_TTL = int(os.environ.get("RAG_REDIS_ANSWER_TTL", "3600"))  # 答案要跟模型走，必须过期
STATS_TTL = int(os.environ.get("RAG_REDIS_STATS_TTL", "86400"))
DAY_TTL = int(os.environ.get("RAG_REDIS_DAY_TTL", "93600"))  # 演示额度按天：26 小时缓冲，避免跨月时区抖动
REDIS_TIMEOUT = float(os.environ.get("RAG_REDIS_TIMEOUT", "0.25"))
PROBE_INTERVAL = float(os.environ.get("RAG_REDIS_PROBE", "30"))
L1_MAX = int(os.environ.get("RAG_CACHE_L1_MAX", "512"))
L1_ANSWER_MAX = int(os.environ.get("RAG_CACHE_L1_ANSWER_MAX", "128"))


def _pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))], 3)


class BoundedLRU(object):
    """有界进程内 LRU。无界 dict 就是内存泄漏：扫描件一页约 4 KB，不设上限迟早吃掉几百 MB。"""

    def __init__(self, cap):
        self.cap = max(1, int(cap))
        self.d = OrderedDict()
        self.lock = threading.Lock()
        self.hits = 0

    def get(self, k):
        with self.lock:
            if k not in self.d:
                return None
            self.d.move_to_end(k)
            self.hits += 1
            return self.d[k]

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.cap:
                self.d.popitem(last=False)

    def clear(self):
        with self.lock:
            self.d.clear()

    def snapshot(self):
        with self.lock:
            return {"entries": len(self.d), "cap": self.cap, "hits": self.hits}


class CacheStore(object):
    """L1(内存) + L2(Redis)。所有 Redis 异常都被吞掉并降级，调用方只会看到 None。"""

    def __init__(self):
        self.pages = BoundedLRU(L1_MAX)
        self.answers = BoundedLRU(L1_ANSWER_MAX)
        self.r = None
        self.state = "disabled" if not REDIS_ENABLED else "unprobed"
        self.err = ""
        self.server_version = ""
        self.url = REDIS_URL
        self._last_probe = 0.0
        self._lock = threading.Lock()
        self.ns = {"page": REDIS_PREFIX + ":ocr:", "ans": REDIS_PREFIX + ":ans:",
                   "counters": REDIS_PREFIX + ":counters", "timing": REDIS_PREFIX + ":timing",
                   "state": REDIS_PREFIX + ":state",
                    "demo": REDIS_PREFIX + ":demo_chats:"}
        self._local_counters = {"hits": 0, "misses": 0, "saved_ms": 0.0, "fetch_ms": 0.0,
                                "ans_hits": 0, "ans_misses": 0, "ans_saved_ms": 0.0,
                                "ans_l1": 0, "ans_l2": 0}
        self._local_timing = []
        self._timings = 0
        self._timeouts = 0
        self._offloads = 0        # 从事件循环挪到线程里执行的次数
        self._offload_ms = 0.0    # 这些调用在线程池里累计花了多久

    # ── 连接：惰性 + 失败退避 + 永不抛异常 ─────────────────────────────
    def client(self):
        if not REDIS_ENABLED:
            return None
        if self.r is not None:
            return self.r
        now = time.time()
        if now - self._last_probe < PROBE_INTERVAL:
            return None
        with self._lock:
            if self.r is not None:
                return self.r
            self._last_probe = now
            try:
                import redis
                c = redis.Redis.from_url(REDIS_URL,
                                         socket_connect_timeout=min(1.0, max(0.05, REDIS_TIMEOUT * 4)),
                                         socket_timeout=REDIS_TIMEOUT, decode_responses=False,
                                         protocol=2)   # redis-py 8 默认 RESP3；Windows 版 redis 5 不认 HELLO
                info = c.info("server")
                c.ping()
                self.r = c
                self.server_version = str(info.get("redis_version", ""))
                self.state = "up"
                self.err = ""
            except Exception as e:
                self.r = None
                self.state = "down"
                self.err = (type(e).__name__ + ": " + str(e).strip())[:180]
            return self.r

    def _fail(self, e, op):
        self.r = None
        self.state = "down"
        self.err = ("[%s] %s: %s" % (op, type(e).__name__, str(e).strip()))[:180]
        self._last_probe = time.time()
        return None

    # ── 页缓存（OCR 结果，键 = 页图内容 hash）────────────────────────
    def page_get(self, key):
        v = self.pages.get(key)
        if v is not None:
            return v, "L1"
        c = self.client()
        if c is None:
            return None, None
        try:
            raw = c.get(self.ns["page"] + key)
        except Exception as e:
            return self._fail(e, "page_get"), None
        if raw is None:
            return None, None
        try:
            v = json.loads(raw)
        except Exception as e:
            return self._fail(e, "page_get_json"), None
        self.pages.put(key, v)
        return v, "L2"

    def page_put(self, key, value):
        self.pages.put(key, value)
        c = self.client()
        if c is None:
            return False
        try:
            if OCR_TTL > 0:
                c.set(self.ns["page"] + key, json.dumps(value, ensure_ascii=False), ex=OCR_TTL)
            else:
                c.set(self.ns["page"] + key, json.dumps(value, ensure_ascii=False))
            return True
        except Exception as e:
            self._fail(e, "page_put")
            return False

    # ── 答案缓存（同一 collection + 同一问句 + 同一 k 的完整结果）───────
    def answer_get(self, key):
        v = self.answers.get(key)
        if v is not None:
            return v, "L1"
        c = self.client()
        if c is None:
            return None, None
        try:
            raw = c.get(self.ns["ans"] + key)
        except Exception as e:
            return self._fail(e, "ans_get"), None
        if raw is None:
            return None, None
        try:
            v = json.loads(raw)
        except Exception as e:
            return self._fail(e, "ans_get_json"), None
        self.answers.put(key, v)
        return v, "L2"

    def answer_put(self, key, value):
        self.answers.put(key, value)
        c = self.client()
        if c is None:
            return False
        try:
            c.set(self.ns["ans"] + key, json.dumps(value, ensure_ascii=False), ex=ANSWER_TTL)
            return True
        except Exception as e:
            self._fail(e, "ans_put")
            return False

    # ── 按天计数（公网演示额度）：重启/多进程都要仍然算数 ────────────────
    def day_incr(self, day, ttl_s=None):
        """给 demo_chats:{day} 原子 +1 并返回新值；Redis 不可用返回 None，调用方自行退回进程内计数。"""
        c = self.client()
        if c is None:
            return None
        key = self.ns["demo"] + day
        try:
            n = int(c.incr(key))
            if n == 1:
                # 只在当天首次写入时设 TTL。EXPIRE 的 NX 选项要 Redis>=7，这里靠 incr 返回值判首写，兼容 5.x
                c.expire(key, ttl_s or DAY_TTL)
            return n
        except Exception as e:
            self._fail(e, "day_incr")
            return None

    def day_peek(self, day):
        """只读当天计数，不占用额度。"""
        c = self.client()
        if c is None:
            return None
        try:
            raw = c.get(self.ns["demo"] + day)
            return int(raw) if raw is not None else 0
        except Exception as e:
            self._fail(e, "day_peek")
            return None

    # ── 计数器：跨进程聚合，不再各算各的 ────────────────────────────
    def counters_reset(self):
        self._local_counters = {"hits": 0, "misses": 0, "saved_ms": 0.0, "fetch_ms": 0.0,
                                "ans_hits": 0, "ans_misses": 0, "ans_saved_ms": 0.0,
                                "ans_l1": 0, "ans_l2": 0}
        c = self.client()
        if c is None:
            return
        try:
            c.delete(self.ns["counters"])
        except Exception as e:
            self._fail(e, "counters_reset")

    def counters_add(self, field, delta):
        if field in self._local_counters:
            self._local_counters[field] = self._local_counters[field] + delta
        c = self.client()
        if c is None:
            return
        try:
            # HINCRBY + EXPIRE 合成一次 pipeline：原本是 2 个 RTT，OCR 每命中一页要打 3 个字段 = 6 次往返
            p = c.pipeline(transaction=False)
            if isinstance(delta, float):
                p.hincrbyfloat(self.ns["counters"], field, delta)
            else:
                p.hincrby(self.ns["counters"], field, int(delta))
            p.expire(self.ns["counters"], STATS_TTL)
            p.execute()
        except Exception as e:
            self._fail(e, "counters_add")

    def counters_read(self):
        c = self.client()
        if c is not None:
            try:
                h = c.hgetall(self.ns["counters"]) or {}
                out = {}
                for k, v in h.items():
                    k = k.decode("utf-8") if isinstance(k, bytes) else k
                    v = v.decode("utf-8") if isinstance(v, bytes) else v
                    out[k] = float(v)
                for k in ("hits", "misses", "ans_hits", "ans_misses", "ans_l1", "ans_l2"):
                    out[k] = int(out.get(k, 0))
                for k in ("saved_ms", "fetch_ms", "ans_saved_ms"):
                    out[k] = round(float(out.get(k, 0.0)), 1)
                return out
            except Exception as e:
                self._fail(e, "counters_read")
        out = dict(self._local_counters)
        out["hits"] = int(out.get("hits", 0))
        out["misses"] = int(out.get("misses", 0))
        return {k: (round(v, 1) if k.endswith("_ms") else v) for k, v in out.items()}

    # ── 分段耗时日志：Redis LIST，多 worker 汇总 + 重启后仍算得出 p50/p95 ───
    def timing_append(self, row, cap):
        c = self.client()
        if c is not None:
            try:
                p = c.pipeline(transaction=False)
                p.lpush(self.ns["timing"], json.dumps(row, ensure_ascii=False))
                p.ltrim(self.ns["timing"], 0, max(0, cap - 1))
                p.expire(self.ns["timing"], STATS_TTL)
                p.execute()
                return True
            except Exception as e:
                self._fail(e, "timing_append")
        self._local_timing.insert(0, row)
        del self._local_timing[cap:]
        return False

    def timing_rows(self, cap):
        c = self.client()
        if c is not None:
            try:
                raws = c.lrange(self.ns["timing"], 0, cap - 1)
                rows = []
                for x in raws:
                    try:
                        rows.append(json.loads(x))
                    except Exception:
                        pass
                return rows
            except Exception as e:
                self._fail(e, "timing_rows")
        return list(self._local_timing[:cap])

    def timing_len(self):
        c = self.client()
        if c is not None:
            try:
                return int(c.llen(self.ns["timing"]))
            except Exception as e:
                self._fail(e, "timing_len")
        return len(self._local_timing)

    # ── 异步入口：把同步 Redis 调用挪出事件循环 ──────────────────────
    # 为什么必须有：redis-py 用的是同步客户端，在协程里直接调 = 占住事件循环，
    # 最坏一阻塞就是 socket_timeout 的 250 ms。改前实测：16 并发狂打 /api/health
    # （每请求 3 个 Redis 往返 + 1 次缓存目录遍历）客户端 p50=185.8 ms、
    # loop_lag max=98.2 ms。卸载到线程池后 Redis 该花的钱照花，但不再拖累别的请求。
    async def _ao(self, fn, *args, **kw):
        self._offloads += 1
        t0 = time.perf_counter()
        try:
            return await asyncio.to_thread(fn, *args, **kw)
        finally:
            self._offload_ms += (time.perf_counter() - t0) * 1000.0

    async def apage_get(self, key):
        return await self._ao(self.page_get, key)

    async def apage_put(self, key, value):
        return await self._ao(self.page_put, key, value)

    async def aanswer_get(self, key):
        return await self._ao(self.answer_get, key)

    async def aanswer_put(self, key, value):
        return await self._ao(self.answer_put, key, value)

    async def acounters_read(self):
        return await self._ao(self.counters_read)

    async def aday_incr(self, day, ttl_s=None):
        return await self._ao(self.day_incr, day, ttl_s)

    async def aday_peek(self, day):
        return await self._ao(self.day_peek, day)

    async def acounters_add(self, field, delta):
        return await self._ao(self.counters_add, field, delta)

    async def atiming_append(self, row, cap):
        return await self._ao(self.timing_append, row, cap)

    async def atiming_rows(self, cap):
        return await self._ao(self.timing_rows, cap)

    async def atiming_len(self):
        return await self._ao(self.timing_len)

    async def asnapshot(self):
        return await self._ao(self.snapshot)

    # ── 元数据快照（给 /api/health 和前端显示）───────────────────────
    def snapshot(self):
        out = {"enabled": bool(REDIS_ENABLED), "url": REDIS_URL, "prefix": REDIS_PREFIX,
               "state": self.state, "err": self.err, "version": self.server_version,
               "timeout_ms": round(REDIS_TIMEOUT * 1000.0, 1),
               "l1_pages": self.pages.snapshot(), "l1_answers": self.answers.snapshot(),
               "offloads": self._offloads,
               "offload_ms": round(self._offload_ms, 1),
               "avg_offload_ms": round(self._offload_ms / self._offloads, 3) if self._offloads else 0.0,
               "l2_timeout_ms": round(REDIS_TIMEOUT * 1000.0, 1)}
        c = self.client()
        if c is not None:
            try:
                info = c.info("memory")
                out.update({
                    "db_keys": int(c.dbsize()),                       # O(1)，不是 listdir
                    "evicted_keys": int(info.get("evicted_keys", 0)),  # 被 LRU 挤出去多少
                    "used_memory": int(info.get("used_memory", 0)),
                    "maxmemory_policy": str(info.get("maxmemory_policy", "")),
                })
                policy = c.config_get("maxmemory-policy").get("maxmemory-policy", "")
                out["maxmemory_policy"] = str(policy) or out["maxmemory_policy"]
            except Exception as e:
                self._fail(e, "snapshot")
        return out


store = CacheStore()
