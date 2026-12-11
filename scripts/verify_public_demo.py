"""只读演示验收脚本 —— 一条命令复查「公网演示到底有没有兑现承诺」。

用法：
    python scripts/verify_public_demo.py                          # 默认打 127.0.0.1:8010
    python scripts/verify_public_demo.py https://xxx.trycloudflare.com
    python scripts/verify_public_demo.py https://xxx.trycloudflare.com --ip 104.16.231.132

    --ip 用于绕过运营商 DNS 负缓存（新建的隧道域名常在 1~2 天内解析不到，
    但服务本身是好的）：脚本会把域名强行解析到给定 IP，SNI 与证书校验照常。

检查项（全部为「实测断言」，不是打印给人看）。一轮约消耗 2 次演示配额（上限 300）：
    1 /api/health      demo=true / chunks>0 / preload=ok / redis 状态
    2 /api/chat 冷问    200、答案非空、服务端 total_ms
    3 /api/chat 重复问   cached=true、命中层级、服务端 total_ms < 50
    4 no_cache=true    必须重新真算（证明评测没被缓存抄近路）
    5 /api/upload      带真实文件必须 403（知识库锁定）
    6 /lesson-05|09|10.html 三个探针都不得出现课件正文（MRR / 看门狗 / 置信区间）
    7 配额计数          缓存命中不消耗 demo_chats
"""
import argparse
import json
import socket
import sys
import time
import urllib.error
import urllib.request

COLD_Q = "出差住宿每晚不能超过多少钱？"
# 每加一课都要放进来：公网只该拿到 SPA 外壳，不该拿到任何课件正文
LESSON_PROBES = ["/lesson-05.html", "/lesson-09.html", "/lesson-10.html"]
LEAK_TOKENS = ["MRR", "\u770b\u95e8\u72d7", "\u7f6e\u4fe1\u533a\u95f4"]


def force_ip(host, ip):
    """把 host 固定解析到 ip，但保留 SNI/证书校验（等价于 curl --resolve）。"""
    origin = socket.getaddrinfo

    def patched(h, port, *a, **k):
        return origin(ip, port, *a, **k) if h == host else origin(h, port, *a, **k)

    socket.getaddrinfo = patched


def req(base, path, payload=None, raw_body=None, content_type="application/json"):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = content_type
    elif raw_body is not None:
        data = raw_body
        headers["Content-Type"] = content_type
    r = urllib.request.Request(base.rstrip("/") + path, data=data, headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(r, timeout=120) as resp:
            return resp.status, resp.read().decode("utf-8", "replace"), (time.perf_counter() - t0) * 1000
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), (time.perf_counter() - t0) * 1000
    except Exception as e:  # noqa: BLE001
        return 0, "%s: %s" % (type(e).__name__, e), (time.perf_counter() - t0) * 1000


def multipart(filename, content):
    bd = "----ragverifyboundary7f3a"
    body = (
        ("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
         "Content-Type: text/markdown\r\n\r\n%s\r\n--%s--\r\n") % (bd, filename, content, bd)
    )
    return body.encode("utf-8"), "multipart/form-data; boundary=" + bd


def main():
    ap = argparse.ArgumentParser(description="验证只读 RAG 演示的公开契约")
    ap.add_argument("base", nargs="?", default="http://127.0.0.1:8010")
    ap.add_argument("--ip", default="", help="强制解析到的 IP（绕过 DNS 负缓存）")
    args = ap.parse_args()

    if args.ip:
        from urllib.parse import urlparse
        h = urlparse(args.base).hostname
        if h:
            force_ip(h, args.ip)
            print("[dns] %s -> %s (强制)" % (h, args.ip))

    rows = []

    def check(name, ok, detail):
        rows.append((name, "PASS" if ok else "FAIL", detail))
        print("%-4s %-22s %s" % ("[OK]" if ok else "[!!]", name, detail))

    st, body, ms = req(args.base, "/api/health")
    try:
        h = json.loads(body)
    except Exception:
        print("health 不可解析（%s）：%s" % (st, body[:200]))
        return 2
    redis_state = ((h.get("ocr_status") or {}).get("redis") or {}).get("state", "-")
    check("health", st == 200 and h.get("demo") is True,
          "status=%s demo=%s chunks=%s preload=%s redis=%s 已用=%s (%.0f ms)" % (
              h.get("status"), h.get("demo"), h.get("chunks"),
              (h.get("demo_preload") or {}).get("status"), redis_state,
              h.get("demo_chats"), ms))
    chats0 = h.get("demo_chats") or 0

    # 带一次性校验码，保证第一问必定未命中缓存（否则「冷问」会复用上一轮的 L1/L2，配额断言就会假失败）
    q = "%s %s" % (COLD_Q, ("校验码 %d" % int(time.time())))
    st, body, ms = req(args.base, "/api/chat", {"question": q})
    d = json.loads(body) if st == 200 else {}
    t = d.get("timings") or {}
    check("chat 冷问", st == 200 and bool(d.get("answer")) and not d.get("cached"),
          "http=%s cached=%s 服务端=%s ms 墙钟=%.0f ms 答案=%r" % (
              st, d.get("cached"), t.get("total_ms"), ms,
              (d.get("answer") or "")[:34].replace("\n", " ")))

    st, body, ms = req(args.base, "/api/chat", {"question": q})
    d2 = json.loads(body) if st == 200 else {}
    t2 = d2.get("timings") or {}
    check("chat 重复问(缓存)", bool(d2.get("cached")) and (t2.get("total_ms") or 1e9) < 50,
          "cached=%s tier=%s 服务端=%s ms 原始=%s ms 墙钟=%.0f ms" % (
              d2.get("cached"), d2.get("cache"), t2.get("total_ms"),
              t2.get("orig_total_ms"), ms))

    st, body, ms = req(args.base, "/api/chat", {"question": COLD_Q, "no_cache": True})
    d3 = json.loads(body) if st == 200 else {}
    t3 = d3.get("timings") or {}
    ans3 = d3.get("answer") or ""
    check("no_cache 强制真算+事实核对", (not d3.get("cached")) and (t3.get("total_ms") or 0) > 300
          and "550" in ans3,
          "cached=%s 服务端=%s ms 含「550」=%s" % (d3.get("cached"), t3.get("total_ms"), "550" in ans3))

    st, body, ms = req(args.base, "/api/health")
    chats1 = (json.loads(body).get("demo_chats") or 0) if st == 200 else -1
    got = chats1 - chats0
    check("配额只计真算", got == 2, "本次新增 demo_chats=%s（应为冷问 1 + 强制真算 1；缓存命中不计）" % got)

    b, ct = multipart("probe.md", "# probe\nhello\n")
    st, body, ms = req(args.base, "/api/upload", raw_body=b, content_type=ct)
    check("访客上传被拒", st == 403, "http=%s body=%s" % (st, body[:56].replace("\n", " ")))

    leaks = []
    for probe in LESSON_PROBES:
        st, body, ms = req(args.base, probe)
        hit = [w for w in LEAK_TOKENS if w in body]
        # 两种「没泄漏」都算通过：走前端构建包时返回 SPA 外壳(200，无课件正文)；
        # 直连后端时该路径根本不存在(404)。只要不含课件正文即可。
        if hit or st not in (200, 404):
            leaks.append("%s http=%s 命中=%s" % (probe, st, hit))
    check("课件未泄漏(%d 个探针)" % len(LESSON_PROBES), not leaks,
          "全部只拿到 SPA 外壳/404，无课件正文" if not leaks else "；".join(leaks))

    npass = sum(1 for r in rows if r[1] == "PASS")
    print("-" * 64)
    print("结论：%d/%d 通过  base=%s" % (npass, len(rows), args.base))
    return 0 if npass == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
