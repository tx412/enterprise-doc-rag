# -*- coding: utf-8 -*-
"""只读流量分析：把 uvicorn 访问日志变成能拿去讲的数字。

用法：
    python scripts/analyze_demo_traffic.py                 # 默认读 demo_out.log
    python scripts/analyze_demo_traffic.py --log xxx.log --top 10

为什么需要它：演示是跑在自己机器上的公网服务，「有没有人用」以前只能靠
demo_chats 涨没涨来猜。这个脚本把日志里的客户端 IP、路径、状态码拆开，
于是能回答三件实际的事：
  1) 哪些请求来自公网（非回环）—— 注意：公网地址不等于外部访客，
     本机绕经隧道回来同样显示为公网出口，须用 curl -4/-6 回声比对；
  2) 上传锁是否对外人生效（/api/upload 必须全是 403）；
  3) 这些地址有没有把当日问答额度烧掉、还剩多少。
输出里的 IP 一律打码，避免把访客地址写进文档。
"""
import argparse
import io
import re
import socket
from collections import Counter, defaultdict

LINE = re.compile(r'INFO:\s+([\d.]+|\[[0-9a-fA-F:]+\]|[0-9a-fA-F:]+):\d+\s+-\s+'
                  r'"(\w+)\s+(\S+)[^"]*"\s+(\d{3})')
LOOPBACK = ("127.", "::1", "localhost")


def is_local(ip):
    return ip.startswith(LOOPBACK) or ip == "0:0:0:0:0:0:0:1"


def mask(ip):
    """保留网段特征，去掉具体主机位——文档里只该出现这个。"""
    if ":" in ip:  # IPv6：留前 3 段
        parts = ip.split(":")
        return ":".join(parts[:3]) + ":…/64" if len(parts) > 3 else ip
    o = ip.split(".")
    return ".".join(o[:2]) + ".…/16" if len(o) == 4 else ip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="demo_out.log")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--cap", type=int, default=300, help="演示问答日限额")
    args = ap.parse_args()

    rows = []
    for ln in io.open(args.log, encoding="utf-8", errors="replace"):
        m = LINE.search(ln)
        if m:
            rows.append((m.group(1), m.group(2), m.group(3).split("?")[0], int(m.group(4))))

    print("解析出请求 %d 条（来自 %s）" % (len(rows), args.log))
    if not rows:
        print("没有可解析的访问日志行")
        return

    by_path = Counter(r[2] for r in rows)
    by_status = Counter(r[3] for r in rows)
    ext = [r for r in rows if not is_local(r[0])]
    loc = [r for r in rows if is_local(r[0])]

    print("\n== 来源 ==")
    print("  本机回环 %d 条 / 公网 %d 条（%.1f%%）" %
          (len(loc), len(ext), 100.0 * len(ext) / len(rows)))
    ips = Counter(r[0] for r in ext)
    print("  公网独立地址 %d 个" % len(ips))
    for ip, c in ips.most_common(args.top):
        paths = Counter(r[2] for r in ext if r[0] == ip)
        print("    %-22s %4d 条  主要: %s" %
              (mask(ip), c, ", ".join("%s×%d" % (p, n) for p, n in paths.most_common(3))))

    print("\n== 路径 ==")
    for p, c in by_path.most_common(args.top):
        print("    %-24s %4d" % (p, c))

    print("\n== 状态码 ==")
    for st, c in sorted(by_status.items()):
        print("    %d × %d" % (st, c))

    chats = [r for r in rows if r[2] == "/api/chat"]
    ext_chat = [r for r in chats if not is_local(r[0])]
    up = [r for r in rows if r[2] == "/api/upload"]
    up_bad = [r for r in up if r[3] != 403]
    leak = [r for r in rows if r[2].startswith("/lesson")]

    print("\n== 三条结论 ==")
    print("  1. 问答总量 %d（其中来自公网地址 %d，未必是外部访客）；日限 %d，若全部真算最坏占 %.1f%%"
          % (len(chats), len(ext_chat), args.cap, 100.0 * len(chats) / args.cap))
    print("  2. 上传尝试 %d 次，非 403 的 %d 次 -> %s"
          % (len(up), len(up_bad), "知识库锁对外人生效" if not up_bad else "有漏！检查这些：" + str(up_bad[:3])))
    print("  3. 课件路径请求 %d 次（本机探测 %d / 公网 %d）"
          % (len(leak), sum(1 for r in leak if is_local(r[0])),
             sum(1 for r in leak if not is_local(r[0]))))
    st404 = [r for r in rows if r[3] == 404]
    scan = Counter(r[2] for r in st404 if not r[2].startswith("/lesson"))
    if scan:
        print("  附：非课件的 404（可能是扫描）%s" % dict(scan.most_common(5)))


if __name__ == "__main__":
    main()
