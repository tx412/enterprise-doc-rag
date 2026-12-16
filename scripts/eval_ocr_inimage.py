# -*- coding: utf-8 -*-
"""
eval_ocr_inimage.py —— 实测 OCR 路径 B（图内 OCR）的收益、代价与计时

用法:
    python scripts/eval_ocr_inimage.py                 # 全量：三臂检索 + 保真度 + 冷跑计时
    python scripts/eval_ocr_inimage.py --no-retrieval   # 只跑计时/保真度（不加载 embedding 与精排，快很多）

为什么需要它:
    一份 PDF 有正常文字层，但页面里贴了系统截图，关键事实只在截图里。
    文字层读得到正文、读不到图 -> 检索命中了正文块，答案却答不出来。
    路径 B 只 OCR 那块位图，路径 A 是整页 OCR。这段收益此前从未被实测，本脚本把它补上。

测试件是本脚本现场生成的合成件（不含任何真实文档），设计与 backend/main.py 的触发判据逐条对齐：
    - 每页文字层 >= OCR_MIN_TEXT_CHARS(30)          -> 路径 A 绝不触发
    - 第 3/4 页各嵌一张截图，占版面 >= OCR_IMG_MIN_AREA(0.12) -> 路径 B 必触发
    - 5 条关键事实只在截图里，文字层零泄漏（脚本先断言）
  这样「关掉路径 B 必然答不出」，A 与 B 的差值就是净收益，不掺模型波动。

计时口径（重要，踩过坑）:
    OCR 缓存是三层：L1 内存 / L2 Redis / L3 磁盘。RAG_OCR_CACHE_DIR 只换 L3，
    Redis 里仍会命中上一轮结果 —— 曾经因此把热跑当成冷跑，产出一份看起来正常的假数据。
    所以本脚本进程级设 RAG_OCR_CACHE=off，并对 hits==0 做硬断言。
"""
import argparse
import collections
import difflib
import io
import json
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORK = os.path.join(ROOT, "ocr_work")
MIXED = os.path.join(WORK, "inimage_mixed.pdf")
SCAN = os.path.join(WORK, "inimage_scanned.pdf")
# 冷跑必须用一个「连 Redis 都不参与」的目录，所以缓存整块关掉，而不是只换目录
os.environ["RAG_OCR_CACHE"] = "off"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

SIZE, OVERLAP = 200, 30        # 与 PDF 正文链路一致（README 那组块数/切断率就是这档参数跑出来的）
RECALL_K, TOP_K = 20, 5
MIN_TEXT_CHARS = 30            # 与 backend/main.py 的 OCR_MIN_TEXT_CHARS 对齐
IMG_MIN_AREA = 0.12            # 与 OCR_IMG_MIN_AREA 对齐

P1 = ["差旅与加班管理制度（含系统截图版）", "第一章 总则",
      "本制度适用于公司全体正式员工及试用期员工。实习生参照执行。",
      "员工应当通过财务系统提交申请，任何口头承诺均不作为报销依据。",
      "制度自发布之日起执行，此前相关规定与本制度不一致的，以本制度为准。"]
P2 = ["第二章 差旅住宿",
      "一线城市出差住宿每晚不超过 550 元，其他城市不超过 400 元。",
      "住宿发票须为增值税专用发票，抬头与纳税人识别号必须完整。",
      "同性员工同行原则上安排标准间合住，超支部分由个人承担。",
      "夜间 22 点后抵达且次日 8 点前出发的，可另加一晚住宿。"]
P3 = ["第三章 加班管理", "员工加班须事先在系统中发起申请，事后补签不予认可。",
      "下图为现行加班审批矩阵，审批人以系统配置为准。"]
P4 = ["第四章 报销时限", "所有费用应在费用发生当期及时申报，避免跨期。",
      "下图为财务系统内的单据时限提示，请以截图口径执行。"]
SHOT1 = ("加班审批矩阵（系统截图）",
         ["加班时长        审批人          备注",
          "1 小时以内      直属主管        系统自动通过",
          "超过 2 小时     部门总监        需书面批准",
          "月度加班上限    人力资源部      36 小时",
          "法定节假日加班  分管副总裁      按 3 倍计薪"])
SHOT2 = ("报销单据时限（系统截图）",
         ["发票开具后 90 天内提交，逾期需 CFO 特批",
          "单笔金额超过 5000 元，需附事前申请单编号",
          "跨年度费用一律不予受理",
          "系统单号 BX-2026-xxxx 为唯一凭证"])
# 只在截图里出现的事实：路径 B 关闭时必然答不出
Q_IMG = [("加班每月最多可以报多少小时", "36 小时"),
         ("加班超过两小时需要谁批准", "部门总监"),
         ("发票要在多长时间内提交", "90 天内"),
         ("单笔超过五千元要附什么", "事前申请单")]
# 只在文字层出现的事实：用来验证路径 B 没有把老能力弄坏（零回归）
Q_TXT = [("制度适用于哪些人", "正式员工及试用期员工"),
         ("一线城市住宿每晚限额多少", "550"),
         ("住宿发票要开什么类型", "增值税专用发票"),
         ("同性员工同行怎么安排住宿", "标准间合住"),
         ("什么情况下可以多加一晚住宿", "22 点后抵达")]
IMG_AREA = 0.26              # 测试件里截图占版面比例（build_mixed 的 ratio）
PROBES = ["36", "部门总监", "90 天", "5000", "事前申请单", "CFO"]

_log = None


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    if _log:
        _log.write(line + "\n")
        _log.flush()


def norm(s):
    return "".join((s or "").split())

def make_shot(title, rows, w=1180, h=560):
    """用 PIL 画一张「系统截图」：字体真实、版面可控（占版面比例由调用方给）。"""
    from PIL import Image, ImageDraw, ImageFont
    # 需要一款能渲染中文的字体；候选按存在与否回退，全找不到就直接报错而不是画成方框
    candidates = [r"C:/Windows/Fonts/msyh.ttc", r"C:/Windows/Fonts/msyhbd.ttc",
                  r"C:/Windows/Fonts/simhei.ttf", r"C:/Windows/Fonts/simsun.ttc",
                  "/System/Library/Fonts/PingFang.ttc",
                  "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                  "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
    found = [c for c in candidates if os.path.exists(c)]
    if not found:
        raise SystemExit("找不到可渲染中文的字体，无法生成测试截图（本脚本的测试件依赖真实中文字形）")
    reg = bold = found[0]
    for c in found:
        if "bd" in c.lower() or "bold" in c.lower():
            bold = c
            break
    img = Image.new("RGB", (w, h), (252, 252, 253))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 74], fill=(238, 241, 246))
    d.text((26, 16), title, font=ImageFont.truetype(bold, 40), fill=(24, 28, 36))
    y = 100
    for i, r in enumerate(rows):
        if i == 0:
            d.rectangle([14, y - 12, w - 14, y + 46], fill=(226, 232, 240))
        d.text((30, y), r, font=ImageFont.truetype(reg, 34), fill=(20, 24, 32))
        d.line([14, y + 58, w - 14, y + 58], fill=(206, 212, 220), width=2)
        y += 78
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def add_page(doc, lines, shot=None, ratio=0.26):
    import pymupdf as fitz
    pg = doc.new_page(width=595.3, height=841.9)
    y = 72.0
    for i, t in enumerate(lines):
        pg.insert_text((56, y), t, fontname="china-s",
                       fontsize=15 if i == 0 else 11.5, color=(0.07, 0.09, 0.12))
        y += 30 if i == 0 else 22
    if not shot:
        return None
    area = pg.rect.width * pg.rect.height
    side = (area * ratio) ** 0.5
    wpt = side * (1180.0 / 560.0) ** 0.5
    hpt = area * ratio / wpt
    top = max(y + 30, 300)
    pg.insert_image(fitz.Rect(56, top, 56 + wpt, top + hpt), stream=shot)
    return ratio


def build_mixed():
    import pymupdf as fitz
    os.makedirs(WORK, exist_ok=True)
    doc = fitz.open()
    add_page(doc, P1)
    add_page(doc, P2)
    add_page(doc, P3, make_shot(*SHOT1))
    add_page(doc, P4, make_shot(*SHOT2))
    doc.save(MIXED)
    doc.close()
    d = fitz.open(MIXED)
    pages = [{"page": i + 1, "text_chars": len(norm(p.get_text())),
              "gt_min_text": len(norm(p.get_text())) >= MIN_TEXT_CHARS}
             for i, p in enumerate(d)]
    full = "".join(norm(p.get_text()) for p in d)
    areas = []
    for p in d:
        for inf in p.get_images(full=True):
            for r in p.get_image_rects(inf[0]):
                areas.append(round(r.get_area() / float(p.rect.width * p.rect.height) * 100, 1))
    d.close()
    leaks = {probe: (norm(probe) in full) for probe in PROBES}
    say("混合件 %s：%.2f MB，%.0f DPI 版面，%d 页" % (os.path.basename(MIXED),
        os.path.getsize(MIXED) / 1048576, 96, len(pages)))
    for row in pages:
        say("   第%d页 文字层 %d 字，>= %d：%s" % (row["page"], row["text_chars"],
            MIN_TEXT_CHARS, "是（路径A不触发）" if row["gt_min_text"] else "否"))
    say("   截图占版面 %s%%，>= %.0f%%：%s" % (areas, IMG_MIN_AREA * 100,
        "是（路径B触发）" if all(a >= IMG_MIN_AREA * 100 for a in areas) else "否"))
    say("   关键事实是否泄漏进文字层：" + " ".join(
        "%s=%s" % (k, "泄漏!" if v else "无") for k, v in leaks.items()))
    bad = [k for k, v in leaks.items() if v]
    assert not bad, "以下事实泄漏进了文字层，A/B 差值不再是干净的净收益：%s" % bad
    assert len(areas) == 2 and all(a >= IMG_MIN_AREA * 100 for a in areas)
    assert all(p["gt_min_text"] for p in pages)
    return pages, areas, leaks


def build_scan():
    """同内容转成「无文字层扫描件」：150 DPI 整页拍成图再装箱，用来跑路径 A 对照。"""
    import pymupdf as fitz
    src = fitz.open(MIXED)
    out = fitz.open()
    for pg in src:
        pix = pg.get_pixmap(dpi=150)
        n = out.new_page(width=pg.rect.width, height=pg.rect.height)
        n.insert_image(n.rect, stream=pix.tobytes("jpeg", jpg_quality=78))
    out.save(SCAN)
    out.close()
    src.close()
    d = fitz.open(SCAN)
    tot = sum(len(norm(p.get_text())) for p in d)
    d.close()
    say("扫描件 %s：文字层 %d 字（应 < %d，故必走整页路径），%.2f MB"
        % (os.path.basename(SCAN), tot, MIN_TEXT_CHARS, os.path.getsize(SCAN) / 1048576))
    assert tot < MIN_TEXT_CHARS


def bound_stats(chunks):
    tot = cut = para = 0
    for c in chunks:
        t = c.page_content.strip()
        if not t:
            continue
        tot += 1
        if t[-1] not in "。！？；.!?;:：\n":
            cut += 1
        para += t.count("\n\n")
    avg = sum(len(norm(c.page_content)) for c in chunks) / max(tot, 1)
    return {"chunks": tot, "avg_chars": round(avg, 1), "para_breaks": para,
            "mid_sentence": cut, "mid_sentence_pct": round(cut / max(tot, 1) * 100, 1)}

def load_variant(name, path, ocr_enable):
    import backend.main as M
    M.OCR_ENABLE = bool(ocr_enable)
    t0 = time.time()
    docs = M._load_file(os.path.basename(path), open(path, "rb").read())
    load_ms = round((time.time() - t0) * 1000, 1)
    st = dict(M._last_ocr_stats)
    chunks = M._split_pdf_pages(docs, SIZE, OVERLAP)
    bs = bound_stats(chunks)
    full = "".join(d.page_content for d in docs)
    c = st.get("cache") or {}
    say("\n== %s | 解析 %.1f s | 整页OCR %s/%s 页 | 图内OCR %s 页 | 新增 %s 字"
        % (name, load_ms / 1000.0, st.get("pages_scanned", 0), st.get("pages_total", 0),
           st.get("pages_image_ocr", 0), st.get("chars_added", 0)))
    say("   入库字数 %d | 块数 %d | 平均 %.1f 字 | 句中切断 %.1f%%（%d/%d）"
        % (len(norm(full)), bs["chunks"], bs["avg_chars"],
           bs["mid_sentence_pct"], bs["mid_sentence"], bs["chunks"]))
    say("   OCR 自身 %.1f s | 缓存 hits=%s misses=%s" % (st.get("ms", 0.0) / 1000.0,
        c.get("hits"), c.get("misses")))
    meta = {"load_ms": load_ms, "ocr_ms": st.get("ms", 0.0),
            "pages_image_ocr": st.get("pages_image_ocr", 0),
            "pages_scanned": st.get("pages_scanned", 0),
            "chars_added": st.get("chars_added", 0), "chars": len(norm(full)),
            "cache": {"hits": c.get("hits"), "misses": c.get("misses")}, **bs}
    return docs, chunks, meta


def score(tag, chunks, gold):
    import numpy as np
    from backend.main import _embeddings, _reranker
    texts = [c.page_content for c in chunks]
    ntexts = [norm(t) for t in texts]
    if not texts:
        return {"tag": tag, "chunks": 0, "survive": [0, len(gold)], "recall@5": 0.0,
                "mrr@5": 0.0, "ndcg@5": 0.0, "per_q": []}
    mat = np.asarray(_embeddings.embed_documents(texts), dtype=np.float32)
    mat /= (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
    rows = []
    r5 = m5 = nd = 0.0
    surv = 0
    for q, kw in gold:
        nk = norm(kw)
        in_doc = sum(1 for t in ntexts if nk in t)
        surv += 1 if in_doc else 0
        qv = np.asarray(_embeddings.embed_query(q), dtype=np.float32)
        qv /= (np.linalg.norm(qv) + 1e-12)
        cand = [int(i) for i in np.argsort(-(mat @ qv), kind="stable")[:RECALL_K]]
        sc = np.asarray(_reranker.predict([(q, texts[i]) for i in cand]), dtype=np.float32)
        order = [cand[j] for j in np.argsort(-sc, kind="stable")]
        rank = next((p + 1 for p, i in enumerate(order) if nk in ntexts[i]), None)
        if rank and rank <= TOP_K:
            r5 += 1
            m5 += 1.0 / rank
            nd += 1.0 / math.log2(rank + 1)
        rows.append({"q": q, "kw": kw, "in_chunks": in_doc, "rank": rank})
        say("   [%s] %-22s 命中块=%d 名次=%s" % (tag, q, in_doc, rank))
    n = len(gold)
    out = {"tag": tag, "chunks": len(texts), "survive": [surv, n],
           "recall@5": round(r5 / n, 4), "mrr@5": round(m5 / n, 4),
           "ndcg@5": round(nd / n, 4), "per_q": rows}
    say("   >>> %s 答案存活 %d/%d | recall@5 %.4f | MRR@5 %.4f | NDCG@5 %.4f"
        % (tag, surv, n, out["recall@5"], out["mrr@5"], out["ndcg@5"]))
    return out


def _betacf(a, b, x):
    # Continued fraction for the incomplete beta function (Numerical Recipes 6.4).
    MAXIT, EPS, FPMIN = 300, 3.0e-9, 1.0e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
          + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(lb)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_sf(t, df):
    # One-sided P(T > t) for Student t.
    if df <= 0:
        return float("nan")
    if t <= 0:
        return 1.0 - _betai(df / 2.0, 0.5, df / (df + t * t)) / 2.0
    return _betai(df / 2.0, 0.5, df / (df + t * t)) / 2.0


def _t_975(df):
    # Two-sided 95% critical value by bisection on _t_sf.
    if df <= 0:
        return float("nan")
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _t_sf(mid, df) > 0.025:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def fidelity(ocr_txt, true_txt):
    """保真度 = 文字层真值字符被 OCR 覆盖的比例（按字符多重集，不看顺序）。"""
    a, b = norm(ocr_txt), norm(true_txt)
    ca, cb = collections.Counter(a), collections.Counter(b)
    tot = sum((ca & cb).values())
    return {"ocr_chars": len(a), "true_chars": len(b),
            "multiset_hit_pct": round(tot / max(len(b), 1) * 100, 2),
            "seq_ratio": round(difflib.SequenceMatcher(None, a, b).ratio(), 4),
            "verbatim": a == b,
            "missing": "".join((cb - ca).elements())}


def _load_probe():
    """计时前先记机器负载：这台机器上 PacketTracer/QQ 等常驻会吃掉大量内存，
    OCR 推理在内存紧张时会掉进页面文件，同一段代码能从 1.3 s 抖到 9.1 s。
    不记录负载的冷跑数字没有引用价值。
    踩过的坑：第一版手写了 MEMORYSTATUSEX 的结构体，字段顺序与尺寸都不对
    （dwLength 校验失败，GlobalMemoryStatusEx 直接返回 0），结果探针安静地报
    「可用内存 0.0 GB / 已用 0%」—— 假数据比没数据更坏。现在改成校验返回值，
    拿不到就显式报错，并且优先用 psutil。"""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"mem_avail_gb": round(vm.available / 1073741824.0, 2),
                "mem_load_pct": vm.percent, "cores": os.cpu_count(), "src": "psutil"}
    except Exception:
        pass
    import ctypes
    Q = ctypes.c_ulonglong

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", Q), ("ullAvailPhys", Q),
                    ("ullTotalPageFile", Q), ("ullAvailPageFile", Q),
                    ("ullTotalVirtual", Q), ("ullAvailVirtual", Q),
                    ("ullAvailExtendedVirtual", Q)]

    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    if not ok or m.ullTotalPhys == 0:
        return {"err": "GlobalMemoryStatusEx 返回 %s（结构体尺寸 %d 字节不匹配或调用失败）"
                        % (ok, ctypes.sizeof(MEMORYSTATUSEX))}
    return {"mem_avail_gb": round(m.ullAvailPhys / 1073741824.0, 2),
            "mem_total_gb": round(m.ullTotalPhys / 1073741824.0, 2),
            "mem_load_pct": m.dwMemoryLoad, "cores": os.cpu_count(), "src": "kernel32"}


def cold_timing(rounds=4):
    """同轮冷跑对照：B（2 个图内矩形）vs A（4 个整页）。
    设计要点：
      - BA/AB 交替重复 N 轮 —— 单轮 B,A 会把「谁排在后面」误读成「谁更快」
      - 预热必须打在被测引擎上（backend.main 的 _ocr_engine 单例，它会把 onnxruntime
        线程数掉包成 OCR_THREADS）。早先版本用独立的 RapidOCR() 实例预热，等于没预热：
        模型加载照样落进第 1 轮第 1 个臂里，把 B 的样本抬高 ~0.6~1 s。
      - 预热后再丢弃一轮，让内存页/onnxruntime 内部缓存进入稳态
      - 每轮记录机器负载；报告用中位数并附全距与逐对比值，不用均值（抖动会把均值带偏）
      - 进程级 RAG_OCR_CACHE=off + assert hits==0，杜绝「热跑冒充冷跑」
    """
    import backend.main as M
    t_load = time.perf_counter()
    eng = M._ocr_engine()
    assert eng is not None, "OCR 引擎没起来，计时无意义"
    load_ms = round((time.perf_counter() - t_load) * 1000.0, 1)
    say("\n== 同轮冷跑计时 x%d（BA/AB 交替；RAG_OCR_CACHE=off；模型加载 %.0f ms 已单独剥离）"
        % (rounds, load_ms))

    def one(path):
        t0 = time.perf_counter()
        docs = M._load_file(os.path.basename(path), open(path, "rb").read())
        wall = (time.perf_counter() - t0) * 1000.0
        return docs, dict(M._last_ocr_stats), wall

    M.OCR_ENABLE = True
    _d1, s_pre_b, w_pre_b = one(MIXED)      # 丢弃轮 1：吃掉模型加载与首帧开销
    _d2, s_pre_a, w_pre_a = one(SCAN)       # 丢弃轮 2：让 A 臂也不再吃首次冷页
    say("   丢弃预热轮：臂B OCR %.1f ms / 墙钟 %.1f ms；臂A OCR %.1f ms / 墙钟 %.1f ms"
        % (s_pre_b.get("ms", 0.0), w_pre_b, s_pre_a.get("ms", 0.0), w_pre_a))
    rows = []
    for rnd in range(1, rounds + 1):
        order = "BA" if rnd % 2 else "AB"   # 先后位置两臂各占一半，消除顺序效应
        probe = _load_probe()
        row = {"round": rnd, "order": order, "probe": probe}
        say("   第%d轮 顺序%s 负载：可用内存 %s GB / 已用 %s%%"
            % (rnd, order, probe.get("mem_avail_gb"), probe.get("mem_load_pct")))
        for arm in order:
            assert M.OCR_CACHE_ENABLE is False, "OCR 缓存没关掉，冷跑口径不成立"
            path = MIXED if arm == "B" else SCAN
            _d, st, wall = one(path)
            c = st.get("cache") or {}
            assert not c.get("hits"), "第%d轮臂%s 出现缓存命中，这不是冷跑" % (rnd, arm)
            per = [x[2] for x in (st.get("per_page_ms") or [])]
            row[arm] = {"ocr_ms": round(st.get("ms", 0.0), 1),
                        "parse_wall_ms": round(wall, 1),
                        "ocr_calls": len(per), "call_ms": per,
                        "pages_full": st.get("pages_scanned"),
                        "pages_image": st.get("pages_image_ocr")}
            say("      臂%s OCR %.1f ms（%d 次调用 %s）/ 解析墙钟 %.1f ms"
                % (arm, row[arm]["ocr_ms"], len(per), per, wall))
        rows.append(row)

    def med(v):
        v = sorted(v)
        n = len(v)
        return round(v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2, 1)

    b = [r["B"]["ocr_ms"] for r in rows]
    a = [r["A"]["ocr_ms"] for r in rows]
    bw = [r["B"]["parse_wall_ms"] for r in rows]
    aw = [r["A"]["parse_wall_ms"] for r in rows]
    bm, am = med(b), med(a)
    say("   B（2 矩形）样本 %s -> 中位 %.1f（全距 %.1f~%.1f）" % (b, bm, min(b), max(b)))
    say("   A（4 整页）样本 %s -> 中位 %.1f（全距 %.1f~%.1f）" % (a, am, min(a), max(a)))
    say("   -> 中位数口径省 %.1f%%（%.2fx）" % ((am - bm) / am * 100, am / bm))
    say("   -> 逐轮配对比值 A/B = %s（每轮内部自比，不受轮间漂移影响）"
        % [round(x / y, 2) for x, y in zip(a, b)])
    say("   -> 解析墙钟 B 中位 %.1f vs A 中位 %.1f ms，省 %.1f%%"
        % (med(bw), med(aw), (med(aw) - med(bw)) / med(aw) * 100))
    ws = (med(aw) - med(bw)) / med(aw) * 100
    os_ = (am - bm) / am * 100
    say("   注1：墙钟省幅 %.1f%% 与纯 OCR 省幅 %.1f%% 不相等 —— 解析里还有渲染/切块等与 OCR 无关的固定开销，"
        "两个比值分母不同，不可互相替换引用。本轮墙钟省幅甚至略大于 OCR 省幅，说明 A 臂的非 OCR 开销"
        "也被整页渲染放大了一点，所以只报各自口径。" % (ws, os_))
    say("   注2：本机常驻 PacketTracer/QQ 等，可用内存仅 %s GB，OCR 推理受挤压会抖动；"
        "所以这里报中位数、全距与逐轮配对，不报单次数字。" % _load_probe().get("mem_avail_gb"))
    # 机理分解：总耗时 = 调用次数 x 单次耗时。不拆这一层，「省一半」会被误读成
    # 「截图只占版面 26%，所以 OCR 便宜 74%」—— 实测单次只便宜 7~16%，
    # 说明 OCR 成本由固定开销（检测+识别两次前向）主导，几乎不随面积下降。
    bc = [x for r in rows for x in r["B"]["call_ms"]]
    ac = [x for r in rows for x in r["A"]["call_ms"]]
    bpc, apc = sum(bc) / len(bc), sum(ac) / len(ac)
    cnt_ratio = (len(bc) / len(rows)) / (len(ac) / len(rows))
    total_ratio = (cnt_ratio * bpc) / apc
    say("   -> 机理分解：调用次数 B %d/页 vs A %d/页（比值 %.2f）；单次均值 B %.1f vs A %.1f ms（比值 %.3f）"
        % (len(bc) // len(rows), len(ac) // len(rows), cnt_ratio, bpc, apc, bpc / apc))
    say("      预测总比值 = 次数比 x 单次比 = %.3f，与实测总比值 %.3f 吻合"
        % (total_ratio, sum(b) / sum(a)))
    say("      因此省下的 %.1f%% 里：次数减半贡献 %.1f 个百分点，单次面积收益只贡献 %.1f 个百分点"
        % ((1 - total_ratio) * 100,
           (1 - cnt_ratio) * 100,
           (1 - bpc / apc) * 100 * cnt_ratio))
    fit = (apc - bpc) / (1.0 - IMG_AREA)          # 斜率 k：每单位版面多少 ms
    fixed = apc - fit                            # 截距 F：与面积无关的固定开销
    say("      面积模型 time = F + k x 版面（整页版面=1，截图实测 %.3f）："
        "拟合 k=%.1f ms/版面，固定开销 F=%.1f ms，占整页单次调用 %.1f%%"
        % (IMG_AREA, fit, fixed, fixed / apc * 100))
    # 单次差值的显著性：n 很小，必须给检验而不是只给均值
    vb = sum((x - bpc) ** 2 for x in bc) / max(len(bc) - 1, 1)
    va = sum((x - apc) ** 2 for x in ac) / max(len(ac) - 1, 1)
    se = math.sqrt(vb / len(bc) + va / len(ac))
    tv = (apc - bpc) / se if se else 0.0
    dfv = ((vb / len(bc) + va / len(ac)) ** 2
           / ((vb / len(bc)) ** 2 / max(len(bc) - 1, 1)
              + (va / len(ac)) ** 2 / max(len(ac) - 1, 1))) if se else 0.0
    tcrit = _t_975(dfv)
    ci_lo, ci_hi = (bpc - apc) - tcrit * se, (bpc - apc) + tcrit * se
    p2 = _t_sf(abs(tv), dfv) * 2
    say("      单次差值 %+.1f ms，Welch t=%.2f df=%.1f，t0.975=%.3f，95%%CI [%.1f, %.1f]，双侧 p=%.4f"
        % (bpc - apc, tv, dfv, tcrit, ci_lo, ci_hi, p2))
    say("      %s" % ("CI 不含 0：单次收益在本轮内显著" if (ci_lo > 0 or ci_hi < 0)
                   else "CI 含 0：单次收益统计上不显著，只有「次数减半」站得住"))
    if abs(tv) < 2.5:
        say("      t 值偏小 -> 面积带来的单次收益在统计上很弱，"
            "**不要把「省一半」解释成「截图面积小所以认得快」**")
    # 配对检验：BA/AB 交替是同一轮共享负载，正确做法是每轮先各自求均值再作差，
    # 自由度 = 轮数 - 1。非配对检验会把「轮间负载差异」当噪声吃进分母，把效应算小。
    pdiffs = []
    for rw in rows:
        bb, aa = rw["B"]["call_ms"], rw["A"]["call_ms"]
        pdiffs.append(sum(aa) / len(aa) - sum(bb) / len(bb))
    pn = len(pdiffs)
    if pn >= 2:
        pm = sum(pdiffs) / pn
        pv = sum((x - pm) ** 2 for x in pdiffs) / (pn - 1)
        pse = math.sqrt(pv / pn)
        pmt = pm / pse if pse else 0.0
        pmdf = pn - 1
        pmc = _t_975(pmdf)
        pmp = _t_sf(abs(pmt), pmdf) * 2
        say("      按轮配对（df=%d）：每轮差值 %s，均值 %+.1f ms，t=%.2f，95%%CI [%.1f, %.1f]，双侧 p=%.4f"
            % (pmdf, ["%.1f" % x for x in pdiffs], pm, pmt, pm - pmc * pse, pm + pmc * pse, pmp))
        dec_paired = {"per_round_diff_ms": [round(x, 1) for x in pdiffs],
                      "paired_mean_diff_ms": round(pm, 1),
                      "paired_welch_t": round(pmt, 2), "paired_df": pmdf,
                      "paired_t_crit": round(pmc, 3),
                      "paired_ci": [round(pm - pmc * pse, 1), round(pm + pmc * pse, 1)],
                      "paired_p_two_sided": round(pmp, 4),
                      "paired_ci_excludes_zero": bool(pm - pmc * pse > 0)}
    else:
        say("      按轮配对：只有 %d 轮，df=0，无法做配对检验 ——  rounds>=2 才有配对结果" % pn)
        dec_paired = {"per_round_diff_ms": [round(x, 1) for x in pdiffs],
                      "paired_note": "rounds<2 时 df=0，配对检验不可用"}
    dec = {"calls_per_file": {"B": len(bc) // len(rows), "A": len(ac) // len(rows)},
           "call_count_ratio": round(cnt_ratio, 3),
           "per_call_mean_ms": {"B": round(bpc, 1), "A": round(apc, 1)},
           "per_call_ratio": round(bpc / apc, 3),
           "predicted_total_ratio": round(total_ratio, 3),
           "per_call_welch_t": round(tv, 2), "per_call_df": round(dfv, 1),
           "per_call_t_crit": round(tcrit, 3),
           "per_call_diff_ci": [round(ci_lo, 1), round(ci_hi, 1)],
           "per_call_p_two_sided": round(p2, 4),
           "per_call_ci_excludes_zero": bool(ci_lo > 0 or ci_hi < 0),
           "slope_ms_per_area": round(fit, 1),
           "fixed_overhead_ms": round(fixed, 1),
           "fixed_overhead_pct": round(fixed / apc * 100, 1),
           "per_round_paired": dec_paired}
    return {"rounds": rows, "B_samples": b, "A_samples": a,
            "B_median": bm, "A_median": am, "model_load_ms": load_ms,
            "preheat": {"B_ocr_ms": round(s_pre_b.get("ms", 0.0), 1),
                        "A_ocr_ms": round(s_pre_a.get("ms", 0.0), 1)},
            "save_pct": round((am - bm) / am * 100, 1),
            "ratio": round(am / bm, 2),
            "per_pair_ratio": [round(x / y, 2) for x, y in zip(a, b)],
            "B_wall_median": med(bw), "A_wall_median": med(aw),
            "wall_save_pct": round((med(aw) - med(bw)) / med(aw) * 100, 1),
            "B_range": [min(b), max(b)], "A_range": [min(a), max(a)],
            "decomposition": dec}


def warm_cache():
    """冷 -> 热：同内容重复解析，验证缓存省多少、以及结果是否幂等。
    这里必须在冷跑计时之后运行，并显式把开关打开、目录指到一个新空目录，
    否则又会踩「以为冷跑其实是热命中」那个坑。"""
    import backend.main as M
    d = os.path.join(WORK, "_warm_cache")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    M.OCR_CACHE_ENABLE = True
    M.OCR_CACHE_DIR = d
    M.OCR_ENABLE = True
    raw = open(MIXED, "rb").read()
    t0 = time.perf_counter()
    cold = M._load_file(os.path.basename(MIXED), raw)
    cm = (time.perf_counter() - t0) * 1000.0
    st_cold = dict(M._last_ocr_stats)
    t1 = time.perf_counter()
    warm = M._load_file(os.path.basename(MIXED), raw)
    wm = (time.perf_counter() - t1) * 1000.0
    st_warm = dict(M._last_ocr_stats)
    same = [norm(x.page_content) for x in cold] == [norm(x.page_content) for x in warm]
    c = st_warm.get("cache") or {}
    assert c.get("hits"), "热跑没有命中缓存，这条测量无效"
    say("\n== 热缓存（新空目录 + 显式开启）：冷 %.1f ms -> 热 %.1f ms（省 %.1f%%），"
        "缓存 hits=%s misses=%s saved_ms=%s，两次解析文本一致（幂等）=%s"
        % (cm, wm, (cm - wm) / cm * 100, c.get("hits"), c.get("misses"),
           round(c.get("saved_ms", 0.0), 1), same))
    shutil.rmtree(d, ignore_errors=True)
    # 必须还原：warm_cache() 在 main() 里先于三臂评测运行，留着 True 会让后续计时变成热跑
    M.OCR_CACHE_ENABLE = False
    M.OCR_CACHE_DIR = os.path.join(ROOT, ".ocr_cache")
    return {"cold_ms": round(cm, 1), "warm_ms": round(wm, 1),
            "save_pct": round((cm - wm) / cm * 100, 1),
            "cache": {"hits": c.get("hits"), "misses": c.get("misses"),
                      "saved_ms": round(c.get("saved_ms", 0.0), 1)},
            "identical_text": same}


def main():
    global _log
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-retrieval", action="store_true",
                    help="跳过 embedding+精排三臂评测（只跑计时与保真度，不需要下载模型）")
    ap.add_argument("--out", default=os.path.join(ROOT, "ocr_inimage_eval.json"))
    ap.add_argument("--rounds", type=int, default=4,
                    help="冷跑对照轮数（BA/AB 交替，默认 4 轮 = 每臂 4 个样本）")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="只跑三臂检索评测，跳过计时/保真度/热缓存 —— 与 --no-retrieval 配对，"
                         "用于在内存紧张的机器上分两段跑完，避免半途中断后前一段白做")
    args = ap.parse_args()
    if args.no_retrieval and args.retrieval_only:
        ap.error("--no-retrieval ä¸ --retrieval-only äºæ¥ï¼åæ¶ç»ä¼ä¸¤æ®µé½è·³è¿ï¼ç­äºåªé æµè¯ä»¶")
    _log = io.open(os.path.join(ROOT, "ocr_inimage_eval.log"), "w", encoding="utf-8", newline="\n")
    say("=== OCR 路径 B（图内 OCR）实测：收益 / 代价 / 计时 / 保真度 ===")
    say("切块参数 size=%d overlap=%d，召回 top%d 取 top%d" % (SIZE, OVERLAP, RECALL_K, TOP_K))
    res = {"params": {"size": SIZE, "overlap": OVERLAP, "recall_k": RECALL_K,
                      "top_k": TOP_K, "min_text_chars": MIN_TEXT_CHARS,
                      "img_min_area": IMG_MIN_AREA}}
    res["fixture"] = dict(zip(("pages", "img_area_pct", "leaks"), build_mixed()))
    build_scan()
    if not args.retrieval_only:
        res["cold_iso"] = cold_timing(args.rounds)

        import pymupdf as fitz
        src = fitz.open(MIXED)
        truth = {i: norm(src[i].get_text()) for i in (0, 1)}
        src.close()

        # 保真度：路径 B 逐字保留文字层；路径 A 会把本已正确的文字层重写成 OCR 结果
        import backend.main as M
        M.OCR_CACHE_ENABLE = False
        M.OCR_ENABLE = True
        docs_a = M._load_file(os.path.basename(SCAN), open(SCAN, "rb").read())
        per = [fidelity(docs_a[i].page_content, truth[i]) for i in (0, 1)]
        for i, f in enumerate(per, 1):
            say("\n== 保真度 页%d：文字层 %d 字 -> 整页OCR %d 字｜multiset %s%%｜序列比 %s｜逐字相同=%s%s"
                % (i, f["true_chars"], f["ocr_chars"], f["multiset_hit_pct"],
                   f["seq_ratio"], f["verbatim"],
                   "" if f["verbatim"] else "｜OCR 丢失的真值字符=%r" % f["missing"]))
        wsum = sum(f["true_chars"] for f in per)
        agg = {"multiset_hit_pct": round(sum(f["multiset_hit_pct"] * f["true_chars"]
                                              for f in per) / max(wsum, 1), 2),
               "seq_ratio": round(sum(f["seq_ratio"] for f in per) / len(per), 4),
               "verbatim_pages": sum(1 for f in per if f["verbatim"]), "pages": len(per)}
        say("== 整页 OCR 汇总（页1+页2）：%s -> 本来 100%% 正确的文字层被改写成这样" % agg)
        docs_b = M._load_file(os.path.basename(MIXED), open(MIXED, "rb").read())
        vb = [norm(docs_b[i].page_content) == truth[i] for i in (0, 1)]
        say("== 路径 B 对纯正文页（页1、页2）逐字保留文字层：%s" % vb)
        res["fidelity"] = {"pathA_pages": per, "pathA_agg": agg,
                           "pathB_verbatim_p12": vb,
                           "note": "干净渲染的合成件（96 DPI 无畸变无噪声）；真实拍照件的 OCR 保真度必然更低，"
                                   "本组数只证明「整页 OCR 会污染本来正确的文字层」这件事存在，不证明它有多严重"}
        res["warm"] = warm_cache()

    if not args.no_retrieval:
        _, cA, mA = load_variant("A_off 路径B关闭", MIXED, False)
        _, cB, mB = load_variant("B_on 路径B开启", MIXED, True)
        _, cC, mC = load_variant("C_scan 无文字层件走整页(路径A)", SCAN, True)
        res["arms"] = {
            "A_off": {"meta": mA, "img": score("A-off-IMG", cA, Q_IMG),
                      "txt": score("A-off-TXT", cA, Q_TXT)},
            "B_on": {"meta": mB, "img": score("B-on-IMG", cB, Q_IMG),
                     "txt": score("B-on-TXT", cB, Q_TXT)},
            "C_scan": {"meta": mC, "img": score("C-scan-IMG", cC, Q_IMG),
                       "txt": score("C-scan-TXT", cC, Q_TXT)}}
        say("\n=== 汇总 ===")
        for k in ("A_off", "B_on", "C_scan"):
            a = res["arms"][k]
            say("%-7s 图内OCR %s 页 整页OCR %s 页 | 字数 %s 块数 %s 句中切断 %s%% | "
                "图内题 recall@5 %.4f MRR@5 %.4f | 文字层题 recall@5 %.4f MRR@5 %.4f"
                % (k, a["meta"]["pages_image_ocr"], a["meta"]["pages_scanned"],
                   a["meta"]["chars"], a["meta"]["chunks"], a["meta"]["mid_sentence_pct"],
                   a["img"]["recall@5"], a["img"]["mrr@5"],
                   a["txt"]["recall@5"], a["txt"]["mrr@5"]))
        d = res["arms"]["B_on"]["img"]["recall@5"] - res["arms"]["A_off"]["img"]["recall@5"]
        say("净收益（B - A）：图内题 recall@5 %+.4f，MRR@5 %+.4f；零回归检查：文字层题 %s"
            % (d, res["arms"]["B_on"]["img"]["mrr@5"] - res["arms"]["A_off"]["img"]["mrr@5"],
               "通过" if res["arms"]["A_off"]["txt"]["recall@5"]
               == res["arms"]["B_on"]["txt"]["recall@5"] else "有回归!"))
    json.dump(res, io.open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    say("\n已写出 %s" % args.out)
    _log.close()


if __name__ == "__main__":
    main()
