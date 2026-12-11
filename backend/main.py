# -*- coding: utf-8 -*-
"""
RAG 后端（FastAPI）—— 包住两阶段检索管线，供 React 前端调用

端点：
  POST /api/upload   上传文档（txt/md/pdf/docx），切块 + 向量化
  POST /api/chat     提问 → 向量召回 top20 → cross-encoder 精排 → DeepSeek 生成

运行：uvicorn backend.main:app --reload --port 8000
"""
import os
import asyncio
from contextlib import asynccontextmanager
import io
import json
import re
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from email.header import decode_header

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

# ── torch 线程上限（并发不退化的关键）─────────────────────────────────
# bench_torch_threads.py 实测（i7-14650HX 16C24T，20 对/次，预热后 3 轮取中位）：
#   threads=24 单发 2473 ms；4 路并发每路 9679 ms（×3.91）；6 路 ×5.76
#   threads=8  单发 2371 ms（最快）；4 路并发 8636 ms（×3.64）；6 路 ×5.65
#   threads=4  单发 4381 ms（变慢）；4 路并发 9106 ms（×2.08）
#   threads=2  单发 7905 ms；4 路 ×1.14 —— 单发太慢，不划算
# 结论：routes/s 恒定在 0.41~0.47，说明 cross-encoder 是 CPU 硬瓶颈，
# 开更多线程只会让每个请求自己变慢，换不来吞吐。取 8 = 单发最快、并发最差最小。
TORCH_THREADS = int(os.environ.get("RAG_TORCH_THREADS", "8"))
os.environ.setdefault("OMP_NUM_THREADS", str(TORCH_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(TORCH_THREADS))
import torch
torch.set_num_threads(TORCH_THREADS)
torch.set_num_interop_threads(1)

try:                     # L1(内存) + L2(Redis) 两级缓存；Redis 不可用自动退回磁盘，不影响结果
    from . import redis_cache as _rc
    _CACHE = _rc.store
except Exception:
    try:
        import redis_cache as _rc
        _CACHE = _rc.store
    except Exception:
        _rc = None
        _CACHE = None

load_dotenv()

app = FastAPI(title="企业文档问答 Agent API")

# 允许 React 前端跨域调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 模型（进程级缓存，只加载一次）────────────────────────────────
_embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
# 向量库放内存，不给持久化目录：同名 collection 是 append 语义，
# 换文档时旧文档的向量还留在索引里会被召回，k > 实际块数时还会返回重复片段。
_kb_client = chromadb.Client(ChromaSettings(anonymized_telemetry=False))
_reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)

# ── 按文档格式选 chunk_size ───────────────────────────────────────
# 数值来自 rag_eval_chunksize3.py 的实测（26 题、精确余弦可复现、含配对显著性检验），
# 详见 RAG项目文档.md 第 6.4 节。先全部占位为 200，拿到数据后改成实测最优。
DEFAULT_CHUNK_SIZE = 200
CHUNK_SIZE_BY_FORMAT = {
    "txt": 400,    # 21 题实测唯一满分档（MRR 0.952 -> 1.000，配对 2 好 0 差）
    "md": 400,     # 与 txt 走同一解析分支，块结构只由换行决定，曲线可直接复用
    "docx": 200,   # 段落重组（丢空行）后 200 就满分；300 实测掉 4 题
    "pdf": 200,    # 连续切块 + 页码范围回算后 200 实测满分（逐页切块同 size 只有 0.921）
    "json": 300,   # 记录型文档：200 实测掉点（0.833），300/500 满分，取离坑更远的 300
}
# 给前端展示的一句话依据（全部来自 rag_eval_chunksize3/4.py 实测）
CHUNK_SIZE_NOTE_BY_FORMAT = {
    "txt": "长文档实测 400 满分：MRR 0.952→1.000",
    "md": "与 txt 同解析路径，沿用 400",
    "docx": "段落重组后 200 满分，300 反而掉点",
    "pdf": "连续切块 + 页码回算，200 满分",
    "json": "避开 200 的实测坑，300 满分",
}
CHUNK_SIZE_MEASURED_BY_FORMAT = {
    "txt": {"n": 21, "mrr@3": 1.000, "mrr@3_at_200": 0.952, "ctx_chars": 1104},
    "md": {"n": 21, "mrr@3": 1.000, "mrr@3_at_200": 0.952, "ctx_chars": 1104,
           "why": "复用 txt 曲线（同一 loader 分支）"},
    "docx": {"n": 21, "mrr@3": 1.000, "mrr@3_at_200": 1.000, "ctx_chars": 526},
    "pdf": {"n": 21, "mrr@3": 1.000, "mrr@3_at_200": 1.000, "ctx_chars": 888,
            "page_cut_rate": 0.0, "page_bounded_mrr@3": 0.921},
    "json": {"n": 6, "mrr@3": 1.000, "mrr@3_at_200": 0.833, "ctx_chars": 637},
}


def _format_of(filename: str) -> str:
    """把上传文件名归到一种格式；未知后缀按纯文本处理（和 _load_file 的兜底一致）。"""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext in ("json",):
        return "json"
    return ext if ext in CHUNK_SIZE_BY_FORMAT else "txt"


def _split_pdf_pages(docs: list[Document], size: int, overlap: int = 30) -> list[Document]:
    """PDF 连续切块 + 页码范围回算。

    旧做法是逐页切块，块不能跨页，于是每页页尾都多出一个人为的块边界。同一份内容
    （21 题 / size 200 / 精确余弦 / 同一 reranker）实测：连续切块 MRR@3 1.000，
    逐页切块 0.921（3 题被页边界拖后，p=0.25 方向一致但不显著），上下文只贵 6%
    （888 vs 834 字）；同一份内容转成 docx（无页边界）在 200 档就是 1.000，
    可以确认这 0.079 的差就是分页本身造成的。
    所以这里把各页文本拼回一整篇再切，切完按字符偏移量回算每块落在哪几页，
    溯源不丢：元数据带 page / page_end，前端显示「第 3-4 页」。
    """
    pages = [d.page_content for d in docs]
    joined = "\n".join(pages)
    bounds, off = [], 0
    for text in pages:
        bounds.append((off, off + len(text)))
        off += len(text) + 1                      # +1 是拼接用的 \n
    texts = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_text(joined)

    base_meta = dict(docs[0].metadata) if docs else {}
    base_meta.pop("page", None)
    base_meta.pop("page_label", None)
    chunks, cursor, misses = [], 0, 0
    for text in texts:
        idx = joined.find(text, cursor)
        if idx < 0:                               # 极少见：分隔符被吃掉导致取不到偏移，退回全局找
            idx = joined.find(text)
        if idx < 0:
            misses += 1
            chunks.append(Document(page_content=text, metadata=dict(base_meta)))
            continue
        cursor = idx + 1
        end = idx + len(text)
        hit = [n for n, (s, e) in enumerate(bounds) if s < end and e > idx]
        meta = dict(base_meta)
        meta["total_pages"] = len(pages)
        if hit:
            meta["page"] = hit[0]                 # 0 起算，与 PyMuPDFLoader 一致
            meta["page_end"] = hit[-1]
            meta["cross_page"] = hit[-1] != hit[0]
        chunks.append(Document(page_content=text, metadata=meta))
    if misses:
        print("[chunk] PDF 有 %d/%d 块定位不到字符偏移，这些块不带页码" % (misses, len(texts)))
    return chunks


def _pick_chunk_size(filename: str, chunk_size) -> tuple[int, str]:
    """chunk_size 传数字 = 手动；传 auto / 空 / 非法 = 按格式自动选。返回 (size, mode)。"""
    if chunk_size is not None:
        text = str(chunk_size).strip()
        if text.isdigit():
            return max(60, min(1000, int(text))), "manual"
    return CHUNK_SIZE_BY_FORMAT[_format_of(filename)], "auto"


# ── 会话状态（demo 简化：内存里只存一份当前文档）─────────────────
_state = {"vectorstore": None, "chunks": 0, "filename": "", "pages": None,
          "chunk_size": DEFAULT_CHUNK_SIZE, "chunk_mode": "auto", "headings": [],
          "collection": None, "ocr": None}


class ChatRequest(BaseModel):
    question: str
    recall_k: int = 20
    top_k: int = 3
    chunk_size: int = 200
    history: list[dict] = []   # 最近几轮对话 [{role, content}, ...]，用于查询改写
    # 评测/A-B 专用：跳过答案缓存。重复问题的耗时测量一旦被缓存抄近路，
    # p50/p95 就不再代表真实推理（rag_api_ab*.py / bench_async_ab2.py 全部传 True）。
    no_cache: bool = False


# ── 幻灯片版式 PDF 的版式修复 ────────────────────────────────────────
# 阈值与判据来自 rag_eval_pdf_final.py / rag_eval_pdf_hf.py 实测（数据见 实测输出_2026-11-24.md）：
# 只有过半页面「宽 > 高 ×1.2」（PPT/InDesign 导出的 16:9 幻灯片版式）才整篇重写，竖版 PDF 逐字不动。
PDF_SLIDE_ASPECT = 1.2
PDF_BAND_RATIO = 0.10        # 页眉页脚候选带：上下各 10%
PDF_COL_GAP_RATIO = 0.01     # 双栏成立的最小中缝宽度（占页宽比例）
PDF_REPEAT_PAGE_RATIO = 0.35  # 跨页重复阈值：至少 35% 页面出现才算页眉页脚


def _pdf_layout_pages(path: str) -> list[str] | None:
    """把幻灯片版式 PDF 按阅读顺序重排；普通竖版 PDF 返回 None（不改写原文）。

    做三件事：
      1. 剥页眉页脚 —— 位置在上下带里只是必要条件，还要跨页重复才算（竖版正文常顶到
         页边，纯按位置剥会把「三、考勤规定：」这类小标题和正文一起删掉）。
      2. 双栏重排 —— 幻灯片导出的 PDF 里页脚排在页首、右栏会插进左栏中间，
         实测 66 个逆序对、17 处相邻断裂；确认存在中缝且无块跨中线才重排。
      3. 块之间留空行，让切块落在段落边界上，不再是句子中间。
    """
    import math

    try:
        import pymupdf
    except ImportError:
        return None
    try:
        pdf = pymupdf.open(path)
    except Exception:
        return None
    try:
        pages = list(pdf)
        n = len(pages)
        if not n:
            return None
        blocks = [[b for b in pg.get_text("blocks") if "".join(b[4].split())] for pg in pages]

        def band(pi, b):
            h = pages[pi].rect.height
            return (b[1] + b[3]) / 2 < h * PDF_BAND_RATIO or (b[1] + b[3]) / 2 > h * (1 - PDF_BAND_RATIO)

        def shape(b):
            return re.sub(r"\s+", "", re.sub(r"\d+", "#", b[4]))[:60]

        wide = sum(1 for i, pg in enumerate(pages)
                   if pg.rect.height and pg.rect.width / pg.rect.height >= PDF_SLIDE_ASPECT)
        if wide < math.ceil(n / 2):
            return None                        # 竖版为主：一个字都不改

        seen: dict[str, set] = {}
        for pi, bs in enumerate(blocks):
            for b in bs:
                if band(pi, b):
                    seen.setdefault(shape(b), set()).add(pi)
        threshold = max(3, math.ceil(n * PDF_REPEAT_PAGE_RATIO))

        out = []
        for pi, bs in enumerate(blocks):
            pg = pages[pi]
            w, h = pg.rect.width, pg.rect.height
            keep = [b for b in bs if not (band(pi, b) and len(seen.get(shape(b), ())) >= threshold)]
            split, body = None, [b for b in bs if not band(pi, b)]
            if w / h >= PDF_SLIDE_ASPECT and len(body) >= 4:
                lft = [b for b in body if (b[0] + b[2]) / 2 < w / 2]
                rgt = [b for b in body if (b[0] + b[2]) / 2 >= w / 2]
                if lft and rgt:
                    gap = min(b[0] for b in rgt) - max(b[2] for b in lft)
                    mid = (min(b[0] for b in rgt) + max(b[2] for b in lft)) / 2
                    if gap >= w * PDF_COL_GAP_RATIO and not any(b[0] < mid < b[2] for b in body):
                        split = mid
            if split is None:
                ordered = keep
            else:
                ordered_body = [b for b in keep if not band(pi, b)]
                left = sorted([b for b in ordered_body if (b[0] + b[2]) / 2 < split], key=lambda b: b[1])
                right = sorted([b for b in ordered_body if (b[0] + b[2]) / 2 >= split], key=lambda b: b[1])
                edges = [b for b in keep if b not in ordered_body]
                ordered = left + right + edges
            out.append("\n\n".join(b[4].strip() for b in ordered).strip())
        return out
    finally:
        pdf.close()


# ── 扫描件 / 图片型 PDF：文字层不够用时才上 OCR ─────────────────────────
# 触发条件、阈值、DPI 全部来自实测（rag_eval_ocr_speed2.py / _e2e / rag_api_ab.py，
# 数字见 实测输出_2026-11-25-OCR.md）：
#   1) 12 页整页位图的扫描件，纯文字层链路提取到 0 字 —— 不是精度差，是直接失明；
#   2) RapidOCR 认字够用：DPI 96 整篇字符多重集命中 99.7%、序列相似度 0.976，
#      但每页 6~24 s（DPI96/4线程 7.1 s/页；线程不限反而 24.1 s/页，慢 3.4 倍），
#      所以只「按需触发」：文字层单页 < 30 字且页面真有 >=15% 版面位图才整页 OCR，
#      文字层正常但有大位图（>=12% 版面）才 OCR 那块图，其余一个字都不动；
#   3) OCR 返回的是检测框顺序，必须先过 ocr_utils.reading_order 重排再进切块；
#   4) 重排后还要按行间距补 \n\n 段落边界，否则切块器只能按字数硬切 ——
#      实测这一步把扫描件 10 题 MRR@5 从 0.9000 拉回 0.9500，与文字层逐项相等。
OCR_MIN_TEXT_CHARS = 30                    # 单页文字层有效字数低于它 → 判为扫描页
OCR_DPI = int(os.environ.get("RAG_OCR_DPI", "96"))   # 4 页扫描实测最优档；字迹细小可抬到 150（+30% 时间，指标不再涨）
OCR_THREADS = int(os.environ.get("RAG_OCR_THREADS", "4"))  # 2/8/24 线程实测都更慢（11.6/9.1/24.1 s/页 vs 8.6）
OCR_IMG_MIN_AREA = 0.12                    # 位图占版面比例阈值
OCR_SCAN_MIN_IMG_AREA = 0.15               # 扫描页判据：文字层薄的页还得真有大位图才算
OCR_IMG_MIN_CHARS = 8                      # 图内 OCR 至少这么多有效字才追加，挡掉噪声
OCR_IMG_MAX_PER_PAGE = 2                   # 每页最多 OCR 两张图，控制最坏耗时
OCR_ENABLE = os.environ.get("RAG_OCR", "on").strip().lower() != "off"
OCR_ORDER_TILT = os.environ.get("RAG_OCR_ORDER", "off").strip().lower() == "on"
# 行序重建（链式归并 + 分栏兜底 + 闸0）总开关，默认 off。
# 依据（实测输出_2026-12-01-行序重建.md）：真实件 8 档 x 5 臂 dseq 全 = +0.0000、额外 OCR 0 次、
# 纯装配 3.25 ms/页 —— 这是「零回归」证据；收益只在合成件 16 档上被证明（9 档严格变好、最大 +0.9913）。
# 收益未实测（缺纵向密集正文扫描件），所以先默认关；开了也只影响无文字层页的整页 OCR 装配。
OCR_NAME = "RapidOCR PP-OCRv3（onnxruntime，本地离线）"
_OCR_ENGINE = {"tried": False, "obj": None, "err": "", "load_ms": None}
_last_ocr_stats = {}


# --- OCR 结果落盘缓存 ---------------------------------------------------------
# 为什么要它：OCR 是纯函数——同一张页图 + 同一个模型 + 同一套重排阈值，输出必然逐字相同，
# 但每次上传都要为同一批页图重付推理时间（实测 12 页扫描件、96 dpi/4 线程、空闲机约 39 s）。
# 缓存按「页」不按「文件」，所以同一张图被重新打包进另一份 PDF 也照样命中。
# 键 = sha256(版本号 | dpi | 引擎名 | 页图 PNG 字节)，值 = reading_order 排好的行数组。
# 诚实口径：命中只省掉推理，页面渲染照跑（键本身就来自渲染结果）。实测渲染约 0.1 s/页、
# 推理约 4 s/页，省下的是九成五。saved_ms 记的是「上次真跑」的耗时，机器忙时写下的键会偏大。
# RAG_OCR_CACHE=off 可整块关掉做对照实验。
OCR_CACHE_ENABLE = os.environ.get("RAG_OCR_CACHE", "on").strip().lower() != "off"
OCR_CACHE_DIR = os.environ.get("RAG_OCR_CACHE_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".ocr_cache")
OCR_CACHE_VERSION = "ov2" + ("t" if OCR_ORDER_TILT else "")
# 缓存存的是「装配后」的行，所以装配规则一变旧档就必须自动失效：
# ov1 -> ov2 是这次接行序重建的失效位点，开关本身也进版本串（off=ov2 / on=ov2t），
# 这样同一份页图在两种装配下不会互相污染，也不再靠人工删缓存目录。
OCR_CACHE_MAX = int(os.environ.get("RAG_OCR_CACHE_MAX", "4000"))
OCR_ROW_KEYS = ("text", "cy", "cx", "x0", "x1", "score", "n", "band")
_ocr_cache_stats = {"hits": 0, "misses": 0, "saved_ms": 0.0, "fetch_ms": 0.0}
_ocr_order_stats = {"pages": 0, "applied": 0, "refused": {}}   # 仅 RAG_OCR_ORDER=on 时计数
_OCR_TILT_FN = {"tried": False, "obj": None, "err": ""}


def _reset_ocr_order_stats() -> None:
    _ocr_order_stats["pages"] = 0
    _ocr_order_stats["applied"] = 0
    _ocr_order_stats["refused"] = {}


def _reset_ocr_cache_stats() -> None:
    for k in _ocr_cache_stats:
        _ocr_cache_stats[k] = 0.0 if k.endswith("_ms") else 0
    if _CACHE is not None:
        _CACHE.counters_reset()


def _cache_counters() -> dict:
    """命中计数优先读 Redis（跨进程/跨 worker 聚合），读不到才退回本进程累加值。"""
    if _CACHE is not None:
        out = _CACHE.counters_read()
        if out:
            return out
    return {k: (round(v, 1) if k.endswith("_ms") else v) for k, v in _ocr_cache_stats.items()}


def _ocr_cache_key(img: bytes, dpi: int) -> str:
    """页图字节 -> 32 位键。clip（路径 B 的截图矩形）会改变 PNG 字节，所以两条链路共用一套键。"""
    import hashlib
    h = hashlib.sha256()
    h.update(("v=" + OCR_CACHE_VERSION + "|dpi=" + str(int(dpi)) + "|eng=" + OCR_NAME + "|").encode("utf-8"))
    h.update(img)
    return h.hexdigest()[:32]


def _ocr_cache_path(key: str) -> str:
    return os.path.join(OCR_CACHE_DIR, key + ".json")


_OCR_COUNT_CACHE = {"n": None, "b": 0, "ts": 0.0}
OCR_COUNT_TTL = float(os.environ.get("RAG_OCR_COUNT_TTL", "5"))


def _ocr_cache_count(force: bool = False) -> tuple[int, int]:
    """缓存目录的 (条目数, 字节数)。目录不存在返回 (0, 0)。

    为什么要加 TTL：这里原本是 listdir + 逐个 getsize，实测条目 10 -> 4000 时
    0.241 ms -> 383.526 ms；38 条时 1.487 ms。而 /api/health 每刷新一次就要在
    事件循环里跑一遍它。现在 5 秒内复用上一次结果，写缓存时增量维护计数，
    只有真要做 LRU 淘汰才 force=True 去实地数。
    """
    now = time.time()
    c = _OCR_COUNT_CACHE
    if not force and c["n"] is not None and (now - c["ts"]) < OCR_COUNT_TTL:
        return c["n"], c["b"]
    try:
        files = [x for x in os.listdir(OCR_CACHE_DIR) if x.endswith(".json")]
    except Exception:
        c.update(n=0, b=0, ts=now)
        return 0, 0
    total = 0
    for x in files:
        try:
            total += os.path.getsize(os.path.join(OCR_CACHE_DIR, x))
        except Exception:
            pass
    c.update(n=len(files), b=total, ts=now)
    return len(files), total


def _ocr_cache_row_ok(rows) -> bool:
    if not isinstance(rows, list):
        return False
    for r in rows:
        if not isinstance(r, dict):
            return False
        for k in OCR_ROW_KEYS:
            if k not in r:
                return False
    return True


def _ocr_cache_get(key: str):
    """命中返回 (rows, 上次真跑的 ms, 页宽, 页高)，未命中/坏档返回 None。
    顺序 L1 内存 -> L2 Redis -> L3 磁盘；Redis 命中顺手回填 L1。"""
    if not OCR_CACHE_ENABLE:
        return None
    if _CACHE is not None:
        val, tier = _CACHE.page_get(key)
        if val is not None and _ocr_cache_row_ok(val.get("rows")):
            tag = {"L1": "hits_l1_memory", "L2": "hits_l2_redis"}.get(str(tier), "hits_other")
            _ocr_cache_stats[tag] = _ocr_cache_stats.get(tag, 0) + 1
            if _CACHE is not None:
                _CACHE.counters_add(tag, 1)
            return (val["rows"], float(val.get("ms", 0.0)), int(val.get("w", 0)), int(val.get("h", 0)))
    try:
        with io.open(_ocr_cache_path(key), encoding="utf-8") as f:
            obj = json.load(f)
        rows = obj.get("rows")
        if not isinstance(rows, list) or obj.get("v") != OCR_CACHE_VERSION:
            return None
        if not _ocr_cache_row_ok(rows):
            return None
        # 磁盘命中要把结果回填进 L1/L2，否则进程重启后 Redis 永远是空的，
        # 「跨进程共享」这条主张就没有实现支撑（只做磁盘读的话，第二个 worker 依然全 miss）。
        _ocr_cache_stats["hits_l3_disk"] = _ocr_cache_stats.get("hits_l3_disk", 0) + 1
        if _CACHE is not None:
            _CACHE.page_put(key, obj)
            _CACHE.counters_add("hits_l3_disk", 1)
        return rows, float(obj.get("ms", 0.0)), int(obj.get("w", 0)), int(obj.get("h", 0))
    except Exception:
        return None


def _ocr_cache_put(key: str, rows, ms: float, w: int, h: int) -> None:
    """先写 .tmp 再 os.replace：断电/并发下不会留下半个 JSON。写失败只告警，不影响本次结果。"""
    if not OCR_CACHE_ENABLE:
        return
    try:
        os.makedirs(OCR_CACHE_DIR, exist_ok=True)
        payload = {"v": OCR_CACHE_VERSION, "ms": round(float(ms), 1), "w": int(w), "h": int(h),
                   "rows": [{k: r[k] for k in OCR_ROW_KEYS} for r in rows]}
        dst = _ocr_cache_path(key)
        with io.open(dst + ".tmp", "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(dst + ".tmp", dst)
        if _CACHE is not None:      # 进 Redis：进程重启 / 换 worker 之后照样命中
            _CACHE.page_put(key, payload)
        # 增量维护计数：写 1 个文件不该付一次全目录遍历
        _OCR_COUNT_CACHE["n"] = (_OCR_COUNT_CACHE["n"] or 0) + 1
        try:
            _OCR_COUNT_CACHE["b"] = (_OCR_COUNT_CACHE["b"] or 0) + os.path.getsize(dst)
        except Exception:
            pass
        _OCR_COUNT_CACHE["ts"] = time.time()
        if _OCR_COUNT_CACHE["n"] > OCR_CACHE_MAX:
            n, _b = _ocr_cache_count(force=True)
            entries = sorted((os.path.getmtime(os.path.join(OCR_CACHE_DIR, x)),
                              os.path.join(OCR_CACHE_DIR, x))
                             for x in os.listdir(OCR_CACHE_DIR) if x.endswith(".json"))
            for _t, victim in entries[:max(1, n // 10)]:
                try:
                    os.remove(victim)
                except Exception:
                    pass
    except Exception as e:
        print("[ocr-cache] 写入失败（不影响本次结果）-> " + type(e).__name__ + ": " + str(e))


def _ocr_cache_snapshot() -> dict:
    n, b = _ocr_cache_count()
    out = _cache_counters()
    for k in ("hits_l1_memory", "hits_l2_redis", "hits_l3_disk"):
        if k not in out:
            out[k] = _ocr_cache_stats.get(k, 0)
    out.update({"enabled": bool(OCR_CACHE_ENABLE), "version": OCR_CACHE_VERSION,
                "dpi": OCR_DPI, "entries": n, "bytes": b, "dir": OCR_CACHE_DIR})
    if _CACHE is not None:
        out["redis"] = _CACHE.snapshot()
    return out


try:                                       # 重排是纯函数，单独放 ocr_utils.py 便于单测
    from .ocr_utils import reading_order as _ocr_reading_order, page_text as _ocr_page_text
except Exception:
    try:
        from ocr_utils import reading_order as _ocr_reading_order, page_text as _ocr_page_text
    except Exception:
        try:
            import sys
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from ocr_utils import reading_order as _ocr_reading_order, page_text as _ocr_page_text
        except Exception:
            _ocr_reading_order = _ocr_page_text = None


def _ocr_nospace(text: str) -> int:
    """有效字数：删掉所有空白再数，和评测口径一致。"""
    return len(re.sub(r"\s+", "", text or ""))


def _ocr_shape(text: str) -> str:
    """版式行指纹：数字归一成 #、去空白、截 60 字。与文字层链路同一个口径。"""
    return re.sub(r"\s+", "", re.sub(r"\d+", "#", text or ""))[:60]


def _page_bitmap_ratio(pg) -> float:
    """页面上最大位图占版面面积的比例（无图返回 0.0）。

    为什么要它：字数少不等于扫描件。封面页、扉页本来就十几个字且没有图，
    纯按字数判会把它们误当扫描件整页 OCR —— 实测源 PDF 第 1 页（10 字 / 0 图）
    就被误触发过一次：白花 2.9 s，还把原文覆盖了。所以「字少」必须叠加「页上有大位图」。
    """
    try:
        imgs = pg.get_images(full=True)
    except Exception:
        return 0.0
    if not imgs:
        return 0.0
    area = float(pg.rect.width * pg.rect.height) or 1.0
    best = 0.0
    for info in imgs[:6]:
        try:
            rects = pg.get_image_rects(info[0])
        except Exception:
            continue
        for r in rects:
            try:
                best = max(best, float(r.get_area()) / area)
            except Exception:
                continue
    return round(best, 4)


def _ocr_engine():
    """懒加载 OCR 引擎。任何失败只记原因、不抛异常 —— 宁可退回纯文字层，
    也不能让 /api/upload 因为缺依赖而 500。"""
    if _OCR_ENGINE["tried"]:
        return _OCR_ENGINE["obj"]
    _OCR_ENGINE["tried"] = True
    if not OCR_ENABLE:
        _OCR_ENGINE["err"] = "RAG_OCR=off"
        return None
    if _ocr_reading_order is None:
        _OCR_ENGINE["err"] = "backend/ocr_utils.py 导入失败"
        return None
    try:
        import rapidocr_onnxruntime.utils as ru
        from onnxruntime import SessionOptions
        real, n = ru.InferenceSession, int(OCR_THREADS)

        class _Capped:
            """rapidocr_onnxruntime 没有线程参数可传，只能掉包它内部的 InferenceSession。
            不限线程 OCR 会吃满全部核心，把同进程里的问答请求一起拖慢。"""

            def __new__(cls, path, sess_options=None, providers=None, **kw):
                so = sess_options or SessionOptions()
                so.intra_op_num_threads = n
                so.inter_op_num_threads = 1
                return real(path, sess_options=so, providers=providers, **kw)

        ru.InferenceSession = _Capped
        try:
            from rapidocr_onnxruntime import RapidOCR
            t0 = time.time()
            _OCR_ENGINE["obj"] = RapidOCR()
        finally:
            ru.InferenceSession = real
        _OCR_ENGINE["load_ms"] = round((time.time() - t0) * 1000, 1)
        print("[ocr] %s 就绪：加载 %.0f ms，线程 %d，DPI %d"
              % (OCR_NAME, _OCR_ENGINE["load_ms"], n, OCR_DPI))
    except Exception as e:
        _OCR_ENGINE["obj"] = None
        _OCR_ENGINE["err"] = "%s: %s" % (type(e).__name__, e)
        print("[ocr] OCR 不可用，自动退回纯文字层 →", _OCR_ENGINE["err"])
    return _OCR_ENGINE["obj"]


def _ocr_tilt_fn():
    """惰性加载 backend/ocr_geo.reading_order_tilt（默认关时永不 import，零副作用）。"""
    if _OCR_TILT_FN["obj"] is None and not _OCR_TILT_FN["tried"]:
        _OCR_TILT_FN["tried"] = True
        try:
            from .ocr_geo import reading_order_tilt as fn
        except Exception:
            try:
                from ocr_geo import reading_order_tilt as fn
            except Exception:
                try:
                    import sys
                    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                    from ocr_geo import reading_order_tilt as fn
                except Exception as e:
                    _OCR_TILT_FN["err"] = "%s: %s" % (type(e).__name__, e)
                    fn = None
        _OCR_TILT_FN["obj"] = fn
    return _OCR_TILT_FN["obj"]


def _ocr_assemble(res, w, h, pno):
    """把 OCR 原始结果装配成行：默认走生产老路，只有开关打开才试行序重建。

    任何异常都退回生产装配 —— 行序重建是「可能更好」的旁路，不许把整页 OCR 拖下水。
    """
    if not OCR_ORDER_TILT:
        return _ocr_reading_order(res, w, h)
    try:
        fn = _ocr_tilt_fn()
        if fn is None:                       # 惰性导入失败也不能拖垮这一页
            return _ocr_reading_order(res, w, h)
        rows, info = fn(res, w, h)
        _ocr_order_stats["pages"] += 1
        if info.get("applied"):
            _ocr_order_stats["applied"] += 1
        else:
            rsn = str(info.get("reason", "unknown"))
            _ocr_order_stats["refused"][rsn] = _ocr_order_stats["refused"].get(rsn, 0) + 1
        return rows
    except Exception as e:
        print("[ocr] 第 %d 页行序重建失败，退回生产装配：%s: %s" % (pno + 1, type(e).__name__, e))
        return _ocr_reading_order(res, w, h)


def _ocr_rows(page, pno, clip=None, dpi=None):
    """渲染（整页或指定矩形）-> OCR -> 按阅读顺序的行。返回 (rows, ms)，失败返回 None。

    ms 口径：真跑时是「渲染 + 推理」；缓存命中时只有「渲染 + 读盘」，
    上一次真跑的耗时另存在 saved_ms 里，两者不要混着引用。
    """
    eng = _ocr_engine()
    if eng is None:
        return None
    try:
        t0 = time.time()
        use_dpi = int(dpi or OCR_DPI)
        pix = page.get_pixmap(dpi=use_dpi, clip=clip) if clip is not None else page.get_pixmap(dpi=use_dpi)
        img = pix.tobytes("png")
        render_ms = (time.time() - t0) * 1000.0
        key = _ocr_cache_key(img, use_dpi)
        hit = _ocr_cache_get(key)
        if hit is not None:
            rows, old_ms, _w, _h = hit
            took_ms = (time.time() - t0) * 1000.0
            _ocr_cache_stats["hits"] += 1
            _ocr_cache_stats["saved_ms"] += old_ms
            _ocr_cache_stats["fetch_ms"] += took_ms
            if _CACHE is not None:      # 计数进 Redis，否则多 worker 各自汇报各自的命中率
                _CACHE.counters_add("hits", 1)
                _CACHE.counters_add("saved_ms", old_ms)
                _CACHE.counters_add("fetch_ms", took_ms)
            return rows, round(took_ms, 1), True
        _ocr_cache_stats["misses"] += 1
        if _CACHE is not None:
            _CACHE.counters_add("misses", 1)
        res, _el = eng(img)
        rows = _ocr_assemble(res, pix.width, pix.height, pno)
        ms = round((time.time() - t0) * 1000.0, 1)
        _ocr_cache_put(key, rows, ms, pix.width, pix.height)
        return rows, ms, False
    except Exception as e:
        print("[ocr] 第 %d 页 OCR 失败：%s: %s" % (pno + 1, type(e).__name__, e))
        return None


def _apply_ocr(path: str, docs, out: dict = None) -> dict:
    # out: 本次调用的统计落点。并发上传时不能只靠 _last_ocr_stats 传话——
    # 两个请求会互相覆盖，A 的响应里会带上 B 的 OCR 数字。
    # 不传 out 的旧调用（15 个 rag_eval_* 脚本）照旧读 _last_ocr_stats。
    """给 PDF 补 OCR，两条链路：
       A 整页 —— 文字层 < OCR_MIN_TEXT_CHARS 的页（扫描件、图片型 PPT 导出）：整页 OCR 覆写；
       B 图内 —— 文字层正常但页面有占版面 >= OCR_IMG_MIN_AREA 的位图（截图里的表格/文字）：
         只 OCR 那块图，正文末尾追加「〔图内文字〕」。
       页眉页脚沿用文字层链路的规矩：落在上下 10% 带里只是必要条件，还要跨页重复才删。
    """
    import math

    stats = {"engine": OCR_NAME, "dpi": OCR_DPI, "threads": OCR_THREADS,
             "min_text_chars": OCR_MIN_TEXT_CHARS, "pages_total": len(docs),
             "pages_scanned": 0, "pages_image_ocr": 0, "chars_added": 0,
             "header_rows_dropped": 0, "ms": 0.0, "skipped": "",
             "pages_thin": 0, "pages_thin_no_bitmap": 0, "min_scan_img_area": OCR_SCAN_MIN_IMG_AREA,
             "cache": {}, "per_page_ms": [], "order": {}}
    _reset_ocr_cache_stats()
    _reset_ocr_order_stats()

    def finish():
        try:
            import hashlib
            stats["text_sha"] = hashlib.sha256(
                "\n\n".join(d.page_content for d in docs).encode("utf-8")).hexdigest()[:16]
        except Exception:
            stats["text_sha"] = ""
        stats["cache"] = _ocr_cache_snapshot()
        stats["order"] = {"enabled": bool(OCR_ORDER_TILT),
                              "tilt_ready": _ocr_tilt_fn() is not None,
                              "tilt_err": _OCR_TILT_FN["err"],
                              **{k: v for k, v in _ocr_order_stats.items()}}
        target = out if out is not None else _last_ocr_stats
        target.clear()
        target.update(stats)
        if out is not None:                 # 顺手同步全局，给不看返回值的旧调用兜底
            _last_ocr_stats.clear()
            _last_ocr_stats.update(stats)
        c = stats["cache"]
        print("[ocr] %s：整页 OCR %d/%d 页（薄字页 %d，其中无位图跳过 %d），图内 OCR %d 页，"
                "新增 %d 字，剥版式行 %d 行，OCR 耗时 %.1f s｜缓存 %d/%d 命中，省 %.1f s（目录 %d 条 / %.1f MB）"
              % (("跳过(" + stats["skipped"] + ")") if stats["skipped"] else "完成",
                 stats["pages_scanned"], stats["pages_total"], stats["pages_thin"],
                 stats["pages_thin_no_bitmap"], stats["pages_image_ocr"],
                 stats["chars_added"], stats["header_rows_dropped"], stats["ms"] / 1000.0,
                 c["hits"], c["hits"] + c["misses"], c["saved_ms"] / 1000.0,
                 c["entries"], c["bytes"] / 1048576.0))
        return stats

    if not OCR_ENABLE:
        stats["skipped"] = "RAG_OCR=off"
        return finish()
    eng = _ocr_engine()
    if eng is None or _ocr_reading_order is None:
        stats["skipped"] = _OCR_ENGINE["err"] or "ocr unavailable"
        return finish()
    try:
        import pymupdf
    except ImportError:
        stats["skipped"] = "no pymupdf"
        return finish()
    try:
        pdf = pymupdf.open(path)
    except Exception as e:
        stats["skipped"] = "open failed: %s" % e
        return finish()
    try:
        pages = list(pdf)
        # A. 整页 OCR：两个条件缺一不可 —— 文字层薄 且 页面上真有大位图，才算扫描页
        scanned, thin_no_img = {}, 0
        for i in range(min(len(pages), len(docs))):
            pg = pages[i]
            if _ocr_nospace(pg.get_text()) >= OCR_MIN_TEXT_CHARS:
                continue
            ratio_img = _page_bitmap_ratio(pg)
            stats["pages_thin"] += 1
            if ratio_img < OCR_SCAN_MIN_IMG_AREA:
                thin_no_img += 1          # 封面/扉页/真空白页：一个字都不动
                continue
            got = _ocr_rows(pg, i)
            if not got or not got[0]:
                continue
            rows, ms, hit = got
            stats["ms"] += ms
            stats["per_page_ms"].append([i + 1, "full", round(ms, 1), bool(hit)])
            scanned[i] = rows
        drop = set()
        if len(scanned) >= 3:
            seen = {}
            for i, rows in scanned.items():
                for r in rows:
                    if r["band"]:
                        seen.setdefault(_ocr_shape(r["text"]), set()).add(i)
            threshold = max(2, math.ceil(len(scanned) * PDF_REPEAT_PAGE_RATIO))
            drop = {k for k, v in seen.items() if len(v) >= threshold}
        for i, rows in scanned.items():
            kept = [r for r in rows if not (r["band"] and _ocr_shape(r["text"]) in drop)]
            stats["header_rows_dropped"] += len(rows) - len(kept)
            text = _ocr_page_text(kept)[0].strip()   # 段落边界插 \n\n，切块器才有地方落脚
            d = docs[i]
            before = _ocr_nospace(d.page_content)
            d.page_content = text
            d.metadata["ocr"] = True
            d.metadata["page_kind"] = "scanned"
            stats["chars_added"] += max(0, _ocr_nospace(text) - before)
        stats["pages_scanned"] = len(scanned)
        stats["pages_thin_no_bitmap"] = thin_no_img
        # B. 图内文字：文字层正常、但页面上有大位图的页
        for i in range(min(len(pages), len(docs))):
            if i in scanned:
                continue
            pg = pages[i]
            imgs = pg.get_images(full=True)
            if not imgs:
                continue
            area = float(pg.rect.width * pg.rect.height) or 1.0
            adds, done = [], []
            for info in imgs[:4]:
                try:
                    rects = pg.get_image_rects(info[0])
                except Exception:
                    continue
                for rect in rects:
                    if rect.width <= 0 or rect.height <= 0:
                        continue
                    if any(rect.intersects(old) for old in done):
                        continue
                    if rect.get_area() / area < OCR_IMG_MIN_AREA:
                        continue
                    done.append(rect)
                    got = _ocr_rows(pg, i, clip=rect)
                    if not got:
                        continue
                    rows, ms, hit = got
                    stats["ms"] += ms
                    stats["per_page_ms"].append([i + 1, "image", round(ms, 1), bool(hit)])
                    body = _ocr_page_text(rows)[0].strip()
                    if _ocr_nospace(body) >= OCR_IMG_MIN_CHARS:
                        adds.append(body)
                    if len(adds) >= OCR_IMG_MAX_PER_PAGE:
                        break
                if len(adds) >= OCR_IMG_MAX_PER_PAGE:
                    break
            if adds:
                d = docs[i]
                d.page_content = (d.page_content.rstrip() + "\n\n"
                                  + "\n\n".join("〔图内文字〕" + a for a in adds)).strip()
                d.metadata["ocr"] = True
                d.metadata["page_kind"] = "mixed"
                stats["pages_image_ocr"] += 1
                stats["chars_added"] += sum(_ocr_nospace(a) for a in adds)
        for d in docs:
            d.metadata.setdefault("page_kind", "text")
    finally:
        pdf.close()
    return finish()


def _ocr_status(count_entries: int = None, redis_snap: dict = None) -> dict:
    """给 /api/health 和 /api/upload 用的引擎状态（不触发加载）。

    传了 count_entries / redis_snap 就完全不碰磁盘和网络：异步路径请用 _ocr_status_a()，
    不要在事件循环里数目录、不要在协程里做同步 Redis 往返。
    """
    return {"engine": OCR_NAME, "enabled": bool(OCR_ENABLE), "ready": bool(_OCR_ENGINE["obj"]),
            "tried": bool(_OCR_ENGINE["tried"]), "load_ms": _OCR_ENGINE["load_ms"],
            "err": _OCR_ENGINE["err"], "dpi": OCR_DPI, "threads": OCR_THREADS,
            "min_text_chars": OCR_MIN_TEXT_CHARS, "img_min_area": OCR_IMG_MIN_AREA,
            "reorder": _ocr_reading_order is not None, "order_tilt_enabled": bool(OCR_ORDER_TILT),
            "cache_enabled": bool(OCR_CACHE_ENABLE), "cache_dir": OCR_CACHE_DIR,
            "cache_entries": (_ocr_cache_count()[0] if count_entries is None else count_entries),
            "cache_tiers": (["L1", "L2", "L3"] if _CACHE is not None else ["L1", "L3"]),
            "redis": (redis_snap if redis_snap is not None
                      else (_CACHE.snapshot() if _CACHE is not None else {"enabled": False}))}


async def _ocr_status_a() -> dict:
    """异步版引擎状态：数目录 + Redis 往返全部挪到线程里，事件循环一毫秒都不占。"""
    n, _b = await asyncio.to_thread(_ocr_cache_count)
    snap = await _CACHE.asnapshot() if _CACHE is not None else {"enabled": False}
    return _ocr_status(count_entries=n, redis_snap=snap)


def _load_file(filename: str, raw: bytes, stats_out: dict = None) -> list[Document]:
    name = filename.lower()
    if name.endswith(".pdf"):
        from langchain_community.document_loaders import PyMuPDFLoader

        # PDF 走 PyMuPDF 逐页抽取：每页一个 Document，页码等元数据会被后续切块继承
        fd, tmp = tempfile.mkstemp(suffix=".pdf")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            docs = PyMuPDFLoader(tmp).load()
            sink = stats_out if stats_out is not None else _last_ocr_stats
            sink.clear()
            fixed = _pdf_layout_pages(tmp)
            if fixed is not None and len(fixed) == len(docs):
                for d, text in zip(docs, fixed):
                    if text:
                        d.page_content = text
                print("[layout] PDF 判为幻灯片版式，已剥页眉页脚 + 双栏重排：%d 页" % len(docs))
            _apply_ocr(tmp, docs, out=stats_out)   # 文字层不够的页 / 大位图 → 按需 OCR；失败自动跳过
            return docs
        finally:
            os.unlink(tmp)
    if name.endswith(".docx"):
        import docx
        d = docx.Document(io.BytesIO(raw))
        text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
        return [Document(page_content=text)]
    return [Document(page_content=raw.decode("utf-8", errors="ignore"))]


def _clean_filename(name: str) -> str:
    """还原被按 RFC 2047 编码上传的非 ASCII 文件名（中文文件名会变成 =?utf-8?B?...?=）。
    不还原的话 _load_file 认不出 .pdf / .docx 后缀，会退化成按纯文本解析。"""
    if not name or not (name.startswith("=?") and "?=" in name):
        return name
    try:
        return "".join(
            part.decode(enc or "utf-8") if isinstance(part, bytes) else part
            for part, enc in decode_header(name)
        )
    except Exception:
        return name


def _to_source(doc: Document, score) -> dict:
    """整理精排后的片段：PDF 片段带页码可溯源，其他格式则不返回该字段。"""
    meta = doc.metadata or {}
    source = {"score": round(float(score), 4), "content": doc.page_content}
    if meta.get("page") is not None:
        source["page"] = int(meta["page"]) + 1        # 前端按 1 起算展示
        if meta.get("page_end") is not None and int(meta["page_end"]) != int(meta["page"]):
            source["page_end"] = int(meta["page_end"]) + 1
        source["total_pages"] = meta.get("total_pages")
        for key in ("title", "author"):
            if meta.get(key):
                source[key] = meta[key]
    return source


# ── 建议问题：从文档自身结构派生，避免空状态示例与已加载文档不搭 ─────
_HEADING_PATTERNS = [
    re.compile(r"^第\s*[0-9一二三四五六七八九十百零〇]{1,8}\s*[章节篇部条]\s*[：:、.．]?\s*(.+)$"),
    re.compile(r"^[0-9一二三四五六七八九十]{1,4}\s*[、.．)]\s*(.+)$"),
    re.compile(r"^#{1,6}\s*(.+)$"),
    re.compile(r'^"([^"]{2,20})"\s*:'),
    re.compile(r"^【(.{2,20})】$"),
]
# 正文里出现「数字 + 单位」的章节，最适合问数额，比泛泛的「讲了什么」更像真实提问
_NUMERIC_UNIT = re.compile(r"\d+\s*(元|天|小时|分钟|个月|月|年|周|次|人|%|％|倍|台|份|条|项)")
_QUESTION_TEMPLATES = [
    "「{h}」讲了什么？",
    "关于「{h}」有哪些要点？",
    "「{h}」有什么具体要求？",
    "「{h}」适用于哪些情况？",
]
_GENERIC_QUESTIONS = [
    "这份文档主要讲了什么？",
    "有哪些关键的数字或标准？",
    "能帮我总结几个要点吗？",
    "哪些内容最需要注意？",
]


def _clean_heading(text: str):
    """把一行候选标题压成纯话题词：去 markdown / emoji，截到第一个冒号或句号，限长。"""
    t = text.strip().strip("#").strip().replace("**", "").replace("`", "").replace('"', "")
    t = re.split(r"[：:。；;！!？?]", t)[0]
    t = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9 \u3000·/&+-]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not (2 <= len(t) <= 14):
        return None
    if re.search(r"\d{3,}", t):        # 长数字串多半是正文不是标题
        return None
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", t):
        return None                    # JSON 字段名（name / price / products）是结构不是话题
    return t


def _extract_headings(docs) -> list[dict]:
    """扫描解析后的正文，按「第X章 / 一、 / # / "key": / 【】」等结构行抽话题词，保序去重。"""
    found = []
    seen = set()
    for doc in docs:
        lines = [ln.strip() for ln in (doc.page_content or "").splitlines()]
        for i, line in enumerate(lines):
            if len(found) >= 8:
                return found
            if not (2 <= len(line) <= 40):
                continue
            hit = None
            for pat in _HEADING_PATTERNS:
                hit = pat.match(line)
                if hit:
                    break
            if not hit:
                continue
            title = _clean_heading(hit.group(1))
            if not title or title in seen:
                continue
            seen.add(title)
            # 只看这一节开头（本行冒号之后 + 紧随两行），否则整节任意数字都会命中
            head = line.split("：", 1)[-1] if "：" in line else ""
            body = " ".join([head] + lines[i + 1:i + 3])
            found.append({"title": title, "numeric": bool(_NUMERIC_UNIT.search(body))})
    return found


def _build_suggestions(headings: list[dict]) -> dict:
    """标题够就用标题（最贴合当前文档），不足用通用问题补齐到 4 条。"""
    items = []
    numeric_used = 0
    for idx, h in enumerate(headings[:4]):
        if h["numeric"] and numeric_used < 2:      # 全问「数额是多少」会显得机械，最多两条
            items.append("「%s」的标准或数额是多少？" % h["title"])
            numeric_used += 1
        else:
            items.append(_QUESTION_TEMPLATES[idx % len(_QUESTION_TEMPLATES)].format(h=h["title"]))
    source = "heading" if items else "generic"
    for q in _GENERIC_QUESTIONS:
        if len(items) >= 4:
            break
        if q not in items:
            items.append(q)
            source = "mixed" if source == "heading" else source
    return {"source": source, "items": items}


async def _ingest_document(filename: str, raw: bytes, chunk_size: str = "auto",
                       collection: str = None) -> dict:
    """解析 -> 切块 -> 建索引 -> 切 _state 的唯一入口。

    公开演示实例（RAG_PUBLIC_DEMO=on）封了 /api/upload，而向量库又是内存 Chroma（重启即空），
    所以演示语料必须在 startup 里走这同一条路径预置进来 —— 键、切块参数、统计口径和真实上传完全一致。
    """
    size, mode = _pick_chunk_size(filename, chunk_size)
    fmt = _format_of(filename)
    # 解析 / OCR / 切块 / encode 全是同步重活（扫描件冷跑实测 ~92 s），
    # 原来直接写在 async def 里 —— 上传期间整个服务对所有请求都失联。挪到线程里跑。
    ocr_stats = {}                         # 每请求一份，避免并发上传串台
    if ASYNC_ENABLED:
        docs = await _run_cpu(_load_file, filename, raw, ocr_stats)
        if _format_of(filename) == "pdf":
            chunks = await _run_cpu(_split_pdf_pages, docs, size)   # 跨页连续切块 + 页码范围回算
        else:
            chunks = await _run_cpu(
                lambda: RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=30).split_documents(docs))
    else:
        docs = _load_file(filename, raw, ocr_stats)
        if _format_of(filename) == "pdf":
            chunks = _split_pdf_pages(docs, size)
        else:
            chunks = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=30).split_documents(docs)
    if not chunks:                    # 扫描件在没有 OCR 的情况下会解析出 0 字，以前是直接把空列表塞给 Chroma
        raise HTTPException(status_code=400,
                            detail="文档里没解析到可检索的文字：可能是纯图片 PDF，OCR 也没能补上")
    # 默认每次新建随机 collection：换文档即换键，旧答案自然作废（不会把 A 库的答案给 B 库）。
    # 例外是演示预置语料 —— 它会传一个内容哈希派生的稳定名，否则进程一重启键就变，
    # Redis 里存着的答案缓存全部作废（实测重启后旧问退回 2,667.5 ms 冷算）。
    collection = collection or ("doc-" + uuid.uuid4().hex[:12])
    # 两个上传同时改 _state / 同时删对方刚建的 collection 会留下孤儿索引，所以索引切换单飞。
    async with _INDEX_LOCK:
        if ASYNC_ENABLED:
            vs_new = await _run_cpu(
                lambda: Chroma.from_documents(chunks, _embeddings, client=_kb_client, collection_name=collection))
        else:
            vs_new = Chroma.from_documents(chunks, _embeddings, client=_kb_client, collection_name=collection)
        previous = _state["collection"]
        _state["vectorstore"] = vs_new
        _state["collection"] = collection
        if previous:                   # 先建新再删旧，失败时不至于把索引清空
            try:
                await asyncio.to_thread(_kb_client.delete_collection, previous)
            except Exception:
                pass
    _state["chunks"] = len(chunks)
    _state["filename"] = filename
    _state["chunk_size"] = size
    _state["chunk_mode"] = mode
    # 只有 PDF 是逐页加载的，页数才有意义；txt / docx 整篇算一个 Document
    _state["pages"] = len(docs) if filename.lower().endswith(".pdf") else None
    _state["ocr"] = dict(ocr_stats) if fmt == "pdf" else None
    _state["headings"] = _extract_headings(docs)
    return {"filename": filename, "collection": collection, "chunks": len(chunks), "pages": _state["pages"],
            "format": fmt, "chunk_size": size, "chunk_mode": mode,
            "chunk_note": CHUNK_SIZE_NOTE_BY_FORMAT[fmt],
            "ocr": _state["ocr"], "ocr_status": await _ocr_status_a(),
            "suggestions": _build_suggestions(_state["headings"])}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), chunk_size: str = Form("auto")):
    if PUBLIC_DEMO:
        raise HTTPException(status_code=403, detail="演示实例为只读：知识库已锁定，不支持上传替换。")
    raw = await file.read()
    filename = _clean_filename(file.filename)
    return await _ingest_document(_clean_filename(file.filename), raw, chunk_size)


# ── 分段耗时埋点：回答「慢在哪一段」，不再靠离线推算 ─────────────────
# 为什么进 Redis：这份日志原本是单进程 list ——
#   (a) --reload / 重启即清零，前端「慢在哪一段」的 p50/p95 直接回到样本 0；
#   (b) 多 worker 时各记各的，聚合出来的分位数只代表碰巧命中那个进程的那部分请求。
# 存成 Redis LIST + LTRIM 保留上限，读的时候现算分位数。Redis 不可用退回本进程 list。
_timing_log: list[dict] = []
TIMING_LOG_MAX = int(os.environ.get("RAG_TIMING_LOG_MAX", "200"))
_TIMING_KEYS = ("rewrite_ms", "recall_ms", "rerank_ms", "generate_ms", "total_ms")


def _percentile(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 1)


async def _record_timing(**kw):
    row = {}
    for k, v in kw.items():
        row[k] = round(v, 1) if k.endswith("_ms") else v
    if _CACHE is not None:
        # LPUSH+LTRIM+EXPIRE 走 pipeline 并挪出事件循环；失败自动退回下面的本进程 list
        await _CACHE.atiming_append(row, TIMING_LOG_MAX)
    _timing_log.append(row)
    if len(_timing_log) > TIMING_LOG_MAX:
        del _timing_log[:-TIMING_LOG_MAX]
    print("[timings] " + "  ".join("%s=%s" % (k, row.get(k)) for k in _TIMING_KEYS), flush=True)
    return row


async def _timing_rows():
    """读全量（上限 TIMING_LOG_MAX）计时行：Redis 优先，退回本进程 list。"""
    if _CACHE is not None:
        rows = await _CACHE.atiming_rows(TIMING_LOG_MAX)
        if rows:
            return rows
    return list(_timing_log)


async def _last_timing():
    if _CACHE is not None:
        rows = await _CACHE.atiming_rows(1)
        if rows:
            return rows[0]
    return _timing_log[-1] if _timing_log else {}


_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "你是查询改写助手。根据上一轮问题，把用户含糊的追问改写成完整独立的问题（用于检索）。只输出改写后的问题，不要解释、不要加引号。"),
    ("human", "上一轮问题：{turn1}\n当前追问：{followup}\n改写后的完整问题："),
])


def _rewrite_target(history: list[dict], question: str):
    """返回 (last_user, 是否需要改写)。history 为空或没有 user 轮就不用改写，省一次 LLM 调用。"""
    if not history:
        return None, False
    last_user = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
    if not last_user:
        return None, False
    return last_user, True


def _rewrite_question(history: list[dict], question: str) -> str:
    """用对话历史把含糊追问改写成完整独立问题（用于检索）。同步版，只给 RAG_ASYNC=off 对照用。"""
    last_user, need = _rewrite_target(history, question)
    if not need:
        return question
    try:
        out = (_REWRITE_PROMPT | _get_chat_llm()).invoke(
            {"turn1": last_user, "followup": question})
        return out.content.strip() or question
    except Exception:
        return question  # 改写失败就退回原问题


async def _rewrite_question_async(history: list[dict], question: str) -> str:
    """同上，但走 ainvoke：这几秒不占事件循环。"""
    last_user, need = _rewrite_target(history, question)
    if not need:
        return question
    try:
        out = await (_REWRITE_PROMPT | _get_chat_llm()).ainvoke(
            {"turn1": last_user, "followup": question})
        return out.content.strip() or question
    except Exception:
        return question


# ── 并发闸 ────────────────────────────────────────────────────────
# 为什么要有这个：原本 async def chat 里全是同步调用 ——
#   .invoke() 是同步 HTTP（实测 3211 ms）、_reranker.predict 是同步 CPU（969 ms）、
#   similarity_search 也是同步。它们在事件循环线程里跑，等于把循环整个占住：
#   实测 4 个并发请求的完成时间是 3216/6221/9339/12607 ms 的等差阶梯，
#   wall4 / wall1 = 4.09 倍 —— 这不是并发，是排队。
# 规矩：网络 I/O 走 ainvoke（真异步，不占循环）；CPU 密集走 asyncio.to_thread（挪出循环）。
# RAG_ASYNC=off 可以整块退回旧的同步写法，用来做 A/B 对照。
ASYNC_ENABLED = os.environ.get("RAG_ASYNC", "on").strip().lower() != "off"
# to_thread 用有界线程池：BLAS/onnx 每个线程都会吃满核，线程开太多只会互相抢内存带宽。
_CPU_WORKERS = int(os.environ.get("RAG_CPU_WORKERS", "2"))  # 实测 1/2/4 的 4 并发 wall 都是 ~13.8 s：吞吐与线程数无关，取 2 换更可控的 p95
_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "严格根据下面资料回答，资料没有就明确说未提及，不要编造。\n\n资料：\n{context}"),
    ("human", "{question}"),
])
_CHAT_LLM = {"obj": None}


def _get_chat_llm():
    """ChatDeepSeek 内部持有 httpx 连接池，每个请求新建会把 TLS 握手付一遍。进程级复用。"""
    if _CHAT_LLM["obj"] is None:
        _CHAT_LLM["obj"] = ChatDeepSeek(model="deepseek-chat")
    return _CHAT_LLM["obj"]
_INDEX_LOCK = asyncio.Lock()      # 索引写入单飞：避免两个上传同时改 _state / 同时删旧 collection
_torch_sem = None                 # 延迟建，绑到运行中的 loop


def _sem():
    global _torch_sem
    if _torch_sem is None:
        _torch_sem = asyncio.Semaphore(_CPU_WORKERS)
    return _torch_sem


async def _run_cpu(fn, *args, **kw):
    """把同步 CPU 调用挪出事件循环；信号量限制同时在跑的推理数。"""
    async with _sem():
        return await asyncio.to_thread(fn, *args, **kw)


# ── 准入闸（backpressure）──────────────────────────────────────────
# bench_torch_threads.py 实测：4 路并发时精排吞吐仍是 0.46 路/s，和串行一样。
# 也就是说放更多请求进来不会更快，只会让每个请求的 p95 一起变差（单发 2.4 s
# → 4 并发 8.6 s → 6 并发 13.4 s）。所以这里主动限流：超过 MAX_CHATS 就排队，
# 并把"排了多久"记下来 —— 慢要慢得可解释，而不是让调用方自己猜。
MAX_CHATS = int(os.environ.get("RAG_MAX_CHATS", "3"))

# 公开演示模式（RAG_PUBLIC_DEMO=on）：只读问答。
# 两个动机：① 本服务是「单知识库槽位」设计，任何访客上传都会把当前库顶掉；
# ② 每个问题都在花部署者的 DeepSeek 额度。公网暴露时必须锁死这两件事。
PUBLIC_DEMO = os.environ.get("RAG_PUBLIC_DEMO", "off").strip().lower() != "off"
DEMO_CHAT_CAP = int(os.environ.get("RAG_DEMO_CHAT_CAP", "300"))
_demo_chats = 0
_demo_day = ""           # 进程内兜底用的日期串（仅 Redis 不可用时参与判断）
DEMO_TZ_OFFSET_H = 8     # 额度按「东八区的一天」重置，与部署者作息一致


def _demo_today() -> str:
    """当天日期串（Asia/Shanghai），同时作为 Redis 计数键的一部分。"""
    return (datetime.now(timezone.utc) + timedelta(hours=DEMO_TZ_OFFSET_H)).strftime("%Y-%m-%d")


async def _demo_take_slot() -> int:
    """占用一次演示额度，返回当天累计次数。

    为什么不能只靠进程变量：`_demo_chats` 重启即归零，而公网隧道地址每次重启都会变、
    进程也可能被看门狗拉起 —— 等于「重启就白送 300 次」。Redis INCR 既是原子的（并发下
    不会少计），又能跨重启/跨进程，key 里带日期所以天然按天重置。
    Redis 不可用时退回进程内计数：宁可限得松一点，也不能因为限流器本身把服务打成 500。
    """
    global _demo_chats, _demo_day
    day = _demo_today()
    if _CACHE is not None:
        n = await _CACHE.aday_incr(day)
        if n is not None:
            return n
    if _demo_day != day:
        _demo_day, _demo_chats = day, 0
    _demo_chats += 1
    return _demo_chats


async def _demo_count_today() -> int:
    """只读当天已用次数（health 用，不占额度）。"""
    day = _demo_today()
    if _CACHE is not None:
        n = await _CACHE.aday_peek(day)
        if n is not None:
            return n
    return _demo_chats if _demo_day == day else 0

# 答案缓存：Redis 为主（跨进程共享、重启不丢），L1 只做进程内加速。
# 键 = collection 名 + 改写后问题 + recall_k/top_k + 模型 + prompt 版本，
# 所以换一份文档（每次上传都是新 uuid collection）旧答案天然失效，不需要手工清。
# RAG_ANSWER_CACHE=off 可以整块关掉做 A/B 对照。
ANSWER_CACHE = os.environ.get("RAG_ANSWER_CACHE", "on").strip().lower() != "off"
ANSWER_PROMPT_VERSION = "ap1"
_CHAT_GATE = {"cond": None, "inflight": 0, "inflight_max": 0, "total": 0,
              "waited": 0, "wait_ms_max": 0.0, "wait_ms_total": 0.0,
              "reject": 0, "queue_hard": int(os.environ.get("RAG_QUEUE_HARD", "20"))}


def _gate():
    if _CHAT_GATE["cond"] is None:
        _CHAT_GATE["cond"] = asyncio.Condition()
    return _CHAT_GATE["cond"]


@asynccontextmanager
async def _admit():
    g = _CHAT_GATE
    cond = _gate()
    w0 = time.perf_counter()
    async with cond:
        if g["inflight"] >= MAX_CHATS and g["inflight"] >= g["queue_hard"]:
            g["reject"] += 1
            raise HTTPException(status_code=429,
                                detail="并发已满（%d 路在跑），请稍后重试" % g["inflight"])
        while g["inflight"] >= MAX_CHATS:
            await cond.wait()
        waited = (time.perf_counter() - w0) * 1000.0
        g["inflight"] += 1
        g["total"] += 1
        g["inflight_max"] = max(g["inflight_max"], g["inflight"])
        if waited > 0.5:
            g["waited"] += 1
            g["wait_ms_total"] = round(g["wait_ms_total"] + waited, 1)
            g["wait_ms_max"] = round(max(g["wait_ms_max"], waited), 1)
    try:
        yield waited
    finally:
        async with cond:
            g["inflight"] -= 1
            cond.notify_all()


# ── 事件循环滞后看门狗 ──────────────────────────────────────────────
# 光看接口响应时间猜不出「谁阻塞了循环」，这个任务每 20 ms 醒一次，
# 实测醒晚了多久 = 循环被占住的时长。循环里只要有一次同步调用，这里就会跳出来。
_LOOP_LAG = {"samples": [], "max_ms": 0.0, "over_50ms": 0, "n": 0, "started": False}


async def _loop_lag_watchdog(interval_ms: float = 20.0):
    loop = asyncio.get_running_loop()
    while True:
        t0 = loop.time()
        try:
            await asyncio.sleep(interval_ms / 1000.0)
        except asyncio.CancelledError:
            raise
        except Exception:
            await asyncio.sleep(interval_ms / 1000.0)
            continue
        lag = (loop.time() - t0) * 1000.0 - interval_ms
        s = _LOOP_LAG
        s["n"] += 1
        if lag > s["max_ms"]:
            s["max_ms"] = round(lag, 1)
        if lag > 50.0:
            s["over_50ms"] += 1
        s["samples"].append(round(lag, 1))
        if len(s["samples"]) > 500:
            del s["samples"][:-500]


# ── 启动预热：把「第一次前向才物化权重」的代价付在服务开始之前 ──────────────
# 实测依据（_live.py，进程启动后第一发 chat，文档 40 块 / recall_k=20）：
#   /api/loop_lag 里 p50=11.1 ms、p95=13.7 ms，但 max=2750.0 ms、over_50ms=1。
#   同一进程跑过预热后（async_ab2.json on_w2 档）max 只有 17.9 ms。
#   差的那一次就是 bge-reranker 的权重真正落地 —— 它虽然在 to_thread 里跑，
#   但加载阶段长时间持 GIL，事件循环照样醒不过来，表现和「同步阻塞」一模一样。
# 所以预热必须排在看门狗之前（装饰器按文件顺序注册，startup 按注册顺序执行）：
# 先付钱、再开表，测出来的滞后才是稳态。RAG_PREWARM=off 可关掉做对照。
_WARM = {"ms": None, "err": "", "llm_ms": None, "conn_ms": None,
         "enable": os.environ.get("RAG_PREWARM", "on").strip().lower() != "off"}


@app.on_event("startup")
def _prewarm_models():
    """空跑一次精排与向量化：权重物化、BLAS 线程池、tokenizer 缓存全部提前建好。"""
    if not _WARM["enable"]:
        return
    t0 = time.perf_counter()
    try:
        _reranker.predict([["预热问题", "预热文档"]])
        _embeddings.embed_query("预热")
    except Exception as e:          # 预热失败不该让服务起不来，只是第一发会变慢
        _WARM["err"] = type(e).__name__ + ": " + str(e)
    _WARM["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    # 真正的大头在这里：ChatDeepSeek 构造函数实测 2037.7 ms（_q24.py 离线计时）。
    # 它原先在 _get_chat_llm() 里懒加载，也就是在协程里执行 —— 2 s 全程占住事件循环，
    # 现场表现就是 /api/loop_lag 的 max=2457.6 ms（改前），而 p50 只有 11.3 ms。
    t1 = time.perf_counter()
    try:
        _get_chat_llm()
    except Exception as e:
        _WARM["err"] = (_WARM["err"] + " | " if _WARM["err"] else "") + type(e).__name__ + ": " + str(e)
    _WARM["llm_ms"] = round((time.perf_counter() - t1) * 1000.0, 1)
    print("[prewarm] 推理预热 %.1f ms｜LLM 客户端构造 %.1f ms%s"
          % (_WARM["ms"], _WARM["llm_ms"], ("（失败：" + _WARM["err"] + "）") if _WARM["err"] else ""))


@app.on_event("startup")
async def _warm_llm_conn():
    """连 TLS/连接池也一起焐热：实测首轮 ainvoke 783.8 ms、次轮 667.0 ms（_q24.py）。"""
    if not _WARM["enable"]:
        return
    t0 = time.perf_counter()
    try:
        await asyncio.wait_for(_get_chat_llm().ainvoke("ping"), timeout=20)
    except Exception as e:
        _WARM["err"] = (_WARM["err"] + " | " if _WARM["err"] else "") + "conn:" + type(e).__name__
    _WARM["conn_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    print("[prewarm] 上游连接焐热 %.1f ms" % _WARM["conn_ms"])


# 演示语料的预置路径（只有 RAG_PUBLIC_DEMO=on 才生效，本地开发完全不受影响）。
DEMO_FILE = os.environ.get("RAG_DEMO_FILE", "").strip()
DEMO_PRELOAD = {"status": "off", "detail": ""}


@app.on_event("startup")
async def _preload_demo_corpus():
    """把 RAG_DEMO_FILE 指向的文件当成知识库灌进来。

    为什么必须预置：① 向量库是 chromadb.Client() 内存库，进程一重启就空；
    ② 只读模式又禁止访客上传替换。所以「启动时灌一次、运行时只读」是公网实例唯一
    能同时保住「可问答」和「不被顶库」的做法。
    """
    if not PUBLIC_DEMO:
        return
    if not DEMO_FILE:
        DEMO_PRELOAD.update(status="skipped", detail="RAG_DEMO_FILE 未设置")
        print("[demo] 只读模式，但未预置语料", flush=True)
        return
    path = os.path.abspath(DEMO_FILE)
    if not os.path.isfile(path):
        DEMO_PRELOAD.update(status="missing", detail=path)
        print("[demo] 预置文件不存在 -> " + path, flush=True)
        return
    t0 = time.perf_counter()
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
        # 稳定 collection 名 = 语料内容哈希：语料不变 -> 键不变 -> 答案缓存跨重启可复用；
        # 语料一改 -> 哈希变 -> 旧缓存自动作废，不会拿旧答案回答新手册。
        import hashlib
        coll = "demo-" + hashlib.sha1(raw).hexdigest()[:12]
        info = await _ingest_document(os.path.basename(path), raw, collection=coll)
        cost = time.perf_counter() - t0
        DEMO_PRELOAD.update(status="ok", detail="%s chunks in %.1f s" % (info["chunks"], cost),
                            collection=info.get("collection"))
        print("[demo] 预置语料 %s：%s 块 / %s 字节，耗时 %.1f s"
              % (info["filename"], info["chunks"], len(raw), cost), flush=True)
    except Exception as e:
        DEMO_PRELOAD.update(status="error", detail=(type(e).__name__ + ": " + str(e))[:200])
        print("[demo] 预置失败 -> " + DEMO_PRELOAD["detail"], flush=True)


@app.on_event("startup")
async def _start_watchdog():
    if not _LOOP_LAG["started"]:
        _LOOP_LAG["started"] = True
        asyncio.ensure_future(_loop_lag_watchdog())


def _lag_pctl(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(len(s) * p))], 1)


@app.get("/api/loop_lag")
async def loop_lag(reset: int = 0):
    """循环被占住多久 —— 同步调用有没有回到循环里，这里最先看出来。
    reset=1 先清零再返回：max_ms 是进程启动以来的累计值，不清零做 A/B 会串档。"""
    s = _LOOP_LAG
    if reset:
        s["samples"] = []
        s["max_ms"] = 0.0
        s["over_50ms"] = 0
        s["n"] = 0
    tail = s["samples"]
    return {"n": s["n"], "max_ms": s["max_ms"], "over_50ms": s["over_50ms"],
            "p50_ms": _lag_pctl(tail, 0.50), "p95_ms": _lag_pctl(tail, 0.95),
            "p99_ms": _lag_pctl(tail, 0.99), "samples_tail": tail[-60:]}


@app.get("/api/limits")
async def limits():
    """并发闸的真实状态：排队次数、最长排队时长、当前在跑几路。"""
    g = _CHAT_GATE
    return {"max_chats": MAX_CHATS, "queue_hard": g["queue_hard"],
            "inflight": g["inflight"], "inflight_max": g["inflight_max"],
            "total": g["total"], "waited": g["waited"],
            "wait_ms_max": g["wait_ms_max"],
            "wait_ms_avg_when_waited": round(g["wait_ms_total"] / g["waited"], 1) if g["waited"] else 0.0,
            "reject": g["reject"],
            "cpu_workers": _CPU_WORKERS, "torch_threads": TORCH_THREADS,
            "prewarm_ms": _WARM["ms"], "prewarm_err": _WARM["err"],
            "llm_construct_ms": _WARM["llm_ms"], "llm_conn_ms": _WARM["conn_ms"],
            "async_enabled": ASYNC_ENABLED}


def _answer_key(query: str, req: "ChatRequest") -> str:
    """答案缓存键。collection 进键 = 换文档自动失效；k / 模型 / prompt 版本进键 =
    调检索参数或换模型不会读到旧答案。"""
    import hashlib
    h = hashlib.sha256()
    h.update("|".join([ANSWER_PROMPT_VERSION, str(_state["collection"]), str(query),
                       str(req.recall_k), str(req.top_k), "deepseek-chat"]).encode("utf-8"))
    return h.hexdigest()[:32]


async def _answer_cache_get(key: str):
    """命中返回 (payload, tier)。tier=L2 说明这份结果是跨进程/重启从 Redis 捞回来的。
    命中计数写进 Redis hash，多 worker 汇总成一份，不再各报各的。"""
    if not (ANSWER_CACHE and _CACHE is not None) or not key:
        return None, None
    val, tier = await _CACHE.aanswer_get(key)
    if val is None:
        await _CACHE.acounters_add("ans_misses", 1)
        return None, None
    await _CACHE.acounters_add("ans_hits", 1)
    await _CACHE.acounters_add("ans_" + str(tier or "l1").lower(), 1)
    saved = float((val.get("timings") or {}).get("total_ms") or 0.0)
    if saved:
        await _CACHE.acounters_add("ans_saved_ms", saved)
    return val, tier


def _cached_row(t_start: float, tier, hit: dict, req: "ChatRequest", rewrite_ms: float = 0.0) -> dict:
    """命中时的耗时行：写真实测量值（一次 Redis GET），不把原答案的 ~2.9 s 冒充成自己的成绩。"""
    orig = hit.get("timings") or {}
    return {"rewrite_ms": round(rewrite_ms, 1), "recall_ms": 0.0, "rerank_ms": 0.0,
            "generate_ms": 0.0, "total_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
            "cached": True, "cache_tier": tier, "orig_total_ms": orig.get("total_ms"),
            "recall_k": req.recall_k, "top_k": req.top_k, "llm": "cache"}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """对外入口：先查答案缓存，命中就既不排队也不花模型额度；未命中再过准入闸。

    为什么缓存要在闸门外：并发闸限的是 torch 推理 + LLM 这类真活（MAX_CHATS=3）。
    一次缓存命中只是 0.06 ms 的 Redis GET，让它在门外排队纯属自残。
    """
    if ANSWER_CACHE and not req.no_cache and not req.history and _state["collection"]:
        t_cache = time.perf_counter()
        hit, tier = await _answer_cache_get(_answer_key(req.question, req))
        if hit is not None:
            out = dict(hit)
            out["timings"] = _cached_row(t_cache, tier, hit, req)
            out["cache"] = tier
            out["cached"] = True
            out["queue_wait_ms"] = 0.0
            return out
    if PUBLIC_DEMO:
        used = await _demo_take_slot()
        if used > DEMO_CHAT_CAP:
            raise HTTPException(status_code=429,
                                detail=f"演示问答今日额度已用完（上限 {DEMO_CHAT_CAP} 次，次日 0 点重置）。")
    async with _admit() as wait_ms:
        out = await _chat_core(req)
    out["queue_wait_ms"] = round(wait_ms, 1)
    return out


async def _chat_core(req: ChatRequest):
    vs = _state["vectorstore"]
    if vs is None:
        raise HTTPException(status_code=400, detail="请先上传文档")

    t_all = time.perf_counter()

    # ① 多轮查询改写（含糊追问 → 完整独立问题）
    t0 = time.perf_counter()
    if ASYNC_ENABLED:
        query = await _rewrite_question_async(req.history, req.question)
    else:
        query = _rewrite_question(req.history, req.question)
    t_rewrite = (time.perf_counter() - t0) * 1000.0

    # 带 history 的追问，只有改写完成后才可能命中：不同的含糊追问经常改写成同一个独立问题
    if ANSWER_CACHE and not req.no_cache and req.history and _state["collection"]:
        hit, tier = await _answer_cache_get(_answer_key(query, req))
        if hit is not None:
            out = dict(hit)
            out["timings"] = _cached_row(t_all, tier, hit, req, rewrite_ms=t_rewrite)
            out["cache"] = tier
            out["cached"] = True
            return out

    # ② 向量宽召回（含 encode，是 CPU 活，挪出循环）
    t0 = time.perf_counter()
    if ASYNC_ENABLED:
        candidates = await _run_cpu(vs.similarity_search, query, k=req.recall_k)
    else:
        candidates = vs.similarity_search(query, k=req.recall_k)
    t_recall = (time.perf_counter() - t0) * 1000.0
    if not candidates:
        row = await _record_timing(rewrite_ms=t_rewrite, recall_ms=t_recall, rerank_ms=0.0,
                                   generate_ms=0.0, total_ms=(time.perf_counter() - t_all) * 1000.0,
                                   recall_k=req.recall_k, top_k=req.top_k, llm="none")
        return {"answer": "未找到相关内容", "sources": [], "rewritten_query": query, "timings": row}

    # ③ cross-encoder 精排（torch 推理，实测单发 969 ms，绝不能留在循环里）
    t0 = time.perf_counter()
    pairs = [(query, d.page_content) for d in candidates]
    if ASYNC_ENABLED:
        scores = await _run_cpu(_reranker.predict, pairs)
    else:
        scores = _reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: -float(x[1]))[: req.top_k]
    t_rerank = (time.perf_counter() - t0) * 1000.0

    context = "\n\n".join(d.page_content for d, _ in ranked)
    llm_used = "deepseek-chat"
    t0 = time.perf_counter()
    try:
        llm = _get_chat_llm()
        prompt = _ANSWER_PROMPT
        if ASYNC_ENABLED:
            answer = await (prompt | llm).ainvoke({"context": context, "question": req.question})
        else:
            answer = (prompt | llm).invoke({"context": context, "question": req.question})
        answer_text = answer.content
    except Exception:
        # LLM 失败降级：返回检索到的原文，而不是让整个接口 500
        llm_used = "fallback"
        answer_text = "（生成失败，已降级返回检索原文）\n\n" + context[:500]

    t_generate = (time.perf_counter() - t0) * 1000.0
    sources = [_to_source(d, score) for d, score in ranked]
    row = await _record_timing(rewrite_ms=t_rewrite, recall_ms=t_recall, rerank_ms=t_rerank,
                               generate_ms=t_generate,
                               total_ms=(time.perf_counter() - t_all) * 1000.0,
                               recall_k=req.recall_k, top_k=req.top_k, llm=llm_used)
    out = {"answer": answer_text, "sources": sources, "rewritten_query": query, "timings": row,
           "cache": None, "cached": False}
    # 只缓存成功生成的答案：降级返回的检索原文不该被固化一小时
    if ANSWER_CACHE and not req.no_cache and _CACHE is not None and _state["collection"] and llm_used != "fallback":
        await _CACHE.aanswer_put(_answer_key(query, req), out)
    return out


@app.get("/api/timings")
async def timings_stats():
    """分段耗时聚合：中位数 / p95 / 占比 —— 用来回答「慢在哪一段」。

    缓存命中的行不参与分位数（抄近路的成绩不该混进真实推理耗时），
    命中情况单独在 cache 块里报，计数来自 Redis hash（跨进程聚合）。
    """
    rows = await _timing_rows()
    live = [r for r in rows if not r.get("cached")]
    stats = {}
    for k in _TIMING_KEYS:
        vals = [r[k] for r in live if isinstance(r.get(k), (int, float))]
        stats[k] = {"median": _percentile(vals, 0.5), "p95": _percentile(vals, 0.95),
                    "min": round(min(vals), 1) if vals else None,
                    "max": round(max(vals), 1) if vals else None}
    tot = stats["total_ms"]["median"]
    share = {}
    for k in ("rewrite_ms", "recall_ms", "rerank_ms", "generate_ms"):
        med = stats[k]["median"]
        share[k] = round(med / tot * 100.0, 1) if (med and tot) else None
    cache = {"enabled": bool(ANSWER_CACHE and _CACHE is not None), "ans_hits": 0, "ans_misses": 0,
             "ans_l1": 0, "ans_l2": 0, "ans_saved_ms": 0.0, "hit_rate_pct": None,
             "ttl_s": (_rc.ANSWER_TTL if _rc is not None else None),
             "source": ("redis" if (_CACHE is not None and _CACHE.state == "up") else "memory")}
    if _CACHE is not None:
        c = await _CACHE.acounters_read() or {}
        for k in ("ans_hits", "ans_misses", "ans_l1", "ans_l2"):
            cache[k] = int(float(c.get(k, 0) or 0))
        cache["ans_saved_ms"] = round(float(c.get("ans_saved_ms", 0.0) or 0.0), 1)
    asked = cache["ans_hits"] + cache["ans_misses"]
    cache["hit_rate_pct"] = round(cache["ans_hits"] / asked * 100.0, 1) if asked else None
    return {"n": len(rows), "n_live": len(live), "stats": stats, "share_pct": share,
            "cache": cache, "samples": rows[-10:],
            "source": ("redis" if (_CACHE is not None and _CACHE.state == "up") else "memory")}


@app.get("/api/suggestions")
async def suggestions():
    """按当前已加载文档的结构返回示例问题（规则抽取，不调 LLM，保证可复现）。"""
    if _state["vectorstore"] is None:
        return {"source": "none", "items": []}
    return _build_suggestions(_state["headings"])


@app.get("/api/chunk-sizes")
async def chunk_sizes():
    """把「按格式选 chunk_size」的实测依据暴露给前端，数字只维护在这一处。"""
    return {
        "default": DEFAULT_CHUNK_SIZE,
        "overlap": 30,
        "by_format": [
            {"format": fmt, "chunk_size": size, "note": CHUNK_SIZE_NOTE_BY_FORMAT[fmt],
             "measured": CHUNK_SIZE_MEASURED_BY_FORMAT[fmt]}
            for fmt, size in CHUNK_SIZE_BY_FORMAT.items()
        ],
    }


def _index_size():
    """索引里真实的向量条数；正常应与 chunks 相等，不相等说明有残留。"""
    vs = _state["vectorstore"]
    if vs is None:
        return None
    try:
        return int(vs._collection.count())
    except Exception:
        return None


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "demo": PUBLIC_DEMO,
        "demo_chats": await _demo_count_today(),
        "demo_cap": DEMO_CHAT_CAP,
        "demo_day": _demo_today(),
        "demo_counter": ("redis" if _CACHE is not None else "memory"),
        "demo_preload": DEMO_PRELOAD,
        "loaded": _state["vectorstore"] is not None,
        "chunks": _state["chunks"],
        "vectors": (await asyncio.to_thread(_index_size)),
        "filename": _state["filename"],
        "pages": _state["pages"],
        "format": _format_of(_state["filename"]) if _state["filename"] else None,
        "chunk_size": _state["chunk_size"],
        "chunk_mode": _state["chunk_mode"],
        "ocr": _state["ocr"],
        "ocr_status": await _ocr_status_a(),
        "answer_cache": {"enabled": bool(ANSWER_CACHE and _CACHE is not None),
                         "ttl_s": (_rc.ANSWER_TTL if _rc is not None else None),
                         "l1_cap": (_rc.L1_ANSWER_MAX if _rc is not None else None)},
    }
