# -*- coding: utf-8 -*-
"""OCR 结果的后处理：把检测框按「人眼阅读顺序」拼回文本。

为什么要这个文件：OCR 引擎返回的是**检测框的输出顺序**，不是版面上的先后。
实测（rag_eval_ocr.py → ocr_eval.log，行为准则规范终版.pdf 12 页扫描件 / 150 DPI）：
  - 认字本身很准：GT 5,683 字，OCR 5,625 字，字符多重集命中 GT 的 98.66%（漏 1.3%），多余字 0.3%；
  - 但顺序全乱：与原文的 difflib 序列相似度只有 0.025~0.822，均值 0.261，
    文字最密的 3/5/7/8/9/10/11 页只有 0.025~0.092（字数却几乎对得上，如 657 vs 658）。
  → 结论：丢掉的不是字，是顺序。这种文本直接进切块，等于把第 1 课「句中切断」放大到整页。

算法（判据与 _pdf_layout_pages 文字层链路对齐，两条链路口径一致）：
  1. 双栏判定：横版(宽高比>=SLIDE_ASPECT) 且 左右两堆框之间有真空缝
     (gap >= 页宽×COL_GAP_RATIO) 且 无框横跨中线 —— 才「读完左栏再读右栏」。
  2. 分行：以行高为容差，中心 y 接近的框归同一行；行内按 x 从左到右。
  3. 行间按中心 y 从上到下。

本文件不依赖 OCR 库、不依赖 pymupdf，纯函数，可单测、可被评测脚本复用。
"""
from __future__ import annotations

import statistics

SLIDE_ASPECT = 1.2          # 宽高比超过它才怀疑是 PPT/幻灯片导出的横版
COL_GAP_RATIO = 0.01        # 双栏成立的最小中缝（占页宽比例）
LINE_TOL_RATIO = 0.65       # 同一行的中心 y 容差 = 该比例 × 行高中位数
BAND_RATIO = 0.10           # 页眉页脚候选带：上下各 10%（只标记，删不删由调用方定）
PARA_GAP_RATIO = 1.6        # 行间距 >= 它 x 正文行距中位数 判为段落边界


def normalize_boxes(res) -> list[dict]:
    """RapidOCR 输出 -> [{x0,y0,x1,y1,cx,cy,h,text,score}]

    RapidOCR 返回 [[box, text, score], ...]，box 是 4 个角点 [[x, y] × 4]。
    这里压成包围盒，顺手丢掉空文本和退化框（宽或高 <=1px）。
    """
    out: list[dict] = []
    for item in res or []:
        try:
            box, text = item[0], item[1]
            score = float(item[2]) if len(item) > 2 and item[2] is not None else 1.0
        except Exception:
            continue
        text = (text or "").strip()
        if not text:
            continue
        try:
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
        except Exception:
            continue
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if x1 - x0 <= 1 or y1 - y0 <= 1:
            continue
        out.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0,
                    "h": y1 - y0, "text": text, "score": score})
    return out


def column_split(boxes, page_w: float, page_h: float):
    """返回双栏中线 x；不满足判据返回 None（宁可少改动，也不能把正文搅乱）。"""
    if not boxes or not page_w or not page_h:
        return None
    if page_w / page_h < SLIDE_ASPECT:
        return None
    mid = page_w / 2.0
    left = [b for b in boxes if b["cx"] < mid]
    right = [b for b in boxes if b["cx"] >= mid]
    if not left or not right:
        return None
    if any(b["x0"] < mid < b["x1"] for b in boxes):
        return None                              # 有框横跨中线：不是干净的双栏
    gap = min(b["x0"] for b in right) - max(b["x1"] for b in left)
    if gap < page_w * COL_GAP_RATIO:
        return None
    return mid


def group_lines(boxes) -> list[list[dict]]:
    """把框按中心 y 聚成行：返回自上而下的行列表，每行内自左向右。"""
    if not boxes:
        return []
    tol = max(4.0, statistics.median([b["h"] for b in boxes]) * LINE_TOL_RATIO)
    items = sorted(boxes, key=lambda b: b["cy"])
    lines: list[list[dict]] = []
    cur: list[dict] = []
    anchor = None
    for b in items:
        if anchor is None or abs(b["cy"] - anchor) <= tol:
            cur.append(b)
            anchor = b["cy"] if anchor is None else (anchor + b["cy"]) / 2.0
        else:
            lines.append(sorted(cur, key=lambda x: x["x0"]))
            cur, anchor = [b], b["cy"]
    if cur:
        lines.append(sorted(cur, key=lambda x: x["x0"]))
    return lines


def reading_order(res, page_w: float = 0.0, page_h: float = 0.0) -> list[dict]:
    """主入口：OCR 原始结果 -> 按阅读顺序排列的行。

    返回 [{"text","cy","cx","x0","x1","score","band","n"}]。
    band 只标「落在上下 10% 带里」，是否真删由调用方按跨页重复判断（和文字层同一个规矩）。
    """
    boxes = normalize_boxes(res)
    if not boxes:
        return []
    mid = column_split(boxes, page_w, page_h)
    groups = [boxes] if mid is None else [[b for b in boxes if b["cx"] < mid],
                                          [b for b in boxes if b["cx"] >= mid]]
    lines: list[list[dict]] = []
    for g in groups:
        lines.extend(group_lines(g))
    rows = []
    for ln in lines:
        cy = sum(b["cy"] for b in ln) / len(ln)
        rows.append({"text": " ".join(b["text"] for b in ln),
                     "cy": cy,
                     "cx": sum(b["cx"] for b in ln) / len(ln),
                     "x0": min(b["x0"] for b in ln),
                     "x1": max(b["x1"] for b in ln),
                     "score": sum(b["score"] for b in ln) / len(ln),
                     "n": len(ln),
                     "band": bool(page_h and (cy < page_h * BAND_RATIO or cy > page_h * (1 - BAND_RATIO)))})
    if mid is None:
        rows.sort(key=lambda r: r["cy"])
    else:
        rows.sort(key=lambda r: (0 if r["cx"] < mid else 1, r["cy"]))
    return rows


def para_breaks(rows, gap_ratio: float = PARA_GAP_RATIO) -> set:
    """该断段落的行下标集合（意为「在这一行之前插空行」）。

    两条判据，阈值来自实测（原探针 _gaps.py 逐行打印扫描页第 8/9 页行距，未随包；随包可反解件为 data/chunk_adapt.json 的 gap_sweep）：
      1) cy 倒退（gap <= 0）：双栏重排后「左栏最后一行 -> 右栏第一行」必然换段；
      2) gap >= 1.6 x 正文行距中位数：实测段内是 0.97~1.02 倍，
         段落到小标题之间是 1.97~2.00 倍，跨段到页脚是 4.1~4.9 倍，
         1.6 落在两个簇之间的空档里，不是拍脑袋。
    """
    if len(rows) < 2:
        return set()
    gaps = [rows[i + 1]["cy"] - rows[i]["cy"] for i in range(len(rows) - 1)]
    pos = [g for g in gaps if g > 0]
    base = statistics.median(pos) if pos else 0.0
    return {i + 1 for i, g in enumerate(gaps)
            if g <= 0 or (base and g >= gap_ratio * base)}


def page_text(rows, drop: set | None = None, para: bool = True) -> tuple[str, list[dict]]:
    """行 -> 页文本。drop 是要丢的行下标；para=True 在段落边界插空行。

    为什么空行这么要紧：RecursiveCharacterTextSplitter 的第一优先分隔符就是 \n\n。
    OCR 页以前只有单换行，切块器只能按字数硬切。实测「对外接受媒体采访需要什么手续」
    那题：答案句在文字层里独占一块（142 字，cross-encoder 0.1257，排第 1），
    在 OCR 版里被下一节「2.5利益冲突回避」的尾巴塞进同一块（185 字，0.0500，排第 4），
    直接跌出 top3 —— 丢分不是丢在认字，是丢在段落边界。
    """
    drop = drop or set()
    kept = [r for i, r in enumerate(rows) if i not in drop]
    if not para:
        return "\n".join(r["text"] for r in kept), kept
    cuts = para_breaks(kept)
    parts: list[str] = []
    for i, r in enumerate(kept):
        if i in cuts and parts:
            parts.append("")
        parts.append(r["text"])
    return "\n".join(parts), kept
