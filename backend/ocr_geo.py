# -*- coding: utf-8 -*-
"""拍照件的几何 / 光度校正（backend/ocr_geo.py）v2 —— 纯像素估几何，不需要 OCR 探针。

为什么要有这个文件：rag_eval_ocr_photo.py（ocr_photo.json，11 种退化）实测掉分的地方
  不是「认不出字」，而是「行被排错序」——
    认字率 acc 最低只到 0.9719（阴影档），多数档 99.9%+；
    但行序相似度 seq 从 flat 的 0.9905 崩到 combo 的 0.5112（纯侧拍 0.6103），
    8 字片段存活率 1.0 -> 0.667，机械句中切断率 21.1% -> 84.6%。
  ocr_utils.py 只解决「双栏谁先读」，不做几何校正，所以这部分分数一直是白丢的。

v1 -> v2 的教训（2026-12-01 实测推翻，数字见 docs/实测输出_2026-12-01-几何校正.md）：
  v1 的透视判据是「OCR 行框宽度的离散度」span=(max-min)/median，阈值 0.06。
  在合成黑条纸上它很干净（梯形 0.078 -> 校正后 0.004），但在真实版面上直接失效：
  平整件 flat 的 span 实测 1.928（正文行本来就长短不一），dewarp 误触发，
  并且 v1 的映射把「每一行自己的左右端点」拉满到目标宽度 = 把短行横向撑大，
  结果是 acc 99.9% -> 16.9%、seq 0.9905 -> 0.2105。校正比不校正坏十倍。
  所以 v2 换判据：不看单行宽度，看**整页墨迹包络**（每组的 max 右端 / min 左端）
  沿页高的收敛率，并要求 5 个分组的宽度-行位线性趋势 R2 够高（局部版式变化不触发）、
  左右两条边同向收敛（只有左边动 = 版式，不是透视）。

三个可单独关掉的算子（共同规矩：没把握就不动，宁可退回原图也不搅乱正文）：
  1. flatten_light   光度 —— 除以大核模糊底（照度均衡）+ 参考亮度对齐，治单侧阴影 / 欠曝；
  2. est_skew/deskew 角度 —— 行投影方差在 +-12 度里搜峰值，治手持歪；
  3. dewarp          透视 —— 墨迹包络梯形拉回等宽（可选再做行距均布），治没拍平行。
     全部只用退化图自己的像素，不读退化参数，也不依赖 OCR —— 所以是盲测，且零额外耗时。

本文件纯函数，只依赖 numpy / opencv / PIL，可单测、可被评测脚本复用。
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from PIL import Image

SKEW_MAX = 12.0           # 手持歪的搜索半宽（度）：超过它多半不是「拍歪」而是「拍反」
SKEW_STEP = 0.5           # 粗搜步长；|角| < SKEW_MIN 视为不用转
SKEW_MIN = 0.8            # 小于 0.8 度不值得为它重采样一次
SKEW_GAIN_MIN = 0.05      # 投影方差比 0 度只涨 5% 以内 -> 认为没有系统性倾斜
LIGHT_TARGET_PCT = 85.0   # 照度参考取背景分位数：对齐到这个亮度
LIGHT_GAIN_CLIP = (0.3, 3.2)
LIGHT_UNEVEN_MIN = 0.08   # 照度不均匀度低于它就不动图：flat 档必须逐字不变

ENV_MIN_LINES = 10        # 少于 10 行文本带不做几何估计（样本太少，宁可不改）
ENV_GROUPS = 5            # 按页高把行分成 5 组，每组取墨迹包络
ENV_GROUP_MIN = 2         # 每组至少 2 行，否则这组作废
ENV_TAPER_MIN = 0.055     # 包络宽度沿页高的相对变化率阈值：低于它不动图
ENV_TAPER_MAX = 0.60      # 高于它多半是版面本身（如首屏大标题），不是透视
ENV_R2_MIN = 0.55         # 宽度-行位趋势的线性拟合度：挡住「只有顶部一行窄」
ENV_EDGE_MIN = 0.35       # 左右两边收敛量之比的下限：只有一边动 = 版式不是透视
GAP_TREND_MIN = 0.15      # 行距沿页高的相对变化率：超过它才做纵向均布
GAP_R2_MIN = 0.30


def to_gray(img):
    return np.asarray(img.convert("L")).astype(np.uint8)


def flatten_light(img, ksize=151, target_pct=LIGHT_TARGET_PCT):
    """照度均衡：把大尺度亮度底除掉，再对齐到一个参考亮度。

    ksize 必须远大于字高（实测 96 DPI 字高约 20px），否则会把笔画当照度除掉。
    """
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    g = arr.mean(axis=2)
    k = int(ksize) | 1
    bg = cv2.GaussianBlur(g, (k, k), 0)
    ref = float(np.percentile(bg, target_pct))
    gain = np.clip(ref / np.maximum(bg, 8.0), LIGHT_GAIN_CLIP[0], LIGHT_GAIN_CLIP[1])
    out = np.clip(arr * gain[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def _ink_mask(gray, downscale_to=900, bg_pct=85.0, ratio=0.72):
    """二值墨迹图（同时返回缩放比例，便于换算回原图像素系）。

    不用 OTSU：扫描件/合成退化图里常有一大片近白区域（本项目的侧拍填充色 245，
    页面底色 250+），OTSU 会去分「245 vs 255」而不是「字 vs 纸」，整页被判成墨迹
    （实测 combo 档只剩 1 个行带）。改成：以 bg_pct 分位数当纸色，暗于它 ratio 倍的算墨。
    """
    s = min(1.0, float(downscale_to) / max(1, max(gray.shape)))
    g = (cv2.resize(gray, (max(8, int(gray.shape[1] * s)), max(8, int(gray.shape[0] * s))),
         interpolation=cv2.INTER_AREA) if s < 1.0 else gray)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    bg = float(np.percentile(g, bg_pct))
    th = ((g < max(16.0, bg * ratio)) * 255).astype(np.uint8)
    return th, s


def _proj_score(mask, deg):
    """行投影的尖峰度：去低频后平方和。行越水平，投影越尖。"""
    if abs(deg) < 1e-9:
        m = mask
    else:
        h, w = mask.shape
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
        m = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    p = m.sum(axis=1).astype(np.float64) / 255.0
    k = np.ones(15) / 15.0
    hp = p - np.convolve(p, k, mode="same")
    return float(np.sum(hp * hp))


def est_skew(img):
    """返回 (角度 deg, 相对 0 度的方差增益)。角度为正 = 需要逆时针转这么多。"""
    mask, _sc = _ink_mask(to_gray(img))
    if mask.sum() < 255 * 200:
        return 0.0, 0.0
    base = _proj_score(mask, 0.0)
    best, bang = base, 0.0
    for d in [x * SKEW_STEP for x in range(-int(SKEW_MAX / SKEW_STEP), int(SKEW_MAX / SKEW_STEP) + 1)]:
        if d == 0.0:
            continue
        sc = _proj_score(mask, d)
        if sc > best:
            best, bang = sc, float(d)
    gain = (best - base) / max(base, 1e-9)
    return bang, round(gain, 4)


def deskew(img, angle=None):
    """按 est_skew 的结果把图转正（小角度时直接不动）。返回 (图, 角度, 增益)。"""
    if angle is None:
        angle, gain = est_skew(img)
    else:
        _, gain = est_skew(img)
    if abs(angle) < SKEW_MIN or gain < SKEW_GAIN_MIN:
        return img, 0.0, gain
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
    out = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(out), round(float(angle), 2), gain


def light_uneven(img, ksize=151):
    """照度不均匀度：背景大尺度亮度的 (p95-p40)/p95。flat 实测 ~0.01，阴影档 > 0.15。"""
    g = to_gray(img).astype(np.float32)
    k = int(ksize) | 1
    bg = cv2.GaussianBlur(g, (k, k), 0)
    hi = float(np.percentile(bg, 95))
    lo = float(np.percentile(bg, 40))
    return round((hi - lo) / max(hi, 1.0), 4)


# ---------------- 行带（文本行）提取：纯像素，不要 OCR ----------------
def ink_lines(img, downscale_to=900, min_rows=2, merge_frac=0.15, block_frac=2.6):
    """把一页切成文本行带：[{cy,left,right,h}]，坐标已换算回原图像素系，自上而下。

    做法：墨迹图按行求和 -> 轻平滑 -> 阈值取「有墨行的 75 分位的 18%」-> 连续段成行 ->
    间隙小于一半行高的相邻段合并（同一行的下伸部/标点常常断成两段）。
    """
    mask, s = _ink_mask(to_gray(img), downscale_to)
    rc = (mask > 0).sum(axis=1).astype(np.float64)
    if rc.max() <= 0:
        return []
    sm = np.convolve(rc, np.ones(5) / 5.0, mode="same")
    nz = sm[sm > 0]
    if nz.size == 0:
        return []
    thr = max(1.5, 0.18 * float(np.percentile(nz, 75)))
    on = sm >= thr
    runs, y = [], 0
    n = len(on)
    while y < n:
        if on[y]:
            y0 = y
            while y < n and on[y]:
                y += 1
            runs.append((y0, y - 1))
        else:
            y += 1
    if not runs:
        return []
    hs = [b - a + 1 for a, b in runs]
    med_h = float(np.median(hs))
    # 只粘 2px 级别的缝（同一行的下伸部/标点会断开）；真实行距在 3~7px，粘不得
    merged = [list(runs[0])]
    for a, b in runs[1:]:
        if a - merged[-1][1] <= max(1, int(round(merge_frac * med_h))):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    pad = max(1, int(round(0.35 * med_h)))
    out = []
    for a, b in merged:
        if b - a + 1 < min_rows:
            continue
        if b - a + 1 > block_frac * med_h:          # 远高于中位行高 = 色块/图，不是文本行
            continue
        sl = mask[max(0, a - pad):min(mask.shape[0], b + pad + 1), :]
        cols = np.where(sl.any(axis=0))[0]
        if cols.size == 0:
            continue
        out.append({"cy": round((a + b) / 2.0 / s, 1), "left": round(cols[0] / s, 1),
                    "right": round(cols[-1] / s, 1), "h": round((b - a + 1) / s, 1)})
    return out


def _fit_slope(xs, ys):
    """最小二乘斜率 + R2（样本 < 3 直接判不可信）。"""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 3 or float(np.ptp(x)) <= 0:
        return 0.0, 0.0, (float(y.mean()) if y.size else 0.0), 0.0
    a1, a0 = np.polyfit(x, y, 1)
    pred = a0 + a1 * x
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    return float(a1), float(r2), float(y.mean()), float(a0)


def envelope_profile(lines, page_h=None):
    """把行带按页高分成 ENV_GROUPS 组，每组取墨迹包络，量化「梯形收敛率」。

    返回 None = 数据不足以判断（宁可不动图）。否则返回 dict：
      taper   = 包络宽度沿页高的相对变化率（正 = 下面更宽 = 上窄下宽的透视梯形）
      r2      = 宽度对行位的线性拟合度（挡「只有顶部一行窄」这种版式）
      mL/mR   = 左/右包络边对行位的斜率；edges_ok = 两边同向收敛且量级可比
    """
    if len(lines) < ENV_MIN_LINES:
        return None
    ls = sorted(lines, key=lambda b: b["cy"])
    ys = np.array([b["cy"] for b in ls], dtype=np.float64)
    L = np.array([b["left"] for b in ls], dtype=np.float64)
    R = np.array([b["right"] for b in ls], dtype=np.float64)
    y0, y1 = float(ys[0]), float(ys[-1])
    if y1 - y0 <= 0:
        return None
    edges = np.linspace(y0, y1 + 1e-6, ENV_GROUPS + 1)
    gy, gL, gR = [], [], []
    for g in range(ENV_GROUPS):
        sel = (ys >= edges[g]) & (ys < edges[g + 1])
        if int(sel.sum()) < ENV_GROUP_MIN:
            continue
        gy.append(float(ys[sel].mean()))
        gL.append(float(np.percentile(L[sel], 10)))
        gR.append(float(np.percentile(R[sel], 90)))
    if len(gy) < 4:
        return None
    W = np.array(gR) - np.array(gL)
    mW, r2W, meanW, b0W = _fit_slope(gy, W)
    mL, r2L, meanL, b0L = _fit_slope(gy, np.array(gL))
    mR, r2R, meanR, b0R = _fit_slope(gy, np.array(gR))
    span = float(gy[-1] - gy[0])
    taper = mW * span / max(meanW, 1.0)
    aL, aR = abs(mL), abs(mR)
    edge_ratio = (min(aL, aR) / max(aL, aR)) if max(aL, aR) > 1e-9 else 0.0
    converge = (mL <= 0 and mR >= 0) if taper > 0 else (mL >= 0 and mR <= 0)
    return {"lines": len(ls), "groups": len(gy), "gy": [round(v, 1) for v in gy],
            "gW": [round(v, 1) for v in W], "gL": [round(v, 1) for v in gL],
            "gR": [round(v, 1) for v in gR], "width_mean": round(meanW, 1),
            "taper": round(float(taper), 4), "r2": round(float(r2W), 3),
            "mL": round(mL, 5), "mR": round(mR, 5), "b0L": b0L, "b0W": b0W,
            "edge_ratio": round(float(edge_ratio), 3), "converge_ok": bool(converge),
            "y0": round(y0, 1), "y1": round(y1, 1),
            "ok": bool(abs(taper) >= ENV_TAPER_MIN and abs(taper) <= ENV_TAPER_MAX
                        and r2W >= ENV_R2_MIN and edge_ratio >= ENV_EDGE_MIN and converge)}


def gap_profile(lines):
    """行距沿页高的变化（透视的另一条硬证据：远端行更密）。返回 None 或 dict。"""
    ls = sorted(lines, key=lambda b: b["cy"])
    ys = np.array([b["cy"] for b in ls], dtype=np.float64)
    if ys.size < ENV_MIN_LINES:
        return None
    d = np.diff(ys)
    keep = d > max(1.0, 0.25 * float(np.median(d)))
    if int(keep.sum()) < max(4, int(0.5 * d.size)):
        return None
    gm = ys[:-1][keep] + d[keep] / 2.0
    mG, r2G, meanG, b0G = _fit_slope(gm, d[keep])
    trend = mG * float(ys[-1] - ys[0]) / max(meanG, 1.0)
    return {"median_gap": round(meanG, 2), "slope": round(mG, 6), "r2": round(float(r2G), 3),
            "trend": round(float(trend), 4),
            "ok": bool(abs(trend) >= GAP_TREND_MIN and r2G >= GAP_R2_MIN)}


def line_geometry(res, min_len=2):
    """（v1 遗留，仅作对照）RapidOCR 原始返回 -> 逐行几何。v2 的几何估计不再用它。"""
    boxes = []
    for item in res or []:
        try:
            pts = np.asarray(item[0], dtype=np.float64)
            txt = (item[1] or "").strip()
        except Exception:
            continue
        if len(txt) < min_len or pts.shape != (4, 2):
            continue
        xs, ys = pts[:, 0], pts[:, 1]
        ang = float(np.degrees(np.arctan2(pts[1, 1] - pts[0, 1], max(pts[1, 0] - pts[0, 0], 1e-6))))
        boxes.append({"cy": float(ys.mean()), "left": float(xs.min()), "right": float(xs.max()),
                      "h": float(ys.max() - ys.min()),
                      "angle": float(np.degrees(np.arctan2(pts[1, 1] - pts[0, 1],
                                                           max(pts[1, 0] - pts[0, 0], 1e-6))))})
    return boxes


def perspective_strength(lines):
    """（v1 判据，已证伪，保留只为写清教训）行宽离散度：真实版面 flat 实测 1.928 -> 必然误触发。"""
    if len(lines) < ENV_MIN_LINES:
        return 0.0, 0.0
    w = np.array([l["right"] - l["left"] for l in lines], dtype=np.float64)
    med = float(np.median(w)) or 1.0
    a = np.array([l.get("angle", 0.0) for l in lines], dtype=np.float64)
    return round(float((w.max() - w.min()) / med), 4), round(float(np.percentile(a, 90) - np.percentile(a, 10)), 3)


def dewarp(img, lines, out_size=None, prof=None, gp=None):
    """梯形 -> 矩形：按行做横向重采样（把每行的包络宽度归一到同一个矩形）。

    和 v1 的关键差别：v1 用「单行自己的左右端点」，会把短行横向撑满；
    v2 用「整页包络的线性模型 L(y)/R(y)」，同一行内的相对位置不变，只是把
    收窄的那一端重新摊开。可选再做纵向行距均布（gp 来自 gap_profile）。
    返回 (图, 是否真的改了)。
    """
    prof = prof or envelope_profile(lines)
    if not prof or not prof["ok"]:
        return img, False
    y0, y1 = prof["y0"], prof["y1"]
    aL, bL = prof["mL"], prof["b0L"]
    arr = np.asarray(img.convert("RGB"))
    H, W = arr.shape[:2]
    yy = np.linspace(y0, y1, 128)
    Lv = aL * yy + bL                                    # 左包络：线性模型（平滑，不逐行抖）
    Wv = np.interp(yy, prof["gy"], prof["gW"])           # 包络宽度：按分组实测值线性插值
    Rv = Lv + Wv
    X0 = float(np.min(Lv))
    X1 = float(np.max(Rv))
    if X1 - X0 < 16.0:
        return img, False
    gp = gp if gp is not None else gap_profile(lines)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    if gp and gp["ok"]:
        fine = np.linspace(y0, y1, 200)
        ds = np.clip(gp["slope"] * fine + gp["median_gap"], 0.4 * gp["median_gap"], 2.5 * gp["median_gap"])
        scale = gp["median_gap"] / ds
        v = np.concatenate([[0.0], np.cumsum(0.5 * (scale[1:] + scale[:-1]) * np.diff(fine))])
        v = v / max(v[-1], 1e-9) * (y1 - y0) + y0
        sy = np.interp(np.clip(vv, y0, y1), v, fine).astype(np.float32)
    else:
        sy = vv.astype(np.float32)
    lft = np.interp(sy, yy, Lv).astype(np.float32)
    wdt = np.interp(sy, yy, Wv).astype(np.float32)
    t = ((uu - X0) / max(X1 - X0, 1.0)).astype(np.float32)
    sx = (lft + t * wdt).astype(np.float32)
    out = cv2.remap(arr, sx, sy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(out), True


def scale_res(res, f):
    """把低 DPI 粗识别拿到的框按比例放大到正式渲染的像素系（v1 的探针路径用）。"""
    out = []
    for item in res or []:
        try:
            pts = [[float(pt[0]) * f, float(pt[1]) * f] for pt in item[0]]
            out.append([pts, item[1], item[2] if len(item) > 2 else 1.0])
        except Exception:
            continue
    return out


def correct(img, do_light=True, do_skew=True, do_dewarp=True):
    """总入口（v2，纯像素）。返回 (校正后的图, info dict)。"""
    info = {"light": False, "skew": 0.0, "skew_gain": 0.0, "dewarp": False,
            "uneven": 0.0, "lines": 0, "taper": 0.0, "taper_r2": 0.0, "edge_ratio": 0.0,
            "converge_ok": False, "gap_trend": 0.0, "y_remap": False, "ms": 0.0, "flags": []}
    t0 = time.time()
    im = img
    uneven = light_uneven(im)
    info["uneven"] = uneven
    if do_light and uneven >= LIGHT_UNEVEN_MIN:
        im = flatten_light(im)
        info["light"] = True
        info["flags"].append("light")
    if do_skew:
        im, ang, gain = deskew(im)
        info["skew"], info["skew_gain"] = ang, gain
        if abs(ang) >= SKEW_MIN:
            info["flags"].append("skew")
    if do_dewarp:
        lines = ink_lines(im)
        prof = envelope_profile(lines)
        info["lines"] = len(lines)
        if prof:
            info["taper"], info["taper_r2"] = prof["taper"], prof["r2"]
            info["edge_ratio"], info["converge_ok"] = prof["edge_ratio"], prof["converge_ok"]
            gp = gap_profile(lines)
            info["gap_trend"] = gp["trend"] if gp else 0.0
            im, done = dewarp(im, lines, prof=prof, gp=gp)
            if done:
                info["dewarp"] = True
                info["y_remap"] = bool(gp and gp["ok"])
                info["flags"].append("dewarp")
    info["ms"] = round((time.time() - t0) * 1000.0, 1)
    return im, info


# ================= 行序重建（不动像素，只动装配） =================
def _quad_angle(box):
    """四点框 -> 文字方向倾角（度）。取四边形最长的那条边，方向规定自左向右。

    不能按 y 排序取最上两点：当 |宽 x tan(角)| < 行高 时，最上的两个点其实是同一条竖边
    的两端（dx=0）-> 整档估不出角度（单测「全局 1.2 度」全 None，已踩过）。
    """
    try:
        pts = [(float(q[0]), float(q[1])) for q in box]
    except Exception:
        return None
    if len(pts) != 4:
        return None
    best = None
    for k in range(4):
        a, b = pts[k], pts[(k + 1) % 4]
        ln = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
        if best is None or ln > best[0]:
            best = (ln, a, b)
    _ln, a, b = best
    if b[0] < a[0]:
        a, b = b, a
    dx = b[0] - a[0]
    if dx < 8.0:
        return None
    ang = float(np.degrees(np.arctan2(b[1] - a[1], dx)))
    return ang if abs(ang) <= 25.0 else None


def _quad_size(box):
    """四边形 -> (长边均值, 短边均值) = (真实字宽, 真实字高)。

    为什么不用外接框：宽 1500px、倾 1.2 度的一行，外接框高 = 26 + 1500 x tan(1.2) = 57px，
    是字高的 2.2 倍。拿这个数算容差（0.55 x 57 = 31.6px）比行距的一半（44/2）还大 ->
    邻行会被粘住，判据跟着撒谎。单测「全局 -1.2 度」12 行变 24 行就是这么来的。
    """
    try:
        pts = [(float(q[0]), float(q[1])) for q in box]
    except Exception:
        return (0.0, 0.0)
    if len(pts) != 4:
        return (0.0, 0.0)
    ln = sorted(((pts[(k + 1) % 4][0] - pts[k][0]) ** 2 +
                 (pts[(k + 1) % 4][1] - pts[k][1]) ** 2) ** 0.5 for k in range(4))
    return ((ln[2] + ln[3]) / 2.0, (ln[0] + ln[1]) / 2.0)


def boxes_with_angle(res):
    """RapidOCR 原始返回 -> [{x0,y0,x1,y1,cx,cy,h,w,ht,wt,ang,text,score}]。

    和 ocr_utils.normalize_boxes 同口径（同样丢空文本、退化框），只多带两样：
      ang      —— 每个框自己检到的文字方向，是「行序重建」唯一的几何依据；
      ht / wt  —— 四边形的真实字高、字宽（理由见 _quad_size）。
    """
    out = []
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
            xs = [float(q[0]) for q in box]
            ys = [float(q[1]) for q in box]
        except Exception:
            continue
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if x1 - x0 <= 1 or y1 - y0 <= 1:
            continue
        wt, ht = _quad_size(box)
        out.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "cx": (x0 + x1) / 2.0,
                    "cy": (y0 + y1) / 2.0, "h": y1 - y0, "w": x1 - x0,
                    "ht": ht if ht > 1.0 else (y1 - y0), "wt": wt if wt > 1.0 else (x1 - x0),
                    "ang": _quad_angle(box), "text": text, "score": score})
    return out


# 为什么主力在这里：ocr_photo.json 实测 persp 档 认字率 acc = 1.0000，但行序 seq 只有
# 0.6103（combo 0.5112）—— 字一个没丢，全排在错的行里。机理：ocr_utils.group_lines 用
# 「中心 y 差 <= 0.65 x 行高中位数」把框并成行，而一条横跨 2,300px 的正文线在 1.2 度倾角下
# 左右两端高差就有 48px，远大于容差 -> 一行被劈成两三行、邻行又被粘回去。
# 所以修装配比修像素准得多，也便宜得多（零额外 OCR、不改一个像素）。
FOLLOW_MAX_GAP = 0.55       # 同线两框允许的最大水平间隙（占较窄框宽的比例）
FOLLOW_TOL = 0.55           # 同线判定容差 = 0.55 x 真实字高中位数（与生产 group_lines 同量级）
FOLLOW_MIN_BOXES = 4        # 少于 4 个框不值得重排


def _tan(ang):
    return float(np.tan(np.radians(ang or 0.0)))


def _dy_geom(a, b):
    """两框「是不是同一条基线」的纵向偏差（px）：双向预测取小的那个。

    只用 a 的倾角去预测 b：正角能过、负角不能过 —— 因为 a 的中心 y 是外接框中心，
    它相对真实基线的偏移随符号变号，误差不对称。取 min(|a 预测 b|, |b 预测 a|) 就对称了。
    """
    d1 = b["cy"] - (a["cy"] + _tan(a["ang"]) * (b["cx"] - a["cx"]))
    d2 = a["cy"] - (b["cy"] + _tan(b["ang"]) * (a["cx"] - b["cx"]))
    return min(abs(d1), abs(d2))


def cluster_idx(idxs, boxes, tol):
    """生产口径的中心 y 聚类分行，但全程按「框下标」操作（避免 dict 相等误配）。"""
    if not idxs:
        return []
    items = sorted(idxs, key=lambda i: boxes[i]["cy"])
    lines, cur, anchor = [], [], None
    for i in items:
        cy = boxes[i]["cy"]
        if anchor is None or abs(cy - anchor) <= tol:
            cur.append(i)
            anchor = cy if anchor is None else (anchor + cy) / 2.0
        else:
            lines.append(sorted(cur, key=lambda x: boxes[x]["x0"]))
            cur, anchor = [i], cy
    if cur:
        lines.append(sorted(cur, key=lambda x: boxes[x]["x0"]))
    return lines

def succ_right(boxes, tol, idxs=None):
    """每个框 -> 它右边「最近且几何同线」的那一个（至多一个后继）。idxs 用来把作用域限制在一栏内。

    先把几何关系定成一张函数图，再由图串行。不要一边播种一边认领：
    倾角为负时最右边的框中心 y 最高，会被当成第一行的种子先吃掉，它左边的伙伴之后
    再想找它就得「往左看」，链子当场断 -> 12 行散成 24 行（v2 的退化就是这个）。
    """
    pool = list(range(len(boxes))) if idxs is None else [i for i in idxs]
    n = len(boxes)
    out = {}
    for i in pool:
        a = boxes[i]
        best, bc = None, 1e18
        for j in pool:
            if i == j:
                continue
            b = boxes[j]
            if b["x0"] <= a["x0"]:
                continue
            gap = b["x0"] - a["x1"]
            if gap > FOLLOW_MAX_GAP * min(a["wt"], b["wt"]) or gap < -0.75 * max(a["wt"], b["wt"]):
                continue
            d = _dy_geom(a, b)
            if d > tol:
                continue
            cost = abs(gap) + d
            if cost < bc:
                bc, best = cost, j
        if best is not None:
            out[i] = best
    return out


def follow_baselines(boxes, tol, idxs=None):
    """沿基线串框成行：不看全局角度，靠每个框自己的倾角一步步走到行尾。"""
    pool = list(range(len(boxes))) if idxs is None else [i for i in idxs]
    if len(pool) < FOLLOW_MIN_BOXES:
        return [list(pool)] if pool else []
    succ = succ_right(boxes, tol, pool)
    has_pred = set(succ.values())
    lines, seen = [], set()
    for i in pool:
        if i in has_pred:
            continue
        chain, cur = [i], i
        while cur in succ and len(chain) <= len(pool):
            cur = succ[cur]
            if cur in seen or cur in chain:
                break
            chain.append(cur)
        lines.append(sorted(chain, key=lambda x: boxes[x]["x0"]))
        seen.update(chain)
    lines.extend([i] for i in pool if i not in seen)
    return lines


def same_line_pairs(boxes, tol, idxs=None):
    """参照关系（打分用，全程不看标注）：每个框它自己认的同线右邻。"""
    return sorted(succ_right(boxes, tol, idxs).items())


def tilt_drift(boxes, tol):
    """每行「两端高差」= |tan(框自身倾角)| x 框宽（px）。它是门控的唯一依据：

    生产按「中心 y 差 <= 0.55 x 字高」分行，只有当一行自身两端高差已经超过这个容差时，
    这套分行才会失效。平整页上中位高差 ~0px -> 直接不动（零回归）；横版正文一行 1,000~2,300px，
    1.2 度就是 21~48px > 容差 16.5px -> 才轮到沿基线串行。阈值不是拍的，是分行公式本身。
    """
    if not boxes:
        return {"median_px": 0.0, "p75_px": 0.0, "over": 0, "n": 0, "gate": False}
    dv = [abs(_tan(b["ang"])) * b["wt"] for b in boxes]
    med = float(np.median(dv))
    over = int(sum(1 for x in dv if x > tol))
    # 中位数（整页都斜）或 超过容差的框数占两成（只有半页斜 / 只有下半栏斜）—— 两条任一成立才开门。
    # 只用中位数会漏掉「只有下半页斜」这种真实拍照情形（单测第 07 档实测）。
    return {"median_px": round(med, 1), "p75_px": round(float(np.percentile(dv, 75)), 1),
            "over": over, "n": len(dv),
            "gate": bool(med > tol or over >= max(2, int(0.2 * len(dv))))}


def group_cost(lines_idx, pairs, boxes):
    """分行质量（阈值无关，只用几何参照自己的自洽性）：
      miss        = 几何说「同线」的两框，被这份分行拆到不同行（拆行）；
      false_merge = 同一行里相邻两框，几何并不认它们是同线右邻（粘行）。
    注意它只能当「否决票」，不能当唯一裁判：参照对本身就是按后继规则挑的，
    串链出来的行天然自洽（cost 恒为 0），所以必须再叠上 tilt_drift 门控与行数不增两条硬闸。
    """
    lid = {}
    for li, idxs in enumerate(lines_idx):
        for i in idxs:
            lid[i] = li
    pset = set(pairs)
    miss = sum(1 for i, j in pairs if lid.get(i) != lid.get(j))
    false = 0
    for idxs in lines_idx:
        if len(idxs) < 2:
            continue
        ss = sorted(idxs, key=lambda x: boxes[x]["x0"])
        for a, b in zip(ss, ss[1:]):
            if (a, b) not in pset:
                false += 1
    return {"miss": miss, "false_merge": false, "cost": miss + false,
            "lines": len(lines_idx), "pairs": len(pairs)}


def line_anchor(lines_idx, boxes, x_ref):
    """每条线归到「参考 x 处的基线高度」，用来定行序（倾斜页上不能直接比 cy）。"""
    out = []
    for idxs in lines_idx:
        pts = [boxes[i] for i in idxs]
        if len(pts) == 1:
            y = pts[0]["cy"] - _tan(pts[0]["ang"]) * (x_ref - pts[0]["cx"])
        else:
            xs = np.array([b["cx"] for b in pts], float)
            ys = np.array([b["cy"] for b in pts], float)
            ws = np.array([max(b["wt"], 1.0) for b in pts], float)
            if float(np.ptp(xs)) <= 1.0:
                y = float((ws * ys).sum() / ws.sum())
            else:
                sw = float(ws.sum())
                mx = float((ws * xs).sum() / sw)
                my = float((ws * ys).sum() / sw)
                sxx = float((ws * (xs - mx) ** 2).sum())
                slope = float((ws * (xs - mx) * (ys - my)).sum() / sxx) if sxx > 1e-9 else 0.0
                y = my + slope * (x_ref - mx)
        out.append(y)
    return out


def _rows_from_lines(lines_idx, boxes, x_ref, page_h, col=0, band_ratio=0.10):
    """一组（同一栏内的）行 -> 生产同款 rows 字典，按参考基线从上到下排序。"""
    rows = []
    anch = line_anchor(lines_idx, boxes, x_ref)
    for y, ln in sorted(zip(anch, lines_idx), key=lambda t: t[0]):
        pts = [boxes[i] for i in ln]
        rows.append({"text": " ".join(b["text"] for b in pts), "cy": y,
                     "cx": sum(b["cx"] for b in pts) / len(pts),
                     "x0": min(b["x0"] for b in pts), "x1": max(b["x1"] for b in pts),
                     "score": sum(b["score"] for b in pts) / len(pts), "n": len(pts),
                     "col": col,
                     "band": bool(page_h and (y < page_h * band_ratio
                                              or y > page_h * (1 - band_ratio)))})
    return rows


WIDE_SPAN_RATIO = 0.55      # 框宽 >= 页宽 55% 视为通栏件（标题/分隔条），不参与分栏判定
WIDE_MIN_KEEP = 2           # 剔掉通栏框后至少还要剩 2 个内容框，否则不硬凑分栏


def split_pools(boxes, page_w, page_h):
    """页 -> (mid, pools, wide_top, wide_bot, source)。pools = 各栏内容框下标；wide_* = 通栏框下标。

    source: "plain" 照抄 column_split 就成 / "band" 剔掉通栏框后才成 /
            "portrait" 纵向页（aspect < SLIDE_ASPECT），column_split 本就不主张栏结构 /
            "unknown" 横版页且两种方式都判不出栏 -> 上游闸0 必须拒绝改装配。

    先照抄 ocr_utils.column_split；判不出来时剔掉通栏框再判一次（robust 分支）。
    实测依据（ocr_order_unit.json 第 15 档）：横版幻灯片带通栏标题时，标题框横跨 x=mid
    会让 column_split 直接 return None，左右两栏落进同一个池子，基线串行于是把
    不同栏的框串成一行 —— Dseq = -0.0410。通栏框自己是标题，不参与串行，不受影响。
    通栏框按 cy 相对内容框的范围分成页眉组 / 页脚组，绝不插进栏中间。
    """
    import ocr_utils as OU
    n = len(boxes)
    all_idx = list(range(n))
    mid = OU.column_split(boxes, page_w, page_h)
    wide, robust = [], False
    if mid is None:
        cw = [i for i in all_idx if (boxes[i]["x1"] - boxes[i]["x0"]) < WIDE_SPAN_RATIO * page_w]
        if WIDE_MIN_KEEP <= len(cw) < n:
            m2 = OU.column_split([boxes[i] for i in cw], page_w, page_h)
            dropped = [i for i in all_idx if i not in set(cw)]
            # 被剔掉的框必须真的横跨 m2 —— 否则这刀判得不干净，宁可不分栏
            if m2 is not None and all(boxes[i]["x0"] < m2 < boxes[i]["x1"] for i in dropped):
                mid, wide, robust = m2, dropped, True
    if mid is None:
        # 纵向页：column_split 在 aspect 闸上就 return None，这是生产既有口径，不算「栏结构判不出」
        if page_w and page_h and page_w / page_h < OU.SLIDE_ASPECT:
            return None, [list(range(n))], [], [], "portrait"
        return None, [list(range(n))], [], [], "unknown"
    used = set(wide)
    content = [i for i in all_idx if i not in used]
    pools = [[i for i in content if boxes[i]["cx"] < mid],
             [i for i in content if boxes[i]["cx"] >= mid]]
    pools = [p for p in pools if p]
    if len(pools) < 2:
        return None, [list(range(n))], [], [], "unknown"
    tops = [min(boxes[i]["y0"] for i in p) for p in pools]
    bots = [max(boxes[i]["y1"] for i in p) for p in pools]
    lo, hi = min(tops), max(bots)
    w_top = [i for i in wide if boxes[i]["cy"] <= hi]
    w_top = [i for i in w_top if boxes[i]["y1"] <= lo]          # 整条压在内容区之上 -> 页眉组
    w_bot = [i for i in wide if boxes[i]["y0"] >= hi]           # 整条落在内容区之下 -> 页脚组
    rest = [i for i in wide if i not in set(w_top) and i not in set(w_bot)]
    w_top = sorted(w_top + rest, key=lambda i: boxes[i]["cy"])  # 与正文纵向交叠的通栏框按保守当页眉组
    w_bot = sorted(w_bot, key=lambda i: boxes[i]["cy"])
    return mid, pools, w_top, w_bot, ("band" if robust else "plain")


def reading_order_tilt(res, page_w=0.0, page_h=0.0, force=False):
    """生产 reading_order 的替代实现：同一批 OCR 框，换一种分行法。返回 (rows, info)。

    与生产同构，只在两处不同：
      1) 分行：生产按「中心 y 差 <= 容差」贪心聚类；这里按每个框自己的倾角沿基线串行；
      2) 行序：生产比 cy；这里比「参考 x 处的基线高度」（倾斜页上 cy 会骗人）。
    栏结构由 split_pools 决定（内含 column_split + 通栏框兜底）。两条实测教训：
      - 横版幻灯片是双栏版面，不分栏就把左栏末行和右栏末行串成一行，
        平整页 seq 从 0.9768 掉到 0.5681（v3 早期）；
      - 通栏标题会让 column_split 直接放弃，所以剔掉通栏框再判一次（第 15 档 Dseq=-0.0410）。
    三重闸门（任一不过就不动，保证零回归）见函数体内的「闸1/闸2/闸3」。
    """
    import ocr_utils as OU
    boxes = boxes_with_angle(res)
    info = {"boxes": len(boxes), "applied": False, "reason": "", "cost_prod": None,
            "cost_follow": None, "lines_prod": 0, "lines_follow": 0, "tol": 0.0,
            "drift": None, "columns": 1, "robust_split": False, "wide_boxes": 0,
            "split_source": "", "applied_chain": False, "applied_columns": False}
    if len(boxes) < FOLLOW_MIN_BOXES:
        return OU.reading_order(res, page_w, page_h), info
    tol = max(4.0, float(np.median([b["ht"] for b in boxes])) * FOLLOW_TOL)
    info["tol"] = round(tol, 1)
    mid, pools, w_top, w_bot, source = split_pools(boxes, page_w, page_h)
    info["columns"] = len(pools)
    info["robust_split"] = (source == "band")
    info["split_source"] = source
    info["wide_boxes"] = len(w_top) + len(w_bot)
    drift = {"per_column": [], "gate": False}
    for p in pools:
        dd = tilt_drift([boxes[i] for i in p], tol)
        drift["per_column"].append(dd)
        drift["gate"] = drift["gate"] or dd["gate"]
    drift["median_px"] = max((x["median_px"] for x in drift["per_column"]), default=0.0)
    drift["over"] = sum(x["over"] for x in drift["per_column"])
    drift["n"] = sum(x["n"] for x in drift["per_column"])
    info["drift"] = drift
    cp = cf = 0
    prod_l, follow_l = [], []
    for p in pools:
        pr = cluster_idx(p, boxes, tol)
        fo = follow_baselines(boxes, tol, p)
        pairs = same_line_pairs(boxes, tol, p)
        c1, c2 = group_cost(pr, pairs, boxes), group_cost(fo, pairs, boxes)
        cp += c1["cost"]
        cf += c2["cost"]
        prod_l.append((c1["lines"], pairs, pr))
        follow_l.append((c2["lines"], pairs, fo))
    info["cost_prod"] = {"cost": cp, "lines": sum(x[0] for x in prod_l)}
    info["cost_follow"] = {"cost": cf, "lines": sum(x[0] for x in follow_l)}
    info["lines_prod"], info["lines_follow"] = info["cost_prod"]["lines"], info["cost_follow"]["lines"]
    info["pairs"] = sum(len(x[1]) for x in prod_l)
    # 闸0（最硬，先于代价比较）：横版页的栏结构建立不起来就不许动装配。
    #   实测依据 ocr_geo.json combo 档：透视+歪斜把栏缝压到 -3~32px（< 1% 页宽），
    #   column_split 判不出 mid -> 左右两栏进同一个池子 -> 基线串行把不同栏粘成一行，
    #   4 页里 8~24 行有 5~9 行跨栏，逆序对 +91 / 相邻断裂 +16（v3 第一次全量实测）。
    #   而几何上「等宽三栏」和「一栏被断成三段」根本分不开（合成件 01-10 档就是这个形状），
    #   所以这里不猜、直接拒绝：宁可不赚 combo 那 +0.0173 的 seq。
    if source == "unknown" and not force:
        info["applied"] = False
        info["applied_chain"] = info["applied_columns"] = False
        info["reason"] = "column_structure_unresolved"
        return OU.reading_order(res, page_w, page_h), info
    # 三道闸（顺序即优先级，都进 JSON 供反解）：
    #   闸1 生产分行和几何参照矛盾（cp>0）—— 平页上 cp=0，压根不会走到串行；
    #   闸2 串行代价严格更低（cf<cp）；
    #   闸3 串行结果不许更碎（行数不增）—— 这条是硬保险：cf 恒等于 0（参照就是按后继规则挑的，
    #        串行天然自洽），所以光比代价会撒谎，必须再用量纲无关的行数一票否决。
    chain = force or (cp > 0 and cf < cp and info["lines_follow"] <= info["lines_prod"])
    # 第二个独立开关：栏结构。plain 是生产本来就有的（不带来任何变化）；
    # band 是「剔掉通栏框后才判出两栏」—— 生产在这里必然串栏，换不换分行法都该把栏分开。
    # 实测：合成 15 档（横版双栏 + 通栏标题 + 透视），生产 seq 0.0990，
    # 只启用 columns（沿用生产的 cy 聚类）就能到 1.0000，与链串行无关。
    columns = (source == "band") or force
    ok = chain or columns
    reason = ("forced" if force and ok else
              "prod_already_consistent" if cp == 0 else
              "cost_not_better" if cf >= cp else
              "more_fragments" if info["lines_follow"] > info["lines_prod"] else "follow_better")
    if columns and not chain:
        reason = "columns_only"
    elif columns and chain:
        reason = "columns_and_chain"
    info["applied"], info["reason"] = bool(ok), reason
    info["applied_chain"], info["applied_columns"] = bool(chain), bool(columns)
    if not ok:
        return OU.reading_order(res, page_w, page_h), info
    x_ref = float(np.percentile([b["x0"] for b in boxes], 10))
    band = getattr(OU, "BAND_RATIO", 0.10)
    rows = []
    for grp in (w_top, w_bot):                      # 通栏框只聚类不串行，且永不参与判定
        if grp:
            rows.extend(_rows_from_lines(cluster_idx(grp, boxes, tol), boxes, x_ref,
                                         page_h, -1 if grp is w_top else 2, band))
    for ci, p in enumerate(pools):
        rows.extend(_rows_from_lines((follow_l if chain else prod_l)[ci][2],
                                     boxes, x_ref, page_h, ci, band))
    if mid is not None:
        head = [r for r in rows if r["col"] == -1]
        body = sorted([r for r in rows if r["col"] not in (-1, 2)], key=lambda r: (r["col"], r["cy"]))
        tail = [r for r in rows if r["col"] == 2]
        rows = head + body + tail
    return rows, info
