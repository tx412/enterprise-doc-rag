# 企业文档 RAG（FastAPI + React）

私有文档问答网站：上传 md / txt / pdf / docx / json，回答可溯源到原文页码。核心技术主张是**两阶段检索**（向量宽召回 → cross-encoder 精排）、**扫描件 OCR 门控**与**三层缓存 + 真异步并发**，并且每个技术决策都由实测数据决定，而不是凭感觉调参。

- 后端：FastAPI + LangChain + Chroma + `bge-small-zh-v1.5`（encode 输出 **512 维**）+ `bge-reranker` + DeepSeek
- 前端：React 18 + Vite（`frontend/`）
- 分词：`jieba` 关键词与向量召回做混排（RRF）
- 缓存：L1 进程内存 → L2 Redis → L3 磁盘（按页「图片 hash → 文本」）
- 并发：`ainvoke` + `asyncio.to_thread` + `Semaphore` 准入闸

## 关键数字（本机实测，非估算）

| 主题 | 结果 | 口径 |
|---|---|---|
| 两阶段检索 | recall@5 **0.808 → 1.000**，MRR@5 **0.658 → 0.974** | 26 题，向量 top20 → cross-encoder top5；符号检验 **10 好 / 0 差，p=0.0020** |
| 单变量隔离 | 扩窗口本身贡献 **0**（两臂 **26/26 逐题同名次**） | +48% 全部归因精排，避免把功劳记错 |
| 扫描件 OCR | recall@5 **0.000 → 1.000**，且与文字层**逐题名次完全一致** | 12 页零文字层扫描件 / 10 题；`MRR@5=(9×1+1/2)/10=0.9500` |
| 精排代价 | 纯向量 **14.9 ms/次** vs 加精排 **2,304.6 ms/次**（155 倍） | 所以精排只扫候选池，不进主召回 |
| 缓存收益 | 整段解析 **96.0 s → 9.1 s**（10.6 倍），OCR 净耗时 **19.7 倍** | 真实 `/api/upload` 首传 106.9 s → 二传 10.3 s |
| 三层缓存可靠性 | 重启进程 **12/12 命中 Redis**；清 Redis 服务不断；磁盘搬走也能活 | 5 档故障注入 |
| 伪异步修复 | 事件循环滞后 **9,811.7 ms → 11.2 ms**（876 倍）；4 路并发墙钟 **17,466 → 11,880 ms** | 串行铁证：`wall4/单发 = 4.01`（理论 4.00） |
| PDF 版式 | 内容流≠视觉顺序：**66 逆序对 / 17 处断裂**；`sort=True` 更糟（**80 / 60**） | 参考序 = 先左栏后右栏、栏内按 y |
| 中文切块 | 固定 size=200 → 句中切断 **77.1%**；段落边界重排后 **15.0%** | 逐块判定块末是否止于句末标点 |
| 端到端延迟 | 召回 **23.5 ms** / 精排 **2,452 ms** / 生成 **1,943 ms**（`/api/timings` 中位） | OCR 是一次性入库成本，不进问答延迟 |

## 架构

```mermaid
graph LR
  A["上传 md/txt/pdf/docx/json"] --> B["格式解析（5 类）"]
  B --> C{"文字层 <30 字<br/>且最大位图 ≥15% 版面?"}
  C -- 是 --> D["渲染 96 DPI → PP-OCRv3（4 线程上限）"]
  C -- 否 --> E["文字层 blocks（保留页码）"]
  D --> F["行序重建：分栏排序 + 页眉页脚剥离"]
  E --> F
  F --> G["自适应切块：按格式选 size/overlap"]
  G --> H["向量召回 top20（bge 512 维）+ jieba 关键词混排"]
  H --> I["cross-encoder 精排 top3"]
  I --> J["DeepSeek 生成 + 页码溯源"]
  K["三层缓存 L1 / L2 Redis / L3 磁盘"] -.-> D
```

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env          # 填 DEEPSEEK_API_KEY / TAVILY_API_KEY
python -m uvicorn backend.main:app --port 8000

cd frontend && npm install && npm run dev   # http://127.0.0.1:5173
```

Windows 可一键起两个服务：`./start_demo.ps1`。Redis 可选，没装会自动退化到 L1+L3。

## 可调开关（每个都有实测理由）

| 变量 | 默认 | 依据 |
|---|---|---|
| `RAG_OCR_DPI` | 96 | ≥72 DPI 后检测输入恒为 1778×1000；200 DPI 认字率 98.41% **反低于** 96 档 98.48%，却慢 73% |
| `RAG_OCR_THREADS` | 4 | onnxruntime 默认按 24 核起线程，实测 **24,143 ms/页** vs 4 线程 **11,211 ms/页** |
| `RAG_OCR` | on | `off` 时扫描件返回 **400 + 中文原因**（旧行为是 200 + 空库，症状「问什么都说没有」） |
| `RAG_ASYNC` | on | `off` 复现串行：完成时间成等差阶梯，`ratio=4.01` |
| `RAG_CPU_WORKERS` | 2 | 1/2/4 档 4 并发墙钟都是 ~13.8 s —— 吞吐与线程数无关，取 2 换更稳的 p95 |
| `RAG_MAX_CHATS` / `RAG_QUEUE_HARD` | 3 / 20 | 准入闸：超载直接不接活，而不是把事件循环拖死 |

## API

| 方法 | 路径 | 作用 |
|---|---|---|
| POST | `/api/upload` | 解析入库（返回块数、按格式选中的 size、OCR 统计） |
| POST | `/api/chat` | 问答（多轮查询改写 → 召回 → 精排 → 生成 + 引用） |
| GET | `/api/health` | 依赖与开关状态（OCR / Redis / 模型） |
| GET | `/api/timings` | 分段延迟（召回 / 精排 / 生成） |
| GET | `/api/chunk-sizes` | 各格式的切块参数 |
| GET | `/api/suggestions` | 推荐问题 |
| GET | `/api/limits` `/api/loop_lag` | 并发准入与事件循环滞后观测 |

## 目录

```
backend/   main.py(67,883 B) + ocr_geo.py + ocr_utils.py + redis_cache.py
frontend/  index.html / vite.config.js / src(9 个文件)
docs/      GitHub Pages 项目主页
```

## 本仓库有意不包含

| 不包含 | 原因 |
|---|---|
| 语料原文（公司制度 PDF、扫描件、渲染页）≈ 39 MB | 第三方与内部资料，不公开分发 |
| 评测脚本与实测数据（48 个 `rag_eval_*.py`/`bench_*.py` + 103 个 JSON） | 结果 JSON 内嵌语料片段（单份 OCR 抽取件含 **23,777 个连续汉字**）；上表的复算口径见 `RAG实测交付` 交付包，仅本地留存 |
| 课件/学习网页（`lesson-*.html`、`rag-handout.html`） | 个人学习笔记，非作品代码 |
| `.env`、简历、`chroma_db/`、`ocr_work/`、`.venv/` | 密钥 / 隐私 / 可重建派生数据（≈ 2.9 GB） |

因此侧栏里的「讲义 / 第 N 课」入口在克隆仓库后是空链接 —— 那是本地学习笔记，不随包发布。
无语料时脚本会显式报错而不是静默返回 200，这条行为本身也是被实测过的。

## 已知的局限（别当成已解决）

- 图内 OCR（路径 B）代码在，但两份测试件都走整页扫描，**图内 OCR 0 页 → 收益未实测**。
- 拍照件只做了 11 个合成退化变体，真机拍摄的畸变/阴影未测；重排只解决栏序，不做几何校正。
- 样本量偏小（10 / 26 题），网格每档 1~3 次，**没有置信区间**；残余句中切断 30.0%。
- 单请求没变快反而 **+49%**（4,401.9 → 6,574.2 ms）：异步化解决的是排队，不是算力。