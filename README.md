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
| 答案缓存 + 等待全异步 | 160 次 `/api/health` @16 并发：墙钟 **1,959 → 230 ms**（8.5 倍），req/s **81.7 → 695.8** | p50 **185.8 → 20.9 ms**，p95 **246.7 → 32.5 ms**，事件循环最大滞后 **98.2 → 6.9 ms** |
| 重复提问 | **2,889.9 → 1.0 ms**（命中 Redis 答案缓存，返回体标注原始耗时 1,879.9 ms） | 3 个并发相同问题：墙钟 **6,781.4 → 12.2 ms** |
| OCR 缓存三档 | 冷启 **43.0 s** → 磁盘命中 **4.37 s** → 只留 Redis **5.60 s**（净省 **41.4 s**） | 4 页零文字层扫描件，三臂 `text_sha` 全等 `015869b5f6c102d1`、`chars_added=2787` |

## 并发、缓存与只读演示

**三层缓存（都落 Redis，不只内存）**

| 层 | 内容 | Key 形态 | 命中证据 |
|---|---|---|---|
| L1 进程内 | 同进程重复键 | dict | 第 3 次上传 `hits_l1_memory=4` |
| L2 Redis | 页图 OCR 文本、整段解析、切块、答案、计数 | `rag:*` | 换新进程 + 删掉磁盘缓存目录后 `hits_l2_redis=4`，5.60 s 完成（进程重启内存必然丢，Redis 不丢） |
| L3 磁盘 | `.ocr_cache/*.json` | 按页图片 hash | 冷启后回灌 Redis：`db_keys` 2 → 7，`saved_ms=41,417.6` |

**同步等待改异步**

- `redis_cache.py` 增 `a*` 系列协程包装（`asyncio.to_thread`），`counters_add` 由 2 次 RTT 合并为 1 次 pipeline。
- `main.py` 里 `_record_timing / _timing_rows / _last_timing / _ocr_status_a / _index_size` 全部改 `await`，`async def` 里不再有同步 `.invoke()` 阻塞事件循环；`/api/health` 的索引体积也走线程池。
- 答案缓存命中**不占**演示配额（`demo_chats` 2 问后仍为 1），且返回体诚实标注 `cached:true / cache_tier / orig_total_ms`，`/api/timings` 的百分位剔除缓存行，避免自欺。
- 评测完整性：所有 A/B 脚本注入 `no_cache:true`，压测脚本注入 `RAG_ANSWER_CACHE=off` —— 否则缓存会把第二次实验变成第一次的回放。

**只读公网演示（`RAG_PUBLIC_DEMO=on`）**

- 启动时按 `RAG_DEMO_FILE` 预置一份虚构语料（`示例员工手册.md`，4,691 B → 7 块，0.3 s），不依赖任何私有文档。
- `POST /api/upload` → **403 中文拒绝**，防止访客换成自己的库再公开问答。
- 问答上限 `RAG_DEMO_CHAT_CAP=300`；前端用 `RAG_DEMO_BUILD=1`（`publicDir:false`）构建 `dist_demo`，**课件不进包**：线上 `GET /lesson-09.html` 只返回 1,692 B 的应用外壳，内容无 `MRR`。
- 一键发布：`./publish_demo.ps1`（redis → 构建 → 后端 8010 → 预览 4173 → 隧道 → 写 `docs/demo.json` → push）。

**实测（公网链路，经 Cloudflare 隧道）**

| 项 | 结果 |
|---|---|
| `GET /` | 200 / 1,692 B / 1.34 s |
| `POST /api/chat` | 200 / 3,250 B，墙钟 3.02 s，服务端 `total_ms=1815.5`，答案数值（550 元/晚、120 元/天、30 自然日、500 元以上需发票）全部命中语料 |
| 重复同一问 | **1.1 ms**（`cache=L1`） |
| `POST /api/upload` | **403** |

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
| `RAG_ANSWER_CACHE` | on | 整问答案缓存（key = promptVer|collection|query|recall_k|top_k|model 的 sha256）；`off` 供压测/评测复算 |
| `RAG_OCR_COUNT_TTL` | 5 s | 缓存条目数改为 TTL 记忆 + 增量自增：遍历 stat 在 3,800 条目时要 **383.5 ms**，缓存后 **1.5 ms** |
| `RAG_PUBLIC_DEMO` / `RAG_DEMO_FILE` / `RAG_DEMO_CHAT_CAP` | off / 无 / 300 | 只读演示：锁库、403 上传、限问答数 |

## API

| 方法 | 路径 | 作用 |
|---|---|---|
| POST | `/api/upload` | 解析入库（返回块数、按格式选中的 size、OCR 统计） |
| POST | `/api/chat` | 问答（多轮查询改写 → 召回 → 精排 → 生成 + 引用） |
|  |  | 命中缓存时返回 `cached/cache_tier/orig_total_ms`；请求体加 `no_cache:true` 可强制走全流程 |
| GET | `/api/health` | 依赖与开关状态（OCR / Redis / 模型） |
| GET | `/api/timings` | 分段延迟（召回 / 精排 / 生成） |
| GET | `/api/chunk-sizes` | 各格式的切块参数 |
| GET | `/api/suggestions` | 推荐问题 |
| GET | `/api/limits` `/api/loop_lag` | 并发准入与事件循环滞后观测 |

## 目录

```
backend/   main.py(78,376 B) + ocr_geo.py + ocr_utils.py + redis_cache.py(15,646 B)
frontend/  index.html / vite.config.js / src(9 个文件)
docs/      GitHub Pages 项目主页 + demo.json（公网隧道地址，脚本自动维护）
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
- 答案缓存是**整问级**（同参数同问题才命中），不做语义近似命中 —— 近似命中会让评测和引用一起失真。
- 公网演示走 trycloudflare 临时隧道：地址每次重启会变、有 IP 级 429 限流，且本机系统 DNS 对 `*.trycloudflare.com` 返回 NXDOMAIN（需浏览器安全 DNS 或把适配器 DNS 设为 223.5.5.5）。长期方案是 HF Spaces / Render（需账号与 ≥2 GB 内存，bge + 精排常驻）。