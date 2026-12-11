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
| 跨重启缓存 | 重启后同一问命中 **L2（Redis）服务端 1.5 ms**（原始 2,969.7 ms），此时 `l1_answers.entries=0` | 稳定 collection 名 + 答案键入库；额度计数 `demo_chats=4` 也不被重启清零 |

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
- 问答上限 `RAG_DEMO_CHAT_CAP=300`，**按东八区自然日计数且存 Redis**（`rag:demo_chats:YYYY-MM-DD`，INCR 原子 + 26 h TTL）：前端用 `RAG_DEMO_BUILD=1`（`publicDir:false`）构建 `dist_demo`，**课件不进包**：线上 `GET /lesson-09.html` 只返回 1,692 B 的应用外壳，内容无 `MRR`。
- 预置语料的 collection 名由**内容哈希**派生（`demo-279be1ccc6cf`），所以答案缓存能跨重启复用；真实上传仍是随机名（换库即换键，旧答案自动作废）。
- 一键发布：`./publish_demo.ps1`（redis → 构建 → 后端 8010 → 预览 4173 → 隧道 → 公网自检 → 写 `docs/demo.json` → push）。
- 只想复测不改隧道：`./publish_demo.ps1 -Check`（读 `docs/demo.json` 里的地址做自检，不重开隧道、不提交）；`-OnlyTunnel` 跳过前端构建只重探隧道。
- 看门狗：`./watch_demo.ps1` 由计划任务每 15 分钟跑一次，负责拉起 redis / 8010 / 4173，并在 cloudflared 进程消失时重开隧道（同一 IP 有 429 配额，脚本内限流 30 分钟一次）。

**实测（公网链路，经 Cloudflare 隧道）**

| 项 | 首轮实测（12-09） | 复检（12-11，机器重启后重发） |
|---|---|---|
| `GET /` | 200 / 1,692 B / 1.34 s | 200 / 1,692 B / 2.73 s |
| `GET /api/health` | 200 / 1,069 B | `demo=true chunks=7 preload=ok redis=up` |
| `POST /api/chat` 冷问 | 200 / 3,250 B，墙钟 3.02 s，服务端 `total_ms=1815.5` | 墙钟 2.38 s，服务端 `total_ms=1647.6`，答案命中 550 元/晚、400 元/晚 |
| 重复同一问 | 服务端 **1.1 ms**（`cache=L1`） | 服务端 **1.0 / 1.2 ms**，墙钟 1.13 s（跨境链路占大头） |
| `POST /api/upload`（带真实文件） | 403 | **403** + 中文原因 |
| `GET /lesson-09.html` | 1,692 B 应用外壳，无 `MRR` | 200 / 1,692 B，`含MRR=False` |
| 配额计数 | 2 问后 `demo_chats=1` | 5 次问答后 `demo_chats=1`（缓存命中不计额度） |

**打不开时先查 DNS，别急着判服务下线**：新建的 `*.trycloudflare.com` 记录常被运营商 DNS 负缓存，
本机 12-09 实测系统 DNS 返回 NXDOMAIN 而 223.5.5.5 / 8.8.8.8 正常；12-11 复测系统 DNS 已能解析
（`2606:4700::6810:e784` + `104.16.231.132`），说明是负缓存过期而非封锁。注意 trycloudflare
**没有泛解析**，每条隧道一条 A 记录，所以拿任意随机子域去测 DNS 得到的 NXDOMAIN 不能作为判据。

### 验收脚本（可复跑，不是口头承诺）

`python scripts/verify_public_demo.py [base_url] [--ip 解析IP]` —— 7 项断言：health 锁库、冷问必未命中缓存、
重复问命中层级且服务端 <50 ms、`no_cache` 强制真算、演示配额只计真算、访客上传 403、课件不泄漏。
本机与公网各跑一次 **7/7 PASS**：

| 断言 | 本机 `127.0.0.1:8010` | 公网隧道 |
|---|---|---|
| 冷问（服务端 / 墙钟） | 3,477.7 / 3,482 ms | 2,478.6 / 7,423 ms |
| 重复问（服务端 / 墙钟） | **0.9 / 20 ms**（L1） | **1.1 / 2,716 ms**（L1） |
| `no_cache` 强制真算 | 1,870.6 ms | 2,065.6 ms |
| 配额增量 | +2 | +2 |
| 带真实文件的上传 | 403 | 403 |
| 课件探测 | 404（后端未挂载该路径） | 200 应用外壳 1,692 B，无 `MRR` |

两轮都 **7/7 PASS**。墙钟与服务端差了 1.5~5 s，全是 Cloudflare 隧道 + 跨境链路，
所以对外只报服务端耗时、把墙钟单列 —— 否则就是把网络账算到模型头上。

缓存断言踩过一个坑，值得记下来：第一版拿固定问题当「冷问」，结果复用了上一轮的 L1，
「配额 +2」断言直接假失败 —— 所以脚本给冷问加了时间戳校验码，保证必未命中。

**自愈（12-11 升级为三态判定）**：`watch_demo.ps1` 由计划任务 `RAG-DemoWatch` 每 15 分钟执行
（实测系统于 11:11、11:26、11:41 自行触发，整轮 3~9 秒，只探测不重建）。
只有「redis/后端/预览真缺」或「cloudflared 进程真消失」才调 `publish_demo.ps1`，
且两次重建隧道间隔 ≥30 分钟（quick tunnel 有 IP 级 429 配额，且地址会变）。

公网探测从「失败就计数」改成 **ok / dns / local / down** 四态，因为原来有一类误判很贵：
DNS 负缓存时服务其实活着，但旧逻辑连数 3 次失败（=45 分钟）就会重建隧道 —— **换掉一个已经传播出去的地址**，
新地址又立刻被同一批运营商负缓存，等于自己把自己搞下线。四态实测（`./watch_demo.ps1 -SelfTest`）：

| 场景 | 判定 | 依据 | 耗时 | 是否重建隧道 |
|---|---|---|---|---|
| 正常运行 | `ok` | 系统 DNS + HTTPS 直接 200，`chunks=7` | 2,174 ms | 否 |
| 系统 DNS 解析失败/走不通，公共 DNS 能解析 | `dns` | 223.5.5.5 解析到 `104.16.230.132` → `curl --resolve` 拿到 200 且 `chunks=7` | 4,851 ms | **否**（旧逻辑会重建） |
| 随机不存在的隧道域名 | `down` | 三家公共 DNS 全解析不出（no-dns-record） | 2,877 ms | 计数，连续 2 次才重建 |
| 隧道不通 **且** 本机 `127.0.0.1:8010` 也不健康 | `local` | 后端 wedged / 整机异常 | — | 连续 2 次 → 重建整套 |

判定为 `dns` 时日志明确写「判定为本地/运营商 DNS 负缓存：不重建隧道」，并把 `bad`、`bad_local` 同时清零；
`_watch.json` 现在会持久化 `bad / bad_local / last_tunnel / url`。用 `RAG_WATCH_SKIP_SYS=1` 可复现第二行那个场景
（该变量只跳过系统 DNS 探测，不影响正常巡检）。

**故障注入实测（12-11 11:45-11:47，真的把服务杀了）**：手动结束 4173 预览进程（PID 9036，确认过命令行是
`vite preview --outDir dist_demo --port 4173`）→ 公网立刻 **502 Bad Gateway** → 看门狗 11:46:31 检出
`preview4173=False` → 调 `publish_demo.ps1 -SkipBuild -KeepTunnel`：
11:46:41 后端健康、11:46:43 拉起预览、**11:46:56 旧地址探活 200 → 沿用不换域名**、11:47:21 自检全绿
（首页 200/1,692 B、upload 403、课件 200 无 `MRR`、冷问 `total_ms=4930.2` cached=False、重复问 **2.1 ms** 命中 L1）。
**检出→恢复完成 57 秒**，公网地址全程未变。没有 `-KeepTunnel` 时这一步会杀掉 cloudflared 重开 quick tunnel，
地址一变，已经转出去的链接当场失效，还要再排一次 429 和一轮 DNS 负缓存。

顺带修掉一个日志污染：`publish_demo.ps1` 被 `Start-Process` 重定向时按 OEM 代码页（本机 936/GBK）输出，
上层用 UTF-8 读就把乱码写进了 `watch.log`（11:47 那批 `pub|` 行可见）。现在子进程顶部强制
`[Console]::OutputEncoding = UTF8`（实测重定向字节头变成 `e5 ad 90` = 「子」），
`watch_demo.ps1` 再加一道兜底：按 UTF-8 解出 `` 就退回 ANSI 重读（GBK/UTF-8 两份样本分别命中
`fallback-ANSI` 与 `utf8-ok`）。

`schtasks /sc onlogon` 变体需管理员权限（实测 Access denied）；登录态下分钟级任务本身会续跑。

### 让演示持续在线的电源前提（12-11 实测）

自托管演示最大的敌人不是代码，是 Windows 的省电策略。实测本机（笔记本，`PCSystemType=2`）：

| 项 | 默认值 | 现在 | 命令 |
|---|---|---|---|
| AC 睡眠超时 `STANDBYIDLE` | **900 s**（15 分钟必睡，恰好等于看门狗周期） | 0 = 从不 | `powercfg /change standby-timeout-ac 0` |
| DC 睡眠超时 | 600 s | 0 = 从不 | `powercfg /change standby-timeout-dc 0` |
| AC/DC 休眠超时 `HIBERNATEIDLE` | **10800 s = 3 小时** | 0 = 从不 | `powercfg /change hibernate-timeout-ac 0` |
| 磁盘超时 | 20 分钟 | 0 | `powercfg /change disk-timeout-ac 0` |
| 关屏 | 5 分钟 | 保留（不影响服务） | — |

前两项是 12-11 上午改的；第三项（休眠 10800 s）是同日 11:29 回查 `powercfg /q SCHEME_CURRENT` 时新发现的，
同样已归零。这类「默认值刚好卡在你离开多久」的坑，只能靠回查电源方案确认，
不能因为 `powercfg /change` 没报错就当它不存在。

**仍未解决：合盖动作。** `powercfg /q SCHEME_CURRENT SUB_BUTTONS` 展开后子组里只有
「开始菜单电源按钮」（`UIBUTTON_ACTION`），**没有**「合上盖子时的操作」（GUID
`5ca83367-6e45-459f-a27b-476b1d01c936`）；对 `LIDACTION` 执行 `setacvalueindex` 静默无效，
复查整机方案也搜不到该 GUID。结论：这台机器的电源方案不暴露合盖策略，**合盖大概率仍会睡眠**，
而 `SetThreadExecutionState` 这类「请求保持唤醒」拦不住合盖事件。对外演示期间请保持盖子开启；
`watch_demo.ps1` 能在唤醒后 15 分钟内把服务捞回来，但隧道地址可能会变。

`powercfg /h`（休眠开关）需要管理员权限，实测被拒；上表 4 条 `powercfg /change` 不需要。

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
| `RAG_REDIS_DAY_TTL` | 93600 s | 演示额度的键 TTL 取 26 h：比一天多 2 h，既不会当天提前失效，也不会挡住次日重置 |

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
scripts/   verify_public_demo.py（公网契约验收，7 项断言）
根目录     start_demo.ps1 / publish_demo.ps1 / watch_demo.ps1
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
- 公网演示走 trycloudflare 临时隧道：地址每次重启会变（本机实测连续 2 次 429 后需等约 2 天配额恢复才一次成功），且新建域名常被运营商 DNS 负缓存 1~2 天。长期方案是 HF Spaces / Render（需账号与 ≥2 GB 内存，bge + 精排常驻）。
- 演示进程跑在个人电脑上，关机即下线；`watch_demo.ps1` 只能自愈进程，救不了断电。