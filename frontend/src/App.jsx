import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import Button from './components/Button.jsx'
import Badge from './components/Badge.jsx'
import { Icons } from './components/Icons.jsx'
import Message from './components/Message.jsx'
import Sidebar from './components/Sidebar.jsx'
import Composer from './components/Composer.jsx'

// 兜底示例（后端没返回建议问题时用，例如尚未加载文档 / 旧版本后端）
const SUGGESTIONS = [
  '上班时间是怎么规定的？',
  '迟到、早退会怎么处理？',
  '旷工多少天会被除名？',
  '出差每天补助多少钱？',
]

const DEFAULT_PARAMS = { chunkSize: 200, autoChunk: true, recallK: 20, topK: 3 }

// 建议问题来源说明：接口会如实标 source，界面不假装「问题都是文档里的」
const SUGGESTION_HINTS = {
  heading: '示例问题按当前文档的章节结构自动生成',
  mixed: '示例问题部分来自文档章节，其余为通用问法',
  generic: '未识别到章节结构，示例为通用问法',
  fallback: '示例问题为内置模板，上传文档后自动切换',
  none: '示例问题为内置模板，上传文档后自动切换',
}

export default function App() {
  const [filename, setFilename] = useState('')
  const [chunks, setChunks] = useState(0)
  const [pages, setPages] = useState(null)
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [uploading, setUploading] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [docFormat, setDocFormat] = useState(null)   // 当前文档格式（后端判定）
  const [ocr, setOcr] = useState(null)              // 本次解析的 OCR 统计（仅 PDF）
  const [appliedSize, setAppliedSize] = useState(null) // 实际生效的 chunk_size
  const [presets, setPresets] = useState([])          // 后端实测的「格式 -> size」表
  const [suggestions, setSuggestions] = useState(SUGGESTIONS) // 随文档结构变化的示例问题
  const [suggestionSource, setSuggestionSource] = useState('fallback')
  const [params, setParams] = useState(DEFAULT_PARAMS)
  const [online, setOnline] = useState(null)
  const [runtime, setRuntime] = useState(null)      // /api/limits + /api/loop_lag
  const [ocrStatus, setOcrStatus] = useState(null)  // /api/health -> ocr_status（缓存分层 / Redis）
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || 'light')

  const scrollerRef = useRef(null)

  useEffect(() => {
    if (!sidebarOpen) return
    const onKey = (e) => e.key === 'Escape' && setSidebarOpen(false)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [sidebarOpen])

  // ── 主题：跟随系统首选项，用户切换后持久化 ──────────────────
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try {
      localStorage.setItem('mimir-theme', theme)
    } catch {
      /* 隐私模式下忽略 */
    }
  }, [theme])

  // ── 运行状态：见下方 pollRuntime ──
  // ── 建议问题：按当前文档的章节结构生成，换文档后示例不会还停在旧话题 ──
  const loadSuggestions = useCallback(async () => {
    try {
      const res = await fetch('/api/suggestions')
      const data = await res.json()
      const items = Array.isArray(data.items) ? data.items.filter(Boolean) : []
      setSuggestions(items.length ? items.slice(0, 4) : SUGGESTIONS)
      setSuggestionSource(items.length ? data.source || 'generic' : 'fallback')
    } catch {
      setSuggestions(SUGGESTIONS)
      setSuggestionSource('fallback')
    }
  }, [])

  // ── 健康检查：刷新后恢复「后端已加载哪份文档」，而不是丢状态 ────
  useEffect(() => {
    let alive = true
    async function ping() {
      try {
        const res = await fetch('/api/health')
        const data = await res.json()
        if (!alive) return
        setOnline(true)
        if (data.loaded) {
          setFilename(data.filename || '已加载文档')
          setChunks(data.chunks || 0)
          setPages(data.pages ?? null)
          setDocFormat(data.format ?? null)
          setAppliedSize(data.chunk_size ?? null)
          setOcr(data.ocr ?? null)
          setOcrStatus(data.ocr_status ?? null)
          loadSuggestions()
        }
      } catch {
        if (alive) setOnline(false)
      }
    }
    ping()
    const timer = setInterval(ping, 30000)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [loadSuggestions])

  // ── 运行状态：并发闸 + 事件循环滞后。只在标签页可见时轮询（15 s 一轮），
  //    隐藏就停；问答结束后立刻补一次——数字真正会变的只有那一刻。──
  const refreshRuntimeRef = useRef(null)
  useEffect(() => {
    let alive = true
    let timer = null
    async function pollRuntime() {
      try {
        const [limits, lag] = await Promise.all([
          fetch('/api/limits').then((r) => (r.ok ? r.json() : null)),
          fetch('/api/loop_lag').then((r) => (r.ok ? r.json() : null)),
        ])
        if (!alive || !limits) return
        setRuntime({ ...limits, lag: lag || {} })
      } catch {
        /* 后端重启中，下一轮再试 */
      }
    }
    refreshRuntimeRef.current = pollRuntime
    const start = () => {
      if (timer) return
      pollRuntime()
      timer = setInterval(pollRuntime, 15000)
    }
    const stop = () => {
      clearInterval(timer)
      timer = null
    }
    const onVis = () => (document.hidden ? stop() : start())
    start()
    document.addEventListener('visibilitychange', onVis)
    return () => {
      alive = false
      stop()
      refreshRuntimeRef.current = null
      document.removeEventListener('visibilitychange', onVis)
    }
  }, [])


  // ── 拉一次「格式 → chunk_size」实测表（数字只在后端维护）────────
  useEffect(() => {
    fetch('/api/chunk-sizes')
      .then((r) => r.json())
      .then((d) => setPresets(d.by_format || []))
      .catch(() => setPresets([]))
  }, [])

  // 新消息 / 思考中 → 贴到底部
  useLayoutEffect(() => {
    const el = scrollerRef.current
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }, [messages, loading])

  const upload = useCallback(
    async (file) => {
      setUploading(true)
      setError('')
      setNotice('')
      const fd = new FormData()
      fd.append('file', file)
      // 后端没返回实测表（旧版本）时不发 auto，避免 422
      const useAuto = params.autoChunk && presets.length > 0
      fd.append('chunk_size', useAuto ? 'auto' : String(params.chunkSize))
      try {
        const res = await fetch('/api/upload', { method: 'POST', body: fd })
        if (!res.ok) {
          // 后端会用 detail 说清原因（例如纯图片 PDF 且 OCR 也救不回来），不要只抛状态码
          let msg = `HTTP ${res.status}`
          try {
            const bad = await res.json()
            if (bad?.detail) msg = bad.detail
          } catch {}
          throw new Error(msg)
        }
        const data = await res.json()
        setFilename(data.filename)
        setChunks(data.chunks)
        setPages(data.pages ?? null)
        setMessages([])
        setOnline(true)
        setDocFormat(data.format ?? null)
        setAppliedSize(data.chunk_size ?? null)
        setOcr(data.ocr ?? null)
        if (Array.isArray(data.suggestions?.items) && data.suggestions.items.length) {
          setSuggestions(data.suggestions.items.slice(0, 4))
          setSuggestionSource(data.suggestions.source || 'generic')
        }
        const sizeMsg =
          data.chunk_mode === 'auto'
            ? `识别为 ${data.format}，按实测自动取 ${data.chunk_size} 字/块`
            : `手动指定 ${data.chunk_size} 字/块`
        const o = data.ocr
        const ocrMsg =
          o && (o.pages_scanned || o.pages_image_ocr)
            ? ` · OCR 补字 ${(o.chars_added ?? 0).toLocaleString()} 字（整页 ${o.pages_scanned}/${o.pages_total} 页` +
              `${o.pages_image_ocr ? ` + 图内 ${o.pages_image_ocr} 页` : ''}，${(o.ms / 1000).toFixed(1)}s，${o.dpi} DPI）`
            : ''
        setNotice(
          data.pages
            ? `PDF 共 ${data.pages} 页 · ${sizeMsg} · 连续切块 ${data.chunks} 段已向量化（片段可溯源到页码范围）${ocrMsg}`
            : `${sizeMsg} · 切块 ${data.chunks} 段已向量化`,
        )
      } catch (err) {
        setError(`上传失败：${err.message}`)
      } finally {
        setUploading(false)
      }
    },
    [params.autoChunk, params.chunkSize, presets.length],
  )

  const ask = useCallback(
    async (text) => {
      const q = (text ?? question).trim()
      if (!q || loading) return
      setQuestion('')
      setError('')
      setNotice('')
      // 最近 4 条对话给后端做查询改写
      const history = messages.map((m) => ({ role: m.role, content: m.content })).slice(-4)
      const startedAt = Date.now()
      setMessages((prev) => [...prev, { role: 'user', content: q, ts: startedAt }])
      setLoading(true)
      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, recall_k: params.recallK, top_k: params.topK, history }),
        })
        if (!res.ok) {
          const detail = await res.text()
          throw new Error(detail || `HTTP ${res.status}`)
        }
        const data = await res.json()
        setMessages((prev) => [
          ...prev,
          {
            role: 'assistant',
            content: data.answer,
            sources: data.sources || [],
            rewritten: data.rewritten_query,
            question: q,
            ts: Date.now(),
            elapsedMs: Date.now() - startedAt,
            timings: data.timings || null,
            queueWaitMs: data.queue_wait_ms ?? null,
            cached: Boolean(data.cached),
            cacheTier: data.cache || null,
          },
        ])
      } catch (err) {
        setError(`提问失败：${err.message}`)
      } finally {
        setLoading(false)
        if (refreshRuntimeRef.current) refreshRuntimeRef.current()
      }
    },
    [loading, messages, params.recallK, params.topK, question],
  )

  const hasDoc = Boolean(filename)
  const empty = messages.length === 0 && !loading
  // 输入框示例取第一条建议问题，去掉书名号/问号后当提示语
  const exampleHint = (suggestions[0] || SUGGESTIONS[0]).replace(/[「」？?]/g, '')

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <Button
            variant="ghost"
            size="icon"
            className="sidebar-toggle"
            aria-label="显示/隐藏侧栏"
            onClick={() => setSidebarOpen((v) => !v)}
          >
            {Icons.panel({ size: 16 })}
          </Button>
          <span className="brand-mark">{Icons.library({ size: 19 })}</span>
          <div style={{ minWidth: 0 }}>
            <h1>企业文档问答 Agent</h1>
            <p className="subtitle">
              两阶段检索 · 向量召回 <code>{params.recallK}</code> → cross-encoder 精排 <code>{params.topK}</code>
            </p>
          </div>
        </div>

        <div className="topbar-actions">
          {hasDoc ? (
            <Badge variant="success" icon="check">已加载 · {chunks} 块</Badge>
          ) : (
            <Badge variant="muted">未加载文档</Badge>
          )}
          <span className="status-pill" title={online ? '后端在线' : '后端离线（未启动 8000 端口）'}>
            <span className={`dot ${online === null ? '' : online ? 'online' : 'offline'}`} />
            {online === null ? '检测中' : online ? '后端在线' : '后端离线'}
          </span>
          <Button
            variant="outline"
            size="icon"
            aria-label={theme === 'dark' ? '切换到浅色主题' : '切换到深色主题'}
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          >
            {theme === 'dark' ? Icons.sun({ size: 16 }) : Icons.moon({ size: 16 })}
          </Button>
        </div>
      </header>

      {sidebarOpen && (
        <button className="scrim" aria-label="关闭侧栏" onClick={() => setSidebarOpen(false)} />
      )}

      <div className="shell">
        <Sidebar
          filename={filename}
          chunks={chunks}
          pages={pages}
          docFormat={docFormat}
          appliedSize={appliedSize}
          presets={presets}
          ocr={ocr}
          runtime={runtime}
          ocrStatus={ocrStatus}
          uploading={uploading}
          loading={loading}
          params={params}
          onParams={setParams}
          onUpload={upload}
          onClear={() => {
            setMessages([])
            setNotice('已清空会话记录，文档仍在向量库中，可直接继续提问')
            setSidebarOpen(false)
          }}
          open={sidebarOpen}
        />

        <section className="thread">
          <div className="messages" ref={scrollerRef}>
            {empty && (
              <div className="empty">
                <span className="empty-icon">{Icons.search({ size: 26 })}</span>
                <h2>上传制度文档，开始提问</h2>
                <p>
                  {hasDoc
                    ? `已索引《${filename}》的 ${chunks} 个片段，输入问题即可检索作答。`
                    : '先在左侧上传 .txt / .md / .pdf / .docx，系统会自动切块并向量化。'}
                </p>
                <div className="suggestions">
                  {suggestions.map((s) => (
                    <button key={s} className="chip" disabled={!hasDoc} onClick={() => ask(s)} title={hasDoc ? '直接提问' : '请先上传文档'}>
                      {s}
                    </button>
                  ))}
                </div>
                <p className="hint">{SUGGESTION_HINTS[suggestionSource] || SUGGESTION_HINTS.fallback}</p>
              </div>
            )}

            {messages.map((m, i) => (
              <Message key={m.ts + '-' + i} message={m} onRetry={m.role === 'assistant' ? ask : undefined} />
            ))}

            {loading && (
              <div className="msg assistant" aria-live="polite">
                <div className="avatar" aria-hidden="true">{Icons.bot({ size: 16 })}</div>
                <div className="msg-main">
                  <div className="msg-meta">
                    <span className="role">问答 Agent</span>
                    <span aria-hidden="true">·</span>
                    <span>检索中</span>
                  </div>
                  <div className="msg-bubble typing">
                    <span className="typing-dots" aria-hidden="true"><i /><i /><i /></span>
                    正在召回 {params.recallK} 段候选并精排取 top {params.topK}…
                  </div>
                </div>
              </div>
            )}
          </div>

          {error && (
            <div className="notice error" role="alert">
              {Icons.alert({ size: 16 })}
              <span style={{ flex: 1 }}>{error}</span>
              <Button variant="ghost" size="sm" className="btn-micro" onClick={() => setError('')} aria-label="关闭提示">
                {Icons.close({ size: 12 })}
              </Button>
            </div>
          )}
          {!error && notice && (
            <div className="notice info">
              {Icons.check({ size: 16 })}
              <span style={{ flex: 1 }}>{notice}</span>
              <Button variant="ghost" size="sm" className="btn-micro" onClick={() => setNotice('')} aria-label="关闭提示">
                {Icons.close({ size: 12 })}
              </Button>
            </div>
          )}

          <Composer
            value={question}
            onChange={setQuestion}
            onSubmit={() => ask()}
            disabled={!hasDoc}
            loading={loading}
            placeholder={
              hasDoc ? `就文档内容提问，例如“${exampleHint}”…` : '上传文档后即可提问'
            }
          />
        </section>
      </div>
    </div>
  )
}