import { useState } from 'react'
import { Icons } from './Icons.jsx'
import Button from './Button.jsx'

// bge-reranker 相关性：老版 sentence-transformers 的 CrossEncoder 默认过 sigmoid，输出落在 0~1；
// 新版默认返回原始 logit（可为负 / 大于 1），这里统一成 0~1。
// 条长按绝对相关度画，不按「本次最高分」归一 —— 否则文档完全不匹配时也会显示满格。
function toRelevance(score) {
  const n = Number(score)
  if (!Number.isFinite(n)) return 0
  return n >= 0 && n <= 1 ? n : 1 / (1 + Math.exp(-n))
}

function formatTime(ts) {
  return new Date(ts).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })
}

function oneLine(text, max = 46) {
  const flat = String(text || '').replace(/\s+/g, ' ').trim()
  return flat.length > max ? `${flat.slice(0, max)}…` : flat
}

function Source({ item, index, defaultOpen }) {
  const relevance = toRelevance(item.score)
  const pct = Math.round(relevance * 100)
  return (
    <details className="source" open={defaultOpen}>
      <summary>
        <span className="source-index">{index + 1}</span>
        <span className="source-preview">
          {item.page != null && (
            <em className="source-page">
              第 {item.page}{item.page_end ? `-${item.page_end}` : ""} 页
            </em>
          )}
          {oneLine(item.content)}
        </span>
        <span
          className="source-score"
          title={`精排相关性 ${Number(item.score).toFixed(4)} · 条长 ${pct}%${item.page != null ? ` · 原文第 ${item.page}${item.page_end ? `-${item.page_end}` : ''}/${item.total_pages ?? '?'} 页` : ''}`}
        >
          <span className={`scorebar${relevance >= 0.8 ? ' high' : ''}`} aria-hidden="true">
            <i style={{ width: `${pct}%` }} />
          </span>
          <span className="scorenum">{relevance.toFixed(2)}</span>
        </span>
        <span className="source-chevron">{Icons.chevron({ size: 14 })}</span>
      </summary>
      <p className="source-body">{item.content}</p>
    </details>
  )
}

export default function Message({ message, onRetry }) {
  const [copied, setCopied] = useState(false)
  const isUser = message.role === 'user'
  const sources = message.sources || []

  async function copyAnswer() {
    try {
      await navigator.clipboard.writeText(message.content)
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    } catch {
      setCopied(false)
    }
  }

  return (
    <div className={`msg ${isUser ? 'user' : 'assistant'}`}>
      <div className="avatar" aria-hidden="true">
        {isUser ? Icons.user({ size: 15 }) : Icons.bot({ size: 16 })}
      </div>

      <div className="msg-main">
        <div className="msg-meta">
          <span className="role">{isUser ? '你' : '问答 Agent'}</span>
          <span aria-hidden="true">·</span>
          <time>{formatTime(message.ts)}</time>
          {message.elapsedMs != null && <span className="elapsed">{(message.elapsedMs / 1000).toFixed(1)}s</span>}
          {!isUser && message.queueWaitMs > 0 && (
            <span className="elapsed warn" title={`并发闸排队 ${message.queueWaitMs.toFixed(0)} ms（上限 3 路，超出即排队）`}>
              排队 {(message.queueWaitMs / 1000).toFixed(1)}s
            </span>
          )}
          {!isUser && message.cached && (
            <span
              className="elapsed ok"
              title={`答案缓存命中：${message.cacheTier === 'L2' ? 'Redis L2（跨进程 / 重启后仍然有效）' : '进程内 L1'}。同一问题首次真跑用了 ${message.timings?.orig_total_ms ?? '?'} ms（召回+精排+生成），这次只付一次缓存读取`}
            >
              {message.cacheTier === 'L2' ? 'Redis 缓存' : '缓存'} {(message.timings?.total_ms ?? 0).toFixed(1)}ms
            </span>
          )}
          {!isUser && message.timings && !message.cached && (
            <span
              className="elapsed"
              title={`服务端实测分段：改写 ${message.timings.rewrite_ms} ms · 召回 ${message.timings.recall_ms} ms · 精排 ${message.timings.rerank_ms} ms · 生成 ${message.timings.generate_ms} ms`}
            >
              精排 {((message.timings.rerank_ms || 0) / 1000).toFixed(1)}s
            </span>
          )}
          {!isUser && (
            <span className="msg-actions">
              <Button variant="ghost" size="sm" className="btn-micro" onClick={copyAnswer} title="复制回答">
                {copied ? Icons.check({ size: 12 }) : Icons.copy({ size: 12 })}
                {copied ? '已复制' : '复制'}
              </Button>
              {onRetry && (
                <Button variant="ghost" size="sm" className="btn-micro" onClick={() => onRetry(message.question)} title="重新提问">
                  {Icons.refresh({ size: 12 })}
                  重试
                </Button>
              )}
            </span>
          )}
        </div>

        {!isUser && message.rewritten && message.rewritten !== message.question && (
          <div className="rewritten" title="多轮追问已被改写成独立问题再检索">
            {Icons.search({ size: 12 })}
            <span>{message.rewritten}</span>
          </div>
        )}

        <div className="msg-bubble">{message.content}</div>

        {sources.length > 0 && (
          <div className="sources">
            <div className="sources-title">
              {Icons.layers({ size: 12 })}引用片段 · {sources.length} · 按精排得分排序
              {sources.some((x) => x.page != null) && <span className="sources-trace">可定位到页</span>}
            </div>
            {sources.map((s, i) => (
              <Source key={i} item={s} index={i} defaultOpen={i === 0} />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}