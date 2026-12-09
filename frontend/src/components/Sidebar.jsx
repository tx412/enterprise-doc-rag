import { useRef, useState } from 'react'
import { Icons } from './Icons.jsx'
import Button from './Button.jsx'

const EXT_MAP = { txt: 'TXT', md: 'MD', pdf: 'PDF', docx: 'DOC', json: 'JSON' }
const FMT_LABEL = { txt: 'TXT 长文', md: 'MD 结构', pdf: 'PDF 跨页', docx: 'DOCX 段落', json: 'JSON 记录' }

// 零基础课程：静态单文件页，数字与交付包一致，可离线打开
const LESSONS = [
  { href: '/rag-handout.html', name: '讲义 / 第 0 课', note: '零基础全景 + 六个为什么' },
  { href: '/lesson-02.html', name: '第 2 课', note: '向量与余弦；精排代价 155 倍' },
  { href: '/lesson-03.html', name: '第 3 课', note: '一次问答的完整解剖 + 延迟账' },
  { href: '/lesson-04.html', name: '第 4 课', note: '评测台：数字怎么来的 + p 值反解' },
  { href: '/lesson-05.html', name: '第 5 课', note: '扫描件 OCR + 机器审计自查' },
  { href: '/lesson-06.html', name: '第 6 课', note: '性能与缓存 19.7 倍 + 复现边界' },
  { href: '/lesson-07.html', name: '第 7 课', note: '拍照件行序重建 + 闸0 与分母 0/8' },
  { href: '/lesson-08.html', name: '第 8 课', note: '纵向扫描件收益实测 + 尺子 bug' },
  { href: '/lesson-09.html', name: '第 9 课', note: '并发与缓存：串行铁证 4.01 + 循环滞后 876 倍' },
]

// 悬浮提示：把实测细节摊开，数字全部来自后端 /api/chunk-sizes
function evidenceOf(preset) {
  const m = preset.measured
  if (!m) return preset.note
  const extra = m['page_bounded_mrr@3'] ? ` · 对照逐页切块 MRR@3 ${m['page_bounded_mrr@3']}` : ''
  return `${preset.note}｜${m.n} 题实测 MRR@3 ${m['mrr@3']}（200 档 ${m['mrr@3_at_200']}）· top3 上下文 ${m.ctx_chars} 字${extra}`
}

/* OCR 只在「文字层薄 + 页上有大位图」时才跑，这里只报后端返回的真实统计 */
function ocrLine(ocr) {
  if (!ocr || ocr.skipped) return ''
  const scanned = ocr.pages_scanned || 0
  const inImg = ocr.pages_image_ocr || 0
  if (!scanned && !inImg) return ''
  const parts = [`整页 ${scanned}/${ocr.pages_total || 0}`]
  if (inImg) parts.push(`图内 ${inImg}`)
  return ` · OCR ${parts.join(' + ')} 页`
}

// 运行状态：数字全部来自后端 /api/limits、/api/loop_lag、/api/health，前端不做任何估算
function fmtMs(v) {
  if (v === null || v === undefined || !isFinite(v)) return '--'
  return v >= 1000 ? (v / 1000).toFixed(2) + ' s' : Math.round(v) + ' ms'
}

function RuntimePanel({ runtime, ocrStatus }) {
  const redis = (ocrStatus && ocrStatus.redis) || {}
  const tiers = (ocrStatus && ocrStatus.cache_tiers) || []
  const lag = (runtime && runtime.lag) || {}
  const cells = runtime ? [
    { k: '调用方式', v: runtime.async_enabled ? '全异步' : '同步（会串行）' },
    { k: '在跑 / 上限', v: runtime.inflight + ' / ' + runtime.max_chats },
    { k: 'CPU 并发位', v: String(runtime.cpu_workers) },
    { k: 'torch 线程', v: String(runtime.torch_threads) },
    { k: '循环滞后 p95', v: fmtMs(lag.p95_ms) },
    { k: '循环滞后 max', v: fmtMs(lag.max_ms) },
  ] : []
  return (
    <section className="card panel">
      <h3 className="panel-title">{Icons.target({ size: 13 })}运行状态（实测）</h3>
      {!runtime ? (
        <p className="hint">读不到 /api/limits —— 后端未启动时这里留空，不编数字。</p>
      ) : (
        <div className="rt-grid">
          {cells.map((c) => (
            <div key={c.k} className="rt-cell">
              <b>{c.v}</b>
              <span>{c.k}</span>
            </div>
          ))}
        </div>
      )}
      {runtime && (
        <div className="rt-rows">
          <div className="rt-row">
            <span>累计受理 / 排过队</span>
            <em>{runtime.total} / {runtime.waited} 次（最久 {fmtMs(runtime.wait_ms_max)}）</em>
          </div>
          <div className="rt-row">
            <span>并发历史峰值 / 拒绝</span>
            <em>{runtime.inflight_max} 路 / {runtime.reject} 次</em>
          </div>
        </div>
      )}
      {tiers.length > 0 && (
        <div className="rt-cache">
          <span className={`rt-pill ${redis.state === 'up' ? 'on' : ''}`}>
            Redis {redis.state === 'up' ? '已连' : (redis.state || '未启用')}
          </span>
          {redis.state === 'up' && <span className="rt-sub">键 {redis.db_keys ?? '--'} &#183; {redis.version || ''}</span>}
          <span className="rt-sub">分层 {tiers.join(' / ')}{redis.maxmemory_policy ? ' &#183; ' + redis.maxmemory_policy : ''}</span>
        </div>
      )}
      <p className="hint">滞后 p95 是「事件循环被同步调用占住多久」的直接读数：改前实测 9812 ms，改后 13 ms。</p>
    </section>
  )
}

// 阶段值全部来自真实配置 / 真实返回，不做假数字
function stagesOf({ chunks, chunkSize, recallK, topK }) {
  return [
    { icon: 'file', label: chunks ? '文档已解析' : '等待上传', value: chunks ? '1 篇' : '—' },
    { icon: 'scissors', label: '切块', value: chunkSize },
    { icon: 'search', label: '向量召回', value: recallK },
    { icon: 'trophy', label: 'cross-encoder 精排', value: topK },
    { icon: 'sparkles', label: 'DeepSeek 生成', value: chunks ? '就绪' : '—' },
  ]
}

export default function Sidebar({
  filename,
  chunks,
  uploading,
  loading,
  params,
  onParams,
  onUpload,
  pages,
  docFormat,
  appliedSize,
  ocr,
  runtime,
  ocrStatus,
  presets,
  onClear,
  open,
}) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  function pick(file) {
    if (!file) return
    onUpload(file)
  }

  const ext = EXT_MAP[(filename || '').split('.').pop()] || 'DOC'

  return (
    <aside className={`sidebar${open ? ' open' : ''}`} aria-label="文档与检索配置">
      <section className="card panel">
        <h3 className="panel-title">{Icons.file({ size: 13 })}知识库文档</h3>

        <div
          className={`dropzone${dragging ? ' dragging' : ''}`}
          role="button"
          tabIndex={0}
          aria-label="上传文档，支持点击或拖拽"
          onClick={() => !uploading && inputRef.current?.click()}
          onKeyDown={(e) => {
            if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
              e.preventDefault()
              inputRef.current?.click()
            }
          }}
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragging(false)
            pick(e.dataTransfer.files?.[0])
          }}
        >
          {uploading ? Icons.refresh({ size: 26, className: 'spin' }) : Icons.upload({ size: 26 })}
          <strong>{uploading ? '解析并向量化中…' : filename ? '换一份文档' : '点击或拖拽文档到此处'}</strong>
          <small>txt / md / docx / pdf（图片型 PDF 走 OCR）· 连续切块并回算页码范围</small>
        </div>

        <input
          ref={inputRef}
          type="file"
          accept=".txt,.md,.pdf,.docx,.json"
          hidden
          onChange={(e) => {
            pick(e.target.files?.[0])
            e.target.value = ''
          }}
        />

        {filename && (
          <div className="filemeta">
            <span className="file-icon">{ext}</span>
            <span style={{ minWidth: 0 }}>
              <span className="filename" title={filename}>{filename}</span>
              <span className="filesub">
                {chunks} 个文本块 · 重叠 30
                {appliedSize ? ` · ${appliedSize} 字/块` : ''}
                {pages ? ` · ${pages} 页` : ''}
                {ocrLine(ocr)}
              </span>
            </span>
            <Button variant="ghost" size="sm" className="btn-micro" onClick={onClear} title="清空当前会话">
              {Icons.trash({ size: 12 })}
            </Button>
          </div>
        )}
      </section>

      <section className="card panel">
        <h3 className="panel-title">{Icons.sliders({ size: 13 })}检索参数</h3>

        <div className="field">
          <div className="field-head">
            <label htmlFor="chunkSize">
              切块大小
              <output htmlFor="chunkSize">{params.autoChunk ? '自动' : params.chunkSize}</output>
            </label>
            <label className="check-row" title="按文档格式取实测最优切块大小">
              <input
                type="checkbox"
                checked={params.autoChunk && Boolean(presets.length)}
                disabled={!presets.length}
                onChange={(e) => onParams({ ...params, autoChunk: e.target.checked })}
              />
              <span>按格式自动</span>
            </label>
          </div>

          {params.autoChunk && presets.length ? (
            <ul className="size-list">
              {presets.map((preset) => (
                <li key={preset.format} className={preset.format === docFormat ? 'on' : ''}>
                  <span className="size-fmt">{FMT_LABEL[preset.format] || preset.format}</span>
                  <span className="size-val">{preset.chunk_size}</span>
                  <span className="size-note" title={evidenceOf(preset)}>{preset.note}</span>
                </li>
              ))}

            </ul>
          ) : (
            <input
              id="chunkSize"
              type="range"
              min="120"
              max="500"
              step="20"
              value={params.chunkSize}
              disabled={uploading}
              onChange={(e) => onParams({ ...params, chunkSize: Number(e.target.value) })}
            />
          )}

          {docFormat && appliedSize && (
            <p className="size-applied">
              当前 {FMT_LABEL[docFormat] || docFormat} 实际生效 <b>{appliedSize}</b> 字/块
            </p>
          )}
        </div>

        <div className="field">
          <label htmlFor="recallK">
            向量召回 top-k
            <output htmlFor="recallK">{params.recallK}</output>
          </label>
          <input
            id="recallK"
            type="range"
            min="5"
            max="40"
            step="5"
            value={params.recallK}
            onChange={(e) => onParams({ ...params, recallK: Number(e.target.value) })}
          />
        </div>

        <div className="field">
          <label htmlFor="topK">
            精排保留 top-k
            <output htmlFor="topK">{params.topK}</output>
          </label>
          <input
            id="topK"
            type="range"
            min="1"
            max="8"
            step="1"
            value={params.topK}
            onChange={(e) => onParams({ ...params, topK: Number(e.target.value) })}
          />
        </div>

        <p className="hint">切块大小下次上传生效；召回 / 精排即时生效。自动档取自后端实测表。</p>
      </section>

      <section className="card panel">
        <h3 className="panel-title">{Icons.layers({ size: 13 })}管线与指标</h3>
        <div className="pipeline">
          {stagesOf({ chunks, chunkSize: appliedSize ?? params.chunkSize, ...params }).map((s, i) => (
            <div key={s.label} className={`stage${loading && i >= 2 && i <= 4 ? ' active' : ''}`}>
              <span className="stage-node">{Icons[s.icon]({ size: 14 })}</span>
              <span className="stage-label">{s.label}</span>
              <span className="stage-value">{s.value}</span>
            </div>
          ))}
        </div>

        <div className="baseline">
          <div className="baseline-row">
            <span className="baseline-label">纯向量 top5</span>
            <span className="scorebar"><i style={{ width: '65.8%' }} /></span>
            <span className="baseline-value">MRR 0.658</span>
          </div>
          <div className="baseline-row">
            <span className="baseline-label">召回20 + 精排</span>
            <span className="scorebar high"><i style={{ width: '97.4%' }} /></span>
            <span className="baseline-value good">MRR 0.974</span>
          </div>
        </div>
        <p className="hint">26 题 Golden 集：recall 80.8% → 100%，MRR +48%。</p>
      </section>

      <RuntimePanel runtime={runtime} ocrStatus={ocrStatus} />

      <section className="card panel">
        <h3 className="panel-title">{Icons.library({ size: 13 })}课程讲义</h3>
        <ul className="lesson-list">
          {LESSONS.map((l) => (
            <li key={l.href}>
              <a href={l.href} target="_blank" rel="noreferrer">
                <span className="lesson-name">{l.name}</span>
                <span className="lesson-note">{l.note}</span>
              </a>
            </li>
          ))}
        </ul>
        <p className="hint">新标签页打开，不丢当前会话；也可直接发给面试官看。</p>
      </section></aside>
  )
}