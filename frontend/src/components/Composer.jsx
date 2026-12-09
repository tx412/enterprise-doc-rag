import { useEffect, useRef } from 'react'
import { Icons } from './Icons.jsx'
import Button from './Button.jsx'

// 自动增高输入区：Enter 发送 / Shift+Enter 换行
export default function Composer({ value, onChange, onSubmit, disabled, loading, placeholder }) {
  const ref = useRef(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`
  }, [value])

  return (
    <div className="composer">
      <div className="composer-box">
        <textarea
          ref={ref}
          rows={1}
          value={value}
          placeholder={placeholder}
          disabled={disabled || loading}
          aria-label="提问输入框"
          aria-keyshortcuts="Enter"
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              if (!disabled && !loading && value.trim()) onSubmit()
            }
          }}
        />
        <Button variant="accent" size="md" onClick={onSubmit} disabled={disabled || loading || !value.trim()} title="发送 (Enter)">
          {loading ? Icons.refresh({ size: 15, className: 'spin' }) : Icons.send({ size: 15 })}
          发送
        </Button>
      </div>
      <div className="composer-hint">
        <span>
          <span className="kbd">Enter</span> 发送 · <span className="kbd">Shift</span>+<span className="kbd">Enter</span> 换行
        </span>
        {disabled ? <span>先在左侧上传文档</span> : <span>追问会自动改写为独立问题再检索</span>}
      </div>
    </div>
  )
}