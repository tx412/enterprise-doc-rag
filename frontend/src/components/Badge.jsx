// 语义徽章：success(绿) / muted(灰) / warning(琥珀) / info(青) / destructive(红)
import { Icons } from './Icons.jsx'

const VARIANTS = {
  success: 'badge badge-success',
  muted: 'badge badge-muted',
  warning: 'badge badge-warning',
  info: 'badge badge-info',
  destructive: 'badge badge-destructive',
}

export default function Badge({ variant = 'muted', icon, children }) {
  const Icon = icon ? Icons[icon] : null
  return (
    <span className={VARIANTS[variant] || VARIANTS.muted}>
      {Icon ? Icon({ size: 12 }) : null}
      {children}
    </span>
  )
}