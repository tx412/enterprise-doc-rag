// MimirQ 式「变体组件」：一个 Button，靠 variant 切语义色、size 切尺寸
const VARIANTS = {
  primary: 'btn btn-primary',
  accent: 'btn btn-accent',
  outline: 'btn btn-outline',
  ghost: 'btn btn-ghost',
  success: 'btn btn-success',
  destructive: 'btn btn-destructive',
}

const SIZES = {
  sm: 'btn-sm',
  md: 'btn-md',
  lg: 'btn-lg',
  icon: 'btn-icon',
}

export default function Button({ variant = 'primary', size = 'md', className = '', children, ...props }) {
  const cls = [VARIANTS[variant] || VARIANTS.primary, SIZES[size] || '', className].filter(Boolean).join(' ')
  return (
    <button className={cls} {...props}>
      {children}
    </button>
  )
}