// MimirQ 图标集：统一 24px 网格 / currentColor / 1.7 stroke，替代 emoji 图标
function Svg({ size = 16, className = '', children, ...props }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
      focusable="false"
      {...props}
    >
      {children}
    </svg>
  )
}

export const Icons = {
  library: (p) => (
    <Svg {...p}>
      <path d="M4 5v14M8 5v14" />
      <path d="M11 5h2a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-2z" />
      <path d="M15 7h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1h-3" />
    </Svg>
  ),
  upload: (p) => (
    <Svg {...p}>
      <path d="M12 15V4" />
      <path d="m8 8 4-4 4 4" />
      <path d="M4 15v2a3 3 0 0 0 3 3h10a3 3 0 0 0 3-3v-2" />
    </Svg>
  ),
  send: (p) => (
    <Svg {...p}>
      <path d="M5 12h12" />
      <path d="m12 6 6 6-6 6" />
    </Svg>
  ),
  search: (p) => (
    <Svg {...p}>
      <circle cx="11" cy="11" r="6.5" />
      <path d="m16 16 4 4" />
    </Svg>
  ),
  sun: (p) => (
    <Svg {...p}>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5 19 19M19 5l-1.5 1.5M6.5 17.5 5 19" />
    </Svg>
  ),
  moon: (p) => (
    <Svg {...p}>
      <path d="M20 14.5A8.5 8.5 0 0 1 9.5 4 7.5 7.5 0 0 0 12 19a7.5 7.5 0 0 0 8-4.5z" />
    </Svg>
  ),
  chevron: (p) => (
    <Svg {...p}>
      <path d="m9 6 6 6-6 6" />
    </Svg>
  ),
  copy: (p) => (
    <Svg {...p}>
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M15 5H6a2 2 0 0 0-2 2v9" />
    </Svg>
  ),
  check: (p) => (
    <Svg {...p}>
      <path d="m5 13 4 4 10-10" />
    </Svg>
  ),
  alert: (p) => (
    <Svg {...p}>
      <path d="M12 4.5 2.8 20h18.4z" />
      <path d="M12 10v4M12 17.2h.01" />
    </Svg>
  ),
  sparkles: (p) => (
    <Svg {...p}>
      <path d="M12 3.5 13.6 8 18 9.6 13.6 11.2 12 15.7 10.4 11.2 6 9.6l3.6-1.6z" />
      <path d="M18.5 15.5 19 17l1.5.5L19 18l-.5 1.5-.5-1.5L16.5 17l1.5-.5z" />
      <path d="M5.5 3 6 4.5 7.5 5 6 5.5 5.5 7 5 5.5 3.5 5 5 4.5z" />
    </Svg>
  ),
  file: (p) => (
    <Svg {...p}>
      <path d="M13 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" />
      <path d="M13 3v5h5" />
      <path d="M9 13h6M9 17h4" />
    </Svg>
  ),
  scissors: (p) => (
    <Svg {...p}>
      <circle cx="6" cy="6" r="2.6" />
      <circle cx="6" cy="18" r="2.6" />
      <path d="M20 4 8.5 15.5M8.5 8.5 20 20" />
    </Svg>
  ),
  layers: (p) => (
    <Svg {...p}>
      <path d="m12 3 8.5 4.5L12 12 3.5 7.5z" />
      <path d="m4 12 8 4.2 8-4.2" />
      <path d="m4 16.5 8 4.2 8-4.2" />
    </Svg>
  ),
  target: (p) => (
    <Svg {...p}>
      <circle cx="12" cy="12" r="8" />
      <circle cx="12" cy="12" r="3.4" />
      <path d="M12 2v2M12 20v2M2 12h2M20 12h2" />
    </Svg>
  ),
  trophy: (p) => (
    <Svg {...p}>
      <path d="M7 4h10v4a5 5 0 0 1-10 0z" />
      <path d="M7 5H4.5v2A3.5 3.5 0 0 0 8 10.5M17 5h2.5v2a3.5 3.5 0 0 1-3.5 3.5" />
      <path d="M12 13v3M9 20h6M10 16h4l.6 4h-5.2z" />
    </Svg>
  ),
  bot: (p) => (
    <Svg {...p}>
      <rect x="4" y="8" width="16" height="11" rx="3" />
      <path d="M12 5V3M9 13h.01M15 13h.01M9.5 16h5" />
      <path d="M2.5 12v3M21.5 12v3" />
    </Svg>
  ),
  user: (p) => (
    <Svg {...p}>
      <circle cx="12" cy="8.5" r="3.5" />
      <path d="M5 20a7 7 0 0 1 14 0" />
    </Svg>
  ),
  refresh: (p) => (
    <Svg {...p}>
      <path d="M20 11a8 8 0 0 0-13.7-5.3L4 8" />
      <path d="M4 4v4h4" />
      <path d="M4 13a8 8 0 0 0 13.7 5.3L20 16" />
      <path d="M20 20v-4h-4" />
    </Svg>
  ),
  sliders: (p) => (
    <Svg {...p}>
      <path d="M5 20v-6M5 10V4M12 20v-9M12 7V4M19 20v-4M19 12V4" />
      <path d="M3 12h4M10 8h4M17 15h4" />
    </Svg>
  ),
  close: (p) => (
    <Svg {...p}>
      <path d="M6 6 18 18M18 6 6 18" />
    </Svg>
  ),
  trash: (p) => (
    <Svg {...p}>
      <path d="M4 7h16M9 7V5h6v2M6 7l1 13h10l1-13" />
    </Svg>
  ),
  panel: (p) => (
    <Svg {...p}>
      <rect x="3" y="4" width="18" height="16" rx="2.5" />
      <path d="M9.5 4v16" />
    </Svg>
  ),
}

export default function Icon({ name, size = 16, className = '' }) {
  const Cmp = Icons[name] || Icons.file
  return Cmp({ size, className })
}