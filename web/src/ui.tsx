import {
  createContext,
  Fragment,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
} from 'react'
import { createPortal } from 'react-dom'
import {
  AlertCircle,
  AlertTriangle,
  BrainCircuit,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Crop,
  Database,
  Eye,
  GitBranch,
  ImagePlus,
  Inbox,
  LoaderCircle,
  MoreHorizontal,
  Play,
  RotateCcw,
  ScanLine,
  Search,
  ShieldAlert,
  Trash2,
  Webhook,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import {
  remove,
  type Data,
  type Detection,
  type Entity,
  type PipelineRunResult,
  type Resources,
  type StepType,
  type Worker,
} from './api'

export type ToastAction = { label: string; onClick: () => void }
export type Toast = {
  message: string
  tone?: 'info' | 'success' | 'error'
  action?: ToastAction
  durationMs?: number
}
export type ToastItem = Toast & { id: string }
export type ThemePref = 'system' | 'light' | 'dark'

export type ConfirmOptions = {
  title: string
  message: string
  impacts?: string[]
  confirmText?: string
  cancelText?: string
  tone?: 'danger' | 'warning' | 'primary'
}

export type UnsavedGuard = () => boolean | string

// Global overlay stack so Escape closes only the top-most overlay and '/' shortcut stays quiet
const overlayStack: string[] = []
let overlaySeq = 0

export function hasOpenOverlay(): boolean {
  return overlayStack.length > 0
}

function pushOverlay(id: string): number {
  const idx = overlayStack.indexOf(id)
  if (idx >= 0) return idx
  overlayStack.push(id)
  return overlayStack.length - 1
}

function removeOverlay(id: string) {
  const idx = overlayStack.indexOf(id)
  if (idx >= 0) overlayStack.splice(idx, 1)
}

function isTopOverlay(id: string): boolean {
  return overlayStack.length > 0 && overlayStack[overlayStack.length - 1] === id
}

export async function copyText(text: string): Promise<boolean> {
  if (!text) return false
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch {
    // Fallback below for non-HTTPS LAN environments
  }
  try {
    const ta = document.createElement('textarea')
    ta.value = text
    ta.style.position = 'fixed'
    ta.style.left = '-9999px'
    ta.style.top = '-9999px'
    ta.style.opacity = '0'
    document.body.appendChild(ta)
    ta.focus()
    ta.select()
    const ok = document.execCommand('copy')
    document.body.removeChild(ta)
    return ok
  } catch {
    return false
  }
}

export const Console = createContext<{
  data: Data
  refresh: () => void
  notice: (message: string, tone?: Toast['tone'], opts?: { action?: ToastAction; durationMs?: number }) => void
  live: 'connected' | 'connecting' | 'reconnecting'
  navigate: (hash: string) => void
  theme: ThemePref
  setTheme: (pref: ThemePref) => void
  openSpotlight: () => void
  confirm: (opts: ConfirmOptions) => Promise<boolean>
  registerUnsavedGuard: (guard: UnsavedGuard) => () => void
}>(null!)

export const useConsole = () => useContext(Console)

export function isWorkerOnline(n: Worker) {
  const now = Date.now() / 1000
  return now - n.seen <= 30 && (n.disabled_until ?? 0) <= now
}

export function formatRelevance(rrfScore?: number): { pct: string; raw: string } | null {
  if (rrfScore === undefined) return null
  const normalized = Math.min(99, Math.max(12, Math.round((rrfScore / 0.0328) * 100)))
  return { pct: `${normalized}%`, raw: rrfScore.toFixed(4) }
}

export const STEP_META: Record<
  StepType,
  {
    label: string
    group: 'trigger' | 'vision' | 'logic' | 'ai' | 'action'
    accent: string
    tint: string
    icon: typeof Play
  }
> = {
  input: {
    label: '入口',
    group: 'trigger',
    accent: '#3d5afe',
    tint: 'rgba(61, 90, 254, 0.1)',
    icon: Play,
  },
  algorithm: {
    label: '算法检测',
    group: 'vision',
    accent: '#0284c7',
    tint: 'rgba(2, 132, 199, 0.12)',
    icon: ScanLine,
  },
  roi_crop: {
    label: '目标裁剪',
    group: 'vision',
    accent: '#0d9488',
    tint: 'rgba(13, 148, 136, 0.13)',
    icon: Crop,
  },
  condition: {
    label: '条件分支',
    group: 'logic',
    accent: '#d97706',
    tint: 'rgba(217, 119, 6, 0.13)',
    icon: GitBranch,
  },
  kb_retrieve: {
    label: '知识检索',
    group: 'ai',
    accent: '#0891b2',
    tint: 'rgba(8, 145, 178, 0.13)',
    icon: Database,
  },
  vlm_analyze: {
    label: '视觉复核',
    group: 'ai',
    accent: '#4f46e5',
    tint: 'rgba(79, 70, 229, 0.13)',
    icon: Eye,
  },
  llm_reason: {
    label: '大模型总结',
    group: 'ai',
    accent: '#7c3aed',
    tint: 'rgba(124, 58, 237, 0.13)',
    icon: BrainCircuit,
  },
  webhook_push: {
    label: '回调推送',
    group: 'action',
    accent: '#059669',
    tint: 'rgba(5, 150, 105, 0.13)',
    icon: Webhook,
  },
}

export const EVENT_META: Record<
  string,
  { label: string; tone: 'success' | 'warning' | 'danger' | 'info' | 'neutral' }
> = {
  'alert.confirmed': { label: '确认告警', tone: 'danger' },
  'alert.filtered': { label: '规则过滤', tone: 'neutral' },
  'pipeline.completed': { label: '流程完成', tone: 'success' },
  'pipeline.failed': { label: '流程失败', tone: 'danger' },
  'pipeline.push': { label: '主动推送', tone: 'info' },
  'stream.triggered': { label: '视频触发', tone: 'warning' },
  'algorithm.detected': { label: '算法检出', tone: 'info' },
  'job.completed': { label: '任务完成', tone: 'success' },
  'webhook.test': { label: '回调测试', tone: 'info' },
  'device.registered': { label: '设备上线', tone: 'success' },
  'device.catalog': { label: '目录同步', tone: 'info' },
  'device.alarm': { label: '国标告警', tone: 'warning' },
  'device.offline': { label: '设备离线', tone: 'danger' },
}

export const ENGINE_LABEL: Record<string, string> = {
  openai: 'OpenAI 兼容',
  anthropic: 'Anthropic Claude',
  vllm: 'vLLM',
  sglang: 'SGLang',
  ollama: 'Ollama',
  lmdeploy: 'LMDeploy',
  xinference: 'Xinference',
  mindie: '华为昇腾 MindIE',
  tensorrt_llm: 'TensorRT-LLM',
  llama_cpp: 'llama.cpp',
  deepseek: 'DeepSeek',
  dashscope: '通义千问',
  zhipu: '智谱 GLM',
  moonshot: 'Kimi',
  volcengine: '火山豆包',
  siliconflow: '硅基流动',
  spark: '讯飞星火',
  local_vision: '内置视觉大模型',
  onnx: 'ONNX Runtime',
  ultralytics: 'Ultralytics YOLO',
  tensorrt: 'TensorRT',
  openvino: 'OpenVINO',
  opencv_dnn: 'OpenCV DNN',
  pytorch: 'PyTorch',
  paddle: '百度飞桨',
  ascend_cann: '华为昇腾 CANN',
  mindspore: '昇思 MindSpore',
  rknn: '瑞芯微 RKNN',
  sophgo: '算能 Sophgo',
  cambricon: '寒武纪',
  horizon_bpu: '地平线 BPU',
  musa: '摩尔线程 MUSA',
  metax: '沐曦 MACA',
  hygon_dcu: '海光 DCU',
  triton: 'Triton Server',
  plugin: '自定义插件',
  http: 'HTTP 接口',
  mock: '本地演示',
}

export const MODEL_TYPE_LABEL: Record<string, string> = {
  llm: 'LLM',
  vlm: 'VLM',
  cv: 'CV',
  embedding: 'Embedding',
}

export const WEBHOOK_FORMAT_LABEL: Record<string, string> = {
  json: 'JSON',
  dingtalk: '钉钉',
  feishu: '飞书',
  wecom: '企业微信',
}

export const SCOPE_META: Record<string, { label: string }> = {
  chat: { label: '对话推理' },
  embed: { label: '向量嵌入' },
  kb: { label: '知识检索' },
  infer: { label: '算法调用' },
  run: { label: '同步流程' },
  jobs: { label: '异步任务' },
  'streams:read': { label: '视频流查看' },
  'streams:write': { label: '视频流管控' },
  'devices:read': { label: '设备查看' },
  'devices:write': { label: '设备与云台' },
  'alerts:read': { label: '告警与证据' },
  'alerts:write': { label: '告警复核回写' },
  'webhooks:manage': { label: '回调通道管理' },
  'events:read': { label: '实时事件流' },
}

export function eventLabel(name: string) {
  return EVENT_META[name] ?? { label: name, tone: 'neutral' as const }
}

export function relativeTime(sec: number) {
  if (!sec) return '—'
  const diff = Math.max(0, Math.floor(Date.now() / 1000 - sec))
  if (diff < 5) return '刚刚'
  if (diff < 60) return `${diff}s 前`
  if (diff < 3600) return `${Math.floor(diff / 60)}m 前`
  if (diff < 86400) return `${Math.floor(diff / 3600)}h 前`
  return time(sec)
}

export function Badge({
  children,
  tone = 'neutral',
  title,
}: {
  children: ReactNode
  tone?: 'neutral' | 'info' | 'success' | 'warning' | 'danger' | 'indigo'
  title?: string
}) {
  return (
    <span className={`badge badge-${tone}`} title={title}>
      {children}
    </span>
  )
}

export type StatusTone = 'success' | 'warning' | 'danger' | 'info' | 'neutral'

export function StatusDot({
  tone = 'neutral',
  label,
  pulse = false,
  title,
}: {
  tone?: StatusTone
  label: ReactNode
  pulse?: boolean
  title?: string
}) {
  return (
    <span className={`status-dot-wrap is-${tone}`} title={title}>
      <span className={`status-dot-circle tone-${tone} ${pulse ? 'is-pulse' : ''}`} />
      <span>{label}</span>
    </span>
  )
}

export function PageHeader({
  title,
  description,
  status,
  primaryAction,
  secondaryActions,
  tabs,
}: {
  title: string
  description?: string
  status?: ReactNode
  primaryAction?: ReactNode
  secondaryActions?: ReactNode
  tabs?: ReactNode
}) {
  return (
    <header className="page-header">
      <div className="page-header-row">
        <div className="page-header-copy">
          <div className="page-header-title-row">
            <h1 className="page-header-title">{title}</h1>
            {status}
          </div>
          {description && <p className="page-header-desc">{description}</p>}
        </div>
        {(secondaryActions || primaryAction) && (
          <div className="page-header-actions">
            {secondaryActions}
            {primaryAction}
          </div>
        )}
      </div>
      {tabs && <div className="page-header-tabs">{tabs}</div>}
    </header>
  )
}

export type MetricStripItem = {
  key: string
  label: string
  value: ReactNode
  unit?: string
  sub?: ReactNode
  icon?: ReactNode
  tone?: StatusTone
  active?: boolean
  href?: string
  title?: string
  onClick?: () => void
}

export function MetricStrip({
  items,
  ariaLabel,
}: {
  items: MetricStripItem[]
  ariaLabel?: string
}) {
  return (
    <section className="metric-strip" aria-label={ariaLabel}>
      {items.map((item) => {
        const inner = (
          <>
            <div className="metric-cell-head">
              <span>{item.label}</span>
              {item.icon}
            </div>
            <div className={`metric-cell-val ${item.tone ? `tone-${item.tone}` : ''}`}>
              <span>{item.value}</span>
              {item.unit && <span className="metric-cell-unit">{item.unit}</span>}
            </div>
            {item.sub && <div className="metric-cell-sub">{item.sub}</div>}
          </>
        )
        const cls = `metric-cell ${item.onClick || item.href ? 'is-interactive' : ''} ${item.active ? 'is-active' : ''}`
        if (item.href) {
          return (
            <a key={item.key} href={item.href} className={cls} title={item.title}>
              {inner}
            </a>
          )
        }
        if (item.onClick) {
          return (
            <button
              key={item.key}
              type="button"
              className={cls}
              title={item.title}
              aria-pressed={item.active}
              onClick={item.onClick}
            >
              {inner}
            </button>
          )
        }
        return (
          <div key={item.key} className={cls} title={item.title}>
            {inner}
          </div>
        )
      })}
    </section>
  )
}

export function FilterBar({
  left,
  right,
  className,
}: {
  left?: ReactNode
  right?: ReactNode
  className?: string
}) {
  return (
    <div className={`filter-bar ${className ?? ''}`.trim()}>
      {left && <div className="filter-bar-left">{left}</div>}
      {right && <div className="filter-bar-right">{right}</div>}
    </div>
  )
}

export function CollapsibleSection({
  title,
  summary,
  badge,
  defaultOpen = false,
  open: controlledOpen,
  onToggle,
  children,
}: {
  title: string
  summary?: ReactNode
  badge?: ReactNode
  defaultOpen?: boolean
  open?: boolean
  onToggle?: (open: boolean) => void
  children: ReactNode
}) {
  const [internalOpen, setInternalOpen] = useState(defaultOpen)
  const isOpen = controlledOpen ?? internalOpen
  const toggle = () => {
    const next = !isOpen
    if (controlledOpen === undefined) setInternalOpen(next)
    onToggle?.(next)
  }
  return (
    <div className="collapsible-box">
      <button
        type="button"
        className="collapsible-trigger"
        aria-expanded={isOpen}
        onClick={toggle}
      >
        <span className="collapsible-title">
          {isOpen ? <ChevronDown /> : <ChevronRight />}
          <span>{title}</span>
          {badge}
        </span>
        {summary && (
          <small
            className="collapsible-summary"
            title={typeof summary === 'string' ? summary : undefined}
          >
            {summary}
          </small>
        )}
      </button>
      {isOpen && <div className="collapsible-body">{children}</div>}
    </div>
  )
}

/**
 * Portal-based Modal sitting in managed z-index layer (60+) so global Toasts (95+)
 * are ALWAYS visible above modals. Defaults dismissOnBackdrop=false to prevent
 * accidental form data loss when selecting text or misclicking.
 */
export function Modal({
  title,
  subtitle,
  close,
  size = 'md',
  dismissOnBackdrop = false,
  closeOnEsc = true,
  beforeClose,
  hideCloseButton = false,
  footer,
  zIndex,
  children,
}: {
  title: string
  subtitle?: string
  close: () => void
  size?: 'sm' | 'md' | 'lg' | 'xl'
  dismissOnBackdrop?: boolean
  closeOnEsc?: boolean
  beforeClose?: () => boolean | Promise<boolean>
  hideCloseButton?: boolean
  footer?: ReactNode
  zIndex?: number
  children: ReactNode
}) {
  const idRef = useRef(`modal-${++overlaySeq}`)
  const [stackDepth, setStackDepth] = useState(0)
  const mouseDownBackdrop = useRef(false)
  const closingRef = useRef(false)

  const attemptClose = useCallback(async () => {
    if (closingRef.current) return
    if (beforeClose) {
      closingRef.current = true
      try {
        const ok = await beforeClose()
        if (!ok) return
      } finally {
        closingRef.current = false
      }
    }
    close()
  }, [beforeClose, close])

  useEffect(() => {
    const id = idRef.current
    const depth = pushOverlay(id)
    setStackDepth(depth)
    const prevOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      removeOverlay(id)
      if (overlayStack.length === 0) {
        document.body.style.overflow = prevOverflow
      }
    }
  }, [])

  useEffect(() => {
    if (!closeOnEsc) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isTopOverlay(idRef.current)) {
        e.preventDefault()
        e.stopPropagation()
        void attemptClose()
      }
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [closeOnEsc, attemptClose])

  const computedZ = zIndex ?? 60 + stackDepth * 2

  const content = (
    <div
      className="modal-backdrop"
      style={{ zIndex: computedZ }}
      onMouseDown={(e) => {
        mouseDownBackdrop.current = e.target === e.currentTarget
      }}
      onClick={(e) => {
        if (dismissOnBackdrop && mouseDownBackdrop.current && e.target === e.currentTarget) {
          void attemptClose()
        }
        mouseDownBackdrop.current = false
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className={`modal-dialog modal-${size}`}
      >
        <div className="modal-head">
          <div style={{ minWidth: 0 }}>
            <h2>{title}</h2>
            {subtitle && <small>{subtitle}</small>}
          </div>
          {!hideCloseButton && (
            <button
              type="button"
              className="icon-btn"
              aria-label="关闭"
              title="关闭"
              onClick={() => void attemptClose()}
            >
              <X />
            </button>
          )}
        </div>
        <div className="modal-body">{children}</div>
        {footer && <div className="modal-footer">{footer}</div>}
      </div>
    </div>
  )

  return typeof document !== 'undefined' ? createPortal(content, document.body) : null
}

export function ConfirmModalView({
  options,
  onResolve,
}: {
  options: ConfirmOptions
  onResolve: (confirmed: boolean) => void
}) {
  const tone = options.tone ?? 'danger'
  return (
    <Modal
      title={options.title}
      size="sm"
      zIndex={85}
      dismissOnBackdrop={false}
      close={() => onResolve(false)}
      footer={
        <div className="form-actions" style={{ marginTop: 0 }}>
          <button type="button" onClick={() => onResolve(false)}>
            {options.cancelText ?? '取消'}
          </button>
          <button
            type="button"
            className={tone === 'danger' ? 'danger' : tone === 'warning' ? 'accent-btn' : 'primary'}
            autoFocus
            onClick={() => onResolve(true)}
          >
            {options.confirmText ?? (tone === 'danger' ? '确认删除' : '确认')}
          </button>
        </div>
      }
    >
      <div className="stack-sm">
        <div className="row" style={{ alignItems: 'flex-start', gap: 10 }}>
          {tone === 'danger' ? (
            <AlertTriangle style={{ color: 'var(--danger)', flexShrink: 0, marginTop: 2 }} />
          ) : tone === 'warning' ? (
            <AlertCircle style={{ color: 'var(--warn)', flexShrink: 0, marginTop: 2 }} />
          ) : null}
          <p className="confirm-text">{options.message}</p>
        </div>
        {options.impacts && options.impacts.length > 0 && (
          <div className="confirm-impacts">
            <small style={{ fontWeight: 600, color: 'var(--ink-strong)', marginBottom: 4 }}>
              影响范围：
            </small>
            <ul>
              {options.impacts.map((line, i) => (
                <li key={i}>{line}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </Modal>
  )
}

export function Drawer({
  title,
  subtitle,
  close,
  beforeClose,
  headerExtra,
  width,
  children,
}: {
  title: string
  subtitle?: string
  close: () => void
  beforeClose?: () => boolean | Promise<boolean>
  headerExtra?: ReactNode
  width?: number
  children: ReactNode
}) {
  const idRef = useRef(`drawer-${++overlaySeq}`)
  const mouseDownBackdrop = useRef(false)
  const closingRef = useRef(false)

  const attemptClose = useCallback(async () => {
    if (closingRef.current) return
    if (beforeClose) {
      closingRef.current = true
      try {
        const ok = await beforeClose()
        if (!ok) return
      } finally {
        closingRef.current = false
      }
    }
    close()
  }, [beforeClose, close])

  useEffect(() => {
    const id = idRef.current
    pushOverlay(id)
    return () => removeOverlay(id)
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isTopOverlay(idRef.current)) {
        e.preventDefault()
        void attemptClose()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [attemptClose])

  const content = (
    <div
      className="drawer-backdrop"
      onMouseDown={(e) => {
        mouseDownBackdrop.current = e.target === e.currentTarget
      }}
      onClick={(e) => {
        if (mouseDownBackdrop.current && e.target === e.currentTarget) {
          void attemptClose()
        }
        mouseDownBackdrop.current = false
      }}
    >
      <aside
        className="drawer-panel"
        style={width ? { width: `min(${width}px, 95vw)` } : undefined}
        aria-label={title}
      >
        <div className="modal-head">
          <div style={{ minWidth: 0, flex: 1 }}>
            <h2>{title}</h2>
            {subtitle && <small>{subtitle}</small>}
          </div>
          {headerExtra}
          <button
            type="button"
            className="icon-btn"
            aria-label="关闭"
            title="关闭 (Esc)"
            onClick={() => void attemptClose()}
          >
            <X />
          </button>
        </div>
        <div className="drawer-body">{children}</div>
      </aside>
    </div>
  )

  return typeof document !== 'undefined' ? createPortal(content, document.body) : null
}

export type SpotlightAction = {
  id: string
  label: string
  meta?: string
  keywords?: string
  run: () => void
}

export function Spotlight({
  actions,
  close,
}: {
  actions: SpotlightAction[]
  close: () => void
}) {
  const idRef = useRef(`spotlight-${++overlaySeq}`)
  const [query, setQuery] = useState('')
  const [idx, setIdx] = useState(0)

  useEffect(() => {
    const id = idRef.current
    pushOverlay(id)
    return () => removeOverlay(id)
  }, [])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return actions.slice(0, 12)
    return actions
      .filter((a) => `${a.label} ${a.meta ?? ''} ${a.keywords ?? ''}`.toLowerCase().includes(q))
      .slice(0, 14)
  }, [actions, query])

  const activeIdx = Math.min(idx, Math.max(0, filtered.length - 1))

  const content = (
    <div
      className="spotlight-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) close()
      }}
    >
      <div className="spotlight-box" role="dialog" aria-label="快捷指令">
        <div className="spotlight-input-wrap">
          <Search />
          <input
            autoFocus
            value={query}
            placeholder="跳转页面、模型、流程、算法或切换主题…"
            onChange={(e) => {
              setQuery(e.target.value)
              setIdx(0)
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                close()
              } else if (e.key === 'ArrowDown') {
                e.preventDefault()
                setIdx((v) => Math.min(filtered.length - 1, v + 1))
              } else if (e.key === 'ArrowUp') {
                e.preventDefault()
                setIdx((v) => Math.max(0, v - 1))
              } else if (e.key === 'Enter' && filtered[activeIdx]) {
                e.preventDefault()
                filtered[activeIdx].run()
                close()
              }
            }}
          />
          <span className="kbd">ESC</span>
        </div>
        <div className="spotlight-list">
          {filtered.length ? (
            filtered.map((a, i) => (
              <button
                key={a.id}
                type="button"
                className={`spotlight-item ${i === activeIdx ? 'active' : ''}`}
                onMouseEnter={() => setIdx(i)}
                onClick={() => {
                  a.run()
                  close()
                }}
              >
                <span>{a.label}</span>
                {a.meta && <small>{a.meta}</small>}
              </button>
            ))
          ) : (
            <div style={{ padding: '20px 12px', textAlign: 'center' }}>
              <small>无匹配结果</small>
            </div>
          )}
        </div>
      </div>
    </div>
  )

  return typeof document !== 'undefined' ? createPortal(content, document.body) : null
}

export function Action({
  run,
  children,
  variant = 'default',
  size = 'md',
  disabled = false,
  title,
  confirm: confirmOpts,
}: {
  run: () => Promise<unknown>
  children: ReactNode
  variant?: 'default' | 'primary' | 'danger' | 'ghost'
  size?: 'sm' | 'md'
  disabled?: boolean
  title?: string
  confirm?: ConfirmOptions
}) {
  const { notice, confirm } = useConsole()
  const [pending, setPending] = useState(false)
  async function act() {
    if (pending) return
    if (confirmOpts) {
      const ok = await confirm(confirmOpts)
      if (!ok) return
    }
    setPending(true)
    try {
      await run()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setPending(false)
    }
  }
  const cls = [variant !== 'default' ? variant : '', size === 'sm' ? 'btn-sm' : '']
    .filter(Boolean)
    .join(' ')
  return (
    <button
      type="button"
      className={cls || undefined}
      onClick={act}
      disabled={disabled || pending}
      title={title}
    >
      {pending && <LoaderCircle className="animate-spin" />}
      {children}
    </button>
  )
}

export function Form({
  submit,
  label,
  cancel,
  stickyFooter = false,
  onDirtyChange,
  submitVariant = 'primary',
  children,
}: {
  submit: (form: FormData) => Promise<void>
  label: string
  cancel?: () => void
  stickyFooter?: boolean
  onDirtyChange?: (dirty: boolean) => void
  submitVariant?: 'primary' | 'danger' | 'accent-btn'
  children: ReactNode
}) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const errorRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (error && errorRef.current) {
      errorRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
  }, [error])

  return (
    <form
      className={`form-stack ${stickyFooter ? 'form-sticky' : ''}`}
      onInput={() => onDirtyChange?.(true)}
      onChange={() => onDirtyChange?.(true)}
      onSubmit={async (e) => {
        e.preventDefault()
        if (pending) return
        setPending(true)
        setError('')
        try {
          await submit(new FormData(e.currentTarget))
        } catch (err) {
          setError(err instanceof Error ? err.message : String(err))
        } finally {
          setPending(false)
        }
      }}
    >
      {children}
      {error && (
        <div ref={errorRef} className="inline-alert" role="alert">
          <AlertCircle />
          <span className="grow">{error}</span>
          <button
            type="button"
            className="icon-btn btn-sm"
            aria-label="关闭错误提示"
            onClick={() => setError('')}
          >
            <X />
          </button>
        </div>
      )}
      <div className={`form-actions ${stickyFooter ? 'form-actions-sticky' : ''}`}>
        {cancel && (
          <button type="button" onClick={cancel} disabled={pending}>
            取消
          </button>
        )}
        <button type="submit" className={submitVariant} disabled={pending}>
          {pending && <LoaderCircle className="animate-spin" />}
          {label}
        </button>
      </div>
    </form>
  )
}

export function Delete({
  kind,
  item,
  done,
  disabled,
  title,
  label,
  warning,
  impacts,
  size = 'sm',
}: {
  kind: keyof Resources
  item: Entity
  done?: () => void
  disabled?: boolean
  title?: string
  label?: string
  warning?: string
  impacts?: string[]
  size?: 'sm' | 'md'
}) {
  const { refresh, notice } = useConsole()
  const [open, setOpen] = useState(false)
  const [pending, setPending] = useState(false)
  return (
    <>
      <button
        type="button"
        className={
          label
            ? `danger-ghost ${size === 'sm' ? 'btn-sm' : ''}`
            : `icon-btn danger-ghost ${size === 'sm' ? 'btn-sm' : ''}`
        }
        disabled={disabled}
        title={title ?? '删除'}
        aria-label={'删除 ' + item.name}
        onClick={() => setOpen(true)}
      >
        <Trash2 />
        {label}
      </button>
      {open && (
        <Modal
          title="确认删除"
          size="sm"
          dismissOnBackdrop={false}
          close={() => !pending && setOpen(false)}
          footer={
            <div className="form-actions" style={{ marginTop: 0 }}>
              <button type="button" disabled={pending} onClick={() => setOpen(false)}>
                取消
              </button>
              <button
                type="button"
                className="danger"
                disabled={pending}
                onClick={async () => {
                  setPending(true)
                  try {
                    await remove(kind, item.id)
                    setOpen(false)
                    done?.()
                    refresh()
                    notice('已删除 ' + item.name, 'success')
                  } catch (e) {
                    notice(e instanceof Error ? e.message : String(e), 'error')
                  } finally {
                    setPending(false)
                  }
                }}
              >
                {pending && <LoaderCircle className="animate-spin" />}
                确认删除
              </button>
            </div>
          }
        >
          <div className="stack-sm">
            <p className="confirm-text">
              确定要永久删除 <strong>{item.name}</strong>（<code>{item.id}</code>）吗？此操作无法撤销。
            </p>
            {warning && (
              <div className="inline-alert">
                <AlertTriangle />
                <span>{warning}</span>
              </div>
            )}
            {impacts && impacts.length > 0 && (
              <div className="confirm-impacts">
                <small style={{ fontWeight: 600, color: 'var(--ink-strong)', marginBottom: 4 }}>
                  可能受影响的资源：
                </small>
                <ul>
                  {impacts.map((line, i) => (
                    <li key={i}>{line}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </Modal>
      )}
    </>
  )
}

export function Empty({
  title,
  description,
  action,
  children,
}: {
  title?: string
  description?: string
  action?: ReactNode
  children?: ReactNode
}) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <Inbox />
      </div>
      {title && <strong>{title}</strong>}
      {(description || children) && <small>{description ?? children}</small>}
      {action && <div className="empty-action">{action}</div>}
    </div>
  )
}

export function Options({ items }: { items: Entity[] }) {
  return (
    <>
      {items.map((i) => (
        <option key={i.id} value={i.id}>
          {i.name} ({i.id})
        </option>
      ))}
    </>
  )
}

export function Identity({
  item,
  defaults,
  idPlaceholder = '自动生成',
  showId,
}: {
  item?: Entity
  defaults?: Partial<Entity>
  idPlaceholder?: string
  showId?: boolean
}) {
  const [customIdOpen, setCustomIdOpen] = useState(Boolean(showId || item || defaults?.id))
  if (item) {
    return (
      <div className="pair">
        <label>
          <span>名称</span>
          <input
            name="name"
            required
            defaultValue={item.name}
            placeholder="输入名称"
          />
        </label>
        <label>
          <span>ID（不可修改）</span>
          <input name="id" readOnly defaultValue={item.id} />
        </label>
      </div>
    )
  }
  return (
    <div className="stack-sm">
      <div className={customIdOpen ? 'pair' : undefined}>
        <label>
          <span className="row-between">
            <span>名称</span>
            {!customIdOpen && (
              <button
                type="button"
                className="ghost btn-sm"
                style={{ padding: '0 6px', minHeight: 20, fontSize: 11.5 }}
                onClick={() => setCustomIdOpen(true)}
              >
                自定义 ID
              </button>
            )}
          </span>
          <input
            name="name"
            required
            defaultValue={defaults?.name}
            placeholder="输入易识别的名称"
          />
        </label>
        {customIdOpen && (
          <label>
            <span>自定义 ID（选填）</span>
            <input
              name="id"
              pattern="[a-zA-Z0-9_.\-]+"
              maxLength={128}
              defaultValue={defaults?.id}
              placeholder={idPlaceholder}
            />
          </label>
        )}
      </div>
    </div>
  )
}

export function identity(f: FormData, items: Entity[], editing?: Entity) {
  const name = str(f, 'name')
  const id = str(f, 'id')
  if (!name) throw Error('请输入名称')
  if (!editing && id && items.some((i) => i.id === id)) throw Error('该 ID 已存在')
  return { name, id }
}

export const str = (f: FormData, k: string) => String(f.get(k) ?? '').trim()

export const csv = (v: string) =>
  v
    .split(/[,，\n]/)
    .map((x) => x.trim())
    .filter(Boolean)

export const time = (sec: number) =>
  sec ? new Date(sec * 1000).toLocaleString('zh-CN', { hour12: false }) : '—'

export function CopyButton({
  text,
  label = '复制',
  copiedLabel = '已复制',
  className = 'btn-sm ghost',
  title,
}: {
  text: string
  label?: string
  copiedLabel?: string
  className?: string
  title?: string
}) {
  const { notice } = useConsole()
  const [copied, setCopied] = useState(false)
  const timerRef = useRef<number | undefined>(undefined)

  useEffect(() => () => clearTimeout(timerRef.current), [])

  return (
    <button
      type="button"
      className={className}
      title={title ?? label}
      onClick={async (e) => {
        e.stopPropagation()
        const ok = await copyText(text)
        if (ok) {
          setCopied(true)
          clearTimeout(timerRef.current)
          timerRef.current = window.setTimeout(() => setCopied(false), 1600)
          notice('已复制到剪贴板', 'success')
        } else {
          notice('复制失败，请手动选中复制', 'error')
        }
      }}
    >
      {copied ? <Check style={{ color: 'var(--ok-dot)' }} /> : <Copy />}
      {copied ? copiedLabel : label}
    </button>
  )
}

/**
 * String-buffered numeric input: allows freely clearing, backspacing, and typing
 * decimals like "0." without snapping immediately to 0.
 */
export function NumberInput({
  value,
  onChange,
  min,
  max,
  step = 1,
  fallback,
  integer = false,
  placeholder,
  disabled,
  required,
  name,
  className,
  style,
  ariaLabel,
  onBlurCommit,
}: {
  value: number
  onChange: (next: number) => void
  min?: number
  max?: number
  step?: number
  fallback?: number
  integer?: boolean
  placeholder?: string
  disabled?: boolean
  required?: boolean
  name?: string
  className?: string
  style?: React.CSSProperties
  ariaLabel?: string
  onBlurCommit?: (val: number) => void
}) {
  const [draft, setDraft] = useState<string>(Number.isFinite(value) ? String(value) : '')
  const focusedRef = useRef(false)

  useEffect(() => {
    if (!focusedRef.current) {
      setDraft(Number.isFinite(value) ? String(value) : '')
    }
  }, [value])

  function clamp(num: number) {
    let n = integer ? Math.round(num) : num
    if (min !== undefined && n < min) n = min
    if (max !== undefined && n > max) n = max
    return n
  }

  return (
    <input
      type="text"
      inputMode={integer ? 'numeric' : 'decimal'}
      name={name}
      className={className}
      style={style}
      aria-label={ariaLabel}
      disabled={disabled}
      required={required}
      placeholder={placeholder}
      value={draft}
      onFocus={() => {
        focusedRef.current = true
      }}
      onChange={(e) => {
        const raw = e.target.value.trim()
        // Allow empty, minus sign, trailing decimal point while typing
        if (raw === '' || raw === '-' || raw === '.' || raw === '-.' || /^-?\d*\.?\d*$/.test(raw)) {
          setDraft(raw)
          const parsed = Number(raw)
          if (raw !== '' && raw !== '-' && raw !== '.' && raw !== '-.' && Number.isFinite(parsed)) {
            onChange(parsed)
          }
        }
      }}
      onBlur={() => {
        focusedRef.current = false
        const parsed = Number(draft)
        if (draft === '' || !Number.isFinite(parsed)) {
          const reset = fallback ?? min ?? 0
          setDraft(String(reset))
          onChange(reset)
          onBlurCommit?.(reset)
          return
        }
        const clamped = clamp(parsed)
        setDraft(String(clamped))
        onChange(clamped)
        onBlurCommit?.(clamped)
      }}
      onKeyDown={(e) => {
        if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
          e.preventDefault()
          const cur = Number.isFinite(Number(draft)) ? Number(draft) : value
          const delta = e.key === 'ArrowUp' ? step : -step
          const next = clamp(Number((cur + delta).toFixed(6)))
          setDraft(String(next))
          onChange(next)
        }
      }}
    />
  )
}

/**
 * Debounced search input with clear button and Enter immediate commit.
 */
export function SearchInput({
  value,
  onChange,
  placeholder = '搜索…',
  delay = 220,
  className,
  style,
  ariaLabel,
  onEnter,
}: {
  value: string
  onChange: (next: string) => void
  placeholder?: string
  delay?: number
  className?: string
  style?: React.CSSProperties
  ariaLabel?: string
  onEnter?: (current: string) => void
}) {
  const [inner, setInner] = useState(value)
  const timerRef = useRef<number | undefined>(undefined)

  useEffect(() => {
    setInner(value)
  }, [value])

  useEffect(() => () => clearTimeout(timerRef.current), [])

  function schedule(next: string) {
    setInner(next)
    clearTimeout(timerRef.current)
    if (delay <= 0) {
      onChange(next)
      return
    }
    timerRef.current = window.setTimeout(() => {
      onChange(next)
    }, delay)
  }

  function flush(next: string) {
    clearTimeout(timerRef.current)
    setInner(next)
    onChange(next)
  }

  return (
    <div className={`search-input-wrap ${className ?? ''}`} style={style}>
      <Search className="search-input-icon" />
      <input
        type="text"
        value={inner}
        placeholder={placeholder}
        aria-label={ariaLabel ?? placeholder}
        onChange={(e) => schedule(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter') {
            flush(inner)
            onEnter?.(inner)
          } else if (e.key === 'Escape' && inner) {
            e.stopPropagation()
            flush('')
          }
        }}
      />
      {inner && (
        <button
          type="button"
          className="search-input-clear"
          aria-label="清空搜索"
          title="清空"
          onClick={() => flush('')}
        >
          <X />
        </button>
      )}
    </div>
  )
}

/**
 * Unified Drag-drop / Click / Ctrl+V Paste image dropzone with strict type & size validation.
 */
export function MediaDropzone({
  previewUrl,
  fileName,
  accept = 'image/jpeg,image/png,image/webp',
  maxMb = 11,
  hint = '点击、拖拽或 Ctrl+V 粘贴图片（JPG/PNG/WebP）',
  compact = false,
  onSelect,
  onClear,
  onError,
}: {
  previewUrl?: string
  fileName?: string
  accept?: string
  maxMb?: number
  hint?: string
  compact?: boolean
  onSelect: (file: File, dataUrl: string) => void
  onClear?: () => void
  onError?: (msg: string) => void
}) {
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  const handleFile = useCallback(
    (file?: File) => {
      if (!file) return
      if (accept.includes('image/') && !file.type.startsWith('image/')) {
        onError?.('仅支持 JPG / PNG / WebP 等图片格式')
        return
      }
      if (file.size > maxMb * 1024 * 1024) {
        onError?.(`文件不能超过 ${maxMb} MB（当前 ${(file.size / 1024 / 1024).toFixed(1)} MB）`)
        return
      }
      const reader = new FileReader()
      reader.onload = () => onSelect(file, String(reader.result))
      reader.onerror = () => onError?.('读取文件失败，请重试')
      reader.readAsDataURL(file)
    },
    [accept, maxMb, onError, onSelect],
  )

  return (
    <div
      className={`dropzone-box ${dragging ? 'dragging' : ''} ${compact ? 'compact' : ''}`}
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        handleFile(e.dataTransfer.files?.[0])
      }}
      onClick={() => inputRef.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          inputRef.current?.click()
        }
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        style={{ display: 'none' }}
        onChange={(e) => {
          handleFile(e.target.files?.[0])
          e.target.value = ''
        }}
      />
      {previewUrl ? (
        <div className="upload-preview-row">
          <img src={previewUrl} alt="预览" className="upload-thumb" />
          <div className="grow" style={{ minWidth: 0 }}>
            <strong style={{ fontSize: 12.5, display: 'block', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {fileName || '已选择图片'}
            </strong>
            <small>点击或拖入新图片可替换</small>
          </div>
          {onClear && (
            <button
              type="button"
              className="icon-btn btn-sm"
              title="清除图片"
              aria-label="清除图片"
              onClick={(e) => {
                e.stopPropagation()
                onClear()
              }}
            >
              <X />
            </button>
          )}
        </div>
      ) : (
        <div className="upload-placeholder">
          <ImagePlus />
          <strong style={{ fontSize: 12.5 }}>{hint}</strong>
        </div>
      )}
    </div>
  )
}

/**
 * Fullscreen Image Lightbox with wheel zoom (1x–5x), drag-pan, reset, and optional variant toggle.
 */
export function ImageLightbox({
  src,
  alt = '图片预览',
  title,
  altSrc,
  altLabel = '标注图',
  origLabel = '原图',
  close,
}: {
  src: string
  alt?: string
  title?: string
  altSrc?: string
  altLabel?: string
  origLabel?: string
  close: () => void
}) {
  const idRef = useRef(`lightbox-${++overlaySeq}`)
  const [scale, setScale] = useState(1)
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const [showAlt, setShowAlt] = useState(Boolean(altSrc))
  const dragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null)

  useEffect(() => {
    const id = idRef.current
    pushOverlay(id)
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isTopOverlay(id)) {
        e.preventDefault()
        close()
      } else if (e.key === ' ' && altSrc) {
        e.preventDefault()
        setShowAlt((v) => !v)
      } else if (e.key === '+' || e.key === '=') {
        setScale((s) => Math.min(5, Number((s + 0.5).toFixed(2))))
      } else if (e.key === '-') {
        setScale((s) => Math.max(0.5, Number((s - 0.5).toFixed(2))))
      } else if (e.key === '0') {
        setScale(1)
        setOffset({ x: 0, y: 0 })
      }
    }
    window.addEventListener('keydown', onKey)
    return () => {
      removeOverlay(id)
      window.removeEventListener('keydown', onKey)
    }
  }, [close, altSrc])

  const activeSrc = showAlt && altSrc ? altSrc : src

  const content = (
    <div
      className="lightbox-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) close()
      }}
      onWheel={(e) => {
        e.preventDefault()
        const delta = e.deltaY < 0 ? 0.25 : -0.25
        setScale((s) => Math.min(5, Math.max(0.5, Number((s + delta).toFixed(2)))))
      }}
    >
      <div className="lightbox-toolbar" onClick={(e) => e.stopPropagation()}>
        <span className="lightbox-title">{title || alt}</span>
        <div className="row" style={{ gap: 6 }}>
          {altSrc && (
            <button
              type="button"
              className="btn-sm"
              onClick={() => setShowAlt((v) => !v)}
              title="按空格快速切换"
            >
              {showAlt ? `当前：${altLabel}（空格切${origLabel}）` : `当前：${origLabel}（空格切${altLabel}）`}
            </button>
          )}
          <button
            type="button"
            className="icon-btn btn-sm"
            aria-label="缩小"
            title="缩小 (-)"
            onClick={() => setScale((s) => Math.max(0.5, Number((s - 0.5).toFixed(2))))}
          >
            <ZoomOut />
          </button>
          <span className="mono" style={{ fontSize: 12, color: '#fff', minWidth: 44, textAlign: 'center' }}>
            {Math.round(scale * 100)}%
          </span>
          <button
            type="button"
            className="icon-btn btn-sm"
            aria-label="放大"
            title="放大 (+)"
            onClick={() => setScale((s) => Math.min(5, Number((s + 0.5).toFixed(2))))}
          >
            <ZoomIn />
          </button>
          <button
            type="button"
            className="icon-btn btn-sm"
            aria-label="重置缩放"
            title="重置 (0)"
            onClick={() => {
              setScale(1)
              setOffset({ x: 0, y: 0 })
            }}
          >
            <RotateCcw />
          </button>
          <button type="button" className="icon-btn btn-sm" aria-label="关闭" onClick={close}>
            <X />
          </button>
        </div>
      </div>
      <div
        className="lightbox-stage"
        onPointerDown={(e) => {
          if (scale <= 1) return
          e.currentTarget.setPointerCapture(e.pointerId)
          dragRef.current = {
            startX: e.clientX,
            startY: e.clientY,
            origX: offset.x,
            origY: offset.y,
          }
        }}
        onPointerMove={(e) => {
          if (!dragRef.current) return
          setOffset({
            x: dragRef.current.origX + (e.clientX - dragRef.current.startX),
            y: dragRef.current.origY + (e.clientY - dragRef.current.startY),
          })
        }}
        onPointerUp={() => {
          dragRef.current = null
        }}
        onDoubleClick={() => {
          if (scale > 1) {
            setScale(1)
            setOffset({ x: 0, y: 0 })
          } else {
            setScale(2.5)
          }
        }}
      >
        <img
          src={activeSrc}
          alt={alt}
          draggable={false}
          style={{
            transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
            cursor: scale > 1 ? 'grab' : 'zoom-in',
          }}
        />
      </div>
    </div>
  )

  return typeof document !== 'undefined' ? createPortal(content, document.body) : null
}

export type DropdownItem =
  | { type: 'divider' }
  | {
      type?: 'item'
      label: string
      icon?: ReactNode
      danger?: boolean
      disabled?: boolean
      title?: string
      onClick: () => void
    }

export function DropdownMenu({
  items,
  trigger,
  align = 'right',
  ariaLabel = '更多操作',
}: {
  items: DropdownItem[]
  trigger?: ReactNode
  align?: 'left' | 'right'
  ariaLabel?: string
}) {
  const [open, setOpen] = useState(false)
  const wrapRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  return (
    <div className="dropdown-wrap" ref={wrapRef}>
      <button
        type="button"
        className={trigger ? 'btn-sm' : 'icon-btn btn-sm'}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={ariaLabel}
        title={ariaLabel}
        onClick={(e) => {
          e.stopPropagation()
          setOpen((v) => !v)
        }}
      >
        {trigger ?? <MoreHorizontal />}
      </button>
      {open && (
        <div
          role="menu"
          className={`dropdown-menu ${align === 'left' ? 'align-left' : 'align-right'}`}
          onClick={(e) => e.stopPropagation()}
        >
          {items.map((item, idx) =>
            item.type === 'divider' ? (
              <div key={`div-${idx}`} className="dropdown-divider" />
            ) : (
              <button
                key={`${item.label}-${idx}`}
                type="button"
                role="menuitem"
                disabled={item.disabled}
                title={item.title}
                className={`dropdown-item ${item.danger ? 'is-danger' : ''}`}
                onClick={() => {
                  setOpen(false)
                  item.onClick()
                }}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            ),
          )}
        </div>
      )}
    </div>
  )
}

/**
 * Highlight keyword occurrences safely with <mark>.
 */
export function HighlightText({ text, query }: { text: string; query?: string }) {
  const q = query?.trim()
  if (!q) return <>{text}</>
  const escaped = q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const parts = text.split(new RegExp(`(${escaped})`, 'gi'))
  return (
    <>
      {parts.map((part, i) =>
        part.toLowerCase() === q.toLowerCase() ? (
          <mark key={i} className="hl-mark">
            {part}
          </mark>
        ) : (
          <Fragment key={i}>{part}</Fragment>
        ),
      )}
    </>
  )
}

function renderInlineMarkdown(line: string): ReactNode[] {
  const tokens: ReactNode[] = []
  let rest = line
  let key = 0
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\))/
  while (rest.length > 0) {
    const m = pattern.exec(rest)
    if (!m) {
      tokens.push(rest)
      break
    }
    if (m.index > 0) tokens.push(rest.slice(0, m.index))
    const raw = m[0]
    if (raw.startsWith('`')) {
      tokens.push(<code key={key++}>{raw.slice(1, -1)}</code>)
    } else if (raw.startsWith('**')) {
      tokens.push(<strong key={key++}>{raw.slice(2, -2)}</strong>)
    } else if (raw.startsWith('*')) {
      tokens.push(<em key={key++}>{raw.slice(1, -1)}</em>)
    } else if (m[2] && m[3]) {
      tokens.push(
        <a key={key++} href={m[3]} target="_blank" rel="noreferrer">
          {m[2]}
        </a>,
      )
    }
    rest = rest.slice(m.index + raw.length)
  }
  return tokens
}

/**
 * Safe lightweight Markdown renderer for AI chat and RAG responses.
 */
export function MarkdownView({ text }: { text: string }) {
  const blocks = useMemo(() => {
    const out: Array<
      | { kind: 'code'; lang: string; content: string }
      | { kind: 'heading'; level: number; content: string }
      | { kind: 'ul'; items: string[] }
      | { kind: 'ol'; items: string[] }
      | { kind: 'quote'; content: string }
      | { kind: 'table'; headers: string[]; rows: string[][] }
      | { kind: 'p'; content: string }
    > = []
    const lines = text.replace(/\r\n/g, '\n').split('\n')
    let i = 0
    while (i < lines.length) {
      const line = lines[i]
      if (line.trim().startsWith('```')) {
        const lang = line.trim().slice(3).trim()
        const buf: string[] = []
        i++
        while (i < lines.length && !lines[i].trim().startsWith('```')) {
          buf.push(lines[i])
          i++
        }
        i++
        out.push({ kind: 'code', lang, content: buf.join('\n') })
        continue
      }
      if (!line.trim()) {
        i++
        continue
      }
      const h = /^(#{1,4})\s+(.+)$/.exec(line)
      if (h) {
        out.push({ kind: 'heading', level: h[1].length, content: h[2] })
        i++
        continue
      }
      if (
        line.includes('|') &&
        i + 1 < lines.length &&
        /^\s*\|?[\s:-]+\|[\s|:-]+$/.test(lines[i + 1])
      ) {
        const parseRow = (r: string) =>
          r
            .trim()
            .replace(/^\|/, '')
            .replace(/\|$/, '')
            .split('|')
            .map((c) => c.trim())
        const headers = parseRow(line)
        i += 2
        const rows: string[][] = []
        while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
          rows.push(parseRow(lines[i]))
          i++
        }
        out.push({ kind: 'table', headers, rows })
        continue
      }
      if (/^\s*[-*•]\s+/.test(line)) {
        const items: string[] = []
        while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*[-*•]\s+/, ''))
          i++
        }
        out.push({ kind: 'ul', items })
        continue
      }
      if (/^\s*\d+\.\s+/.test(line)) {
        const items: string[] = []
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*\d+\.\s+/, ''))
          i++
        }
        out.push({ kind: 'ol', items })
        continue
      }
      if (line.startsWith('>')) {
        const buf: string[] = []
        while (i < lines.length && lines[i].startsWith('>')) {
          buf.push(lines[i].replace(/^>\s?/, ''))
          i++
        }
        out.push({ kind: 'quote', content: buf.join('\n') })
        continue
      }
      const para: string[] = []
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].trim().startsWith('```') &&
        !/^(#{1,4})\s+/.test(lines[i]) &&
        !/^\s*[-*•]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !lines[i].startsWith('>')
      ) {
        para.push(lines[i])
        i++
      }
      out.push({ kind: 'p', content: para.join('\n') })
    }
    return out
  }, [text])

  return (
    <div className="md-body">
      {blocks.map((b, idx) => {
        if (b.kind === 'code') {
          return (
            <div key={idx} className="md-code-wrap">
              <div className="md-code-head">
                <span className="mono">{b.lang || 'code'}</span>
                <CopyButton text={b.content} label="复制代码" />
              </div>
              <pre className="code-block">{b.content}</pre>
            </div>
          )
        }
        if (b.kind === 'heading') {
          return (
            <div key={idx} className={`md-h md-h${b.level}`}>
              {renderInlineMarkdown(b.content)}
            </div>
          )
        }
        if (b.kind === 'ul') {
          return (
            <ul key={idx} className="md-list">
              {b.items.map((it, j) => (
                <li key={j}>{renderInlineMarkdown(it)}</li>
              ))}
            </ul>
          )
        }
        if (b.kind === 'ol') {
          return (
            <ol key={idx} className="md-list">
              {b.items.map((it, j) => (
                <li key={j}>{renderInlineMarkdown(it)}</li>
              ))}
            </ol>
          )
        }
        if (b.kind === 'quote') {
          return (
            <blockquote key={idx} className="md-quote">
              {renderInlineMarkdown(b.content)}
            </blockquote>
          )
        }
        if (b.kind === 'table') {
          return (
            <div key={idx} className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    {b.headers.map((h, j) => (
                      <th key={j}>{renderInlineMarkdown(h)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {b.rows.map((r, j) => (
                    <tr key={j}>
                      {r.map((cell, k) => (
                        <td key={k}>{renderInlineMarkdown(cell)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        }
        return (
          <p key={idx} className="whitespace-pre-wrap">
            {renderInlineMarkdown(b.content)}
          </p>
        )
      })}
    </div>
  )
}

export function Json({
  value,
  collapsible = false,
  label = '原始 JSON',
}: {
  value: unknown
  collapsible?: boolean
  label?: string
}) {
  const [open, setOpen] = useState(!collapsible)
  if (value === undefined) return null
  const pretty = useMemo(() => JSON.stringify(value, null, 2), [value])
  if (!collapsible) {
    return (
      <div className="json-block-wrap">
        <div className="json-block-bar">
          <CopyButton text={pretty} label="复制 JSON" />
        </div>
        <pre className="code-block">{pretty}</pre>
      </div>
    )
  }
  return (
    <div className="json-toggle">
      <div className="row" style={{ gap: 6 }}>
        <button type="button" className="ghost btn-sm" onClick={() => setOpen((v) => !v)}>
          {open ? <ChevronDown /> : <ChevronRight />}
          {label}
        </button>
        {open && <CopyButton text={pretty} label="复制" />}
      </div>
      {open && <pre className="code-block">{pretty}</pre>}
    </div>
  )
}

export function Upload({
  label = '图片',
  onPreview,
}: {
  label?: string
  onPreview?: (dataUrl: string | undefined) => void
}) {
  const { notice } = useConsole()
  const [preview, setPreview] = useState<string>()
  const [fileName, setFileName] = useState('')
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  function applyFile(file?: File) {
    if (!file) {
      setPreview(undefined)
      setFileName('')
      onPreview?.(undefined)
      return
    }
    if (!file.type.startsWith('image/')) {
      notice('仅支持 JPG / PNG / WebP 格式图片', 'error')
      return
    }
    if (file.size > 11 * 1024 * 1024) {
      notice('图片需小于 11 MB', 'error')
      return
    }
    setFileName(`${file.name} (${(file.size / 1024).toFixed(0)} KB)`)
    const reader = new FileReader()
    reader.onload = () => {
      const url = String(reader.result)
      setPreview(url)
      onPreview?.(url)
    }
    reader.readAsDataURL(file)
  }

  function handleChange(e: ChangeEvent<HTMLInputElement>) {
    applyFile(e.target.files?.[0])
  }

  function handleDrop(e: DragEvent<HTMLLabelElement>) {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (!file) return
    if (!file.type.startsWith('image/')) {
      notice('仅支持 JPG / PNG / WebP 格式图片', 'error')
      return
    }
    if (inputRef.current) {
      const dt = new DataTransfer()
      dt.items.add(file)
      inputRef.current.files = dt.files
    }
    applyFile(file)
  }

  function clearImage(e: React.MouseEvent) {
    e.preventDefault()
    e.stopPropagation()
    if (inputRef.current) inputRef.current.value = ''
    applyFile(undefined)
  }

  return (
    <div className="upload-field">
      <span className="field-label">{label}</span>
      <label
        className={`upload-drop ${dragging ? 'dragging' : ''}`}
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        <input
          ref={inputRef}
          type="file"
          name="image"
          accept="image/jpeg,image/png,image/webp"
          onChange={handleChange}
        />
        {preview ? (
          <div className="upload-preview-row">
            <img src={preview} alt="图片预览" className="upload-thumb" />
            <div className="grow">
              <strong style={{ fontSize: 12.5 }}>{fileName}</strong>
            </div>
            <button
              type="button"
              className="icon-btn btn-sm"
              title="清除图片"
              aria-label="清除图片"
              onClick={clearImage}
            >
              <X />
            </button>
          </div>
        ) : (
          <div className="upload-placeholder">
            <ImagePlus />
            <strong style={{ fontSize: 12.5 }}>点击或拖入图片（JPG / PNG / WebP，≤ 11 MB）</strong>
          </div>
        )}
      </label>
    </div>
  )
}

export async function readImage(f: FormData, full = false) {
  const file = f.get('image')
  if (!(file instanceof File) || !file.size) return
  if (file.size > 11 * 1024 * 1024) throw Error('图片需小于 11 MB')
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(full ? String(reader.result) : String(reader.result).split(',')[1])
    reader.onerror = () => reject(Error('图片读取失败'))
    reader.readAsDataURL(file)
  })
}

export function DetectionList({
  detections,
  score,
  previewUrl,
}: {
  detections?: Detection[]
  score?: number
  previewUrl?: string
}) {
  const [imgSize, setImgSize] = useState<{ w: number; h: number }>()
  useEffect(() => {
    setImgSize(undefined)
  }, [previewUrl])
  const list = detections ?? []
  if (!list.length && score === undefined) return null

  return (
    <div className="result-block">
      <div className="result-block-head">
        <strong>检测结果</strong>
        {score !== undefined && <Badge tone="info">最高 {(score * 100).toFixed(1)}%</Badge>}
      </div>
      {previewUrl && (
        <div className="detect-canvas">
          <div className="detect-frame">
            <img
              src={previewUrl}
              alt="检测结果"
              onLoad={(e) =>
                setImgSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })
              }
            />
            {imgSize &&
              imgSize.w > 0 &&
              imgSize.h > 0 &&
              list.map((d, i) => {
                if (!d.box || d.box.length < 4) return null
                const [x1, y1, x2, y2] = d.box
                const left = Math.max(0, Math.min(100, (x1 / imgSize.w) * 100))
                const top = Math.max(0, Math.min(100, (y1 / imgSize.h) * 100))
                const width = Math.max(1.5, Math.min(100 - left, ((x2 - x1) / imgSize.w) * 100))
                const height = Math.max(1.5, Math.min(100 - top, ((y2 - y1) / imgSize.h) * 100))
                return (
                  <div
                    key={i}
                    className="detect-box"
                    style={{ left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%` }}
                  >
                    <span>
                      {d.label ?? 'target'} {d.score !== undefined ? `${(d.score * 100).toFixed(0)}%` : ''}
                    </span>
                  </div>
                )
              })}
          </div>
        </div>
      )}
      {list.length > 0 && (
        <div className="detect-bars">
          {list.map((d, i) => {
            const pct = Math.round((d.score ?? 0) * 1000) / 10
            return (
              <div className="detect-bar-row" key={i}>
                <span className="detect-label">{d.label ?? `目标 ${i + 1}`}</span>
                <div className="meter">
                  <div className="meter-fill" style={{ width: `${Math.min(100, Math.max(0, pct))}%` }} />
                </div>
                <span className="mono">{pct.toFixed(1)}%</span>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}

export function RunResultView({
  result,
  error,
  previewUrl,
}: {
  result?: PipelineRunResult
  error?: string
  previewUrl?: string
}) {
  const [selectedStepIdx, setSelectedStepIdx] = useState<number | null>(null)
  useEffect(() => {
    setSelectedStepIdx(null)
  }, [result])

  if (error) {
    return (
      <div className="inline-alert" role="alert">
        <AlertCircle />
        <span>{error}</span>
      </div>
    )
  }
  if (!result) return null

  const trace = Array.isArray(result.trace) ? result.trace : []
  const citations = Array.isArray(result.citations) ? result.citations : []
  const detections = Array.isArray(result.detections) ? result.detections : []
  const totalMs = trace.reduce((sum, t) => sum + (t.duration_ms ?? 0), 0)
  const inspectedStep = selectedStepIdx !== null ? trace[selectedStepIdx] : undefined

  return (
    <div className="result-panel">
      <div className="result-summary-bar">
        <div className="row">
          {result.filtered ? (
            <Badge tone="neutral">已过滤</Badge>
          ) : result.confirmed ? (
            <Badge tone="danger">
              <ShieldAlert /> 确认告警
            </Badge>
          ) : (
            <Badge tone="success">
              <CheckCircle2 /> 完成
            </Badge>
          )}
          {totalMs > 0 && <Badge tone="neutral">{totalMs} ms</Badge>}
        </div>
        {result.run_id && (
          <div className="row" style={{ gap: 4 }}>
            <code className="muted-code" title={result.run_id}>
              {result.run_id.slice(0, 12)}
            </code>
            <CopyButton text={result.run_id} label="" title="复制 Run ID" />
          </div>
        )}
      </div>

      {result.answer && (
        <div className="result-block result-answer">
          <div className="result-block-head">
            <strong>结论</strong>
            <CopyButton text={result.answer} />
          </div>
          <MarkdownView text={result.answer} />
        </div>
      )}

      {result.description && (
        <div className="result-block">
          <div className="result-block-head">
            <strong>视觉复核</strong>
            <Badge tone={result.confirmed ? 'danger' : 'neutral'}>
              {result.confirmed ? '确认异常' : '正常'}
            </Badge>
          </div>
          <p>{result.description}</p>
        </div>
      )}

      <DetectionList detections={detections} score={result.score} previewUrl={previewUrl} />

      {citations.length > 0 && (
        <div className="result-block">
          <div className="result-block-head">
            <strong>引用 ({citations.length})</strong>
          </div>
          <div className="citation-list">
            {citations.map((c, idx) => {
              const rel = formatRelevance(c.score)
              return (
                <div key={`${c.id}-${idx}`} className="citation-item">
                  <div className="row-between">
                    <strong>{c.title}</strong>
                    {rel && (
                      <span className="mono-pill" title={`混合检索综合相关度（RRF 原始分：${rel.raw}）`}>
                        {rel.pct}
                      </span>
                    )}
                  </div>
                  <p>{c.content}</p>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {trace.length > 0 && (
        <div className="result-block">
          <div className="result-block-head">
            <strong>轨迹 ({trace.length})</strong>
          </div>
          <div className="trace-strip">
            {trace.map((t, i) => {
              const meta = STEP_META[t.type as StepType]
              const Icon = meta?.icon ?? Play
              const active = selectedStepIdx === i
              return (
                <button
                  type="button"
                  key={`${t.id}-${i}`}
                  className="trace-chip"
                  style={
                    active
                      ? { borderColor: 'var(--accent)', background: 'var(--accent-soft)', color: 'var(--accent)' }
                      : undefined
                  }
                  onClick={() => setSelectedStepIdx(active ? null : i)}
                >
                  <Icon />
                  <span>{meta?.label ?? t.type}</span>
                  {t.duration_ms !== undefined && <span className="muted-code">{t.duration_ms}ms</span>}
                  {t.condition !== null && t.condition !== undefined && (
                    <Badge tone={t.condition ? 'success' : 'warning'}>
                      {t.condition ? '通过' : '拦截'}
                    </Badge>
                  )}
                </button>
              )
            })}
          </div>
          {inspectedStep?.output && <Json value={inspectedStep.output} />}
        </div>
      )}

      <Json value={result} collapsible />
    </div>
  )
}

export function isImeComposing(e: ReactKeyboardEvent) {
  return e.nativeEvent.isComposing || (e.nativeEvent as unknown as { keyCode?: number }).keyCode === 229
}
