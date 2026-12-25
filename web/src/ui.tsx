import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type ReactNode,
} from 'react'
import {
  AlertCircle,
  BrainCircuit,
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
  Play,
  ScanLine,
  Search,
  ShieldAlert,
  Trash2,
  Webhook,
  X,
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

export type Toast = { message: string; tone?: 'info' | 'success' | 'error' }
export type ThemePref = 'system' | 'light' | 'dark'

export const Console = createContext<{
  data: Data
  refresh: () => void
  notice: (message: string, tone?: Toast['tone']) => void
  live: 'connected' | 'connecting' | 'reconnecting'
  navigate: (hash: string) => void
  theme: ThemePref
  setTheme: (pref: ThemePref) => void
  openSpotlight: () => void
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

export function Modal({
  title,
  subtitle,
  close,
  size = 'md',
  children,
}: {
  title: string
  subtitle?: string
  close: () => void
  size?: 'sm' | 'md' | 'lg'
  children: ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current
    if (dialog && !dialog.open) dialog.showModal()
  }, [])
  return (
    <dialog
      aria-label={title}
      ref={ref}
      className={`modal modal-${size}`}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div className="modal-head">
        <div>
          <h2>{title}</h2>
          {subtitle && <small>{subtitle}</small>}
        </div>
        <button type="button" className="icon-btn" aria-label="关闭" onClick={close}>
          <X />
        </button>
      </div>
      <div className="modal-body">{children}</div>
    </dialog>
  )
}

export function Drawer({
  title,
  subtitle,
  close,
  children,
}: {
  title: string
  subtitle?: string
  close: () => void
  children: ReactNode
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') close()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [close])

  return (
    <div
      className="drawer-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) close()
      }}
    >
      <aside className="drawer-panel" aria-label={title}>
        <div className="modal-head">
          <div>
            <h2>{title}</h2>
            {subtitle && <small>{subtitle}</small>}
          </div>
          <button type="button" className="icon-btn" aria-label="关闭" onClick={close}>
            <X />
          </button>
        </div>
        <div className="drawer-body">{children}</div>
      </aside>
    </div>
  )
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
  const [query, setQuery] = useState('')
  const [idx, setIdx] = useState(0)

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return actions.slice(0, 12)
    return actions
      .filter((a) => `${a.label} ${a.meta ?? ''} ${a.keywords ?? ''}`.toLowerCase().includes(q))
      .slice(0, 14)
  }, [actions, query])

  const activeIdx = Math.min(idx, Math.max(0, filtered.length - 1))

  return (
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
}

export function Action({
  run,
  children,
  variant = 'default',
  size = 'md',
  disabled = false,
  title,
}: {
  run: () => Promise<unknown>
  children: ReactNode
  variant?: 'default' | 'primary' | 'danger' | 'ghost'
  size?: 'sm' | 'md'
  disabled?: boolean
  title?: string
}) {
  const { notice } = useConsole()
  const [pending, setPending] = useState(false)
  async function act() {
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
  children,
}: {
  submit: (form: FormData) => Promise<void>
  label: string
  cancel?: () => void
  children: ReactNode
}) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  return (
    <form
      className="form-stack"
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
        <div className="inline-alert" role="alert">
          <AlertCircle />
          <span>{error}</span>
        </div>
      )}
      <div className="form-actions">
        {cancel && (
          <button type="button" onClick={cancel} disabled={pending}>
            取消
          </button>
        )}
        <button type="submit" className="primary" disabled={pending}>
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
  size = 'sm',
}: {
  kind: keyof Resources
  item: Entity
  done?: () => void
  disabled?: boolean
  title?: string
  size?: 'sm' | 'md'
}) {
  const { refresh, notice } = useConsole()
  const [open, setOpen] = useState(false)
  const [pending, setPending] = useState(false)
  return (
    <>
      <button
        type="button"
        className={`icon-btn danger-ghost ${size === 'sm' ? 'btn-sm' : ''}`}
        disabled={disabled}
        title={title ?? '删除'}
        aria-label={'删除 ' + item.name}
        onClick={() => setOpen(true)}
      >
        <Trash2 />
      </button>
      {open && (
        <Modal title="确认删除" size="sm" close={() => !pending && setOpen(false)}>
          <p className="confirm-text">
            删除 <strong>{item.name}</strong>（<code>{item.id}</code>）？
          </p>
          <div className="form-actions">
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
              删除
            </button>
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
}: {
  item?: Entity
  defaults?: Partial<Entity>
  idPlaceholder?: string
}) {
  return (
    <div className="pair">
      <label>
        <span>名称</span>
        <input
          name="name"
          required
          defaultValue={item?.name ?? defaults?.name}
          placeholder="输入名称"
        />
      </label>
      <label>
        <span>ID</span>
        <input
          name="id"
          readOnly={!!item}
          pattern="[a-zA-Z0-9_.\-]+"
          maxLength={128}
          defaultValue={item?.id ?? defaults?.id}
          placeholder={idPlaceholder}
        />
      </label>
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

export function CopyButton({ text, label = '复制' }: { text: string; label?: string }) {
  const { notice } = useConsole()
  return (
    <button
      type="button"
      className="btn-sm ghost"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text)
          notice('已复制', 'success')
        } catch {
          notice('复制失败', 'error')
        }
      }}
    >
      <Copy />
      {label}
    </button>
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
  if (!collapsible) return <pre className="code-block">{JSON.stringify(value, null, 2)}</pre>
  return (
    <div className="json-toggle">
      <button type="button" className="ghost btn-sm" onClick={() => setOpen((v) => !v)}>
        {open ? <ChevronDown /> : <ChevronRight />}
        {label}
      </button>
      {open && <pre className="code-block">{JSON.stringify(value, null, 2)}</pre>}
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
    if (!file || !file.type.startsWith('image/')) return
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
            <strong style={{ fontSize: 12.5 }}>点击或拖入图片</strong>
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
        {result.run_id && <code className="muted-code">{result.run_id.slice(0, 12)}</code>}
      </div>

      {result.answer && (
        <div className="result-block result-answer">
          <div className="result-block-head">
            <strong>结论</strong>
            <CopyButton text={result.answer} />
          </div>
          <p className="whitespace-pre-wrap">{result.answer}</p>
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
                      <span className="mono-pill" title={`RRF ${rel.raw}`}>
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
