import {
  createContext,
  useContext,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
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

export const Console = createContext<{
  data: Data
  refresh: () => void
  notice: (message: string, tone?: Toast['tone']) => void
  live: 'connected' | 'connecting' | 'reconnecting'
  navigate: (hash: string) => void
}>(null!)

export const useConsole = () => useContext(Console)

export function isWorkerOnline(n: Worker) {
  const now = Date.now() / 1000
  return now - n.seen <= 20 && (n.disabled_until ?? 0) <= now
}

export const STEP_META: Record<
  StepType,
  {
    label: string
    desc: string
    group: 'trigger' | 'vision' | 'logic' | 'ai' | 'action'
    accent: string
    tint: string
    icon: typeof Play
  }
> = {
  input: {
    label: '流程入口',
    desc: '接收文本问题、图像或视频抓帧',
    group: 'trigger',
    accent: '#1D4ED8',
    tint: '#EFF6FF',
    icon: Play,
  },
  algorithm: {
    label: '算法检测',
    desc: '调用视觉模型、插件或 HTTP 检测器',
    group: 'vision',
    accent: '#0284C7',
    tint: '#F0F9FF',
    icon: ScanLine,
  },
  roi_crop: {
    label: '目标裁剪',
    desc: '按首个检测框裁切 ROI 区域供复核',
    group: 'vision',
    accent: '#0369A1',
    tint: '#F0F9FF',
    icon: Crop,
  },
  condition: {
    label: '条件分支',
    desc: '按置信度或复核结论决定后续走向',
    group: 'logic',
    accent: '#D97706',
    tint: '#FFFBEB',
    icon: GitBranch,
  },
  kb_retrieve: {
    label: '知识检索',
    desc: '混合检索 SOP 文档并注入参考上下文',
    group: 'ai',
    accent: '#0D9488',
    tint: '#F0FDFA',
    icon: Database,
  },
  vlm_analyze: {
    label: '视觉复核',
    desc: '多模态大模型研判画面并输出确认结论',
    group: 'ai',
    accent: '#4F46E5',
    tint: '#EEF2FF',
    icon: Eye,
  },
  llm_reason: {
    label: '大模型总结',
    desc: '结合检测结果与知识片段生成处置建议',
    group: 'ai',
    accent: '#6366F1',
    tint: '#EEF2FF',
    icon: BrainCircuit,
  },
  webhook_push: {
    label: '回调推送',
    desc: '签名推送至业务系统、钉钉、飞书或企微',
    group: 'action',
    accent: '#059669',
    tint: '#ECFDF5',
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
  'job.completed': { label: '异步任务完成', tone: 'success' },
  'webhook.test': { label: '回调测试', tone: 'info' },
}

export const ENGINE_LABEL: Record<string, string> = {
  openai: 'OpenAI 兼容',
  anthropic: 'Anthropic',
  vllm: 'vLLM 本地服务',
  onnx: 'ONNX Runtime',
  ultralytics: 'Ultralytics YOLO',
  plugin: 'Worker 插件',
  http: 'HTTP 远程接口',
  mock: '内置演示',
}

export const MODEL_TYPE_LABEL: Record<string, string> = {
  llm: '语言模型 LLM',
  vlm: '多模态 VLM',
  cv: '视觉权重 CV',
  embedding: '向量嵌入',
}

export const WEBHOOK_FORMAT_LABEL: Record<string, string> = {
  json: '通用 JSON（含签名）',
  dingtalk: '钉钉机器人',
  feishu: '飞书机器人',
  wecom: '企业微信机器人',
}

export const SCOPE_META: Record<string, { label: string; desc: string }> = {
  chat: { label: '对话推理', desc: '/v1/chat/completions 与 /v1/messages' },
  embed: { label: '向量嵌入', desc: '/v1/embeddings' },
  kb: { label: '知识检索', desc: '/open/v1/kb/{id}/search' },
  infer: { label: '算法调用', desc: '/open/v1/algorithms/{id}/infer' },
  run: { label: '流程同步运行', desc: '/open/v1/pipelines/{id}/run' },
  jobs: { label: '异步任务', desc: '/open/v1/jobs 提交与查询' },
}

export function eventLabel(name: string) {
  return EVENT_META[name] ?? { label: name, tone: 'neutral' as const }
}

export function relativeTime(sec: number) {
  if (!sec) return '—'
  const diff = Math.max(0, Math.floor(Date.now() / 1000 - sec))
  if (diff < 5) return '刚刚'
  if (diff < 60) return `${diff} 秒前`
  if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`
  if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`
  return time(sec)
}

export function Badge({
  children,
  tone = 'neutral',
}: {
  children: ReactNode
  tone?: 'neutral' | 'info' | 'success' | 'warning' | 'danger' | 'indigo'
}) {
  return <span className={`badge badge-${tone}`}>{children}</span>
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
  const cls = [
    variant !== 'default' ? variant : '',
    size === 'sm' ? 'btn-sm' : '',
  ]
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
        title={title ?? '删除 ' + item.name}
        aria-label={'删除 ' + item.name}
        onClick={() => setOpen(true)}
      >
        <Trash2 />
      </button>
      {open && (
        <Modal title="确认删除" size="sm" close={() => !pending && setOpen(false)}>
          <p className="confirm-text">
            确定删除 <strong>{item.name}</strong>（<code>{item.id}</code>）？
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
              确认删除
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

export function Identity({ item, idPlaceholder = '留空自动生成' }: { item?: Entity; idPlaceholder?: string }) {
  return (
    <div className="pair">
      <label>
        <span>显示名称</span>
        <input name="name" required defaultValue={item?.name} placeholder="如：厂区周界检测" />
      </label>
      <label>
        <span>唯一标识 ID</span>
        <input
          name="id"
          readOnly={!!item}
          pattern="[a-zA-Z0-9_.\-]+"
          maxLength={128}
          defaultValue={item?.id}
          placeholder={idPlaceholder}
        />
      </label>
    </div>
  )
}

export function identity(f: FormData, items: Entity[], editing?: Entity) {
  const name = str(f, 'name')
  const id = str(f, 'id')
  if (!name) throw Error('请输入显示名称')
  if (!editing && id && items.some((i) => i.id === id)) throw Error('该标识 ID 已存在，请换一个')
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
      className="btn-sm"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text)
          notice('已复制到剪贴板', 'success')
        } catch {
          notice('复制失败，请手动选择复制', 'error')
        }
      }}
    >
      <Copy />
      {label}
    </button>
  )
}

export function Json({ value, collapsible = false, label = '查看原始 JSON' }: { value: unknown; collapsible?: boolean; label?: string }) {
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
  label = '上传测试图片（可选）',
  onPreview,
}: {
  label?: string
  onPreview?: (dataUrl: string | undefined) => void
}) {
  const [preview, setPreview] = useState<string>()
  const [fileName, setFileName] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)

  function handleChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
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

  return (
    <div className="upload-field">
      <span className="field-label">{label}</span>
      <label className="upload-drop">
        <input
          ref={inputRef}
          type="file"
          name="image"
          accept="image/jpeg,image/png,image/webp"
          onChange={handleChange}
        />
        {preview ? (
          <div className="upload-preview-row">
            <img src={preview} alt="已选图片预览" className="upload-thumb" />
            <div className="grow">
              <strong>{fileName}</strong>
              <small>点击重新选择</small>
            </div>
          </div>
        ) : (
          <div className="upload-placeholder">
            <ImagePlus />
            <div>
              <strong>选择图片</strong>
              <small>JPG / PNG / WebP</small>
            </div>
          </div>
        )}
      </label>
    </div>
  )
}

export async function readImage(f: FormData, full = false) {
  const file = f.get('image')
  if (!(file instanceof File) || !file.size) return
  if (file.size > 11 * 1024 * 1024) throw Error('请选择小于 11 MB 的图片')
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
  const list = detections ?? []
  if (!list.length && score === undefined) return null

  return (
    <div className="result-block">
      <div className="result-block-head">
        <strong>视觉检测结果</strong>
        {score !== undefined && <Badge tone="info">最高置信度 {(score * 100).toFixed(1)}%</Badge>}
      </div>
      {previewUrl && (
        <div className="detect-canvas">
          <img
            src={previewUrl}
            alt="检测结果预览"
            onLoad={(e) =>
              setImgSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })
            }
          />
          {imgSize &&
            list.map((d, i) => {
              if (!d.box || d.box.length < 4) return null
              const [x1, y1, x2, y2] = d.box
              const left = Math.max(0, Math.min(100, (x1 / imgSize.w) * 100))
              const top = Math.max(0, Math.min(100, (y1 / imgSize.h) * 100))
              const width = Math.max(2, Math.min(100 - left, ((x2 - x1) / imgSize.w) * 100))
              const height = Math.max(2, Math.min(100 - top, ((y2 - y1) / imgSize.h) * 100))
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
      )}
      {list.length > 0 && (
        <div className="detect-bars">
          {list.map((d, i) => {
            const pct = Math.round(((d.score ?? 0) * 1000)) / 10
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
  if (error) {
    return (
      <div className="inline-alert" role="alert">
        <AlertCircle />
        <span>执行失败：{error}</span>
      </div>
    )
  }
  if (!result) return null

  const trace = Array.isArray(result.trace) ? result.trace : []
  const citations = Array.isArray(result.citations) ? result.citations : []
  const detections = Array.isArray(result.detections) ? result.detections : []

  return (
    <div className="result-panel">
      <div className="result-summary-bar">
        {result.filtered ? (
          <Badge tone="neutral">规则已过滤（未触发告警）</Badge>
        ) : result.confirmed ? (
          <Badge tone="danger">
            <ShieldAlert /> 已确认告警
          </Badge>
        ) : (
          <Badge tone="success">
            <CheckCircle2 /> 执行完成
          </Badge>
        )}
        {result.run_id && <code className="muted-code">运行 ID: {result.run_id.slice(0, 12)}</code>}
      </div>

      {result.answer && (
        <div className="result-block result-answer">
          <div className="result-block-head">
            <strong>大模型总结与建议</strong>
            <CopyButton text={result.answer} label="复制结论" />
          </div>
          <p className="whitespace-pre-wrap">{result.answer}</p>
        </div>
      )}

      {result.description && (
        <div className="result-block">
          <div className="result-block-head">
            <strong>视觉复核结论</strong>
            <Badge tone={result.confirmed ? 'danger' : 'neutral'}>
              {result.confirmed ? '确认异常' : '未确认异常'}
            </Badge>
          </div>
          <p>{result.description}</p>
        </div>
      )}

      <DetectionList detections={detections} score={result.score} previewUrl={previewUrl} />

      {citations.length > 0 && (
        <div className="result-block">
          <div className="result-block-head">
            <strong>命中知识片段 ({citations.length})</strong>
          </div>
          <div className="citation-list">
            {citations.map((c, idx) => (
              <div key={`${c.id}-${idx}`} className="citation-item">
                <div className="row-between">
                  <strong>{c.title}</strong>
                  {c.score !== undefined && (
                    <span className="mono-pill">相关度 {(c.score * 100).toFixed(1)}%</span>
                  )}
                </div>
                <p>{c.content}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {trace.length > 0 && (
        <div className="result-block">
          <div className="result-block-head">
            <strong>节点执行轨迹 ({trace.length} 步)</strong>
          </div>
          <div className="trace-strip">
            {trace.map((t, i) => {
              const meta = STEP_META[t.type as StepType]
              const Icon = meta?.icon ?? Play
              return (
                <div key={`${t.id}-${i}`} className="trace-chip">
                  <span
                    className="trace-dot"
                    style={{ background: meta?.tint ?? '#EFF6FF', color: meta?.accent ?? '#1D4ED8' }}
                  >
                    <Icon />
                  </span>
                  <span>{meta?.label ?? t.type}</span>
                  {t.condition !== null && t.condition !== undefined && (
                    <Badge tone={t.condition ? 'success' : 'warning'}>
                      {t.condition ? '通过' : '拦截'}
                    </Badge>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      <Json value={result} collapsible />
    </div>
  )
}
