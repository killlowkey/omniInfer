import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  AlertTriangle,
  Ban,
  Boxes,
  Check,
  Code2,
  Copy,
  Cpu,
  Eye,
  FileUp,
  Filter,
  FlaskConical,
  HardDrive,
  Image as ImageIcon,
  Layers,
  LayoutGrid,
  List,
  LoaderCircle,
  MessageSquare,
  Pencil,
  Play,
  Plus,
  Power,
  RefreshCcw,
  RotateCcw,
  ScanLine,
  Search,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react'
import {
  deleteWeight,
  fetchSampleAsBase64,
  getEngines,
  getSampleManifest,
  listPlugins,
  listWeights,
  remove,
  request,
  save,
  setModelDisabled,
  streamChat,
  uploadWeight,
  type Algorithm,
  type ChatTurn,
  type Data,
  type Detection,
  type EngineDescriptor,
  type Model,
  type PluginInfo,
  type PluginParamSpec,
  type SampleImage,
  type WeightFile,
} from './api'
import {
  Action,
  Badge,
  CopyButton,
  copyText,
  csv,
  DetectionList,
  DropdownMenu,
  Empty,
  ENGINE_LABEL,
  Form,
  identity,
  Identity,
  ImageLightbox,
  Json,
  MarkdownView,
  MediaDropzone,
  Modal,
  MODEL_TYPE_LABEL,
  NumberInput,
  Options,
  SearchInput,
  useConsole,
  type DropdownItem,
} from './ui'
import { defaultModelForEngine, EngineMatrix, PluginStudio, resolvePluginMeta } from './EnginesAndPlugins'
import { Pagination, usePagination } from './Pagination'

type Kind = 'models' | 'algorithms'
type Item = Model | Algorithm
type Prefill = Partial<Model> & Partial<Algorithm>
type ViewMode = 'grid' | 'list'
type StatusFilter = 'all' | 'enabled' | 'deployed' | 'disabled'

type ExtendedParamSpec = PluginParamSpec & {
  options?: unknown[]
  enum?: unknown[]
  min?: number
  max?: number
  step?: number
}

const cvEngines = [
  'onnx',
  'ultralytics',
  'tensorrt',
  'openvino',
  'opencv_dnn',
  'pytorch',
  'paddle',
  'ascend_cann',
  'mindspore',
  'rknn',
  'sophgo',
  'cambricon',
  'horizon_bpu',
  'musa',
  'metax',
  'hygon_dcu',
]

const llmEngines = [
  'local_vision',
  'deepseek',
  'dashscope',
  'zhipu',
  'volcengine',
  'moonshot',
  'siliconflow',
  'spark',
  'mindie',
  'vllm',
  'sglang',
  'lmdeploy',
  'ollama',
  'xinference',
  'tensorrt_llm',
  'llama_cpp',
  'openai',
  'anthropic',
]

const WEIGHT_ACCEPT = '.onnx,.pt,.pth,.engine,.plan,.om,.rknn,.bmodel,.mindir,.ms,.xml,.pdmodel,.bin,.mm'

const PLAINTEXT_KEY_WARNING = '此处填写环境变量名（如 OPENAI_API_KEY），切勿粘贴明文 API Key'

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${bytes} B`
}

function formatSpeed(bps: number): string {
  if (!Number.isFinite(bps) || bps <= 0) return '计算中…'
  return `${formatSize(bps)}/s`
}

function formatDuration(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`
  return `${Math.round(ms)} ms`
}

function fileBaseName(path?: string): string {
  if (!path) return ''
  const parts = path.split(/[/\\]/)
  return parts[parts.length - 1] || path
}

function getKeyEnvError(raw: string): string | null {
  const v = raw.trim()
  if (!v) return null
  const looksLikeSecret =
    /^(sk-|bearer\s+|ak-|pk-|ghp_|gho_|xox[baprs]-|aiza|ms-|eyj)/i.test(v) ||
    v.includes(':') ||
    /\s/.test(v) ||
    (v.length > 40 && !v.includes('_'))
  if (looksLikeSecret) return PLAINTEXT_KEY_WARNING
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(v)) {
    if (v.includes('-') || v.includes('.') || (v.length >= 24 && !v.includes('_'))) {
      return PLAINTEXT_KEY_WARNING
    }
    return '环境变量名仅支持英文字母、数字和下划线，且需以字母或下划线开头（如 OPENAI_API_KEY）'
  }
  return null
}

function defaultKeyEnvForEngine(engineId: string, desc?: EngineDescriptor): string {
  if (desc?.default_key_env) return desc.default_key_env
  if (engineId === 'anthropic') return 'ANTHROPIC_API_KEY'
  if (engineId === 'deepseek') return 'DEEPSEEK_API_KEY'
  if (engineId === 'dashscope') return 'DASHSCOPE_API_KEY'
  if (engineId === 'zhipu') return 'ZHIPU_API_KEY'
  if (engineId === 'moonshot') return 'MOONSHOT_API_KEY'
  if (engineId === 'volcengine') return 'ARK_API_KEY'
  if (engineId === 'siliconflow') return 'SILICONFLOW_API_KEY'
  if (engineId === 'spark') return 'SPARK_API_KEY'
  if (engineId === 'openai') return 'OPENAI_API_KEY'
  return ''
}

function matchesWeightRef(path: string | undefined, w: WeightFile): boolean {
  if (!path) return false
  const norm = path.replace(/\\/g, '/').trim()
  const wPath = w.path.replace(/\\/g, '/').trim()
  return norm === wPath || norm === w.name || norm.endsWith(`/${w.name}`)
}

function scanModelReferences(data: Data, modelId: string) {
  const pipelines = data.pipelines.filter((p) => p.nodes.some((n) => n.model === modelId))
  const streams = data.streams.filter((s) => s.vlm_review?.model === modelId)
  const fallbacks = data.models.filter((m) => m.id !== modelId && m.fallback_id === modelId)
  const kbs = data['knowledge-bases'].filter((kb) => kb.embedding_model === modelId)
  const impacts: string[] = [
    ...pipelines.map((p) => `编排流程「${p.name}」(${p.id})`),
    ...streams.map((s) => `视频流「${s.name}」(${s.id})${s.running ? ' · 运行中' : ''}`),
    ...fallbacks.map((m) => `模型备用回退「${m.name}」(${m.id})`),
    ...kbs.map((kb) => `知识库「${kb.name}」(${kb.id})`),
  ]
  return {
    pipelineCount: pipelines.length,
    streamCount: streams.length,
    impacts,
  }
}

function scanAlgorithmReferences(data: Data, algId: string) {
  const pipelines = data.pipelines.filter((p) => p.nodes.some((n) => n.algorithm_id === algId))
  const streams = data.streams.filter((s) => s.algorithm_id === algId)
  const impacts: string[] = [
    ...pipelines.map((p) => `编排流程「${p.name}」(${p.id})`),
    ...streams.map((s) => `视频流「${s.name}」(${s.id})${s.running ? ' · 运行中' : ''}`),
  ]
  return {
    pipelineCount: pipelines.length,
    streamCount: streams.length,
    impacts,
  }
}

function getCardAccent(kind: Kind, item: Item): { icon: typeof Sparkles; bg: string; color: string } {
  const m = item as Model
  if (kind === 'algorithms' || m.type === 'cv' || cvEngines.includes(item.engine)) {
    return { icon: ScanLine, bg: 'rgba(6, 182, 212, 0.12)', color: '#0891b2' }
  }
  if (m.type === 'vlm') {
    return { icon: Eye, bg: 'rgba(91, 80, 236, 0.12)', color: '#5b50ec' }
  }
  if (m.type === 'embedding') {
    return { icon: Layers, bg: 'rgba(13, 148, 136, 0.12)', color: '#0d9488' }
  }
  return { icon: MessageSquare, bg: 'rgba(61, 90, 254, 0.11)', color: '#3d5afe' }
}

function describeItem(kind: Kind, item: Item): string {
  const m = item as Model
  const a = item as Algorithm
  if (kind === 'models') {
    const parts: string[] = []
    if (m.model) parts.push(`映射模型 ${m.model}`)
    if (m.path) parts.push(`权重 ${m.path}`)
    if (m.base_url) parts.push(m.base_url)
    if (m.fallback_id) parts.push(`备用回退 ${m.fallback_id}`)
    if (parts.length) return parts.join(' · ')
    if (m.type === 'vlm') return '支持图像与文本联合理解的多模态推理模型，可直接用于对话与流程视觉复核。'
    if (m.type === 'embedding') return '用于文档切片向量化与知识库语义检索的嵌入模型。'
    if (m.type === 'cv') return '本地视觉目标检测与推理模型，支持节点部署与视频流实时分析。'
    return '通用大语言推理模型，兼容 OpenAI / Anthropic 接口并支持流程编排调用。'
  }
  const parts: string[] = []
  if (a.plugin) {
    const pm = resolvePluginMeta(a.plugin)
    parts.push(`${pm.title}（${a.plugin}）`)
  }
  if (a.path) parts.push(`权重 ${a.path}`)
  if (a.url) parts.push(a.url)
  if (a.labels?.length) parts.push(`标签 ${a.labels.slice(0, 4).join('、')}`)
  if (parts.length) return parts.join(' · ')
  return '面向实时视频流与图像目标检测的推理算法，支持置信度阈值调节与自动标注。'
}

function CopyIdMini({ text }: { text: string }) {
  const { notice } = useConsole()
  const [copied, setCopied] = useState(false)
  const timerRef = useRef<number | undefined>(undefined)

  useEffect(() => () => clearTimeout(timerRef.current), [])

  return (
    <button
      type="button"
      className="mkt-copy-mini"
      title={`复制 ID：${text}`}
      aria-label={`复制 ${text}`}
      onClick={async (e) => {
        e.stopPropagation()
        const ok = await copyText(text)
        if (ok) {
          setCopied(true)
          clearTimeout(timerRef.current)
          timerRef.current = window.setTimeout(() => setCopied(false), 1400)
          notice(`已复制 ${text}`, 'success')
        } else {
          notice('复制失败，请手动复制', 'error')
        }
      }}
    >
      {copied ? <Check style={{ color: 'var(--ok-dot)' }} /> : <Copy />}
    </button>
  )
}

function WeightsModal({ close }: { close: () => void }) {
  const { data, notice, confirm } = useConsole()
  const [weights, setWeights] = useState<WeightFile[]>([])
  const [loading, setLoading] = useState(true)
  const [deletingName, setDeletingName] = useState('')
  const [uploadProgress, setUploadProgress] = useState<{
    fileName: string
    pct: number
    loaded: number
    total: number
    speedBps: number
  } | null>(null)
  const uploadCtrlRef = useRef<AbortController | null>(null)
  const uploadStartRef = useRef<number>(0)
  const fileRef = useRef<HTMLInputElement>(null)

  const uploading = uploadProgress !== null

  const load = useCallback(async () => {
    setLoading(true)
    try {
      setWeights(await listWeights())
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setLoading(false)
    }
  }, [notice])

  useEffect(() => {
    void load()
    return () => {
      uploadCtrlRef.current?.abort()
    }
  }, [load])

  async function onPick(file?: File) {
    if (!file || uploading) return
    const ctrl = new AbortController()
    uploadCtrlRef.current = ctrl
    uploadStartRef.current = performance.now()
    setUploadProgress({
      fileName: file.name,
      pct: 0,
      loaded: 0,
      total: file.size,
      speedBps: 0,
    })
    try {
      const saved = await uploadWeight(file, {
        signal: ctrl.signal,
        onProgress: (pct, loaded, total) => {
          const elapsedSec = Math.max(0.1, (performance.now() - uploadStartRef.current) / 1000)
          setUploadProgress({
            fileName: file.name,
            pct,
            loaded,
            total,
            speedBps: loaded / elapsedSec,
          })
        },
      })
      notice(`已上传 ${saved.name}`, 'success')
      await load()
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') {
        notice(`已取消上传 ${file.name}`, 'info')
      } else {
        notice(e instanceof Error ? e.message : String(e), 'error')
      }
    } finally {
      uploadCtrlRef.current = null
      setUploadProgress(null)
    }
  }

  async function handleDeleteWeight(w: WeightFile) {
    const refModels = data.models.filter((m) => matchesWeightRef(m.path, w))
    const refAlgs = data.algorithms.filter((a) => matchesWeightRef(a.path, w))
    const impacts: string[] = [
      ...refModels.map(
        (m) => `模型「${m.name}」(${m.id})${m.deployed_on ? ` · 已部署在 ${m.deployed_on}` : ''}`,
      ),
      ...refAlgs.map((a) => `算法「${a.name}」(${a.id})`),
    ]
    const ok = await confirm({
      title: `删除权重文件「${w.name}」`,
      message:
        impacts.length > 0
          ? `该权重文件（${formatSize(w.size)}）正被 ${impacts.length} 项模型或算法引用，删除后相关推理服务将无法加载该权重。确认要永久删除吗？`
          : `确定要永久删除权重文件「${w.name}」（${formatSize(w.size)}）吗？此操作无法撤销。`,
      impacts: impacts.length > 0 ? impacts : undefined,
      tone: 'danger',
      confirmText: '确认删除',
      cancelText: '取消',
    })
    if (!ok) return
    setDeletingName(w.name)
    try {
      await deleteWeight(w.name)
      notice(`已删除 ${w.name}`, 'success')
      await load()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setDeletingName('')
    }
  }

  return (
    <Modal
      title="权重管理"
      subtitle="支持 ONNX / PyTorch / TensorRT / 昇腾 / RKNN 等主流视觉权重格式"
      size="lg"
      close={close}
      beforeClose={() => {
        if (uploading) {
          notice('权重文件正在上传中，请等待完成或先点击“取消上传”', 'info')
          return false
        }
        return true
      }}
    >
      <div className="stack-sm">
        <div className="row-between">
          <small>{weights.length} 个权重文件</small>
          <div className="row">
            <input
              ref={fileRef}
              type="file"
              accept={WEIGHT_ACCEPT}
              style={{ display: 'none' }}
              onChange={(e) => {
                void onPick(e.target.files?.[0])
                e.target.value = ''
              }}
            />
            <button
              type="button"
              className="primary btn-sm"
              disabled={uploading}
              onClick={() => fileRef.current?.click()}
            >
              {uploading ? <LoaderCircle className="animate-spin" /> : <FileUp />}
              {uploading ? '上传中…' : '上传权重'}
            </button>
          </div>
        </div>

        {uploadProgress && (
          <div className="upload-progress">
            <div className="row-between" style={{ gap: 8 }}>
              <div className="row" style={{ gap: 8, minWidth: 0 }}>
                <LoaderCircle className="animate-spin" style={{ width: 14, height: 14, color: 'var(--accent)', flexShrink: 0 }} />
                <strong
                  style={{
                    fontSize: 12.5,
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                  }}
                >
                  正在上传：{uploadProgress.fileName}
                </strong>
                <Badge tone="info">{uploadProgress.pct}%</Badge>
              </div>
              <button
                type="button"
                className="danger-ghost btn-sm"
                onClick={() => uploadCtrlRef.current?.abort()}
              >
                <X />
                取消上传
              </button>
            </div>
            <div className="upload-progress-track">
              <div className="upload-progress-fill" style={{ width: `${uploadProgress.pct}%` }} />
            </div>
            <div className="row-between">
              <small className="mono">
                {formatSize(uploadProgress.loaded)} / {formatSize(uploadProgress.total)}
              </small>
              <small className="mono">{formatSpeed(uploadProgress.speedBps)}</small>
            </div>
          </div>
        )}

        {loading ? (
          <Empty title="读取权重列表中…" />
        ) : weights.length ? (
          <div className="surface surface-tight">
            {weights.map((w) => {
              const refCount =
                data.models.filter((m) => matchesWeightRef(m.path, w)).length +
                data.algorithms.filter((a) => matchesWeightRef(a.path, w)).length
              return (
                <div className="list-row" key={w.name}>
                  <span className="glyph">
                    <HardDrive />
                  </span>
                  <div className="grow">
                    <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                      <strong>{w.name}</strong>
                      <Badge tone="info">{w.format.toUpperCase()}</Badge>
                      {refCount > 0 && <Badge tone="success">被 {refCount} 项引用</Badge>}
                      <span className="mono-pill">{w.path}</span>
                    </div>
                    <small>{formatSize(w.size)}</small>
                  </div>
                  <div className="row">
                    <CopyButton text={w.path} label="路径" />
                    <button
                      type="button"
                      className="icon-btn danger-ghost btn-sm"
                      title="删除权重"
                      aria-label={`删除 ${w.name}`}
                      disabled={uploading || deletingName === w.name}
                      onClick={() => void handleDeleteWeight(w)}
                    >
                      {deletingName === w.name ? (
                        <LoaderCircle className="animate-spin" />
                      ) : (
                        <Trash2 />
                      )}
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        ) : (
          <Empty title="暂无权重文件" description="点击右上角“上传权重”导入本地视觉模型权重文件" />
        )}
      </div>
    </Modal>
  )
}

function buildInitialPluginParams(
  schema: Record<string, PluginParamSpec> | undefined,
  existing?: Record<string, unknown>,
): Record<string, unknown> {
  const next: Record<string, unknown> = {}
  if (schema) {
    for (const [k, spec] of Object.entries(schema)) {
      if (existing && k in existing) {
        next[k] = existing[k]
      } else if (spec.default !== undefined) {
        next[k] = spec.default
      }
    }
  }
  if (existing) {
    for (const [k, v] of Object.entries(existing)) {
      if (!(k in next)) next[k] = v
    }
  }
  return next
}

function Editor({
  kind,
  item,
  prefill,
  onSaved,
  close,
}: {
  kind: Kind
  item?: Item
  prefill?: Prefill
  onSaved?: (savedKind: Kind, savedName: string) => void
  close: () => void
}) {
  const { data, notice, refresh, confirm } = useConsole()
  const isModel = kind === 'models'
  const initial = (item ?? prefill) as Prefill | undefined
  const m = initial as Partial<Model> | undefined
  const a = initial as Partial<Algorithm> | undefined
  const existingAlgo = !isModel ? (item as Algorithm | undefined) : undefined

  const initialEngine = initial?.engine ?? (isModel ? 'ollama' : 'onnx')
  const [engine, setEngine] = useState<string>(initialEngine)
  const [modelType, setModelType] = useState<NonNullable<Model['type']>>(
    m?.type ?? (cvEngines.includes(initialEngine) ? 'cv' : initialEngine === 'ollama' || initialEngine === 'local_vision' ? 'vlm' : 'llm'),
  )
  const [modelId, setModelId] = useState<string>(
    m?.model ?? (!item && !prefill && isModel && !cvEngines.includes(initialEngine) ? (defaultModelForEngine(initialEngine) ?? '') : ''),
  )
  const [baseUrl, setBaseUrl] = useState<string>(m?.base_url ?? '')
  const [keyEnv, setKeyEnv] = useState<string>(m?.key_env ?? '')
  const [fallbackId, setFallbackId] = useState<string>(m?.fallback_id ?? '')
  const [disabledFlag, setDisabledFlag] = useState<boolean>(Boolean(m?.disabled))

  // Track whether the user manually edited fields so switching engine auto-syncs untouched ones
  const touchedRef = useRef({
    type: Boolean(item && m?.type),
    model: Boolean(item && m?.model),
    base_url: Boolean(item && m?.base_url),
    key_env: Boolean(item && m?.key_env),
    device: Boolean(item && initial?.device),
  })

  const [enginesInfo, setEnginesInfo] = useState<EngineDescriptor[]>([])
  const [disabledEngines, setDisabledEngines] = useState<Set<string>>(() => new Set())

  const [device, setDevice] = useState<string>(initial?.device ?? 'auto')
  const [weightPath, setWeightPath] = useState<string>(initial?.path ?? '')
  const [weightSearch, setWeightSearch] = useState('')
  const [weightMode, setWeightMode] = useState<'select' | 'manual'>('select')
  const [weights, setWeights] = useState<WeightFile[]>([])
  const [uploadingPct, setUploadingPct] = useState<number | null>(null)
  const [labelsText, setLabelsText] = useState<string>(initial?.labels?.join(', ') ?? '')

  // Algorithm parameters
  const [threshold, setThreshold] = useState<number>(a?.threshold ?? 0.25)
  const [iouThreshold, setIouThreshold] = useState<number>(a?.iou_threshold ?? 0.45)
  const [maxDet, setMaxDet] = useState<number>(a?.max_det ?? 100)
  const [batchSize, setBatchSize] = useState<number>(a?.batch_size ?? 1)
  const [precision, setPrecision] = useState<string>(a?.precision ?? '')
  const [tracker, setTracker] = useState<string>(a?.tracker ?? '')
  const [classesText, setClassesText] = useState<string>(a?.classes?.join(', ') ?? '')
  const [annotate, setAnnotate] = useState<boolean>(a?.annotate ?? true)
  const [remoteUrl, setRemoteUrl] = useState<string>(a?.url ?? '')

  // Plugin parameters
  const [pluginList, setPluginList] = useState<PluginInfo[]>([])
  const [selectedPlugin, setSelectedPlugin] = useState<string>(a?.plugin ?? '')
  const [pluginParams, setPluginParams] = useState<Record<string, unknown>>(() => a?.params ?? {})

  const [dirty, setDirty] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)

  const isWeights = cvEngines.includes(engine)
  const engines = isModel
    ? [...llmEngines, ...cvEngines, 'mock']
    : [...cvEngines, 'triton', 'plugin', 'http', 'mock']

  const availablePlugins = useMemo(
    () => [...new Set([...pluginList.map((p) => p.name), ...data.nodes.flatMap((n) => n.plugins)])],
    [pluginList, data.nodes],
  )
  const activePluginInfo = pluginList.find((p) => p.name === selectedPlugin)
  const activePluginMeta = selectedPlugin ? resolvePluginMeta(selectedPlugin, activePluginInfo) : undefined

  const keyEnvError = isModel && !isWeights && engine !== 'mock' && engine !== 'local_vision' ? getKeyEnvError(keyEnv) : null

  const filteredWeights = useMemo(() => {
    const q = weightSearch.trim().toLowerCase()
    if (!q) return weights
    return weights.filter(
      (w) =>
        w.name.toLowerCase().includes(q) ||
        w.path.toLowerCase().includes(q) ||
        w.format.toLowerCase().includes(q),
    )
  }, [weights, weightSearch])

  useEffect(() => {
    const ctrl = new AbortController()
    void getEngines(ctrl.signal)
      .then((res) => {
        setEnginesInfo(res.engines)
        setDisabledEngines(new Set(res.engines.filter((e) => e.disabled).map((e) => e.id)))
        // On initial open for brand-new models without prefill, fill recommended URL/key_env silently
        if (isModel && !item && !prefill && !cvEngines.includes(initialEngine)) {
          const desc = res.engines.find((e) => e.id === initialEngine)
          if (desc) {
            if (!touchedRef.current.base_url && desc.default_base_url) {
              setBaseUrl((prev) => prev || desc.default_base_url || '')
            }
            if (!touchedRef.current.key_env && desc.default_key_env) {
              setKeyEnv((prev) => prev || desc.default_key_env || '')
            }
          }
        }
      })
      .catch(() => {})
    return () => ctrl.abort()
  }, [isModel, item, prefill, initialEngine])

  useEffect(() => {
    if (isModel || engine !== 'plugin') return
    const ctrl = new AbortController()
    void listPlugins(ctrl.signal)
      .then((list) => {
        setPluginList(list)
        if (!selectedPlugin && list[0]) {
          setSelectedPlugin(list[0].name)
        }
      })
      .catch(() => {})
    return () => ctrl.abort()
  }, [engine, isModel, selectedPlugin])

  // Sync plugin params schema defaults when plugin changes or loads
  useEffect(() => {
    if (isModel || engine !== 'plugin' || !activePluginInfo) return
    const existingForSame =
      existingAlgo?.plugin === activePluginInfo.name ? existingAlgo.params : undefined
    setPluginParams(buildInitialPluginParams(activePluginInfo.params_schema, existingForSame))
  }, [isModel, engine, activePluginInfo, existingAlgo])

  useEffect(() => {
    if (!isWeights) return
    const ctrl = new AbortController()
    void listWeights(ctrl.signal)
      .then((list) => {
        setWeights(list)
        if (list.length === 0) {
          setWeightMode('manual')
        } else if (weightPath && !list.some((w) => w.path === weightPath)) {
          setWeightMode('manual')
        }
      })
      .catch(() => {})
    return () => ctrl.abort()
  }, [isWeights])

  function handleEngineChange(nextEngine: string) {
    setEngine(nextEngine)
    setDirty(true)
    const desc = enginesInfo.find((e) => e.id === nextEngine)
    const nextIsCv = cvEngines.includes(nextEngine)
    if (isModel) {
      if (nextIsCv) {
        if (!touchedRef.current.type) setModelType('cv')
      } else {
        if (!touchedRef.current.type) {
          setModelType(nextEngine === 'local_vision' || nextEngine === 'ollama' ? 'vlm' : 'llm')
        }
        if (!touchedRef.current.model) {
          setModelId(defaultModelForEngine(nextEngine) ?? '')
        }
        if (!touchedRef.current.base_url) {
          setBaseUrl(desc?.default_base_url ?? (nextEngine === 'ollama' ? 'http://127.0.0.1:11434/v1' : ''))
        }
        if (!touchedRef.current.key_env) {
          setKeyEnv(defaultKeyEnvForEngine(nextEngine, desc))
        }
      }
    }
    if (nextIsCv && !touchedRef.current.device && desc?.device_kinds?.[0]) {
      setDevice(desc.device_kinds[0])
    }
  }

  async function handleWeightUpload(file?: File) {
    if (!file) return
    setUploadingPct(0)
    try {
      const saved = await uploadWeight(file, {
        onProgress: (pct) => setUploadingPct(pct),
      })
      setWeightPath(saved.path)
      setWeightMode('select')
      setDirty(true)
      if (!cvEngines.includes(engine)) {
        if (saved.format === 'onnx') setEngine('onnx')
        else if (saved.format === 'pt') setEngine('ultralytics')
      }
      setWeights((prev) => {
        const next = prev.filter((w) => w.name !== saved.name)
        return [...next, saved].sort((x, y) => x.name.localeCompare(y.name))
      })
      notice(`已上传 ${saved.name}`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setUploadingPct(null)
    }
  }

  const handleBeforeClose = useCallback(async () => {
    if (uploadingPct !== null) {
      notice('权重文件正在上传中，请稍候', 'info')
      return false
    }
    if (!dirty) return true
    return confirm({
      title: '放弃未保存的修改？',
      message: '当前表单存在尚未保存的配置内容，关闭后修改将会丢失。',
      confirmText: '放弃并关闭',
      cancelText: '继续编辑',
      tone: 'warning',
    })
  }, [dirty, uploadingPct, confirm, notice])

  const schemaEntries = useMemo(
    () =>
      Object.entries(activePluginInfo?.params_schema ?? {}) as Array<[string, ExtendedParamSpec]>,
    [activePluginInfo],
  )

  return (
    <Modal
      title={(item ? '编辑' : '接入') + (isModel ? '模型' : '算法')}
      size="md"
      close={close}
      beforeClose={handleBeforeClose}
    >
      <Form
        label="保存"
        stickyFooter
        onDirtyChange={() => setDirty(true)}
        cancel={async () => {
          if (await handleBeforeClose()) close()
        }}
        submit={async (f) => {
          if (isWeights && !weightPath.trim()) {
            throw Error('请选择或填写权重文件路径')
          }
          if (keyEnvError) {
            throw Error(keyEnvError)
          }
          const ident = identity(f, data[kind], item)
          const config = {
            ...ident,
            ...(isWeights
              ? {
                  path: weightPath.trim(),
                  device: device as 'cpu' | 'cuda',
                  labels: csv(labelsText),
                }
              : {}),
          }
          if (isModel) {
            const needRemoteFields = !isWeights && engine !== 'mock' && engine !== 'local_vision'
            if (needRemoteFields && !modelId.trim()) {
              throw Error('请填写模型标识')
            }
            await save('models', {
              ...config,
              engine: engine as Model['engine'],
              type: isWeights ? 'cv' : modelType,
              base_url: needRemoteFields ? baseUrl.trim() || undefined : undefined,
              model: needRemoteFields ? modelId.trim() || undefined : undefined,
              key_env: needRemoteFields ? keyEnv.trim() || undefined : undefined,
              fallback_id: !isWeights ? fallbackId || undefined : undefined,
              disabled: disabledFlag,
            })
          } else {
            const cleanedClasses = csv(classesText)
            const cleanedParams =
              engine === 'plugin' && Object.keys(pluginParams).length > 0
                ? pluginParams
                : existingAlgo?.params
            await save('algorithms', {
              ...(existingAlgo?.roi ? { roi: existingAlgo.roi } : {}),
              ...config,
              engine: engine as Algorithm['engine'],
              threshold,
              iou_threshold: iouThreshold,
              max_det: maxDet,
              batch_size: batchSize,
              precision: precision || undefined,
              tracker: tracker || undefined,
              classes: cleanedClasses.length > 0 ? cleanedClasses : undefined,
              annotate,
              plugin: engine === 'plugin' ? selectedPlugin.trim() || undefined : undefined,
              params: engine === 'plugin' ? cleanedParams : undefined,
              url: engine === 'http' || engine === 'triton' ? remoteUrl.trim() || undefined : undefined,
            })
          }
          close()
          refresh()
          if (onSaved) {
            onSaved(kind, ident.name)
          } else {
            notice(`已保存「${ident.name}」`, 'success')
          }
        }}
      >
        <Identity
          item={item}
          defaults={prefill ? { id: prefill.id, name: prefill.name } : undefined}
          idPlaceholder={isModel ? 'qwen-vl' : 'fire-detector'}
        />

        <div className="pair">
          <label>
            <span>引擎</span>
            <select value={engine} onChange={(e) => handleEngineChange(e.target.value)}>
              {engines.map((x) => {
                const engDisabled = isModel && disabledEngines.has(x)
                return (
                  <option key={x} value={x} disabled={engDisabled && x !== initial?.engine}>
                    {ENGINE_LABEL[x] ?? x}
                    {engDisabled ? '（已禁用）' : ''}
                  </option>
                )
              })}
            </select>
          </label>
          {isWeights && (
            <label>
              <span>运行设备</span>
              <select
                value={device}
                onChange={(e) => {
                  touchedRef.current.device = true
                  setDevice(e.target.value)
                  setDirty(true)
                }}
              >
                <option value="auto">Auto</option>
                <option value="cpu">CPU</option>
                <option value="cuda">NVIDIA CUDA</option>
                <option value="ascend">华为昇腾 NPU</option>
                <option value="rknn">瑞芯微 RKNN</option>
                <option value="sophgo">算能 TPU</option>
                <option value="cambricon">寒武纪 MLU</option>
                <option value="hygon">海光 DCU</option>
                <option value="musa">摩尔线程 MUSA</option>
                <option value="metax">沐曦 MACA</option>
                <option value="bpu">地平线 BPU</option>
                <option value="openvino">OpenVINO</option>
                <option value="directml">DirectML</option>
              </select>
            </label>
          )}
          {isModel && !isWeights && (
            <label>
              <span>模型类型</span>
              <select
                value={modelType}
                onChange={(e) => {
                  touchedRef.current.type = true
                  setModelType(e.target.value as NonNullable<Model['type']>)
                  setDirty(true)
                }}
              >
                <option value="llm">LLM（大语言）</option>
                <option value="vlm">VLM（视觉多模态）</option>
                <option value="embedding">Embedding（向量嵌入）</option>
                {engine === 'mock' && <option value="cv">CV（视觉检测）</option>}
              </select>
            </label>
          )}
        </div>

        {isWeights && (
          <>
            <div className="stack-sm">
              <div className="row-between">
                <span className="field-label">权重文件</span>
                <div className="row" style={{ gap: 6 }}>
                  {weights.length > 0 && (
                    <button
                      type="button"
                      className="ghost btn-sm"
                      onClick={() => setWeightMode((v) => (v === 'select' ? 'manual' : 'select'))}
                    >
                      {weightMode === 'select' ? '改为手动输入' : '从权重库选择'}
                    </button>
                  )}
                  <input
                    ref={fileRef}
                    type="file"
                    accept={WEIGHT_ACCEPT}
                    style={{ display: 'none' }}
                    onChange={(e) => {
                      void handleWeightUpload(e.target.files?.[0])
                      e.target.value = ''
                    }}
                  />
                  <button
                    type="button"
                    className="btn-sm"
                    disabled={uploadingPct !== null}
                    onClick={() => fileRef.current?.click()}
                  >
                    {uploadingPct !== null ? <LoaderCircle className="animate-spin" /> : <FileUp />}
                    {uploadingPct !== null ? `上传中 ${uploadingPct}%` : '上传权重'}
                  </button>
                </div>
              </div>

              {weightMode === 'select' && weights.length > 0 ? (
                <div className="stack-sm">
                  <SearchInput
                    value={weightSearch}
                    onChange={setWeightSearch}
                    delay={120}
                    placeholder="按文件名或格式筛选已上传权重…"
                  />
                  <select
                    value={weights.some((w) => w.path === weightPath) ? weightPath : ''}
                    onChange={(e) => {
                      const nextPath = e.target.value
                      setWeightPath(nextPath)
                      setDirty(true)
                      const picked = weights.find((w) => w.path === nextPath)
                      if (picked && !cvEngines.includes(engine)) {
                        if (picked.format === 'onnx') setEngine('onnx')
                        else if (picked.format === 'pt') setEngine('ultralytics')
                      }
                    }}
                  >
                    <option value="">请选择权重文件（共 {filteredWeights.length} 个匹配）</option>
                    {filteredWeights.map((w) => (
                      <option key={w.name} value={w.path}>
                        {w.name} · {w.format.toUpperCase()} ({formatSize(w.size)})
                      </option>
                    ))}
                  </select>
                  {weightPath && (
                    <small className="mono" style={{ color: 'var(--muted)' }}>
                      当前路径：{weightPath}
                    </small>
                  )}
                </div>
              ) : (
                <label>
                  <span>权重路径</span>
                  <input
                    required
                    value={weightPath}
                    onChange={(e) => {
                      setWeightPath(e.target.value)
                      setDirty(true)
                    }}
                    placeholder="weights/yolov8n.onnx"
                  />
                </label>
              )}
            </div>
            <label>
              <span>自定义标签映射（选填）</span>
              <input
                value={labelsText}
                onChange={(e) => {
                  setLabelsText(e.target.value)
                  setDirty(true)
                }}
                placeholder="逗号分隔，如 person, helmet, fire；留空自动读取权重内置类别"
              />
            </label>
          </>
        )}

        {isModel && !isWeights && engine !== 'mock' && engine !== 'local_vision' && (
          <>
            <label>
              <span>模型标识</span>
              <input
                value={modelId}
                onChange={(e) => {
                  touchedRef.current.model = true
                  setModelId(e.target.value)
                  setDirty(true)
                }}
                placeholder={defaultModelForEngine(engine) ?? 'gpt-4o-mini'}
                required
              />
            </label>
            <div className="pair">
              <label>
                <span>Base URL</span>
                <input
                  type="url"
                  value={baseUrl}
                  onChange={(e) => {
                    touchedRef.current.base_url = true
                    setBaseUrl(e.target.value)
                    setDirty(true)
                  }}
                  placeholder={engine === 'ollama' ? 'http://127.0.0.1:11434/v1' : '留空使用引擎默认地址'}
                />
              </label>
              <label>
                <span>密钥环境变量名</span>
                <input
                  value={keyEnv}
                  onChange={(e) => {
                    touchedRef.current.key_env = true
                    setKeyEnv(e.target.value)
                    setDirty(true)
                  }}
                  placeholder={
                    engine === 'ollama'
                      ? '本地服务可留空'
                      : defaultKeyEnvForEngine(engine, enginesInfo.find((e) => e.id === engine)) ||
                        'OPENAI_API_KEY'
                  }
                />
                <small style={{ color: 'var(--muted)', lineHeight: 1.45 }}>
                  填写服务端环境变量名（如 OPENAI_API_KEY），系统运行时自动读取，切勿粘贴明文密钥
                </small>
              </label>
            </div>
            {keyEnvError && (
              <div className="inline-alert" role="alert">
                <AlertTriangle />
                <span>{keyEnvError}</span>
              </div>
            )}
          </>
        )}

        {isModel && !isWeights && (
          <label>
            <span>备用模型（主模型异常时自动回退）</span>
            <select
              value={fallbackId}
              onChange={(e) => {
                setFallbackId(e.target.value)
                setDirty(true)
              }}
            >
              <option value="">不设置备用模型</option>
              <Options items={data.models.filter((x) => x.id !== item?.id && !x.disabled)} />
            </select>
          </label>
        )}

        {isModel && (
          <label
            className="row"
            style={{ gap: 8, cursor: 'pointer', flexDirection: 'row', alignItems: 'center' }}
          >
            <input
              type="checkbox"
              checked={disabledFlag}
              onChange={(e) => {
                setDisabledFlag(e.target.checked)
                setDirty(true)
              }}
            />
            <span>禁用此模型（禁用后不参与对话、流程推理与 API 调度）</span>
          </label>
        )}

        {!isModel && engine === 'plugin' && (
          <div className="stack-sm">
            <label>
              <span>算法插件</span>
              {availablePlugins.length > 0 ? (
                <select
                  value={selectedPlugin || availablePlugins[0]}
                  onChange={(e) => {
                    setSelectedPlugin(e.target.value)
                    setDirty(true)
                  }}
                  required
                >
                  {availablePlugins.map((pName) => {
                    const info = pluginList.find((x) => x.name === pName)
                    const meta = resolvePluginMeta(pName, info)
                    return (
                      <option key={pName} value={pName}>
                        {meta.title} ({pName}) · {meta.category}
                      </option>
                    )
                  })}
                </select>
              ) : (
                <input
                  value={selectedPlugin}
                  onChange={(e) => {
                    setSelectedPlugin(e.target.value)
                    setDirty(true)
                  }}
                  placeholder="intrusion"
                  required
                />
              )}
            </label>
            {activePluginMeta && (
              <div className="plugin-picker-hint">
                <strong>{activePluginMeta.title}</strong>
                <span>{activePluginMeta.description}</span>
              </div>
            )}

            {schemaEntries.length > 0 && (
              <div className="surface surface-tight" style={{ padding: 12 }}>
                <div className="stack-sm">
                  <strong style={{ fontSize: 12.5 }}>插件专属参数（{schemaEntries.length} 项）</strong>
                  <div className="pair">
                    {schemaEntries.map(([key, spec]) => {
                      const rawType = (spec.type ?? typeof spec.default).toLowerCase()
                      const options = Array.isArray(spec.options)
                        ? spec.options
                        : Array.isArray(spec.enum)
                          ? spec.enum
                          : undefined
                      const currentVal = pluginParams[key] ?? spec.default
                      const fieldLabel = spec.label || key

                      if (options && options.length > 0) {
                        return (
                          <label key={key}>
                            <span>{fieldLabel}</span>
                            <select
                              value={String(currentVal ?? options[0] ?? '')}
                              onChange={(e) => {
                                setPluginParams((prev) => ({ ...prev, [key]: e.target.value }))
                                setDirty(true)
                              }}
                            >
                              {options.map((opt) => (
                                <option key={String(opt)} value={String(opt)}>
                                  {String(opt)}
                                </option>
                              ))}
                            </select>
                            {spec.description && <small>{spec.description}</small>}
                          </label>
                        )
                      }

                      if (rawType === 'boolean' || rawType === 'bool') {
                        return (
                          <label
                            key={key}
                            className="row"
                            style={{ gap: 8, cursor: 'pointer', flexDirection: 'row', alignItems: 'center' }}
                          >
                            <input
                              type="checkbox"
                              checked={Boolean(currentVal)}
                              onChange={(e) => {
                                setPluginParams((prev) => ({ ...prev, [key]: e.target.checked }))
                                setDirty(true)
                              }}
                            />
                            <span>{fieldLabel}</span>
                          </label>
                        )
                      }

                      if (
                        rawType === 'number' ||
                        rawType === 'float' ||
                        rawType === 'integer' ||
                        rawType === 'int'
                      ) {
                        const isInt = rawType === 'integer' || rawType === 'int'
                        const numVal =
                          typeof currentVal === 'number' && Number.isFinite(currentVal)
                            ? currentVal
                            : typeof spec.default === 'number'
                              ? spec.default
                              : 0
                        return (
                          <label key={key}>
                            <span>{fieldLabel}</span>
                            <NumberInput
                              value={numVal}
                              integer={isInt}
                              min={spec.min}
                              max={spec.max}
                              step={spec.step ?? (isInt ? 1 : 0.05)}
                              fallback={typeof spec.default === 'number' ? spec.default : 0}
                              onChange={(v) => {
                                setPluginParams((prev) => ({ ...prev, [key]: v }))
                                setDirty(true)
                              }}
                            />
                            {spec.description && <small>{spec.description}</small>}
                          </label>
                        )
                      }

                      const strVal =
                        typeof currentVal === 'string'
                          ? currentVal
                          : currentVal === undefined || currentVal === null
                            ? ''
                            : JSON.stringify(currentVal)
                      return (
                        <label key={key}>
                          <span>{fieldLabel}</span>
                          <input
                            type="text"
                            value={strVal}
                            onChange={(e) => {
                              setPluginParams((prev) => ({ ...prev, [key]: e.target.value }))
                              setDirty(true)
                            }}
                            placeholder={spec.description || `输入 ${fieldLabel}`}
                          />
                          {spec.description && <small>{spec.description}</small>}
                        </label>
                      )
                    })}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {!isModel && (engine === 'http' || engine === 'triton') && (
          <label>
            <span>接口地址</span>
            <input
              type="url"
              value={remoteUrl}
              onChange={(e) => {
                setRemoteUrl(e.target.value)
                setDirty(true)
              }}
              placeholder={
                engine === 'triton'
                  ? 'http://127.0.0.1:8000/v2/models/yolo/infer'
                  : 'http://127.0.0.1:9000/detect'
              }
              required
            />
          </label>
        )}

        {!isModel && (
          <>
            <label>
              <span>置信度阈值</span>
              <NumberInput
                value={threshold}
                min={0}
                max={1}
                step={0.01}
                fallback={0.25}
                onChange={(v) => {
                  setThreshold(v)
                  setDirty(true)
                }}
              />
            </label>

            <details className="stream-cfg-advanced">
              <summary>高级推理参数（IoU 阈值、目标类别、最大检出、追踪器、画面标注）</summary>
              <div className="stream-cfg-advanced-body">
                <div className="pair">
                  <label>
                    <span>IoU 重叠阈值</span>
                    <NumberInput
                      value={iouThreshold}
                      min={0}
                      max={1}
                      step={0.05}
                      fallback={0.45}
                      onChange={(v) => {
                        setIouThreshold(v)
                        setDirty(true)
                      }}
                    />
                  </label>
                  <label>
                    <span>单帧最大检出数</span>
                    <NumberInput
                      value={maxDet}
                      min={1}
                      max={1000}
                      step={1}
                      integer
                      fallback={100}
                      onChange={(v) => {
                        setMaxDet(v)
                        setDirty(true)
                      }}
                    />
                  </label>
                </div>

                <div className="pair">
                  <label>
                    <span>推理精度</span>
                    <select
                      value={precision}
                      onChange={(e) => {
                        setPrecision(e.target.value)
                        setDirty(true)
                      }}
                    >
                      <option value="">自动选择</option>
                      <option value="fp32">FP32</option>
                      <option value="fp16">FP16</option>
                      <option value="bf16">BF16</option>
                      <option value="int8">INT8</option>
                    </select>
                  </label>
                  <label>
                    <span>多目标追踪器</span>
                    <select
                      value={tracker}
                      onChange={(e) => {
                        setTracker(e.target.value)
                        setDirty(true)
                      }}
                    >
                      <option value="">不启用追踪</option>
                      <option value="bytetrack">ByteTrack</option>
                      <option value="botsort">BoT-SORT</option>
                      <option value="iou">轻量 IoU 追踪</option>
                    </select>
                  </label>
                </div>

                <div className="pair">
                  <label>
                    <span>批处理大小 (Batch Size)</span>
                    <NumberInput
                      value={batchSize}
                      min={1}
                      max={64}
                      step={1}
                      integer
                      fallback={1}
                      onChange={(v) => {
                        setBatchSize(v)
                        setDirty(true)
                      }}
                    />
                  </label>
                  <label>
                    <span>过滤目标类别（选填）</span>
                    <input
                      value={classesText}
                      onChange={(e) => {
                        setClassesText(e.target.value)
                        setDirty(true)
                      }}
                      placeholder="逗号分隔如 person, car，留空检测全部"
                    />
                  </label>
                </div>

                <label
                  className="row"
                  style={{ gap: 8, cursor: 'pointer', flexDirection: 'row', alignItems: 'center' }}
                >
                  <input
                    type="checkbox"
                    checked={annotate}
                    onChange={(e) => {
                      setAnnotate(e.target.checked)
                      setDirty(true)
                    }}
                  />
                  <span>输出带检测框的标注画面（annotate）</span>
                </label>
              </div>
            </details>
          </>
        )}
      </Form>
    </Modal>
  )
}

function TestBench({ kind, item, close }: { kind: Kind; item: Item; close: () => void }) {
  const { refresh, notice } = useConsole()
  const type =
    kind === 'algorithms' || cvEngines.includes(item.engine) ? 'cv' : ((item as Model).type ?? 'llm')
  const isChat = type === 'llm' || type === 'vlm'
  const needsImage = type === 'cv' || type === 'vlm'

  const [prompt, setPrompt] = useState(
    type === 'vlm'
      ? '描述画面中的目标并判断是否存在异常。'
      : type === 'embedding'
        ? '发现烟火时按应急预案上报并疏散。'
        : '你好，请用两句话介绍一下你自己。',
  )
  const [temperature, setTemperature] = useState(0.2)
  const [maxTokens, setMaxTokens] = useState(1024)
  const [cvThreshold, setCvThreshold] = useState<number>(
    kind === 'algorithms' ? ((item as Algorithm).threshold ?? 0.25) : 0.25,
  )

  const [samples, setSamples] = useState<SampleImage[]>([])
  const [activeSampleUrl, setActiveSampleUrl] = useState('')
  const [loadingSample, setLoadingSample] = useState(false)
  const [imageData, setImageData] = useState<{ name: string; dataUrl: string; base64: string } | null>(
    null,
  )

  const [running, setRunning] = useState(false)
  const [elapsedMs, setElapsedMs] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [streamText, setStreamText] = useState('')
  const [result, setResult] = useState<Record<string, unknown>>()
  const [lightboxSrc, setLightboxSrc] = useState<string | null>(null)

  const abortRef = useRef<AbortController | null>(null)
  const sampleSeqRef = useRef(0)

  // Load built-in sample manifest for CV and VLM models
  useEffect(() => {
    if (!needsImage) return
    let active = true
    void getSampleManifest().then((m) => {
      if (active) setSamples(m.images ?? [])
    })
    return () => {
      active = false
    }
  }, [needsImage])

  // Support Ctrl+V image paste while TestBench is open
  useEffect(() => {
    if (!needsImage) return
    const onPaste = (e: ClipboardEvent) => {
      const files = e.clipboardData?.files
      if (!files || !files.length) return
      const file = files[0]
      if (!file.type.startsWith('image/')) return
      const reader = new FileReader()
      reader.onload = () => {
        const dataUrl = String(reader.result)
        setActiveSampleUrl('')
        setImageData({
          name: file.name || '剪贴板图片.png',
          dataUrl,
          base64: dataUrl.split(',')[1] ?? '',
        })
        notice('已粘贴图片', 'success')
      }
      reader.readAsDataURL(file)
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [needsImage, notice])

  // Abort any in-flight request when modal closes
  useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  async function pickSample(sample: SampleImage) {
    const seq = ++sampleSeqRef.current
    setActiveSampleUrl(sample.url)
    setLoadingSample(true)
    setError('')
    try {
      const res = await fetchSampleAsBase64(sample.url)
      if (seq !== sampleSeqRef.current) return
      setImageData({ name: sample.name, dataUrl: res.dataUrl, base64: res.base64 })
      if (type === 'vlm' && sample.prompt) {
        setPrompt(sample.prompt)
      }
    } catch (e) {
      if (seq === sampleSeqRef.current) {
        notice(e instanceof Error ? e.message : '加载样本图失败', 'error')
      }
    } finally {
      if (seq === sampleSeqRef.current) setLoadingSample(false)
    }
  }

  function stopRun() {
    abortRef.current?.abort()
  }

  async function startRun() {
    if (running) return
    if (!isChat && type === 'cv' && !imageData) {
      setError('请先选择内置样本图或上传本地测试图片')
      return
    }
    if (type !== 'cv' && !prompt.trim()) {
      setError('请输入测试文本')
      return
    }

    abortRef.current?.abort()
    const ctrl = new AbortController()
    abortRef.current = ctrl

    setRunning(true)
    setError('')
    setResult(undefined)
    setStreamText('')
    setElapsedMs(0)

    const startedAt = performance.now()
    const timer = window.setInterval(() => {
      setElapsedMs(performance.now() - startedAt)
    }, 100)

    try {
      if (isChat) {
        const protocol = item.engine === 'anthropic' ? 'anthropic' : 'openai'
        const content: ChatTurn['content'] =
          type === 'vlm' && imageData
            ? [
                { type: 'text', text: prompt.trim() },
                { type: 'image_url', image_url: { url: imageData.dataUrl } },
              ]
            : prompt.trim()

        let acc = ''
        await streamChat({
          protocol,
          model: item.id,
          messages: [{ role: 'user', content }],
          temperature,
          maxTokens,
          signal: ctrl.signal,
          onDelta: (chunk) => {
            acc += chunk
            setStreamText(acc)
          },
        })
        setElapsedMs(performance.now() - startedAt)
        refresh()
      } else if (type === 'embedding') {
        const res = await request<Record<string, unknown>>(
          '/api/v1/embeddings',
          { model: item.id, input: prompt.trim() },
          ctrl.signal,
        )
        setResult(res)
        setElapsedMs(performance.now() - startedAt)
        refresh()
      } else {
        const body: Record<string, unknown> = { image: imageData?.base64 }
        if (kind === 'algorithms') {
          body.threshold = cvThreshold
        }
        const res = await request<Record<string, unknown>>(
          `${kind}/${encodeURIComponent(item.id)}/test`,
          body,
          ctrl.signal,
        )
        setResult(res)
        setElapsedMs(
          typeof res.latency_ms === 'number' ? res.latency_ms : performance.now() - startedAt,
        )
        refresh()
      }
    } catch (e) {
      if (ctrl.signal.aborted) {
        setElapsedMs(performance.now() - startedAt)
        notice('已停止生成', 'info')
      } else {
        setError(e instanceof Error ? e.message : String(e))
      }
    } finally {
      window.clearInterval(timer)
      if (abortRef.current === ctrl) abortRef.current = null
      setRunning(false)
    }
  }

  const embedVec = (result as { data?: { embedding?: number[] }[] })?.data?.[0]?.embedding
  const annotatedImg =
    typeof result?.annotated_image === 'string' && result.annotated_image
      ? result.annotated_image.startsWith('data:')
        ? result.annotated_image
        : `data:image/jpeg;base64,${result.annotated_image}`
      : undefined

  return (
    <Modal
      title={`在线试跑 · ${item.name}`}
      subtitle={`${item.id} · ${ENGINE_LABEL[item.engine] ?? item.engine}`}
      size="lg"
      close={() => {
        abortRef.current?.abort()
        close()
      }}
    >
      <div className="stack-sm">
        {needsImage && samples.length > 0 && (
          <div className="stack-sm">
            <div className="row-between">
              <span className="field-label row" style={{ gap: 6 }}>
                <ImageIcon style={{ width: 14, height: 14 }} />
                内置测试样本
              </span>
              {loadingSample && <small>样本加载中…</small>}
            </div>
            <div className="sample-strip">
              {samples.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={`sample-tile ${activeSampleUrl === s.url ? 'active' : ''}`}
                  onClick={() => void pickSample(s)}
                >
                  <img src={s.url} alt={s.name} />
                  <strong>{s.name}</strong>
                  <small>{s.scene}</small>
                </button>
              ))}
            </div>
          </div>
        )}

        {needsImage && (
          <MediaDropzone
            compact
            previewUrl={imageData?.dataUrl}
            fileName={imageData?.name}
            hint={
              type === 'vlm'
                ? '可选：点击、拖拽或 Ctrl+V 粘贴图片用于多模态理解'
                : '点击、拖拽或 Ctrl+V 粘贴测试图片（JPG/PNG/WebP）'
            }
            onSelect={(file, dataUrl) => {
              setActiveSampleUrl('')
              setError('')
              setImageData({
                name: file.name,
                dataUrl,
                base64: dataUrl.split(',')[1] ?? '',
              })
            }}
            onClear={() => {
              setActiveSampleUrl('')
              setImageData(null)
            }}
            onError={(msg) => notice(msg, 'error')}
          />
        )}

        {type !== 'cv' && (
          <label>
            <span>输入内容</span>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder={type === 'vlm' ? '输入针对图片的提问…' : '输入测试文本…'}
            />
          </label>
        )}

        {isChat && (
          <div className="pair">
            <label>
              <span>温度 (Temperature)</span>
              <NumberInput
                value={temperature}
                min={0}
                max={2}
                step={0.1}
                fallback={0.2}
                onChange={setTemperature}
              />
            </label>
            <label>
              <span>最大输出 Token</span>
              <NumberInput
                value={maxTokens}
                min={16}
                max={8192}
                step={64}
                integer
                fallback={1024}
                onChange={setMaxTokens}
              />
            </label>
          </div>
        )}

        {type === 'cv' && kind === 'algorithms' && (
          <label>
            <span>本次试跑置信度阈值</span>
            <NumberInput
              value={cvThreshold}
              min={0}
              max={1}
              step={0.01}
              fallback={(item as Algorithm).threshold ?? 0.25}
              onChange={setCvThreshold}
            />
          </label>
        )}

        {error && (
          <div className="inline-alert" role="alert">
            <AlertTriangle />
            <span className="grow">{error}</span>
          </div>
        )}

        <div className="row-between">
          <div className="row" style={{ gap: 8 }}>
            {elapsedMs !== null && (
              <Badge tone={running ? 'info' : 'neutral'}>
                耗时 {formatDuration(elapsedMs)}
              </Badge>
            )}
            {isChat && streamText && (
              <Badge tone="neutral">{streamText.length} 字</Badge>
            )}
          </div>
          <div className="row" style={{ gap: 8 }}>
            {running ? (
              <button type="button" className="danger" onClick={stopRun}>
                <Square />
                停止生成
              </button>
            ) : (
              <button type="button" className="primary" onClick={() => void startRun()}>
                <Play />
                开始试跑
              </button>
            )}
          </div>
        </div>

        {isChat && (streamText || running) && (
          <div className="result-block result-answer">
            <div className="result-block-head">
              <strong className="row" style={{ gap: 6 }}>
                {running && <LoaderCircle className="animate-spin" style={{ width: 14, height: 14 }} />}
                {running ? '流式生成中…' : '模型输出'}
              </strong>
              {streamText && <CopyButton text={streamText} label="复制回答" />}
            </div>
            {streamText ? (
              <MarkdownView text={streamText} />
            ) : (
              <div className="skeleton-box" style={{ height: 48 }} />
            )}
          </div>
        )}

        {result && (
          <div className="result-panel">
            {type === 'cv' && (
              <>
                {annotatedImg && (
                  <div className="result-block">
                    <div className="result-block-head">
                      <strong>标注结果图</strong>
                      <button
                        type="button"
                        className="btn-sm ghost"
                        onClick={() => setLightboxSrc(annotatedImg)}
                      >
                        查看大图
                      </button>
                    </div>
                    <div className="detect-canvas">
                      <div className="detect-frame">
                        <img
                          src={annotatedImg}
                          alt="标注结果"
                          style={{ cursor: 'zoom-in' }}
                          onClick={() => setLightboxSrc(annotatedImg)}
                        />
                      </div>
                    </div>
                  </div>
                )}
                <DetectionList
                  detections={result.detections as Detection[] | undefined}
                  score={typeof result.score === 'number' ? result.score : undefined}
                  previewUrl={annotatedImg ? undefined : imageData?.dataUrl}
                />
              </>
            )}

            {embedVec && (
              <div className="result-block">
                <div className="result-block-head">
                  <strong>向量输出</strong>
                  <div className="row" style={{ gap: 6 }}>
                    <Badge tone="info">{embedVec.length} 维</Badge>
                    <CopyButton text={JSON.stringify(embedVec)} label="复制向量" />
                  </div>
                </div>
                <code className="muted-code">
                  [{embedVec.slice(0, 8).map((n) => n.toFixed(4)).join(', ')}
                  {embedVec.length > 8 ? ', ...' : ''}]
                </code>
              </div>
            )}

            <Json value={result} collapsible />
          </div>
        )}
      </div>

      {lightboxSrc && (
        <ImageLightbox
          src={lightboxSrc}
          altSrc={imageData?.dataUrl}
          altLabel="原图"
          origLabel="标注图"
          title={`${item.name} · 检测结果`}
          close={() => setLightboxSrc(null)}
        />
      )}
    </Modal>
  )
}

export default function Catalog({ kind }: { kind: Kind }) {
  const { data, refresh, notice, navigate, confirm } = useConsole()
  const [section, setSection] = useState<'list' | 'extra'>('list')
  const [pluginReloadSeq, setPluginReloadSeq] = useState(0)
  const [editorState, setEditorState] = useState<{
    kind: Kind
    item?: Item
    prefill?: Prefill
  }>()
  const [test, setTest] = useState<Item>()
  const [weightsOpen, setWeightsOpen] = useState(false)
  const [filterDraft, setFilterDraft] = useState('')
  const [filter, setFilter] = useState('')
  const filterTimerRef = useRef<number | undefined>(undefined)
  const [tab, setTab] = useState('all')
  const [engineFilter, setEngineFilter] = useState('all')
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all')
  const [viewMode, setViewMode] = useState<ViewMode>('grid')
  const [filterOpen, setFilterOpen] = useState(false)
  const listTopRef = useRef<HTMLDivElement>(null)

  const isModel = kind === 'models'
  const label = isModel ? '模型' : '算法'
  const Icon = isModel ? Boxes : Cpu

  const updateFilterDebounced = useCallback((next: string) => {
    setFilterDraft(next)
    clearTimeout(filterTimerRef.current)
    filterTimerRef.current = window.setTimeout(() => {
      setFilter(next)
    }, 200)
  }, [])

  const flushFilter = useCallback((next: string) => {
    clearTimeout(filterTimerRef.current)
    setFilterDraft(next)
    setFilter(next)
  }, [])

  useEffect(() => () => clearTimeout(filterTimerRef.current), [])

  // Reset filters when switching between Models and Algorithms pages
  useEffect(() => {
    clearTimeout(filterTimerRef.current)
    setSection('list')
    setTab('all')
    setEngineFilter('all')
    setStatusFilter('all')
    setFilterDraft('')
    setFilter('')
  }, [kind])

  function uniqueId(targetKind: Kind, base: string) {
    const clean = base.replace(/[^a-zA-Z0-9_-]/g, '-')
    const used = new Set(data[targetKind].map((x) => x.id))
    if (!used.has(clean)) return clean
    let n = 2
    while (used.has(`${clean}-${n}`)) n += 1
    return `${clean}-${n}`
  }

  function handleEngineQuickAdd(eng: EngineDescriptor) {
    if (eng.disabled) {
      notice(`${eng.name} 已禁用，请先启用引擎`, 'error')
      return
    }
    const isLlm = eng.category.startsWith('llm_')
    const targetKind: Kind = isLlm || cvEngines.includes(eng.id) ? 'models' : 'algorithms'
    const prefill: Prefill = isLlm
      ? {
          id: uniqueId('models', `model-${eng.id}`),
          name: eng.name,
          type: eng.id === 'local_vision' || eng.id === 'ollama' ? 'vlm' : 'llm',
          engine: eng.id,
          model: defaultModelForEngine(eng.id),
          base_url: eng.default_base_url || undefined,
          key_env: eng.default_key_env || undefined,
        }
      : {
          id: uniqueId(targetKind, `${targetKind === 'models' ? 'model' : 'alg'}-${eng.id}`),
          name: eng.name,
          type: targetKind === 'models' ? 'cv' : undefined,
          engine: eng.id,
          device: eng.device_kinds?.[0] ?? 'auto',
          path:
            eng.id === 'plugin' || eng.id === 'http' || eng.id === 'triton'
              ? undefined
              : 'weights/yolov8n.onnx',
          plugin: eng.id === 'plugin' ? 'intrusion' : undefined,
          url:
            eng.id === 'triton'
              ? 'http://127.0.0.1:8000/v2/models/yolo/infer'
              : eng.id === 'http'
                ? 'http://127.0.0.1:9000/detect'
                : undefined,
          threshold: 0.25,
        }
    setEditorState({ kind: targetKind, prefill })
  }

  async function handleToggleDisableModel(m: Model) {
    const isDisabled = Boolean(m.disabled)
    if (!isDisabled) {
      const refs = scanModelReferences(data, m.id)
      const refSummary =
        refs.pipelineCount > 0 || refs.streamCount > 0
          ? `当前有 ${refs.pipelineCount} 个编排流程、${refs.streamCount} 路视频流正在引用此模型。`
          : refs.impacts.length > 0
            ? `当前有 ${refs.impacts.length} 项资源正在引用此模型。`
            : '禁用后该模型将无法被对话、流程编排与开放 API 调度。'
      const ok = await confirm({
        title: `禁用模型「${m.name}」`,
        message: `${refSummary}确认要禁用此模型吗？`,
        impacts: refs.impacts.length > 0 ? refs.impacts : undefined,
        tone: 'warning',
        confirmText: '确认禁用',
        cancelText: '取消',
      })
      if (!ok) return
    }
    try {
      await setModelDisabled(m.id, !isDisabled)
      refresh()
      notice(isDisabled ? `已启用 ${m.name}` : `已禁用 ${m.name}`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    }
  }

  async function handleDeleteItem(item: Item) {
    const refs = isModel
      ? scanModelReferences(data, item.id)
      : scanAlgorithmReferences(data, item.id)
    const ok = await confirm({
      title: `删除${label}「${item.name}」`,
      message:
        refs.impacts.length > 0
          ? `检测到有 ${refs.pipelineCount} 个流程、${refs.streamCount} 路视频流等共 ${refs.impacts.length} 项资源引用此${label}，删除后可能导致相关任务失败。确认永久删除吗？`
          : `确定要永久删除${label}「${item.name}」（${item.id}）吗？此操作无法撤销。`,
      impacts: refs.impacts.length > 0 ? refs.impacts : undefined,
      tone: 'danger',
      confirmText: '确认删除',
      cancelText: '取消',
    })
    if (!ok) return
    try {
      await remove(kind, item.id)
      refresh()
      notice(`已删除 ${item.name}`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    }
  }

  function buildMoreMenu(item: Item): DropdownItem[] {
    const m = item as Model
    const locked = Boolean(isModel && m.deployed_on)
    const isDisabled = Boolean(isModel && m.disabled)
    const itemsList: DropdownItem[] = []

    if (isModel) {
      itemsList.push({
        label: '编辑配置',
        icon: <Pencil />,
        disabled: locked,
        title: locked ? '需先卸载已部署模型' : '编辑模型配置',
        onClick: () => setEditorState({ kind, item }),
      })
      if (!isDisabled) {
        itemsList.push({
          label: '禁用模型',
          icon: <Ban />,
          disabled: locked,
          title: locked ? '需先卸载已部署模型' : '禁用此模型',
          onClick: () => void handleToggleDisableModel(m),
        })
      } else {
        itemsList.push({
          label: '启用模型',
          icon: <Power />,
          onClick: () => void handleToggleDisableModel(m),
        })
      }
      itemsList.push({
        label: '复制 ID',
        icon: <Copy />,
        onClick: () => {
          void copyText(item.id).then((ok) =>
            notice(ok ? `已复制 ${item.id}` : '复制失败', ok ? 'success' : 'error'),
          )
        },
      })
      itemsList.push({ type: 'divider' })
      itemsList.push({
        label: '删除模型',
        icon: <Trash2 />,
        danger: true,
        disabled: locked,
        title: locked ? '需先卸载已部署模型' : '永久删除模型',
        onClick: () => void handleDeleteItem(item),
      })
    } else {
      itemsList.push({
        label: '复制 ID',
        icon: <Copy />,
        onClick: () => {
          void copyText(item.id).then((ok) =>
            notice(ok ? `已复制 ${item.id}` : '复制失败', ok ? 'success' : 'error'),
          )
        },
      })
      itemsList.push({ type: 'divider' })
      itemsList.push({
        label: '删除算法',
        icon: <Trash2 />,
        danger: true,
        onClick: () => void handleDeleteItem(item),
      })
    }

    return itemsList
  }

  function renderUnifiedActions(item: Item) {
    const m = item as Model
    const deployable = isModel && (m.type === 'cv' || cvEngines.includes(m.engine))
    const isChatModel = isModel && (!m.type || m.type === 'llm' || m.type === 'vlm')
    const locked = Boolean(isModel && m.deployed_on)
    const isDisabled = Boolean(isModel && m.disabled)
    const showDeployBtn = deployable && (!isDisabled || locked)

    let primaryBtn: ReactNode
    let secondaryBtn: ReactNode = null

    if (isModel && isDisabled) {
      primaryBtn = (
        <Action
          size="sm"
          variant="primary"
          run={async () => {
            await handleToggleDisableModel(m)
          }}
        >
          <Power />
          启用模型
        </Action>
      )
      if (showDeployBtn) {
        secondaryBtn = (
          <Action
            size="sm"
            run={async () => {
              await request('models/' + item.id + '/unload', {})
              refresh()
              notice(`已卸载 ${item.name}`, 'success')
            }}
          >
            <Square />
            卸载
          </Action>
        )
      }
    } else if (isChatModel) {
      primaryBtn = (
        <a className="button btn-sm primary" href={'#playground/' + item.id}>
          <Sparkles />
          立即体验
        </a>
      )
      secondaryBtn = (
        <button type="button" className="btn-sm" onClick={() => setTest(item)}>
          <FlaskConical />
          在线试跑
        </button>
      )
    } else if (isModel) {
      primaryBtn = (
        <button type="button" className="btn-sm primary" onClick={() => setTest(item)}>
          <FlaskConical />
          在线试跑
        </button>
      )
      if (showDeployBtn) {
        secondaryBtn = (
          <Action
            size="sm"
            run={async () => {
              await request('models/' + item.id + (m.deployed_on ? '/unload' : '/load'), {})
              refresh()
              notice(m.deployed_on ? `已卸载 ${item.name}` : `已部署 ${item.name}`, 'success')
            }}
          >
            {m.deployed_on ? <Square /> : <Play />}
            {m.deployed_on ? '卸载' : '部署'}
          </Action>
        )
      }
    } else {
      primaryBtn = (
        <button type="button" className="btn-sm primary" onClick={() => setTest(item)}>
          <FlaskConical />
          在线试跑
        </button>
      )
      secondaryBtn = (
        <button
          type="button"
          className="btn-sm"
          onClick={() => setEditorState({ kind, item })}
        >
          <Pencil />
          编辑
        </button>
      )
    }

    return {
      primaryBtn,
      secondaryBtn,
      moreMenu: <DropdownMenu items={buildMoreMenu(item)} ariaLabel={`${item.name} 更多操作`} />,
    }
  }

  const tabs = isModel
    ? ([
        ['all', '全部'],
        ['vlm', '视觉多模态'],
        ['llm', '大语言'],
        ['embedding', '向量嵌入'],
        ['cv', '视觉检测'],
      ] as const)
    : ([
        ['all', '全部'],
        ['weights', '本地权重'],
        ['triton', 'Triton'],
        ['plugin', '自定义插件'],
        ['http', 'HTTP 接口'],
        ['mock', '本地演示'],
      ] as const)

  const engineFacets = useMemo(() => {
    const counts = new Map<string, number>()
    for (const item of data[kind]) {
      counts.set(item.engine, (counts.get(item.engine) ?? 0) + 1)
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1])
  }, [data, kind])

  const items = useMemo(() => {
    return data[kind].filter((i) => {
      const m = i as Model
      const a = i as Algorithm
      if (tab !== 'all') {
        if (isModel) {
          if (tab === 'vlm' && m.type !== 'vlm') return false
          if (tab === 'llm' && !(!m.type || m.type === 'llm')) return false
          if (tab === 'embedding' && m.type !== 'embedding') return false
          if (tab === 'cv' && !(m.type === 'cv' || cvEngines.includes(m.engine))) return false
        } else {
          if (tab === 'weights' && !cvEngines.includes(i.engine)) return false
          if (tab !== 'weights' && i.engine !== tab) return false
        }
      }
      if (engineFilter !== 'all' && i.engine !== engineFilter) return false
      if (isModel && statusFilter !== 'all') {
        if (statusFilter === 'disabled' && !m.disabled) return false
        if (statusFilter === 'enabled' && m.disabled) return false
        if (statusFilter === 'deployed' && !m.deployed_on) return false
      }
      if (!filter.trim()) return true
      const q = filter.trim().toLowerCase()
      const pluginMeta = a.plugin ? resolvePluginMeta(a.plugin) : undefined
      return [
        i.name,
        i.id,
        i.engine,
        ENGINE_LABEL[i.engine],
        m.model,
        m.path,
        m.base_url,
        ...(i.labels ?? []),
        ...(a.classes ?? []),
        a.plugin,
        pluginMeta?.title,
        pluginMeta?.category,
        a.url,
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase()
        .includes(q)
    })
  }, [data, kind, isModel, tab, engineFilter, statusFilter, filter])

  const activeFilterCount =
    (tab !== 'all' ? 1 : 0) +
    (engineFilter !== 'all' ? 1 : 0) +
    (isModel && statusFilter !== 'all' ? 1 : 0)

  const resetFilters = () => {
    setTab('all')
    setEngineFilter('all')
    setStatusFilter('all')
    flushFilter('')
  }

  const paged = usePagination(items, {
    defaultPageSize: viewMode === 'grid' ? 12 : 10,
    pageSizeOptions: viewMode === 'grid' ? [12, 24, 48] : [10, 20, 50],
    resetDeps: [kind, tab, engineFilter, statusFilter, filter, viewMode],
  })

  return (
    <div className="stack">
      {/* Bailian-style Discovery Hero */}
      <section className="mkt-hero">
        <h1 className="mkt-hero-title">
          {isModel ? '海量模型，即刻体验' : '视觉算法，即插即用'}
        </h1>

        {section === 'list' && (
          <>
            <div className="mkt-hero-search">
              <Search className="mkt-search-icon" />
              <input
                type="search"
                value={filterDraft}
                onChange={(e) => updateFilterDebounced(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    flushFilter(filterDraft)
                  } else if (e.key === 'Escape' && filterDraft) {
                    e.stopPropagation()
                    flushFilter('')
                  }
                }}
                placeholder={
                  isModel
                    ? '搜索模型名称、ID、标签、引擎或接口地址…'
                    : '搜索算法名称、标签、权重路径或插件中文名…'
                }
                aria-label={`搜索${label}`}
              />
              {filterDraft && (
                <button
                  type="button"
                  className="icon-btn mkt-search-clear"
                  aria-label="清空搜索"
                  onClick={() => flushFilter('')}
                >
                  <X />
                </button>
              )}
            </div>

            <div className="mkt-quick-pills" role="tablist" aria-label={`${label}分类快捷筛选`}>
              {tabs.map(([id, text]) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  className={`mkt-quick-pill ${tab === id ? 'active' : ''}`}
                  aria-selected={tab === id}
                  onClick={() => setTab(id)}
                >
                  {text}
                </button>
              ))}
              {isModel && (
                <>
                  <span
                    aria-hidden="true"
                    style={{ width: 1, height: 18, background: 'var(--sep-strong)', margin: '0 4px' }}
                  />
                  {(
                    [
                      ['all', '全部状态'],
                      ['enabled', '已启用'],
                      ['disabled', '已禁用'],
                    ] as const
                  ).map(([val, text]) => (
                    <button
                      key={val}
                      type="button"
                      className={`mkt-quick-pill ${statusFilter === val ? 'active' : ''}`}
                      aria-pressed={statusFilter === val}
                      onClick={() => setStatusFilter(val)}
                    >
                      {text}
                    </button>
                  ))}
                </>
              )}
            </div>
          </>
        )}
      </section>

      {/* Bailian Section Bar */}
      <div className="mkt-section-bar" ref={listTopRef}>
        <div className="mkt-title-group">
          <h2 className="mkt-title">{section === 'list' ? label : isModel ? '引擎库' : '插件工作台'}</h2>
          {section === 'list' && <span className="mkt-count-pill">{items.length}</span>}
          <div className="tabs" role="tablist" style={{ marginLeft: 6 }}>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={section === 'list'}
              onClick={() => setSection('list')}
            >
              <Icon />
              已接入{label} ({data[kind].length})
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={section === 'extra'}
              onClick={() => setSection('extra')}
            >
              {isModel ? <Layers /> : <Code2 />}
              {isModel ? '引擎库' : '插件工作台'}
            </button>
          </div>
        </div>

        <div className="mkt-controls">
          <button type="button" className="btn-sm" onClick={() => setWeightsOpen(true)}>
            <FileUp />
            权重管理
          </button>
          {!isModel && (
            <Action
              size="sm"
              run={async () => {
                const r = await request<{ plugins: string[] }>('algorithms/reload', {})
                setPluginReloadSeq((n) => n + 1)
                notice('已重载：' + (r.plugins.join('、') || '无'), 'success')
                refresh()
              }}
            >
              <RefreshCcw />
              重载插件
            </Action>
          )}
          <button type="button" className="primary btn-sm" onClick={() => setEditorState({ kind })}>
            <Plus />
            接入{label}
          </button>

          {section === 'list' && (
            <>
              <div className="mkt-view-toggle" role="group" aria-label="视图切换">
                <button
                  type="button"
                  className={`mkt-view-btn ${viewMode === 'grid' ? 'active' : ''}`}
                  aria-pressed={viewMode === 'grid'}
                  title="卡片网格视图"
                  aria-label="卡片网格视图"
                  onClick={() => setViewMode('grid')}
                >
                  <LayoutGrid />
                </button>
                <button
                  type="button"
                  className={`mkt-view-btn ${viewMode === 'list' ? 'active' : ''}`}
                  aria-pressed={viewMode === 'list'}
                  title="列表视图"
                  aria-label="列表视图"
                  onClick={() => setViewMode('list')}
                >
                  <List />
                </button>
              </div>

              <button
                type="button"
                className={`mkt-filter-toggle ${filterOpen ? 'active' : ''}`}
                aria-expanded={filterOpen}
                title="更多筛选"
                aria-label="展开或收起更多筛选"
                onClick={() => setFilterOpen((v) => !v)}
              >
                <Filter />
                {activeFilterCount > 0 && <span className="mkt-filter-badge">{activeFilterCount}</span>}
              </button>
            </>
          )}
        </div>
      </div>

      {section === 'extra' ? (
        isModel ? (
          <EngineMatrix onQuickAdd={handleEngineQuickAdd} />
        ) : (
          <PluginStudio onMounted={() => setSection('list')} reloadSignal={pluginReloadSeq} />
        )
      ) : (
        <>
          <div className={`mkt-layout ${filterOpen ? 'with-filter' : ''}`}>
            <div style={{ minWidth: 0 }}>
              {items.length ? (
                viewMode === 'grid' ? (
                  <div className="mkt-grid">
                    {paged.pageItems.map((i) => {
                      const m = i as Model
                      const a = i as Algorithm
                      const isCvModel = isModel && (m.type === 'cv' || cvEngines.includes(m.engine))
                      const locked = Boolean(isModel && m.deployed_on)
                      const isDisabled = Boolean(isModel && m.disabled)
                      const accent = getCardAccent(kind, i)
                      const AccentIcon = accent.icon
                      const engName = ENGINE_LABEL[i.engine] ?? i.engine
                      const typeTag = isModel
                        ? MODEL_TYPE_LABEL[m.type ?? 'llm'] ?? (m.type ?? 'LLM').toUpperCase()
                        : a.plugin
                          ? '插件'
                          : a.url
                            ? '远程服务'
                            : '权重'
                      const { primaryBtn, secondaryBtn, moreMenu } = renderUnifiedActions(i)

                      const metric1Val = isModel
                        ? isCvModel
                          ? fileBaseName(m.path) || '未配置权重'
                          : m.model || typeTag
                        : a.threshold !== undefined
                          ? a.threshold
                          : '0.25'
                      const metric1Title = isModel
                        ? isCvModel
                          ? m.path || '未配置权重'
                          : m.model || engName
                        : `置信度阈值 ${metric1Val}`
                      const metric1Label = isModel
                        ? isCvModel
                          ? '权重文件'
                          : '调用模型标识'
                        : '置信度阈值'

                      const metric2Val = isModel
                        ? isCvModel
                          ? locked
                            ? m.deployed_on
                            : m.device
                              ? m.device.toUpperCase()
                              : 'AUTO'
                          : isDisabled
                            ? '已停用'
                            : '就绪'
                        : a.plugin
                          ? resolvePluginMeta(a.plugin).title
                          : a.device
                            ? a.device.toUpperCase()
                            : 'AUTO'
                      const metric2Label = isModel
                        ? isCvModel
                          ? locked
                            ? '部署节点'
                            : '运行设备'
                          : '运行状态'
                        : a.plugin
                          ? '绑定插件'
                          : '计算设备'

                      return (
                        <article
                          key={i.id}
                          className={`mkt-card${isDisabled ? ' is-disabled' : ''}`}
                        >
                          <div className="mkt-card-top">
                            <span
                              className="mkt-card-icon"
                              style={{ background: accent.bg, color: accent.color }}
                            >
                              <AccentIcon />
                            </span>

                            <div className="row" style={{ gap: 6 }}>
                              {isDisabled && <Badge tone="danger">已禁用</Badge>}
                              {locked && <Badge tone="success">{m.deployed_on}</Badge>}
                            </div>
                          </div>

                          <div className="mkt-card-head">
                            <div className="mkt-card-title-row">
                              <h3 className="mkt-card-title" title={i.name}>
                                {i.name}
                              </h3>
                            </div>
                            <div className="mkt-card-id-row">
                              <span className="mkt-card-id" title={i.id}>
                                {i.id}
                              </span>
                              <CopyIdMini text={i.id} />
                            </div>
                          </div>

                          <p className="mkt-card-desc" title={describeItem(kind, i)}>
                            {describeItem(kind, i)}
                          </p>

                          <div className="mkt-card-caps">
                            <Badge tone="info">{engName}</Badge>
                            <Badge tone="neutral">{typeTag}</Badge>
                            {isModel && m.fallback_id && <Badge tone="indigo">备用 {m.fallback_id}</Badge>}
                            {!isModel && a.tracker && <Badge tone="neutral">{a.tracker}</Badge>}
                          </div>

                          <div className="mkt-card-metrics">
                            <div className="mkt-metric">
                              <strong title={metric1Title}>{metric1Val}</strong>
                              <small>{metric1Label}</small>
                            </div>
                            <div className="mkt-metric">
                              <strong title={String(metric2Val)}>{metric2Val}</strong>
                              <small>{metric2Label}</small>
                            </div>
                          </div>

                          <div className="mkt-card-actions">
                            <div className="row" style={{ gap: 6 }}>
                              {primaryBtn}
                              {secondaryBtn}
                            </div>
                            {moreMenu}
                          </div>
                        </article>
                      )
                    })}
                  </div>
                ) : (
                  <section className="surface surface-tight">
                    {paged.pageItems.map((i) => {
                      const m = i as Model
                      const a = i as Algorithm
                      const locked = Boolean(isModel && m.deployed_on)
                      const isDisabled = Boolean(isModel && m.disabled)
                      const accent = getCardAccent(kind, i)
                      const AccentIcon = accent.icon
                      const { primaryBtn, secondaryBtn, moreMenu } = renderUnifiedActions(i)

                      return (
                        <div className={`list-row${isDisabled ? ' is-disabled' : ''}`} key={i.id}>
                          <span
                            className="glyph"
                            style={{ background: accent.bg, color: accent.color }}
                          >
                            <AccentIcon />
                          </span>
                          <div className="grow">
                            <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                              <strong>{i.name}</strong>
                              <span className="mono-pill">{i.id}</span>
                              <CopyIdMini text={i.id} />
                              <Badge tone="info">{ENGINE_LABEL[i.engine] ?? i.engine}</Badge>
                              {isModel && m.type && (
                                <Badge tone="neutral">
                                  {MODEL_TYPE_LABEL[m.type] ?? m.type.toUpperCase()}
                                </Badge>
                              )}
                              {isDisabled && <Badge tone="danger">已禁用</Badge>}
                              {locked && <Badge tone="success">{m.deployed_on}</Badge>}
                            </div>
                            <div className="list-meta">
                              {isModel ? (
                                <>
                                  {m.model && <small>{m.model}</small>}
                                  {m.path && <small title={m.path}>{fileBaseName(m.path)}</small>}
                                  {m.device && <small>{m.device.toUpperCase()}</small>}
                                  {m.base_url && <small>{m.base_url}</small>}
                                  {m.fallback_id && <small>备用 {m.fallback_id}</small>}
                                </>
                              ) : (
                                <>
                                  {a.plugin && (
                                    <small>
                                      {resolvePluginMeta(a.plugin).title} ({a.plugin})
                                    </small>
                                  )}
                                  {a.url && <small>{a.url}</small>}
                                  {a.path && <small title={a.path}>{fileBaseName(a.path)}</small>}
                                  {a.device && <small>{a.device.toUpperCase()}</small>}
                                  {a.threshold !== undefined && <small>阈值 {a.threshold}</small>}
                                </>
                              )}
                            </div>
                          </div>

                          <div className="row" style={{ gap: 6 }}>
                            {primaryBtn}
                            {secondaryBtn}
                            {moreMenu}
                          </div>
                        </div>
                      )
                    })}
                  </section>
                )
              ) : (
                <section className="surface">
                  <Empty
                    title={`未找到匹配的${label}`}
                    action={
                      activeFilterCount > 0 || filter ? (
                        <button type="button" className="btn-sm" onClick={resetFilters}>
                          <RotateCcw />
                          重置筛选
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="primary btn-sm"
                          onClick={() => setEditorState({ kind })}
                        >
                          <Plus />
                          接入{label}
                        </button>
                      )
                    }
                  />
                </section>
              )}
            </div>

            {/* Bailian Collapsible Right Filter Panel */}
            {filterOpen && (
              <aside className="mkt-filter-panel" aria-label="更多筛选">
                <div className="mkt-filter-head">
                  <strong>更多筛选</strong>
                  <div className="row" style={{ gap: 2 }}>
                    <button
                      type="button"
                      className="icon-btn btn-sm"
                      title="重置筛选"
                      aria-label="重置筛选"
                      onClick={resetFilters}
                    >
                      <RotateCcw />
                    </button>
                    <button
                      type="button"
                      className="icon-btn btn-sm"
                      title="收起筛选"
                      aria-label="收起筛选"
                      onClick={() => setFilterOpen(false)}
                    >
                      <X />
                    </button>
                  </div>
                </div>

                <div className="mkt-filter-group">
                  <div className="mkt-filter-group-title">
                    <SlidersHorizontal />
                    <span>{isModel ? '模型分类' : '算法类型'}</span>
                  </div>
                  <div className="mkt-filter-options">
                    {tabs.map(([id, text]) => (
                      <button
                        key={id}
                        type="button"
                        className={`mkt-filter-option ${tab === id ? 'active' : ''}`}
                        onClick={() => setTab(id)}
                      >
                        <span>{text}</span>
                      </button>
                    ))}
                  </div>
                </div>

                {engineFacets.length > 0 && (
                  <div className="mkt-filter-group">
                    <div className="mkt-filter-group-title">
                      <Layers />
                      <span>推理引擎</span>
                    </div>
                    <div className="mkt-filter-options">
                      <button
                        type="button"
                        className={`mkt-filter-option ${engineFilter === 'all' ? 'active' : ''}`}
                        onClick={() => setEngineFilter('all')}
                      >
                        <span>全部引擎</span>
                        <small>{data[kind].length}</small>
                      </button>
                      {engineFacets.map(([engId, count]) => (
                        <button
                          key={engId}
                          type="button"
                          className={`mkt-filter-option ${engineFilter === engId ? 'active' : ''}`}
                          onClick={() => setEngineFilter(engId)}
                        >
                          <span>{ENGINE_LABEL[engId] ?? engId}</span>
                          <small>{count}</small>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {isModel && (
                  <div className="mkt-filter-group">
                    <div className="mkt-filter-group-title">
                      <Power />
                      <span>运行状态</span>
                    </div>
                    <div className="mkt-filter-options">
                      {(
                        [
                          ['all', '全部状态'],
                          ['enabled', '已启用'],
                          ['deployed', '已部署到节点'],
                          ['disabled', '已禁用'],
                        ] as const
                      ).map(([val, text]) => (
                        <button
                          key={val}
                          type="button"
                          className={`mkt-filter-option ${statusFilter === val ? 'active' : ''}`}
                          onClick={() => setStatusFilter(val)}
                        >
                          <span>{text}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </aside>
            )}
          </div>

          <Pagination
            page={paged.page}
            pageSize={paged.pageSize}
            total={paged.total}
            onPageChange={paged.setPage}
            onPageSizeChange={paged.setPageSize}
            pageSizeOptions={paged.pageSizeOptions}
            unit="个"
            label={label}
            scrollTargetRef={listTopRef}
          />
        </>
      )}

      {editorState && (
        <Editor
          item={editorState.item}
          prefill={editorState.prefill}
          kind={editorState.kind}
          onSaved={(savedKind, savedName) => {
            if (savedKind !== kind) {
              const targetHash = savedKind === 'models' ? '#models' : '#algorithms'
              const targetLabel = savedKind === 'models' ? '模型广场' : '算法与插件'
              notice(`已保存「${savedName}」至${targetLabel}`, 'success', {
                action: {
                  label: '前往查看',
                  onClick: () => navigate(targetHash),
                },
                durationMs: 6000,
              })
            } else {
              notice(`已保存「${savedName}」`, 'success')
            }
          }}
          close={() => setEditorState(undefined)}
        />
      )}
      {test && <TestBench item={test} kind={kind} close={() => setTest(undefined)} />}
      {weightsOpen && <WeightsModal close={() => setWeightsOpen(false)} />}
    </div>
  )
}
