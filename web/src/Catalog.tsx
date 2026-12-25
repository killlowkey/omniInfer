import { useEffect, useMemo, useRef, useState } from 'react'
import {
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
  Layers,
  LayoutGrid,
  List,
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
  getEngines,
  listPlugins,
  listWeights,
  request,
  save,
  setModelDisabled,
  uploadWeight,
  type Algorithm,
  type Detection,
  type EngineDescriptor,
  type Model,
  type PluginInfo,
  type WeightFile,
} from './api'
import {
  Action,
  Badge,
  CopyButton,
  csv,
  Delete,
  DetectionList,
  Empty,
  ENGINE_LABEL,
  Form,
  identity,
  Identity,
  Json,
  Modal,
  MODEL_TYPE_LABEL,
  Options,
  readImage,
  str,
  Upload,
  useConsole,
} from './ui'
import { defaultModelForEngine, EngineMatrix, PluginStudio, resolvePluginMeta } from './EnginesAndPlugins'
import { Pagination, usePagination } from './Pagination'

type Kind = 'models' | 'algorithms'
type Item = Model | Algorithm
type Prefill = Partial<Model> & Partial<Algorithm>
type ViewMode = 'grid' | 'list'
type StatusFilter = 'all' | 'enabled' | 'deployed' | 'disabled'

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

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${bytes} B`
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
  return (
    <button
      type="button"
      className="mkt-copy-mini"
      title={`复制 ID：${text}`}
      aria-label={`复制 ${text}`}
      onClick={async (e) => {
        e.stopPropagation()
        try {
          await navigator.clipboard.writeText(text)
          setCopied(true)
          notice(`已复制 ${text}`, 'success')
          window.setTimeout(() => setCopied(false), 1400)
        } catch {
          notice('复制失败', 'error')
        }
      }}
    >
      {copied ? <Check style={{ color: 'var(--ok)' }} /> : <Copy />}
    </button>
  )
}

function WeightsModal({ close }: { close: () => void }) {
  const { notice } = useConsole()
  const [weights, setWeights] = useState<WeightFile[]>([])
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [confirmName, setConfirmName] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)

  const load = async () => {
    setLoading(true)
    try {
      setWeights(await listWeights())
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void load()
  }, [])

  async function onPick(file?: File) {
    if (!file) return
    setUploading(true)
    try {
      const saved = await uploadWeight(file)
      notice(`已上传 ${saved.name}`, 'success')
      await load()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setUploading(false)
    }
  }

  return (
    <Modal title="权重管理" size="lg" close={close}>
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
              <FileUp />
              {uploading ? '上传中…' : '上传权重'}
            </button>
          </div>
        </div>

        {loading ? (
          <Empty title="读取中…" />
        ) : weights.length ? (
          <div className="surface surface-tight">
            {weights.map((w) => (
              <div className="list-row" key={w.name}>
                <span className="glyph">
                  <HardDrive />
                </span>
                <div className="grow">
                  <div className="row" style={{ gap: 6 }}>
                    <strong>{w.name}</strong>
                    <Badge tone="info">{w.format.toUpperCase()}</Badge>
                    <span className="mono-pill">{w.path}</span>
                  </div>
                  <small>{formatSize(w.size)}</small>
                </div>
                <div className="row">
                  <CopyButton text={w.path} label="路径" />
                  {confirmName === w.name ? (
                    <button
                      type="button"
                      className="danger btn-sm"
                      onClick={async () => {
                        try {
                          await deleteWeight(w.name)
                          setConfirmName('')
                          notice(`已删除 ${w.name}`, 'success')
                          await load()
                        } catch (e) {
                          notice(e instanceof Error ? e.message : String(e), 'error')
                        }
                      }}
                    >
                      确认删除
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="icon-btn danger-ghost btn-sm"
                      title="删除"
                      onClick={() => setConfirmName(w.name)}
                    >
                      <Trash2 />
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        ) : (
          <Empty title="暂无权重文件" />
        )}
      </div>
    </Modal>
  )
}

function Editor({
  kind,
  item,
  prefill,
  close,
}: {
  kind: Kind
  item?: Item
  prefill?: Prefill
  close: () => void
}) {
  const { data, notice, refresh } = useConsole()
  const isModel = kind === 'models'
  const initial = (item ?? prefill) as Prefill | undefined
  const m = initial as Partial<Model> | undefined
  const a = initial as Partial<Algorithm> | undefined
  const existingAlgo = !isModel ? (item as Algorithm | undefined) : undefined
  const [engine, setEngine] = useState<string>(initial?.engine ?? (isModel ? 'ollama' : 'onnx'))
  const [disabledFlag, setDisabledFlag] = useState<boolean>(Boolean(m?.disabled))
  const [disabledEngines, setDisabledEngines] = useState<Set<string>>(() => new Set(['dashscope']))
  const [weightPath, setWeightPath] = useState<string>(initial?.path ?? '')
  const [weights, setWeights] = useState<WeightFile[]>([])
  const [pluginList, setPluginList] = useState<PluginInfo[]>([])
  const [selectedPlugin, setSelectedPlugin] = useState<string>(a?.plugin ?? '')
  const [uploading, setUploading] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)
  const isWeights = cvEngines.includes(engine)
  const engines = isModel
    ? [...llmEngines, ...cvEngines, 'mock']
    : [...cvEngines, 'triton', 'plugin', 'http', 'mock']

  const availablePlugins = [...new Set([...pluginList.map((p) => p.name), ...data.nodes.flatMap((n) => n.plugins)])]
  const activePluginInfo = pluginList.find((p) => p.name === selectedPlugin)
  const activePluginMeta = selectedPlugin ? resolvePluginMeta(selectedPlugin, activePluginInfo) : undefined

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

  useEffect(() => {
    if (!isModel) return
    const ctrl = new AbortController()
    void getEngines(ctrl.signal)
      .then((res) => {
        setDisabledEngines(new Set(res.engines.filter((e) => e.disabled).map((e) => e.id)))
      })
      .catch(() => {})
    return () => ctrl.abort()
  }, [isModel])

  useEffect(() => {
    if (!isWeights) return
    const ctrl = new AbortController()
    void listWeights(ctrl.signal)
      .then((list) => setWeights(list))
      .catch(() => {})
    return () => ctrl.abort()
  }, [isWeights])

  async function handleWeightUpload(file?: File) {
    if (!file) return
    setUploading(true)
    try {
      const saved = await uploadWeight(file)
      setWeightPath(saved.path)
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
      setUploading(false)
    }
  }

  return (
    <Modal title={(item ? '编辑' : '接入') + (isModel ? '模型' : '算法')} close={close}>
      <Form
        label="保存"
        cancel={close}
        submit={async (f) => {
          const config = {
            ...identity(f, data[kind], item),
            ...(isWeights
              ? {
                  path: str(f, 'path'),
                  device: str(f, 'device') as 'cpu' | 'cuda',
                  labels: csv(str(f, 'labels')),
                }
              : {}),
          }
          if (isModel) {
            await save('models', {
              ...config,
              engine: engine as Model['engine'],
              type: isWeights ? 'cv' : (str(f, 'type') as Model['type']),
              base_url: str(f, 'base_url') || undefined,
              model: str(f, 'model') || undefined,
              key_env: str(f, 'key_env') || undefined,
              fallback_id: str(f, 'fallback_id') || undefined,
              disabled: disabledFlag,
            })
          } else {
            await save('algorithms', {
              ...(existingAlgo
                ? {
                    annotate: existingAlgo.annotate,
                    precision: existingAlgo.precision,
                    iou_threshold: existingAlgo.iou_threshold,
                    classes: existingAlgo.classes,
                    max_det: existingAlgo.max_det,
                    batch_size: existingAlgo.batch_size,
                    tracker: existingAlgo.tracker,
                    roi: existingAlgo.roi,
                    params: existingAlgo.params,
                  }
                : {}),
              ...config,
              engine: engine as Algorithm['engine'],
              threshold: Number(f.get('threshold')),
              plugin: engine === 'plugin' ? str(f, 'plugin') || undefined : undefined,
              url: engine === 'http' || engine === 'triton' ? str(f, 'url') || undefined : undefined,
            })
          }
          close()
          refresh()
          notice('已保存', 'success')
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
            <select value={engine} onChange={(e) => setEngine(e.target.value)}>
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
              <span>设备</span>
              <select name="device" defaultValue={initial?.device ?? 'auto'}>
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
              <span>类型</span>
              <select name="type" defaultValue={m?.type ?? (engine === 'ollama' ? 'vlm' : 'llm')}>
                <option value="llm">LLM</option>
                <option value="vlm">VLM</option>
                <option value="embedding">Embedding</option>
                {engine === 'mock' && <option value="cv">CV</option>}
              </select>
            </label>
          )}
        </div>

        {isWeights && (
          <>
            <div className="stack-sm">
              <div className="row-between">
                <span className="field-label">权重</span>
                <div>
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
                    disabled={uploading}
                    onClick={() => fileRef.current?.click()}
                  >
                    <FileUp />
                    {uploading ? '上传中…' : '上传'}
                  </button>
                </div>
              </div>
              {weights.length > 0 && (
                <div className="row" style={{ gap: 6 }}>
                  {weights.map((w) => (
                    <button
                      key={w.name}
                      type="button"
                      className={weightPath === w.path ? 'btn-sm primary' : 'btn-sm'}
                      onClick={() => {
                        setWeightPath(w.path)
                        if (!cvEngines.includes(engine)) {
                          if (w.format === 'onnx') setEngine('onnx')
                          else if (w.format === 'pt') setEngine('ultralytics')
                        }
                      }}
                    >
                      {w.name}
                    </button>
                  ))}
                </div>
              )}
              <label>
                <span>路径</span>
                <input
                  required
                  name="path"
                  value={weightPath}
                  onChange={(e) => setWeightPath(e.target.value)}
                  placeholder="weights/yolov8n.onnx"
                />
              </label>
            </div>
            <label>
              <span>标签</span>
              <input
                name="labels"
                placeholder="逗号分隔，留空自动识别"
                defaultValue={initial?.labels?.join(', ')}
              />
            </label>
          </>
        )}

        {isModel && !isWeights && engine !== 'mock' && engine !== 'local_vision' && (
          <>
            <label>
              <span>模型标识</span>
              <input
                name="model"
                defaultValue={m?.model}
                placeholder={defaultModelForEngine(engine) ?? 'gpt-4o-mini'}
                required
              />
            </label>
            <div className="pair">
              <label>
                <span>Base URL</span>
                <input
                  name="base_url"
                  type="url"
                  defaultValue={m?.base_url}
                  placeholder={engine === 'ollama' ? 'http://172.16.19.79:11434/v1' : '可选'}
                />
              </label>
              <label>
                <span>密钥环境变量</span>
                <input
                  name="key_env"
                  pattern="[A-Za-z_][A-Za-z0-9_]*"
                  defaultValue={m?.key_env}
                  placeholder={
                    engine === 'ollama'
                      ? '可选（本地无需密钥）'
                      : engine === 'anthropic'
                        ? 'ANTHROPIC_API_KEY'
                        : 'OPENAI_API_KEY'
                  }
                />
              </label>
            </div>
          </>
        )}

        {isModel && !isWeights && (
          <label>
            <span>备用模型</span>
            <select name="fallback_id" defaultValue={m?.fallback_id ?? ''}>
              <option value="">无</option>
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
              onChange={(e) => setDisabledFlag(e.target.checked)}
            />
            <span>禁用此模型（禁用后不参与对话、流程推理与 API 调度）</span>
          </label>
        )}

        {engine === 'plugin' && (
          <div className="stack-sm">
            <label>
              <span>算法插件</span>
              {availablePlugins.length > 0 ? (
                <select
                  name="plugin"
                  value={selectedPlugin || availablePlugins[0]}
                  onChange={(e) => setSelectedPlugin(e.target.value)}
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
                  name="plugin"
                  value={selectedPlugin}
                  onChange={(e) => setSelectedPlugin(e.target.value)}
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
          </div>
        )}

        {(engine === 'http' || engine === 'triton') && (
          <label>
            <span>接口地址</span>
            <input
              type="url"
              name="url"
              defaultValue={a?.url}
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
          <label>
            <span>置信度阈值</span>
            <input
              type="number"
              min="0"
              max="1"
              step="0.01"
              name="threshold"
              defaultValue={a?.threshold ?? 0.25}
              required
            />
          </label>
        )}
      </Form>
    </Modal>
  )
}

function TestBench({ kind, item, close }: { kind: Kind; item: Item; close: () => void }) {
  const { refresh } = useConsole()
  const [result, setResult] = useState<Record<string, unknown>>()
  const [preview, setPreview] = useState<string>()
  const type =
    kind === 'algorithms' || cvEngines.includes(item.engine) ? 'cv' : ((item as Model).type ?? 'llm')

  const chatReply = (
    result as { choices?: { message?: { content?: string } }[] }
  )?.choices?.[0]?.message?.content

  const chatUsage = (
    result as { usage?: { prompt_tokens?: number; completion_tokens?: number } }
  )?.usage

  const embedVec = (
    result as { data?: { embedding?: number[] }[] }
  )?.data?.[0]?.embedding

  return (
    <Modal title={`在线测试 · ${item.name}`} subtitle={item.id} size="lg" close={close}>
      <Form
        label="运行测试"
        cancel={close}
        submit={async (f) => {
          setResult(undefined)
          const model = item.id
          const text = str(f, 'text')
          const image = await readImage(f, type === 'vlm')
          if (type === 'cv') {
            setResult(await request(kind + '/' + model + '/test', { image }))
          } else if (type === 'embedding') {
            setResult(await request('/api/v1/embeddings', { model, input: text }))
          } else {
            const content = image
              ? [
                  { type: 'text', text },
                  { type: 'image_url', image_url: { url: image } },
                ]
              : text
            setResult(
              await request('/api/v1/chat/completions', {
                model,
                messages: [{ role: 'user', content }],
                stream: false,
                max_tokens: 1024,
              }),
            )
          }
          refresh()
        }}
      >
        {type !== 'cv' && (
          <label>
            <span>输入</span>
            <textarea
              name="text"
              defaultValue={
                type === 'vlm'
                  ? '描述画面中的目标并判断是否存在异常。'
                  : type === 'embedding'
                    ? '发现烟火时按应急预案上报并疏散。'
                    : '你好'
              }
              required
            />
          </label>
        )}
        {(type === 'cv' || type === 'vlm') && <Upload label="图片" onPreview={setPreview} />}
      </Form>

      {result && (
        <div className="result-panel">
          {type === 'cv' && (
            <DetectionList
              detections={result.detections as Detection[] | undefined}
              score={typeof result.score === 'number' ? result.score : undefined}
              previewUrl={preview}
            />
          )}

          {chatReply !== undefined && (
            <div className="result-block result-answer">
              <div className="result-block-head">
                <strong>输出</strong>
                <div className="row">
                  {chatUsage && (
                    <Badge tone="neutral">
                      {chatUsage.prompt_tokens ?? 0} / {chatUsage.completion_tokens ?? 0} tok
                    </Badge>
                  )}
                  <CopyButton text={chatReply} />
                </div>
              </div>
              <p className="whitespace-pre-wrap">{chatReply}</p>
            </div>
          )}

          {embedVec && (
            <div className="result-block">
              <div className="result-block-head">
                <strong>向量</strong>
                <Badge tone="info">{embedVec.length}d</Badge>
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
    </Modal>
  )
}

export default function Catalog({ kind }: { kind: Kind }) {
  const { data, refresh, notice } = useConsole()
  const [section, setSection] = useState<'list' | 'extra'>('list')
  const [editorState, setEditorState] = useState<{
    kind: Kind
    item?: Item
    prefill?: Prefill
  }>()
  const [test, setTest] = useState<Item>()
  const [weightsOpen, setWeightsOpen] = useState(false)
  const [filter, setFilter] = useState('')
  const [tab, setTab] = useState('all')
  const [engineFilter, setEngineFilter] = useState('all')
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all')
  const [viewMode, setViewMode] = useState<ViewMode>('grid')
  const [filterOpen, setFilterOpen] = useState(false)

  const isModel = kind === 'models'
  const label = isModel ? '模型' : '算法'
  const Icon = isModel ? Boxes : Cpu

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

  const tabs = isModel
    ? ([
        ['all', '全部'],
        ['vlm', '视觉多模态'],
        ['llm', '大语言'],
        ['embedding', '向量嵌入'],
        ['cv', '视觉检测'],
        ['disabled', '已禁用'],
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
      if (tab !== 'all') {
        if (isModel) {
          if (tab === 'disabled' && !m.disabled) return false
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
      const q = filter.toLowerCase()
      return [
        i.name,
        i.id,
        i.engine,
        ENGINE_LABEL[i.engine],
        m.model,
        m.path,
        m.base_url,
        (i as Algorithm).plugin,
        (i as Algorithm).url,
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase()
        .includes(q)
    })
  }, [data, kind, isModel, tab, engineFilter, statusFilter, filter])

  const activeFilterCount =
    (tab !== 'all' ? 1 : 0) + (engineFilter !== 'all' ? 1 : 0) + (statusFilter !== 'all' ? 1 : 0)

  const resetFilters = () => {
    setTab('all')
    setEngineFilter('all')
    setStatusFilter('all')
    setFilter('')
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
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                placeholder={isModel ? '搜索模型名称、ID、引擎或接口地址…' : '搜索算法名称、权重路径、插件名…'}
                aria-label={`搜索${label}`}
              />
              {filter && (
                <button
                  type="button"
                  className="icon-btn mkt-search-clear"
                  aria-label="清空搜索"
                  onClick={() => setFilter('')}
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
            </div>
          </>
        )}
      </section>

      {/* Bailian Section Bar: Title + Count + Segmented Section + View Switch + Filter Drawer Toggle */}
      <div className="mkt-section-bar">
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
          <PluginStudio onMounted={() => setSection('list')} />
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
                      const deployable = isModel && (m.type === 'cv' || cvEngines.includes(m.engine))
                      const isChatModel = isModel && (!m.type || m.type === 'llm' || m.type === 'vlm')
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
                              {isChatModel && !isDisabled ? (
                                <a
                                  href={'#playground/' + i.id}
                                  className="mkt-card-plus"
                                  title="立即在推理实验室体验"
                                  aria-label={`体验 ${i.name}`}
                                >
                                  <Sparkles />
                                </a>
                              ) : (
                                <button
                                  type="button"
                                  className="mkt-card-plus"
                                  disabled={isDisabled}
                                  title={isDisabled ? '模型已禁用' : '在线测试'}
                                  aria-label={`测试 ${i.name}`}
                                  onClick={() => setTest(i)}
                                >
                                  <FlaskConical />
                                </button>
                              )}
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
                            {!isModel && a.device && (
                              <Badge tone="neutral">{a.device.toUpperCase()}</Badge>
                            )}
                          </div>

                          <div className="mkt-card-metrics">
                            <div className="mkt-metric">
                              <strong title={m.model || a.plugin || engName}>
                                {isModel ? m.model || typeTag : a.threshold !== undefined ? a.threshold : '0.25'}
                              </strong>
                              <small>{isModel ? '调用模型标识' : '置信度阈值'}</small>
                            </div>
                            <div className="mkt-metric">
                              <strong>
                                {isModel
                                  ? locked
                                    ? m.deployed_on
                                    : isDisabled
                                      ? '已停用'
                                      : '就绪'
                                  : a.device
                                    ? a.device.toUpperCase()
                                    : 'AUTO'}
                              </strong>
                              <small>{isModel ? '运行状态' : '计算设备'}</small>
                            </div>
                          </div>

                          <div className="mkt-card-actions">
                            <div className="row" style={{ gap: 6 }}>
                              {isModel && isDisabled ? (
                                <Action
                                  size="sm"
                                  run={async () => {
                                    await setModelDisabled(i.id, false)
                                    refresh()
                                    notice(`已启用 ${i.name}`, 'success')
                                  }}
                                >
                                  <Power />
                                  启用模型
                                </Action>
                              ) : isChatModel ? (
                                <a className="button btn-sm primary" href={'#playground/' + i.id}>
                                  <Sparkles />
                                  立即体验
                                </a>
                              ) : (
                                <button
                                  type="button"
                                  className="btn-sm primary"
                                  disabled={isDisabled}
                                  onClick={() => setTest(i)}
                                >
                                  <FlaskConical />
                                  在线测试
                                </button>
                              )}

                              {deployable && !isDisabled && (
                                <Action
                                  size="sm"
                                  run={async () => {
                                    await request('models/' + i.id + (m.deployed_on ? '/unload' : '/load'), {})
                                    refresh()
                                    notice(
                                      m.deployed_on ? `已卸载 ${i.name}` : `已部署 ${i.name}`,
                                      'success',
                                    )
                                  }}
                                >
                                  {m.deployed_on ? <Square /> : <Play />}
                                  {m.deployed_on ? '卸载' : '部署'}
                                </Action>
                              )}
                            </div>

                            <div className="row" style={{ gap: 2 }}>
                              {isChatModel && !isDisabled && (
                                <button
                                  type="button"
                                  className="icon-btn btn-sm"
                                  title="接口测试"
                                  aria-label={`接口测试 ${i.name}`}
                                  onClick={() => setTest(i)}
                                >
                                  <FlaskConical />
                                </button>
                              )}
                              {isModel && !isDisabled && (
                                <Action
                                  size="sm"
                                  variant="ghost"
                                  disabled={locked}
                                  title={locked ? '需先卸载' : '禁用模型'}
                                  run={async () => {
                                    await setModelDisabled(i.id, true)
                                    refresh()
                                    notice(`已禁用 ${i.name}`, 'success')
                                  }}
                                >
                                  <Ban />
                                </Action>
                              )}
                              <button
                                type="button"
                                className="icon-btn btn-sm"
                                disabled={locked}
                                title={locked ? '需先卸载' : '编辑'}
                                aria-label={`编辑 ${i.name}`}
                                onClick={() => setEditorState({ kind, item: i })}
                              >
                                <Pencil />
                              </button>
                              <Delete
                                kind={kind}
                                item={i}
                                disabled={locked}
                                title={locked ? '需先卸载' : '删除'}
                              />
                            </div>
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
                      const deployable = isModel && (m.type === 'cv' || cvEngines.includes(m.engine))
                      const isChatModel = isModel && (!m.type || m.type === 'llm' || m.type === 'vlm')
                      const locked = Boolean(isModel && m.deployed_on)
                      const isDisabled = Boolean(isModel && m.disabled)
                      const accent = getCardAccent(kind, i)
                      const AccentIcon = accent.icon
                      return (
                        <div className={`list-row${isDisabled ? ' is-disabled' : ''}`} key={i.id}>
                          <span
                            className="glyph"
                            style={{ background: accent.bg, color: accent.color }}
                          >
                            <AccentIcon />
                          </span>
                          <div className="grow">
                            <div className="row" style={{ gap: 6 }}>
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
                                  {m.path && <small>{m.path}</small>}
                                  {m.base_url && <small>{m.base_url}</small>}
                                  {m.fallback_id && <small>备用 {m.fallback_id}</small>}
                                </>
                              ) : (
                                <>
                                  {a.plugin && <small>{a.plugin}</small>}
                                  {a.url && <small>{a.url}</small>}
                                  {a.path && <small>{a.path}</small>}
                                  {a.device && <small>{a.device.toUpperCase()}</small>}
                                  {a.threshold !== undefined && <small>阈值 {a.threshold}</small>}
                                </>
                              )}
                            </div>
                          </div>

                          <div className="row">
                            {isModel && (
                              <Action
                                size="sm"
                                variant={isDisabled ? 'default' : 'ghost'}
                                disabled={locked && !isDisabled}
                                title={
                                  locked && !isDisabled ? '需先卸载' : isDisabled ? '启用模型' : '禁用模型'
                                }
                                run={async () => {
                                  await setModelDisabled(i.id, !isDisabled)
                                  refresh()
                                  notice(
                                    isDisabled ? `已启用 ${i.name}` : `已禁用 ${i.name}`,
                                    'success',
                                  )
                                }}
                              >
                                {isDisabled ? <Power /> : <Ban />}
                                {isDisabled ? '启用' : '禁用'}
                              </Action>
                            )}
                            {deployable && (
                              <Action
                                size="sm"
                                disabled={isDisabled && !m.deployed_on}
                                title={isDisabled && !m.deployed_on ? '模型已禁用' : undefined}
                                run={async () => {
                                  await request('models/' + i.id + (m.deployed_on ? '/unload' : '/load'), {})
                                  refresh()
                                  notice(
                                    m.deployed_on ? `已卸载 ${i.name}` : `已部署 ${i.name}`,
                                    'success',
                                  )
                                }}
                              >
                                {m.deployed_on ? <Square /> : <Play />}
                                {m.deployed_on ? '卸载' : '部署'}
                              </Action>
                            )}
                            {isChatModel &&
                              (isDisabled ? (
                                <button type="button" className="btn-sm" disabled title="模型已禁用">
                                  <Sparkles />
                                  体验
                                </button>
                              ) : (
                                <a className="button btn-sm primary" href={'#playground/' + i.id}>
                                  <Sparkles />
                                  体验
                                </a>
                              ))}
                            <button
                              type="button"
                              className="btn-sm ghost"
                              disabled={isDisabled}
                              title={isDisabled ? '模型已禁用' : '测试'}
                              onClick={() => setTest(i)}
                            >
                              <FlaskConical />
                              测试
                            </button>
                            <button
                              type="button"
                              className="btn-sm ghost"
                              disabled={locked}
                              title={locked ? '需先卸载' : '编辑'}
                              onClick={() => setEditorState({ kind, item: i })}
                            >
                              <Pencil />
                              编辑
                            </button>
                            <Delete
                              kind={kind}
                              item={i}
                              disabled={locked}
                              title={locked ? '需先卸载' : '删除'}
                            />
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

            {/* Bailian Collapsible Right Filter Panel ("更多筛选") */}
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
          />
        </>
      )}

      {editorState && (
        <Editor
          item={editorState.item}
          prefill={editorState.prefill}
          kind={editorState.kind}
          close={() => setEditorState(undefined)}
        />
      )}
      {test && <TestBench item={test} kind={kind} close={() => setTest(undefined)} />}
      {weightsOpen && <WeightsModal close={() => setWeightsOpen(false)} />}
    </div>
  )
}
