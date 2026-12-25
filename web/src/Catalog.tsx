import { useEffect, useRef, useState } from 'react'
import {
  Ban,
  Boxes,
  Code2,
  Cpu,
  FileUp,
  FlaskConical,
  HardDrive,
  Layers,
  Pencil,
  Play,
  Plus,
  Power,
  RefreshCcw,
  Search,
  Sparkles,
  Square,
  Trash2,
} from 'lucide-react'
import {
  deleteWeight,
  getEngines,
  listWeights,
  request,
  save,
  setModelDisabled,
  uploadWeight,
  type Algorithm,
  type Detection,
  type EngineDescriptor,
  type Model,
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
import { defaultModelForEngine, EngineMatrix, PluginStudio } from './EnginesAndPlugins'
import { Pagination, usePagination } from './Pagination'

type Kind = 'models' | 'algorithms'
type Item = Model | Algorithm
type Prefill = Partial<Model> & Partial<Algorithm>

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
  const [uploading, setUploading] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)
  const isWeights = cvEngines.includes(engine)
  const engines = isModel
    ? [...llmEngines, ...cvEngines, 'mock']
    : [...cvEngines, 'triton', 'plugin', 'http', 'mock']

  const availablePlugins = [...new Set(data.nodes.flatMap((n) => n.plugins))]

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
              style={{ width: 'auto' }}
            />
            <span>禁用此模型（禁用后不参与对话、流程推理与 API 调度）</span>
          </label>
        )}

        {engine === 'plugin' && (
          <label>
            <span>插件名</span>
            <input
              list="plugins"
              name="plugin"
              defaultValue={a?.plugin}
              placeholder={availablePlugins[0] ?? 'intrusion'}
              required
            />
            <datalist id="plugins">
              {availablePlugins.map((p) => (
                <option key={p} value={p} />
              ))}
            </datalist>
          </label>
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
    <Modal title={`测试 · ${item.name}`} size="lg" close={close}>
      <Form
        label="运行"
        cancel={close}
        submit={async (f) => {
          setResult(undefined)
          const model = item.id
          const text = str(f, 'text')
          const image = await readImage(f, type === 'vlm')
          if (type === 'cv') {
            setResult(await request(kind + '/' + model + '/test', { image }))
          } else if (type === 'embedding') {
            setResult(await request('/v1/embeddings', { model, input: text }))
          } else {
            const content = image
              ? [
                  { type: 'text', text },
                  { type: 'image_url', image_url: { url: image } },
                ]
              : text
            setResult(
              await request('/v1/chat/completions', {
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
    ? [
        ['all', '全部'],
        ['chat', 'LLM / VLM'],
        ['embedding', 'Embedding'],
        ['cv', '视觉'],
        ['disabled', '已禁用'],
      ]
    : [
        ['all', '全部'],
        ['weights', '权重'],
        ['triton', 'Triton'],
        ['plugin', '插件'],
        ['http', 'HTTP'],
        ['mock', '演示'],
      ]

  const items = data[kind].filter((i) => {
    const m = i as Model
    if (tab !== 'all') {
      if (isModel) {
        if (tab === 'disabled' && !m.disabled) return false
        if (tab === 'chat' && !(!m.type || m.type === 'llm' || m.type === 'vlm')) return false
        if (tab === 'embedding' && m.type !== 'embedding') return false
        if (tab === 'cv' && !(m.type === 'cv' || cvEngines.includes(m.engine))) return false
      } else {
        if (tab === 'weights' && !cvEngines.includes(i.engine)) return false
        if (tab !== 'weights' && i.engine !== tab) return false
      }
    }
    if (!filter.trim()) return true
    const q = filter.toLowerCase()
    return [i.name, i.id, i.engine, m.model, m.path, (i as Algorithm).plugin, (i as Algorithm).url]
      .filter(Boolean)
      .join(' ')
      .toLowerCase()
      .includes(q)
  })

  const paged = usePagination(items, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
    resetDeps: [kind, tab, filter],
  })

  return (
    <div className="stack">
      <div className="row-between">
        <div className="tabs" role="tablist">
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

        <div className="row">
          <button type="button" className="btn-sm" onClick={() => setWeightsOpen(true)}>
            <FileUp />
            权重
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
        </div>
      </div>

      {section === 'extra' ? (
        isModel ? <EngineMatrix onQuickAdd={handleEngineQuickAdd} /> : <PluginStudio />
      ) : (
        <>
          <section className="surface surface-tight">
          <div className="toolbar">
            <div className="tabs" role="tablist">
              {tabs.map(([id, text]) => (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  className="tab-btn"
                  aria-selected={tab === id}
                  onClick={() => setTab(id)}
                >
                  {text}
                </button>
              ))}
            </div>
            <div className="search-box">
              <Search />
              <input
                type="search"
                placeholder={`搜索${label}`}
                aria-label={`搜索${label}`}
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              />
            </div>
          </div>

          {items.length ? (
            <div>
              {paged.pageItems.map((i) => {
                const m = i as Model
                const a = i as Algorithm
                const deployable = isModel && (m.type === 'cv' || cvEngines.includes(m.engine))
                const isChatModel = isModel && (!m.type || m.type === 'llm' || m.type === 'vlm')
                const locked = Boolean(isModel && m.deployed_on)
                const isDisabled = Boolean(isModel && m.disabled)
                return (
                  <div className={`list-row${isDisabled ? ' is-disabled' : ''}`} key={i.id}>
                    <span className="glyph">
                      <Icon />
                    </span>
                    <div className="grow">
                      <div className="row" style={{ gap: 6 }}>
                        <strong>{i.name}</strong>
                        <span className="mono-pill">{i.id}</span>
                        <Badge tone="info">{ENGINE_LABEL[i.engine] ?? i.engine}</Badge>
                        {isModel && m.type && (
                          <Badge tone="neutral">{MODEL_TYPE_LABEL[m.type] ?? m.type.toUpperCase()}</Badge>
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
                          title={locked && !isDisabled ? '需先卸载' : isDisabled ? '启用模型' : '禁用模型'}
                          run={async () => {
                            await setModelDisabled(i.id, !isDisabled)
                            refresh()
                            notice(isDisabled ? `已启用 ${i.name}` : `已禁用 ${i.name}`, 'success')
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
                            notice(m.deployed_on ? `已卸载 ${i.name}` : `已部署 ${i.name}`, 'success')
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
                            对话
                          </button>
                        ) : (
                          <a className="button btn-sm" href={'#playground/' + i.id}>
                            <Sparkles />
                            对话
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
            </div>
          ) : (
            <Empty
              title={`暂无${label}`}
              action={
                !filter && tab === 'all' ? (
                  <button type="button" className="primary btn-sm" onClick={() => setEditorState({ kind })}>
                    <Plus />
                    接入{label}
                  </button>
                ) : undefined
              }
            />
          )}
          </section>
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
