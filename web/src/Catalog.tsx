import { useEffect, useRef, useState } from 'react'
import {
  Boxes,
  Cpu,
  FileUp,
  FlaskConical,
  HardDrive,
  Pencil,
  Play,
  Plus,
  RefreshCcw,
  Search,
  Sparkles,
  Square,
  Trash2,
} from 'lucide-react'
import {
  deleteWeight,
  listWeights,
  request,
  save,
  uploadWeight,
  type Algorithm,
  type Detection,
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
import { EngineMatrix, PluginStudio } from './EnginesAndPlugins'

type Kind = 'models' | 'algorithms'
type Item = Model | Algorithm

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
      notice(
        `已上传权重 ${saved.name}${saved.labels?.length ? `（内置 ${saved.labels.length} 类标签）` : ''}`,
        'success',
      )
      await load()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setUploading(false)
    }
  }

  return (
    <Modal title="权重文件管理 (.onnx / .pt / .om / .rknn / .bmodel / .engine)" size="lg" close={close}>
      <div className="stack-sm">
        <div className="row-between">
          <small>支持国际通用与国产算力权重（ONNX / YOLO / 昇腾 OM / 瑞芯微 RKNN / 算能 BMODEL / TensorRT / 飞桨等），直接同步至在线 Worker。</small>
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
              className="primary pill btn-sm"
              disabled={uploading}
              onClick={() => fileRef.current?.click()}
            >
              <FileUp />
              {uploading ? '正在上传…' : '上传权重文件'}
            </button>
          </div>
        </div>

        {loading ? (
          <Empty title="正在读取权重列表…" />
        ) : weights.length ? (
          <div className="surface" style={{ padding: 0 }}>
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
                  <div className="list-meta">
                    <small>{formatSize(w.size)}</small>
                  </div>
                </div>
                <div className="row">
                  <CopyButton text={w.path} label="复制路径" />
                  <button
                    type="button"
                    className="btn-sm ghost"
                    title={`删除 ${w.name}`}
                    onClick={async () => {
                      if (!confirm(`确认删除权重文件 ${w.name}？`)) return
                      try {
                        await deleteWeight(w.name)
                        notice(`已删除 ${w.name}`, 'success')
                        await load()
                      } catch (e) {
                        notice(e instanceof Error ? e.message : String(e), 'error')
                      }
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <Empty
            title="暂无已上传权重"
            description="支持上传 YOLOv8 / YOLO11 等标准 .onnx 或 .pt 权重文件"
          />
        )}
      </div>
    </Modal>
  )
}

function Editor({ kind, item, close }: { kind: Kind; item?: Item; close: () => void }) {
  const { data, notice, refresh } = useConsole()
  const isModel = kind === 'models'
  const m = item as Model | undefined
  const a = item as Algorithm | undefined
  const [engine, setEngine] = useState<string>(item?.engine ?? (isModel ? 'openai' : 'onnx'))
  const [weightPath, setWeightPath] = useState<string>(item?.path ?? '')
  const [weights, setWeights] = useState<WeightFile[]>([])
  const [uploading, setUploading] = useState(false)
  const [detectedLabels, setDetectedLabels] = useState<number>()
  const fileRef = useRef<HTMLInputElement>(null)
  const isWeights = cvEngines.includes(engine)
  const engines = isModel
    ? [...llmEngines, ...cvEngines, 'mock']
    : [...cvEngines, 'triton', 'plugin', 'http', 'mock']

  const availablePlugins = [...new Set(data.nodes.flatMap((n) => n.plugins))]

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
      setDetectedLabels(saved.labels?.length)
      if (saved.format === 'onnx') setEngine('onnx')
      else if (saved.format === 'pt') setEngine('ultralytics')
      setWeights((prev) => {
        const next = prev.filter((w) => w.name !== saved.name)
        return [...next, saved].sort((x, y) => x.name.localeCompare(y.name))
      })
      notice(
        `已上传 ${saved.name}${saved.labels?.length ? `（已识别 ${saved.labels.length} 类内置标签）` : ''}`,
        'success',
      )
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setUploading(false)
    }
  }

  return (
    <Modal title={(item ? '编辑' : '接入') + (isModel ? '模型' : '算法')} close={close}>
      <Form
        label="保存配置"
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
            })
          } else {
            await save('algorithms', {
              ...config,
              engine: engine as Algorithm['engine'],
              threshold: Number(f.get('threshold')),
              plugin: str(f, 'plugin') || undefined,
              url: str(f, 'url') || undefined,
            })
          }
          close()
          refresh()
          notice(`已保存${isModel ? '模型' : '算法'}配置`, 'success')
        }}
      >
        <Identity
          item={item}
          idPlaceholder={isModel ? '如：qwen-vl 或 yolo-defect' : '如：fire-detector'}
        />

        <div className="pair">
          <label>
            <span>推理引擎</span>
            <select value={engine} onChange={(e) => setEngine(e.target.value)}>
              {engines.map((x) => (
                <option key={x} value={x}>
                  {ENGINE_LABEL[x] ?? x} ({x})
                </option>
              ))}
            </select>
          </label>
          {isWeights && (
            <label>
              <span>运行设备 / 国产算力卡</span>
              <select name="device" defaultValue={item?.device ?? 'auto'}>
                <option value="auto">自动选择 (Auto)</option>
                <option value="cpu">CPU</option>
                <option value="cuda">NVIDIA CUDA GPU</option>
                <option value="ascend">华为昇腾 Ascend NPU</option>
                <option value="rknn">瑞芯微 RKNN NPU</option>
                <option value="sophgo">算能 Sophgo TPU</option>
                <option value="cambricon">寒武纪 MLU</option>
                <option value="hygon">海光 DCU</option>
                <option value="musa">摩尔线程 MUSA</option>
                <option value="metax">沐曦 MACA</option>
                <option value="bpu">地平线 BPU</option>
                <option value="openvino">Intel OpenVINO</option>
                <option value="directml">Windows DirectML</option>
              </select>
            </label>
          )}
          {isModel && !isWeights && (
            <label>
              <span>能力类型</span>
              <select name="type" defaultValue={m?.type ?? 'llm'}>
                <option value="llm">语言模型 (LLM)</option>
                <option value="vlm">多模态视觉 (VLM)</option>
                <option value="embedding">向量嵌入 (Embedding)</option>
                {engine === 'mock' && <option value="cv">视觉检测 (CV)</option>}
              </select>
            </label>
          )}
        </div>

        {isWeights && (
          <>
            <div className="stack-sm">
              <div className="row-between">
                <span className="field-label">权重文件（支持直接上传或选用已有权重）</span>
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
                    {uploading ? '正在上传…' : '上传权重文件'}
                  </button>
                </div>
              </div>
              {weights.length > 0 && (
                <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
                  {weights.map((w) => {
                    const active = weightPath === w.path
                    return (
                      <button
                        key={w.name}
                        type="button"
                        className={active ? 'btn-sm primary' : 'btn-sm'}
                        onClick={() => {
                          setWeightPath(w.path)
                          if (w.format === 'onnx') setEngine('onnx')
                          else if (w.format === 'pt') setEngine('ultralytics')
                        }}
                      >
                        {w.name} ({formatSize(w.size)})
                      </button>
                    )
                  })}
                </div>
              )}
              <label>
                <span>Worker 权重路径</span>
                <input
                  required
                  name="path"
                  value={weightPath}
                  onChange={(e) => setWeightPath(e.target.value)}
                  placeholder={engine === 'onnx' ? 'weights/yolo11s.onnx' : 'weights/yolo11n.pt'}
                />
              </label>
            </div>
            <label>
              <span>分类标签（逗号分隔，留空自动读取模型内置标签）</span>
              <input
                name="labels"
                placeholder="留空自动使用模型内置类别（如 COCO 80 类）"
                defaultValue={item?.labels?.join(', ')}
              />
              {detectedLabels ? (
                <small>当前权重已内置 {detectedLabels} 个分类标签，留空即可自动识别。</small>
              ) : null}
            </label>
          </>
        )}

        {isModel && !isWeights && engine !== 'mock' && (
          <>
            <label>
              <span>上游模型标识</span>
              <input
                name="model"
                defaultValue={m?.model}
                placeholder={engine === 'anthropic' ? 'claude-sonnet-4-20250514' : 'gpt-4o-mini / Qwen2.5-VL'}
                required
              />
            </label>
            <div className="pair">
              <label>
                <span>API 地址（可选）</span>
                <input
                  name="base_url"
                  type="url"
                  defaultValue={m?.base_url}
                  placeholder="留空使用默认地址"
                />
              </label>
              <label>
                <span>密钥环境变量名</span>
                <input
                  name="key_env"
                  pattern="[A-Za-z_][A-Za-z0-9_]*"
                  defaultValue={m?.key_env}
                  placeholder={engine === 'anthropic' ? 'ANTHROPIC_API_KEY' : 'OPENAI_API_KEY'}
                />
              </label>
            </div>
          </>
        )}

        {isModel && !isWeights && (
          <label>
            <span>容灾备用模型</span>
            <select name="fallback_id" defaultValue={m?.fallback_id ?? ''}>
              <option value="">不启用备用模型</option>
              <Options items={data.models.filter((x) => x.id !== item?.id)} />
            </select>
          </label>
        )}

        {engine === 'plugin' && (
          <label>
            <span>Worker 插件名称</span>
            <input
              list="plugins"
              name="plugin"
              defaultValue={a?.plugin}
              placeholder={availablePlugins[0] ?? '如：intrusion'}
              required
            />
            <datalist id="plugins">
              {availablePlugins.map((p) => (
                <option key={p} value={p} />
              ))}
            </datalist>
            <small>
              已上报插件：{availablePlugins.length ? availablePlugins.join('、') : '暂无'}
            </small>
          </label>
        )}

        {engine === 'http' && (
          <label>
            <span>HTTP 推理地址</span>
            <input
              type="url"
              name="url"
              defaultValue={a?.url}
              placeholder="http://127.0.0.1:9000/detect"
              required
            />
          </label>
        )}

        {!isModel && (
          <label>
            <span>默认置信度阈值（0 ~ 1）</span>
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

  const chatReply =
    (
      result as {
        choices?: { message?: { content?: string } }[]
      }
    )?.choices?.[0]?.message?.content

  const chatUsage = (
    result as {
      usage?: { prompt_tokens?: number; completion_tokens?: number }
    }
  )?.usage

  const embedVec = (
    result as {
      data?: { embedding?: number[] }[]
    }
  )?.data?.[0]?.embedding

  return (
    <Modal title={`在线测试 · ${item.name}`} size="lg" close={close}>
      <Form
        label="发送请求"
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
            <span>{type === 'embedding' ? '待向量化文本' : '测试提示词'}</span>
            <textarea
              name="text"
              defaultValue={
                type === 'vlm'
                  ? '请描述图片中的主要目标，并判断是否存在安全异常。'
                  : type === 'embedding'
                    ? '发现烟火时应按现场预案立即上报并组织疏散。'
                    : '你好，请简短说明你当前的能力与适用场景。'
              }
              required
            />
          </label>
        )}
        {(type === 'cv' || type === 'vlm') && <Upload label="测试图片" onPreview={setPreview} />}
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
                <strong>回复</strong>
                <div className="row">
                  {chatUsage && (
                    <Badge tone="neutral">
                      Token {chatUsage.prompt_tokens ?? 0} / {chatUsage.completion_tokens ?? 0}
                    </Badge>
                  )}
                  <CopyButton text={chatReply} label="复制" />
                </div>
              </div>
              <p className="whitespace-pre-wrap">{chatReply}</p>
            </div>
          )}

          {embedVec && (
            <div className="result-block">
              <div className="result-block-head">
                <strong>向量输出</strong>
                <Badge tone="info">{embedVec.length} 维</Badge>
              </div>
              <code className="muted-code">
                [{embedVec.slice(0, 8).map((n) => n.toFixed(4)).join(', ')}
                {embedVec.length > 8 ? ', ...' : ''}]
              </code>
            </div>
          )}

          <Json value={result} collapsible label="查看原始返回" />
        </div>
      )}
    </Modal>
  )
}

export default function Catalog({ kind }: { kind: Kind }) {
  const { data, refresh, notice } = useConsole()
  const [editor, setEditor] = useState<Item | null>()
  const [test, setTest] = useState<Item>()
  const [weightsOpen, setWeightsOpen] = useState(false)
  const [filter, setFilter] = useState('')
  const [tab, setTab] = useState('all')

  const isModel = kind === 'models'
  const label = isModel ? '模型' : '算法'
  const Icon = isModel ? Boxes : Cpu

  const tabs = isModel
    ? [
        ['all', '全部'],
        ['chat', '语言 / 多模态'],
        ['embedding', '向量嵌入'],
        ['cv', '视觉权重'],
      ]
    : [
        ['all', '全部'],
        ['weights', '本地权重'],
        ['plugin', 'Worker 插件'],
        ['http', 'HTTP 接口'],
        ['mock', '演示'],
      ]

  const items = data[kind].filter((i) => {
    const m = i as Model
    if (tab !== 'all') {
      if (isModel) {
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

  return (
    <div className="stack">
      {isModel ? <EngineMatrix /> : <PluginStudio />}
      <section className="surface surface-tight">
        <div className="toolbar">
          <div className="row">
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
                placeholder={`搜索${label}名称、ID 或引擎`}
                aria-label={`搜索${label}`}
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              />
            </div>
          </div>

          <div className="row">
            <button type="button" className="btn-sm" onClick={() => setWeightsOpen(true)}>
              <FileUp />
              管理权重
            </button>
            {!isModel && (
              <Action
                size="sm"
                run={async () => {
                  const r = await request<{ plugins: string[] }>('algorithms/reload', {})
                  notice('已重载插件：' + (r.plugins.join('、') || '无'), 'success')
                  refresh()
                }}
              >
                <RefreshCcw />
                重载插件
              </Action>
            )}
            <button type="button" className="primary pill btn-sm" onClick={() => setEditor(null)}>
              <Plus />
              接入{label}
            </button>
          </div>
        </div>

        {items.length ? (
          <div>
            {items.map((i) => {
              const m = i as Model
              const a = i as Algorithm
              const deployable = isModel && (m.type === 'cv' || cvEngines.includes(m.engine))
              const isChatModel = isModel && (!m.type || m.type === 'llm' || m.type === 'vlm')
              const locked = Boolean(isModel && m.deployed_on)
              return (
                <div className="list-row" key={i.id}>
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
                      {locked && <Badge tone="success">已部署 · {m.deployed_on}</Badge>}
                    </div>
                    <div className="list-meta">
                      {isModel ? (
                        <>
                          {m.model && <small>上游 {m.model}</small>}
                          {m.path && <small>权重 {m.path}</small>}
                          {m.base_url && <small>{m.base_url}</small>}
                          {m.fallback_id && <small>备用 {m.fallback_id}</small>}
                        </>
                      ) : (
                        <>
                          {a.plugin && <small>插件 {a.plugin}</small>}
                          {a.url && <small>{a.url}</small>}
                          {a.path && <small>权重 {a.path}</small>}
                          {a.device && <small>{a.device.toUpperCase()}</small>}
                          {a.threshold !== undefined && <small>阈值 {a.threshold}</small>}
                        </>
                      )}
                    </div>
                  </div>

                  <div className="row">
                    {deployable && (
                      <Action
                        size="sm"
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
                    {isChatModel && (
                      <a className="button btn-sm" href={'#playground/' + i.id}>
                        <Sparkles />
                        实验室
                      </a>
                    )}
                    <button type="button" className="btn-sm ghost" onClick={() => setTest(i)}>
                      <FlaskConical />
                      单次测试
                    </button>
                    <button
                      type="button"
                      className="btn-sm ghost"
                      disabled={locked}
                      title={locked ? '模型部署中，请先卸载后再编辑' : '编辑配置'}
                      onClick={() => setEditor(i)}
                    >
                      <Pencil />
                      编辑
                    </button>
                    <Delete
                      kind={kind}
                      item={i}
                      disabled={locked}
                      title={locked ? '模型部署中，请先卸载后再删除' : '删除 ' + i.name}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        ) : (
          <Empty
            title={filter || tab !== 'all' ? `没有匹配的${label}` : `暂无${label}`}
            action={
              !filter && tab === 'all' ? (
                <button type="button" className="primary pill" onClick={() => setEditor(null)}>
                  <Plus />
                  接入{label}
                </button>
              ) : undefined
            }
          />
        )}
      </section>

      {editor !== undefined && (
        <Editor item={editor ?? undefined} kind={kind} close={() => setEditor(undefined)} />
      )}
      {test && <TestBench item={test} kind={kind} close={() => setTest(undefined)} />}
      {weightsOpen && <WeightsModal close={() => setWeightsOpen(false)} />}
    </div>
  )
}
