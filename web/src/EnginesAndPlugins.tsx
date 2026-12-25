import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type KeyboardEvent } from 'react'
import {
  Ban,
  Car,
  CheckCircle2,
  Code2,
  Cpu,
  Eye,
  Flame,
  HardHat,
  Image as ImageIcon,
  Layers,
  Play,
  Plus,
  Power,
  RefreshCw,
  RotateCcw,
  Save,
  ScanSearch,
  Search,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload as UploadIcon,
  X,
} from 'lucide-react'
import {
  ApiError,
  deletePlugin,
  fetchSampleAsBase64,
  getEngines,
  getSampleManifest,
  listPlugins,
  remove,
  request,
  save,
  savePlugin,
  setEngineDisabled,
  type EngineDescriptor,
  type EnginesResponse,
  type InferResult,
  type PluginInfo,
  type PluginParamSpec,
  type SampleImage,
} from './api'
import { Badge, DetectionList, ENGINE_LABEL, Empty, Json, useConsole } from './ui'
import { Pagination, usePagination } from './Pagination'

export type ResolvedPluginMeta = {
  name: string
  title: string
  category: string
  description: string
  scene: string
  outputs: string[]
  supportedLabels: string[]
  defaultVlmPrompt: string
  recommendedSample: string
  requiresBaseModel: boolean
  builtin: boolean
  accentBg: string
  accentColor: string
  icon: typeof Cpu
}

type BuiltinPluginFallback = Omit<ResolvedPluginMeta, 'name' | 'builtin'>

export const BUILTIN_PLUGIN_META: Record<string, BuiltinPluginFallback> = {
  object_detect: {
    title: '通用目标检测',
    category: '基础感知',
    description: '基于所选 CV 引擎实时检出画面中的行人、车辆与常见物品，支持灵活勾选目标类别与置信度阈值。',
    scene: '园区安防、周界巡检、仓储盘点、交通卡口及通用目标监测',
    outputs: ['detections（目标框与类别）', 'counts（分类计数）', 'total（目标总数）'],
    supportedLabels: [
      'person',
      'car',
      'truck',
      'bus',
      'motorcycle',
      'bicycle',
      'backpack',
      'handbag',
      'suitcase',
      'cell phone',
      'bottle',
      'chair',
      'dog',
      'cat',
    ],
    defaultVlmPrompt:
      '请复核画面中小模型检出的目标是否真实存在且符合异常告警条件，排除海报、倒影、误检和正常背景干扰，返回 JSON {confirmed, confidence, risk_level, description, reason}。',
    recommendedSample: '/samples/cctv_plaza.jpg',
    requiresBaseModel: true,
    accentBg: 'rgba(6, 182, 212, 0.12)',
    accentColor: '#0891b2',
    icon: Eye,
  },
  defect_inspect: {
    title: '产线表面缺陷检测',
    category: '工业质检',
    description: '基于自适应高斯滤波与局部对比度轮廓提取，识别产线产品表面划痕与异物，并自动输出 A/B/C 质量分级。',
    scene: '工业产线质检、瓶装/金属/包装件外观异常巡检（纯 CV 算法，无需额外检测权重）',
    outputs: ['scratch（划痕）', 'surface_anomaly（表面异物）', 'grade（A/B/C 质量等级）'],
    supportedLabels: ['scratch', 'surface_anomaly'],
    defaultVlmPrompt:
      '请复核工业产线产品表面是否存在真实划痕、破损或异物缺陷，排除反光与阴影干扰，返回 JSON {confirmed, confidence, risk_level, description, reason}。',
    recommendedSample: '/samples/factory_conveyor.jpg',
    requiresBaseModel: false,
    accentBg: 'rgba(13, 148, 136, 0.11)',
    accentColor: '#0d9488',
    icon: ScanSearch,
  },
  fire_smoke: {
    title: '烟火融合检测',
    category: '消防安全',
    description: '结合高饱和明焰色域与灰白低饱和烟雾轮廓双特征校验，实时识别初期明火与烟雾并触发火警。',
    scene: '工业园区、仓储库房、配电间及施工现场火灾隐患监测（纯 CV 算法，无需额外检测权重）',
    outputs: ['fire（明火区域）', 'smoke（烟雾区域）', 'alarm（火警标志）'],
    supportedLabels: ['fire', 'smoke'],
    defaultVlmPrompt:
      '请复核监控画面是否出现真实明火或烟雾隐患，排除夕阳反光、橙色灯光、蒸汽水雾与警示标识误报，返回 JSON {confirmed, confidence, risk_level, description, reason}。',
    recommendedSample: '/samples/factory_worker_zone.jpg',
    requiresBaseModel: false,
    accentBg: 'rgba(239, 68, 68, 0.1)',
    accentColor: '#dc2626',
    icon: Flame,
  },
  intrusion: {
    title: '区域入侵与越界检测',
    category: '周界安防',
    description: '结合目标检测与自定义矩形/多边形 ROI 区域过滤，实时判断指定目标（默认人员）是否闯入禁区。',
    scene: '园区周界、变电站、仓库禁区及危险作业区闯入告警（可独立运行或串联上游检测器）',
    outputs: ['person 等目标框', 'intrusion（是否入侵）', 'count（入侵目标数）'],
    supportedLabels: ['person', 'car', 'truck', 'motorcycle', 'bicycle'],
    defaultVlmPrompt:
      '请复核监控禁区内是否存在异常人员或车辆越界入侵行为，结合周边环境与时序变化排除误检，返回 JSON {confirmed, confidence, risk_level, description, reason}。',
    recommendedSample: '/samples/cctv_plaza.jpg',
    requiresBaseModel: true,
    accentBg: 'rgba(91, 80, 236, 0.11)',
    accentColor: '#5b50ec',
    icon: ShieldAlert,
  },
  ppe_safety: {
    title: '安全帽与反光衣合规检测',
    category: '安全生产',
    description: '先定位画面中的作业人员，再分别分析头部工业安全帽与躯干高可见度反光背心的佩戴合规性。',
    scene: '建筑工地、工厂车间、电力运维与高危作业区劳保着装合规巡检',
    outputs: ['helmet_ok / no_helmet', 'vest_ok / no_vest', 'violations（违规数）', 'compliant（合规标志）'],
    supportedLabels: ['no_helmet', 'no_vest', 'helmet_ok', 'vest_ok'],
    defaultVlmPrompt:
      '请复核车间或工地作业人员是否未佩戴安全帽或未穿戴反光背心，排除安全帽反光、遮挡或非作业区域人员误报，返回 JSON {confirmed, confidence, risk_level, description, reason}。',
    recommendedSample: '/samples/factory_worker_zone.jpg',
    requiresBaseModel: true,
    accentBg: 'rgba(245, 158, 11, 0.12)',
    accentColor: '#b45309',
    icon: HardHat,
  },
  traffic_count: {
    title: '道路车流统计与拥堵研判',
    category: '智慧交通',
    description: '自动识别画面或 ROI 内的行人、机动车与非机动车分类数量，并按拥堵阈值输出畅通 / 缓行 / 拥堵等级。',
    scene: '城市主干道、园区出入口、卡口监控的车流密度监测与拥堵预警',
    outputs: ['counts（人车分类统计）', 'total（目标总数）', 'congestion（畅通/缓行/拥堵）'],
    supportedLabels: ['person', 'car', 'bus', 'truck', 'motorcycle', 'bicycle'],
    defaultVlmPrompt:
      '请复核道路人车密度、拥堵或违停/逆行等交通异常情况，返回 JSON {confirmed, confidence, risk_level, description, reason}。',
    recommendedSample: '/samples/street_bus.jpg',
    requiresBaseModel: true,
    accentBg: 'rgba(61, 90, 254, 0.1)',
    accentColor: '#3d5afe',
    icon: Car,
  },
}

export function resolvePluginMeta(name: string, info?: Partial<PluginInfo>): ResolvedPluginMeta {
  const preset = BUILTIN_PLUGIN_META[name]
  return {
    name,
    title: info?.title?.trim() || preset?.title || name || '未命名插件',
    category: info?.category?.trim() || preset?.category || '自定义插件',
    description:
      info?.description?.trim() ||
      preset?.description ||
      '自定义 Python 视觉算法插件，可用于扩展后处理规则、业务告警研判或自定义检测逻辑。',
    scene:
      info?.scene?.trim() ||
      preset?.scene ||
      '支持独立加载本地权重运行，或在流程编排中承接上游检测结果进行二次业务分析。',
    outputs: info?.outputs?.length ? info.outputs : (preset?.outputs ?? []),
    supportedLabels: info?.supported_labels?.length
      ? info.supported_labels
      : (preset?.supportedLabels ?? []),
    defaultVlmPrompt: info?.default_vlm_prompt?.trim() || preset?.defaultVlmPrompt || '',
    recommendedSample: info?.recommended_sample?.trim() || preset?.recommendedSample || '/samples/street_bus.jpg',
    requiresBaseModel:
      typeof info?.requires_base_model === 'boolean'
        ? info.requires_base_model
        : (preset?.requiresBaseModel ?? true),
    builtin: Boolean(preset),
    accentBg: preset?.accentBg ?? 'rgba(61, 90, 254, 0.09)',
    accentColor: preset?.accentColor ?? '#3d5afe',
    icon: preset?.icon ?? Cpu,
  }
}

function defaultThresholdFromSchema(schema?: Record<string, PluginParamSpec>): number {
  const val = schema?.threshold?.default
  return typeof val === 'number' && Number.isFinite(val) ? val : 0.25
}

function formatParamDefault(val: unknown): string {
  if (val === undefined || val === null) return '—'
  if (Array.isArray(val)) return JSON.stringify(val)
  if (typeof val === 'object') return JSON.stringify(val)
  return String(val)
}

function extractResultHighlights(res: InferResult): Array<{ label: string; value: string; tone?: 'success' | 'warning' | 'danger' | 'info' | 'neutral' }> {
  const items: Array<{ label: string; value: string; tone?: 'success' | 'warning' | 'danger' | 'info' | 'neutral' }> = []
  if (typeof res.grade === 'string') {
    items.push({
      label: '质检等级',
      value: `${res.grade} 级`,
      tone: res.grade === 'A' ? 'success' : res.grade === 'B' ? 'warning' : 'danger',
    })
  }
  if (typeof res.defect_count === 'number') {
    items.push({ label: '缺陷数量', value: `${res.defect_count} 处`, tone: res.defect_count > 0 ? 'warning' : 'success' })
  }
  if (typeof res.workers === 'number') {
    items.push({ label: '检出人员', value: `${res.workers} 人`, tone: 'info' })
  }
  if (typeof res.violations === 'number') {
    items.push({
      label: '劳保违规',
      value: res.violations > 0 ? `${res.violations} 项违规` : '全部合规',
      tone: res.violations > 0 ? 'danger' : 'success',
    })
  }
  if (typeof res.alarm === 'boolean') {
    items.push({
      label: '火警研判',
      value: res.alarm ? '触发告警' : '未发现火情',
      tone: res.alarm ? 'danger' : 'success',
    })
  }
  if (typeof res.fire_count === 'number' || typeof res.smoke_count === 'number') {
    items.push({
      label: '明火 / 烟雾',
      value: `${Number(res.fire_count ?? 0)} / ${Number(res.smoke_count ?? 0)}`,
      tone: Number(res.fire_count ?? 0) > 0 ? 'danger' : 'neutral',
    })
  }
  if (typeof res.intrusion === 'boolean') {
    items.push({
      label: '入侵状态',
      value: res.intrusion ? `发现闯入 (${Number(res.count ?? res.detections.length)})` : '区域安全',
      tone: res.intrusion ? 'danger' : 'success',
    })
  }
  if (typeof res.congestion === 'string') {
    items.push({
      label: '路况等级',
      value: res.congestion,
      tone: res.congestion === '拥堵' ? 'danger' : res.congestion === '缓行' ? 'warning' : 'success',
    })
  }
  if (typeof res.total === 'number') {
    items.push({ label: '交通目标', value: `${res.total} 个`, tone: 'info' })
  }
  return items
}

const PLUGIN_TEMPLATE = (name: string) => `from typing import Any, ClassVar
from omni_worker.engines import (
    AlgorithmPlugin,
    Data,
    OnnxEngine,
    annotate_frame,
    decode,
    encode,
    find_default_onnx_weight,
    should_annotate,
)
from omni_worker.schemas import AlgorithmSpec


class Plugin(AlgorithmPlugin):
    name = "${name}"
    title = "自定义视觉算法"
    category = "自定义"
    description = "基于基础目标检测器扩展的自定义视觉算法插件"
    scene = "适用于自定义目标过滤、业务规则判定与画面标注"
    outputs: ClassVar[list[str]] = ["detections（检测框）", "custom_count（目标计数）"]
    requires_base_model = True
    version = "1.0.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "threshold": {"type": "number", "default": 0.3, "label": "置信度阈值"},
    }

    def infer(self, data: Data) -> Data:
        if not data.get("image"):
            return {"detections": [], "score": 0.0}
        frame = decode(data["image"])
        weight = find_default_onnx_weight()
        if not weight:
            return {"detections": [], "score": 0.0}
        det = OnnxEngine(
            AlgorithmSpec(
                id="_custom_base",
                name="base",
                engine="onnx",
                path=str(weight),
                threshold=self.spec.threshold or 0.3,
            ),
            path_override=weight,
        )
        res = det.infer({"image": data["image"]})
        detections = res.get("detections", [])
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "engine": f"plugin:{self.name}",
            "custom_count": len(detections),
        }
        if should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(frame, detections, hud_text=f"{self.name.upper()} | {len(detections)}")
            )
        return out
`

const STATUS_LABEL: Record<string, { label: string; tone: 'success' | 'info' | 'warning' | 'neutral' }> = {
  native: { label: '原生', tone: 'success' },
  onnx_compat: { label: 'ONNX 兼容', tone: 'info' },
  remote_ready: { label: 'API 就绪', tone: 'info' },
  sdk_ready: { label: 'SDK 就绪', tone: 'neutral' },
  unavailable: { label: '未安装', tone: 'warning' },
  offline: { label: '离线', tone: 'warning' },
}

const DEFAULT_MODEL_BY_ENGINE: Record<string, string | undefined> = {
  local_vision: undefined,
  openai: 'gpt-4o-mini',
  anthropic: 'claude-sonnet-4-20250514',
  deepseek: 'deepseek-chat',
  dashscope: 'qwen2.5-vl-72b-instruct',
  zhipu: 'glm-4v-plus',
  volcengine: 'doubao-1-5-vision-pro-32k',
  moonshot: 'moonshot-v1-8k',
  siliconflow: 'Qwen/Qwen2.5-VL-72B-Instruct',
  spark: 'generalv3.5',
  ollama: 'qwen3-vl:2b',
  vllm: 'Qwen/Qwen2.5-7B-Instruct',
  sglang: 'Qwen/Qwen2.5-7B-Instruct',
  lmdeploy: 'Qwen/Qwen2.5-7B-Instruct',
  mindie: 'Qwen/Qwen2.5-7B-Instruct',
  xinference: 'qwen2.5-instruct',
  tensorrt_llm: 'Qwen/Qwen2.5-7B-Instruct',
  llama_cpp: 'qwen2.5-7b-instruct',
}

export function defaultModelForEngine(engineId: string): string | undefined {
  if (engineId in DEFAULT_MODEL_BY_ENGINE) return DEFAULT_MODEL_BY_ENGINE[engineId]
  return 'gpt-4o-mini'
}

export function EngineMatrix({ onQuickAdd }: { onQuickAdd?: (eng: EngineDescriptor) => void }) {
  const { refresh, notice } = useConsole()
  const [info, setInfo] = useState<EnginesResponse>()
  const [tab, setTab] = useState<'all' | 'domestic' | 'cv' | 'llm'>('all')
  const [q, setQ] = useState('')
  const [busyId, setBusyId] = useState('')
  const [toggleId, setToggleId] = useState('')

  const reloadEngines = useCallback((signal?: AbortSignal) => {
    getEngines(signal)
      .then(setInfo)
      .catch(() => {})
  }, [])

  useEffect(() => {
    const ctrl = new AbortController()
    reloadEngines(ctrl.signal)
    return () => ctrl.abort()
  }, [reloadEngines])

  async function toggleEngine(eng: EngineDescriptor) {
    setToggleId(eng.id)
    try {
      const nextDisabled = !eng.disabled
      const res = await setEngineDisabled(eng.id, nextDisabled)
      reloadEngines()
      refresh()
      notice(
        nextDisabled
          ? `已禁用 ${eng.name}${res.affected_models > 0 ? `（联动禁用 ${res.affected_models} 个模型）` : ''}`
          : `已启用 ${eng.name}`,
        'success',
      )
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setToggleId('')
    }
  }

  const list = (info?.engines ?? []).filter((e) => {
    if (tab === 'domestic' && !e.domestic) return false
    if (tab === 'cv' && !(e.category === 'cv_general' || e.category === 'cv_domestic' || e.category === 'custom'))
      return false
    if (tab === 'llm' && !e.category.startsWith('llm_')) return false
    if (!q.trim()) return true
    const needle = q.toLowerCase()
    return `${e.name} ${e.id} ${e.vendor}`.toLowerCase().includes(needle)
  })

  const paged = usePagination(list, {
    defaultPageSize: 12,
    pageSizeOptions: [12, 24, 48],
    resetDeps: [tab, q],
  })

  async function quickCreate(eng: EngineDescriptor) {
    if (eng.disabled) {
      notice(`${eng.name} 已禁用，请先启用引擎`, 'error')
      return
    }
    if (onQuickAdd) {
      onQuickAdd(eng)
      return
    }
    setBusyId(eng.id)
    try {
      const isLlm = eng.category.startsWith('llm_')
      if (isLlm) {
        await save('models', {
          id: `model-${eng.id}`.replace(/[^a-zA-Z0-9_-]/g, '-'),
          name: `${eng.name}`,
          type: eng.id === 'local_vision' || eng.id === 'ollama' ? 'vlm' : 'llm',
          engine: eng.id,
          model: defaultModelForEngine(eng.id),
          base_url: eng.default_base_url || undefined,
          key_env: eng.default_key_env || undefined,
        })
        notice(`已接入 ${eng.name}`, 'success')
      } else {
        await save('algorithms', {
          id: `alg-${eng.id}`.replace(/[^a-zA-Z0-9_-]/g, '-'),
          name: `${eng.name}`,
          engine: eng.id,
          path: eng.id === 'plugin' || eng.id === 'http' || eng.id === 'triton' ? undefined : 'weights/yolov8n.onnx',
          plugin: eng.id === 'plugin' ? 'intrusion' : undefined,
          url:
            eng.id === 'triton'
              ? 'http://127.0.0.1:8000/v2/models/yolo/infer'
              : eng.id === 'http'
                ? 'http://127.0.0.1:9000/detect'
                : undefined,
          threshold: 0.28,
          annotate: true,
        })
        notice(`已接入 ${eng.name}`, 'success')
      }
      refresh()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setBusyId('')
    }
  }

  return (
    <>
      <section className="surface surface-tight">
      <div className="toolbar">
        <div className="row">
          <div className="tabs" role="tablist">
            {[
              ['all', `全部 (${info?.engines.length ?? 0})`],
              ['domestic', '国产'],
              ['cv', '视觉'],
              ['llm', '大模型'],
            ].map(([k, label]) => (
              <button
                key={k}
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={tab === k}
                onClick={() => setTab(k as typeof tab)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="search-box">
            <Search />
            <input
              type="search"
              placeholder="筛选引擎"
              aria-label="筛选引擎"
              value={q}
              onChange={(e) => setQ(e.target.value)}
            />
          </div>
        </div>
        {info?.ort_providers?.length ? (
          <span className="mono-pill">{info.ort_providers.join(' / ')}</span>
        ) : null}
      </div>

      <div className="surface-body">
        <div className="engine-grid">
          {paged.pageItems.map((eng) => {
            const st = STATUS_LABEL[eng.runtime_status] ?? STATUS_LABEL.sdk_ready
            const isDisabled = Boolean(eng.disabled)
            return (
              <div key={eng.id} className={`engine-card${isDisabled ? ' is-disabled' : ''}`}>
                <div className="row-between" style={{ alignItems: 'flex-start' }}>
                  <div style={{ minWidth: 0 }}>
                    <strong style={{ fontSize: 15, display: 'block', lineHeight: 1.35 }}>
                      {eng.name}
                    </strong>
                    <small style={{ marginTop: 2 }}>{eng.vendor}</small>
                  </div>
                  <button
                    type="button"
                    className="mkt-card-plus"
                    disabled={isDisabled || busyId === eng.id}
                    title={isDisabled ? '引擎已禁用' : `快速接入 ${eng.name}`}
                    aria-label={`接入 ${eng.name}`}
                    onClick={() => void quickCreate(eng)}
                  >
                    <Plus />
                  </button>
                </div>

                <div className="row" style={{ gap: 6 }}>
                  {isDisabled ? (
                    <Badge tone="danger">已禁用</Badge>
                  ) : (
                    <>
                      {eng.domestic && <Badge tone="warning">国产算力</Badge>}
                      <Badge tone={st.tone}>{st.label}</Badge>
                    </>
                  )}
                  <span className="mono-pill">
                    {eng.weight_exts?.length
                      ? eng.weight_exts.slice(0, 3).join(' ')
                      : eng.default_key_env || '本地推理'}
                  </span>
                </div>

                <div
                  className="row-between"
                  style={{ marginTop: 'auto', paddingTop: 12, borderTop: '1px solid var(--sep)' }}
                >
                  <button
                    type="button"
                    className={isDisabled ? 'btn-sm' : 'btn-sm ghost'}
                    disabled={toggleId === eng.id}
                    onClick={() => void toggleEngine(eng)}
                  >
                    {isDisabled ? <Power /> : <Ban />}
                    {toggleId === eng.id ? '处理中' : isDisabled ? '启用' : '禁用'}
                  </button>
                  <button
                    type="button"
                    className="btn-sm primary"
                    disabled={isDisabled || busyId === eng.id}
                    title={isDisabled ? '引擎已禁用' : '接入'}
                    onClick={() => void quickCreate(eng)}
                  >
                    <Plus />
                    {busyId === eng.id ? '接入中' : '立即接入'}
                  </button>
                </div>
              </div>
            )
          })}
        </div>
      </div>
      </section>
      <Pagination
        page={paged.page}
        pageSize={paged.pageSize}
        total={paged.total}
        onPageChange={paged.setPage}
        onPageSizeChange={paged.setPageSize}
        pageSizeOptions={paged.pageSizeOptions}
        unit="个"
        label="引擎"
      />
    </>
  )
}

export function PluginStudio({ onMounted }: { onMounted?: () => void } = {}) {
  const { data, refresh, notice } = useConsole()
  const [plugins, setPlugins] = useState<PluginInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState('')
  const [selected, setSelected] = useState<string>('')
  const [workspaceTab, setWorkspaceTab] = useState<'overview' | 'code'>('overview')
  const [code, setCode] = useState<string>('')
  const [savedCode, setSavedCode] = useState<string>('')
  const [newName, setNewName] = useState('')
  const [creating, setCreating] = useState(false)
  const [saving, setSaving] = useState(false)
  const [mounting, setMounting] = useState(false)
  const [testing, setTesting] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [samples, setSamples] = useState<SampleImage[]>([])
  const [sampleUrl, setSampleUrl] = useState('/samples/street_bus.jpg')
  const [customImage, setCustomImage] = useState<{ name: string; dataUrl: string; base64: string } | null>(null)
  const [previewMode, setPreviewMode] = useState<'annotated' | 'original'>('annotated')
  const [testOut, setTestOut] = useState<InferResult>()
  const fileInputRef = useRef<HTMLInputElement>(null)
  const selectedRef = useRef(selected)
  selectedRef.current = selected

  const formatPluginError = useCallback((e: unknown) => {
    const msg = e instanceof Error ? e.message : String(e)
    if (
      (e instanceof ApiError && e.status === 403) ||
      /OMNI_ALLOW_PLUGIN_EDIT|plugin edit|disabled|forbidden/i.test(msg)
    ) {
      return `服务端未开启插件在线编辑（请设置环境变量 OMNI_ALLOW_PLUGIN_EDIT=1）：${msg}`
    }
    return msg
  }, [])

  const applyRecommendedSample = useCallback((plugin: PluginInfo | undefined, availableSamples: SampleImage[]) => {
    if (!plugin) return
    const meta = resolvePluginMeta(plugin.name, plugin)
    if (availableSamples.some((s) => s.url === meta.recommendedSample)) {
      setSampleUrl(meta.recommendedSample)
    } else if (availableSamples[0]) {
      setSampleUrl(availableSamples[0].url)
    }
  }, [])

  const loadAll = useCallback(async (preferName?: string) => {
    setLoading(true)
    try {
      const list = await listPlugins()
      setPlugins(list)
      const desired = preferName ?? selectedRef.current
      const hit = list.find((p) => p.name === desired) ?? list[0]
      if (hit) {
        setSelected(hit.name)
        setCode(hit.code)
        setSavedCode(hit.code)
      } else {
        setSelected('')
        setCode('')
        setSavedCode('')
      }
      return list
    } catch {
      return []
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let active = true
    Promise.all([loadAll(), getSampleManifest()]).then(([list, manifest]) => {
      if (!active) return
      setSamples(manifest.images)
      const hit = list.find((p) => p.name === selectedRef.current) ?? list[0]
      if (hit) {
        applyRecommendedSample(hit, manifest.images)
      } else if (manifest.images[0]) {
        setSampleUrl(manifest.images[0].url)
      }
    })
    return () => {
      active = false
    }
  }, [applyRecommendedSample, loadAll])

  const activePlugin = useMemo(
    () => plugins.find((p) => p.name === selected),
    [plugins, selected],
  )

  const activeMeta = useMemo(
    () => resolvePluginMeta(creating ? newName || 'custom_algo' : selected, creating ? undefined : activePlugin),
    [activePlugin, creating, newName, selected],
  )

  const mountedByPlugin = useMemo(() => {
    const map = new Map<string, (typeof data.algorithms)[number]>()
    for (const alg of data.algorithms) {
      if (alg.engine === 'plugin' && alg.plugin && !map.has(alg.plugin)) {
        map.set(alg.plugin, alg)
      }
    }
    return map
  }, [data.algorithms])

  const filteredPlugins = useMemo(() => {
    const q = search.trim().toLowerCase()
    if (!q) return plugins
    return plugins.filter((p) => {
      const m = resolvePluginMeta(p.name, p)
      return [p.name, m.title, m.category, m.description, m.scene, ...m.outputs]
        .join(' ')
        .toLowerCase()
        .includes(q)
    })
  }, [plugins, search])

  const isDirty = creating || code !== savedCode
  const mountedAlg = !creating && selected ? mountedByPlugin.get(selected) : undefined

  function pickPlugin(p: PluginInfo) {
    setCreating(false)
    setConfirmDelete(false)
    setSelected(p.name)
    setCode(p.code)
    setSavedCode(p.code)
    setTestOut(undefined)
    setPreviewMode('annotated')
    if (!customImage) {
      applyRecommendedSample(p, samples)
    }
  }

  function startCreate() {
    const slug = 'custom_algo'
    const tpl = PLUGIN_TEMPLATE(slug)
    setCreating(true)
    setConfirmDelete(false)
    setNewName(slug)
    setSelected(slug)
    setCode(tpl)
    setSavedCode('')
    setTestOut(undefined)
    setWorkspaceTab('code')
  }

  function cancelCreate() {
    setCreating(false)
    const fallback = plugins[0]
    if (fallback) {
      pickPlugin(fallback)
      setWorkspaceTab('overview')
    } else {
      setSelected('')
      setCode('')
      setSavedCode('')
    }
  }

  async function onMountPlugin(p: PluginInfo) {
    const meta = resolvePluginMeta(p.name, p)
    const algId = `plugin-${p.name}`
    setMounting(true)
    try {
      await save('algorithms', {
        id: algId,
        name: meta.title,
        engine: 'plugin',
        plugin: p.name,
        threshold: defaultThresholdFromSchema(p.params_schema),
        annotate: true,
      })
      notice(`已将「${meta.title}」接入算法库`, 'success')
      refresh()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setMounting(false)
    }
  }

  const onSave = useCallback(async () => {
    const targetName = (creating ? newName : selected).trim()
    if (!targetName) {
      notice('请输入插件标识', 'error')
      return
    }
    setSaving(true)
    try {
      const res = await savePlugin(targetName, code)
      const savedMeta = resolvePluginMeta(targetName, res.plugin)
      if (!data.algorithms.some((a) => a.engine === 'plugin' && a.plugin === targetName)) {
        await save('algorithms', {
          id: `plugin-${targetName}`,
          name: savedMeta.title,
          engine: 'plugin',
          plugin: targetName,
          threshold: defaultThresholdFromSchema(res.plugin?.params_schema),
          annotate: true,
        })
      }
      notice(`${savedMeta.title} (${targetName}) 已保存并热重载`, 'success')
      setCreating(false)
      setSelected(targetName)
      setSavedCode(code)
      await loadAll(targetName)
      refresh()
    } catch (e) {
      notice(formatPluginError(e), 'error')
    } finally {
      setSaving(false)
    }
  }, [code, creating, data.algorithms, formatPluginError, loadAll, newName, notice, refresh, selected])

  async function onDelete(name: string) {
    try {
      await deletePlugin(name)
      const algId = `plugin-${name}`
      if (data.algorithms.some((a) => a.id === algId)) {
        await remove('algorithms', algId).catch(() => {})
      }
      notice(`已删除插件 ${name}`, 'success')
      setConfirmDelete(false)
      setTestOut(undefined)
      const fresh = await listPlugins()
      setPlugins(fresh)
      if (fresh.length) {
        setSelected(fresh[0].name)
        setCode(fresh[0].code)
        setSavedCode(fresh[0].code)
        applyRecommendedSample(fresh[0], samples)
      } else {
        setSelected('')
        setCode('')
        setSavedCode('')
      }
      refresh()
    } catch (e) {
      notice(formatPluginError(e), 'error')
    }
  }

  function handleCustomImageChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = String(reader.result || '')
      const base64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl
      if (!base64) return
      setCustomImage({ name: file.name, dataUrl, base64 })
      setTestOut(undefined)
      setPreviewMode('annotated')
    }
    reader.readAsDataURL(file)
  }

  async function onDryRun() {
    const targetName = (creating ? newName : selected).trim()
    if (!targetName) {
      notice('请输入插件标识', 'error')
      return
    }
    setTesting(true)
    setTestOut(undefined)
    setPreviewMode('annotated')
    const existing = data.algorithms.find((a) => a.engine === 'plugin' && a.plugin === targetName)
    const probeId = existing?.id ?? `probe-${targetName}`
    let createdProbe = false
    try {
      if (creating || code !== savedCode) {
        await savePlugin(targetName, code)
        setCreating(false)
        setSelected(targetName)
        setSavedCode(code)
        await loadAll(targetName)
      }
      if (!existing) {
        await save('algorithms', {
          id: probeId,
          name: activeMeta.title,
          engine: 'plugin',
          plugin: targetName,
          threshold: defaultThresholdFromSchema(activePlugin?.params_schema),
          annotate: true,
        })
        createdProbe = true
      }
      const base64 = customImage ? customImage.base64 : (await fetchSampleAsBase64(sampleUrl)).base64
      const res = await request<InferResult>(`algorithms/${probeId}/test`, {
        image: base64,
        annotate: true,
      })
      setTestOut(res)
      notice(`试跑完成，检出 ${res.detections.length} 个目标`, 'success')
    } catch (e) {
      notice(formatPluginError(e), 'error')
    } finally {
      if (createdProbe) {
        await remove('algorithms', probeId).catch(() => {})
      }
      setTesting(false)
    }
  }

  function handleEditorKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
      e.preventDefault()
      void onSave()
      return
    }
    if (e.key === 'Tab') {
      e.preventDefault()
      const el = e.currentTarget
      const start = el.selectionStart
      const end = el.selectionEnd
      const next = code.slice(0, start) + '    ' + code.slice(end)
      setCode(next)
      requestAnimationFrame(() => {
        el.selectionStart = el.selectionEnd = start + 4
      })
    }
  }

  const ActiveIcon = activeMeta.icon
  const paramEntries = Object.entries(activePlugin?.params_schema ?? {})
  const activeSample = samples.find((s) => s.url === sampleUrl)
  const originalPreviewSrc = customImage ? customImage.dataUrl : sampleUrl
  const annotatedPreviewSrc = testOut?.annotated_image
    ? `data:image/jpeg;base64,${testOut.annotated_image}`
    : undefined
  const activePreviewSrc =
    previewMode === 'annotated' && annotatedPreviewSrc ? annotatedPreviewSrc : originalPreviewSrc
  const resultHighlights = testOut ? extractResultHighlights(testOut) : []
  const compactJsonResult = useMemo(() => {
    if (!testOut) return undefined
    const copy: Record<string, unknown> = { ...testOut }
    delete copy.annotated_image
    return copy
  }, [testOut])
  const codeLineCount = useMemo(() => (code ? code.split('\n').length : 0), [code])

  return (
    <section className="surface surface-tight plugin-studio">
      <div className="plugin-grid">
        {/* Left: Rich Algorithm Plugin Directory */}
        <aside className="plugin-sidebar" aria-label="算法插件目录">
          <div className="plugin-sidebar-head">
            <div className="search-box" style={{ flex: 1, minWidth: 0 }}>
              <Search />
              <input
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="搜索插件名称、用途或场景…"
                aria-label="搜索算法插件"
              />
            </div>
            <button type="button" className="btn-sm primary" onClick={startCreate} title="新建自定义 Python 插件">
              <Plus /> 新建
            </button>
          </div>

          <div className="plugin-list">
            {creating && (
              <div className="plugin-item active">
                <div className="plugin-item-top">
                  <span
                    className="plugin-item-icon"
                    style={{ background: 'var(--accent-soft)', color: 'var(--accent)' }}
                  >
                    <Sparkles />
                  </span>
                  <div className="plugin-item-title-wrap">
                    <strong className="plugin-item-title">新建自定义插件</strong>
                    <div className="plugin-item-sub">
                      <span className="plugin-slug">{newName || 'custom_algo'}</span>
                      <Badge tone="warning">草稿</Badge>
                    </div>
                  </div>
                </div>
                <p className="plugin-item-desc">正在编写新的 Python 算法插件，保存后将通过 AST 校验并热重载。</p>
              </div>
            )}

            {loading && !plugins.length ? (
              <div style={{ padding: '20px 8px' }}>
                <Empty title="正在读取插件列表…" />
              </div>
            ) : filteredPlugins.length ? (
              filteredPlugins.map((p) => {
                const meta = resolvePluginMeta(p.name, p)
                const ItemIcon = meta.icon
                const isSelected = selected === p.name && !creating
                const isMounted = mountedByPlugin.has(p.name)
                return (
                  <button
                    key={p.name}
                    type="button"
                    className={`plugin-item ${isSelected ? 'active' : ''}`}
                    onClick={() => pickPlugin(p)}
                  >
                    <div className="plugin-item-top">
                      <span
                        className="plugin-item-icon"
                        style={{ background: meta.accentBg, color: meta.accentColor }}
                      >
                        <ItemIcon />
                      </span>
                      <div className="plugin-item-title-wrap">
                        <div className="plugin-item-title-row">
                          <strong className="plugin-item-title">{meta.title}</strong>
                          {isMounted && <span className="plugin-mounted-dot" title="已接入算法库">已接入</span>}
                        </div>
                        <div className="plugin-item-sub">
                          <span className="plugin-slug">{p.name}</span>
                          <span>·</span>
                          <span>v{p.version}</span>
                          <span>·</span>
                          <span>{meta.category}</span>
                        </div>
                      </div>
                    </div>
                    <p className="plugin-item-desc">{meta.description}</p>
                  </button>
                )
              })
            ) : (
              <div style={{ padding: '24px 8px' }}>
                <Empty
                  title={search ? '没有匹配的算法插件' : '暂无已加载插件'}
                  description={search ? '换个关键词试试，或清空筛选查看全部插件。' : '请确认计算节点在线，或点击上方「新建」编写插件。'}
                />
              </div>
            )}
          </div>
        </aside>

        {/* Right: Structured Overview / Live Trial / Python Code Editor */}
        <div className="plugin-workspace">
          {!selected && !creating ? (
            <div style={{ padding: '48px 16px' }}>
              <Empty
                title="请选择左侧算法插件"
                description="选择任意插件可查看其算法原理、适用场景、可调参数、一键在线试跑或编辑 Python 源码。"
              />
            </div>
          ) : (
            <>
              {/* Header: Identity + Summary + Primary Actions */}
              <div className="plugin-detail-head">
                <div className="plugin-detail-identity">
                  <span
                    className="plugin-detail-icon"
                    style={{ background: activeMeta.accentBg, color: activeMeta.accentColor }}
                  >
                    <ActiveIcon />
                  </span>
                  <div className="plugin-detail-copy">
                    <div className="row" style={{ gap: 8 }}>
                      <h3 className="plugin-detail-title">
                        {creating ? '新建 Python 算法插件' : activeMeta.title}
                      </h3>
                      {!creating && <span className="mono-pill">{selected}</span>}
                      {!creating && activePlugin && <Badge tone="neutral">v{activePlugin.version}</Badge>}
                      <Badge tone="info">{activeMeta.category}</Badge>
                      {!creating && (
                        <Badge tone={activeMeta.builtin ? 'neutral' : 'indigo'}>
                          {activeMeta.builtin ? '内置算法' : '自定义'}
                        </Badge>
                      )}
                      {!creating && (
                        mountedAlg ? (
                          <Badge tone="success">已接入算法库</Badge>
                        ) : (
                          <Badge tone="neutral">未接入</Badge>
                        )
                      )}
                    </div>
                    <p className="plugin-detail-desc">
                      {creating
                        ? '通过继承 AlgorithmPlugin 定义自定义视觉算法，支持调用 OpenCV / NumPy 或内置 ONNX 检测器，保存即热重载。'
                        : activeMeta.description}
                    </p>
                  </div>
                </div>

                <div className="plugin-detail-actions">
                  {creating ? (
                    <button type="button" className="btn-sm ghost" onClick={cancelCreate}>
                      取消新建
                    </button>
                  ) : (
                    <>
                      {!mountedAlg && activePlugin && (
                        <button
                          type="button"
                          className="btn-sm primary"
                          disabled={mounting}
                          onClick={() => void onMountPlugin(activePlugin)}
                        >
                          <Plus /> {mounting ? '接入中…' : '一键接入算法库'}
                        </button>
                      )}
                      {mountedAlg && onMounted && (
                        <button
                          type="button"
                          className="btn-sm"
                          onClick={onMounted}
                          title={`已在算法库中注册为「${mountedAlg.name}」`}
                        >
                          <CheckCircle2 /> 查看已接入算法
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn-sm ghost"
                        onClick={() => void loadAll(selected)}
                        title="刷新插件列表与源码"
                      >
                        <RefreshCw />
                      </button>
                      {activePlugin?.editable && (
                        confirmDelete ? (
                          <button type="button" className="danger btn-sm" onClick={() => void onDelete(selected)}>
                            确认删除
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="icon-btn danger-ghost btn-sm"
                            title="删除插件文件"
                            onClick={() => setConfirmDelete(true)}
                          >
                            <Trash2 />
                          </button>
                        )
                      )}
                    </>
                  )}
                </div>
              </div>

              {/* Workspace Sub-Navigation Tabs */}
              <div className="plugin-mode-bar">
                <div className="tabs" role="tablist" aria-label="插件视图切换">
                  {!creating && (
                    <button
                      type="button"
                      role="tab"
                      className="tab-btn"
                      aria-selected={workspaceTab === 'overview'}
                      onClick={() => setWorkspaceTab('overview')}
                    >
                      <Eye /> 算法说明与试跑
                    </button>
                  )}
                  <button
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={workspaceTab === 'code'}
                    onClick={() => setWorkspaceTab('code')}
                  >
                    <Code2 /> Python 源码
                    {isDirty && <span className="plugin-dirty-dot" title="有未保存改动" />}
                  </button>
                </div>

                <div className="row" style={{ gap: 8 }}>
                  {workspaceTab === 'overview' && !creating && (
                    <button
                      type="button"
                      className="btn-sm"
                      onClick={() => setWorkspaceTab('code')}
                    >
                      <Code2 /> 编辑源码
                    </button>
                  )}
                  {workspaceTab === 'code' && (
                    <>
                      {!creating && isDirty && (
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={() => setCode(savedCode)}
                        >
                          <RotateCcw /> 撤销改动
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn-sm"
                        onClick={() => void onDryRun()}
                        disabled={testing || !selected}
                      >
                        <Play /> {testing ? '试跑中…' : '保存并试跑'}
                      </button>
                      <button
                        type="button"
                        className="primary btn-sm"
                        onClick={() => void onSave()}
                        disabled={saving}
                      >
                        <Save /> {saving ? '重载中…' : '保存重载'}
                      </button>
                    </>
                  )}
                </div>
              </div>

              {/* TAB 1: Overview & Interactive Dry-Run */}
              {workspaceTab === 'overview' && !creating && (
                <div className="plugin-overview-body">
                  {/* Capability & Parameters Grid */}
                  <div className="plugin-info-grid">
                    <div className="plugin-info-card">
                      <div className="plugin-info-card-head">
                        <Layers />
                        <strong>算法说明与输出能力</strong>
                      </div>
                      <dl className="plugin-kv-list">
                        <div>
                          <dt>适用场景</dt>
                          <dd>{activeMeta.scene}</dd>
                        </div>
                        <div>
                          <dt>运行依赖</dt>
                          <dd>
                            <Badge tone={activeMeta.requiresBaseModel ? 'info' : 'success'}>
                              {activeMeta.requiresBaseModel
                                ? '联动基础 ONNX 检测模型（可复用默认权重或上游检测框）'
                                : '纯 OpenCV 轻量算法（无需深度学习权重，即装即用）'}
                            </Badge>
                          </dd>
                        </div>
                        {activeMeta.outputs.length > 0 && (
                          <div>
                            <dt>输出标签与字段</dt>
                            <dd className="plugin-tag-wrap">
                              {activeMeta.outputs.map((tag) => (
                                <span key={tag} className="plugin-output-pill">
                                  {tag}
                                </span>
                              ))}
                            </dd>
                          </div>
                        )}
                      </dl>
                    </div>

                    <div className="plugin-info-card">
                      <div className="plugin-info-card-head">
                        <SlidersHorizontal />
                        <strong>可调参数 ({paramEntries.length})</strong>
                      </div>
                      {paramEntries.length > 0 ? (
                        <div className="plugin-params-list">
                          {paramEntries.map(([key, spec]) => (
                            <div key={key} className="plugin-param-row">
                              <div className="plugin-param-main">
                                <strong>{spec?.label || key}</strong>
                                <span className="plugin-slug">{key}</span>
                              </div>
                              <div className="plugin-param-meta">
                                {spec?.type && <Badge tone="neutral">{spec.type}</Badge>}
                                <span className="plugin-param-default">
                                  默认 <code>{formatParamDefault(spec?.default)}</code>
                                </span>
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <p className="plugin-muted-note">
                          该插件未声明额外业务参数，可在接入算法时直接调整通用置信度阈值。
                        </p>
                      )}
                    </div>
                  </div>

                  {/* Interactive Dry-Run Section */}
                  <div className="plugin-try-panel">
                    <div className="plugin-try-head">
                      <div>
                        <strong className="plugin-try-title">在线效果试跑</strong>
                        <p className="plugin-try-sub">
                          已按当前算法自动匹配推荐测试图片，也可切换内置素材或上传本地图片验证标注效果
                        </p>
                      </div>
                      <div className="row" style={{ gap: 8 }}>
                        <input
                          ref={fileInputRef}
                          type="file"
                          accept="image/*"
                          style={{ display: 'none' }}
                          onChange={handleCustomImageChange}
                        />
                        <button
                          type="button"
                          className="btn-sm"
                          onClick={() => fileInputRef.current?.click()}
                        >
                          <UploadIcon /> 上传本地图片
                        </button>
                        <button
                          type="button"
                          className="btn-sm primary"
                          disabled={testing || !selected}
                          onClick={() => void onDryRun()}
                        >
                          <Play /> {testing ? '推理运行中…' : '立即试跑'}
                        </button>
                      </div>
                    </div>

                    {/* Visual Sample Picker */}
                    <div className="plugin-sample-bar">
                      <span className="plugin-sample-label">
                        <ImageIcon /> 测试素材
                      </span>
                      {customImage ? (
                        <div className="plugin-custom-chip">
                          <span>已选本地图片：{customImage.name}</span>
                          <button
                            type="button"
                            className="icon-btn"
                            aria-label="清除本地图片"
                            onClick={() => {
                              setCustomImage(null)
                              setTestOut(undefined)
                            }}
                          >
                            <X />
                          </button>
                        </div>
                      ) : (
                        <div className="plugin-sample-strip" role="radiogroup" aria-label="选择测试素材">
                          {samples.map((s) => {
                            const isRec = s.url === activeMeta.recommendedSample
                            const isPicked = s.url === sampleUrl
                            return (
                              <button
                                key={s.id}
                                type="button"
                                role="radio"
                                aria-checked={isPicked}
                                className={`plugin-sample-chip ${isPicked ? 'active' : ''}`}
                                onClick={() => {
                                  setSampleUrl(s.url)
                                  setTestOut(undefined)
                                }}
                              >
                                <img src={s.url} alt={s.name} className="plugin-sample-thumb" />
                                <div className="plugin-sample-meta">
                                  <span className="plugin-sample-name">
                                    {s.name}
                                    {isRec && <em className="plugin-rec-tag">推荐</em>}
                                  </span>
                                  <small>{s.scene}</small>
                                </div>
                              </button>
                            )
                          })}
                        </div>
                      )}
                    </div>

                    {/* Side-by-side Preview & Output */}
                    <div className="plugin-run-stage">
                      <div className="plugin-stage-visual">
                        <div className="plugin-stage-visual-head">
                          <span className="plugin-stage-caption">
                            {annotatedPreviewSrc && previewMode === 'annotated'
                              ? '算法标注输出画面'
                              : customImage
                                ? `测试原图 · ${customImage.name}`
                                : `测试原图 · ${activeSample?.name ?? '样本图片'}`}
                          </span>
                          {annotatedPreviewSrc && (
                            <div className="tabs" role="tablist">
                              <button
                                type="button"
                                role="tab"
                                className="tab-btn"
                                aria-selected={previewMode === 'annotated'}
                                onClick={() => setPreviewMode('annotated')}
                              >
                                标注图
                              </button>
                              <button
                                type="button"
                                role="tab"
                                className="tab-btn"
                                aria-selected={previewMode === 'original'}
                                onClick={() => setPreviewMode('original')}
                              >
                                原图
                              </button>
                            </div>
                          )}
                        </div>
                        <div className="plugin-stage-frame">
                          {activePreviewSrc ? (
                            <img src={activePreviewSrc} alt="算法测试画面" />
                          ) : (
                            <span className="plugin-muted-note">暂无预览图</span>
                          )}
                        </div>
                      </div>

                      <div className="plugin-stage-output">
                        {testOut ? (
                          <div className="stack-sm">
                            <div className="row" style={{ gap: 6 }}>
                              <Badge tone="success">
                                <CheckCircle2 /> 检出 {testOut.detections.length} 个目标
                              </Badge>
                              <Badge tone="info">最高置信度 {(testOut.score * 100).toFixed(1)}%</Badge>
                              {typeof testOut.latency_ms === 'number' && (
                                <Badge tone="neutral">{Math.round(testOut.latency_ms)} ms</Badge>
                              )}
                            </div>

                            {resultHighlights.length > 0 && (
                              <div className="plugin-metrics-row">
                                {resultHighlights.map((m) => (
                                  <div key={m.label} className="plugin-metric-chip">
                                    <small>{m.label}</small>
                                    <Badge tone={m.tone ?? 'neutral'}>{m.value}</Badge>
                                  </div>
                                ))}
                              </div>
                            )}

                            <DetectionList detections={testOut.detections} score={testOut.score} />

                            {compactJsonResult && <Json value={compactJsonResult} collapsible />}
                          </div>
                        ) : (
                          <div className="plugin-output-placeholder">
                            <strong>等待运行试跑</strong>
                            <p>
                              点击右上角「立即试跑」，系统会用当前素材调用 <code>{selected}</code> 插件，返回标注画面、目标框和业务字段结果。
                            </p>
                            <button
                              type="button"
                              className="btn-sm primary"
                              disabled={testing || !selected}
                              onClick={() => void onDryRun()}
                            >
                              <Play /> {testing ? '推理运行中…' : '立即试跑'}
                            </button>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* TAB 2: Python Code Editor */}
              {workspaceTab === 'code' && (
                <div className="plugin-code-body">
                  <div className="plugin-code-meta">
                    <div className="row" style={{ gap: 8 }}>
                      {creating ? (
                        <label className="plugin-slug-field">
                          <span>插件标识</span>
                          <input
                            value={newName}
                            onChange={(e) => {
                              const val = e.target.value.toLowerCase().replace(/[^a-z0-9_]/g, '')
                              const prevName = newName
                              setNewName(val)
                              setSelected(val)
                              setCode((prev) =>
                                prev.replace(
                                  new RegExp(`^(\\s*name\\s*=\\s*["'])${prevName}(["'])`, 'm'),
                                  `$1${val}$2`,
                                ),
                              )
                            }}
                            placeholder="snake_case，如 helmet_check"
                          />
                        </label>
                      ) : (
                        <span className="mono-pill">{selected}.py</span>
                      )}
                      <span className="plugin-code-hint">{codeLineCount} 行</span>
                      <span className="plugin-code-hint">AST 安全沙箱校验 · Ctrl+S 快速保存热重载</span>
                    </div>
                    {isDirty && <Badge tone="warning">未保存改动</Badge>}
                  </div>

                  <textarea
                    className="code-editor plugin-code-editor"
                    value={code}
                    onChange={(e) => setCode(e.target.value)}
                    onKeyDown={handleEditorKey}
                    spellCheck={false}
                    aria-label="插件 Python 源码"
                  />

                  {testOut && (
                    <div className="plugin-code-testout">
                      <div className="row-between" style={{ marginBottom: 10 }}>
                        <div className="row" style={{ gap: 6 }}>
                          <Badge tone="success">
                            <CheckCircle2 /> 试跑检出 {testOut.detections.length} 目标
                          </Badge>
                          <Badge tone="info">{(testOut.score * 100).toFixed(1)}%</Badge>
                          {testOut.engine && <Badge tone="neutral">{ENGINE_LABEL[testOut.engine] ?? testOut.engine}</Badge>}
                        </div>
                        {!creating && (
                          <button
                            type="button"
                            className="btn-sm ghost"
                            onClick={() => setWorkspaceTab('overview')}
                          >
                            <Eye /> 查看完整标注结果
                          </button>
                        )}
                      </div>
                      <div
                        className="vision-grid"
                        style={{
                          gridTemplateColumns: testOut.annotated_image ? 'minmax(0, 1.15fr) minmax(0, 1fr)' : '1fr',
                        }}
                      >
                        {testOut.annotated_image && (
                          <img
                            src={`data:image/jpeg;base64,${testOut.annotated_image}`}
                            alt="试跑结果"
                            style={{
                              width: '100%',
                              borderRadius: 8,
                              objectFit: 'contain',
                              maxHeight: 260,
                              background: 'var(--stage-bg)',
                            }}
                          />
                        )}
                        <DetectionList detections={testOut.detections} score={testOut.score} />
                      </div>
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </section>
  )
}
