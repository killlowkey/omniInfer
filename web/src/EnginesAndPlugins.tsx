import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
} from 'react'
import {
  AlertCircle,
  AlertTriangle,
  Ban,
  Car,
  CheckCircle2,
  Code2,
  Copy,
  Cpu,
  Eye,
  Flame,
  HardHat,
  Image as ImageIcon,
  Layers,
  Lock,
  Play,
  Plus,
  Power,
  RefreshCw,
  RotateCcw,
  Save,
  ScanSearch,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Trash2,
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
import {
  Badge,
  CopyButton,
  DetectionList,
  ENGINE_LABEL,
  Empty,
  Json,
  MediaDropzone,
  Modal,
  NumberInput,
  SearchInput,
  time,
  useConsole,
} from './ui'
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

type PluginParamSpecExt = PluginParamSpec & {
  options?: Array<string | number>
  enum?: Array<string | number>
  min?: number
  max?: number
  step?: number
}

type StoredPluginDraft = {
  code: string
  name?: string
  updatedAt: number
}

type PendingDraftBanner = {
  key: string
  name: string
  code: string
  updatedAt: number
}

type PendingUnsavedAction = {
  label: string
  run: () => void | Promise<void>
}

const DRAFT_STORAGE_PREFIX = 'omni:plugin-draft:'
const NEW_DRAFT_KEY = '__new__'

function readPluginDraft(key: string): StoredPluginDraft | null {
  if (!key) return null
  try {
    const raw = window.localStorage.getItem(DRAFT_STORAGE_PREFIX + key)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<StoredPluginDraft>
    if (typeof parsed.code !== 'string') return null
    return {
      code: parsed.code,
      name: typeof parsed.name === 'string' ? parsed.name : undefined,
      updatedAt: typeof parsed.updatedAt === 'number' ? parsed.updatedAt : Date.now(),
    }
  } catch {
    return null
  }
}

function writePluginDraft(key: string, payload: StoredPluginDraft): void {
  if (!key) return
  try {
    window.localStorage.setItem(DRAFT_STORAGE_PREFIX + key, JSON.stringify(payload))
  } catch {
    // Ignore storage quota or private-mode errors
  }
}

function clearPluginDraft(key: string): void {
  if (!key) return
  try {
    window.localStorage.removeItem(DRAFT_STORAGE_PREFIX + key)
  } catch {
    // Ignore storage errors
  }
}

function generateUniqueSlug(base: string, existing: PluginInfo[]): string {
  const cleaned =
    base
      .toLowerCase()
      .replace(/[^a-z0-9_]/g, '_')
      .replace(/^[^a-z]+/, '')
      .replace(/_+/g, '_')
      .replace(/^_|_$/g, '') || 'custom_algo'
  const taken = new Set(existing.map((p) => p.name.toLowerCase()))
  if (!taken.has(cleaned)) return cleaned
  let idx = 2
  while (taken.has(`${cleaned}_${idx}`)) {
    idx += 1
  }
  return `${cleaned}_${idx}`
}

function extractCodePluginName(source: string): string | null {
  const classIdx = source.search(/^\s*class\s+Plugin\b/m)
  const slice = classIdx >= 0 ? source.slice(classIdx) : source
  const match = /^\s*name\s*=\s*["']([^"']+)["']/m.exec(slice)
  return match ? match[1].trim() : null
}

function syncCodePluginName(source: string, nextName: string): string {
  const classIdx = source.search(/^\s*class\s+Plugin\b/m)
  if (classIdx >= 0) {
    const head = source.slice(0, classIdx)
    const body = source.slice(classIdx)
    const replaced = body.replace(/^(\s*name\s*=\s*["'])([^"']*)(["'])/m, `$1${nextName}$3`)
    if (replaced !== body) return head + replaced
  }
  return source.replace(/^(\s*name\s*=\s*["'])([^"']*)(["'])/m, `$1${nextName}$3`)
}

function buildDefaultTrialParams(schema?: Record<string, PluginParamSpec>): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const [key, raw] of Object.entries(schema ?? {})) {
    const spec = raw as PluginParamSpecExt | undefined
    const choices = spec?.options ?? spec?.enum
    const type = (spec?.type ?? (spec?.default !== undefined ? typeof spec.default : 'string')).toLowerCase()
    if (spec?.default !== undefined) {
      out[key] = spec.default
    } else if (Array.isArray(choices) && choices.length > 0) {
      out[key] = choices[0]
    } else if (type === 'boolean' || type === 'bool') {
      out[key] = false
    } else if (type === 'number' || type === 'float' || type === 'int' || type === 'integer') {
      out[key] = spec?.min ?? 0
    } else {
      out[key] = ''
    }
  }
  return out
}

function shallowParamsEqual(a: Record<string, unknown>, b: Record<string, unknown>): boolean {
  const keysA = Object.keys(a)
  const keysB = Object.keys(b)
  if (keysA.length !== keysB.length) return false
  for (const k of keysA) {
    if (JSON.stringify(a[k]) !== JSON.stringify(b[k])) return false
  }
  return true
}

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
  if (typeof val === 'boolean') return val ? '开启' : '关闭'
  return String(val)
}

function extractResultHighlights(
  res: InferResult,
): Array<{ label: string; value: string; tone?: 'success' | 'warning' | 'danger' | 'info' | 'neutral' }> {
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

const STATUS_LABEL: Record<
  string,
  { label: string; tone: 'success' | 'info' | 'warning' | 'neutral'; tip: string }
> = {
  native: {
    label: '原生',
    tone: 'success',
    tip: '当前计算节点已安装对应硬件原生推理运行时，可直接全速执行',
  },
  onnx_compat: {
    label: 'ONNX 兼容',
    tone: 'info',
    tip: '通过 ONNX Runtime 兼容层执行推理，可直接加载 .onnx 权重',
  },
  remote_ready: {
    label: 'API 就绪',
    tone: 'info',
    tip: '远程大模型或 HTTP 推理服务接口就绪，配置 API Key / 地址即可调用',
  },
  sdk_ready: {
    label: 'SDK 就绪',
    tone: 'neutral',
    tip: '网关已内置该引擎适配协议，接入模型或算法后按节点环境调度',
  },
  unavailable: {
    label: '未安装',
    tone: 'warning',
    tip: '当前在线计算节点尚未安装该引擎的本地驱动或运行库',
  },
  offline: {
    label: '离线',
    tone: 'warning',
    tip: '暂无在线计算节点上报该引擎能力，请检查 Worker 节点状态',
  },
}

const ORT_PROVIDER_META: Record<string, { label: string; tip: string }> = {
  CUDAExecutionProvider: {
    label: 'CUDA GPU',
    tip: 'NVIDIA CUDA GPU 加速后端，适合高吞吐实时视觉检测推理',
  },
  TensorrtExecutionProvider: {
    label: 'TensorRT',
    tip: 'NVIDIA TensorRT 图优化加速后端，支持 FP16 / INT8 低延迟推理',
  },
  DmlExecutionProvider: {
    label: 'DirectML',
    tip: 'Windows DirectML 硬件加速后端，支持 NVIDIA / AMD / Intel 显卡',
  },
  CoreMLExecutionProvider: {
    label: 'CoreML',
    tip: 'Apple CoreML / 神经网络引擎（ANE）硬件加速后端',
  },
  OpenVINOExecutionProvider: {
    label: 'OpenVINO',
    tip: 'Intel OpenVINO 加速后端，优化 Intel CPU / 核显 / NPU 推理性能',
  },
  ROCMExecutionProvider: {
    label: 'ROCm',
    tip: 'AMD ROCm GPU 并行加速后端',
  },
  MIGraphXExecutionProvider: {
    label: 'MIGraphX',
    tip: 'AMD MIGraphX 推理图编译加速后端',
  },
  CANNExecutionProvider: {
    label: '昇腾 CANN',
    tip: '华为昇腾 NPU CANN 异构计算加速后端',
  },
  CPUExecutionProvider: {
    label: 'CPU',
    tip: '通用 CPU 推理后端（无独立加速卡时的默认兜底执行器）',
  },
}

function describeOrtProvider(provider: string): { label: string; tip: string } {
  const hit = ORT_PROVIDER_META[provider]
  if (hit) return hit
  const short = provider.replace(/ExecutionProvider$/i, '') || provider
  return {
    label: short,
    tip: `ONNX Runtime 推理执行后端：${provider}`,
  }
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
  const { data, refresh, notice, confirm } = useConsole()
  const [info, setInfo] = useState<EnginesResponse>()
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState('')
  const [tab, setTab] = useState<'all' | 'domestic' | 'cv' | 'llm'>('all')
  const [q, setQ] = useState('')
  const [busyId, setBusyId] = useState('')
  const [toggleId, setToggleId] = useState('')
  const ctrlRef = useRef<AbortController | null>(null)

  const reloadEngines = useCallback(async () => {
    ctrlRef.current?.abort()
    const ctrl = new AbortController()
    ctrlRef.current = ctrl
    setLoading(true)
    setLoadError('')
    try {
      const res = await getEngines(ctrl.signal)
      if (!ctrl.signal.aborted) {
        setInfo(res)
      }
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) return
      setLoadError(e instanceof Error ? e.message : String(e))
    } finally {
      if (!ctrl.signal.aborted) {
        setLoading(false)
      }
    }
  }, [])

  useEffect(() => {
    void reloadEngines()
    return () => {
      ctrlRef.current?.abort()
    }
  }, [reloadEngines])

  async function toggleEngine(eng: EngineDescriptor) {
    if (toggleId === eng.id) return
    const nextDisabled = !eng.disabled
    if (nextDisabled) {
      const affectedModels = data.models.filter((m) => m.engine === eng.id)
      const affectedAlgs = data.algorithms.filter((a) => a.engine === eng.id)
      const impacts: string[] = []
      if (affectedModels.length > 0) {
        const preview = affectedModels
          .slice(0, 5)
          .map((m) => m.name)
          .join('、')
        impacts.push(
          `受影响模型（${affectedModels.length} 个）：${preview}${affectedModels.length > 5 ? ' 等' : ''}`,
        )
      }
      if (affectedAlgs.length > 0) {
        const preview = affectedAlgs
          .slice(0, 5)
          .map((a) => a.name)
          .join('、')
        impacts.push(
          `受影响算法（${affectedAlgs.length} 个）：${preview}${affectedAlgs.length > 5 ? ' 等' : ''}`,
        )
      }
      if (impacts.length === 0) {
        impacts.push('当前暂无已接入的模型或算法使用该引擎')
      }
      impacts.push('禁用后关联模型将被联动停用，且无法使用该引擎新建接入')

      const ok = await confirm({
        title: `禁用引擎「${eng.name}」`,
        message: `确认要禁用推理引擎「${eng.name}」（${eng.id}）吗？`,
        impacts,
        tone: 'danger',
        confirmText: '确认禁用引擎',
        cancelText: '取消',
      })
      if (!ok) return
    }

    setToggleId(eng.id)
    try {
      const res = await setEngineDisabled(eng.id, nextDisabled)
      await reloadEngines()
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

  const list = useMemo(() => {
    const engines = info?.engines ?? []
    const needle = q.trim().toLowerCase()
    return engines.filter((e) => {
      if (tab === 'domestic' && !e.domestic) return false
      if (
        tab === 'cv' &&
        !(e.category === 'cv_general' || e.category === 'cv_domestic' || e.category === 'custom')
      ) {
        return false
      }
      if (tab === 'llm' && !e.category.startsWith('llm_')) return false
      if (!needle) return true
      return `${e.name} ${e.id} ${e.vendor} ${e.description ?? ''}`.toLowerCase().includes(needle)
    })
  }, [info?.engines, q, tab])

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

  const hasFilter = tab !== 'all' || Boolean(q.trim())

  return (
    <>
      <section className="surface surface-tight">
        <div className="toolbar">
          <div className="row" style={{ flexWrap: 'wrap', gap: 10 }}>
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
            <SearchInput
              value={q}
              onChange={setQ}
              placeholder="搜索引擎名称、标识或厂商…"
              ariaLabel="筛选引擎"
              style={{ minWidth: 220 }}
            />
          </div>
          {info?.ort_providers?.length ? (
            <div
              className="row"
              style={{ gap: 6, flexWrap: 'wrap' }}
              title="当前在线计算节点检测到的 ONNX Runtime 硬件加速执行后端（按调度优先级排列）"
            >
              <small style={{ color: 'var(--muted)', fontSize: 12 }}>加速后端：</small>
              {info.ort_providers.map((provider) => {
                const pm = describeOrtProvider(provider)
                return (
                  <Badge
                    key={provider}
                    tone={provider === 'CPUExecutionProvider' ? 'neutral' : 'info'}
                    title={`${pm.tip}（${provider}）`}
                  >
                    {pm.label}
                  </Badge>
                )
              })}
            </div>
          ) : null}
        </div>

        <div className="surface-body">
          {loadError && (
            <div
              className="inline-alert"
              role="alert"
              style={{ marginBottom: info?.engines?.length ? 14 : 0, alignItems: 'center' }}
            >
              <AlertCircle />
              <span className="grow">引擎列表加载失败：{loadError}</span>
              <button
                type="button"
                className="btn-sm"
                disabled={loading}
                onClick={() => void reloadEngines()}
              >
                <RefreshCw /> {loading ? '重试中…' : '重试'}
              </button>
            </div>
          )}

          {loading && !info ? (
            <Empty title="正在加载推理引擎目录…" description="正在查询网关与计算节点的硬件加速后端状态。" />
          ) : !loadError && list.length === 0 ? (
            <Empty
              title={hasFilter ? '没有匹配的推理引擎' : '暂无可用推理引擎'}
              description={
                hasFilter
                  ? '请尝试调整搜索关键词或切换分类标签。'
                  : '网关未返回任何引擎定义，请检查服务运行状态。'
              }
              action={
                hasFilter ? (
                  <button
                    type="button"
                    className="btn-sm"
                    onClick={() => {
                      setQ('')
                      setTab('all')
                    }}
                  >
                    清空筛选
                  </button>
                ) : (
                  <button type="button" className="btn-sm" onClick={() => void reloadEngines()}>
                    <RefreshCw /> 重新加载
                  </button>
                )
              }
            />
          ) : list.length > 0 ? (
            <div className="engine-grid">
              {paged.pageItems.map((eng) => {
                const st = STATUS_LABEL[eng.runtime_status] ?? STATUS_LABEL.sdk_ready
                const isDisabled = Boolean(eng.disabled)
                return (
                  <div key={eng.id} className={`engine-card${isDisabled ? ' is-disabled' : ''}`}>
                    <div style={{ minWidth: 0 }}>
                      <strong style={{ fontSize: 15, display: 'block', lineHeight: 1.35 }}>
                        {eng.name}
                      </strong>
                      <small style={{ marginTop: 2, display: 'block' }}>
                        {eng.vendor} · <code>{eng.id}</code>
                      </small>
                    </div>

                    <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                      {isDisabled ? (
                        <Badge tone="danger" title="该引擎已禁用，关联模型暂停调度">
                          已禁用
                        </Badge>
                      ) : (
                        <>
                          {eng.domestic && (
                            <Badge tone="warning" title="支持国产芯片或国内大模型生态">
                              国产算力
                            </Badge>
                          )}
                          <Badge tone={st.tone} title={st.tip}>
                            {st.label}
                          </Badge>
                        </>
                      )}
                      <span
                        className="mono-pill"
                        title={
                          eng.weight_exts?.length
                            ? `支持权重格式：${eng.weight_exts.join('、')}`
                            : eng.default_key_env
                              ? `默认密钥环境变量：${eng.default_key_env}`
                              : '无需云端密钥，支持本地节点推理'
                        }
                      >
                        {eng.weight_exts?.length
                          ? eng.weight_exts.slice(0, 3).join(' ')
                          : eng.default_key_env || '本地推理'}
                      </span>
                    </div>

                    {eng.description && (
                      <p
                        style={{
                          fontSize: 12,
                          lineHeight: 1.5,
                          color: 'var(--ink-2)',
                          margin: 0,
                          display: '-webkit-box',
                          WebkitLineClamp: 2,
                          WebkitBoxOrient: 'vertical',
                          overflow: 'hidden',
                        }}
                        title={eng.description}
                      >
                        {eng.description}
                      </p>
                    )}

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
                        title={isDisabled ? '引擎已禁用，请先启用后再接入' : `快速接入 ${eng.name}`}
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
          ) : null}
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

export function PluginStudio({
  onMounted,
  reloadSignal,
}: { onMounted?: () => void; reloadSignal?: number } = {}) {
  const { data, refresh, notice, confirm, registerUnsavedGuard } = useConsole()
  const [plugins, setPlugins] = useState<PluginInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState('')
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
  const [deleting, setDeleting] = useState(false)
  const [samples, setSamples] = useState<SampleImage[]>([])
  const [sampleUrl, setSampleUrl] = useState('/samples/street_bus.jpg')
  const [customImage, setCustomImage] = useState<{ name: string; dataUrl: string; base64: string } | null>(null)
  const [previewMode, setPreviewMode] = useState<'annotated' | 'original'>('annotated')
  const [testOut, setTestOut] = useState<InferResult>()
  const [trialParams, setTrialParams] = useState<Record<string, unknown>>({})
  const [pendingDraft, setPendingDraft] = useState<PendingDraftBanner | null>(null)
  const [pendingAction, setPendingAction] = useState<PendingUnsavedAction | null>(null)

  const editorRef = useRef<HTMLTextAreaElement>(null)
  const gutterRef = useRef<HTMLDivElement>(null)
  const selectedRef = useRef(selected)
  selectedRef.current = selected
  const creatingRef = useRef(creating)
  creatingRef.current = creating
  const newNameRef = useRef(newName)
  newNameRef.current = newName
  const createInitialCodeRef = useRef<string>('')
  const prevReloadSignalRef = useRef(reloadSignal)

  const activePlugin = useMemo(
    () => plugins.find((p) => p.name === selected),
    [plugins, selected],
  )

  const isReadOnly = !creating && Boolean(activePlugin) && activePlugin?.editable === false
  const isDirty = creating || (!isReadOnly && Boolean(selected) && code !== savedCode)
  const isDirtyRef = useRef(isDirty)
  isDirtyRef.current = isDirty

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

  const checkExistingDraftForPlugin = useCallback((plugin: PluginInfo | undefined) => {
    if (!plugin || plugin.editable === false) {
      setPendingDraft(null)
      return
    }
    const draft = readPluginDraft(plugin.name)
    if (draft && draft.code !== plugin.code) {
      setPendingDraft({
        key: plugin.name,
        name: plugin.name,
        code: draft.code,
        updatedAt: draft.updatedAt,
      })
    } else {
      if (draft && draft.code === plugin.code) {
        clearPluginDraft(plugin.name)
      }
      setPendingDraft(null)
    }
  }, [])

  const loadAll = useCallback(
    async (preferName?: string, opts?: { preserveDirty?: boolean }) => {
      setLoading(true)
      setLoadError('')
      try {
        const list = await listPlugins()
        setPlugins(list)

        if (opts?.preserveDirty && isDirtyRef.current) {
          notice('插件列表已刷新，当前编辑器存在未保存改动，已保留您的本地代码', 'info')
          return list
        }

        const desired = preferName ?? selectedRef.current
        const hit = list.find((p) => p.name === desired) ?? list[0]
        if (hit) {
          setCreating(false)
          setSelected(hit.name)
          setCode(hit.code)
          setSavedCode(hit.code)
          checkExistingDraftForPlugin(hit)
        } else {
          setCreating(false)
          setSelected('')
          setCode('')
          setSavedCode('')
          setPendingDraft(null)
        }
        return list
      } catch (e) {
        setLoadError(formatPluginError(e))
        return []
      } finally {
        setLoading(false)
      }
    },
    [checkExistingDraftForPlugin, formatPluginError, notice],
  )

  // Initial mount load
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

  // External reloadSignal (e.g. triggered from Catalog "重载插件")
  useEffect(() => {
    if (reloadSignal === undefined || reloadSignal === prevReloadSignalRef.current) return
    prevReloadSignalRef.current = reloadSignal
    void loadAll(undefined, { preserveDirty: true })
  }, [reloadSignal, loadAll])

  // Register global route navigation unsaved guard
  useEffect(() => {
    return registerUnsavedGuard(() => {
      if (!isDirtyRef.current) return false
      const target = creatingRef.current ? newNameRef.current || '新建插件' : selectedRef.current
      return `插件「${target}」有未保存的代码改动，离开后未提交更改将不会生效（本地草稿已自动暂存）。确定要离开吗？`
    })
  }, [registerUnsavedGuard])

  // Browser tab close / refresh beforeunload guard
  useEffect(() => {
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      if (!isDirtyRef.current) return
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', onBeforeUnload)
    return () => window.removeEventListener('beforeunload', onBeforeUnload)
  }, [])

  // Auto-save localStorage draft when code is modified
  useEffect(() => {
    const timer = window.setTimeout(() => {
      if (creating) {
        if (code.trim() && code !== createInitialCodeRef.current) {
          writePluginDraft(NEW_DRAFT_KEY, {
            code,
            name: newName,
            updatedAt: Date.now(),
          })
        }
        return
      }
      if (!selected || isReadOnly) return
      if (code !== savedCode) {
        writePluginDraft(selected, {
          code,
          name: selected,
          updatedAt: Date.now(),
        })
      }
    }, 350)
    return () => window.clearTimeout(timer)
  }, [code, creating, isReadOnly, newName, savedCode, selected])

  // Sync trialParams defaults whenever active plugin or its params_schema changes
  const activeSchemaKey = useMemo(
    () => `${selected}::${JSON.stringify(activePlugin?.params_schema ?? {})}`,
    [activePlugin?.params_schema, selected],
  )

  const defaultTrialParams = useMemo(
    () => buildDefaultTrialParams(activePlugin?.params_schema),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activeSchemaKey],
  )

  useEffect(() => {
    setTrialParams(defaultTrialParams)
  }, [defaultTrialParams])

  // Clipboard Ctrl+V image paste on overview tab
  useEffect(() => {
    if (workspaceTab !== 'overview' || creating || !selected) return
    const onPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return
      }
      const items = Array.from(e.clipboardData?.items ?? [])
      const imgItem = items.find((it) => it.type.startsWith('image/'))
      const file = imgItem?.getAsFile()
      if (!file) return
      if (file.size > 11 * 1024 * 1024) {
        notice('粘贴的图片超过 11 MB 限制', 'error')
        return
      }
      e.preventDefault()
      const reader = new FileReader()
      reader.onload = () => {
        const dataUrl = String(reader.result || '')
        const base64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl
        if (!base64) return
        setCustomImage({
          name: file.name || `剪贴板图片_${new Date().toLocaleTimeString('zh-CN', { hour12: false })}.png`,
          dataUrl,
          base64,
        })
        setTestOut(undefined)
        setPreviewMode('annotated')
        notice('已载入剪贴板图片', 'success')
      }
      reader.readAsDataURL(file)
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [creating, notice, selected, workspaceTab])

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

  const mountedAlg = !creating && selected ? mountedByPlugin.get(selected) : undefined

  const runWithUnsavedGuard = useCallback((label: string, action: () => void | Promise<void>) => {
    if (!isDirtyRef.current) {
      void action()
      return
    }
    setPendingAction({ label, run: action })
  }, [])

  const applyPickPlugin = useCallback(
    (p: PluginInfo) => {
      setCreating(false)
      setSelected(p.name)
      setCode(p.code)
      setSavedCode(p.code)
      setTestOut(undefined)
      setPreviewMode('annotated')
      checkExistingDraftForPlugin(p)
      if (!customImage) {
        applyRecommendedSample(p, samples)
      }
    },
    [applyRecommendedSample, checkExistingDraftForPlugin, customImage, samples],
  )

  function pickPlugin(p: PluginInfo) {
    if (!creating && p.name === selected) return
    runWithUnsavedGuard(`切换到插件「${resolvePluginMeta(p.name, p).title}」`, () => {
      applyPickPlugin(p)
    })
  }

  const applyStartCreate = useCallback(
    (baseSlug = 'custom_algo', sourceCode?: string) => {
      const slug = generateUniqueSlug(baseSlug, plugins)
      const tpl = sourceCode ? syncCodePluginName(sourceCode, slug) : PLUGIN_TEMPLATE(slug)
      createInitialCodeRef.current = tpl
      setCreating(true)
      setNewName(slug)
      setSelected(slug)
      setCode(tpl)
      setSavedCode('')
      setTestOut(undefined)
      setWorkspaceTab('code')

      if (!sourceCode) {
        const draft = readPluginDraft(NEW_DRAFT_KEY)
        if (draft && draft.code.trim() && draft.code !== tpl) {
          setPendingDraft({
            key: NEW_DRAFT_KEY,
            name: draft.name ? generateUniqueSlug(draft.name, plugins) : slug,
            code: draft.code,
            updatedAt: draft.updatedAt,
          })
        } else {
          setPendingDraft(null)
        }
      } else {
        setPendingDraft(null)
      }
    },
    [plugins],
  )

  function startCreate() {
    runWithUnsavedGuard('新建插件', () => {
      applyStartCreate('custom_algo')
    })
  }

  function cloneAsNewPlugin() {
    const base = selected ? `${selected}_custom` : 'custom_algo'
    const baseSource = code.trim() ? code : undefined
    runWithUnsavedGuard('复制为新插件', () => {
      applyStartCreate(base, baseSource)
      notice('已复制为新插件草稿，您可以自由修改并保存重载', 'info')
    })
  }

  function cancelCreate() {
    runWithUnsavedGuard('取消新建插件', () => {
      clearPluginDraft(NEW_DRAFT_KEY)
      setCreating(false)
      setPendingDraft(null)
      const fallback = plugins[0]
      if (fallback) {
        applyPickPlugin(fallback)
        setWorkspaceTab('overview')
      } else {
        setSelected('')
        setCode('')
        setSavedCode('')
      }
    })
  }

  function handleRefreshList() {
    runWithUnsavedGuard('刷新插件列表与源码', async () => {
      await loadAll(selected)
      notice('已刷新插件列表', 'success')
    })
  }

  const validateBeforeSave = useCallback(
    (targetName: string, source: string, isCreateMode: boolean): string | null => {
      if (!targetName) {
        return '请输入插件标识（仅支持小写字母、数字和下划线）'
      }
      if (!/^[a-z][a-z0-9_]*$/.test(targetName)) {
        return '插件标识须以小写字母开头，仅支持小写字母、数字和下划线（例如 helmet_check）'
      }
      if (isCreateMode && plugins.some((p) => p.name === targetName)) {
        return `已存在同名插件「${targetName}」，请修改插件标识以免覆盖现有插件`
      }
      if (!source.trim()) {
        return '插件源码不能为空'
      }
      const declared = extractCodePluginName(source)
      if (!declared) {
        return `代码中未检测到 Plugin 类的 name = "${targetName}" 声明，请补齐后再保存`
      }
      if (declared !== targetName) {
        return `代码中声明的 name = "${declared}" 与目标插件标识 "${targetName}" 不一致，请同步后再保存`
      }
      return null
    },
    [plugins],
  )

  const onSave = useCallback(async (): Promise<PluginInfo | null> => {
    if (isReadOnly) {
      notice('当前插件为只读插件，无法直接保存，可点击「复制为新插件」进行二次开发', 'error')
      return null
    }
    const targetName = (creating ? newName : selected).trim()
    const validationError = validateBeforeSave(targetName, code, creating)
    if (validationError) {
      notice(validationError, 'error')
      return null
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
      clearPluginDraft(targetName)
      if (creating) clearPluginDraft(NEW_DRAFT_KEY)
      setPendingDraft(null)
      setCreating(false)
      setSelected(targetName)
      setSavedCode(code)
      isDirtyRef.current = false
      notice(`${savedMeta.title} (${targetName}) 已保存并热重载`, 'success')
      await loadAll(targetName)
      refresh()
      return res.plugin
    } catch (e) {
      notice(formatPluginError(e), 'error')
      return null
    } finally {
      setSaving(false)
    }
  }, [
    code,
    creating,
    data.algorithms,
    formatPluginError,
    isReadOnly,
    loadAll,
    newName,
    notice,
    refresh,
    selected,
    validateBeforeSave,
  ])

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

  async function onDelete(name: string) {
    if (deleting) return
    const meta = resolvePluginMeta(name, activePlugin)
    const refAlgs = data.algorithms.filter((a) => a.engine === 'plugin' && a.plugin === name)
    const refAlgIds = new Set(refAlgs.map((a) => a.id))
    const refPipelines = data.pipelines.filter((pl) =>
      pl.nodes.some((node) => Boolean(node.algorithm_id && refAlgIds.has(node.algorithm_id))),
    )
    const refStreams = data.streams.filter(
      (s) =>
        Boolean(s.algorithm_id && refAlgIds.has(s.algorithm_id)) ||
        (s.plugins ?? []).some((m) => m.plugin === name),
    )

    const impacts: string[] = []
    if (refAlgs.length > 0) {
      const names = refAlgs
        .slice(0, 5)
        .map((a) => a.name)
        .join('、')
      impacts.push(
        `关联算法（${refAlgs.length} 个）：${names}${refAlgs.length > 5 ? ' 等' : ''}（默认挂载 plugin-${name} 将同步移除）`,
      )
    }
    if (refPipelines.length > 0) {
      const names = refPipelines
        .slice(0, 5)
        .map((p) => p.name)
        .join('、')
      impacts.push(`引用该插件算法的编排流程（${refPipelines.length} 个）：${names}${refPipelines.length > 5 ? ' 等' : ''}`)
    }
    if (refStreams.length > 0) {
      const names = refStreams
        .slice(0, 5)
        .map((s) => `${s.name}${s.running ? '（运行中）' : ''}`)
        .join('、')
      impacts.push(`关联视频流（${refStreams.length} 路）：${names}${refStreams.length > 5 ? ' 等' : ''}`)
    }
    if (impacts.length === 0) {
      impacts.push('未检测到关联的算法、编排流程或视频流引用')
    }

    const ok = await confirm({
      title: `删除插件「${meta.title}」`,
      message: `确定要永久删除插件「${meta.title}」（${name}.py）吗？此操作无法撤销。`,
      impacts,
      tone: 'danger',
      confirmText: '确认删除插件',
      cancelText: '取消',
    })
    if (!ok) return

    setDeleting(true)
    try {
      await deletePlugin(name)
      clearPluginDraft(name)
      const algId = `plugin-${name}`
      if (data.algorithms.some((a) => a.id === algId)) {
        await remove('algorithms', algId).catch(() => {})
      }
      notice(`已删除插件 ${name}`, 'success')
      setTestOut(undefined)
      setPendingDraft(null)
      const fresh = await listPlugins()
      setPlugins(fresh)
      if (fresh.length) {
        applyPickPlugin(fresh[0])
      } else {
        setSelected('')
        setCode('')
        setSavedCode('')
      }
      refresh()
    } catch (e) {
      notice(formatPluginError(e), 'error')
    } finally {
      setDeleting(false)
    }
  }

  async function onDryRun() {
    const targetName = (creating ? newName : selected).trim()
    if (!targetName) {
      notice('请输入插件标识', 'error')
      return
    }

    let pluginForRun = activePlugin
    if (isDirty) {
      const ok = await confirm({
        title: creating ? '保存新插件并试跑' : '试跑前需要保存并覆盖线上插件',
        message: creating
          ? '试跑需要先将新建插件保存到服务端并热重载生效，是否保存并继续试跑？'
          : '试跑需要先保存插件代码使其生效，这将覆盖当前线上版本，是否保存并继续试跑？',
        impacts: creating
          ? [`将创建并加载插件「${targetName}」`, '服务端会执行 AST 安全校验与热重载']
          : [`插件「${targetName}」的线上代码将被当前编辑器内容覆盖`, '挂载该插件的视频流与算法将热重载生效'],
        tone: 'warning',
        confirmText: '保存并继续试跑',
        cancelText: '取消',
      })
      if (!ok) return
      const savedPlugin = await onSave()
      if (!savedPlugin) return
      pluginForRun = savedPlugin
    }

    setTesting(true)
    setTestOut(undefined)
    setPreviewMode('annotated')

    const existing = data.algorithms.find((a) => a.engine === 'plugin' && a.plugin === targetName)
    const activeParams = Object.keys(trialParams).length > 0 ? trialParams : buildDefaultTrialParams(pluginForRun?.params_schema)
    const hasTrialParams = Object.keys(activeParams).length > 0
    const trialThreshold =
      typeof activeParams.threshold === 'number' && Number.isFinite(activeParams.threshold)
        ? activeParams.threshold
        : defaultThresholdFromSchema(pluginForRun?.params_schema)

    // Always use an ephemeral probe when custom params exist or plugin isn't mounted,
    // so we never mutate an existing production algorithm while ensuring spec.params receives trialParams.
    const useTempProbe = !existing || hasTrialParams
    const probeId = useTempProbe ? `probe-${targetName}-${Date.now().toString(36).slice(-4)}` : existing.id
    let createdProbe = false

    try {
      if (useTempProbe) {
        await save('algorithms', {
          id: probeId,
          name: resolvePluginMeta(targetName, pluginForRun).title,
          engine: 'plugin',
          plugin: targetName,
          threshold: trialThreshold,
          params: hasTrialParams ? activeParams : undefined,
          annotate: true,
        })
        createdProbe = true
      }

      const base64 = customImage ? customImage.base64 : (await fetchSampleAsBase64(sampleUrl)).base64
      const payload: Record<string, unknown> = {
        image: base64,
        annotate: true,
      }
      if (hasTrialParams) {
        payload.params = activeParams
        for (const [k, v] of Object.entries(activeParams)) {
          if (k !== 'image' && k !== 'annotate' && v !== undefined) {
            payload[k] = v
          }
        }
      }
      const res = await request<InferResult>(`algorithms/${probeId}/test`, payload)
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

  function updateCodeFromEditor(nextCode: string) {
    if (isReadOnly) return
    if (pendingDraft) setPendingDraft(null)
    setCode(nextCode)
  }

  function handleEditorKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
      e.preventDefault()
      if (!saving) {
        void onSave()
      }
      return
    }
    if (e.key === 'Tab') {
      e.preventDefault()
      if (isReadOnly) return
      const el = e.currentTarget
      el.focus()
      let inserted = false
      try {
        // Preserves browser native undo/redo stack (Ctrl+Z / Ctrl+Y)
        inserted = document.execCommand('insertText', false, '    ')
      } catch {
        inserted = false
      }
      if (inserted) {
        if (el.value !== code) {
          updateCodeFromEditor(el.value)
        }
        return
      }
      const start = el.selectionStart
      const end = el.selectionEnd
      if (typeof el.setRangeText === 'function') {
        el.setRangeText('    ', start, end, 'end')
        updateCodeFromEditor(el.value)
      } else {
        const next = code.slice(0, start) + '    ' + code.slice(end)
        updateCodeFromEditor(next)
        requestAnimationFrame(() => {
          el.selectionStart = el.selectionEnd = start + 4
        })
      }
    }
  }

  function handleEditorScroll() {
    if (gutterRef.current && editorRef.current) {
      gutterRef.current.scrollTop = editorRef.current.scrollTop
    }
  }

  const ActiveIcon = activeMeta.icon
  const paramEntries = useMemo(
    () => Object.entries(activePlugin?.params_schema ?? {}) as Array<[string, PluginParamSpecExt]>,
    [activePlugin?.params_schema],
  )
  const hasModifiedTrialParams = useMemo(
    () => !shallowParamsEqual(trialParams, defaultTrialParams),
    [defaultTrialParams, trialParams],
  )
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
  const codeLineCount = useMemo(() => Math.max(1, code ? code.split('\n').length : 1), [code])
  const lineNumbers = useMemo(
    () => Array.from({ length: codeLineCount }, (_, i) => i + 1),
    [codeLineCount],
  )
  const targetPluginName = (creating ? newName : selected).trim()
  const declaredCodeName = useMemo(() => extractCodePluginName(code), [code])
  const hasNameMismatch =
    !isReadOnly && Boolean(targetPluginName) && declaredCodeName !== targetPluginName
  const isDuplicateCreateName = creating && Boolean(newName) && plugins.some((p) => p.name === newName)

  return (
    <>
      <section className="surface surface-tight plugin-studio">
        <div className="plugin-grid">
          {/* Left: Rich Algorithm Plugin Directory */}
          <aside className="plugin-sidebar" aria-label="算法插件目录">
            <div className="plugin-sidebar-head">
              <SearchInput
                value={search}
                onChange={setSearch}
                placeholder="搜索插件名称、用途或场景…"
                ariaLabel="搜索算法插件"
                style={{ flex: 1, minWidth: 0 }}
              />
              <button
                type="button"
                className="btn-sm primary"
                onClick={startCreate}
                title="新建自定义 Python 插件"
              >
                <Plus /> 新建
              </button>
            </div>

            <div className="plugin-list">
              {loadError && (
                <div className="inline-alert" role="alert" style={{ marginBottom: 4 }}>
                  <AlertCircle />
                  <div className="grow" style={{ display: 'grid', gap: 6 }}>
                    <span>插件加载失败：{loadError}</span>
                    <div>
                      <button
                        type="button"
                        className="btn-sm"
                        disabled={loading}
                        onClick={() => void loadAll(selected, { preserveDirty: true })}
                      >
                        <RefreshCw /> 重试
                      </button>
                    </div>
                  </div>
                </div>
              )}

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
                        <Badge tone="warning">未保存</Badge>
                      </div>
                    </div>
                  </div>
                  <p className="plugin-item-desc">正在编写新的 Python 算法插件，保存后将通过 AST 校验并热重载。</p>
                </div>
              )}

              {loading && !plugins.length && !loadError ? (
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
                            <div className="row" style={{ gap: 4 }}>
                              {isSelected && isDirty && <Badge tone="warning">未保存</Badge>}
                              {isMounted && (
                                <span className="plugin-mounted-dot" title="已接入算法库">
                                  已接入
                                </span>
                              )}
                            </div>
                          </div>
                          <div className="plugin-item-sub">
                            <span className="plugin-slug">{p.name}</span>
                            <span>·</span>
                            <span>v{p.version}</span>
                            <span>·</span>
                            <span>{meta.category}</span>
                            {p.editable === false && (
                              <>
                                <span>·</span>
                                <span title="只读插件">只读</span>
                              </>
                            )}
                          </div>
                        </div>
                      </div>
                      <p className="plugin-item-desc">{meta.description}</p>
                    </button>
                  )
                })
              ) : !loadError ? (
                <div style={{ padding: '24px 8px' }}>
                  <Empty
                    title={search ? '没有匹配的算法插件' : '暂无已加载插件'}
                    description={
                      search
                        ? '换个关键词试试，或清空筛选查看全部插件。'
                        : '请确认计算节点在线，或点击上方「新建」编写插件。'
                    }
                    action={
                      search ? (
                        <button type="button" className="btn-sm" onClick={() => setSearch('')}>
                          清空筛选
                        </button>
                      ) : undefined
                    }
                  />
                </div>
              ) : null}
            </div>
          </aside>

          {/* Right: Structured Overview / Live Trial / Python Code Editor */}
          <div className="plugin-workspace">
            {!selected && !creating ? (
              <div style={{ padding: '48px 16px' }}>
                <Empty
                  title={loadError ? '插件列表加载失败' : '请选择左侧算法插件'}
                  description={
                    loadError
                      ? '请检查计算节点与网关连接状态后点击重试。'
                      : '选择任意插件可查看其算法原理、适用场景、可调参数、一键在线试跑或编辑 Python 源码。'
                  }
                  action={
                    loadError ? (
                      <button type="button" className="btn-sm primary" onClick={() => void loadAll()}>
                        <RefreshCw /> 重试加载
                      </button>
                    ) : undefined
                  }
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
                      <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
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
                        {isReadOnly && (
                          <Badge tone="neutral" title="只读插件不可直接修改，可复制为新插件二次开发">
                            <Lock /> 只读
                          </Badge>
                        )}
                        {!creating &&
                          (mountedAlg ? (
                            <Badge tone="success">已接入算法库</Badge>
                          ) : (
                            <Badge tone="neutral">未接入</Badge>
                          ))}
                        {isDirty && <Badge tone="warning">未保存</Badge>}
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
                            onClick={() => runWithUnsavedGuard('前往已接入算法列表', () => onMounted())}
                            title={`已在算法库中注册为「${mountedAlg.name}」`}
                          >
                            <CheckCircle2 /> 查看已接入算法
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={handleRefreshList}
                          disabled={loading}
                          title="刷新插件列表与源码"
                        >
                          <RefreshCw />
                        </button>
                        {activePlugin?.editable && (
                          <button
                            type="button"
                            className="icon-btn danger-ghost btn-sm"
                            disabled={deleting}
                            title="删除插件文件"
                            aria-label={`删除插件 ${selected}`}
                            onClick={() => void onDelete(selected)}
                          >
                            <Trash2 />
                          </button>
                        )}
                      </>
                    )}
                  </div>
                </div>

                {/* Local Draft Restore Banner */}
                {pendingDraft && (
                  <div className="warn-banner" style={{ margin: '12px 20px 0' }} role="status">
                    <div className="row" style={{ gap: 8 }}>
                      <AlertTriangle style={{ flexShrink: 0 }} />
                      <span>
                        检测到本地暂存草稿（保存于 {time(Math.floor(pendingDraft.updatedAt / 1000))}
                        ），是否恢复未提交的代码修改？
                      </span>
                    </div>
                    <div className="row" style={{ gap: 8 }}>
                      <button
                        type="button"
                        className="btn-sm primary"
                        onClick={() => {
                          setCode(pendingDraft.code)
                          if (creating && pendingDraft.name) {
                            setNewName(pendingDraft.name)
                            setSelected(pendingDraft.name)
                          }
                          setPendingDraft(null)
                          setWorkspaceTab('code')
                          notice('已恢复本地暂存草稿', 'success')
                        }}
                      >
                        恢复草稿
                      </button>
                      <button
                        type="button"
                        className="btn-sm ghost"
                        onClick={() => {
                          clearPluginDraft(pendingDraft.key)
                          setPendingDraft(null)
                          notice('已丢弃本地草稿', 'info')
                        }}
                      >
                        丢弃草稿
                      </button>
                    </div>
                  </div>
                )}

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
                        <Code2 /> {isReadOnly ? '查看源码' : '编辑源码'}
                      </button>
                    )}
                    {workspaceTab === 'code' && (
                      <>
                        {!creating && isDirty && !isReadOnly && (
                          <button
                            type="button"
                            className="btn-sm ghost"
                            onClick={() => {
                              setCode(savedCode)
                              clearPluginDraft(selected)
                              setPendingDraft(null)
                              notice('已撤销未保存改动', 'info')
                            }}
                          >
                            <RotateCcw /> 撤销改动
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn-sm"
                          onClick={() => void onDryRun()}
                          disabled={testing || !targetPluginName}
                          title={isDirty ? '将提示确认保存线上代码后试跑' : '直接用当前线上版本试跑'}
                        >
                          <Play /> {testing ? '试跑中…' : isDirty ? '保存并试跑' : '立即试跑'}
                        </button>
                        <button
                          type="button"
                          className="primary btn-sm"
                          onClick={() => void onSave()}
                          disabled={saving || isReadOnly}
                          title={isReadOnly ? '只读插件不可保存，请使用「复制为新插件」' : '保存并热重载 (Ctrl+S)'}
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
                    {/* Capability & Editable Trial Parameters Grid */}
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
                        <div className="row-between">
                          <div className="plugin-info-card-head">
                            <SlidersHorizontal />
                            <strong>试跑参数调节 ({paramEntries.length})</strong>
                          </div>
                          {paramEntries.length > 0 && (
                            <button
                              type="button"
                              className="btn-sm ghost"
                              disabled={!hasModifiedTrialParams}
                              onClick={() => {
                                setTrialParams(defaultTrialParams)
                                notice('已恢复默认试跑参数', 'info')
                              }}
                              title="重置所有参数为插件声明的默认值"
                            >
                              <RotateCcw /> 恢复默认
                            </button>
                          )}
                        </div>
                        {paramEntries.length > 0 ? (
                          <div className="plugin-params-list">
                            {paramEntries.map(([key, spec]) => {
                              const choices = spec?.options ?? spec?.enum
                              const inferredType = (
                                spec?.type ?? (spec?.default !== undefined ? typeof spec.default : 'string')
                              ).toLowerCase()
                              const currentVal = trialParams[key] ?? defaultTrialParams[key]
                              const isSelect = (Array.isArray(choices) && choices.length > 0) || inferredType === 'select'
                              const isBool = inferredType === 'boolean' || inferredType === 'bool'
                              const isNumber =
                                inferredType === 'number' ||
                                inferredType === 'float' ||
                                inferredType === 'int' ||
                                inferredType === 'integer'
                              const isInt = inferredType === 'int' || inferredType === 'integer'
                              const numDefault = typeof spec?.default === 'number' ? spec.default : 0
                              const defaultStep = isInt
                                ? 1
                                : numDefault !== 0 && Math.abs(numDefault) < 0.05
                                  ? 0.001
                                  : 0.05

                              return (
                                <div key={key} className="plugin-param-row" style={{ alignItems: 'center' }}>
                                  <div className="plugin-param-main" style={{ flex: 1 }}>
                                    <strong>{spec?.label || key}</strong>
                                    <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                                      <span className="plugin-slug">{key}</span>
                                      <span className="plugin-param-default">
                                        默认 <code>{formatParamDefault(spec?.default)}</code>
                                      </span>
                                    </div>
                                    {spec?.description && (
                                      <small style={{ color: 'var(--muted)', fontSize: 11.5 }}>
                                        {spec.description}
                                      </small>
                                    )}
                                  </div>
                                  <div style={{ minWidth: 124, maxWidth: 180 }}>
                                    {isSelect ? (
                                      <select
                                        aria-label={spec?.label || key}
                                        value={String(currentVal ?? '')}
                                        onChange={(e) => {
                                          const rawVal = e.target.value
                                          const matched = (choices ?? []).find((c) => String(c) === rawVal)
                                          setTrialParams((prev) => ({
                                            ...prev,
                                            [key]: matched !== undefined ? matched : rawVal,
                                          }))
                                        }}
                                      >
                                        {(choices ?? []).map((opt) => (
                                          <option key={String(opt)} value={String(opt)}>
                                            {String(opt)}
                                          </option>
                                        ))}
                                      </select>
                                    ) : isBool ? (
                                      <label
                                        className="row"
                                        style={{
                                          gap: 6,
                                          cursor: 'pointer',
                                          justifyContent: 'flex-end',
                                          fontSize: 12.5,
                                        }}
                                      >
                                        <input
                                          type="checkbox"
                                          checked={Boolean(currentVal)}
                                          onChange={(e) =>
                                            setTrialParams((prev) => ({ ...prev, [key]: e.target.checked }))
                                          }
                                        />
                                        <span>{Boolean(currentVal) ? '已开启' : '已关闭'}</span>
                                      </label>
                                    ) : isNumber ? (
                                      <NumberInput
                                        ariaLabel={spec?.label || key}
                                        value={
                                          typeof currentVal === 'number' && Number.isFinite(currentVal)
                                            ? currentVal
                                            : numDefault
                                        }
                                        onChange={(val) =>
                                          setTrialParams((prev) => ({ ...prev, [key]: val }))
                                        }
                                        min={spec?.min ?? (key === 'threshold' ? 0 : undefined)}
                                        max={spec?.max ?? (key === 'threshold' ? 1 : undefined)}
                                        step={spec?.step ?? defaultStep}
                                        integer={isInt}
                                        fallback={numDefault}
                                      />
                                    ) : (
                                      <input
                                        type="text"
                                        aria-label={spec?.label || key}
                                        value={
                                          typeof currentVal === 'string'
                                            ? currentVal
                                            : currentVal === undefined || currentVal === null
                                              ? ''
                                              : JSON.stringify(currentVal)
                                        }
                                        placeholder={formatParamDefault(spec?.default)}
                                        onChange={(e) =>
                                          setTrialParams((prev) => ({ ...prev, [key]: e.target.value }))
                                        }
                                      />
                                    )}
                                  </div>
                                </div>
                              )
                            })}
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
                            已自动匹配推荐样本图并透传上方试跑参数，支持拖拽/点击/Ctrl+V 粘贴本地图片验证标注效果
                          </p>
                        </div>
                        <div className="row" style={{ gap: 8 }}>
                          {hasModifiedTrialParams && (
                            <Badge tone="info" title="试跑将使用当前表单中修改后的参数">
                              已调整参数
                            </Badge>
                          )}
                          <button
                            type="button"
                            className="btn-sm primary"
                            disabled={testing || !selected}
                            onClick={() => void onDryRun()}
                          >
                            <Play /> {testing ? '推理运行中…' : isDirty ? '保存并试跑' : '立即试跑'}
                          </button>
                        </div>
                      </div>

                      {/* Upload Dropzone + Visual Sample Picker */}
                      <div className="plugin-sample-bar">
                        <MediaDropzone
                          compact
                          previewUrl={customImage?.dataUrl}
                          fileName={customImage?.name}
                          hint="点击、拖拽或 Ctrl+V 粘贴本地图片作为试跑素材（JPG / PNG / WebP，≤ 11 MB）"
                          onSelect={(file, dataUrl) => {
                            const base64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl
                            if (!base64) return
                            setCustomImage({ name: file.name, dataUrl, base64 })
                            setTestOut(undefined)
                            setPreviewMode('annotated')
                          }}
                          onClear={() => {
                            setCustomImage(null)
                            setTestOut(undefined)
                          }}
                          onError={(msg) => notice(msg, 'error')}
                        />

                        {samples.length > 0 && (
                          <>
                            <span className="plugin-sample-label" style={{ marginTop: 4 }}>
                              <ImageIcon /> 内置样本图快捷选择
                            </span>
                            <div className="plugin-sample-strip" role="radiogroup" aria-label="选择测试素材">
                              {samples.map((s) => {
                                const isRec = s.url === activeMeta.recommendedSample
                                const isPicked = !customImage && s.url === sampleUrl
                                return (
                                  <button
                                    key={s.id}
                                    type="button"
                                    role="radio"
                                    aria-checked={isPicked}
                                    className={`plugin-sample-chip ${isPicked ? 'active' : ''}`}
                                    onClick={() => {
                                      setCustomImage(null)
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
                          </>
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
                              <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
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
                                点击右上角「{isDirty ? '保存并试跑' : '立即试跑'}」，系统会使用当前素材与试跑参数调用{' '}
                                <code>{selected}</code> 插件，返回标注画面、目标框和业务字段结果。
                              </p>
                              <button
                                type="button"
                                className="btn-sm primary"
                                disabled={testing || !selected}
                                onClick={() => void onDryRun()}
                              >
                                <Play /> {testing ? '推理运行中…' : isDirty ? '保存并试跑' : '立即试跑'}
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
                    {isReadOnly && (
                      <div className="warn-banner" role="status">
                        <div className="row" style={{ gap: 8 }}>
                          <Lock style={{ flexShrink: 0 }} />
                          <span>
                            当前插件为只读权限（内置只读插件或未映射可写源码文件），已禁用直接编辑与保存。您可以将其复制为新插件进行二次开发。
                          </span>
                        </div>
                        <button type="button" className="btn-sm primary" onClick={cloneAsNewPlugin}>
                          <Copy /> 复制为新插件
                        </button>
                      </div>
                    )}

                    {isDuplicateCreateName && (
                      <div className="inline-alert" role="alert">
                        <AlertCircle />
                        <span>插件标识「{newName}」已存在，请更换唯一标识后再保存。</span>
                      </div>
                    )}

                    {hasNameMismatch && (
                      <div className="warn-banner" role="status">
                        <div className="row" style={{ gap: 8 }}>
                          <AlertTriangle style={{ flexShrink: 0 }} />
                          <span>
                            {declaredCodeName
                              ? `代码中声明的插件名 name = "${declaredCodeName}" 与目标标识 "${targetPluginName}" 不一致，保存前需保持一致。`
                              : `代码中未找到 Plugin.name 声明，请确保包含 name = "${targetPluginName}"。`}
                          </span>
                        </div>
                        {declaredCodeName && (
                          <button
                            type="button"
                            className="btn-sm"
                            onClick={() => updateCodeFromEditor(syncCodePluginName(code, targetPluginName))}
                          >
                            一键同步为 "{targetPluginName}"
                          </button>
                        )}
                      </div>
                    )}

                    <div className="plugin-code-meta">
                      <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
                        {creating ? (
                          <label className="plugin-slug-field">
                            <span>插件标识</span>
                            <input
                              value={newName}
                              onChange={(e) => {
                                const val = e.target.value.toLowerCase().replace(/[^a-z0-9_]/g, '')
                                setNewName(val)
                                setSelected(val)
                                if (val) {
                                  setCode((prev) => syncCodePluginName(prev, val))
                                }
                              }}
                              placeholder="snake_case，如 helmet_check"
                            />
                          </label>
                        ) : (
                          <span className="mono-pill">{selected}.py</span>
                        )}
                        <span className="plugin-code-hint">{codeLineCount} 行</span>
                        <span className="plugin-code-hint">
                          {isReadOnly
                            ? '只读预览模式 · 可全选复制源码'
                            : 'AST 安全沙箱校验 · Tab 缩进保留撤销栈 · Ctrl+S 快速保存热重载'}
                        </span>
                      </div>
                      <div className="row" style={{ gap: 8 }}>
                        <CopyButton text={code} label="复制源码" />
                        {isDirty && <Badge tone="warning">未保存改动</Badge>}
                      </div>
                    </div>

                    {/* Synchronized Line-Number Code Editor */}
                    <div
                      className="code-editor-shell"
                      style={isReadOnly ? { opacity: 0.88 } : undefined}
                    >
                      <div
                        ref={gutterRef}
                        className="code-editor-gutter"
                        aria-hidden="true"
                        style={{
                          height: 460,
                          fontSize: 12.5,
                          lineHeight: '20px',
                          paddingTop: 12,
                          paddingBottom: 12,
                          overflow: 'hidden',
                        }}
                      >
                        {lineNumbers.map((n) => (
                          <div key={n} style={{ height: 20, lineHeight: '20px' }}>
                            {n}
                          </div>
                        ))}
                      </div>
                      <textarea
                        ref={editorRef}
                        className="code-editor-textarea"
                        value={code}
                        readOnly={isReadOnly}
                        wrap="off"
                        onChange={(e) => updateCodeFromEditor(e.target.value)}
                        onKeyDown={handleEditorKey}
                        onScroll={handleEditorScroll}
                        spellCheck={false}
                        aria-label="插件 Python 源码"
                        style={{
                          height: 460,
                          fontSize: 12.5,
                          lineHeight: '20px',
                          padding: '12px',
                          whiteSpace: 'pre',
                          overflow: 'auto',
                          cursor: isReadOnly ? 'default' : 'text',
                        }}
                      />
                    </div>

                    {testOut && (
                      <div className="plugin-code-testout">
                        <div className="row-between" style={{ marginBottom: 10 }}>
                          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                            <Badge tone="success">
                              <CheckCircle2 /> 试跑检出 {testOut.detections.length} 目标
                            </Badge>
                            <Badge tone="info">{(testOut.score * 100).toFixed(1)}%</Badge>
                            {testOut.engine && (
                              <Badge tone="neutral">{ENGINE_LABEL[testOut.engine] ?? testOut.engine}</Badge>
                            )}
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

      {/* Unsaved Changes 3-Action Guard Modal (Cancel / Discard / Save & Continue) */}
      {pendingAction && (
        <Modal
          title="存在未保存的代码改动"
          size="sm"
          dismissOnBackdrop={false}
          close={() => !saving && setPendingAction(null)}
          footer={
            <div className="form-actions" style={{ marginTop: 0 }}>
              <button type="button" disabled={saving} onClick={() => setPendingAction(null)}>
                取消
              </button>
              <button
                type="button"
                className="danger"
                disabled={saving}
                onClick={() => {
                  const action = pendingAction
                  clearPluginDraft(creating ? NEW_DRAFT_KEY : selected)
                  setPendingDraft(null)
                  setPendingAction(null)
                  isDirtyRef.current = false
                  void action.run()
                }}
              >
                放弃改动
              </button>
              {!isReadOnly && (
                <button
                  type="button"
                  className="primary"
                  disabled={saving}
                  onClick={async () => {
                    const action = pendingAction
                    const savedPlugin = await onSave()
                    if (!savedPlugin) return
                    setPendingAction(null)
                    void action.run()
                  }}
                >
                  <Save /> {saving ? '保存中…' : '先保存再继续'}
                </button>
              )}
            </div>
          }
        >
          <div className="stack-sm">
            <div className="row" style={{ alignItems: 'flex-start', gap: 10 }}>
              <AlertTriangle style={{ color: 'var(--warn)', flexShrink: 0, marginTop: 2 }} />
              <p className="confirm-text">
                当前插件「<strong>{creating ? newName || '新建插件' : selected}</strong>
                」存在未保存的修改。在执行「{pendingAction.label}」前，是否先保存重载？
              </p>
            </div>
            <div className="confirm-impacts">
              <small style={{ fontWeight: 600, color: 'var(--ink-strong)', marginBottom: 4 }}>
                操作说明：
              </small>
              <ul>
                <li>选择「先保存再继续」将校验并热重载当前代码，随后执行目标操作</li>
                <li>选择「放弃改动」将丢弃当前编辑器中的未保存修改及本地草稿</li>
              </ul>
            </div>
          </div>
        </Modal>
      )}
    </>
  )
}
