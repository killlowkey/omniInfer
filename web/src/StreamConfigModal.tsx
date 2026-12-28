import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  Brain,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Layers,
  LoaderCircle,
  SlidersHorizontal,
  Sparkles,
  Unlink,
  X,
  Zap,
} from 'lucide-react'
import {
  getEngines,
  isExplicitVisionModel,
  listPlugins,
  listWeights,
  modelSupportsVision,
  save,
  type Algorithm,
  type AnalysisMode,
  type EngineConfig,
  type EngineDescriptor,
  type PluginInfo,
  type PluginParamSpec,
  type SampleVideo,
  type Stream,
  type StreamPluginMount,
  type VlmReviewConfig,
  type WeightFile,
} from './api'
import { BUILTIN_PLUGIN_META, resolvePluginMeta } from './EnginesAndPlugins'
import { localizeLabel } from './DetectionOverlay'
import { Badge, Empty, Modal, NumberInput, Options, SearchInput, useConsole } from './ui'

type PluginParamSpecExt = PluginParamSpec & {
  options?: Array<string | number>
  enum?: Array<string | number>
  min?: number
  max?: number
  step?: number
}

const FALLBACK_CV_ENGINES: {
  id: string
  name: string
  domestic?: boolean
  device_kinds?: string[]
  weight_exts?: string[]
}[] = [
  { id: 'onnx', name: 'ONNX Runtime', device_kinds: ['auto', 'cpu', 'cuda', 'directml'], weight_exts: ['.onnx'] },
  { id: 'ultralytics', name: 'Ultralytics YOLO', device_kinds: ['auto', 'cuda', 'cpu'], weight_exts: ['.pt', '.onnx', '.engine'] },
  { id: 'tensorrt', name: 'NVIDIA TensorRT', device_kinds: ['cuda', 'auto'], weight_exts: ['.engine', '.trt', '.plan'] },
  { id: 'openvino', name: 'Intel OpenVINO', device_kinds: ['openvino', 'cpu', 'auto'], weight_exts: ['.xml', '.onnx'] },
  { id: 'opencv_dnn', name: 'OpenCV DNN', device_kinds: ['cpu', 'auto'], weight_exts: ['.onnx', '.weights', '.pb'] },
  { id: 'ascend_cann', name: '华为昇腾 CANN', domestic: true, device_kinds: ['ascend', 'auto'], weight_exts: ['.om', '.onnx'] },
  { id: 'rknn', name: '瑞芯微 RKNN', domestic: true, device_kinds: ['rknn', 'auto'], weight_exts: ['.rknn'] },
  { id: 'sophgo', name: '算能 Sophgo SAIL', domestic: true, device_kinds: ['auto', 'cpu'], weight_exts: ['.bmodel'] },
  { id: 'paddle', name: '百度飞桨 Paddle', domestic: true, device_kinds: ['auto', 'cuda', 'cpu'], weight_exts: ['.pdmodel', '.onnx'] },
  { id: 'mock', name: '本地演示引擎 (Mock)', device_kinds: ['cpu', 'auto'], weight_exts: [] },
]

const ENGINE_RECOMMENDED_DEVICE: Record<string, string> = {
  tensorrt: 'cuda',
  ascend_cann: 'ascend',
  rknn: 'rknn',
  openvino: 'openvino',
  opencv_dnn: 'cpu',
  mock: 'cpu',
  onnx: 'auto',
  ultralytics: 'auto',
}

const ENGINE_FALLBACK_EXTS: Record<string, string[]> = {
  onnx: ['.onnx'],
  ultralytics: ['.pt', '.onnx', '.engine'],
  tensorrt: ['.engine', '.trt', '.plan'],
  openvino: ['.xml', '.onnx'],
  opencv_dnn: ['.onnx', '.weights', '.pb'],
  ascend_cann: ['.om', '.onnx'],
  rknn: ['.rknn'],
  sophgo: ['.bmodel'],
  paddle: ['.pdmodel', '.onnx'],
}

const STATUS_BADGE_MAP: Record<
  string,
  { label: string; tone: 'success' | 'info' | 'warning' | 'neutral' }
> = {
  native: { label: '原生加速', tone: 'success' },
  onnx_compat: { label: 'ONNX 兼容', tone: 'info' },
  remote_ready: { label: '远程就绪', tone: 'info' },
  sdk_ready: { label: 'SDK 就绪', tone: 'neutral' },
  unavailable: { label: '未安装', tone: 'warning' },
  offline: { label: '离线', tone: 'neutral' },
}

const MODE_CARDS: {
  id: AnalysisMode
  title: string
  subtitle: string
  icon: typeof Zap
  accent: string
  tint: string
}[] = [
  {
    id: 'small_only',
    title: '仅小模型',
    subtitle: '达到阈值即告警',
    icon: Zap,
    accent: '#0891b2',
    tint: 'rgba(6, 182, 212, 0.12)',
  },
  {
    id: 'hybrid',
    title: '大小模型协同',
    subtitle: '小模型初筛，大模型复核',
    icon: Layers,
    accent: '#4f46e5',
    tint: 'rgba(79, 70, 229, 0.12)',
  },
  {
    id: 'large_only',
    title: '仅大模型',
    subtitle: '按巡检规则分析画面',
    icon: Brain,
    accent: '#9333ea',
    tint: 'rgba(147, 51, 234, 0.12)',
  },
]

const TRIGGER_STRATEGIES = [
  { id: 'gray_zone', title: '灰区复核' },
  { id: 'always', title: '全部复核' },
  { id: 'by_label', title: '按类别复核' },
] as const

const EVIDENCE_MODES = [
  { id: 'full', title: '仅全景' },
  { id: 'full_and_crops', title: '全景 + 特写' },
  { id: 'full_and_temporal', title: '全景 + 多帧' },
  { id: 'all', title: '全景 + 特写 + 多帧' },
] as const

const DECISION_MODES = [
  { id: 'vlm_veto', title: '大模型可否决' },
  { id: 'vlm_enhance', title: '仅补充描述' },
  { id: 'consensus', title: '加权判定' },
] as const

function ReviewChoices<T extends string>({ label, options, value, onChange }: {
  label: string
  options: readonly { id: T; title: string }[]
  value: T
  onChange: (value: T) => void
}) {
  return (
    <div role="group" aria-label={label} className="review-choices">
      <strong>{label}</strong>
      <div className={options.length === 4 ? 'choice-grid-4' : 'choice-grid-3'}>
        {options.map((option) => (
          <button
            key={option.id}
            type="button"
            className="choice-tile"
            aria-pressed={value === option.id}
            onClick={() => onChange(option.id)}
          >
            {value === option.id && <Check />}
            {option.title}
          </button>
        ))}
      </div>
    </div>
  )
}

const STEPS = [
  { id: 0, title: '视频源' },
  { id: 1, title: '识别模式' },
  { id: 2, title: '复核与布防' },
] as const

function inferInitialAnalysisMode(item: Stream | null): AnalysisMode {
  if (item?.analysis_mode) return item.analysis_mode
  if (item?.detect_mode === 'zero_shot') return 'large_only'
  return 'hybrid'
}

function inferInitialPlugins(item: Stream | null, algorithms: Algorithm[]): StreamPluginMount[] {
  if (item?.plugins && item.plugins.length > 0) {
    return item.plugins.map((p) => ({
      plugin: p.plugin,
      enabled: p.enabled !== false,
      classes: p.classes ? [...p.classes] : undefined,
      threshold: p.threshold,
      params: p.params ? { ...p.params } : undefined,
    }))
  }
  if (item?.algorithm_id) {
    const alg = algorithms.find((a) => a.id === item.algorithm_id)
    if (alg?.engine === 'plugin' && alg.plugin) {
      return [
        {
          plugin: alg.plugin,
          enabled: true,
          classes: item.classes ?? alg.classes,
          threshold: alg.threshold,
          params: alg.params ? { ...alg.params } : undefined,
        },
      ]
    }
    return [
      {
        plugin: 'object_detect',
        enabled: true,
        classes: item.classes ?? alg?.classes ?? ['person', 'car'],
        threshold: alg?.threshold ?? 0.28,
      },
    ]
  }
  return [
    {
      plugin: 'object_detect',
      enabled: true,
      classes: ['person', 'car'],
      threshold: 0.28,
    },
  ]
}

function inferInitialEngineConfig(item: Stream | null, algorithms: Algorithm[]): EngineConfig {
  if (item?.engine_config?.engine) {
    return {
      engine: item.engine_config.engine,
      weight: item.engine_config.weight ?? item.engine_config.path ?? 'weights/yolov8n.onnx',
      device: item.engine_config.device ?? 'auto',
      precision: item.engine_config.precision ?? 'fp32',
      url: item.engine_config.url ?? '',
      threshold: item.engine_config.threshold ?? 0.25,
    }
  }
  const alg = item?.algorithm_id ? algorithms.find((a) => a.id === item.algorithm_id) : undefined
  const rawEngine =
    alg && alg.engine !== 'plugin'
      ? alg.engine
      : item?.engine && !['plugin', 'zero_shot', 'large_only'].includes(item.engine)
        ? item.engine
        : 'onnx'
  return {
    engine: rawEngine,
    weight: alg?.path ?? 'weights/yolov8n.onnx',
    device: alg?.device ?? 'auto',
    precision: alg?.precision ?? 'fp32',
    url: alg?.url ?? '',
    threshold: alg?.threshold ?? 0.25,
  }
}

export function StreamConfigModal({
  item,
  sampleVideos,
  onClose,
  onSaved,
}: {
  item: Stream | null
  sampleVideos: SampleVideo[]
  onClose: () => void
  onSaved: () => void
}) {
  const { data, notice, confirm, navigate } = useConsole()

  const enabledVlmModels = useMemo(() => {
    const list = data.models.filter((m) => !m.disabled && modelSupportsVision(m))
    return [...list].sort((a, b) => {
      const aVlm = isExplicitVisionModel(a) ? 0 : 1
      const bVlm = isExplicitVisionModel(b) ? 0 : 1
      if (aVlm !== bVlm) return aVlm - bVlm
      return a.name.localeCompare(b.name)
    })
  }, [data.models])

  const defaultVlmModel = useMemo(
    () =>
      enabledVlmModels.find((m) => m.id === 'ollama-qwen3-vl')?.id ??
      enabledVlmModels.find((m) => isExplicitVisionModel(m))?.id ??
      enabledVlmModels[0]?.id ??
      '',
    [enabledVlmModels],
  )

  const [step, setStep] = useState<0 | 1 | 2>(0)
  const formRef = useRef<HTMLFormElement>(null)
  useEffect(() => {
    formRef.current?.closest('.modal-body')?.scrollTo({ top: 0 })
  }, [step])

  // Basic stream fields
  const [name, setName] = useState(item?.name ?? '')
  const [slugId, setSlugId] = useState(item?.id ?? '')
  const [url, setUrl] = useState(item?.url ?? 'sample://cctv_pedestrians.mp4')
  const [fps, setFps] = useState(item?.fps ?? 2)
  const [threshold, setThreshold] = useState(item?.threshold ?? 0.35)
  const [cooldown, setCooldown] = useState(item?.cooldown ?? 15)
  const [diff, setDiff] = useState(item?.diff ?? 0.02)
  const [minDwell, setMinDwell] = useState(item?.min_dwell_sec ?? 0)
  const [schedStart, setSchedStart] = useState(item?.schedule?.[0]?.start ?? '')
  const [schedEnd, setSchedEnd] = useState(item?.schedule?.[0]?.end ?? '')
  const [pipelineId, setPipelineId] = useState(item?.pipeline_id ?? '')
  const [advancedOpen, setAdvancedOpen] = useState(Boolean(item?.pipeline_id))

  // Core architecture states
  const [analysisMode, setAnalysisMode] = useState<AnalysisMode>(() => inferInitialAnalysisMode(item))
  const [engineCfg, setEngineCfg] = useState<EngineConfig>(() =>
    inferInitialEngineConfig(item, data.algorithms),
  )
  const [mounts, setMounts] = useState<StreamPluginMount[]>(() =>
    inferInitialPlugins(item, data.algorithms),
  )
  const [vlmCfg, setVlmCfg] = useState<VlmReviewConfig>(() => ({
    model: item?.vlm_review?.model || defaultVlmModel,
    prompt: item?.vlm_review?.prompt ?? item?.zero_shot_prompt ?? '',
    trigger_strategy: item?.vlm_review?.trigger_strategy ?? 'gray_zone',
    low_threshold: item?.vlm_review?.low_threshold ?? 0.35,
    high_threshold: item?.vlm_review?.high_threshold ?? 0.8,
    trigger_labels: item?.vlm_review?.trigger_labels ?? [],
    evidence_mode: item?.vlm_review?.evidence_mode ?? 'full_and_crops',
    max_crops: item?.vlm_review?.max_crops ?? 3,
    pad_ratio: item?.vlm_review?.pad_ratio ?? 0.15,
    decision_mode: item?.vlm_review?.decision_mode ?? 'vlm_veto',
    vlm_weight: item?.vlm_review?.vlm_weight ?? 0.6,
    consensus_threshold: item?.vlm_review?.consensus_threshold ?? 0.6,
  }))

  // Remote catalog state
  const [engines, setEngines] = useState<EngineDescriptor[]>([])
  const [plugins, setPlugins] = useState<PluginInfo[]>([])
  const [weights, setWeights] = useState<WeightFile[]>([])
  const [pluginQuery, setPluginQuery] = useState('')
  const [expandedCards, setExpandedCards] = useState<Record<string, boolean>>({})
  const [expandedParams, setExpandedParams] = useState<Record<string, boolean>>({})
  const [customClassDraft, setCustomClassDraft] = useState<Record<string, string>>({})
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [errorTick, setErrorTick] = useState(0)

  const errorBannerRef = useRef<HTMLDivElement>(null)
  const nameInputRef = useRef<HTMLInputElement>(null)
  const urlInputRef = useRef<HTMLInputElement>(null)

  // Track initial snapshot for isDirty detection (only set once on mount)
  const buildSnapshot = useCallback(
    (overrideModel?: string) =>
      JSON.stringify({
        name: name.trim(),
        slugId: slugId.trim(),
        url: url.trim(),
        fps,
        threshold,
        cooldown,
        diff,
        minDwell,
        schedStart,
        schedEnd,
        pipelineId,
        analysisMode,
        engineCfg,
        mounts: mounts
          .filter((m) => m.enabled)
          .map((m) => ({
            plugin: m.plugin,
            classes: m.classes,
            threshold: m.threshold,
            params: m.params,
          })),
        vlmCfg: {
          ...vlmCfg,
          model: overrideModel !== undefined ? overrideModel : vlmCfg.model,
        },
      }),
    [
      name,
      slugId,
      url,
      fps,
      threshold,
      cooldown,
      diff,
      minDwell,
      schedStart,
      schedEnd,
      pipelineId,
      analysisMode,
      engineCfg,
      mounts,
      vlmCfg,
    ],
  )

  const initialSnapRef = useRef<string | null>(null)
  if (initialSnapRef.current === null) {
    initialSnapRef.current = buildSnapshot()
  }

  useEffect(() => {
    const ctrl = new AbortController()
    Promise.allSettled([getEngines(ctrl.signal), listPlugins(ctrl.signal), listWeights(ctrl.signal)]).then(
      ([engRes, plugRes, wRes]) => {
        if (ctrl.signal.aborted) return
        if (engRes.status === 'fulfilled') setEngines(engRes.value.engines)
        if (plugRes.status === 'fulfilled') setPlugins(plugRes.value)
        if (wRes.status === 'fulfilled') setWeights(wRes.value)
      },
    )
    return () => ctrl.abort()
  }, [])

  // Fill default VLM model once models load without falsely marking form dirty
  useEffect(() => {
    if (!vlmCfg.model && defaultVlmModel) {
      const wasClean = buildSnapshot() === initialSnapRef.current
      setVlmCfg((prev) => ({ ...prev, model: defaultVlmModel }))
      if (wasClean) {
        initialSnapRef.current = buildSnapshot(defaultVlmModel)
      }
    }
  }, [defaultVlmModel, vlmCfg.model, buildSnapshot])

  const isDirty = buildSnapshot() !== initialSnapRef.current

  // Auto-scroll to error banner on validation failure
  useEffect(() => {
    if (error && errorBannerRef.current) {
      errorBannerRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
  }, [error, errorTick, step])

  const cvEngines = useMemo(() => {
    const filtered = engines.filter(
      (e) =>
        !e.disabled &&
        e.id !== 'plugin' &&
        (e.category === 'cv_general' || e.category === 'cv_domestic' || e.id === 'http'),
    )
    if (filtered.length > 0) return filtered
    return FALLBACK_CV_ENGINES.map((e) => ({
      id: e.id,
      name: e.name,
      category: e.domestic ? ('cv_domestic' as const) : ('cv_general' as const),
      vendor: '',
      domestic: Boolean(e.domestic),
      device_kinds: e.device_kinds ?? ['auto', 'cpu', 'cuda'],
      weight_exts: e.weight_exts ?? [],
      description: '',
      runtime_status: 'sdk_ready' as const,
      disabled: false,
    }))
  }, [engines])

  const activeEngineMeta = useMemo(
    () => cvEngines.find((e) => e.id === engineCfg.engine),
    [cvEngines, engineCfg.engine],
  )

  const engineWeightExts = useMemo(() => {
    const exts = activeEngineMeta?.weight_exts
    if (exts && exts.length > 0) return exts.map((x) => x.toLowerCase())
    return ENGINE_FALLBACK_EXTS[engineCfg.engine] ?? []
  }, [activeEngineMeta, engineCfg.engine])

  const filteredWeights = useMemo(() => {
    if (!engineWeightExts.length) return weights
    const matched = weights.filter((w) => {
      const lower = (w.path || w.name).toLowerCase()
      return engineWeightExts.some((ext) => lower.endsWith(ext))
    })
    return matched.length > 0 ? matched : weights
  }, [weights, engineWeightExts])

  const engineHasWarning =
    activeEngineMeta?.runtime_status === 'unavailable' ||
    activeEngineMeta?.runtime_status === 'offline'

  // Merge live worker plugins with builtin metadata
  const pluginCatalog = useMemo(() => {
    const byName = new Map<string, PluginInfo>()
    for (const p of plugins) byName.set(p.name, p)
    for (const bName of Object.keys(BUILTIN_PLUGIN_META)) {
      if (!byName.has(bName)) {
        const meta = BUILTIN_PLUGIN_META[bName]
        byName.set(bName, {
          name: bName,
          title: meta.title,
          category: meta.category,
          description: meta.description,
          scene: meta.scene,
          outputs: meta.outputs,
          supported_labels: meta.supportedLabels,
          default_vlm_prompt: meta.defaultVlmPrompt,
          recommended_sample: meta.recommendedSample,
          requires_base_model: meta.requiresBaseModel,
          version: '1.0.0',
          params_schema: {},
          editable: false,
          code: '',
        })
      }
    }
    const order = [
      'object_detect',
      'ppe_safety',
      'fire_smoke',
      'intrusion',
      'traffic_count',
      'defect_inspect',
    ]
    return Array.from(byName.values()).sort((a, b) => {
      const ia = order.indexOf(a.name)
      const ib = order.indexOf(b.name)
      if (ia !== -1 && ib !== -1) return ia - ib
      if (ia !== -1) return -1
      if (ib !== -1) return 1
      return a.name.localeCompare(b.name)
    })
  }, [plugins])

  const filteredPlugins = useMemo(() => {
    const q = pluginQuery.trim().toLowerCase()
    if (!q) return pluginCatalog
    return pluginCatalog.filter((p) => {
      const meta = resolvePluginMeta(p.name, p)
      return (
        p.name.toLowerCase().includes(q) ||
        meta.title.toLowerCase().includes(q) ||
        meta.category.toLowerCase().includes(q) ||
        meta.description.toLowerCase().includes(q) ||
        meta.supportedLabels.some((l) => l.toLowerCase().includes(q) || localizeLabel(l).includes(q))
      )
    })
  }, [pluginCatalog, pluginQuery])

  const mountMap = useMemo(() => {
    const map = new Map<string, StreamPluginMount>()
    for (const m of mounts) map.set(m.plugin, m)
    return map
  }, [mounts])

  const enabledMounts = useMemo(() => mounts.filter((m) => m.enabled), [mounts])

  const computeAvailableLabels = useCallback(
    (list: StreamPluginMount[]) => {
      const set = new Set<string>()
      for (const m of list) {
        if (!m.enabled) continue
        const info = pluginCatalog.find((p) => p.name === m.plugin)
        const meta = resolvePluginMeta(m.plugin, info)
        const labels = m.classes && m.classes.length > 0 ? m.classes : meta.supportedLabels
        for (const l of labels) set.add(l)
      }
      return Array.from(set)
    },
    [pluginCatalog],
  )

  const availableTriggerLabels = useMemo(
    () => computeAvailableLabels(mounts),
    [mounts, computeAvailableLabels],
  )

  const ghostTriggerLabels = useMemo(
    () => (vlmCfg.trigger_labels ?? []).filter((l) => !availableTriggerLabels.includes(l)),
    [vlmCfg.trigger_labels, availableTriggerLabels],
  )

  const pruneGhostTriggerLabels = useCallback(
    (nextMounts: StreamPluginMount[]) => {
      const validSet = new Set(computeAvailableLabels(nextMounts))
      setVlmCfg((prev) => {
        const cur = prev.trigger_labels ?? []
        if (!cur.length) return prev
        const removed = cur.filter((l) => !validSet.has(l))
        if (!removed.length) return prev
        notice(
          `已自动清理失效的复核类别：${removed.map((l) => localizeLabel(l)).join('、')}`,
          'info',
        )
        return {
          ...prev,
          trigger_labels: cur.filter((l) => validSet.has(l)),
        }
      })
    },
    [computeAvailableLabels, notice],
  )

  function handleEngineChange(nextEngineId: string) {
    const meta = cvEngines.find((e) => e.id === nextEngineId)
    const allowedDevices = meta?.device_kinds ?? []
    const exts = (meta?.weight_exts?.length ? meta.weight_exts : ENGINE_FALLBACK_EXTS[nextEngineId]) ?? []

    setEngineCfg((prev) => {
      let nextDevice = prev.device ?? 'auto'
      const recommended = ENGINE_RECOMMENDED_DEVICE[nextEngineId]
      if (recommended) {
        nextDevice = recommended
      } else if (allowedDevices.length > 0 && !allowedDevices.includes(nextDevice)) {
        nextDevice = allowedDevices.includes('auto') ? 'auto' : allowedDevices[0]
      }

      let nextWeight = prev.weight ?? ''
      if (exts.length > 0 && weights.length > 0) {
        const lowerCur = nextWeight.toLowerCase()
        const curMatches = exts.some((ext) => lowerCur.endsWith(ext.toLowerCase()))
        if (!curMatches) {
          const matched = weights.find((w) =>
            exts.some((ext) => (w.path || w.name).toLowerCase().endsWith(ext.toLowerCase())),
          )
          if (matched) nextWeight = matched.path || `weights/${matched.name}`
        }
      }
      return {
        ...prev,
        engine: nextEngineId,
        device: nextDevice,
        weight: nextWeight,
      }
    })
  }

  // Toggle plugin enabled/disabled WITHOUT deleting local draft config
  function togglePluginEnabled(info: PluginInfo) {
    const meta = resolvePluginMeta(info.name, info)
    let nextMounts: StreamPluginMount[] = []
    setMounts((prev) => {
      const idx = prev.findIndex((m) => m.plugin === info.name)
      if (idx >= 0) {
        const cur = prev[idx]
        const nextEnabled = !cur.enabled
        nextMounts = prev.map((m, i) => (i === idx ? { ...m, enabled: nextEnabled } : m))
        if (nextEnabled) {
          setExpandedCards((ex) => ({ ...ex, [info.name]: true }))
        }
        return nextMounts
      }
      const defaultClasses =
        info.name === 'object_detect'
          ? ['person', 'car']
          : info.name === 'ppe_safety'
            ? ['no_helmet', 'no_vest']
            : [...meta.supportedLabels]
      const defaultParams: Record<string, unknown> = {}
      for (const [k, spec] of Object.entries(info.params_schema ?? {})) {
        if (k !== 'threshold' && spec.default !== undefined) {
          defaultParams[k] = spec.default
        }
      }
      const thresDefault =
        typeof info.params_schema?.threshold?.default === 'number'
          ? info.params_schema.threshold.default
          : 0.28
      nextMounts = [
        ...prev,
        {
          plugin: info.name,
          enabled: true,
          classes: defaultClasses,
          threshold: thresDefault,
          params: Object.keys(defaultParams).length ? defaultParams : undefined,
        },
      ]
      setExpandedCards((ex) => ({ ...ex, [info.name]: true }))
      return nextMounts
    })
    queueMicrotask(() => {
      if (nextMounts.length > 0) pruneGhostTriggerLabels(nextMounts)
    })
  }

  function updateMount(pluginName: string, patch: Partial<StreamPluginMount>, checkTriggerLabels = false) {
    let nextMounts: StreamPluginMount[] = []
    setMounts((prev) => {
      nextMounts = prev.map((m) => (m.plugin === pluginName ? { ...m, ...patch } : m))
      return nextMounts
    })
    if (checkTriggerLabels) {
      queueMicrotask(() => {
        if (nextMounts.length > 0) pruneGhostTriggerLabels(nextMounts)
      })
    }
  }

  function togglePluginClass(pluginName: string, label: string, allSupported: string[]) {
    let nextMounts: StreamPluginMount[] = []
    setMounts((prev) => {
      nextMounts = prev.map((m) => {
        if (m.plugin !== pluginName) return m
        const current = m.classes !== undefined ? [...m.classes] : [...allSupported]
        const exists = current.includes(label)
        const next = exists ? current.filter((x) => x !== label) : [...current, label]
        return { ...m, classes: next }
      })
      return nextMounts
    })
    queueMicrotask(() => {
      if (nextMounts.length > 0) pruneGhostTriggerLabels(nextMounts)
    })
  }

  function addCustomClass(pluginName: string) {
    const raw = (customClassDraft[pluginName] ?? '').trim()
    if (!raw) return
    const tokens = raw
      .split(/[,，\s]+/)
      .map((s) => s.trim())
      .filter(Boolean)
    if (!tokens.length) return
    setMounts((prev) =>
      prev.map((m) => {
        if (m.plugin !== pluginName) return m
        const set = new Set(m.classes ?? [])
        for (const t of tokens) set.add(t)
        return { ...m, classes: Array.from(set) }
      }),
    )
    setCustomClassDraft((prev) => ({ ...prev, [pluginName]: '' }))
  }

  async function fillRecommendedPrompt() {
    if ((vlmCfg.prompt ?? '').trim().length > 0) {
      const ok = await confirm({
        title: '覆盖当前提示词？',
        message: '提示词输入框中已有内容，填充推荐提示词将会覆盖现有内容。',
        confirmText: '覆盖填充',
        cancelText: '取消',
        tone: 'warning',
      })
      if (!ok) return
    }
    if (analysisMode === 'large_only') {
      setVlmCfg((prev) => ({
        ...prev,
        prompt:
          '请作为现场视觉巡检专家检查画面是否存在消防通道堵塞、违规堆放杂物、人员未按规作业或明火烟雾等安全隐患，并说明具体位置与风险等级。',
      }))
      return
    }
    const prompts = enabledMounts
      .map((m) => {
        const info = pluginCatalog.find((p) => p.name === m.plugin)
        return resolvePluginMeta(m.plugin, info).defaultVlmPrompt
      })
      .filter(Boolean)
    const combined =
      prompts.length === 1
        ? prompts[0]
        : prompts.length > 1
          ? `请综合复核以下检测项是否属实并排除误报：${enabledMounts
              .map((m) => resolvePluginMeta(m.plugin, pluginCatalog.find((p) => p.name === m.plugin)).title)
              .join('、')}，并给出风险等级与判定理由。`
          : '请复核小模型检出的异常目标是否真实存在，排除反光、阴影与遮挡误报，并给出风险等级与判定理由。'
    setVlmCfg((prev) => ({ ...prev, prompt: combined }))
  }

  function failValidation(message: string, targetStep: 0 | 1 | 2, focusRef?: React.RefObject<HTMLInputElement | null>) {
    setError(message)
    setStep(targetStep)
    setErrorTick((t) => t + 1)
    if (focusRef) {
      setTimeout(() => focusRef.current?.focus(), 60)
    }
  }

  async function handleSubmit(e?: React.FormEvent) {
    e?.preventDefault()
    if (saving) return
    setError('')

    if (!name.trim()) {
      failValidation('请输入视频流名称', 0, nameInputRef)
      return
    }
    if (!url.trim()) {
      failValidation('请输入视频流地址', 0, urlInputRef)
      return
    }
    if (analysisMode !== 'large_only' && (engineCfg.engine === 'http' || engineCfg.engine === 'triton') && !engineCfg.url?.trim()) {
      failValidation('远程推理引擎需填写服务地址', 1)
      return
    }
    if (analysisMode !== 'large_only' && enabledMounts.length === 0) {
      failValidation('请至少启用 1 个算法插件', 1)
      return
    }
    if (
      analysisMode === 'hybrid' &&
      !pipelineId &&
      (vlmCfg.trigger_strategy ?? 'gray_zone') === 'gray_zone' &&
      (vlmCfg.low_threshold ?? 0.35) >= (vlmCfg.high_threshold ?? 0.8)
    ) {
      failValidation('灰区下限需小于上限', 2)
      return
    }
    if (analysisMode !== 'small_only' && !pipelineId && !vlmCfg.model) {
      failValidation('请选择视觉大模型。', 2)
      return
    }
    if ((schedStart && !schedEnd) || (!schedStart && schedEnd)) {
      setAdvancedOpen(true)
      failValidation('请补全布防时段，全天布防请留空。', 2)
      return
    }

    const schedule =
      schedStart && schedEnd
        ? [{ days: [1, 2, 3, 4, 5, 6, 7], start: schedStart, end: schedEnd }]
        : []

    const cleanedId = item
      ? item.id
      : slugId.trim() ||
        `${name.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'stream'}-${Date.now().toString(36).slice(-4)}`

    const payload: Omit<Stream, 'id'> & { id?: string } = {
      ...(item
        ? {
            region: item.region,
            mode: item.mode,
            protocol: item.protocol,
            device_id: item.device_id,
            channel_id: item.channel_id,
            transport: item.transport,
            annotate: item.annotate,
            roi: item.roi,
            exclude_rois: item.exclude_rois,
            tripwire: item.tripwire,
            tenant: item.tenant,
          }
        : {}),
      id: cleanedId,
      name: name.trim(),
      url: url.trim(),
      analysis_mode: analysisMode,
      detect_mode: analysisMode === 'large_only' ? 'zero_shot' : 'small_model',
      pipeline_id: pipelineId,
      algorithm_id: '',
      fps: Number(fps),
      threshold: Number(threshold),
      cooldown: Number(cooldown),
      diff: Number(diff),
      min_dwell_sec: Number(minDwell || 0),
      schedule,
    }

    if (analysisMode !== 'large_only') {
      payload.engine = engineCfg.engine
      payload.engine_config = {
        engine: engineCfg.engine,
        weight: engineCfg.weight?.trim() || undefined,
        device: engineCfg.device || 'auto',
        precision: engineCfg.precision || 'fp32',
        url: engineCfg.url?.trim() || undefined,
        threshold: Number(engineCfg.threshold ?? 0.25),
      }
      // Submit ONLY enabled plugins; disabled local drafts are not sent
      payload.plugins = enabledMounts.map((m) => ({
        plugin: m.plugin,
        enabled: true,
        classes: m.classes && m.classes.length > 0 ? m.classes : undefined,
        threshold: m.threshold !== undefined ? Number(m.threshold) : undefined,
        params: m.params && Object.keys(m.params).length > 0 ? m.params : undefined,
      }))
    } else {
      payload.engine = 'large_only'
      payload.plugins = []
      payload.zero_shot_prompt = vlmCfg.prompt?.trim() || undefined
    }

    if (analysisMode !== 'small_only') {
      const validSet = new Set(availableTriggerLabels)
      const cleanedTriggerLabels = (vlmCfg.trigger_labels ?? []).filter((l) => validSet.has(l))
      payload.vlm_review = {
        ...vlmCfg,
        trigger_labels: cleanedTriggerLabels,
        prompt: vlmCfg.prompt?.trim() || '',
        low_threshold: Number(vlmCfg.low_threshold ?? 0.35),
        high_threshold: Number(vlmCfg.high_threshold ?? 0.8),
        max_crops: Number(vlmCfg.max_crops ?? 3),
        pad_ratio: Number(vlmCfg.pad_ratio ?? 0.15),
        vlm_weight: Number(vlmCfg.vlm_weight ?? 0.6),
        consensus_threshold: Number(vlmCfg.consensus_threshold ?? 0.6),
      }
    }

    setSaving(true)
    try {
      await save('streams', payload)
      notice(item?.running ? '视频流配置已保存，正在生效' : '视频流配置已保存', 'success')
      onSaved()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setErrorTick((t) => t + 1)
    } finally {
      setSaving(false)
    }
  }

  const handleBeforeClose = useCallback(async () => {
    if (saving) return false
    if (!isDirty) return true
    return confirm({
      title: '放弃未保存的流配置？',
      message: '关闭后将丢失本次修改。',
      confirmText: '放弃修改',
      cancelText: '继续编辑',
      tone: 'warning',
    })
  }, [saving, isDirty, confirm])

  const handleCancelClick = async () => {
    if (await handleBeforeClose()) {
      onClose()
    }
  }

  const activePipeline = useMemo(
    () => (pipelineId ? data.pipelines.find((p) => p.id === pipelineId) : undefined),
    [data.pipelines, pipelineId],
  )
  const activePipelineName = activePipeline?.name || pipelineId
  const lowPct = Math.max(0, Math.min(95, Math.round((vlmCfg.low_threshold ?? 0.35) * 100)))
  const highPct = Math.min(100, Math.round((vlmCfg.high_threshold ?? 0.8) * 100))
  const isGrayZoneActive =
    analysisMode === 'hybrid' &&
    !pipelineId &&
    (vlmCfg.trigger_strategy ?? 'gray_zone') === 'gray_zone'

  return (
    <Modal
      title={item ? `配置视频流 · ${item.name}` : '新建视频流'}
      size="lg"
      close={onClose}
      beforeClose={handleBeforeClose}
      closeOnEsc={!saving}
      hideCloseButton={saving}
      footer={
        <div className="stream-cfg-actions">
          {item?.running && <span>保存后将重启视频流</span>}
          <div className="row" style={{ justifyContent: 'flex-end' }}>
            <button type="button" onClick={handleCancelClick} disabled={saving}>
              取消
            </button>
            {step > 0 && (
              <button
                type="button"
                disabled={saving}
                onClick={() => setStep((s) => Math.max(0, s - 1) as 0 | 1 | 2)}
              >
                <ChevronLeft size={14} /> 上一步
              </button>
            )}
            {step < 2 ? (
              <>
                {item && (
                  <button
                    type="button"
                    disabled={saving}
                    onClick={() => void handleSubmit()}
                  >
                    {saving && <LoaderCircle className="animate-spin" />}
                    {saving ? '保存中…' : '保存配置'}
                  </button>
                )}
                <button
                  type="button"
                  className="primary"
                  disabled={saving}
                  onClick={() => setStep((s) => Math.min(2, s + 1) as 0 | 1 | 2)}
                >
                  下一步 <ChevronRight size={14} />
                </button>
              </>
            ) : (
              <button
                type="button"
                className="primary"
                disabled={saving}
                onClick={() => void handleSubmit()}
              >
                {saving && <LoaderCircle className="animate-spin" />}
                {saving ? '保存中…' : '保存配置'}
              </button>
            )}
          </div>
        </div>
      }
    >
      <form ref={formRef} className="stream-cfg-form form-stack" onSubmit={handleSubmit}>
        {/* Top 3-step Navigation Bar */}
        <div className="step-bar" role="tablist" aria-label="视频流配置步骤">
          {STEPS.map((st) => {
            const isActive = step === st.id
            const isDone = step > st.id
            return (
              <button
                key={st.id}
                type="button"
                role="tab"
                aria-selected={isActive}
                className={`step-item ${isActive ? 'active' : isDone ? 'done' : ''}`}
                disabled={saving}
                onClick={() => setStep(st.id)}
              >
                <span className="step-num">
                  {isDone ? <Check size={11} /> : st.id + 1}
                </span>
                <span>{st.title}</span>
              </button>
            )
          })}
        </div>

        {/* Validation / API Error Banner */}
        {error && (
          <div ref={errorBannerRef} className="inline-alert" role="alert">
            <AlertCircle style={{ flexShrink: 0 }} />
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

        {/* ================= STEP 1: 视频源与采样 ================= */}
        {step === 0 && (
          <section className="stream-cfg-section">

            <div className="pair">
              <label>
                <span>流名称</span>
                <input
                  ref={nameInputRef}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  required
                  placeholder="如园区北门"
                />
              </label>
              <label>
                <span>流 ID（留空自动生成）</span>
                <input
                  value={slugId}
                  onChange={(e) => setSlugId(e.target.value)}
                  disabled={Boolean(item)}
                  placeholder="gate-cam-01"
                  className="mono"
                />
              </label>
            </div>

            <label>
              <div className="row-between" style={{ gap: 6, flexWrap: 'wrap' }}>
                <span>视频流地址</span>
                <div className="row" style={{ gap: 4, flexWrap: 'wrap' }}>
                  {sampleVideos.map((v) => (
                    <button
                      key={v.id}
                      type="button"
                      className="btn-sm ghost"
                      onClick={() => setUrl(v.url)}
                    >
                      {v.name}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="btn-sm ghost"
                    title="使用内置合成测试流（synthetic）进行调试验证"
                    onClick={() => setUrl('synthetic')}
                  >
                    合成测试流
                  </button>
                </div>
              </div>
              <input
                ref={urlInputRef}
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                required
                placeholder="rtsp://...、onvif://...、gb28181://... 或 sample://..."
              />
            </label>

            <div className={analysisMode === 'large_only' ? 'stream-cfg-grid3' : 'stream-cfg-grid4'}>
              <label>
                <span>采样 FPS</span>
                <NumberInput
                  min={0.05}
                  max={120}
                  step={0.5}
                  fallback={2}
                  value={fps}
                  onChange={setFps}
                  required
                />
              </label>

              {analysisMode !== 'large_only' && (
                <label>
                  <span>小模型触发阈值</span>
                  <NumberInput
                    min={0}
                    max={1}
                    step={0.05}
                    fallback={0.35}
                    value={threshold}
                    onChange={setThreshold}
                    required
                  />
                  {isGrayZoneActive && (
                    <small style={{ fontSize: 11 }}>
                      第 3 步灰区阈值优先
                    </small>
                  )}
                </label>
              )}

              <label>
                <span>告警冷却（秒）</span>
                <NumberInput
                  min={0}
                  step={1}
                  integer
                  fallback={15}
                  value={cooldown}
                  onChange={setCooldown}
                  required
                />
              </label>

              <label>
                <span>帧差阈值 (0~1)</span>
                <NumberInput
                  min={0}
                  max={1}
                  step={0.01}
                  fallback={0.02}
                  value={diff}
                  onChange={setDiff}
                />
              </label>
            </div>
          </section>
        )}

        {/* ================= STEP 2: 识别模式与插件 ================= */}
        {step === 1 && (
          <>
            <section className="stream-cfg-section">
              <div className="mode-card-grid">
                {MODE_CARDS.map((card) => {
                  const Icon = card.icon
                  const active = analysisMode === card.id
                  return (
                    <button
                      key={card.id}
                      type="button"
                      className="mode-card"
                      aria-pressed={active}
                      onClick={() => setAnalysisMode(card.id)}
                    >
                      <span className="mode-card-icon" style={{ background: card.tint, color: card.accent }}>
                        <Icon />
                      </span>
                      <span>
                        <strong>{card.title}</strong>
                        <small>{card.subtitle}</small>
                      </span>
                      {active && <Check />}
                    </button>
                  )
                })}
              </div>
            </section>

            {analysisMode !== 'large_only' && (
              <section className="stream-cfg-section">

                {/* Engine selector bar */}
                <div className="stream-engine-bar">
                  <div className="stream-cfg-grid4">
                    <label>
                      <div className="row-between">
                        <span>推理引擎</span>
                        {activeEngineMeta?.runtime_status &&
                          STATUS_BADGE_MAP[activeEngineMeta.runtime_status] && (
                            <Badge tone={STATUS_BADGE_MAP[activeEngineMeta.runtime_status].tone}>
                              {STATUS_BADGE_MAP[activeEngineMeta.runtime_status].label}
                            </Badge>
                          )}
                      </div>
                      <select
                        value={engineCfg.engine}
                        onChange={(e) => handleEngineChange(e.target.value)}
                      >
                        {cvEngines.map((eng) => (
                          <option key={eng.id} value={eng.id}>
                            {eng.name}
                            {eng.domestic ? ' · 国产' : ''}
                            {eng.runtime_status === 'unavailable'
                              ? ' [未安装]'
                              : eng.runtime_status === 'offline'
                                ? ' [离线]'
                                : ''}
                          </option>
                        ))}
                      </select>
                    </label>

                    {engineCfg.engine === 'http' || engineCfg.engine === 'triton' ? (
                      <label>
                        <span>远程服务地址</span>
                        <input
                          value={engineCfg.url ?? ''}
                          onChange={(e) =>
                            setEngineCfg((prev) => ({ ...prev, url: e.target.value }))
                          }
                          placeholder="http://127.0.0.1:8000/v2/models/..."
                          required
                        />
                      </label>
                    ) : (
                      <label>
                        <span title={engineWeightExts.join(' / ')}>检测权重</span>
                        <input
                          list="omni-weight-options"
                          value={engineCfg.weight ?? ''}
                          onChange={(e) =>
                            setEngineCfg((prev) => ({ ...prev, weight: e.target.value }))
                          }
                          placeholder={
                            engineWeightExts[0]
                              ? `weights/model${engineWeightExts[0]}`
                              : 'weights/yolov8n.onnx'
                          }
                        />
                        <datalist id="omni-weight-options">
                          {engineWeightExts.length === 0 || engineWeightExts.includes('.onnx') ? (
                            <option value="weights/yolov8n.onnx" />
                          ) : null}
                          {filteredWeights.map((w) => (
                            <option key={w.name} value={w.path || `weights/${w.name}`} />
                          ))}
                        </datalist>
                      </label>
                    )}

                    <label>
                      <span>运行设备</span>
                      <select
                        value={engineCfg.device ?? 'auto'}
                        onChange={(e) =>
                          setEngineCfg((prev) => ({ ...prev, device: e.target.value }))
                        }
                      >
                        <option value="auto">自动调度 (auto)</option>
                        <option value="cpu">CPU</option>
                        <option value="cuda">NVIDIA CUDA</option>
                        <option value="ascend">华为昇腾 NPU</option>
                        <option value="rknn">瑞芯微 NPU</option>
                        <option value="openvino">Intel OpenVINO</option>
                        <option value="directml">Windows DirectML</option>
                      </select>
                    </label>

                    <label>
                      <span>量化精度</span>
                      <select
                        value={engineCfg.precision ?? 'fp32'}
                        onChange={(e) =>
                          setEngineCfg((prev) => ({ ...prev, precision: e.target.value }))
                        }
                      >
                        <option value="fp32">FP32</option>
                        <option value="fp16">FP16</option>
                        <option value="int8">INT8</option>
                        <option value="bf16">BF16</option>
                      </select>
                    </label>
                  </div>
                </div>

                {engineHasWarning && activeEngineMeta && (
                  <div className="warn-banner" role="alert">
                    <div className="row" style={{ gap: 8 }}>
                      <AlertTriangle size={15} style={{ flexShrink: 0 }} />
                      <span style={{ fontSize: 12.5 }}>
                        引擎「{activeEngineMeta.name}」「
                        {STATUS_BADGE_MAP[activeEngineMeta.runtime_status]?.label ??
                          activeEngineMeta.runtime_status}
                        」，请选择就绪引擎或安装运行时。
                      </span>
                    </div>
                  </div>
                )}

                {/* Plugin Search Bar */}
                <div className="row-between" style={{ gap: 10, flexWrap: 'wrap' }}>
                  <strong>算法插件 · 已启用 {enabledMounts.length}</strong>
                  <SearchInput
                    value={pluginQuery}
                    onChange={setPluginQuery}
                    placeholder="搜索插件、场景或目标"
                  />
                </div>

                {/* Plugin Cards Grid or Empty Fallback */}
                {filteredPlugins.length === 0 ? (
                  <Empty
                    title="未找到匹配的算法插件"
                    description={`没有与「${pluginQuery}」相关的插件或目标类别`}
                    action={
                      <button
                        type="button"
                        className="btn-sm"
                        onClick={() => setPluginQuery('')}
                      >
                        清空搜索
                      </button>
                    }
                  />
                ) : (
                  <div className="stream-plugin-grid">
                    {filteredPlugins.map((info) => {
                      const meta = resolvePluginMeta(info.name, info)
                      const Icon = meta.icon
                      const mounted = mountMap.get(info.name)
                      const isEnabled = Boolean(mounted?.enabled)
                      const hasDraftPreserved = Boolean(mounted && !mounted.enabled)
                      const isExpanded = isEnabled && Boolean(expandedCards[info.name])
                      const allLabels = Array.from(
                        new Set([...meta.supportedLabels, ...(mounted?.classes ?? [])]),
                      )
                      const selectedLabels =
                        mounted?.classes !== undefined ? mounted.classes : meta.supportedLabels
                      const isUnlimitedClasses = selectedLabels.length === 0
                      const paramEntries = Object.entries(info.params_schema ?? {}).filter(
                        ([k]) => k !== 'threshold',
                      ) as Array<[string, PluginParamSpecExt]>
                      const paramsOpen = Boolean(expandedParams[info.name])

                      return (
                        <div
                          key={info.name}
                          className={`stream-plugin-card ${isEnabled ? 'enabled' : ''}`}
                        >
                          <div className="stream-plugin-head">
                            <button
                              type="button"
                              className="stream-plugin-toggle"
                              title={meta.description}
                              aria-expanded={isEnabled ? isExpanded : undefined}
                              aria-label={isEnabled ? `配置${meta.title}` : `启用并配置${meta.title}`}
                              onClick={() => {
                                if (!isEnabled) return togglePluginEnabled(info)
                                setExpandedCards((prev) => ({ ...prev, [info.name]: !prev[info.name] }))
                              }}
                            >
                              <span className="plugin-item-icon" style={{ background: meta.accentBg, color: meta.accentColor }}>
                                <Icon />
                              </span>
                              <span className="stream-plugin-copy">
                                <strong>{meta.title}</strong>
                                <Badge tone="neutral">{meta.category}</Badge>
                                {!meta.requiresBaseModel && <Badge tone="info">纯 CV</Badge>}
                                {hasDraftPreserved && <Badge tone="warning">已保留配置</Badge>}
                                {isEnabled && (
                                  <small>{isUnlimitedClasses ? '不限目标' : `已选 ${selectedLabels.length} 个目标`}</small>
                                )}
                              </span>
                              {isEnabled && (isExpanded ? <ChevronDown /> : <ChevronRight />)}
                            </button>
                            <button
                              type="button"
                              role="switch"
                              aria-label={meta.title}
                              title={isEnabled ? '停用并保留配置' : '启用'}
                              aria-checked={isEnabled}
                              className="stream-plugin-switch"
                              onClick={() => togglePluginEnabled(info)}
                            />
                          </div>

                          {isEnabled && mounted && isExpanded && (
                            <div className="stream-plugin-body">
                              {/* Detectable classes chips */}
                              <div className="stream-plugin-classes">
                                <div className="row-between">
                                  <strong>检测目标</strong>
                                  {allLabels.length > 0 && (
                                    <div className="row" style={{ gap: 8 }}>
                                      <button
                                        type="button"
                                        className="link-btn"
                                        onClick={() =>
                                          updateMount(info.name, { classes: [...allLabels] }, true)
                                        }
                                      >
                                        全选
                                      </button>
                                      <button
                                        type="button"
                                        className="link-btn"
                                        style={
                                          isUnlimitedClasses
                                            ? { fontWeight: 700, textDecoration: 'underline' }
                                            : undefined
                                        }
                                        onClick={() =>
                                          updateMount(info.name, { classes: [] }, true)
                                        }
                                      >
                                        不限
                                      </button>
                                    </div>
                                  )}
                                </div>

                                <div className="label-chip-wrap">
                                  {allLabels.map((lbl) => {
                                    const picked = selectedLabels.includes(lbl)
                                    return (
                                      <button
                                        key={lbl}
                                        type="button"
                                        className={`label-chip ${picked ? 'active' : ''}`}
                                        aria-pressed={picked}
                                        title={lbl}
                                        onClick={() => togglePluginClass(info.name, lbl, allLabels)}
                                      >
                                        {picked && <Check style={{ width: 11, height: 11 }} />}
                                        <span>{localizeLabel(lbl)}</span>
                                      </button>
                                    )
                                  })}
                                </div>

                                <div className="row" style={{ gap: 6, marginTop: 4 }}>
                                  <input
                                    type="text"
                                    value={customClassDraft[info.name] ?? ''}
                                    onChange={(e) =>
                                      setCustomClassDraft((prev) => ({
                                        ...prev,
                                        [info.name]: e.target.value,
                                      }))
                                    }
                                    onKeyDown={(e) => {
                                      if (e.key === 'Enter') {
                                        e.preventDefault()
                                        addCustomClass(info.name)
                                      }
                                    }}
                                    placeholder="自定义类别，逗号分隔"
                                    style={{ fontSize: 12, padding: '4px 8px', minHeight: 30 }}
                                  />
                                  <button
                                    type="button"
                                    className="btn-sm"
                                    onClick={() => addCustomClass(info.name)}
                                  >
                                    添加
                                  </button>
                                </div>
                              </div>

                              {/* Collapsible threshold & plugin params */}
                              <div className="stream-plugin-params-toggle">
                                <button
                                  type="button"
                                  className="link-btn row"
                                  aria-expanded={paramsOpen}
                                  style={{ gap: 4 }}
                                  onClick={() =>
                                    setExpandedParams((prev) => ({
                                      ...prev,
                                      [info.name]: !prev[info.name],
                                    }))
                                  }
                                >
                                  {paramsOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                                  <SlidersHorizontal size={12} />
                                  <span>
                                    阈值 ({mounted.threshold ?? 0.28})
                                    {paramEntries.length > 0
                                      ? ` 与 ${paramEntries.length} 项插件参数`
                                      : ''}
                                  </span>
                                </button>
                              </div>

                              {paramsOpen && (
                                <div className="pair" style={{ marginTop: 6 }}>
                                  <label>
                                    <span>插件置信度阈值</span>
                                    <NumberInput
                                      min={0}
                                      max={1}
                                      step={0.05}
                                      fallback={0.28}
                                      value={mounted.threshold ?? 0.28}
                                      onChange={(v) => updateMount(info.name, { threshold: v })}
                                    />
                                  </label>

                                  {paramEntries.map(([pk, pspec]) => {
                                    const curVal =
                                      mounted.params?.[pk] !== undefined
                                        ? mounted.params[pk]
                                        : pspec.default
                                    const enumOptions = pspec.options ?? pspec.enum
                                    const labelText = pspec.label || pk

                                    if (enumOptions && enumOptions.length > 0) {
                                      return (
                                        <label key={pk} title={pspec.description}>
                                          <span>{labelText}</span>
                                          <select
                                            value={String(curVal ?? enumOptions[0])}
                                            onChange={(e) => {
                                              const raw = e.target.value
                                              const matched = enumOptions.find(
                                                (opt) => String(opt) === raw,
                                              )
                                              updateMount(info.name, {
                                                params: {
                                                  ...(mounted.params ?? {}),
                                                  [pk]: matched !== undefined ? matched : raw,
                                                },
                                              })
                                            }}
                                          >
                                            {enumOptions.map((opt) => (
                                              <option key={String(opt)} value={String(opt)}>
                                                {String(opt)}
                                              </option>
                                            ))}
                                          </select>
                                        </label>
                                      )
                                    }

                                    if (pspec.type === 'boolean' || typeof curVal === 'boolean') {
                                      return (
                                        <label
                                          key={pk}
                                          title={pspec.description}
                                          style={{
                                            display: 'flex',
                                            alignItems: 'center',
                                            gap: 8,
                                            paddingTop: 18,
                                            cursor: 'pointer',
                                          }}
                                        >
                                          <input
                                            type="checkbox"
                                            checked={Boolean(curVal)}
                                            onChange={(e) =>
                                              updateMount(info.name, {
                                                params: {
                                                  ...(mounted.params ?? {}),
                                                  [pk]: e.target.checked,
                                                },
                                              })
                                            }
                                          />
                                          <span>{labelText}</span>
                                        </label>
                                      )
                                    }

                                    if (
                                      pspec.type === 'number' ||
                                      pspec.type === 'integer' ||
                                      pspec.type === 'float' ||
                                      typeof curVal === 'number'
                                    ) {
                                      return (
                                        <label key={pk} title={pspec.description}>
                                          <span>{labelText}</span>
                                          <NumberInput
                                            min={pspec.min}
                                            max={pspec.max}
                                            step={pspec.step ?? (pspec.type === 'integer' ? 1 : 0.1)}
                                            integer={pspec.type === 'integer'}
                                            fallback={typeof pspec.default === 'number' ? pspec.default : 0}
                                            value={Number(curVal ?? 0)}
                                            onChange={(v) =>
                                              updateMount(info.name, {
                                                params: {
                                                  ...(mounted.params ?? {}),
                                                  [pk]: v,
                                                },
                                              })
                                            }
                                          />
                                        </label>
                                      )
                                    }

                                    return (
                                      <label key={pk} title={pspec.description}>
                                        <span>{labelText}</span>
                                        <input
                                          type="text"
                                          value={String(curVal ?? '')}
                                          placeholder={pspec.description || ''}
                                          onChange={(e) =>
                                            updateMount(info.name, {
                                              params: {
                                                ...(mounted.params ?? {}),
                                                [pk]: e.target.value,
                                              },
                                            })
                                          }
                                        />
                                      </label>
                                    )
                                  })}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      )
                    })}
                  </div>
                )}
              </section>
            )}
          </>
        )}

        {/* ================= STEP 3: 复核策略与布防 ================= */}
        {step === 2 && (
          <>
            {analysisMode !== 'small_only' && (
              <section className="stream-cfg-section">
                {/* Pipeline Override Banner */}
                {pipelineId && (
                  <div className="warn-banner" role="status">
                    <div className="row" style={{ gap: 8 }}>
                      <AlertTriangle size={15} style={{ flexShrink: 0 }} />
                      <span style={{ fontSize: 12.5 }}>
                        流程「<strong>{activePipelineName}</strong>」已接管复核
                      </span>
                    </div>
                    <button
                      type="button"
                      className="btn-sm"
                      onClick={() => setPipelineId('')}
                    >
                      <Unlink size={13} /> 解除挂载
                    </button>
                  </div>
                )}

                <div className="stack" style={{ gap: 12, display: pipelineId ? 'none' : undefined }}>
                  {enabledVlmModels.length === 0 ? (
                    <div className="warn-banner">
                      <span style={{ fontSize: 12.5 }}>
                        暂无可用的视觉大模型
                      </span>
                      <button
                        type="button"
                        className="btn-sm primary"
                        onClick={() => {
                          onClose()
                          navigate('#models')
                        }}
                      >
                        添加模型 <ArrowRight size={13} />
                      </button>
                    </div>
                  ) : (
                    <div className={analysisMode === 'large_only' ? 'pair' : undefined}>
                      <label>
                        <span>视觉大模型 (VLM)</span>
                        <select
                          value={vlmCfg.model ?? ''}
                          onChange={(e) =>
                            setVlmCfg((prev) => ({ ...prev, model: e.target.value }))
                          }
                          required={!pipelineId}
                        >
                          <option value="">选择视觉大模型</option>
                          {vlmCfg.model &&
                            !enabledVlmModels.some((m) => m.id === vlmCfg.model) && (
                              <option value={vlmCfg.model}>
                                {(() => {
                                  const raw = data.models.find((m) => m.id === vlmCfg.model)
                                  if (!raw) return `[已删除] ${vlmCfg.model}`
                                  if (raw.disabled) return `[已禁用] ${raw.name}`
                                  return `[不支持视觉] ${raw.name}`
                                })()}
                              </option>
                            )}
                          {enabledVlmModels.map((m) => (
                            <option key={m.id} value={m.id}>
                              {isExplicitVisionModel(m) ? '[VLM]' : '[自定义]'} {m.name} ({m.engine})
                            </option>
                          ))}
                        </select>
                        {vlmCfg.model &&
                          !enabledVlmModels.some((m) => m.id === vlmCfg.model) && (
                            <small style={{ color: 'var(--bad)' }}>
                              当前配置的模型不可用或不支持图片/视觉输入，请重新选择多模态模型后再保存。
                            </small>
                          )}
                      </label>

                      {analysisMode === 'large_only' && (
                        <label>
                          <span>送审画面方式</span>
                          <select
                            value={vlmCfg.evidence_mode ?? 'full_and_temporal'}
                            onChange={(e) =>
                              setVlmCfg((prev) => ({
                                ...prev,
                                evidence_mode: e.target.value as VlmReviewConfig['evidence_mode'],
                              }))
                            }
                          >
                            <option value="full">仅当前全景画面</option>
                            <option value="full_and_temporal">全景画面 + 时序 3 帧拼接</option>
                          </select>
                        </label>
                      )}
                    </div>
                  )}

                  {analysisMode === 'hybrid' && (
                    <>
                      {/* Trigger Routing */}
                      <div className="vlm-sub-block">
                        <ReviewChoices
                          label="复核范围"
                          options={TRIGGER_STRATEGIES}
                          value={vlmCfg.trigger_strategy ?? 'gray_zone'}
                          onChange={(trigger_strategy) => setVlmCfg((prev) => ({ ...prev, trigger_strategy }))}
                        />

                        {(vlmCfg.trigger_strategy ?? 'gray_zone') === 'gray_zone' && (
                          <div className="gray-zone-box">
                            {lowPct < highPct ? (
                              <>
                                <div className="gray-zone-bar" aria-hidden="true">
                                  <span className="gz-drop" style={{ width: `${lowPct}%` }} />
                                  <span className="gz-vlm" style={{ width: `${highPct - lowPct}%` }} />
                                  <span className="gz-direct" style={{ width: `${100 - highPct}%` }} />
                                </div>
                                <div className="gray-zone-legend">
                                  <span>过滤 &lt;{lowPct}%</span>
                                  <span>复核 {lowPct}%~{highPct}%</span>
                                  <span>告警 ≥{highPct}%</span>
                                </div>
                              </>
                            ) : (
                              <span role="alert" className="inline-alert">灰区下限需小于上限</span>
                            )}
                            <div className="pair">
                              <label>
                                <span>灰区下限</span>
                                <NumberInput
                                  min={0}
                                  max={0.95}
                                  step={0.05}
                                  fallback={0.35}
                                  value={vlmCfg.low_threshold ?? 0.35}
                                  onChange={(v) =>
                                    setVlmCfg((prev) => ({ ...prev, low_threshold: v }))
                                  }
                                />
                              </label>
                              <label>
                                <span>灰区上限</span>
                                <NumberInput
                                  min={0.05}
                                  max={1}
                                  step={0.05}
                                  fallback={0.8}
                                  value={vlmCfg.high_threshold ?? 0.8}
                                  onChange={(v) =>
                                    setVlmCfg((prev) => ({ ...prev, high_threshold: v }))
                                  }
                                />
                              </label>
                            </div>
                          </div>
                        )}

                        {vlmCfg.trigger_strategy === 'by_label' && (
                          <div className="stack-sm" style={{ marginTop: 8 }}>
                            <small style={{ color: 'var(--ink-2)' }}>
                              复核类别（不选则全部复核）
                            </small>
                            {ghostTriggerLabels.length > 0 && (
                              <div className="warn-banner" style={{ padding: '6px 10px' }}>
                                <span style={{ fontSize: 12 }}>
                                  失效类别：
                                  {ghostTriggerLabels.map((l) => localizeLabel(l)).join('、')}
                                </span>
                                <button
                                  type="button"
                                  className="btn-sm"
                                  onClick={() =>
                                    setVlmCfg((prev) => ({
                                      ...prev,
                                      trigger_labels: (prev.trigger_labels ?? []).filter((l) =>
                                        availableTriggerLabels.includes(l),
                                      ),
                                    }))
                                  }
                                >
                                  清理失效类别
                                </button>
                              </div>
                            )}
                            <div className="label-chip-wrap">
                              {availableTriggerLabels.map((lbl) => {
                                const picked = (vlmCfg.trigger_labels ?? []).includes(lbl)
                                const cn = localizeLabel(lbl)
                                return (
                                  <button
                                    key={lbl}
                                    type="button"
                                    className={`label-chip ${picked ? 'active' : ''}`}
                                    aria-pressed={picked}
                                    title={lbl}
                                    onClick={() => {
                                      const cur = vlmCfg.trigger_labels ?? []
                                      const next = picked
                                        ? cur.filter((x) => x !== lbl)
                                        : [...cur, lbl]
                                      setVlmCfg((prev) => ({ ...prev, trigger_labels: next }))
                                    }}
                                  >
                                    {picked && <Check style={{ width: 11, height: 11 }} />}
                                    <span>{cn}</span>
                                  </button>
                                )
                              })}
                            </div>
                          </div>
                        )}
                      </div>

                      {/* Evidence Fusion */}
                      <div className="vlm-sub-block">
                        <ReviewChoices
                          label="送审画面"
                          options={EVIDENCE_MODES}
                          value={vlmCfg.evidence_mode ?? 'full_and_crops'}
                          onChange={(evidence_mode) => setVlmCfg((prev) => ({ ...prev, evidence_mode }))}
                        />
                        {(vlmCfg.evidence_mode === 'full_and_crops' ||
                          vlmCfg.evidence_mode === 'all') && (
                          <div className="pair" style={{ marginTop: 8 }}>
                            <label>
                              <span>最多裁剪目标数 (1~4)</span>
                              <NumberInput
                                min={1}
                                max={4}
                                step={1}
                                integer
                                fallback={3}
                                value={vlmCfg.max_crops ?? 3}
                                onChange={(v) => setVlmCfg((prev) => ({ ...prev, max_crops: v }))}
                              />
                            </label>
                            <label>
                              <span>扩边比例 (0~0.5)</span>
                              <NumberInput
                                min={0}
                                max={0.5}
                                step={0.05}
                                fallback={0.15}
                                value={vlmCfg.pad_ratio ?? 0.15}
                                onChange={(v) => setVlmCfg((prev) => ({ ...prev, pad_ratio: v }))}
                              />
                            </label>
                          </div>
                        )}
                      </div>

                      {/* Decision Fusion */}
                      <div className="vlm-sub-block">
                        <ReviewChoices
                          label="告警判定"
                          options={DECISION_MODES}
                          value={vlmCfg.decision_mode ?? 'vlm_veto'}
                          onChange={(decision_mode) => setVlmCfg((prev) => ({ ...prev, decision_mode }))}
                        />
                        {vlmCfg.decision_mode === 'consensus' && (
                          <div className="pair" style={{ marginTop: 8 }}>
                            <label>
                              <span>
                                大模型权重 ({Math.round((vlmCfg.vlm_weight ?? 0.6) * 100)}% / 小模型{' '}
                                {Math.round((1 - (vlmCfg.vlm_weight ?? 0.6)) * 100)}%)
                              </span>
                              <input
                                type="range"
                                min="0.1"
                                max="0.9"
                                step="0.05"
                                value={vlmCfg.vlm_weight ?? 0.6}
                                onChange={(e) =>
                                  setVlmCfg((prev) => ({
                                    ...prev,
                                    vlm_weight: Number(e.target.value),
                                  }))
                                }
                              />
                            </label>
                            <label>
                              <span>综合确认阈值</span>
                              <NumberInput
                                min={0.1}
                                max={0.99}
                                step={0.05}
                                fallback={0.6}
                                value={vlmCfg.consensus_threshold ?? 0.6}
                                onChange={(v) =>
                                  setVlmCfg((prev) => ({ ...prev, consensus_threshold: v }))
                                }
                              />
                            </label>
                          </div>
                        )}
                      </div>
                    </>
                  )}

                  <label>
                    <div className="row-between">
                      <span>
                        {analysisMode === 'large_only'
                          ? '巡检规则'
                          : '复核提示词'}
                      </span>
                      <button
                        type="button"
                        className="btn-sm ghost"
                        onClick={() => void fillRecommendedPrompt()}
                      >
                        <Sparkles size={12} />
                        填入推荐内容
                      </button>
                    </div>
                    <textarea
                      rows={3}
                      value={vlmCfg.prompt ?? ''}
                      onChange={(e) =>
                        setVlmCfg((prev) => ({ ...prev, prompt: e.target.value }))
                      }
                      placeholder={
                        analysisMode === 'large_only'
                          ? '例如，检查消防通道是否堵塞'
                          : '留空时根据插件自动生成'
                      }
                    />
                  </label>
                </div>
              </section>
            )}

            {/* Advanced collapsible: dwell, schedule, optional pipeline override */}
            <details
              className="stream-cfg-advanced"
              open={advancedOpen || analysisMode === 'small_only'}
              onToggle={(e) => setAdvancedOpen((e.currentTarget as HTMLDetailsElement).open)}
            >
              <summary>
                <span className="row" style={{ display: 'inline-flex', gap: 8, flexWrap: 'wrap', verticalAlign: 'middle' }}>
                  <span>布防与流程</span>
                  {minDwell > 0 && <Badge tone="info">停留 ≥ {minDwell}s</Badge>}
                  {schedStart && schedEnd && (
                    <Badge tone="info">
                      布防 {schedStart}~{schedEnd}
                    </Badge>
                  )}
                  {(schedStart && !schedEnd) || (!schedStart && schedEnd) ? (
                    <Badge tone="warning">布防时段未填全</Badge>
                  ) : null}
                  {pipelineId && <Badge tone="warning">流程：{activePipelineName}</Badge>}
                  {minDwell <= 0 && !schedStart && !schedEnd && !pipelineId && (
                    <span className="muted" style={{ fontSize: 11.5, fontWeight: 400 }}>
                      全天
                    </span>
                  )}
                </span>
              </summary>
              <div className="stream-cfg-advanced-body">
                <div className="stream-cfg-grid3">
                  <label>
                    <span>最短停留触发（秒）</span>
                    <NumberInput
                      min={0}
                      step={0.5}
                      fallback={0}
                      value={minDwell}
                      onChange={setMinDwell}
                    />
                  </label>
                  <label>
                    <span>布防开始时间（留空全天）</span>
                    <input
                      type="time"
                      value={schedStart}
                      onChange={(e) => setSchedStart(e.target.value)}
                    />
                  </label>
                  <label>
                    <span>布防结束时间（支持跨夜）</span>
                    <input
                      type="time"
                      value={schedEnd}
                      onChange={(e) => setSchedEnd(e.target.value)}
                    />
                  </label>
                </div>
                <label>
                  <span>编排流程</span>
                  <select value={pipelineId} onChange={(e) => setPipelineId(e.target.value)}>
                    <option value="">不挂载，使用当前策略</option>
                    <Options items={data.pipelines} />
                  </select>
                </label>
              </div>
            </details>
          </>
        )}
      </form>
    </Modal>
  )
}
