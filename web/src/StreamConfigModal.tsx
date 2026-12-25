import { useEffect, useMemo, useState } from 'react'
import {
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Layers,
  Plus,
  Search,
  SlidersHorizontal,
  Sparkles,
  Zap,
} from 'lucide-react'
import {
  getEngines,
  listPlugins,
  listWeights,
  save,
  type Algorithm,
  type AnalysisMode,
  type EngineConfig,
  type EngineDescriptor,
  type PluginInfo,
  type SampleVideo,
  type Stream,
  type StreamPluginMount,
  type VlmReviewConfig,
  type WeightFile,
} from './api'
import { BUILTIN_PLUGIN_META, resolvePluginMeta } from './EnginesAndPlugins'
import { localizeLabel } from './DetectionOverlay'
import { Badge, Modal, Options, useConsole } from './ui'

const FALLBACK_CV_ENGINES: { id: string; name: string; domestic?: boolean }[] = [
  { id: 'onnx', name: 'ONNX Runtime' },
  { id: 'ultralytics', name: 'Ultralytics YOLO' },
  { id: 'tensorrt', name: 'NVIDIA TensorRT' },
  { id: 'openvino', name: 'Intel OpenVINO' },
  { id: 'opencv_dnn', name: 'OpenCV DNN' },
  { id: 'ascend_cann', name: '华为昇腾 CANN', domestic: true },
  { id: 'rknn', name: '瑞芯微 RKNN', domestic: true },
  { id: 'sophgo', name: '算能 Sophgo SAIL', domestic: true },
  { id: 'paddle', name: '百度飞桨 Paddle', domestic: true },
  { id: 'mock', name: '本地演示引擎 (Mock)' },
]

const STATUS_BADGE_MAP: Record<string, { label: string; tone: 'success' | 'info' | 'warning' | 'neutral' }> = {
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
    title: '只小模型',
    subtitle: '纯 CV 引擎 + 算法插件高频检测，达阈值直出告警，零大模型耗时与费用',
    icon: Zap,
    accent: '#0891b2',
    tint: 'rgba(6, 182, 212, 0.12)',
  },
  {
    id: 'hybrid',
    title: '大小模型协同',
    subtitle: '小模型实时初筛，按触发路由、画面复合与判定融合策略交由大模型复核',
    icon: Layers,
    accent: '#4f46e5',
    tint: 'rgba(79, 70, 229, 0.12)',
  },
  {
    id: 'large_only',
    title: '只大模型',
    subtitle: '无需小模型与权重，按冷却与帧差抽帧直接送 VLM 按自然语言规则巡检',
    icon: Brain,
    accent: '#9333ea',
    tint: 'rgba(147, 51, 234, 0.12)',
  },
]

const TRIGGER_STRATEGIES: {
  id: NonNullable<VlmReviewConfig['trigger_strategy']>
  title: string
  desc: string
}[] = [
  { id: 'gray_zone', title: '灰区复核（省算力）', desc: '低于下限丢弃，灰区送大模型，高于上限直出' },
  { id: 'always', title: '全量复核', desc: '小模型每次触发均送大模型二次研判' },
  { id: 'by_label', title: '按指定类别复核', desc: '仅指定高风险目标送大模型，其余直出' },
]

const EVIDENCE_MODES: {
  id: NonNullable<VlmReviewConfig['evidence_mode']>
  title: string
  desc: string
}[] = [
  { id: 'full', title: '仅全景画面', desc: '单张完整帧，Token 消耗最低' },
  { id: 'full_and_crops', title: '全景 + 目标特写', desc: '自动裁剪 Top-K 目标放大图辅助细节判断' },
  { id: 'full_and_temporal', title: '全景 + 时序多帧', desc: '附加触发前后 3 帧拼接条判断持续行为' },
  { id: 'all', title: '全量复合', desc: '全景 + 目标特写 + 时序多帧，准确率最高' },
]

const DECISION_MODES: {
  id: NonNullable<VlmReviewConfig['decision_mode']>
  title: string
  desc: string
}[] = [
  { id: 'vlm_veto', title: '大模型一票否决', desc: '大模型判否自动过滤误报，适合高降噪场景' },
  { id: 'vlm_enhance', title: '仅语义增强', desc: '保留小模型告警，大模型补充描述与风险定级' },
  { id: 'consensus', title: '联合置信度融合', desc: '按权重加权大小模型置信度，过综合阈值才告警' },
]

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
  const { data, notice } = useConsole()

  const enabledVlmModels = useMemo(
    () =>
      data.models.filter(
        (m) => !m.disabled && (!m.type || m.type === 'vlm' || m.type === 'llm'),
      ),
    [data.models],
  )
  const defaultVlmModel = useMemo(
    () =>
      enabledVlmModels.find((m) => m.id === 'ollama-qwen3-vl')?.id ??
      enabledVlmModels.find((m) => m.type === 'vlm')?.id ??
      enabledVlmModels[0]?.id ??
      '',
    [enabledVlmModels],
  )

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
  const [expandedParams, setExpandedParams] = useState<Record<string, boolean>>({})
  const [customClassDraft, setCustomClassDraft] = useState<Record<string, string>>({})
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')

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

  // Keep default VLM model filled once models load
  useEffect(() => {
    if (!vlmCfg.model && defaultVlmModel) {
      setVlmCfg((prev) => ({ ...prev, model: defaultVlmModel }))
    }
  }, [defaultVlmModel, vlmCfg.model])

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
      category: e.domestic ? 'cv_domestic' : 'cv_general',
      vendor: '',
      domestic: Boolean(e.domestic),
      device_kinds: ['auto', 'cpu', 'cuda'],
      description: '',
      runtime_status: 'sdk_ready',
      disabled: false,
    }))
  }, [engines])

  const activeEngineMeta = useMemo(
    () => cvEngines.find((e) => e.id === engineCfg.engine),
    [cvEngines, engineCfg.engine],
  )

  // Merge live worker plugins with builtin metadata so cards always display cleanly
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
    const order = ['object_detect', 'ppe_safety', 'fire_smoke', 'intrusion', 'traffic_count', 'defect_inspect']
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
        meta.supportedLabels.some((l) => l.toLowerCase().includes(q))
      )
    })
  }, [pluginCatalog, pluginQuery])

  const mountMap = useMemo(() => {
    const map = new Map<string, StreamPluginMount>()
    for (const m of mounts) map.set(m.plugin, m)
    return map
  }, [mounts])

  const enabledMounts = useMemo(() => mounts.filter((m) => m.enabled), [mounts])

  // Aggregate all detectable labels across enabled plugins for hybrid "by_label" trigger selector
  const availableTriggerLabels = useMemo(() => {
    const set = new Set<string>()
    for (const m of enabledMounts) {
      const info = pluginCatalog.find((p) => p.name === m.plugin)
      const meta = resolvePluginMeta(m.plugin, info)
      const labels = m.classes && m.classes.length > 0 ? m.classes : meta.supportedLabels
      for (const l of labels) set.add(l)
    }
    return Array.from(set)
  }, [enabledMounts, pluginCatalog])

  function togglePlugin(info: PluginInfo) {
    const meta = resolvePluginMeta(info.name, info)
    setMounts((prev) => {
      const idx = prev.findIndex((m) => m.plugin === info.name)
      if (idx >= 0) {
        const cur = prev[idx]
        if (cur.enabled) {
          return prev.filter((m) => m.plugin !== info.name)
        }
        return prev.map((m, i) => (i === idx ? { ...m, enabled: true } : m))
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
      return [
        ...prev,
        {
          plugin: info.name,
          enabled: true,
          classes: defaultClasses,
          threshold: thresDefault,
          params: Object.keys(defaultParams).length ? defaultParams : undefined,
        },
      ]
    })
  }

  function updateMount(pluginName: string, patch: Partial<StreamPluginMount>) {
    setMounts((prev) =>
      prev.map((m) => (m.plugin === pluginName ? { ...m, ...patch } : m)),
    )
  }

  function togglePluginClass(pluginName: string, label: string, allSupported: string[]) {
    setMounts((prev) =>
      prev.map((m) => {
        if (m.plugin !== pluginName) return m
        const current = m.classes ? [...m.classes] : [...allSupported]
        const exists = current.includes(label)
        const next = exists ? current.filter((x) => x !== label) : [...current, label]
        return { ...m, classes: next }
      }),
    )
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

  function fillRecommendedPrompt() {
    if (analysisMode === 'large_only') {
      setVlmCfg((prev) => ({
        ...prev,
        prompt:
          '请作为现场视觉巡检专家检查画面是否存在消防通道堵塞、违规堆放杂物、人员未按规作业或明火烟雾等安全隐患，返回 JSON {confirmed, confidence, risk_level, description, reason}。',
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
              .join('、')}。返回 JSON {confirmed, confidence, risk_level, description, reason}。`
          : '请复核小模型检出的异常目标是否真实存在，返回 JSON {confirmed, confidence, risk_level, description, reason}。'
    setVlmCfg((prev) => ({ ...prev, prompt: combined }))
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    setError('')
    if (!name.trim()) {
      setError('请输入视频流名称')
      return
    }
    if (!url.trim()) {
      setError('请输入视频流地址')
      return
    }
    if (analysisMode !== 'large_only' && enabledMounts.length === 0) {
      setError('请至少启用 1 个算法插件')
      return
    }
    if (
      analysisMode === 'hybrid' &&
      !pipelineId &&
      vlmCfg.trigger_strategy === 'gray_zone' &&
      (vlmCfg.low_threshold ?? 0.35) >= (vlmCfg.high_threshold ?? 0.8)
    ) {
      setError('灰区下限必须小于灰区上限')
      return
    }
    if (analysisMode !== 'small_only' && !pipelineId && !vlmCfg.model) {
      setError('请选择用于复核/巡检的视觉大模型')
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
      payload.vlm_review = {
        ...vlmCfg,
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
      notice('视频流配置已保存', 'success')
      onSaved()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setSaving(false)
    }
  }

  const lowPct = Math.round((vlmCfg.low_threshold ?? 0.35) * 100)
  const highPct = Math.round((vlmCfg.high_threshold ?? 0.8) * 100)

  return (
    <Modal
      title={item ? `配置视频流 · ${item.name}` : '新建视频流'}
      subtitle="单路流独立选择推理引擎、挂载多个算法插件与检测目标，并配置大小模型复合分析策略"
      size="lg"
      close={onClose}
    >
      <form className="stream-cfg-form" onSubmit={handleSubmit}>
        {error && (
          <div className="warn-banner" role="alert">
            {error}
          </div>
        )}

        {/* Section 1: Basic & Media Source */}
        <section className="stream-cfg-section">
          <div className="stream-cfg-sec-head">
            <strong>1. 基础信息与视频源</strong>
          </div>
          <div className="pair">
            <label>
              <span>流名称</span>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                placeholder="如：园区北门通道 / 1号车间产线"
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
            <div className="row-between">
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
                  onClick={() => setUrl('synthetic')}
                >
                  synthetic
                </button>
              </div>
            </div>
            <input
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              required
              placeholder="rtsp://...、onvif://...、gb28181://... 或 sample://..."
            />
          </label>
          <div className="stream-cfg-grid4">
            <label>
              <span>采样 FPS</span>
              <input
                type="number"
                min="0.05"
                max="120"
                step="any"
                value={fps}
                onChange={(e) => setFps(Number(e.target.value))}
                required
              />
            </label>
            <label>
              <span>触发阈值</span>
              <input
                type="number"
                min="0"
                max="1"
                step="0.05"
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                required
              />
            </label>
            <label>
              <span>告警冷却（秒）</span>
              <input
                type="number"
                min="0"
                step="1"
                value={cooldown}
                onChange={(e) => setCooldown(Number(e.target.value))}
                required
              />
            </label>
            <label>
              <span>帧差跳过阈值</span>
              <input
                type="number"
                min="0"
                max="1"
                step="0.01"
                value={diff}
                onChange={(e) => setDiff(Number(e.target.value))}
              />
            </label>
          </div>
        </section>

        {/* Section 2: Analysis Mode */}
        <section className="stream-cfg-section">
          <div className="stream-cfg-sec-head">
            <strong>2. 分析模式</strong>
            <small>决定小模型与视觉大模型的分工方式</small>
          </div>
          <div className="mode-card-grid">
            {MODE_CARDS.map((card) => {
              const Icon = card.icon
              const active = analysisMode === card.id
              return (
                <button
                  key={card.id}
                  type="button"
                  className={`mode-card ${active ? 'active' : ''}`}
                  onClick={() => setAnalysisMode(card.id)}
                >
                  <div className="row-between">
                    <span className="mode-card-icon" style={{ background: card.tint, color: card.accent }}>
                      <Icon />
                    </span>
                    {active && (
                      <span className="mode-card-check">
                        <Check />
                      </span>
                    )}
                  </div>
                  <strong>{card.title}</strong>
                  <small>{card.subtitle}</small>
                </button>
              )
            })}
          </div>
        </section>

        {/* Section 3: Engine & Algorithm Plugins */}
        {analysisMode !== 'large_only' && (
          <section className="stream-cfg-section">
            <div className="stream-cfg-sec-head">
              <div className="row" style={{ gap: 8 }}>
                <strong>3. 推理引擎与算法插件</strong>
                <Badge tone="info">已挂 {enabledMounts.length} 个插件</Badge>
              </div>
              <small>同路流多插件共享单次底座推理，不重复消耗算力</small>
            </div>

            {/* Engine selector bar */}
            <div className="stream-engine-bar">
              <div className="stream-cfg-grid4">
                <label>
                  <div className="row-between">
                    <span>推理引擎</span>
                    {activeEngineMeta?.runtime_status && STATUS_BADGE_MAP[activeEngineMeta.runtime_status] && (
                      <Badge tone={STATUS_BADGE_MAP[activeEngineMeta.runtime_status].tone}>
                        {STATUS_BADGE_MAP[activeEngineMeta.runtime_status].label}
                      </Badge>
                    )}
                  </div>
                  <select
                    value={engineCfg.engine}
                    onChange={(e) => setEngineCfg((prev) => ({ ...prev, engine: e.target.value }))}
                  >
                    {cvEngines.map((eng) => (
                      <option key={eng.id} value={eng.id}>
                        {eng.name}
                        {eng.domestic ? ' · 国产' : ''}
                      </option>
                    ))}
                  </select>
                </label>

                {engineCfg.engine === 'http' || engineCfg.engine === 'triton' ? (
                  <label>
                    <span>远程服务地址</span>
                    <input
                      value={engineCfg.url ?? ''}
                      onChange={(e) => setEngineCfg((prev) => ({ ...prev, url: e.target.value }))}
                      placeholder="http://127.0.0.1:8000/v2/models/..."
                      required
                    />
                  </label>
                ) : (
                  <label>
                    <span>基础检测权重</span>
                    <input
                      list="omni-weight-options"
                      value={engineCfg.weight ?? ''}
                      onChange={(e) => setEngineCfg((prev) => ({ ...prev, weight: e.target.value }))}
                      placeholder="weights/yolov8n.onnx"
                    />
                    <datalist id="omni-weight-options">
                      <option value="weights/yolov8n.onnx" />
                      {weights.map((w) => (
                        <option key={w.name} value={w.path || `weights/${w.name}`} />
                      ))}
                    </datalist>
                  </label>
                )}

                <label>
                  <span>运行设备</span>
                  <select
                    value={engineCfg.device ?? 'auto'}
                    onChange={(e) => setEngineCfg((prev) => ({ ...prev, device: e.target.value }))}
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
                    onChange={(e) => setEngineCfg((prev) => ({ ...prev, precision: e.target.value }))}
                  >
                    <option value="fp32">FP32</option>
                    <option value="fp16">FP16</option>
                    <option value="int8">INT8</option>
                    <option value="bf16">BF16</option>
                  </select>
                </label>
              </div>
            </div>

            {/* Plugin Cards Grid */}
            <div className="row-between" style={{ gap: 10 }}>
              <div className="search-box" style={{ flex: 1 }}>
                <Search />
                <input
                  type="search"
                  value={pluginQuery}
                  onChange={(e) => setPluginQuery(e.target.value)}
                  placeholder="搜索算法插件名称、场景或支持检测的目标类别…"
                />
              </div>
              <small style={{ color: 'var(--ink-3)' }}>点击插件卡片即可挂载/卸载，展开调整检测目标与参数</small>
            </div>

            <div className="stream-plugin-grid">
              {filteredPlugins.map((info) => {
                const meta = resolvePluginMeta(info.name, info)
                const Icon = meta.icon
                const mounted = mountMap.get(info.name)
                const isEnabled = Boolean(mounted?.enabled)
                const allLabels = Array.from(
                  new Set([...meta.supportedLabels, ...(mounted?.classes ?? [])]),
                )
                const selectedLabels = mounted?.classes ?? meta.supportedLabels
                const paramEntries = Object.entries(info.params_schema ?? {}).filter(
                  ([k]) => k !== 'threshold',
                )
                const paramsOpen = Boolean(expandedParams[info.name])

                return (
                  <div
                    key={info.name}
                    className={`stream-plugin-card ${isEnabled ? 'enabled' : ''}`}
                  >
                    <div
                      className="stream-plugin-head"
                      role="button"
                      tabIndex={0}
                      onClick={() => togglePlugin(info)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault()
                          togglePlugin(info)
                        }
                      }}
                    >
                      <span
                        className="plugin-item-icon"
                        style={{ background: meta.accentBg, color: meta.accentColor }}
                      >
                        <Icon />
                      </span>
                      <div className="stream-plugin-copy">
                        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                          <strong>{meta.title}</strong>
                          <Badge tone="neutral">{meta.category}</Badge>
                          {!meta.requiresBaseModel && <Badge tone="info">纯CV</Badge>}
                        </div>
                        <small>{meta.description}</small>
                      </div>
                      <span className={`stream-plugin-switch ${isEnabled ? 'on' : ''}`}>
                        {isEnabled ? <Check /> : <Plus />}
                      </span>
                    </div>

                    {isEnabled && mounted && (
                      <div className="stream-plugin-body">
                        {/* Detectable classes chips */}
                        <div className="stream-plugin-classes">
                          <div className="row-between">
                            <small style={{ fontWeight: 600, color: 'var(--ink-2)' }}>
                              支持检测目标（已选 {selectedLabels.length} 项）
                            </small>
                            {allLabels.length > 0 && (
                              <div className="row" style={{ gap: 6 }}>
                                <button
                                  type="button"
                                  className="link-btn"
                                  onClick={() => updateMount(info.name, { classes: [...allLabels] })}
                                >
                                  全选
                                </button>
                                <button
                                  type="button"
                                  className="link-btn"
                                  onClick={() => updateMount(info.name, { classes: [] })}
                                >
                                  不限
                                </button>
                              </div>
                            )}
                          </div>
                          <div className="label-chip-wrap">
                            {allLabels.map((lbl) => {
                              const picked = selectedLabels.includes(lbl)
                              const cn = localizeLabel(lbl)
                              const display = cn !== lbl ? `${cn} (${lbl})` : lbl
                              return (
                                <button
                                  key={lbl}
                                  type="button"
                                  className={`label-chip ${picked ? 'active' : ''}`}
                                  onClick={() => togglePluginClass(info.name, lbl, allLabels)}
                                >
                                  {picked && <Check style={{ width: 11, height: 11 }} />}
                                  <span>{display}</span>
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
                              placeholder="自定义目标类别（逗号分隔，回车添加）"
                              style={{ fontSize: 12, padding: '4px 8px' }}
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
                              {paramEntries.length > 0 ? ` 与 ${paramEntries.length} 项插件参数` : ''}
                            </span>
                          </button>
                        </div>

                        {paramsOpen && (
                          <div className="pair" style={{ marginTop: 6 }}>
                            <label>
                              <span>插件置信度阈值</span>
                              <input
                                type="number"
                                min="0"
                                max="1"
                                step="0.05"
                                value={mounted.threshold ?? 0.28}
                                onChange={(e) =>
                                  updateMount(info.name, { threshold: Number(e.target.value) })
                                }
                              />
                            </label>
                            {paramEntries.map(([pk, pspec]) => {
                              const curVal =
                                mounted.params?.[pk] !== undefined
                                  ? mounted.params[pk]
                                  : pspec.default
                              if (pspec.type === 'number') {
                                return (
                                  <label key={pk}>
                                    <span>{pspec.label || pk}</span>
                                    <input
                                      type="number"
                                      step="any"
                                      value={Number(curVal ?? 0)}
                                      onChange={(e) =>
                                        updateMount(info.name, {
                                          params: {
                                            ...(mounted.params ?? {}),
                                            [pk]: Number(e.target.value),
                                          },
                                        })
                                      }
                                    />
                                  </label>
                                )
                              }
                              return null
                            })}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </section>
        )}

        {/* Section 4: Large Model Compounding / Review Strategy */}
        {analysisMode !== 'small_only' && (
          <section className="stream-cfg-section">
            <div className="stream-cfg-sec-head">
              <div className="row" style={{ gap: 8 }}>
                <strong>
                  {analysisMode === 'hybrid'
                    ? '4. 大小模型复合复核策略'
                    : '3. 大模型视觉巡检配置'}
                </strong>
                <Badge tone="indigo">
                  {analysisMode === 'hybrid' ? 'VLM 复合研判' : '零样本直达 VLM'}
                </Badge>
              </div>
              <small>
                {analysisMode === 'hybrid'
                  ? '配置何时触发大模型、如何复合画面以及如何融合双方结论'
                  : '选择视觉大模型并编写自然语言巡检规则'}
              </small>
            </div>

            <div className="pair">
              <label>
                <span>视觉大模型 (VLM)</span>
                <select
                  value={vlmCfg.model ?? ''}
                  onChange={(e) => setVlmCfg((prev) => ({ ...prev, model: e.target.value }))}
                  required={!pipelineId}
                >
                  <option value="">选择视觉大模型</option>
                  {enabledVlmModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.engine})
                    </option>
                  ))}
                </select>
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

            {analysisMode === 'hybrid' && (
              <>
                {/* 4.1 Trigger Routing */}
                <div className="vlm-sub-block">
                  <div className="vlm-sub-title">触发路由（何时调用大模型）</div>
                  <div className="choice-grid-3">
                    {TRIGGER_STRATEGIES.map((st) => {
                      const active = (vlmCfg.trigger_strategy ?? 'gray_zone') === st.id
                      return (
                        <button
                          key={st.id}
                          type="button"
                          className={`choice-tile ${active ? 'active' : ''}`}
                          onClick={() =>
                            setVlmCfg((prev) => ({ ...prev, trigger_strategy: st.id }))
                          }
                        >
                          <strong>{st.title}</strong>
                          <small>{st.desc}</small>
                        </button>
                      )
                    })}
                  </div>

                  {(vlmCfg.trigger_strategy ?? 'gray_zone') === 'gray_zone' && (
                    <div className="gray-zone-box">
                      <div className="gray-zone-bar" aria-label="灰区置信度分段">
                        <div
                          className="gz-seg gz-drop"
                          style={{ width: `${Math.max(5, lowPct)}%` }}
                        >
                          &lt;{lowPct}% 丢弃
                        </div>
                        <div
                          className="gz-seg gz-vlm"
                          style={{ width: `${Math.max(10, highPct - lowPct)}%` }}
                        >
                          {lowPct}%~{highPct}% 送 VLM 复核
                        </div>
                        <div
                          className="gz-seg gz-direct"
                          style={{ width: `${Math.max(5, 100 - highPct)}%` }}
                        >
                          ≥{highPct}% 直出
                        </div>
                      </div>
                      <div className="pair">
                        <label>
                          <span>灰区下限（低于此值直接丢弃）</span>
                          <input
                            type="number"
                            min="0"
                            max="0.95"
                            step="0.05"
                            value={vlmCfg.low_threshold ?? 0.35}
                            onChange={(e) =>
                              setVlmCfg((prev) => ({
                                ...prev,
                                low_threshold: Number(e.target.value),
                              }))
                            }
                          />
                        </label>
                        <label>
                          <span>灰区上限（达到此值高置信直出）</span>
                          <input
                            type="number"
                            min="0.05"
                            max="1"
                            step="0.05"
                            value={vlmCfg.high_threshold ?? 0.8}
                            onChange={(e) =>
                              setVlmCfg((prev) => ({
                                ...prev,
                                high_threshold: Number(e.target.value),
                              }))
                            }
                          />
                        </label>
                      </div>
                    </div>
                  )}

                  {vlmCfg.trigger_strategy === 'by_label' && (
                    <div className="stack-sm" style={{ marginTop: 8 }}>
                      <small style={{ color: 'var(--ink-2)' }}>
                        勾选需要送大模型复核的目标类别（留空则全部类别均复核）：
                      </small>
                      <div className="label-chip-wrap">
                        {availableTriggerLabels.map((lbl) => {
                          const picked = (vlmCfg.trigger_labels ?? []).includes(lbl)
                          const cn = localizeLabel(lbl)
                          return (
                            <button
                              key={lbl}
                              type="button"
                              className={`label-chip ${picked ? 'active' : ''}`}
                              onClick={() => {
                                const cur = vlmCfg.trigger_labels ?? []
                                const next = picked
                                  ? cur.filter((x) => x !== lbl)
                                  : [...cur, lbl]
                                setVlmCfg((prev) => ({ ...prev, trigger_labels: next }))
                              }}
                            >
                              {picked && <Check style={{ width: 11, height: 11 }} />}
                              <span>{cn !== lbl ? `${cn} (${lbl})` : lbl}</span>
                            </button>
                          )
                        })}
                      </div>
                    </div>
                  )}
                </div>

                {/* 4.2 Evidence Fusion */}
                <div className="vlm-sub-block">
                  <div className="vlm-sub-title">画面复合方式（送给大模型看什么）</div>
                  <div className="choice-grid-4">
                    {EVIDENCE_MODES.map((ev) => {
                      const active = (vlmCfg.evidence_mode ?? 'full_and_crops') === ev.id
                      return (
                        <button
                          key={ev.id}
                          type="button"
                          className={`choice-tile ${active ? 'active' : ''}`}
                          onClick={() =>
                            setVlmCfg((prev) => ({ ...prev, evidence_mode: ev.id }))
                          }
                        >
                          <strong>{ev.title}</strong>
                          <small>{ev.desc}</small>
                        </button>
                      )
                    })}
                  </div>
                  {(vlmCfg.evidence_mode === 'full_and_crops' ||
                    vlmCfg.evidence_mode === 'all') && (
                    <div className="pair" style={{ marginTop: 8 }}>
                      <label>
                        <span>最大裁剪目标数 (1~4)</span>
                        <input
                          type="number"
                          min="1"
                          max="4"
                          value={vlmCfg.max_crops ?? 3}
                          onChange={(e) =>
                            setVlmCfg((prev) => ({ ...prev, max_crops: Number(e.target.value) }))
                          }
                        />
                      </label>
                      <label>
                        <span>目标扩边留白比例 (0~0.5)</span>
                        <input
                          type="number"
                          min="0"
                          max="0.5"
                          step="0.05"
                          value={vlmCfg.pad_ratio ?? 0.15}
                          onChange={(e) =>
                            setVlmCfg((prev) => ({ ...prev, pad_ratio: Number(e.target.value) }))
                          }
                        />
                      </label>
                    </div>
                  )}
                </div>

                {/* 4.3 Decision Fusion */}
                <div className="vlm-sub-block">
                  <div className="vlm-sub-title">判定融合策略（双方结果如何定案）</div>
                  <div className="choice-grid-3">
                    {DECISION_MODES.map((dm) => {
                      const active = (vlmCfg.decision_mode ?? 'vlm_veto') === dm.id
                      return (
                        <button
                          key={dm.id}
                          type="button"
                          className={`choice-tile ${active ? 'active' : ''}`}
                          onClick={() =>
                            setVlmCfg((prev) => ({ ...prev, decision_mode: dm.id }))
                          }
                        >
                          <strong>{dm.title}</strong>
                          <small>{dm.desc}</small>
                        </button>
                      )
                    })}
                  </div>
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
                            setVlmCfg((prev) => ({ ...prev, vlm_weight: Number(e.target.value) }))
                          }
                        />
                      </label>
                      <label>
                        <span>综合确认阈值</span>
                        <input
                          type="number"
                          min="0.1"
                          max="0.99"
                          step="0.05"
                          value={vlmCfg.consensus_threshold ?? 0.6}
                          onChange={(e) =>
                            setVlmCfg((prev) => ({
                              ...prev,
                              consensus_threshold: Number(e.target.value),
                            }))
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
                    ? '自然语言巡检规则'
                    : '大模型复核提示词（留空则按所挂插件自动生成）'}
                </span>
                <button
                  type="button"
                  className="btn-sm ghost"
                  onClick={fillRecommendedPrompt}
                >
                  <Sparkles size={12} />
                  填充推荐提示词
                </button>
              </div>
              <textarea
                rows={3}
                value={vlmCfg.prompt ?? ''}
                onChange={(e) => setVlmCfg((prev) => ({ ...prev, prompt: e.target.value }))}
                placeholder={
                  analysisMode === 'large_only'
                    ? '例如：检查画面是否存在消防通道堵塞、人员摔倒或违规吸烟，返回 JSON {confirmed, description}'
                    : '留空将根据当前挂载的算法插件自动合成复核 Prompt，也可在此自定义'
                }
              />
            </label>
          </section>
        )}

        {/* Advanced collapsible: dwell, schedule, optional pipeline override */}
        <details className="stream-cfg-advanced">
          <summary>高级设置（停留时长、布防时段与可选编排流程）</summary>
          <div className="stream-cfg-advanced-body">
            <div className="stream-cfg-grid3">
              <label>
                <span>最短停留触发（秒）</span>
                <input
                  type="number"
                  min="0"
                  step="0.5"
                  value={minDwell}
                  onChange={(e) => setMinDwell(Number(e.target.value))}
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
              <span>可选：挂载自定义编排流程（留空则按上方流自带策略直接运行）</span>
              <select value={pipelineId} onChange={(e) => setPipelineId(e.target.value)}>
                <option value="">不挂载（推荐：流自包含策略直接生效）</option>
                <Options items={data.pipelines} />
              </select>
            </label>
          </div>
        </details>

        <div className="form-actions">
          <button type="button" onClick={onClose}>
            取消
          </button>
          <button type="submit" className="primary" disabled={saving}>
            {saving ? '保存中…' : '保存配置'}
          </button>
        </div>
      </form>
    </Modal>
  )
}
