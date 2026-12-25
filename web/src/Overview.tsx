import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ArrowUpRight,
  BookOpen,
  Boxes,
  Cable,
  Cctv,
  CheckCircle2,
  ChevronRight,
  Cpu,
  Gauge,
  Layers,
  LoaderCircle,
  Pause,
  Play,
  Radio,
  RefreshCcw,
  ScanLine,
  Server,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  Webhook,
  Workflow,
  Zap,
} from 'lucide-react'
import {
  fetchSampleAsBase64,
  getAlertStats,
  getClusterOverview,
  getSampleManifest,
  pingNode,
  request,
  type AlertStats,
  type Algorithm,
  type ClusterOverview,
  type Log,
  type Pipeline,
  type PipelineRunResult,
  type RunRecord,
  type SampleImage,
  type Stream,
  type Worker,
} from './api'
import { resolvePluginMeta } from './EnginesAndPlugins'
import {
  Badge,
  Drawer,
  Empty,
  eventLabel,
  Form,
  isWorkerOnline,
  Json,
  readImage,
  relativeTime,
  RunResultView,
  STEP_META,
  str,
  time,
  Upload,
  useConsole,
} from './ui'

type TimeRange = '15m' | '1h' | 'cache'
type RunFilter = 'all' | 'alert' | 'filtered' | 'ok' | 'error'
type EventFilter = 'all' | 'alerts' | 'pipelines' | 'streams' | 'errors'

function cleanSummary(raw?: string, maxLen = 110): string {
  if (!raw) return ''
  let text = raw
    .replace(/\r?\n+/g, ' ')
    .replace(/#{1,6}\s*/g, '')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/__([^_]+)__/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\|/g, ' ')
    .replace(/:?-{2,}:?/g, ' ')
    .replace(/^\s*[-*•]\s+/g, '')
    .replace(/依据输入\s*null[，,、\s]*/gi, '')
    .replace(/\s{2,}/g, ' ')
    .trim()
  if (text.length > maxLen) {
    text = text.slice(0, maxLen).trimEnd() + '…'
  }
  return text
}

function formatDuration(ms?: number): string {
  if (ms === undefined || ms <= 0) return ''
  if (ms < 1000) return `${Math.round(ms)}ms`
  return `${(ms / 1000).toFixed(1)}s`
}

function getRunDurationMs(r: RunRecord): number {
  const trace = r.result?.trace
  if (!Array.isArray(trace)) return 0
  return trace.reduce((sum, t) => sum + (t.duration_ms ?? 0), 0)
}

function summarizeEventClean(e: Log, pipelines: Pipeline[]): string {
  const d = e.data
  if (typeof d.answer === 'string' && d.answer) return cleanSummary(d.answer, 96)
  if (typeof d.description === 'string' && d.description) return cleanSummary(d.description, 96)
  if (typeof d.error === 'string' && d.error) return cleanSummary(d.error, 96)
  if (typeof d.stream_name === 'string') {
    const score = typeof d.score === 'number' ? ` · 置信度 ${(d.score * 100).toFixed(0)}%` : ''
    return `${d.stream_name}${score}`
  }
  if (typeof d.pipeline_id === 'string') {
    const pname = pipelines.find((p) => p.id === d.pipeline_id)?.name ?? d.pipeline_id
    if (typeof d.score === 'number') return `${pname} · ${(d.score * 100).toFixed(1)}%`
    return pname
  }
  if (typeof d.algorithm_id === 'string' && typeof d.score === 'number') {
    return `${d.algorithm_id} · ${(d.score * 100).toFixed(1)}%`
  }
  return ''
}

function formatStreamSubtitle(
  s: Stream,
  pipelines: Pipeline[],
  algorithms: Algorithm[],
): string {
  const effMode =
    s.analysis_mode ?? (s.detect_mode === 'zero_shot' ? 'large_only' : 'hybrid')
  const modeLabel =
    effMode === 'small_only'
      ? '只小模型'
      : effMode === 'large_only'
        ? '只大模型'
        : '大小模型协同'

  const activePlugins = (s.plugins ?? [])
    .filter((p) => p.enabled !== false)
    .map((p) => resolvePluginMeta(p.plugin).title)

  let algoSegment = ''
  if (activePlugins.length > 0) {
    algoSegment =
      activePlugins.length > 2
        ? `${activePlugins.slice(0, 2).join('、')} +${activePlugins.length - 2}`
        : activePlugins.join('、')
  } else if (s.algorithm_id) {
    algoSegment = algorithms.find((a) => a.id === s.algorithm_id)?.name ?? s.algorithm_id
  }

  const pipeName = s.pipeline_id
    ? (pipelines.find((p) => p.id === s.pipeline_id)?.name ?? s.pipeline_id)
    : ''

  return [modeLabel, algoSegment, pipeName, `${s.fps} FPS`].filter(Boolean).join(' · ')
}

function countPendingEvents(latest: Log[], frozen: Log[]): number {
  if (!latest.length) return 0
  if (!frozen.length) return latest.length
  const headId = frozen[0].id
  const idx = latest.findIndex((e) => e.id === headId)
  if (idx >= 0) return idx
  const headTs = frozen[0].created
  return latest.filter((e) => e.created > headTs).length
}

function QuickRunDrawer({ pipeline, close }: { pipeline: Pipeline; close: () => void }) {
  const { refresh, notice } = useConsole()
  const [result, setResult] = useState<PipelineRunResult>()
  const [preview, setPreview] = useState<string>()
  const [samples, setSamples] = useState<SampleImage[]>([])
  const [selectedSampleId, setSelectedSampleId] = useState<string>()
  const [sampleBase64, setSampleBase64] = useState<string>()
  const [loadingSample, setLoadingSample] = useState(false)
  const sampleReqSeqRef = useRef(0)

  const needsImage = pipeline.nodes.some((n) =>
    ['algorithm', 'roi_crop', 'vlm_analyze'].includes(n.type),
  )

  useEffect(() => {
    if (!needsImage) return
    let active = true
    getSampleManifest()
      .then((m) => {
        if (active) setSamples(m.images ?? [])
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [needsImage])

  const defaultQuery =
    pipeline.id === 'quality'
      ? '产线检测到表面划痕缺陷，应如何分级处理？'
      : pipeline.id === 'qa'
        ? '发现烟火或人员入侵时如何按规范处置？'
        : pipeline.id === 'security'
          ? '监控区域发现疑似人员入侵，请复核并给出处置建议。'
          : ''

  const queryPlaceholder = needsImage
    ? '请输入检测指令或业务关注点（选填，留空则按流程默认规则执行）…'
    : '请输入您要咨询或推理的业务问题…'

  async function pickSample(sample: SampleImage) {
    const seq = ++sampleReqSeqRef.current
    if (selectedSampleId === sample.id) {
      setSelectedSampleId(undefined)
      setSampleBase64(undefined)
      setPreview(undefined)
      setLoadingSample(false)
      return
    }
    setLoadingSample(true)
    try {
      const loaded = await fetchSampleAsBase64(sample.url)
      if (seq !== sampleReqSeqRef.current) return
      setSelectedSampleId(sample.id)
      setSampleBase64(loaded.base64)
      setPreview(loaded.dataUrl)
    } catch (e) {
      if (seq !== sampleReqSeqRef.current) return
      notice(e instanceof Error ? e.message : '样本加载失败', 'error')
    } finally {
      if (seq === sampleReqSeqRef.current) {
        setLoadingSample(false)
      }
    }
  }

  return (
    <Drawer title={`快捷试跑 · ${pipeline.name}`} subtitle={pipeline.id} close={close}>
      <Form
        label="立即执行"
        cancel={close}
        submit={async (f) => {
          setResult(undefined)
          const uploaded = await readImage(f)
          const image = uploaded ?? sampleBase64
          if (needsImage && !image) {
            throw Error('该流程包含视觉分析节点，请先选择一张测试样本或上传本地图片')
          }
          const out = await request<PipelineRunResult>('pipelines/' + pipeline.id + '/run', {
            query: str(f, 'query'),
            image,
          })
          setResult(out)
          refresh()
          notice('流程执行完成', 'success')
        }}
      >
        <label>
          <span>输入指令 / 问题描述</span>
          <textarea
            name="query"
            defaultValue={defaultQuery}
            placeholder={queryPlaceholder}
          />
        </label>
        {needsImage && (
          <>
            {samples.length > 0 && (
              <div className="stack-sm">
                <div className="row-between">
                  <span className="field-label">快捷测试样本（必选其一或上传图片）</span>
                  {loadingSample && <small>加载中…</small>}
                </div>
                <div className="ov-sample-row">
                  {samples.slice(0, 4).map((s) => (
                    <button
                      type="button"
                      key={s.id}
                      className={`ov-sample-chip ${selectedSampleId === s.id ? 'active' : ''}`}
                      onClick={() => void pickSample(s)}
                    >
                      <img src={s.url} alt={s.name} />
                      <span>{s.name}</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
            <Upload
              label="或上传本地图片"
              onPreview={(url) => {
                sampleReqSeqRef.current++
                setLoadingSample(false)
                if (url) {
                  setSelectedSampleId(undefined)
                  setSampleBase64(undefined)
                }
                setPreview(url)
              }}
            />
          </>
        )}
      </Form>
      {result && <RunResultView result={result} previewUrl={preview} />}
    </Drawer>
  )
}

function RadialGauge({ pct, tone }: { pct: number; tone: 'ok' | 'warn' | 'danger' | 'accent' }) {
  const clamped = Math.max(0, Math.min(100, pct))
  const r = 17
  const c = 2 * Math.PI * r
  const offset = c * (1 - clamped / 100)
  const stroke =
    tone === 'danger'
      ? '#ef4444'
      : tone === 'warn'
        ? '#f59e0b'
        : tone === 'ok'
          ? '#10b981'
          : '#3d5afe'

  return (
    <svg className="ov-ring" viewBox="0 0 42 42" aria-hidden="true">
      <circle cx="21" cy="21" r={r} className="ov-ring-track" />
      <circle
        cx="21"
        cy="21"
        r={r}
        className="ov-ring-fill"
        style={{
          stroke,
          strokeDasharray: c,
          strokeDashoffset: offset,
        }}
      />
      <text x="21" y="21" className="ov-ring-text">
        {Math.round(clamped)}%
      </text>
    </svg>
  )
}

export default function Overview() {
  const { data, live, refresh, notice } = useConsole()
  const [runningPipeline, setRunningPipeline] = useState<Pipeline>()
  const [inspectRun, setInspectRun] = useState<RunRecord>()
  const [cluster, setCluster] = useState<ClusterOverview>()
  const [alertStats, setAlertStats] = useState<AlertStats>()
  const [alertStatsLoading, setAlertStatsLoading] = useState(true)
  const [alertStatsError, setAlertStatsError] = useState('')
  const [range, setRange] = useState<TimeRange>('1h')
  const [hoveredBucket, setHoveredBucket] = useState<number | null>(null)
  const [hoveredMix, setHoveredMix] = useState<string | null>(null)
  const [runFilter, setRunFilter] = useState<RunFilter>('all')
  const [eventFilter, setEventFilter] = useState<EventFilter>('all')
  const [eventsPaused, setEventsPaused] = useState(false)
  const [openEventIds, setOpenEventIds] = useState<string[]>([])
  const [frozenEvents, setFrozenEvents] = useState<Log[]>(data.events)
  const [streamBusy, setStreamBusy] = useState<Record<string, boolean>>({})
  const [nodePings, setNodePings] = useState<Record<string, number>>({})
  const [pingingNode, setPingingNode] = useState<Record<string, boolean>>({})
  const [probingAll, setProbingAll] = useState(false)

  const realNodes = useMemo(() => data.nodes.filter((n) => !n.virtual), [data.nodes])
  const realOnlineCount = realNodes.filter(isWorkerOnline).length
  const realRunningCount = data.streams.filter((s) => s.running).length
  const totalAlertsMetric = data.metrics.alerts ?? 0

  const fetchAlertStats = useCallback(async () => {
    setAlertStatsLoading(true)
    setAlertStatsError('')
    try {
      const stats = await getAlertStats()
      setAlertStats(stats)
    } catch (e) {
      setAlertStatsError(e instanceof Error ? e.message : '加载降误报统计失败')
    } finally {
      setAlertStatsLoading(false)
    }
  }, [])

  useEffect(() => {
    const ctrl = new AbortController()
    getClusterOverview(ctrl.signal)
      .then(setCluster)
      .catch(() => {})
    return () => ctrl.abort()
  }, [data.nodes.length, realOnlineCount, data.streams.length, realRunningCount])

  // Debounced alert stats refresh whenever alert metrics or runs change
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void fetchAlertStats()
    }, 350)
    return () => window.clearTimeout(timer)
  }, [
    fetchAlertStats,
    totalAlertsMetric,
    data.runs.length,
    data.nodes.length,
    realOnlineCount,
    data.streams.length,
    realRunningCount,
  ])

  const effectivePaused = eventsPaused || openEventIds.length > 0

  useEffect(() => {
    if (!effectivePaused) {
      setFrozenEvents(data.events)
    }
  }, [data.events, effectivePaused])

  const pendingEventCount = useMemo(
    () => (effectivePaused ? countPendingEvents(data.events, frozenEvents) : 0),
    [effectivePaused, data.events, frozenEvents],
  )

  const m = data.metrics
  const chatCalls = m.chat ?? 0
  const embedCalls = m.embedding ?? 0
  const algoCalls = m.algorithm ?? 0
  const totalCalls = chatCalls + embedCalls + algoCalls
  const totalRequests = m.requests ?? totalCalls
  const totalAlerts = m.alerts ?? 0
  const delivered = m.delivered ?? 0
  const failed = m.failed ?? 0
  const deliveryTotal = delivered + failed
  const deliveryRate = deliveryTotal ? `${Math.round((delivered / deliveryTotal) * 100)}%` : ''

  const displayNodes: Worker[] = useMemo(() => {
    const src = cluster?.nodes?.length ? cluster.nodes : data.nodes
    return src.filter((n) => !n.virtual)
  }, [cluster, data.nodes])

  // Sort nodes: offline first -> high load -> online
  const sortedDisplayNodes = useMemo(() => {
    return [...displayNodes].sort((a, b) => {
      const aUp = a.online ?? isWorkerOnline(a)
      const bUp = b.online ?? isWorkerOnline(b)
      if (aUp !== bUp) return aUp ? 1 : -1
      return (b.load ?? 0) - (a.load ?? 0)
    })
  }, [displayNodes])

  const onlineNodes = cluster?.online_nodes ?? realOnlineCount
  const totalNodes = cluster?.total_nodes ?? displayNodes.length
  const totalCapacity =
    cluster?.total_capacity ?? displayNodes.reduce((s, n) => s + (n.max_streams ?? 0), 0)
  const totalStreams = cluster?.streams.total_streams ?? data.streams.length
  const runningStreams = cluster?.streams.running_streams ?? realRunningCount
  const aggregateFps = cluster?.streams.aggregate_fps ?? 0

  const avgLoadPct = useMemo(() => {
    const active = displayNodes.filter((n) => n.online ?? isWorkerOnline(n))
    if (!active.length) return 0
    const avg = active.reduce((s, n) => s + (n.load ?? 0), 0) / active.length
    return Math.min(100, Math.max(0, avg * 100))
  }, [displayNodes])

  const accelSummary = useMemo(() => {
    const map = cluster?.accelerators ?? {}
    const entries = Object.entries(map)
    if (!entries.length) {
      const kinds = new Set(displayNodes.flatMap((n) => n.devices.map((d) => d.kind.toUpperCase())))
      return kinds.size ? Array.from(kinds).join(' · ') : 'CPU'
    }
    return entries.map(([k, v]) => `${k.toUpperCase()} ×${v}`).join(' · ')
  }, [cluster, displayNodes])

  const orderedPipelines = useMemo(() => {
    const rank = (id: string) => (id === 'security' ? 0 : id === 'quality' ? 1 : id === 'qa' ? 2 : 3)
    return [...data.pipelines].sort((a, b) => rank(a.id) - rank(b.id))
  }, [data.pipelines])

  const pipelineStats = useMemo(() => {
    const map = new Map<
      string,
      { runs: number; alerts: number; avgMs: number; totalMs: number; msCount: number }
    >()
    for (const r of data.runs) {
      const pid = r.result?.pipeline_id ?? r.pipeline_id
      if (!pid) continue
      const cur = map.get(pid) ?? { runs: 0, alerts: 0, avgMs: 0, totalMs: 0, msCount: 0 }
      cur.runs += 1
      if (r.result?.confirmed) cur.alerts += 1
      const ms = getRunDurationMs(r)
      if (ms > 0) {
        cur.totalMs += ms
        cur.msCount += 1
        cur.avgMs = cur.totalMs / cur.msCount
      }
      map.set(pid, cur)
    }
    return map
  }, [data.runs])

  const telemetry = useMemo(() => {
    const nowSec = Math.floor(Date.now() / 1000)
    let count = 12
    let stepSec = 300
    let endSec = nowSec

    if (range === '15m') {
      count = 15
      stepSec = 60
    } else if (range === '1h') {
      count = 12
      stepSec = 300
    } else {
      // 'cache': honestly span the cached events range (minimum 1h span)
      count = 12
      if (data.events.length >= 2) {
        const minTs = Math.min(...data.events.map((e) => e.created))
        const maxTs = Math.max(nowSec, ...data.events.map((e) => e.created))
        const span = Math.max(3600, maxTs - minTs)
        endSec = maxTs
        stepSec = Math.max(60, Math.ceil(span / count))
      } else {
        stepSec = 300
      }
    }

    const fmtTime = (sec: number) => {
      const d = new Date(sec * 1000)
      return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
    }

    const buckets = Array.from({ length: count }, (_, i) => {
      const end = endSec - (count - 1 - i) * stepSec
      const start = end - stepSec
      return {
        start,
        end,
        label: fmtTime(end),
        startLabel: fmtTime(start),
        total: 0,
        alerts: 0,
        pipelines: 0,
        streams: 0,
      }
    })

    for (const ev of data.events) {
      const idx = buckets.findIndex((b) => ev.created > b.start && ev.created <= b.end)
      if (idx < 0) continue
      buckets[idx].total += 1
      if (ev.event === 'alert.confirmed' || ev.event === 'device.alarm') buckets[idx].alerts += 1
      if (ev.event.startsWith('pipeline.')) buckets[idx].pipelines += 1
      if (ev.event === 'stream.triggered' || ev.event === 'algorithm.detected')
        buckets[idx].streams += 1
    }

    const max = Math.max(1, ...buckets.map((b) => b.total))
    const total = buckets.reduce((s, b) => s + b.total, 0)
    const alertSum = buckets.reduce((s, b) => s + b.alerts, 0)
    const peak = Math.max(...buckets.map((b) => b.total))
    return { buckets, max, total, alertSum, peak }
  }, [data.events, range])

  const chartGeometry = useMemo(() => {
    const width = 740
    const height = 128
    const padL = 12
    const padR = 12
    const padT = 14
    const padB = 6
    const innerW = width - padL - padR
    const innerH = height - padT - padB
    const n = telemetry.buckets.length
    const stepX = innerW / n
    const barW = Math.max(12, Math.min(28, stepX * 0.42))

    const pts = telemetry.buckets.map((b, i) => {
      const cx = padL + stepX * i + stepX / 2
      const ratio = telemetry.total > 0 ? b.total / telemetry.max : 0
      const y = padT + innerH - ratio * innerH
      const barH = b.total > 0 ? Math.max(6, ratio * innerH) : 2
      return { ...b, i, cx, y, barH, barX: cx - barW / 2, barY: padT + innerH - barH }
    })

    let linePath = ''
    let areaPath = ''
    if (pts.length > 0) {
      linePath = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.cx.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')
      const base = padT + innerH
      areaPath = `${linePath} L ${pts[pts.length - 1].cx.toFixed(1)} ${base} L ${pts[0].cx.toFixed(1)} ${base} Z`
    }

    return { width, height, padT, padB, innerH, barW, pts, linePath, areaPath, baseY: padT + innerH }
  }, [telemetry])

  const activeBucket = hoveredBucket !== null ? chartGeometry.pts[hoveredBucket] : null

  const callMix = useMemo(
    () => [
      { key: 'algo', label: '视觉算法', val: algoCalls, color: '#06b6d4', soft: 'rgba(6, 182, 212, 0.14)' },
      { key: 'chat', label: '语言 / 多模态', val: chatCalls, color: '#3d5afe', soft: 'rgba(61, 90, 254, 0.14)' },
      { key: 'embed', label: '向量嵌入', val: embedCalls, color: '#7c3aed', soft: 'rgba(124, 58, 237, 0.14)' },
    ],
    [algoCalls, chatCalls, embedCalls],
  )

  const filteredRuns = useMemo(() => {
    return data.runs
      .filter((r) => {
        if (runFilter === 'all') return true
        if (runFilter === 'error') return Boolean(r.error)
        if (runFilter === 'filtered') return !r.error && Boolean(r.result?.filtered)
        if (runFilter === 'alert') return !r.error && !r.result?.filtered && Boolean(r.result?.confirmed)
        if (runFilter === 'ok') return !r.error && !r.result?.filtered && !r.result?.confirmed
        return true
      })
      .slice(0, 5)
  }, [data.runs, runFilter])

  const visibleEvents = useMemo(() => {
    const source = effectivePaused ? frozenEvents : data.events
    return source
      .filter((e) => {
        if (eventFilter === 'alerts')
          return e.event === 'alert.confirmed' || e.event === 'alert.filtered' || e.event === 'device.alarm'
        if (eventFilter === 'pipelines') return e.event.startsWith('pipeline.')
        if (eventFilter === 'streams')
          return e.event === 'stream.triggered' || e.event === 'algorithm.detected'
        if (eventFilter === 'errors') return e.event.includes('failed') || e.event === 'device.offline'
        return true
      })
      .slice(0, 8)
  }, [data.events, frozenEvents, effectivePaused, eventFilter])

  const handleToggleStream = useCallback(
    async (stream: Stream) => {
      setStreamBusy((prev) => ({ ...prev, [stream.id]: true }))
      try {
        await request('streams/' + stream.id + (stream.running ? '/stop' : '/start'), {})
        notice(stream.running ? `已停止 ${stream.name}` : `已启动 ${stream.name}`, 'success')
        refresh()
      } catch (e) {
        notice(e instanceof Error ? e.message : '操作失败', 'error')
      } finally {
        setStreamBusy((prev) => ({ ...prev, [stream.id]: false }))
      }
    },
    [notice, refresh],
  )

  const handlePingNode = useCallback(
    async (id: string) => {
      setPingingNode((prev) => ({ ...prev, [id]: true }))
      try {
        const res = await pingNode(id)
        setNodePings((prev) => ({ ...prev, [id]: res.latency_ms }))
        notice(`节点 ${id} 响应正常 (${res.latency_ms} ms)`, 'success')
      } catch (e) {
        notice(e instanceof Error ? e.message : `节点 ${id} 探活失败`, 'error')
      } finally {
        setPingingNode((prev) => ({ ...prev, [id]: false }))
      }
    },
    [notice],
  )

  const handleProbeAll = useCallback(async () => {
    const targets = displayNodes.filter((n) => n.online ?? isWorkerOnline(n))
    if (!targets.length) {
      notice('当前暂无在线计算节点', 'error')
      return
    }
    setProbingAll(true)
    try {
      const results = await Promise.allSettled(targets.map((n) => pingNode(n.id)))
      const next: Record<string, number> = {}
      let ok = 0
      results.forEach((res) => {
        if (res.status === 'fulfilled') {
          next[res.value.node_id] = res.value.latency_ms
          ok += 1
        }
      })
      setNodePings((prev) => ({ ...prev, ...next }))
      notice(`巡检完成：${ok}/${targets.length} 节点在线响应`, ok === targets.length ? 'success' : 'info')
    } finally {
      setProbingAll(false)
    }
  }, [displayNodes, notice])

  const sceneTheme = (id: string) => {
    if (id === 'security') return { icon: ShieldCheck, color: '#3d5afe', bg: 'rgba(61, 90, 254, 0.1)' }
    if (id === 'quality') return { icon: ScanLine, color: '#0891b2', bg: 'rgba(8, 145, 178, 0.1)' }
    if (id === 'qa') return { icon: BookOpen, color: '#7c3aed', bg: 'rgba(124, 58, 237, 0.1)' }
    return { icon: Workflow, color: '#059669', bg: 'rgba(5, 150, 105, 0.1)' }
  }

  const streamUtilPct = totalStreams > 0 ? Math.round((runningStreams / totalStreams) * 100) : 0
  const loadTone = avgLoadPct >= 80 ? 'danger' : avgLoadPct >= 55 ? 'warn' : 'ok'
  const liveConnected = live === 'connected'
  const heroTargetPipeline = orderedPipelines[0]
  const screenedCount = alertStats?.screened ?? 0

  return (
    <div className="ov-root">
      {/* Luminous Bailian Workspace Hero */}
      <section className="ov-hero" aria-label="系统运行指挥台">
        <div className="ov-hero-top">
          <div className="ov-hero-copy">
            <div className="ov-hero-status-row">
              <span className={`ov-live-pill ${liveConnected && onlineNodes > 0 ? 'is-live' : 'is-warn'}`}>
                <span className={`dot ${liveConnected && onlineNodes > 0 ? 'pulse' : 'warn'}`} />
                {onlineNodes === 0
                  ? '暂无在线计算节点'
                  : liveConnected
                    ? '实时推理链路在线'
                    : '事件流重连中'}
              </span>
              <span className="ov-hero-meta-chip">
                {data.models.length} 模型 · {data.algorithms.length} 算法 · {data['knowledge-bases'].length} 知识库
              </span>
            </div>
            <h1 className="ov-hero-title">OmniInfer 推理工作台</h1>
          </div>

          <div className="ov-hero-actions">
            {heroTargetPipeline ? (
              <button
                type="button"
                className="ov-btn-hero-primary"
                title={`快捷试跑「${heroTargetPipeline.name}」`}
                onClick={() => setRunningPipeline(heroTargetPipeline)}
              >
                <Play />
                <span
                  style={{
                    maxWidth: 180,
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                  }}
                >
                  快捷试跑 · {heroTargetPipeline.name}
                </span>
              </button>
            ) : (
              <a className="ov-btn-hero-primary" href="#pipelines">
                <Workflow />
                新建流程
              </a>
            )}
            <a className="ov-btn-hero-glass" href="#playground">
              <Sparkles />
              推理实验室
            </a>
            <a className="ov-btn-hero-glass" href="#pipelines">
              <Workflow />
              编排画布
            </a>
            <button
              type="button"
              className="ov-btn-hero-glass"
              disabled={probingAll}
              onClick={() => void handleProbeAll()}
            >
              {probingAll ? <LoaderCircle className="animate-spin" /> : <Zap />}
              节点巡检
            </button>
          </div>
        </div>

        {/* Integrated Precision KPI Strip */}
        <div className="ov-kpi-strip" aria-label="核心遥测指标">
          <a className="ov-kpi" href="#streams">
            <div className="ov-kpi-head">
              <span className="ov-kpi-label">
                <Layers />
                并发视频流
              </span>
              <span className={`ov-kpi-tag ${runningStreams > 0 ? 'tag-ok' : 'tag-idle'}`}>
                {runningStreams > 0 ? `${aggregateFps} FPS` : '待机'}
              </span>
            </div>
            <div className="ov-kpi-body">
              <div className="ov-kpi-num">
                {runningStreams.toLocaleString()}
                <span className="ov-kpi-unit">/ {totalStreams.toLocaleString()} 路</span>
              </div>
              <div className="ov-kpi-track" aria-hidden="true">
                <div
                  className="ov-kpi-fill"
                  style={{ width: `${Math.max(runningStreams > 0 ? 8 : 0, streamUtilPct)}%`, background: '#22d3ee' }}
                />
              </div>
              <div className="ov-kpi-foot">
                <span>点击进入视频监控</span>
                <ArrowUpRight />
              </div>
            </div>
          </a>

          <a className="ov-kpi" href="#nodes">
            <div className="ov-kpi-head">
              <span className="ov-kpi-label">
                <Server />
                算力集群负载
              </span>
              <span className="ov-kpi-tag tag-ok">{onlineNodes}/{Math.max(1, totalNodes)} 在线</span>
            </div>
            <div className="ov-kpi-body ov-kpi-body-ring">
              <div>
                <div className="ov-kpi-num">
                  {totalCapacity.toLocaleString()}
                  <span className="ov-kpi-unit">路容量</span>
                </div>
                <div className="ov-kpi-foot" style={{ marginTop: 8 }}>
                  <span>{accelSummary}</span>
                </div>
              </div>
              <RadialGauge pct={avgLoadPct} tone={loadTone} />
            </div>
          </a>

          <a className="ov-kpi" href="#models">
            <div className="ov-kpi-head">
              <span className="ov-kpi-label">
                <Activity />
                推理调用总量
              </span>
              <span className="ov-kpi-tag tag-blue">{totalRequests.toLocaleString()} 请求</span>
            </div>
            <div className="ov-kpi-body">
              <div className="ov-kpi-num">{totalCalls.toLocaleString()}</div>
              <div className="ov-kpi-mix" aria-hidden="true">
                {totalCalls > 0 ? (
                  callMix.map((seg) =>
                    seg.val > 0 ? (
                      <span
                        key={seg.key}
                        style={{
                          width: `${(seg.val / totalCalls) * 100}%`,
                          background: seg.color,
                        }}
                      />
                    ) : null,
                  )
                ) : (
                  <span style={{ width: '100%', background: 'rgba(148,163,184,0.22)' }} />
                )}
              </div>
              <div className="ov-kpi-foot">
                <span>视觉 {algoCalls} · 对话 {chatCalls} · 嵌入 {embedCalls}</span>
              </div>
            </div>
          </a>

          <a className="ov-kpi" href={deliveryTotal > 0 ? '#platform' : '#alerts'}>
            <div className="ov-kpi-head">
              <span className="ov-kpi-label">
                <ShieldAlert />
                {deliveryTotal > 0 ? '回调送达率' : '告警处置态势'}
              </span>
              <span
                className={`ov-kpi-tag ${deliveryTotal > 0 ? 'tag-ok' : totalAlerts > 0 ? 'tag-warn' : 'tag-idle'}`}
              >
                {deliveryTotal > 0
                  ? `${delivered} 送达`
                  : (alertStats?.pending ?? 0) > 0
                    ? `${alertStats?.pending} 待复核`
                    : data.webhooks.length > 0
                      ? `${data.webhooks.length} 回调`
                      : '告警复核'}
              </span>
            </div>
            <div className="ov-kpi-body">
              <div className="ov-kpi-num">
                {deliveryTotal > 0 ? deliveryRate : totalAlerts.toLocaleString()}
                {deliveryTotal === 0 && <span className="ov-kpi-unit">次告警</span>}
              </div>
              <div className="ov-kpi-track" aria-hidden="true">
                <div
                  className="ov-kpi-fill"
                  style={{
                    width: `${
                      deliveryTotal > 0
                        ? Math.round((delivered / deliveryTotal) * 100)
                        : data.runs.length > 0
                          ? Math.min(100, Math.max(10, Math.round((totalAlerts / data.runs.length) * 100)))
                          : 0
                    }%`,
                    background: deliveryTotal > 0 ? '#34d399' : '#f59e0b',
                  }}
                />
              </div>
              <div className="ov-kpi-foot">
                <span>
                  {deliveryTotal > 0
                    ? `累计告警 ${totalAlerts.toLocaleString()} · 失败 ${failed}`
                    : data.webhooks.length > 0
                      ? `已配 ${data.webhooks.length} 路回调 · 点击进入告警复核`
                      : '点击进入告警复核中心'}
                </span>
                <ArrowUpRight />
              </div>
            </div>
          </a>
        </div>
      </section>

      {/* Main Balanced Two-Column Bento */}
      <div className="ov-bento">
        {/* LEFT COLUMN */}
        <div className="ov-col">
          {/* Large-Small Model Collaborative False-Positive Reduction Funnel */}
          <section className="ov-card">
            <div className="ov-card-head">
              <div className="ov-card-title-wrap">
                <h2>大小模型协同降误报漏斗</h2>
                {screenedCount === 0 ? (
                  <Badge tone="neutral">暂无复核数据</Badge>
                ) : (
                  <Badge tone="success">
                    降误报率 {alertStats?.false_positive_reduction_rate ?? 0}%
                  </Badge>
                )}
                {(alertStats?.pending ?? 0) > 0 && (
                  <Badge tone="warning">{alertStats?.pending} 待复核</Badge>
                )}
              </div>
              <div className="row" style={{ gap: 6 }}>
                <a className="ghost btn-sm" href="#alerts" style={{ textDecoration: 'none' }}>
                  告警复核中心 <ChevronRight size={13} />
                </a>
                <a className="ghost btn-sm" href="#flywheel" style={{ textDecoration: 'none' }}>
                  数据飞轮 ({alertStats?.feedback_samples ?? 0})
                </a>
              </div>
            </div>

            {alertStatsError ? (
              <div className="inline-alert" role="alert">
                <AlertCircle />
                <span className="grow">降误报漏斗统计加载失败：{alertStatsError}</span>
                <button
                  type="button"
                  className="btn-sm"
                  disabled={alertStatsLoading}
                  onClick={() => void fetchAlertStats()}
                >
                  <RefreshCcw className={alertStatsLoading ? 'animate-spin' : ''} />
                  重试
                </button>
              </div>
            ) : alertStatsLoading && !alertStats ? (
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
                  gap: 10,
                  padding: '4px 0 6px',
                }}
              >
                {[1, 2, 3, 4].map((i) => (
                  <div key={i} className="skeleton-box" style={{ height: 88 }} />
                ))}
              </div>
            ) : (
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(4, minmax(0, 1fr))',
                  gap: 10,
                  padding: '4px 0 6px',
                }}
              >
                {[
                  {
                    label: '1. 小模型初筛',
                    val: alertStats?.screened ?? 0,
                    sub: `高置信直出 ${alertStats?.direct_confirmed ?? 0}`,
                    color: '#06b6d4',
                  },
                  {
                    label: '2. VLM 灰区复核',
                    val: alertStats?.vlm_reviewed ?? 0,
                    sub: `均耗 ${alertStats?.avg_vlm_latency_ms ?? 0}ms`,
                    color: '#3d5afe',
                  },
                  {
                    label: '3. 拦截误报',
                    val: alertStats?.vlm_filtered ?? 0,
                    sub:
                      screenedCount === 0
                        ? '尚无样本'
                        : `压降 ${alertStats?.false_positive_reduction_rate ?? 0}%`,
                    color: '#10b981',
                  },
                  {
                    label: '4. 确认真警',
                    val: alertStats?.confirmed ?? 0,
                    sub: `Token ${(alertStats?.vlm_tokens_total ?? 0).toLocaleString()}`,
                    color: '#ef4444',
                  },
                ].map((step) => {
                  const maxVal = Math.max(1, alertStats?.screened ?? 1)
                  const pct = Math.min(100, Math.round((step.val / maxVal) * 100))
                  return (
                    <div
                      key={step.label}
                      style={{
                        padding: '10px 12px',
                        borderRadius: 10,
                        border: '1px solid var(--line, var(--sep))',
                        background: 'var(--bg-subtle, rgba(148,163,184,0.05))',
                      }}
                    >
                      <div className="muted" style={{ fontSize: 11.5 }}>{step.label}</div>
                      <div style={{ fontSize: 22, fontWeight: 700, marginTop: 4, color: step.color }}>
                        {step.val.toLocaleString()}
                      </div>
                      <div
                        style={{
                          height: 4,
                          borderRadius: 99,
                          background: 'rgba(148,163,184,0.18)',
                          marginTop: 6,
                          overflow: 'hidden',
                        }}
                      >
                        <div style={{ width: `${pct}%`, height: '100%', background: step.color }} />
                      </div>
                      <div className="muted" style={{ fontSize: 11, marginTop: 5 }}>{step.sub}</div>
                    </div>
                  )
                })}
              </div>
            )}
          </section>

          {/* Interactive Telemetry Chart + Call Mix */}
          <section className="ov-card">
            <div className="ov-card-head">
              <div className="ov-card-title-wrap">
                <h2>推理态势与调用分布</h2>
                <Badge tone="info">{telemetry.total.toLocaleString()} 次事件</Badge>
                {telemetry.alertSum > 0 && <Badge tone="danger">{telemetry.alertSum} 告警</Badge>}
              </div>
              <div className="tabs" role="tablist" aria-label="统计时间范围">
                {(
                  [
                    ['15m', '15 分钟'],
                    ['1h', '1 小时'],
                    ['cache', '全部缓存'],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={range === key}
                    onClick={() => {
                      setRange(key)
                      setHoveredBucket(null)
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="ov-chart-hud">
              {activeBucket ? (
                <div className="ov-chart-readout">
                  <span className="mono">{activeBucket.startLabel} – {activeBucket.label}</span>
                  <strong>{activeBucket.total} 事件</strong>
                  <span className="ov-dot-sep" />
                  <span className="ov-readout-sub">流程 {activeBucket.pipelines}</span>
                  <span className="ov-readout-sub">视频 {activeBucket.streams}</span>
                  {activeBucket.alerts > 0 && (
                    <span className="ov-readout-alert">告警 {activeBucket.alerts}</span>
                  )}
                </div>
              ) : (
                <div className="ov-chart-readout">
                  <span className="ov-readout-sub">
                    基于最近 <strong>{data.events.length}</strong> 条缓存事件统计 · 峰值{' '}
                    <strong>{telemetry.peak}</strong> / 桶 · 悬停柱体查看详情
                  </span>
                </div>
              )}
              {telemetry.total === 0 && range !== 'cache' && data.events.length > 0 && (
                <button type="button" className="btn-sm ghost" onClick={() => setRange('cache')}>
                  查看全部缓存事件
                </button>
              )}
            </div>

            <div className="ov-chart-wrap" onMouseLeave={() => setHoveredBucket(null)}>
              <svg
                className="ov-chart-svg"
                viewBox={`0 0 ${chartGeometry.width} ${chartGeometry.height}`}
                preserveAspectRatio="none"
                role="img"
                aria-label="事件活跃趋势图"
              >
                <defs>
                  <linearGradient id="ovAreaGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.28" />
                    <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.01" />
                  </linearGradient>
                  <linearGradient id="ovBarGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#06b6d4" stopOpacity="0.88" />
                    <stop offset="100%" stopColor="var(--accent)" stopOpacity="0.32" />
                  </linearGradient>
                </defs>

                {[0, 0.5, 1].map((t) => {
                  const y = chartGeometry.padT + chartGeometry.innerH * t
                  return (
                    <line
                      key={t}
                      x1="0"
                      x2={chartGeometry.width}
                      y1={y}
                      y2={y}
                      className="ov-grid-line"
                    />
                  )
                })}

                {telemetry.total > 0 && (
                  <>
                    <path d={chartGeometry.areaPath} fill="url(#ovAreaGrad)" />
                    <path d={chartGeometry.linePath} className="ov-chart-line" />
                  </>
                )}

                {chartGeometry.pts.map((p) => {
                  const isActive = hoveredBucket === p.i
                  return (
                    <g
                      key={p.i}
                      className="ov-chart-col"
                      onMouseEnter={() => setHoveredBucket(p.i)}
                    >
                      <rect
                        x={p.cx - chartGeometry.width / chartGeometry.pts.length / 2}
                        y={0}
                        width={chartGeometry.width / chartGeometry.pts.length}
                        height={chartGeometry.height}
                        fill="transparent"
                      />
                      {isActive && (
                        <line
                          x1={p.cx}
                          x2={p.cx}
                          y1={chartGeometry.padT}
                          y2={chartGeometry.baseY}
                          className="ov-crosshair"
                        />
                      )}
                      <rect
                        x={p.barX}
                        y={p.barY}
                        width={chartGeometry.barW}
                        height={p.barH}
                        rx={3}
                        fill={p.total > 0 ? 'url(#ovBarGrad)' : 'var(--fill-1)'}
                        opacity={hoveredBucket === null || isActive ? 1 : 0.45}
                      />
                      {p.total > 0 && (
                        <circle
                          cx={p.cx}
                          cy={p.y}
                          r={isActive ? 4.5 : 2.8}
                          className={p.alerts > 0 ? 'ov-pt-alert' : 'ov-pt'}
                        />
                      )}
                    </g>
                  )
                })}
              </svg>
              <div className="ov-chart-axis" aria-hidden="true">
                {chartGeometry.pts.map((p) => {
                  const showLabel =
                    chartGeometry.pts.length <= 12
                      ? p.i % 3 === 2 || p.i === 0
                      : p.i % 4 === 3 || p.i === 0
                  return (
                    <span key={p.i} className={hoveredBucket === p.i ? 'is-active' : ''}>
                      {showLabel || hoveredBucket === p.i ? p.label : ''}
                    </span>
                  )
                })}
              </div>
            </div>

            {/* Call Mix Breakdown */}
            <div className="ov-mix-section">
              <div className="ov-mix-bar" aria-label="调用占比分布">
                {totalCalls > 0 ? (
                  callMix.map((item) => {
                    if (item.val <= 0) return null
                    const pct = (item.val / totalCalls) * 100
                    const dimmed = hoveredMix !== null && hoveredMix !== item.key
                    return (
                      <div
                        key={item.key}
                        className="ov-mix-seg"
                        style={{
                          width: `${pct}%`,
                          background: item.color,
                          opacity: dimmed ? 0.28 : 1,
                        }}
                        onMouseEnter={() => setHoveredMix(item.key)}
                        onMouseLeave={() => setHoveredMix(null)}
                        title={`${item.label}：${item.val.toLocaleString()} (${Math.round(pct)}%)`}
                      />
                    )
                  })
                ) : (
                  <div className="ov-mix-empty" />
                )}
              </div>

              <div className="ov-mix-cards">
                {callMix.map((item) => {
                  const pct = totalCalls ? Math.round((item.val / totalCalls) * 100) : 0
                  const active = hoveredMix === item.key
                  return (
                    <div
                      key={item.key}
                      className={`ov-mix-item ${active ? 'is-active' : ''}`}
                      onMouseEnter={() => setHoveredMix(item.key)}
                      onMouseLeave={() => setHoveredMix(null)}
                    >
                      <div className="ov-mix-item-head">
                        <span className="ov-mix-dot" style={{ background: item.color }} />
                        <span>{item.label}</span>
                      </div>
                      <div className="ov-mix-item-val">
                        <strong>{item.val.toLocaleString()}</strong>
                        <small>{pct}%</small>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          </section>

          {/* Pipeline Orchestration Matrix */}
          <section className="ov-card">
            <div className="ov-card-head">
              <div className="ov-card-title-wrap">
                <h2>推理流程矩阵</h2>
                <Badge tone="neutral">{orderedPipelines.length} 条流程</Badge>
              </div>
              <a href="#pipelines" className="ov-head-link">
                管理全部
                <ChevronRight />
              </a>
            </div>

            {orderedPipelines.length ? (
              <div className="ov-pipe-list">
                {orderedPipelines.slice(0, 5).map((p) => {
                  const theme = sceneTheme(p.id)
                  const Icon = theme.icon
                  const stats = pipelineStats.get(p.id)
                  return (
                    <div className="ov-pipe-card" key={p.id}>
                      <div className="ov-pipe-top">
                        <div className="ov-pipe-id">
                          <span
                            className="ov-pipe-glyph"
                            style={{ background: theme.bg, color: theme.color }}
                          >
                            <Icon />
                          </span>
                          <div style={{ minWidth: 0 }}>
                            <div className="row" style={{ gap: 7 }}>
                              <strong className="ov-pipe-name">{p.name}</strong>
                              <span className="mono-pill">{p.id}</span>
                              {stats && stats.runs > 0 && (
                                <span className="ov-pipe-stat">
                                  {stats.runs} 次执行
                                  {stats.avgMs > 0 ? ` · ${formatDuration(stats.avgMs)}` : ''}
                                </span>
                              )}
                              {stats && stats.alerts > 0 && (
                                <Badge tone="danger">{stats.alerts} 告警</Badge>
                              )}
                            </div>
                          </div>
                        </div>
                        <div className="row" style={{ flexWrap: 'nowrap', gap: 6 }}>
                          <button
                            type="button"
                            className="btn-sm primary"
                            onClick={() => setRunningPipeline(p)}
                          >
                            <Play style={{ width: 12, height: 12 }} />
                            试跑
                          </button>
                          <a className="button btn-sm" href={'#pipelines/' + p.id}>
                            编排
                          </a>
                        </div>
                      </div>

                      <div className="ov-dag-strip" aria-label="流程节点链">
                        {p.nodes.slice(0, 6).map((n, idx) => {
                          const meta = STEP_META[n.type]
                          const Glyph = meta.icon
                          const detail = n.algorithm_id ?? n.model ?? n.kb_id ?? n.webhook_id ?? ''
                          return (
                            <span key={n.id} className="ov-dag-node-wrap">
                              {idx > 0 && <ChevronRight className="ov-dag-arrow" />}
                              <span
                                className="ov-dag-chip"
                                title={detail ? `${meta.label} · ${detail}` : meta.label}
                                style={{
                                  ['--chip-accent' as string]: meta.accent,
                                  ['--chip-tint' as string]: meta.tint,
                                }}
                              >
                                <Glyph />
                                {meta.label}
                              </span>
                            </span>
                          )
                        })}
                        {p.nodes.length > 6 && (
                          <span className="mono-pill">+{p.nodes.length - 6}</span>
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
            ) : (
              <Empty
                title="暂无推理流程"
                action={
                  <a className="button primary btn-sm" href="#pipelines">
                    前往编排
                  </a>
                }
              />
            )}
          </section>

          {/* Compact Platform Asset Strip */}
          <section className="ov-assets-grid" aria-label="平台资产概览">
            <a className="ov-asset-tile" href="#models">
              <span className="ov-asset-icon" style={{ color: '#3b82f6', background: 'rgba(59,130,246,0.12)' }}>
                <Boxes />
              </span>
              <div className="ov-asset-copy">
                <small>模型与引擎</small>
                <strong>{data.models.length}</strong>
              </div>
              <ArrowUpRight className="ov-asset-arrow" />
            </a>

            <a className="ov-asset-tile" href="#algorithms">
              <span className="ov-asset-icon" style={{ color: '#06b6d4', background: 'rgba(6,182,212,0.12)' }}>
                <Cpu />
              </span>
              <div className="ov-asset-copy">
                <small>算法与插件</small>
                <strong>{data.algorithms.length}</strong>
              </div>
              <ArrowUpRight className="ov-asset-arrow" />
            </a>

            <a className="ov-asset-tile" href="#knowledge">
              <span className="ov-asset-icon" style={{ color: '#8b5cf6', background: 'rgba(139,92,246,0.12)' }}>
                <BookOpen />
              </span>
              <div className="ov-asset-copy">
                <small>RAG 知识库</small>
                <strong>{data['knowledge-bases'].length}</strong>
              </div>
              <ArrowUpRight className="ov-asset-arrow" />
            </a>

            <a className="ov-asset-tile" href="#platform">
              <span className="ov-asset-icon" style={{ color: '#10b981', background: 'rgba(16,185,129,0.12)' }}>
                <Cable />
              </span>
              <div className="ov-asset-copy">
                <small>应用 / 回调</small>
                <strong>
                  {data.apps.length} / {data.webhooks.length}
                </strong>
              </div>
              <ArrowUpRight className="ov-asset-arrow" />
            </a>
          </section>
        </div>

        {/* RIGHT COLUMN */}
        <div className="ov-col">
          {/* Compute Nodes Health & Topology */}
          <section className="ov-card">
            <div className="ov-card-head">
              <div className="ov-card-title-wrap">
                <h2>异构算力节点</h2>
                <Badge tone={onlineNodes > 0 ? 'success' : 'warning'}>
                  {onlineNodes} 在线
                </Badge>
              </div>
              <a href="#nodes" className="ov-head-link">
                集群详情
                <ChevronRight />
              </a>
            </div>

            {sortedDisplayNodes.length ? (
              <div className="ov-node-list">
                {sortedDisplayNodes.slice(0, 3).map((node) => {
                  const online = node.online ?? isWorkerOnline(node)
                  const loadPct = Math.min(100, Math.round((node.load ?? 0) * 100))
                  const devices = node.devices ?? []
                  const primaryDev = devices[0]
                  const sumTotalMb = devices.reduce((s, d) => s + (d.total_mb ?? 0), 0)
                  const sumFreeMb = devices.reduce((s, d) => s + (d.free_mb ?? 0), 0)
                  const sumUsedMb = sumTotalMb > 0 ? Math.max(0, sumTotalMb - sumFreeMb) : 0
                  const memPct =
                    sumTotalMb > 0 ? Math.min(100, Math.round((sumUsedMb / sumTotalMb) * 100)) : 0
                  const isAllCpu =
                    devices.length > 0 && devices.every((d) => d.kind.toLowerCase() === 'cpu')
                  const vramDetailTitle = devices
                    .map(
                      (d) =>
                        `${d.name} (${d.kind.toUpperCase()}): 可用 ${(d.free_mb / 1024).toFixed(1)} GB${d.total_mb ? ` / ${(d.total_mb / 1024).toFixed(1)} GB` : ''}`,
                    )
                    .join('\n')
                  const rtt = nodePings[node.id]
                  const busy = pingingNode[node.id]
                  return (
                    <div className={`ov-node-card ${online ? '' : 'is-offline'}`} key={node.id}>
                      <div className="ov-node-head">
                        <div className="row" style={{ gap: 7, flexWrap: 'wrap' }}>
                          <span className={`dot ${online ? 'pulse' : 'bad'}`} />
                          <strong>{node.id}</strong>
                          {primaryDev && (
                            <span className="mono-pill">
                              {primaryDev.kind.toUpperCase()}
                              {devices.length > 1 ? ` ×${devices.length}` : ''}
                            </span>
                          )}
                          {node.zone && <small className="ov-zone-tag">{node.zone}</small>}
                        </div>
                        <div className="row" style={{ gap: 6 }}>
                          {rtt !== undefined && <span className="ov-rtt-pill">{rtt} ms</span>}
                          <button
                            type="button"
                            className="btn-sm ghost"
                            disabled={!online || busy}
                            onClick={() => void handlePingNode(node.id)}
                            title={online ? '探测节点响应延迟' : '节点离线，无法探活'}
                          >
                            {busy ? <LoaderCircle className="animate-spin" /> : <Gauge />}
                            探活
                          </button>
                        </div>
                      </div>

                      <div className="ov-node-meters">
                        <div className="ov-meter-item">
                          <div className="ov-meter-label">
                            <span>算力负载</span>
                            <span className="mono">{loadPct}%</span>
                          </div>
                          <div className="meter">
                            <div
                              className={`meter-fill ${loadPct >= 80 ? 'danger' : loadPct >= 55 ? 'warn' : 'ok'}`}
                              style={{ width: `${Math.max(4, loadPct)}%` }}
                            />
                          </div>
                        </div>

                        {devices.length > 0 && (
                          <div className="ov-meter-item" title={vramDetailTitle}>
                            <div className="ov-meter-label">
                              <span>
                                {isAllCpu ? '系统内存' : devices.length > 1 ? `汇总显存 (${devices.length} 卡)` : '显存占用'}
                              </span>
                              <span className="mono">
                                {sumTotalMb > 0
                                  ? `${(sumUsedMb / 1024).toFixed(1)} / ${(sumTotalMb / 1024).toFixed(1)} GB`
                                  : `可用 ${(sumFreeMb / 1024).toFixed(1)} GB`}
                              </span>
                            </div>
                            {sumTotalMb > 0 && (
                              <div className="meter">
                                <div
                                  className={`meter-fill ${memPct >= 85 ? 'danger' : memPct >= 70 ? 'warn' : ''}`}
                                  style={{ width: `${Math.max(4, memPct)}%` }}
                                />
                              </div>
                            )}
                          </div>
                        )}
                      </div>

                      <div className="ov-node-foot">
                        <span>
                          流容量 {node.active_streams ?? 0} / {(node.max_streams ?? 0).toLocaleString()}
                        </span>
                        <span>{node.plugins?.length ?? 0} 插件已装载</span>
                      </div>
                    </div>
                  )
                })}
                {sortedDisplayNodes.length > 3 && (
                  <a
                    href="#nodes"
                    className="ov-head-link"
                    style={{ justifyContent: 'center', paddingTop: 4 }}
                  >
                    还有 {sortedDisplayNodes.length - 3} 台节点，查看全部
                    <ChevronRight />
                  </a>
                )}
              </div>
            ) : (
              <Empty
                title="暂无注册节点"
                action={
                  <a className="button primary btn-sm" href="#nodes">
                    节点管理
                  </a>
                }
              />
            )}
          </section>

          {/* Live Video Streams Quick Control */}
          <section className="ov-card">
            <div className="ov-card-head">
              <div className="ov-card-title-wrap">
                <h2>视频流快控</h2>
                <Badge tone={runningStreams > 0 ? 'success' : 'neutral'}>
                  {runningStreams}/{data.streams.length} 运行
                </Badge>
              </div>
              <a href="#streams" className="ov-head-link">
                监控大屏
                <ChevronRight />
              </a>
            </div>

            {data.streams.length ? (
              <div className="ov-stream-list">
                {data.streams.slice(0, 4).map((s) => {
                  const busy = Boolean(streamBusy[s.id])
                  const subtitle = formatStreamSubtitle(s, data.pipelines, data.algorithms)
                  const disabledNoNode = !s.running && onlineNodes === 0
                  return (
                    <div className={`ov-stream-row ${s.running ? 'is-running' : ''}`} key={s.id}>
                      <span className={`dot ${s.running ? 'pulse' : 'muted'}`} />
                      <a href="#streams" className="ov-stream-info" title={subtitle}>
                        <strong>{s.name}</strong>
                        <small>{subtitle}</small>
                      </a>
                      <button
                        type="button"
                        className={`btn-sm ${s.running ? 'ov-btn-stop' : 'primary'}`}
                        disabled={busy || disabledNoNode}
                        title={
                          disabledNoNode
                            ? '当前暂无在线计算节点'
                            : s.running
                              ? '停止实时分析'
                              : '启动实时分析'
                        }
                        onClick={() => void handleToggleStream(s)}
                      >
                        {busy ? (
                          <LoaderCircle className="animate-spin" />
                        ) : s.running ? (
                          <Square style={{ width: 11, height: 11 }} />
                        ) : (
                          <Play style={{ width: 11, height: 11 }} />
                        )}
                        {s.running ? '停止' : '启动'}
                      </button>
                    </div>
                  )
                })}
              </div>
            ) : (
              <Empty
                title="暂无视频流通道"
                action={
                  <a className="button btn-sm" href="#streams">
                    <Cctv />
                    接入视频流
                  </a>
                }
              />
            )}
          </section>

          {/* Recent Runs with Status Filters */}
          <section className="ov-card ov-card-flush">
            <div className="ov-card-head ov-card-head-flush">
              <div className="ov-card-title-wrap">
                <h2>最近执行</h2>
                <Badge tone="neutral">{data.runs.length}</Badge>
              </div>
              <div className="ov-pill-tabs" role="tablist" aria-label="按状态筛选执行记录">
                {(
                  [
                    ['all', '全部'],
                    ['alert', '告警'],
                    ['filtered', '已过滤'],
                    ['ok', '正常'],
                    ['error', '失败'],
                  ] as const
                ).map(([k, label]) => (
                  <button
                    key={k}
                    type="button"
                    role="tab"
                    className={`ov-pill-tab ${runFilter === k ? 'active' : ''}`}
                    aria-selected={runFilter === k}
                    onClick={() => setRunFilter(k)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {filteredRuns.length ? (
              <div className="ov-run-list">
                {filteredRuns.map((r) => {
                  const pid = r.result?.pipeline_id ?? r.pipeline_id ?? '未知流程'
                  const pname = data.pipelines.find((p) => p.id === pid)?.name ?? pid
                  const rawSummary = r.error ?? r.result?.answer ?? r.result?.description ?? ''
                  const summary = cleanSummary(rawSummary, 88)
                  const ms = getRunDurationMs(r)
                  const detCount = r.result?.detections?.length ?? 0
                  const statusTone = r.error
                    ? 'danger'
                    : r.result?.filtered
                      ? 'neutral'
                      : r.result?.confirmed
                        ? 'danger'
                        : 'success'
                  const statusText = r.error
                    ? '失败'
                    : r.result?.filtered
                      ? '已过滤'
                      : r.result?.confirmed
                        ? '确认告警'
                        : '正常'

                  return (
                    <button
                      type="button"
                      className="ov-run-row"
                      key={r.id}
                      onClick={() => setInspectRun(r)}
                    >
                      <div className="ov-run-main">
                        <div className="ov-run-top">
                          <strong>{pname}</strong>
                          <Badge tone={statusTone}>{statusText}</Badge>
                          {detCount > 0 && <span className="mono-pill">{detCount} 目标</span>}
                          {ms > 0 && <span className="ov-run-ms">{formatDuration(ms)}</span>}
                          <small className="ov-run-time">{relativeTime(r.created)}</small>
                        </div>
                        {summary && <p className="ov-run-summary">{summary}</p>}
                      </div>
                      <ChevronRight className="ov-run-arrow" />
                    </button>
                  )
                })}
              </div>
            ) : (
              <Empty title="当前筛选下无执行记录" />
            )}
          </section>
        </div>
      </div>

      {/* Realtime Event Feed */}
      <section className="ov-card ov-card-flush" aria-label="实时事件流">
        <div className="ov-card-head ov-card-head-flush">
          <div className="ov-card-title-wrap">
            <h2>实时事件流</h2>
            {effectivePaused ? (
              <Badge tone="warning">
                <Pause style={{ width: 12, height: 12 }} />
                已暂停{pendingEventCount > 0 ? ` · 新增 ${pendingEventCount} 条` : ''}
              </Badge>
            ) : (
              <Badge tone={liveConnected ? 'success' : 'warning'}>
                <Radio />
                {liveConnected ? '实时推送' : '重连中'}
              </Badge>
            )}
          </div>

          <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
            <div className="ov-pill-tabs" role="tablist" aria-label="事件类型筛选">
              {(
                [
                  ['all', '全部'],
                  ['alerts', '告警'],
                  ['pipelines', '流程'],
                  ['streams', '视频'],
                  ['errors', '异常'],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  type="button"
                  role="tab"
                  className={`ov-pill-tab ${eventFilter === k ? 'active' : ''}`}
                  aria-selected={eventFilter === k}
                  onClick={() => setEventFilter(k)}
                >
                  {label}
                </button>
              ))}
            </div>

            <button
              type="button"
              className="btn-sm ghost"
              onClick={() => {
                if (effectivePaused) {
                  setFrozenEvents(data.events)
                  setEventsPaused(false)
                  setOpenEventIds([])
                } else {
                  setFrozenEvents(data.events)
                  setEventsPaused(true)
                }
              }}
              title={effectivePaused ? '恢复实时刷新并加载最新事件' : '暂停实时刷新以便查看'}
            >
              {effectivePaused ? (
                <Play style={{ width: 12, height: 12 }} />
              ) : (
                <Pause style={{ width: 12, height: 12 }} />
              )}
              {effectivePaused ? '继续' : '暂停'}
            </button>

            <a href="#logs" className="ov-head-link">
              系统日志
              <ChevronRight />
            </a>
          </div>
        </div>

        {effectivePaused && (openEventIds.length > 0 || pendingEventCount > 0) && (
          <div style={{ padding: '0 18px 10px' }}>
            <div className="feed-buffer-bar">
              <span>
                {openEventIds.length > 0 && !eventsPaused
                  ? '已展开事件详情，自动暂停刷新以防条目顶飞'
                  : '已暂停实时事件刷新'}
                {pendingEventCount > 0 ? ` · 新增 ${pendingEventCount} 条事件` : ''}
              </span>
              <button
                type="button"
                className="btn-sm primary"
                onClick={() => {
                  setFrozenEvents(data.events)
                  setEventsPaused(false)
                  setOpenEventIds([])
                }}
              >
                <RefreshCcw style={{ width: 12, height: 12 }} />
                {pendingEventCount > 0 ? '加载最新并恢复' : '恢复实时'}
              </button>
            </div>
          </div>
        )}

        {visibleEvents.length ? (
          <div>
            {visibleEvents.map((e) => {
              const meta = eventLabel(e.event)
              const summary = summarizeEventClean(e, data.pipelines)
              const isRunPayload =
                Array.isArray(e.data.trace) ||
                typeof e.data.answer === 'string' ||
                typeof e.data.description === 'string'
              return (
                <details
                  className="event-row"
                  key={e.id}
                  open={openEventIds.includes(e.id)}
                  onToggle={(ev) => {
                    const isOpen = ev.currentTarget.open
                    setOpenEventIds((prev) => {
                      if (isOpen) {
                        if (!effectivePaused) setFrozenEvents(data.events)
                        return prev.includes(e.id) ? prev : [...prev, e.id]
                      }
                      return prev.filter((id) => id !== e.id)
                    })
                  }}
                >
                  <summary className="event-summary">
                    <Badge tone={meta.tone}>
                      {meta.tone === 'danger' ? (
                        <AlertTriangle />
                      ) : meta.tone === 'success' ? (
                        <CheckCircle2 />
                      ) : meta.tone === 'info' ? (
                        <Webhook />
                      ) : null}
                      {meta.label}
                    </Badge>
                    <span className="mono-pill">{e.event}</span>
                    <span className="ov-event-summary" title={summary || e.event}>
                      {summary || '点击展开事件载荷'}
                    </span>
                    <small className="ov-event-time" title={time(e.created)}>
                      {relativeTime(e.created)}
                    </small>
                    <ChevronRight className="event-chevron" />
                  </summary>
                  <div className="event-detail">
                    {isRunPayload ? (
                      <RunResultView result={e.data as PipelineRunResult} />
                    ) : (
                      <Json value={e.data} />
                    )}
                  </div>
                </details>
              )
            })}
          </div>
        ) : (
          <Empty title="当前分类暂无事件" />
        )}
      </section>

      {runningPipeline && (
        <QuickRunDrawer pipeline={runningPipeline} close={() => setRunningPipeline(undefined)} />
      )}

      {inspectRun && (
        <Drawer
          title="执行详情"
          subtitle={`${inspectRun.id.slice(0, 12)} · ${time(inspectRun.created)}`}
          close={() => setInspectRun(undefined)}
        >
          <RunResultView result={inspectRun.result} error={inspectRun.error} />
        </Drawer>
      )}
    </div>
  )
}
