import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Cctv,
  ChevronRight,
  Cpu,
  Gauge,
  HardDrive,
  Layers,
  LoaderCircle,
  Maximize2,
  Pause,
  Pencil,
  Pentagon,
  Play,
  Plus,
  Radar,
  Radio,
  RefreshCcw,
  Server,
  Square,
  Workflow,
  Zap,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import {
  batchStreamAction,
  controlDevicePtz,
  getClusterOverview,
  getSampleManifest,
  pingNode,
  request,
  save,
  streamMuxHub,
  type AnalysisMode,
  type ClusterOverview,
  type Log,
  type PipelineRunResult,
  type SampleVideo,
  type Stream,
  type StreamSnapshot,
  type Worker,
} from './api'
import {
  Action,
  Badge,
  CopyButton,
  Delete,
  Empty,
  ENGINE_LABEL,
  eventLabel,
  isWorkerOnline,
  Json,
  MetricStrip,
  Modal,
  PageHeader,
  relativeTime,
  RunResultView,
  SearchInput,
  StatusDot,
  time,
  useConsole,
} from './ui'
import { ClusterScaleManager, ClusterStreamsExplorer } from './ClusterPanel'
import { DevicesPanel } from './DevicesPanel'
import { resolvePluginMeta } from './EnginesAndPlugins'
import { RoiEditorModal } from './RoiEditorModal'
import { StreamConfigModal } from './StreamConfigModal'
import { Pagination, usePagination } from './Pagination'
import {
  DEFAULT_OVERLAY_OPTIONS,
  DetectionOverlay,
  OverlayControls,
  TargetInspectorList,
  enrichDetections,
  filterTrackedDetections,
  type OverlayOptions,
} from './DetectionOverlay'

const FALLBACK_SAMPLE_VIDEOS: SampleVideo[] = [
  { id: 'cctv_pedestrians', name: '安防样本', scene: '安防', url: 'sample://cctv_pedestrians.mp4', preview: '' },
  { id: 'worker_safety', name: '车间样本', scene: '车间', url: 'sample://worker_safety.mp4', preview: '' },
  { id: 'factory_conveyor', name: '产线样本', scene: '产线', url: 'sample://factory_conveyor.mp4', preview: '' },
  { id: 'highway_traffic', name: '交通样本', scene: '交通', url: 'sample://highway_traffic.mp4', preview: '' },
]

type PtzMoveAction = 'up' | 'down' | 'left' | 'right' | 'zoom_in' | 'zoom_out'

const PTZ_ACTION_LABEL: Record<PtzMoveAction, string> = {
  up: '正在向上转动',
  down: '正在向下转动',
  left: '正在向左转动',
  right: '正在向右转动',
  zoom_in: '正在变倍放大',
  zoom_out: '正在变倍缩小',
}

function summarizeEvent(e: Log, pipelines: { id: string; name: string }[]): string {
  const d = e.data
  if (typeof d.error === 'string' && d.error) return d.error
  if (typeof d.answer === 'string' && d.answer) return d.answer.slice(0, 90)
  if (typeof d.description === 'string' && d.description) return d.description.slice(0, 90)
  if (typeof d.pipeline_id === 'string') {
    const pname = pipelines.find((p) => p.id === d.pipeline_id)?.name ?? d.pipeline_id
    if (typeof d.score === 'number') {
      return `${pname} · ${(d.score * 100).toFixed(1)}%`
    }
    return pname
  }
  if (typeof d.algorithm_id === 'string' && typeof d.score === 'number') {
    return `${d.algorithm_id} · ${(d.score * 100).toFixed(1)}%`
  }
  return ''
}

function countNewEvents(latest: Log[], snapshot: Log[]): number {
  if (!latest.length) return 0
  if (!snapshot.length) return latest.length
  const headId = snapshot[0].id
  const idx = latest.findIndex((ev) => ev.id === headId)
  if (idx >= 0) return idx
  const headTs = snapshot[0].created
  return latest.filter((ev) => ev.created > headTs).length
}

export function Logs({ short = false }: { short?: boolean }) {
  const { data, live } = useConsole()
  const [filter, setFilter] = useState('')
  const [category, setCategory] = useState<'all' | 'alerts' | 'pipelines' | 'streams' | 'errors'>('all')
  const [manualPaused, setManualPaused] = useState(false)
  const [openEventIds, setOpenEventIds] = useState<string[]>([])
  const [snapshotEvents, setSnapshotEvents] = useState<Log[]>(data.events)
  const [currentPage, setCurrentPage] = useState(1)

  const autoLocked = !short && (currentPage > 1 || openEventIds.length > 0)
  const viewLocked = !short && (manualPaused || autoLocked)

  useEffect(() => {
    if (!viewLocked) {
      setSnapshotEvents(data.events)
    }
  }, [data.events, viewLocked])

  const displayEvents = viewLocked ? snapshotEvents : data.events
  const bufferedCount = useMemo(
    () => (viewLocked ? countNewEvents(data.events, snapshotEvents) : 0),
    [viewLocked, data.events, snapshotEvents],
  )

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase()
    return displayEvents.filter((e) => {
      if (category === 'alerts' && e.event !== 'alert.confirmed' && e.event !== 'alert.filtered')
        return false
      if (category === 'pipelines' && !e.event.startsWith('pipeline.')) return false
      if (category === 'streams' && e.event !== 'stream.triggered' && e.event !== 'algorithm.detected')
        return false
      if (category === 'errors' && !e.event.includes('failed')) return false
      if (!q) return true
      return (
        e.event.toLowerCase().includes(q) ||
        eventLabel(e.event).label.toLowerCase().includes(q) ||
        JSON.stringify(e.data).toLowerCase().includes(q)
      )
    })
  }, [displayEvents, category, filter])

  const paged = usePagination(filtered, {
    defaultPageSize: 20,
    pageSizeOptions: [20, 50, 100],
    resetDeps: [category, filter],
  })

  useEffect(() => {
    setCurrentPage(paged.page)
  }, [paged.page])

  const list = short ? filtered.slice(0, 6) : paged.pageItems
  const liveLabel = live === 'connected' ? '实时' : live === 'reconnecting' ? '重连' : '连接中'

  function loadBufferedEvents() {
    setSnapshotEvents(data.events)
    setManualPaused(false)
    setOpenEventIds([])
    paged.setPage(1)
  }

  return (
    <>
      <section className="surface surface-tight">
        <div className="surface-head">
          <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
            <h2>{short ? '实时事件' : `事件 (${data.events.length})`}</h2>
            <Badge tone={viewLocked ? 'warning' : live === 'connected' ? 'success' : 'warning'}>
              {viewLocked ? <Pause style={{ width: 12, height: 12 }} /> : <Radio />}
              {viewLocked
                ? `已暂停${bufferedCount > 0 ? ` · +${bufferedCount}` : ''}`
                : liveLabel}
            </Badge>
          </div>
          {short ? (
            <a href="#streams" style={{ fontSize: 12.5 }}>
              全部
              <ChevronRight />
            </a>
          ) : (
            <button
              type="button"
              className={`btn-sm ${manualPaused ? 'primary' : 'ghost'}`}
              onClick={() => {
                if (manualPaused) {
                  setSnapshotEvents(data.events)
                  setManualPaused(false)
                } else {
                  setSnapshotEvents(data.events)
                  setManualPaused(true)
                }
              }}
              title={manualPaused ? '继续接收实时推送' : '暂停实时推送以便从容查阅'}
            >
              {manualPaused ? (
                <>
                  <Play style={{ width: 12, height: 12 }} />
                  继续实时推送
                </>
              ) : (
                <>
                  <Pause style={{ width: 12, height: 12 }} />
                  暂停实时推送
                </>
              )}
            </button>
          )}
        </div>

        {!short && (
          <div className="toolbar">
            <div className="tabs" role="tablist">
              {(
                [
                  ['all', '全部'],
                  ['alerts', '告警'],
                  ['pipelines', '流程'],
                  ['streams', '视频'],
                  ['errors', '失败'],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  type="button"
                  role="tab"
                  className="tab-btn"
                  aria-selected={category === k}
                  onClick={() => setCategory(k)}
                >
                  {label}
                </button>
              ))}
            </div>
            <SearchInput
              value={filter}
              onChange={setFilter}
              placeholder="筛选事件类型或载荷内容…"
              ariaLabel="筛选事件"
            />
          </div>
        )}

        {!short && viewLocked && (bufferedCount > 0 || autoLocked) && (
          <div style={{ padding: '0 16px 10px' }}>
            <div className="feed-buffer-bar">
              <span>
                {manualPaused
                  ? '已暂停实时推送'
                  : openEventIds.length > 0
                    ? '已展开事件详情，自动锁定视图防止条目顶飞'
                    : `当前位于第 ${paged.page} 页，已锁定视图`}
                {bufferedCount > 0 ? ` · 新增 ${bufferedCount} 条事件` : ''}
              </span>
              <button type="button" className="btn-sm primary" onClick={loadBufferedEvents}>
                <RefreshCcw style={{ width: 12, height: 12 }} />
                {bufferedCount > 0 ? '点击加载最新' : '恢复实时'}
              </button>
            </div>
          </div>
        )}

        {!list.length ? (
          <Empty title="暂无事件" />
        ) : (
          <div>
            {list.map((e) => {
              const meta = eventLabel(e.event)
              const summary = summarizeEvent(e, data.pipelines)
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
                      if (isOpen) return prev.includes(e.id) ? prev : [...prev, e.id]
                      return prev.filter((id) => id !== e.id)
                    })
                  }}
                >
                  <summary className="event-summary">
                    <Badge tone={meta.tone}>{meta.label}</Badge>
                    <span className="mono-pill">{e.event}</span>
                    <span
                      className="grow"
                      title={summary || e.event}
                      style={{
                        fontSize: 12.5,
                        color: 'var(--ink-2)',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      {summary}
                    </span>
                    <small title={time(e.created)}>{relativeTime(e.created)}</small>
                    <ChevronRight className="event-chevron" />
                  </summary>
                  <div className="event-detail">
                    {isRunPayload ? (
                      <div className="stack-sm">
                        <div className="row" style={{ justifyContent: 'flex-end' }}>
                          <CopyButton
                            text={JSON.stringify(e.data, null, 2)}
                            label="复制 JSON"
                          />
                        </div>
                        <RunResultView result={e.data as PipelineRunResult} />
                      </div>
                    ) : (
                      <Json value={e.data} />
                    )}
                  </div>
                </details>
              )
            })}
          </div>
        )}
      </section>
      {!short && (
        <Pagination
          page={paged.page}
          pageSize={paged.pageSize}
          total={paged.total}
          onPageChange={paged.setPage}
          onPageSizeChange={paged.setPageSize}
          pageSizeOptions={paged.pageSizeOptions}
          unit="条"
          label="事件"
        />
      )}
    </>
  )
}

function formatDeviceMem(freeMb: number, totalMb?: number, kind?: string): string {
  const isCpu = (kind ?? '').toLowerCase() === 'cpu'
  const label = isCpu ? '可用内存' : '可用显存'
  const freeGb = (freeMb / 1024).toFixed(1)
  if (totalMb && totalMb > 0) {
    return `${label} ${freeGb} / ${(totalMb / 1024).toFixed(1)} GB`
  }
  return `${label} ${freeGb} GB`
}

export function Nodes() {
  const { data, refresh, notice } = useConsole()
  const [tab, setTab] = useState<'workers' | 'cluster'>('workers')
  const [overview, setOverview] = useState<ClusterOverview>()
  const [overviewError, setOverviewError] = useState('')
  const [overviewLoading, setOverviewLoading] = useState(false)
  const [latencies, setLatencies] = useState<Record<string, number>>({})
  const [nodeQuery, setNodeQuery] = useState('')
  const [nodeStatus, setNodeStatus] = useState<'all' | 'online' | 'offline'>('all')
  const [nodeSort, setNodeSort] = useState<'default' | 'load_desc' | 'load_asc' | 'name'>('default')

  const loadOverview = useCallback(async () => {
    setOverviewLoading(true)
    setOverviewError('')
    try {
      setOverview(await getClusterOverview())
    } catch (e) {
      setOverviewError(e instanceof Error ? e.message : '集群概览数据加载失败')
    } finally {
      setOverviewLoading(false)
    }
  }, [])

  const onlineWorkers = useMemo(() => data.nodes.filter(isWorkerOnline).length, [data.nodes])
  const runningStreamCount = useMemo(() => data.streams.filter((s) => s.running).length, [data.streams])

  useEffect(() => {
    void loadOverview()
  }, [loadOverview, data.nodes.length, onlineWorkers, data.streams.length, runningStreamCount])

  const filteredNodes = useMemo(() => {
    const q = nodeQuery.trim().toLowerCase()
    const list = data.nodes.filter((n) => {
      const up = isWorkerOnline(n)
      if (nodeStatus === 'online' && !up) return false
      if (nodeStatus === 'offline' && up) return false
      if (!q) return true
      const hay = [
        n.id,
        n.url,
        n.zone,
        ...n.devices.map((d) => `${d.name} ${d.kind}`),
        ...n.plugins,
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase()
      return hay.includes(q)
    })

    return [...list].sort((a, b) => {
      if (nodeSort === 'load_desc') return (b.load ?? 0) - (a.load ?? 0)
      if (nodeSort === 'load_asc') return (a.load ?? 0) - (b.load ?? 0)
      if (nodeSort === 'name') return a.id.localeCompare(b.id)
      // default: offline first, then higher load first
      const aUp = isWorkerOnline(a)
      const bUp = isWorkerOnline(b)
      if (aUp !== bUp) return aUp ? 1 : -1
      return (b.load ?? 0) - (a.load ?? 0)
    })
  }, [data.nodes, nodeQuery, nodeStatus, nodeSort])

  const pagedNodes = usePagination(filteredNodes, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
    resetDeps: [nodeQuery, nodeStatus, nodeSort],
  })

  const totalOnline = overview?.online_nodes ?? onlineWorkers
  const runningStreams = overview?.streams.running_streams ?? runningStreamCount
  const totalStreams = overview?.streams.total_streams ?? data.streams.length
  const aggregateFps = overview?.streams.aggregate_fps ?? 0

  const accelEntries = Object.entries(overview?.accelerators ?? {})
  const totalAccelCards = accelEntries.length
    ? accelEntries.reduce((sum, [, count]) => sum + Number(count || 0), 0)
    : data.nodes.reduce((sum, n) => sum + (n.devices?.length ?? 0), 0)
  const accelText =
    accelEntries.map(([k, v]) => `${k.toUpperCase()}×${v}`).join(' · ') ||
    (totalAccelCards > 0 ? `${totalAccelCards} 设备` : '暂无加速卡')

  return (
    <div className="stack">
      {overviewError && (
        <div className="inline-alert" role="alert">
          <AlertCircle />
          <span className="grow">集群概览接口加载异常：{overviewError}</span>
          <button
            type="button"
            className="btn-sm"
            disabled={overviewLoading}
            onClick={() => void loadOverview()}
          >
            <RefreshCcw className={overviewLoading ? 'animate-spin' : ''} />
            重试
          </button>
        </div>
      )}

      <PageHeader
        title="集群算力"
        description="异构计算节点健康监控、插件热重载与大规模视频流分片压测"
        status={
          <StatusDot
            tone={totalOnline > 0 ? 'success' : 'warning'}
            pulse={totalOnline > 0}
            label={`${totalOnline} 台节点在线`}
          />
        }
        primaryAction={
          <Action
            size="sm"
            variant="primary"
            disabled={onlineWorkers === 0}
            title={
              onlineWorkers === 0
                ? '当前暂无在线计算节点，无法重载插件'
                : '向所有在线计算节点重新加载算法插件代码'
            }
            confirm={{
              title: '确认重载集群插件',
              message: `将向 ${onlineWorkers} 台在线计算节点重新加载算法插件，是否继续？`,
              impacts: [
                '新编辑或新增的算法插件代码将立即在全部在线节点生效',
                '重载瞬间正在执行的视频流或单帧推理可能出现数十毫秒抖动',
              ],
              tone: 'warning',
              confirmText: '确认重载',
            }}
            run={async () => {
              const r = await request<{ plugins: string[] }>('algorithms/reload', {})
              notice('已重载：' + (r.plugins.join('、') || '无'), 'success')
              refresh()
            }}
          >
            <RefreshCcw />
            重载插件
          </Action>
        }
        tabs={
          <div className="tabs" role="tablist">
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tab === 'workers'}
              onClick={() => setTab('workers')}
            >
              <Server />
              计算节点 ({data.nodes.length})
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tab === 'cluster'}
              onClick={() => setTab('cluster')}
            >
              <Zap />
              压测与弹性池
            </button>
          </div>
        }
      />

      <MetricStrip
        ariaLabel="集群核心指标"
        items={[
          {
            key: 'online',
            label: '在线节点',
            value: totalOnline,
            sub: `容量 ${(overview?.total_capacity ?? 0).toLocaleString()} 路`,
            icon: <Server size={14} />,
            tone: totalOnline > 0 ? 'success' : 'warning',
          },
          {
            key: 'streams',
            label: '运行中视频流',
            value: runningStreams.toLocaleString(),
            unit: `/ ${totalStreams.toLocaleString()} 路`,
            icon: <Layers size={14} />,
          },
          {
            key: 'fps',
            label: '聚合帧率',
            value: aggregateFps.toLocaleString(),
            unit: 'FPS',
            icon: <Gauge size={14} />,
          },
          {
            key: 'accel',
            label: '总加速卡数',
            value: totalAccelCards.toLocaleString(),
            sub: accelText,
            icon: <Cpu size={14} />,
          },
        ]}
      />

      {tab === 'workers' && data.nodes.length > 0 && (
        <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
          <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
            <SearchInput
              value={nodeQuery}
              onChange={setNodeQuery}
              placeholder="搜索节点 ID / 地址 / 显卡 / 插件…"
              style={{ minWidth: 220 }}
            />
            <select
              aria-label="节点在线状态筛选"
              value={nodeStatus}
              onChange={(e) => setNodeStatus(e.target.value as typeof nodeStatus)}
              style={{ minHeight: 34, width: 'auto' }}
            >
              <option value="all">全部状态 ({data.nodes.length})</option>
              <option value="online">在线 ({onlineWorkers})</option>
              <option value="offline">离线 ({data.nodes.length - onlineWorkers})</option>
            </select>
            <select
              aria-label="节点排序方式"
              value={nodeSort}
              onChange={(e) => setNodeSort(e.target.value as typeof nodeSort)}
              style={{ minHeight: 34, width: 'auto' }}
            >
              <option value="default">排序：异常优先 · 高负载在前</option>
              <option value="load_desc">排序：按负载从高到低</option>
              <option value="load_asc">排序：按负载从低到高</option>
              <option value="name">排序：按节点名称</option>
            </select>
          </div>
          <small style={{ color: 'var(--muted)' }}>
            共匹配 {filteredNodes.length} / {data.nodes.length} 台节点
          </small>
        </div>
      )}

      {tab === 'cluster' ? (
        <ClusterScaleManager overview={overview} onReload={loadOverview} />
      ) : !data.nodes.length ? (
        <section className="surface">
          <Empty title="暂无在线节点" />
        </section>
      ) : !filteredNodes.length ? (
        <section className="surface">
          <Empty
            title="未找到匹配的计算节点"
            action={
              <button
                type="button"
                className="btn-sm"
                onClick={() => {
                  setNodeQuery('')
                  setNodeStatus('all')
                  setNodeSort('default')
                }}
              >
                重置筛选
              </button>
            }
          />
        </section>
      ) : (
        <div className="stack">
          {pagedNodes.pageItems.map((n: Worker) => {
            const isUp = isWorkerOnline(n)
            const loadPct = Math.min(100, Math.max(0, Math.round(n.load * 1000) / 10))
            const meterClass = loadPct > 85 ? 'danger' : loadPct > 65 ? 'warn' : 'ok'
            const latency = latencies[n.id]
            return (
              <section className="surface surface-tight" key={n.id}>
                <div className="surface-head">
                  <div className="row">
                    <span className={`glyph ${isUp ? 'glyph-ok' : ''}`}>
                      <Server />
                    </span>
                    <div>
                      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                        <h2>{n.id}</h2>
                        <Badge tone={isUp ? 'success' : 'danger'}>
                          <i className={`dot ${isUp ? '' : 'bad'}`} />
                          {isUp ? '在线' : '离线'}
                        </Badge>
                        {n.zone && <Badge tone="neutral">{n.zone}</Badge>}
                        {latency !== undefined && <Badge tone="info">{latency} ms</Badge>}
                      </div>
                      <small className="mono">
                        {n.url} · 心跳{' '}
                        <span title={`最后心跳时间：${time(n.seen)}`}>{relativeTime(n.seen)}</span>
                      </small>
                    </div>
                  </div>
                  <div className="row" style={{ gap: 14 }}>
                    <div style={{ minWidth: 150 }}>
                      <div className="row-between" style={{ marginBottom: 4 }}>
                        <small>负载</small>
                        <strong className="mono" style={{ fontSize: 12 }}>
                          {loadPct.toFixed(1)}%
                        </strong>
                      </div>
                      <div className="meter">
                        <div className={`meter-fill ${meterClass}`} style={{ width: `${loadPct}%` }} />
                      </div>
                    </div>
                    <Action
                      size="sm"
                      disabled={!isUp}
                      title={isUp ? '探测该节点往返延迟' : '节点已离线'}
                      run={async () => {
                        const res = await pingNode(n.id)
                        setLatencies((prev) => ({ ...prev, [n.id]: res.latency_ms }))
                        notice(`${n.id} · ${res.latency_ms} ms`, 'success')
                      }}
                    >
                      <Activity />
                      探测
                    </Action>
                  </div>
                </div>

                <div>
                  {n.devices.map((d, i) => (
                    <div className="list-row" key={i}>
                      <span className="glyph">
                        <HardDrive />
                      </span>
                      <div className="grow">
                        <strong>{d.name}</strong>
                      </div>
                      <Badge tone={d.kind.toLowerCase().includes('cuda') ? 'indigo' : 'neutral'}>
                        {d.kind.toUpperCase()}
                      </Badge>
                      <span
                        className="mono"
                        style={{ fontSize: 12.5 }}
                        title={`${d.free_mb.toLocaleString()} MB 可用${d.total_mb ? ` / ${d.total_mb.toLocaleString()} MB 总计` : ''}`}
                      >
                        {formatDeviceMem(d.free_mb, d.total_mb, d.kind)}
                      </span>
                    </div>
                  ))}
                  {n.plugins.length > 0 && (
                    <div className="list-row" style={{ background: 'var(--surface-2)' }}>
                      <small style={{ fontWeight: 500 }}>插件</small>
                      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                        {n.plugins.map((p) => (
                          <Badge key={p} tone="info">
                            {p}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </section>
            )
          })}
        </div>
      )}

      {tab === 'workers' && (
        <Pagination
          page={pagedNodes.page}
          pageSize={pagedNodes.pageSize}
          total={pagedNodes.total}
          onPageChange={pagedNodes.setPage}
          onPageSizeChange={pagedNodes.setPageSize}
          pageSizeOptions={pagedNodes.pageSizeOptions}
          unit="个"
          label="计算节点"
        />
      )}
    </div>
  )
}

function usePageVisible() {
  const [visible, setVisible] = useState(() => !document.hidden)
  useEffect(() => {
    const onChange = () => setVisible(!document.hidden)
    document.addEventListener('visibilitychange', onChange)
    return () => document.removeEventListener('visibilitychange', onChange)
  }, [])
  return visible
}

function useStreamDetections(streamId: string, active: boolean) {
  const [snapshot, setSnapshot] = useState<StreamSnapshot>()
  const pageVisible = usePageVisible()

  useEffect(() => {
    if (!active) {
      setSnapshot(undefined)
      return
    }
    if (!pageVisible) return
    return streamMuxHub.subscribe({
      streamId,
      maxWidth: 640,
      maxFps: 12,
      quality: 68,
      includeFrames: false,
      onMeta: (snap) => setSnapshot(snap),
    })
  }, [streamId, active, pageVisible])

  return snapshot
}

function MjpegVideoCanvas({
  streamId,
  active,
  quality = 68,
  maxWidth = 640,
  maxFps = 12,
  onFrameSize,
  onHasFrame,
}: {
  streamId: string
  active: boolean
  quality?: number
  maxWidth?: number
  maxFps?: number
  onFrameSize: (w: number, h: number) => void
  onHasFrame: (ready: boolean) => void
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const onFrameSizeRef = useRef(onFrameSize)
  const onHasFrameRef = useRef(onHasFrame)
  onFrameSizeRef.current = onFrameSize
  onHasFrameRef.current = onHasFrame
  const pageVisible = usePageVisible()

  useEffect(() => {
    if (!active) {
      onHasFrameRef.current(false)
      return
    }
    if (!pageVisible) return

    let disposed = false
    let pendingBlob: Blob | null = null
    let decoding = false
    let rafId = 0
    let readyBitmap: ImageBitmap | null = null
    let hasFrameSent = false
    let lastW = 0
    let lastH = 0

    const renderReady = () => {
      rafId = 0
      const bmp = readyBitmap
      readyBitmap = null
      if (!bmp) return
      const canvas = canvasRef.current
      if (canvas) {
        if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
          canvas.width = bmp.width
          canvas.height = bmp.height
        }
        if (lastW !== bmp.width || lastH !== bmp.height) {
          lastW = bmp.width
          lastH = bmp.height
          onFrameSizeRef.current(bmp.width, bmp.height)
        }
        const ctx = canvas.getContext('2d', { alpha: false })
        if (ctx) ctx.drawImage(bmp, 0, 0)
        if (!hasFrameSent) {
          hasFrameSent = true
          onHasFrameRef.current(true)
        }
      }
      bmp.close()
    }

    const pumpDecode = () => {
      if (decoding || !pendingBlob || disposed) return
      const blob = pendingBlob
      pendingBlob = null
      decoding = true
      createImageBitmap(blob)
        .then((bmp) => {
          if (disposed) {
            bmp.close()
            return
          }
          if (readyBitmap) readyBitmap.close()
          readyBitmap = bmp
          if (!rafId) rafId = requestAnimationFrame(renderReady)
        })
        .catch(() => {
          // ignore malformed frame chunk
        })
        .finally(() => {
          decoding = false
          if (pendingBlob && !disposed) pumpDecode()
        })
    }

    const unsubscribe = streamMuxHub.subscribe({
      streamId,
      maxWidth,
      maxFps,
      quality,
      includeFrames: true,
      onFrame: (blob) => {
        if (disposed) return
        pendingBlob = blob
        pumpDecode()
      },
    })

    return () => {
      disposed = true
      unsubscribe()
      pendingBlob = null
      if (rafId) cancelAnimationFrame(rafId)
      if (readyBitmap) {
        readyBitmap.close()
        readyBitmap = null
      }
    }
  }, [streamId, active, quality, maxWidth, maxFps, pageVisible])

  return <canvas ref={canvasRef} className="stream-video-canvas" />
}

function StreamStage({
  stream,
  snapshot,
  large = false,
  paused = false,
  overlayOptions = DEFAULT_OVERLAY_OPTIONS,
  highlightedKey,
  selectedKey,
  onHoverKey,
  onSelectKey,
  onExpand,
}: {
  stream: Stream
  snapshot?: StreamSnapshot
  large?: boolean
  paused?: boolean
  overlayOptions?: OverlayOptions
  highlightedKey?: string | null
  selectedKey?: string | null
  onHoverKey?: (key: string | null) => void
  onSelectKey?: (key: string | null) => void
  onExpand?: () => void
}) {
  const { refresh, notice } = useConsole()
  const [size, setSize] = useState<{ w: number; h: number }>()
  const [hasFrame, setHasFrame] = useState(false)
  const [restarting, setRestarting] = useState(false)

  useEffect(() => {
    setSize(undefined)
    setHasFrame(false)
  }, [stream.id, stream.running])

  const handleFrameSize = useCallback((w: number, h: number) => {
    setSize((prev) => (prev?.w === w && prev?.h === h ? prev : { w, h }))
  }, [])

  async function restartStream() {
    if (restarting) return
    setRestarting(true)
    try {
      await request('streams/' + stream.id + '/stop', {})
      await request('streams/' + stream.id + '/start', {})
      refresh()
      notice(`已重启视频流「${stream.name}」`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : '重启视频流失败', 'error')
    } finally {
      setRestarting(false)
    }
  }

  const fw = snapshot?.frame_width || size?.w || 0
  const fh = snapshot?.frame_height || size?.h || 0
  const enriched = useMemo(
    () => (fw > 0 && fh > 0 ? enrichDetections(snapshot?.detections ?? [], fw, fh) : []),
    [snapshot?.detections, fw, fh],
  )
  const personCount = useMemo(
    () => enriched.filter((d) => d.category === 'person' || d.category === 'alert').length,
    [enriched],
  )
  const objectCount = useMemo(
    () => enriched.filter((d) => d.category === 'object').length,
    [enriched],
  )
  const renderVectorOverlay = hasFrame && fw > 0 && fh > 0
  const videoFps = snapshot?.video_fps ? Math.round(snapshot.video_fps) : 0
  const inferFps = snapshot?.infer_fps ? Number(snapshot.infer_fps.toFixed(1)) : 0
  const streamErr = stream.running ? snapshot?.error : null

  return (
    <div
      className="stream-stage"
      style={large ? { aspectRatio: '16 / 9', borderRadius: 10 } : undefined}
    >
      {stream.running ? (
        <div className="stream-media-wrap">
          <MjpegVideoCanvas
            streamId={stream.id}
            active={Boolean(stream.running) && !paused}
            quality={large ? 78 : 68}
            maxWidth={large ? 1280 : 640}
            maxFps={large ? 25 : 12}
            onFrameSize={handleFrameSize}
            onHasFrame={setHasFrame}
          />
          {!hasFrame && !streamErr && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                display: 'grid',
                placeItems: 'center',
                pointerEvents: 'none',
              }}
            >
              <div
                style={{
                  textAlign: 'center',
                  color: '#64748b',
                  display: 'grid',
                  gap: 6,
                  justifyItems: 'center',
                }}
              >
                <Cctv style={{ width: 24, height: 24, opacity: 0.6 }} />
                <small style={{ color: '#94a3b8' }}>等待首帧…</small>
              </div>
            </div>
          )}
          {renderVectorOverlay && (
            <DetectionOverlay
              detections={enriched}
              frameWidth={fw}
              frameHeight={fh}
              options={overlayOptions}
              roi={stream.roi}
              excludeRois={stream.exclude_rois}
              tripwire={stream.tripwire}
              highlightedKey={highlightedKey}
              selectedKey={selectedKey}
              onHoverKey={onHoverKey}
              onSelectKey={onSelectKey}
              compact={!large}
            />
          )}
          {streamErr && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                display: 'grid',
                placeItems: 'center',
                padding: large ? 24 : 12,
                background: 'rgba(10, 14, 24, 0.78)',
                backdropFilter: 'blur(3px)',
                zIndex: 4,
              }}
            >
              <div
                style={{
                  maxWidth: large ? 480 : '94%',
                  width: '100%',
                  background: 'rgba(20, 24, 36, 0.94)',
                  border: '1px solid rgba(239, 68, 68, 0.45)',
                  borderRadius: 12,
                  padding: large ? '14px 16px' : '10px 12px',
                  display: 'grid',
                  gap: 8,
                  color: '#f8fafc',
                }}
              >
                <div className="row" style={{ gap: 6, color: '#fca5a5' }}>
                  <AlertTriangle style={{ width: 15, height: 15, flexShrink: 0 }} />
                  <strong style={{ fontSize: 12.5, color: '#fecaca' }}>拉流 / 推理异常</strong>
                </div>
                <div
                  className="mono"
                  style={{
                    fontSize: 11.5,
                    lineHeight: 1.5,
                    color: '#e2e8f0',
                    maxHeight: large ? 120 : 54,
                    overflow: 'auto',
                    wordBreak: 'break-word',
                    userSelect: 'text',
                  }}
                >
                  {streamErr}
                </div>
                <div className="row" style={{ gap: 6, justifyContent: 'flex-end', flexWrap: 'wrap' }}>
                  <CopyButton
                    text={streamErr}
                    label="复制错误"
                    className="btn-sm"
                  />
                  <button
                    type="button"
                    className="btn-sm primary"
                    disabled={restarting}
                    onClick={() => void restartStream()}
                  >
                    {restarting ? (
                      <LoaderCircle className="animate-spin" style={{ width: 12, height: 12 }} />
                    ) : (
                      <RefreshCcw style={{ width: 12, height: 12 }} />
                    )}
                    重启流
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      ) : (
        <div
          style={{
            textAlign: 'center',
            color: '#64748b',
            display: 'grid',
            gap: 6,
            justifyItems: 'center',
          }}
        >
          <Cctv style={{ width: 24, height: 24, opacity: 0.6 }} />
          <small style={{ color: '#94a3b8' }}>已停止</small>
        </div>
      )}

      <div className="stream-hud-top">
        <span className="stream-hud-pill">
          <i className={`dot ${stream.running ? (streamErr ? 'bad' : 'pulse') : 'muted'}`} />
          {stream.running ? (streamErr ? '异常' : 'LIVE') : 'OFF'}
        </span>
        {stream.running && snapshot && !streamErr && (
          <span className="stream-hud-pill mono">
            人 {personCount} · 物 {objectCount}
            {videoFps > 0
              ? ` · 解码 ${videoFps}fps${inferFps > 0 ? ` · 推理 ${inferFps}fps` : ''}`
              : ''}
            {snapshot.latency_ms ? ` · ${Math.round(snapshot.latency_ms)}ms` : ''}
          </span>
        )}
      </div>

      {!large && stream.running && onExpand && (
        <button
          type="button"
          className="stream-stage-expand"
          title="放大查看"
          aria-label="放大查看"
          onClick={onExpand}
        >
          <Maximize2 />
        </button>
      )}
    </div>
  )
}

function StreamCard({
  stream,
  paused = false,
  selected = false,
  onToggleSelect,
  onEdit,
  onEditRoi,
  onExpand,
}: {
  stream: Stream
  paused?: boolean
  selected?: boolean
  onToggleSelect: (id: string) => void
  onEdit: (s: Stream) => void
  onEditRoi: (s: Stream) => void
  onExpand: (id: string) => void
}) {
  const { data, refresh, notice } = useConsole()
  const snapshot = useStreamDetections(stream.id, Boolean(stream.running) && !paused)

  const effMode =
    stream.analysis_mode ?? (stream.detect_mode === 'zero_shot' ? 'large_only' : 'hybrid')
  const modeBadge =
    effMode === 'small_only'
      ? { label: '仅小模型', tone: 'info' as const }
      : effMode === 'large_only'
        ? { label: '仅大模型', tone: 'indigo' as const }
        : {
            label:
              stream.vlm_review?.trigger_strategy === 'gray_zone'
                ? '大小模型·灰区'
                : stream.vlm_review?.trigger_strategy === 'by_label'
                  ? '大小模型·按类'
                  : '大小模型',
            tone: 'success' as const,
          }
  const engineId =
    effMode === 'large_only'
      ? ''
      : stream.engine_config?.engine ||
        (stream.engine && !['plugin', 'zero_shot', 'large_only'].includes(stream.engine)
          ? stream.engine
          : '')
  const engineName = engineId ? (ENGINE_LABEL[engineId] ?? engineId.toUpperCase()) : ''
  const mountedPlugins = (stream.plugins ?? []).filter((p) => p.enabled !== false)
  const legacyAlgName = stream.algorithm_id
    ? (data.algorithms.find((a) => a.id === stream.algorithm_id)?.name ?? stream.algorithm_id)
    : ''
  const pipeName = stream.pipeline_id
    ? (data.pipelines.find((p) => p.id === stream.pipeline_id)?.name ?? stream.pipeline_id)
    : ''
  const metaTitle = `${stream.url} · 采样 ${stream.fps} FPS · 阈值 ${stream.threshold} · 冷却 ${stream.cooldown}s`

  return (
    <article
      className="stream-card"
      style={selected ? { borderColor: 'var(--accent)', boxShadow: '0 0 0 2px var(--accent-soft)' } : undefined}
    >
      <StreamStage
        stream={stream}
        snapshot={snapshot}
        paused={paused}
        onExpand={() => onExpand(stream.id)}
      />
      <div className="stream-card-body">
        <div className="stream-card-row1">
          <div className="stream-card-ident" title={metaTitle}>
            <input
              type="checkbox"
              aria-label={`勾选视频流 ${stream.name}`}
              checked={selected}
              onChange={() => onToggleSelect(stream.id)}
              style={{ width: 15, height: 15, flexShrink: 0, cursor: 'pointer' }}
            />
            <h3 className="stream-card-title">{stream.name}</h3>
            {(stream.protocol === 'onvif' || stream.url.startsWith('onvif://')) && (
              <Badge tone="indigo">ONVIF</Badge>
            )}
            {(stream.protocol === 'gb28181' || stream.url.startsWith('gb28181://')) && (
              <Badge tone="info">GB28181</Badge>
            )}
          </div>
          <div className="stream-card-actions" style={{ gap: 6 }}>
            <Action
              size="sm"
              variant={stream.running ? 'default' : 'primary'}
              confirm={
                stream.running
                  ? {
                      title: `确认停止「${stream.name}」`,
                      message: '停止后将中断该路视频流的实时监控画面与 AI 告警分析，是否继续？',
                      tone: 'warning',
                      confirmText: '确认停止',
                    }
                  : undefined
              }
              run={async () => {
                await request('streams/' + stream.id + (stream.running ? '/stop' : '/start'), {})
                refresh()
                notice(
                  stream.running ? `已停止「${stream.name}」` : `已启动「${stream.name}」`,
                  'success',
                )
              }}
            >
              {stream.running ? (
                <Square style={{ width: 11, height: 11 }} />
              ) : (
                <Play style={{ width: 11, height: 11 }} />
              )}
              {stream.running ? '停止' : '启动'}
            </Action>
            <button
              type="button"
              className="icon-btn btn-sm ghost"
              title="区域/屏蔽区/拌线画板"
              aria-label={`画区域 ${stream.name}`}
              onClick={() => onEditRoi(stream)}
            >
              <Pentagon />
            </button>
            <button
              type="button"
              className="icon-btn btn-sm ghost"
              title={stream.running ? '编辑配置（保存后自动重启生效）' : '编辑配置'}
              aria-label={`编辑 ${stream.name}`}
              onClick={() => onEdit(stream)}
            >
              <Pencil />
            </button>
            <span style={{ width: 4 }} aria-hidden="true" />
            <Delete
              kind="streams"
              item={stream}
              disabled={stream.running}
              title={stream.running ? '请先停止后再删除' : '删除视频流'}
            />
          </div>
        </div>

        <div className="stream-card-row2">
          <div className="stream-chain-inline">
            <Badge tone={modeBadge.tone}>{modeBadge.label}</Badge>
            {engineName && (
              <span className="chain-chip" title={`引擎：${engineName}`}>
                <Cpu />
                <span className="chain-label">{engineName}</span>
              </span>
            )}
            {mountedPlugins.length > 0 ? (
              mountedPlugins.slice(0, 2).map((p) => {
                const pm = resolvePluginMeta(p.plugin)
                return (
                  <span
                    key={p.plugin}
                    className="chain-chip"
                    title={`${pm.title}${p.classes?.length ? ` · 目标：${p.classes.join(', ')}` : ''}`}
                  >
                    <span className="chain-label">{pm.title}</span>
                  </span>
                )
              })
            ) : legacyAlgName ? (
              <span className="chain-chip" title={legacyAlgName}>
                <span className="chain-label">{legacyAlgName}</span>
              </span>
            ) : null}
            {mountedPlugins.length > 2 && (
              <span
                className="chain-chip"
                title={mountedPlugins.map((p) => resolvePluginMeta(p.plugin).title).join('、')}
              >
                +{mountedPlugins.length - 2}
              </span>
            )}
            {pipeName && (
              <>
                <ArrowRight className="chain-sep" />
                <a
                  href={'#pipelines/' + stream.pipeline_id}
                  className="chain-chip chain-link"
                  title={`自定义流程：${pipeName}`}
                >
                  <Workflow />
                  <span className="chain-label">{pipeName}</span>
                </a>
              </>
            )}
          </div>
          <span className="stream-spec-inline" title={metaTitle}>
            采样 {stream.fps}fps · 阈值 {stream.threshold}
          </span>
        </div>
      </div>
    </article>
  )
}

function ExpandedStreamModal({ stream, close }: { stream: Stream; close: () => void }) {
  const { notice } = useConsole()
  const snapshot = useStreamDetections(stream.id, Boolean(stream.running))
  const [overlayOpts, setOverlayOpts] = useState<OverlayOptions>(DEFAULT_OVERLAY_OPTIONS)
  const [highlightedKey, setHighlightedKey] = useState<string | null>(null)
  const [selectedKey, setSelectedKey] = useState<string | null>(null)

  // PTZ safe state
  const [ptzMode, setPtzMode] = useState<'hold' | 'step'>('hold')
  const [activePtz, setActivePtz] = useState<PtzMoveAction | null>(null)
  const activePtzRef = useRef<PtzMoveAction | null>(null)
  const stepTimerRef = useRef<number | undefined>(undefined)

  const sendPtz = useCallback(
    async (action: PtzMoveAction | 'stop', silent = false) => {
      if (!stream.device_id) return
      try {
        await controlDevicePtz(stream.device_id, {
          action,
          channel_id: stream.channel_id,
          profile_token: stream.channel_id,
        })
      } catch (e) {
        if (!silent) {
          notice(e instanceof Error ? e.message : String(e), 'error')
        }
      }
    },
    [stream.device_id, stream.channel_id, notice],
  )

  const stopPtzImmediate = useCallback(
    (force = false) => {
      if (stepTimerRef.current !== undefined) {
        clearTimeout(stepTimerRef.current)
        stepTimerRef.current = undefined
      }
      if (!force && !activePtzRef.current) return
      activePtzRef.current = null
      setActivePtz(null)
      void sendPtz('stop', !force)
    },
    [sendPtz],
  )

  // Auto-stop PTZ on modal unmount or window blur
  useEffect(() => {
    const onBlur = () => {
      if (activePtzRef.current) stopPtzImmediate(false)
    }
    window.addEventListener('blur', onBlur)
    return () => {
      window.removeEventListener('blur', onBlur)
      if (stepTimerRef.current !== undefined) {
        clearTimeout(stepTimerRef.current)
        stepTimerRef.current = undefined
      }
      if (activePtzRef.current) {
        activePtzRef.current = null
        void sendPtz('stop', true)
      }
    }
  }, [sendPtz, stopPtzImmediate])

  function handlePtzPointerDown(action: PtzMoveAction, e: React.PointerEvent<HTMLButtonElement>) {
    if (ptzMode === 'step') return
    e.preventDefault()
    try {
      e.currentTarget.setPointerCapture(e.pointerId)
    } catch {
      // ignore if capture not supported
    }
    activePtzRef.current = action
    setActivePtz(action)
    void sendPtz(action)
  }

  function handlePtzRelease() {
    if (ptzMode === 'step') return
    if (activePtzRef.current) {
      stopPtzImmediate(false)
    }
  }

  function handlePtzStepClick(action: PtzMoveAction) {
    if (ptzMode !== 'step') return
    if (stepTimerRef.current !== undefined) {
      clearTimeout(stepTimerRef.current)
    }
    activePtzRef.current = action
    setActivePtz(action)
    void sendPtz(action)
    stepTimerRef.current = window.setTimeout(() => {
      stepTimerRef.current = undefined
      activePtzRef.current = null
      setActivePtz(null)
      void sendPtz('stop', true)
    }, 350)
  }

  const enriched = useMemo(() => {
    const fw = snapshot?.frame_width || 1280
    const fh = snapshot?.frame_height || 720
    return enrichDetections(snapshot?.detections ?? [], fw, fh)
  }, [snapshot])

  const visible = useMemo(
    () => filterTrackedDetections(enriched, overlayOpts.filterCategory),
    [enriched, overlayOpts.filterCategory],
  )

  function renderPtzButton(action: PtzMoveAction, icon: React.ReactNode, label: string) {
    const isMoving = activePtz === action
    return (
      <button
        type="button"
        className={isMoving ? 'primary' : undefined}
        aria-label={label}
        title={ptzMode === 'hold' ? `按住${label}，松手即停` : `点击步进${label}`}
        onPointerDown={(e) => handlePtzPointerDown(action, e)}
        onPointerUp={handlePtzRelease}
        onPointerLeave={handlePtzRelease}
        onPointerCancel={handlePtzRelease}
        onClick={() => handlePtzStepClick(action)}
      >
        {icon}
      </button>
    )
  }

  return (
    <Modal
      title={stream.name}
      subtitle={`${stream.url} · 采样 ${stream.fps} FPS`}
      size="lg"
      dismissOnBackdrop
      close={() => {
        stopPtzImmediate(false)
        close()
      }}
    >
      <div className="stack-sm">
        <StreamStage
          stream={stream}
          snapshot={snapshot}
          large
          overlayOptions={overlayOpts}
          highlightedKey={highlightedKey}
          selectedKey={selectedKey}
          onHoverKey={setHighlightedKey}
          onSelectKey={setSelectedKey}
        />
        <OverlayControls options={overlayOpts} onChange={setOverlayOpts} />

        {stream.device_id && (
          <div
            className="surface surface-tight"
            style={{ padding: '12px 14px', background: 'var(--surface-2)' }}
          >
            <div className="row-between" style={{ gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
              <div className="stack-sm" style={{ gap: 6 }}>
                <div className="row" style={{ gap: 8 }}>
                  <strong style={{ fontSize: 13 }}>云台控制 (PTZ)</strong>
                  <Badge tone={activePtz ? 'info' : 'neutral'}>
                    <i className={`dot ${activePtz ? 'pulse' : 'muted'}`} />
                    {activePtz ? PTZ_ACTION_LABEL[activePtz] : '待机'}
                  </Badge>
                </div>
                <div className="tabs" role="tablist" aria-label="云台操控模式">
                  <button
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={ptzMode === 'hold'}
                    onClick={() => {
                      stopPtzImmediate(false)
                      setPtzMode('hold')
                    }}
                  >
                    长按连转（松手即停）
                  </button>
                  <button
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={ptzMode === 'step'}
                    onClick={() => {
                      stopPtzImmediate(false)
                      setPtzMode('step')
                    }}
                  >
                    步进微调
                  </button>
                </div>
              </div>

              <div className="row" style={{ gap: 14, alignItems: 'center' }}>
                <div className="ptz-pad" role="group" aria-label="云台方向控制">
                  <span />
                  {renderPtzButton('up', <ArrowUp style={{ width: 15, height: 15 }} />, '向上')}
                  <span />
                  {renderPtzButton('left', <ArrowLeft style={{ width: 15, height: 15 }} />, '向左')}
                  <button
                    type="button"
                    className="danger"
                    title="急停"
                    aria-label="云台急停"
                    onClick={() => stopPtzImmediate(true)}
                  >
                    <Square style={{ width: 12, height: 12 }} />
                  </button>
                  {renderPtzButton('right', <ArrowRight style={{ width: 15, height: 15 }} />, '向右')}
                  <span />
                  {renderPtzButton('down', <ArrowDown style={{ width: 15, height: 15 }} />, '向下')}
                  <span />
                </div>

                <div className="stack-sm" style={{ gap: 6 }}>
                  <button
                    type="button"
                    className={`btn-sm ${activePtz === 'zoom_in' ? 'primary' : ''}`}
                    title={ptzMode === 'hold' ? '按住变倍放大，松手即停' : '点击微调放大'}
                    onPointerDown={(e) => handlePtzPointerDown('zoom_in', e)}
                    onPointerUp={handlePtzRelease}
                    onPointerLeave={handlePtzRelease}
                    onPointerCancel={handlePtzRelease}
                    onClick={() => handlePtzStepClick('zoom_in')}
                  >
                    <ZoomIn style={{ width: 14, height: 14 }} />
                    放大
                  </button>
                  <button
                    type="button"
                    className={`btn-sm ${activePtz === 'zoom_out' ? 'primary' : ''}`}
                    title={ptzMode === 'hold' ? '按住变倍缩小，松手即停' : '点击微调缩小'}
                    onPointerDown={(e) => handlePtzPointerDown('zoom_out', e)}
                    onPointerUp={handlePtzRelease}
                    onPointerLeave={handlePtzRelease}
                    onPointerCancel={handlePtzRelease}
                    onClick={() => handlePtzStepClick('zoom_out')}
                  >
                    <ZoomOut style={{ width: 14, height: 14 }} />
                    缩小
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        <div className="stack-sm">
          <div className="row-between">
            <strong>实时检出目标 ({visible.length})</strong>
            {snapshot?.latency_ms !== undefined && (
              <Badge tone="success">{snapshot.latency_ms} ms</Badge>
            )}
          </div>
          <TargetInspectorList
            detections={visible}
            highlightedKey={highlightedKey}
            selectedKey={selectedKey}
            onHighlight={setHighlightedKey}
            onSelect={setSelectedKey}
            emptyText="等待目标检出…"
          />
        </div>
      </div>
    </Modal>
  )
}

export function Streams() {
  const { data, refresh, notice, confirm } = useConsole()
  const [tab, setTab] = useState<'live' | 'devices' | 'cluster' | 'events'>('live')
  const [item, edit] = useState<Stream | null>()
  const [roiStream, setRoiStream] = useState<Stream | null>(null)
  const [expandedId, setExpandedId] = useState<string>()
  const [sampleVideos, setSampleVideos] = useState<SampleVideo[]>(FALLBACK_SAMPLE_VIDEOS)

  // Live wall filters & multi-select
  const [streamQuery, setStreamQuery] = useState('')
  const [statusFilter, setStatusFilter] = useState<'all' | 'running' | 'stopped'>('all')
  const [modeFilter, setModeFilter] = useState<'all' | AnalysisMode>('all')
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [batchBusy, setBatchBusy] = useState(false)

  useEffect(() => {
    let active = true
    getSampleManifest().then((m) => {
      if (active && m.videos.length > 0) setSampleVideos(m.videos)
    })
    return () => {
      active = false
    }
  }, [])

  function openEditor(target: Stream | null) {
    edit(target)
  }

  const runningCount = useMemo(() => data.streams.filter((s) => s.running).length, [data.streams])

  const filteredStreams = useMemo(() => {
    const q = streamQuery.trim().toLowerCase()
    return data.streams.filter((s) => {
      if (statusFilter === 'running' && !s.running) return false
      if (statusFilter === 'stopped' && s.running) return false
      const effMode: AnalysisMode =
        s.analysis_mode ?? (s.detect_mode === 'zero_shot' ? 'large_only' : 'hybrid')
      if (modeFilter !== 'all' && effMode !== modeFilter) return false
      if (!q) return true
      const pluginText = (s.plugins ?? [])
        .map((p) => `${p.plugin} ${resolvePluginMeta(p.plugin).title}`)
        .join(' ')
      const algName = s.algorithm_id
        ? (data.algorithms.find((a) => a.id === s.algorithm_id)?.name ?? s.algorithm_id)
        : ''
      const pipeName = s.pipeline_id
        ? (data.pipelines.find((p) => p.id === s.pipeline_id)?.name ?? s.pipeline_id)
        : ''
      const hay = [
        s.name,
        s.id,
        s.url,
        s.region,
        s.engine,
        s.engine_config?.engine,
        pluginText,
        algName,
        pipeName,
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase()
      return hay.includes(q)
    })
  }, [data.streams, data.algorithms, data.pipelines, streamQuery, statusFilter, modeFilter])

  const pagedStreams = usePagination(filteredStreams, {
    defaultPageSize: 12,
    pageSizeOptions: [8, 12, 24, 48],
    resetDeps: [streamQuery, statusFilter, modeFilter],
  })

  // Clear stale selections when filters or streams change
  useEffect(() => {
    setSelectedIds([])
  }, [streamQuery, statusFilter, modeFilter, tab])

  const validSelectedIds = useMemo(() => {
    const exist = new Set(data.streams.map((s) => s.id))
    return selectedIds.filter((id) => exist.has(id))
  }, [selectedIds, data.streams])

  const pageIds = useMemo(() => pagedStreams.pageItems.map((s) => s.id), [pagedStreams.pageItems])
  const allPageSelected =
    pageIds.length > 0 && pageIds.every((id) => validSelectedIds.includes(id))

  function toggleSelect(id: string) {
    setSelectedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))
  }

  function toggleSelectPage() {
    if (allPageSelected) {
      setSelectedIds((prev) => prev.filter((id) => !pageIds.includes(id)))
    } else {
      setSelectedIds((prev) => Array.from(new Set([...prev, ...pageIds])))
    }
  }

  async function runBatchAction(action: 'start' | 'stop') {
    if (!validSelectedIds.length || batchBusy) return
    const selectedStreams = data.streams.filter((s) => validSelectedIds.includes(s.id))
    const targetStreams =
      action === 'start'
        ? selectedStreams.filter((s) => !s.running)
        : selectedStreams.filter((s) => s.running)

    if (!targetStreams.length) {
      notice(
        action === 'start' ? '所选视频流均已在运行中' : '所选视频流均已处于停止状态',
        'info',
      )
      return
    }

    const ok = await confirm({
      title: action === 'start' ? '确认批量启动视频流' : '确认批量停止视频流',
      message:
        action === 'start'
          ? `确定要批量启动选中的 ${targetStreams.length} 路视频流吗？`
          : `确定要批量停止选中的 ${targetStreams.length} 路运行中视频流吗？停止期间将中断对应点位监控与告警。`,
      impacts:
        targetStreams.length <= 5
          ? targetStreams.map((s) => `${s.name} (${s.id})`)
          : [
              ...targetStreams.slice(0, 4).map((s) => `${s.name} (${s.id})`),
              `以及其余 ${targetStreams.length - 4} 路视频流`,
            ],
      tone: action === 'stop' ? 'warning' : 'primary',
      confirmText: action === 'start' ? `启动 ${targetStreams.length} 路` : `停止 ${targetStreams.length} 路`,
    })
    if (!ok) return

    setBatchBusy(true)
    try {
      const res = await batchStreamAction(
        action,
        targetStreams.map((s) => s.id),
      )
      setSelectedIds([])
      refresh()
      notice(
        action === 'start'
          ? `已批量启动 ${res.affected} 路视频流`
          : `已批量停止 ${res.affected} 路视频流`,
        'success',
      )
    } catch (e) {
      notice(e instanceof Error ? e.message : '批量操作失败', 'error')
    } finally {
      setBatchBusy(false)
    }
  }

  const expandedStream = expandedId ? data.streams.find((s) => s.id === expandedId) : undefined

  return (
    <div className="stack">
      <PageHeader
        title="视频流"
        description="实时多路视频分析、ONVIF/GB28181 设备接入、ROI 防区与云台控制"
        status={
          <StatusDot
            tone={runningCount > 0 ? 'success' : 'neutral'}
            pulse={runningCount > 0}
            label={`${runningCount}/${data.streams.length} 路运行中`}
          />
        }
        primaryAction={
          tab === 'live' ? (
            <button type="button" className="primary btn-sm" onClick={() => openEditor(null)}>
              <Plus />
              新建视频流
            </button>
          ) : undefined
        }
        tabs={
          <div className="tabs" role="tablist">
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tab === 'live'}
              onClick={() => setTab('live')}
            >
              <Cctv />
              实时画面 ({runningCount}/{data.streams.length})
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tab === 'devices'}
              onClick={() => setTab('devices')}
            >
              <Radar />
              设备接入 (ONVIF / GB28181)
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tab === 'cluster'}
              onClick={() => setTab('cluster')}
            >
              <Layers />
              集群通道
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tab === 'events'}
              onClick={() => setTab('events')}
            >
              <Radio />
              事件 ({data.events.length})
            </button>
          </div>
        }
      />

      {tab === 'live' && data.streams.length > 0 && (
        <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
            <SearchInput
              value={streamQuery}
              onChange={setStreamQuery}
              placeholder="搜索名称 / ID / URL / 算法或插件…"
              style={{ minWidth: 220 }}
            />
            <select
              aria-label="按运行状态筛选"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as typeof statusFilter)}
              style={{ minHeight: 34, width: 'auto' }}
            >
              <option value="all">全部状态 ({data.streams.length})</option>
              <option value="running">运行中 ({runningCount})</option>
              <option value="stopped">已停止 ({data.streams.length - runningCount})</option>
            </select>
            <select
              aria-label="按分析模式筛选"
              value={modeFilter}
              onChange={(e) => setModeFilter(e.target.value as typeof modeFilter)}
              style={{ minHeight: 34, width: 'auto' }}
            >
              <option value="all">全部模式</option>
              <option value="small_only">仅小模型</option>
              <option value="hybrid">大小模型协同</option>
              <option value="large_only">仅大模型</option>
            </select>
          </div>

          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <label
              className="row"
              style={{ gap: 6, fontSize: 12.5, color: 'var(--ink-2)', cursor: 'pointer' }}
            >
              <input
                type="checkbox"
                checked={allPageSelected}
                onChange={toggleSelectPage}
                style={{ width: 15, height: 15 }}
              />
              <span>全选本页</span>
            </label>
            {validSelectedIds.length > 0 && (
              <>
                <Badge tone="info">已选 {validSelectedIds.length} 路</Badge>
                <button
                  type="button"
                  className="btn-sm primary"
                  disabled={batchBusy}
                  onClick={() => void runBatchAction('start')}
                >
                  <Play style={{ width: 11, height: 11 }} />
                  批量启动
                </button>
                <button
                  type="button"
                  className="btn-sm"
                  disabled={batchBusy}
                  onClick={() => void runBatchAction('stop')}
                >
                  <Square style={{ width: 11, height: 11 }} />
                  批量停止
                </button>
                <button
                  type="button"
                  className="btn-sm ghost"
                  onClick={() => setSelectedIds([])}
                >
                  取消选择
                </button>
              </>
            )}
          </div>
        </div>
      )}

      {tab === 'live' ? (
        !data.streams.length ? (
          <section className="surface">
            <Empty
              title="暂无视频流"
              action={
                <button type="button" className="primary btn-sm" onClick={() => openEditor(null)}>
                  <Plus />
                  新建视频流
                </button>
              }
            />
          </section>
        ) : !filteredStreams.length ? (
          <section className="surface">
            <Empty
              title="没有匹配的视频流"
              description="请调整搜索关键词、状态或分析模式筛选"
              action={
                <button
                  type="button"
                  className="btn-sm"
                  onClick={() => {
                    setStreamQuery('')
                    setStatusFilter('all')
                    setModeFilter('all')
                  }}
                >
                  重置筛选
                </button>
              }
            />
          </section>
        ) : (
          <div className="stream-grid">
            {pagedStreams.pageItems.map((s) => (
              <StreamCard
                key={s.id}
                stream={s}
                paused={expandedId === s.id}
                selected={validSelectedIds.includes(s.id)}
                onToggleSelect={toggleSelect}
                onEdit={(target) => openEditor(target)}
                onEditRoi={(target) => setRoiStream(target)}
                onExpand={(id) => setExpandedId(id)}
              />
            ))}
          </div>
        )
      ) : tab === 'devices' ? (
        <DevicesPanel onStreamsChanged={() => setTab('live')} />
      ) : tab === 'cluster' ? (
        <ClusterStreamsExplorer />
      ) : (
        <Logs />
      )}

      {tab === 'live' && (
        <Pagination
          page={pagedStreams.page}
          pageSize={pagedStreams.pageSize}
          total={pagedStreams.total}
          onPageChange={pagedStreams.setPage}
          onPageSizeChange={pagedStreams.setPageSize}
          pageSizeOptions={pagedStreams.pageSizeOptions}
          unit="路"
          label="视频流"
        />
      )}

      {expandedStream && (
        <ExpandedStreamModal stream={expandedStream} close={() => setExpandedId(undefined)} />
      )}

      {roiStream && (
        <RoiEditorModal
          stream={roiStream}
          onClose={() => setRoiStream(null)}
          onSave={async (patch) => {
            const wasRunning = Boolean(roiStream.running)
            if (wasRunning) {
              await request('streams/' + roiStream.id + '/stop', {})
            }
            await save('streams', {
              ...roiStream,
              running: false,
              roi: patch.roi ?? undefined,
              exclude_rois: patch.exclude_rois,
              tripwire: patch.tripwire,
            })
            if (wasRunning) {
              await request('streams/' + roiStream.id + '/start', {})
            }
            refresh()
            notice('区域规则已保存并生效', 'success')
          }}
        />
      )}

      {item !== undefined && (
        <StreamConfigModal
          item={item}
          sampleVideos={sampleVideos}
          onClose={() => edit(undefined)}
          onSaved={() => {
            refresh()
            edit(undefined)
          }}
        />
      )}
    </div>
  )
}
