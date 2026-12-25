import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  ArrowRight,
  Cctv,
  ChevronRight,
  Cpu,
  Gauge,
  HardDrive,
  Layers,
  Maximize2,
  Pencil,
  Pentagon,
  Play,
  Plus,
  Radar,
  Radio,
  RefreshCcw,
  Search,
  Server,
  Square,
  Workflow,
  Zap,
} from 'lucide-react'
import {
  controlDevicePtz,
  getClusterOverview,
  getSampleManifest,
  pingNode,
  request,
  save,
  streamMuxHub,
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
  Delete,
  Empty,
  eventLabel,
  Form,
  identity,
  Identity,
  isWorkerOnline,
  Json,
  Modal,
  Options,
  relativeTime,
  RunResultView,
  str,
  time,
  useConsole,
} from './ui'
import { ClusterScaleManager, ClusterStreamsExplorer } from './ClusterPanel'
import { DevicesPanel } from './DevicesPanel'
import { RoiEditorModal } from './RoiEditorModal'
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

export function Logs({ short = false }: { short?: boolean }) {
  const { data, live } = useConsole()
  const [filter, setFilter] = useState('')
  const [category, setCategory] = useState<'all' | 'alerts' | 'pipelines' | 'streams' | 'errors'>('all')

  const filtered = data.events.filter((e) => {
    if (category === 'alerts' && e.event !== 'alert.confirmed' && e.event !== 'alert.filtered')
      return false
    if (category === 'pipelines' && !e.event.startsWith('pipeline.')) return false
    if (category === 'streams' && e.event !== 'stream.triggered' && e.event !== 'algorithm.detected')
      return false
    if (category === 'errors' && !e.event.includes('failed')) return false
    if (!filter.trim()) return true
    const q = filter.toLowerCase()
    return (
      e.event.toLowerCase().includes(q) ||
      eventLabel(e.event).label.includes(filter) ||
      JSON.stringify(e.data).toLowerCase().includes(q)
    )
  })

  const paged = usePagination(filtered, {
    defaultPageSize: 20,
    pageSizeOptions: [20, 50, 100],
    resetDeps: [category, filter],
  })

  const list = short ? filtered.slice(0, 6) : paged.pageItems

  const liveLabel = live === 'connected' ? '实时' : live === 'reconnecting' ? '重连' : '连接中'

  return (
    <>
      <section className="surface surface-tight">
      <div className="surface-head">
        <div className="row">
          <h2>{short ? '实时事件' : `事件 (${data.events.length})`}</h2>
          <Badge tone={live === 'connected' ? 'success' : 'warning'}>
            <Radio />
            {liveLabel}
          </Badge>
        </div>
        {short && (
          <a href="#streams" style={{ fontSize: 12.5 }}>
            全部
            <ChevronRight />
          </a>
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
          <div className="search-box">
            <Search />
            <input
              type="search"
              placeholder="筛选事件"
              aria-label="筛选事件"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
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
              <details className="event-row" key={e.id}>
                <summary className="event-summary">
                  <Badge tone={meta.tone}>{meta.label}</Badge>
                  <span className="mono-pill">{e.event}</span>
                  <span
                    className="grow"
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
                    <RunResultView result={e.data as PipelineRunResult} />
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

export function Nodes() {
  const { data, refresh, notice } = useConsole()
  const [tab, setTab] = useState<'workers' | 'cluster'>('workers')
  const [overview, setOverview] = useState<ClusterOverview>()
  const [latencies, setLatencies] = useState<Record<string, number>>({})

  const loadOverview = useCallback(async () => {
    try {
      setOverview(await getClusterOverview())
    } catch {
      // ignore
    }
  }, [])

  const onlineWorkers = data.nodes.filter(isWorkerOnline).length
  const runningStreamCount = data.streams.filter((s) => s.running).length
  const pagedNodes = usePagination(data.nodes, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
  })

  useEffect(() => {
    void loadOverview()
  }, [loadOverview, data.nodes.length, onlineWorkers, data.streams.length, runningStreamCount])

  const totalOnline = overview?.online_nodes ?? onlineWorkers
  const runningStreams = overview?.streams.running_streams ?? data.streams.filter((s) => s.running).length
  const totalStreams = overview?.streams.total_streams ?? data.streams.length
  const aggregateFps = overview?.streams.aggregate_fps ?? 0
  const accelText =
    Object.entries(overview?.accelerators ?? {})
      .map(([k, v]) => `${k.toUpperCase()}×${v}`)
      .join(' · ') || 'CPU'

  return (
    <div className="stack">
      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">
            <span>在线节点</span>
            <Server />
          </div>
          <div className="kpi-value">{totalOnline}</div>
          <div className="kpi-sub">容量 {(overview?.total_capacity ?? 0).toLocaleString()} 路</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>运行中视频流</span>
            <Layers />
          </div>
          <div className="kpi-value">{runningStreams.toLocaleString()}</div>
          <div className="kpi-sub">共 {totalStreams.toLocaleString()} 路</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>聚合帧率</span>
            <Gauge />
          </div>
          <div className="kpi-value">{aggregateFps.toLocaleString()}</div>
          <div className="kpi-sub">FPS</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>算力分布</span>
            <Cpu />
          </div>
          <div className="kpi-value">{Object.keys(overview?.accelerators ?? {}).length || 1}</div>
          <div className="kpi-sub">{accelText}</div>
        </div>
      </section>

      <div className="row-between">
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

        <Action
          size="sm"
          run={async () => {
            const r = await request<{ plugins: string[] }>('algorithms/reload', {})
            notice('已重载：' + (r.plugins.join('、') || '无'), 'success')
            refresh()
          }}
          disabled={onlineWorkers === 0}
        >
          <RefreshCcw />
          重载插件
        </Action>
      </div>

      {tab === 'cluster' ? (
        <ClusterScaleManager overview={overview} onReload={loadOverview} />
      ) : !data.nodes.length ? (
        <section className="surface">
          <Empty title="暂无在线节点" />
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
                      <div className="row" style={{ gap: 6 }}>
                        <h2>{n.id}</h2>
                        <Badge tone={isUp ? 'success' : 'danger'}>
                          <i className={`dot ${isUp ? '' : 'bad'}`} />
                          {isUp ? '在线' : '离线'}
                        </Badge>
                        {latency !== undefined && <Badge tone="info">{latency} ms</Badge>}
                      </div>
                      <small className="mono">
                        {n.url} · {relativeTime(n.seen)}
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
                      <span className="mono" style={{ fontSize: 12.5 }}>
                        {d.free_mb.toLocaleString()} MB
                      </span>
                    </div>
                  ))}
                  {n.plugins.length > 0 && (
                    <div className="list-row" style={{ background: 'var(--surface-2)' }}>
                      <small style={{ fontWeight: 500 }}>插件</small>
                      <div className="row" style={{ gap: 6 }}>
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
        // Single-slot latest-frame buffer prevents queue buildup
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
  onExpand,
}: {
  stream: Stream
  snapshot?: StreamSnapshot
  large?: boolean
  paused?: boolean
  overlayOptions?: OverlayOptions
  highlightedKey?: string | null
  onExpand?: () => void
}) {
  const [size, setSize] = useState<{ w: number; h: number }>()
  const [hasFrame, setHasFrame] = useState(false)
  useEffect(() => {
    setSize(undefined)
    setHasFrame(false)
  }, [stream.id, stream.running])

  const handleFrameSize = useCallback((w: number, h: number) => {
    setSize((prev) => (prev?.w === w && prev?.h === h ? prev : { w, h }))
  }, [])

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

  return (
    <div className="stream-stage" style={large ? { aspectRatio: '16 / 9', borderRadius: 10 } : undefined}>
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
          {!hasFrame && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                display: 'grid',
                placeItems: 'center',
                pointerEvents: 'none',
              }}
            >
              <div style={{ textAlign: 'center', color: '#64748b', display: 'grid', gap: 6, justifyItems: 'center' }}>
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
              highlightedKey={highlightedKey}
              compact={!large}
            />
          )}
        </div>
      ) : (
        <div style={{ textAlign: 'center', color: '#64748b', display: 'grid', gap: 6, justifyItems: 'center' }}>
          <Cctv style={{ width: 24, height: 24, opacity: 0.6 }} />
          <small style={{ color: '#94a3b8' }}>已停止</small>
        </div>
      )}

      <div className="stream-hud-top">
        <span className="stream-hud-pill">
          <i className={`dot ${stream.running ? 'pulse' : 'muted'}`} />
          {stream.running ? 'LIVE' : 'OFF'}
        </span>
        {stream.running && snapshot && (
          <span className="stream-hud-pill mono">
            {snapshot.error
              ? snapshot.error
              : `人 ${personCount} · 物 ${objectCount}${videoFps > 0 ? ` · ${videoFps}${inferFps > 0 ? `/${inferFps}` : ''}fps` : ''}${snapshot.latency_ms ? ` · ${Math.round(snapshot.latency_ms)}ms` : ''}`}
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
  onEdit,
  onEditRoi,
  onExpand,
}: {
  stream: Stream
  paused?: boolean
  onEdit: (s: Stream) => void
  onEditRoi: (s: Stream) => void
  onExpand: (id: string) => void
}) {
  const { data, refresh, notice } = useConsole()
  const snapshot = useStreamDetections(stream.id, Boolean(stream.running) && !paused)

  const algName =
    stream.detect_mode === 'zero_shot'
      ? '零样本 VLM 巡检'
      : (data.algorithms.find((a) => a.id === stream.algorithm_id)?.name ?? stream.algorithm_id)
  const pipeName = data.pipelines.find((p) => p.id === stream.pipeline_id)?.name ?? stream.pipeline_id
  const metaTitle = `${stream.url} · 采样 ${stream.fps} FPS · 阈值 ${stream.threshold} · 冷却 ${stream.cooldown}s`

  return (
    <article className="stream-card">
      <StreamStage
        stream={stream}
        snapshot={snapshot}
        paused={paused}
        onExpand={() => onExpand(stream.id)}
      />
      <div className="stream-card-body">
        <div className="stream-card-row1">
          <div className="stream-card-ident" title={metaTitle}>
            <h3 className="stream-card-title">{stream.name}</h3>
            {(stream.protocol === 'onvif' || stream.url.startsWith('onvif://')) && (
              <Badge tone="indigo">ONVIF</Badge>
            )}
            {(stream.protocol === 'gb28181' || stream.url.startsWith('gb28181://')) && (
              <Badge tone="info">GB28181</Badge>
            )}
          </div>
          <div className="stream-card-actions">
            <Action
              size="sm"
              variant={stream.running ? 'default' : 'primary'}
              run={async () => {
                await request('streams/' + stream.id + (stream.running ? '/stop' : '/start'), {})
                refresh()
                notice(stream.running ? `已停止「${stream.name}」` : `已启动「${stream.name}」`, 'success')
              }}
            >
              {stream.running ? <Square style={{ width: 11, height: 11 }} /> : <Play style={{ width: 11, height: 11 }} />}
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
              disabled={stream.running}
              title={stream.running ? '需先停止' : '编辑'}
              aria-label={`编辑 ${stream.name}`}
              onClick={() => onEdit(stream)}
            >
              <Pencil />
            </button>
            <Delete
              kind="streams"
              item={stream}
              disabled={stream.running}
              title={stream.running ? '需先停止' : '删除'}
            />
          </div>
        </div>

        <div className="stream-card-row2">
          <div className="stream-chain-inline">
            <span className="chain-chip" title={algName}>
              <Cpu />
              <span className="chain-label">{algName}</span>
            </span>
            <ArrowRight className="chain-sep" />
            <a
              href={'#pipelines/' + stream.pipeline_id}
              className="chain-chip chain-link"
              title={`跳转流程：${pipeName}`}
            >
              <Workflow />
              <span className="chain-label">{pipeName}</span>
            </a>
          </div>
          <span className="stream-spec-inline" title={metaTitle}>
            {stream.fps}fps · {stream.threshold}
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

  async function sendPtz(
    action: 'up' | 'down' | 'left' | 'right' | 'zoom_in' | 'zoom_out' | 'stop',
  ) {
    if (!stream.device_id) return
    try {
      await controlDevicePtz(stream.device_id, {
        action,
        channel_id: stream.channel_id,
        profile_token: stream.channel_id,
      })
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    }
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

  return (
    <Modal
      title={stream.name}
      subtitle={`${stream.url} · ${stream.fps} FPS`}
      size="lg"
      close={close}
    >
      <div className="stack-sm">
        <StreamStage
          stream={stream}
          snapshot={snapshot}
          large
          overlayOptions={overlayOpts}
          highlightedKey={highlightedKey}
        />
        <OverlayControls options={overlayOpts} onChange={setOverlayOpts} />
        {stream.device_id && (
          <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
            <small>云台控制 (PTZ)</small>
            <div className="row" style={{ gap: 4 }}>
              {(
                [
                  ['left', '←'],
                  ['up', '↑'],
                  ['down', '↓'],
                  ['right', '→'],
                  ['zoom_in', '放大'],
                  ['zoom_out', '缩小'],
                  ['stop', '停止'],
                ] as const
              ).map(([act, label]) => (
                <button
                  key={act}
                  type="button"
                  className="btn-sm"
                  onClick={() => void sendPtz(act)}
                >
                  {label}
                </button>
              ))}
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
            onHighlight={setHighlightedKey}
            emptyText="等待目标检出…"
          />
        </div>
      </div>
    </Modal>
  )
}

export function Streams() {
  const { data, refresh, notice } = useConsole()
  const [tab, setTab] = useState<'live' | 'devices' | 'cluster' | 'events'>('live')
  const [item, edit] = useState<Stream | null>()
  const [roiStream, setRoiStream] = useState<Stream | null>(null)
  const [urlDraft, setUrlDraft] = useState('synthetic')
  const [detectModeDraft, setDetectModeDraft] = useState<'small_model' | 'zero_shot'>('small_model')
  const [expandedId, setExpandedId] = useState<string>()
  const [sampleVideos, setSampleVideos] = useState<SampleVideo[]>(FALLBACK_SAMPLE_VIDEOS)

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
    setUrlDraft(target?.url ?? 'synthetic')
    setDetectModeDraft(target?.detect_mode === 'zero_shot' ? 'zero_shot' : 'small_model')
    edit(target)
  }

  const runningCount = data.streams.filter((s) => s.running).length
  const expandedStream = expandedId ? data.streams.find((s) => s.id === expandedId) : undefined
  const pagedStreams = usePagination(data.streams, {
    defaultPageSize: 12,
    pageSizeOptions: [8, 12, 24, 48],
  })

  return (
    <div className="stack">
      <div className="row-between">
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

        <button type="button" className="primary btn-sm" onClick={() => openEditor(null)}>
          <Plus />
          新建视频流
        </button>
      </div>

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
        ) : (
          <div className="stream-grid">
            {pagedStreams.pageItems.map((s) => (
              <StreamCard
                key={s.id}
                stream={s}
                paused={expandedId === s.id}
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
        <Modal title={item ? '编辑视频流' : '新建视频流'} close={() => edit(undefined)}>
          <Form
            label="保存"
            cancel={() => edit(undefined)}
            submit={async (f) => {
              const schedStart = str(f, 'sched_start')
              const schedEnd = str(f, 'sched_end')
              const schedule =
                schedStart && schedEnd
                  ? [{ days: [1, 2, 3, 4, 5, 6, 7], start: schedStart, end: schedEnd }]
                  : []
              await save('streams', {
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
                      classes: item.classes,
                      tenant: item.tenant,
                    }
                  : {}),
                ...identity(f, data.streams, item ?? undefined),
                url: str(f, 'url'),
                detect_mode: detectModeDraft,
                zero_shot_prompt:
                  detectModeDraft === 'zero_shot' ? str(f, 'zero_shot_prompt') : undefined,
                algorithm_id: detectModeDraft === 'zero_shot' ? '' : str(f, 'algorithm'),
                pipeline_id: str(f, 'pipeline'),
                fps: Number(f.get('fps')),
                cooldown: Number(f.get('cooldown')),
                diff: Number(f.get('diff')),
                threshold: Number(f.get('threshold')),
                min_dwell_sec: Number(f.get('min_dwell_sec') || 0),
                schedule,
              })
              refresh()
              edit(undefined)
              notice('已保存', 'success')
            }}
          >
            <Identity item={item ?? undefined} idPlaceholder="gate-cam-01" />
            <label>
              <span>分析模式</span>
              <select
                value={detectModeDraft}
                onChange={(e) =>
                  setDetectModeDraft(e.target.value as 'small_model' | 'zero_shot')
                }
              >
                <option value="small_model">大小模型协同（高速小模型初筛 + VLM 复核）</option>
                <option value="zero_shot">零样本自然语言巡检（无需小模型，定时/帧差直达 VLM）</option>
              </select>
            </label>
            <label>
              <div className="row-between">
                <span>视频流地址</span>
                <div className="row" style={{ gap: 4 }}>
                  {sampleVideos.map((v) => (
                    <button
                      key={v.id}
                      type="button"
                      className="btn-sm ghost"
                      onClick={() => setUrlDraft(v.url)}
                    >
                      {v.name}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="btn-sm ghost"
                    onClick={() => setUrlDraft('synthetic')}
                  >
                    synthetic
                  </button>
                </div>
              </div>
              <input
                name="url"
                required
                value={urlDraft}
                onChange={(e) => setUrlDraft(e.target.value)}
                placeholder="rtsp://...、onvif://...、gb28181://... 或 sample://..."
              />
            </label>
            {detectModeDraft === 'zero_shot' && (
              <label>
                <span>零样本自然语言检测规则</span>
                <input
                  name="zero_shot_prompt"
                  defaultValue={
                    item?.zero_shot_prompt ??
                    '检查画面是否存在消防通道堵塞、违规堆放或异常人员聚集'
                  }
                  placeholder="输入自然语言规则，直接由 VLM 巡检判定"
                />
              </label>
            )}
            <div className="pair">
              {detectModeDraft !== 'zero_shot' && (
                <label>
                  <span>检测算法</span>
                  <select name="algorithm" required defaultValue={item?.algorithm_id ?? 'detector'}>
                    <Options items={data.algorithms} />
                  </select>
                </label>
              )}
              <label>
                <span>联动流程</span>
                <select
                  name="pipeline"
                  required
                  defaultValue={
                    item?.pipeline_id ??
                    (detectModeDraft === 'zero_shot' ? 'zero_shot_patrol' : 'tiered_triage')
                  }
                >
                  <Options items={data.pipelines} />
                </select>
              </label>
              <label>
                <span>FPS</span>
                <input
                  name="fps"
                  type="number"
                  min=".01"
                  max="120"
                  step="any"
                  defaultValue={item?.fps ?? 2}
                  required
                />
              </label>
              <label>
                <span>冷却（秒）</span>
                <input
                  name="cooldown"
                  type="number"
                  min="0"
                  step="any"
                  defaultValue={item?.cooldown ?? 15}
                  required
                />
              </label>
              <label>
                <span>触发阈值</span>
                <input
                  name="threshold"
                  type="number"
                  min="0"
                  max="1"
                  step="any"
                  defaultValue={item?.threshold ?? 0.35}
                  required
                />
              </label>
              <label>
                <span>帧差阈值</span>
                <input
                  name="diff"
                  type="number"
                  min="0"
                  max="1"
                  step="any"
                  defaultValue={item?.diff ?? 0.02}
                />
              </label>
              <label>
                <span>最短停留触发（秒）</span>
                <input
                  name="min_dwell_sec"
                  type="number"
                  min="0"
                  step="0.5"
                  defaultValue={item?.min_dwell_sec ?? 0}
                />
              </label>
              <label>
                <span>布防开始时间（留空全天）</span>
                <input
                  name="sched_start"
                  type="time"
                  defaultValue={item?.schedule?.[0]?.start ?? ''}
                />
              </label>
              <label>
                <span>布防结束时间（支持跨夜）</span>
                <input
                  name="sched_end"
                  type="time"
                  defaultValue={item?.schedule?.[0]?.end ?? ''}
                />
              </label>
            </div>
          </Form>
        </Modal>
      )}
    </div>
  )
}
