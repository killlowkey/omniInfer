import { useEffect, useState } from 'react'
import {
  Activity,
  ArrowRight,
  Cctv,
  ChevronRight,
  Cpu,
  HardDrive,
  Maximize2,
  Pencil,
  Play,
  Plus,
  Radio,
  RefreshCcw,
  Search,
  Server,
  Square,
  Workflow,
} from 'lucide-react'
import {
  getStreamSnapshot,
  pingNode,
  request,
  save,
  type Log,
  type PipelineRunResult,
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

export const online = isWorkerOnline

function summarizeEvent(e: Log, pipelines: { id: string; name: string }[]): string {
  const d = e.data
  if (typeof d.error === 'string' && d.error) return `错误：${d.error}`
  if (typeof d.answer === 'string' && d.answer) return d.answer.slice(0, 90)
  if (typeof d.description === 'string' && d.description) return d.description.slice(0, 90)
  if (typeof d.pipeline_id === 'string') {
    const pname = pipelines.find((p) => p.id === d.pipeline_id)?.name ?? d.pipeline_id
    if (typeof d.score === 'number') {
      return `流程 ${pname} · 置信度 ${(d.score * 100).toFixed(1)}%`
    }
    return `流程 ${pname}`
  }
  if (typeof d.algorithm_id === 'string' && typeof d.score === 'number') {
    return `算法 ${d.algorithm_id} 检出 ${(d.score * 100).toFixed(1)}%`
  }
  return ''
}

export function Logs({ short = false }: { short?: boolean }) {
  const { data, live } = useConsole()
  const [filter, setFilter] = useState('')
  const [category, setCategory] = useState<'all' | 'alerts' | 'pipelines' | 'streams' | 'errors'>('all')

  const list = data.events
    .filter((e) => {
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
    .slice(0, short ? 6 : 120)

  const liveLabel =
    live === 'connected' ? '实时推送中' : live === 'reconnecting' ? '重连中' : '连接中'

  return (
    <section className="surface surface-tight">
      <div className="surface-head">
        <div className="row">
          <h2>{short ? '实时事件流' : `告警与运行事件 (${data.events.length})`}</h2>
          <Badge tone={live === 'connected' ? 'success' : 'warning'}>
            <Radio />
            {liveLabel}
          </Badge>
        </div>
        {short && (
          <a href="#streams" style={{ fontSize: 13 }}>
            全部事件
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
                ['alerts', '告警研判'],
                ['pipelines', '流程结果'],
                ['streams', '视频触发'],
                ['errors', '异常失败'],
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
              placeholder="搜索事件类型或内容"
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
                      fontSize: 13,
                      color: 'var(--ink-2)',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {summary}
                  </span>
                  <small title={time(e.created)}>{relativeTime(e.created)}</small>
                  <ChevronRight style={{ color: 'var(--tertiary)' }} />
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
  )
}

export function Nodes() {
  const { data, refresh, notice } = useConsole()
  const [latencies, setLatencies] = useState<Record<string, number>>({})
  const onlineCount = data.nodes.filter(isWorkerOnline).length
  const totalDevices = data.nodes.reduce((sum, n) => sum + n.devices.length, 0)
  const uniquePlugins = [...new Set(data.nodes.flatMap((n) => n.plugins))]

  return (
    <div className="stack">
      <ClusterScaleManager />
      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">
            <span>在线节点</span>
            <Server />
          </div>
          <div className="kpi-value">
            {onlineCount} / {data.nodes.length}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>算力设备</span>
            <HardDrive />
          </div>
          <div className="kpi-value">{totalDevices}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>已加载插件</span>
            <Cpu />
          </div>
          <div className="kpi-value">{uniquePlugins.length}</div>
          {uniquePlugins.length > 0 && <div className="kpi-sub">{uniquePlugins.join('、')}</div>}
        </div>
        <div className="kpi-card" style={{ alignContent: 'center' }}>
          <Action
            variant="primary"
            run={async () => {
              const r = await request<{ plugins: string[] }>('algorithms/reload', {})
              notice('已重载插件：' + (r.plugins.join('、') || '无'), 'success')
              refresh()
            }}
            disabled={onlineCount === 0}
          >
            <RefreshCcw />
            重载全部插件
          </Action>
        </div>
      </section>

      {!data.nodes.length ? (
        <section className="surface">
          <Empty title="暂无在线节点" description="运行 make run 或启动 omni-worker 后自动注册" />
        </section>
      ) : (
        <div className="stack">
          {data.nodes.map((n: Worker) => {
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
                      <div className="row" style={{ gap: 8 }}>
                        <h2>{n.id}</h2>
                        <Badge tone={isUp ? 'success' : 'danger'}>
                          <i className={`dot ${isUp ? '' : 'bad'}`} />
                          {isUp ? '在线' : '离线'}
                        </Badge>
                        {latency !== undefined && <Badge tone="info">{latency} ms</Badge>}
                      </div>
                      <small className="mono">
                        {n.url} · 心跳 {relativeTime(n.seen)}
                      </small>
                    </div>
                  </div>
                  <div className="row" style={{ gap: 16 }}>
                    <div style={{ minWidth: 168 }}>
                      <div className="row-between" style={{ marginBottom: 4 }}>
                        <small>CPU 负载</small>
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
                        notice(`节点 ${n.id} 响应正常（${res.latency_ms} ms）`, 'success')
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
                        <small>设备类型 {d.kind.toUpperCase()}</small>
                      </div>
                      <Badge tone={d.kind.toLowerCase().includes('cuda') ? 'indigo' : 'neutral'}>
                        {d.kind.toUpperCase()}
                      </Badge>
                      <span className="mono" style={{ fontSize: 13 }}>
                        可用 {d.free_mb.toLocaleString()} MB
                      </span>
                    </div>
                  ))}
                  <div className="list-row" style={{ background: 'var(--surface-2)' }}>
                    <small style={{ fontWeight: 600, color: 'var(--ink-2)' }}>已加载插件</small>
                    {n.plugins.length ? (
                      <div className="row">
                        {n.plugins.map((p) => (
                          <Badge key={p} tone="info">
                            {p}
                          </Badge>
                        ))}
                      </div>
                    ) : (
                      <small>未发现自定义插件</small>
                    )}
                  </div>
                </div>
              </section>
            )
          })}
        </div>
      )}
    </div>
  )
}

function StreamStage({
  stream,
  snapshot,
  large = false,
}: {
  stream: Stream
  snapshot?: StreamSnapshot
  large?: boolean
}) {
  const [size, setSize] = useState<{ w: number; h: number }>()
  const imgUrl = snapshot?.image ? `data:image/jpeg;base64,${snapshot.image}` : undefined
  const detections = snapshot?.detections ?? []

  return (
    <div className="stream-stage" style={large ? { aspectRatio: '16 / 9', borderRadius: 14 } : undefined}>
      {imgUrl ? (
        <div
          className="stream-frame-box"
          style={
            size
              ? {
                  aspectRatio: `${size.w} / ${size.h}`,
                  ...(size.w / size.h >= (large ? 16 / 9 : 16 / 10)
                    ? { width: '100%' }
                    : { height: '100%' }),
                }
              : { width: '100%', height: '100%' }
          }
        >
          <img
            src={imgUrl}
            alt={stream.name}
            onLoad={(e) =>
              setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })
            }
          />
          {size &&
            detections.map((d, idx) => {
              if (!d.box || d.box.length < 4) return null
              const [x1, y1, x2, y2] = d.box
              const left = Math.max(0, Math.min(100, (x1 / size.w) * 100))
              const top = Math.max(0, Math.min(100, (y1 / size.h) * 100))
              const width = Math.max(1.5, Math.min(100 - left, ((x2 - x1) / size.w) * 100))
              const height = Math.max(1.5, Math.min(100 - top, ((y2 - y1) / size.h) * 100))
              return (
                <div
                  key={idx}
                  className="detect-box"
                  style={{ left: `${left}%`, top: `${top}%`, width: `${width}%`, height: `${height}%` }}
                >
                  <span>
                    {d.label ?? 'target'} {d.score !== undefined ? `${(d.score * 100).toFixed(0)}%` : ''}
                  </span>
                </div>
              )
            })}
        </div>
      ) : (
        <div style={{ textAlign: 'center', color: '#8e8e93', display: 'grid', gap: 6, justifyItems: 'center' }}>
          <Cctv style={{ width: 26, height: 26, opacity: 0.6 }} />
          <small style={{ color: '#8e8e93' }}>
            {stream.running ? '正在等待首帧画面…' : '视频流未启动'}
          </small>
        </div>
      )}

      <div className="stream-hud-top">
        <span className="stream-hud-pill">
          <i className={`dot ${stream.running ? 'pulse' : 'muted'}`} />
          {stream.running ? 'LIVE' : '已停止'}
        </span>
        {stream.running && snapshot && (
          <span className="stream-hud-pill mono">
            {snapshot.error
              ? `异常 ${snapshot.error}`
              : `帧 ${snapshot.frames_sampled ?? 0} · 触发 ${snapshot.triggers ?? 0}`}
          </span>
        )}
      </div>
    </div>
  )
}

function StreamCard({
  stream,
  onEdit,
  onExpand,
}: {
  stream: Stream
  onEdit: (s: Stream) => void
  onExpand: (s: Stream, snap?: StreamSnapshot) => void
}) {
  const { data, refresh, notice } = useConsole()
  const [snapshot, setSnapshot] = useState<StreamSnapshot>()

  useEffect(() => {
    if (!stream.running) {
      setSnapshot(undefined)
      return
    }
    const ctrl = new AbortController()
    const pull = async () => {
      try {
        const snap = await getStreamSnapshot(stream.id, ctrl.signal)
        if (!ctrl.signal.aborted) setSnapshot(snap)
      } catch {
        // ignore transient poll errors
      }
    }
    void pull()
    const timer = window.setInterval(() => {
      if (!document.hidden) void pull()
    }, 1200)
    return () => {
      ctrl.abort()
      clearInterval(timer)
    }
  }, [stream.id, stream.running])

  const algName = data.algorithms.find((a) => a.id === stream.algorithm_id)?.name ?? stream.algorithm_id
  const pipeName = data.pipelines.find((p) => p.id === stream.pipeline_id)?.name ?? stream.pipeline_id

  return (
    <article className="stream-card">
      <StreamStage stream={stream} snapshot={snapshot} />
      <div className="stream-card-body">
        <div className="row-between">
          <div>
            <div className="row" style={{ gap: 8 }}>
              <strong>{stream.name}</strong>
              <span className="mono-pill">{stream.url}</span>
            </div>
            <small style={{ marginTop: 2 }}>
              {stream.fps} FPS · 阈值 {stream.threshold} · 冷却 {stream.cooldown}s
              {stream.node_id ? ` · ${stream.node_id}` : ''}
            </small>
          </div>
          {stream.running && (
            <button
              type="button"
              className="icon-btn btn-sm"
              title="放大画面"
              aria-label="放大画面"
              onClick={() => onExpand(stream, snapshot)}
            >
              <Maximize2 />
            </button>
          )}
        </div>

        <div className="row" style={{ gap: 6 }}>
          <span className="chain-chip">
            <Cpu />
            {algName}
          </span>
          <ArrowRight className="chain-sep" />
          <a href={'#pipelines/' + stream.pipeline_id} className="chain-chip">
            <Workflow />
            {pipeName}
          </a>
        </div>

        <div className="row-between" style={{ paddingTop: 6, borderTop: '1px solid var(--sep)' }}>
          <Action
            size="sm"
            variant={stream.running ? 'default' : 'primary'}
            run={async () => {
              await request('streams/' + stream.id + (stream.running ? '/stop' : '/start'), {})
              refresh()
              notice(
                stream.running ? `已停止「${stream.name}」` : `已启动「${stream.name}」`,
                'success',
              )
            }}
          >
            {stream.running ? <Square style={{ width: 12, height: 12 }} /> : <Play style={{ width: 12, height: 12 }} />}
            {stream.running ? '停止采样' : '启动采样'}
          </Action>
          <div className="row">
            <button
              type="button"
              className="btn-sm ghost"
              disabled={stream.running}
              title={stream.running ? '请先停止再编辑' : '编辑'}
              onClick={() => onEdit(stream)}
            >
              <Pencil />
              编辑
            </button>
            <Delete
              kind="streams"
              item={stream}
              disabled={stream.running}
              title={stream.running ? '请先停止再删除' : '删除 ' + stream.name}
            />
          </div>
        </div>
      </div>
    </article>
  )
}

export function Streams() {
  const { data, refresh, notice } = useConsole()
  const [item, edit] = useState<Stream | null>()
  const [urlDraft, setUrlDraft] = useState('synthetic')
  const [expanded, setExpanded] = useState<{ stream: Stream; snapshot?: StreamSnapshot }>()

  function openEditor(target: Stream | null) {
    setUrlDraft(target?.url ?? 'synthetic')
    edit(target)
  }

  return (
    <div className="stack">
      <div className="row-between">
        <div className="row">
          <h2>视频源 ({data.streams.length})</h2>
          <Badge tone={data.streams.some((s) => s.running) ? 'success' : 'neutral'}>
            运行中 {data.streams.filter((s) => s.running).length}
          </Badge>
        </div>
        <button type="button" className="primary pill btn-sm" onClick={() => openEditor(null)}>
          <Plus />
          新建视频流
        </button>
      </div>

      {!data.streams.length ? (
        <section className="surface">
          <Empty
            title="暂无视频流"
            description="使用 synthetic 演示流或 RTSP 地址即可实时预览检测框与告警联动"
            action={
              <button type="button" className="primary pill" onClick={() => openEditor(null)}>
                <Plus />
                新建视频流
              </button>
            }
          />
        </section>
      ) : (
        <div className="stream-grid">
          {data.streams.map((s) => (
            <StreamCard
              key={s.id}
              stream={s}
              onEdit={(target) => openEditor(target)}
              onExpand={(stream, snapshot) => setExpanded({ stream, snapshot })}
            />
          ))}
        </div>
      )}

      <ClusterStreamsExplorer />

      <Logs />

      {expanded && (
        <Modal
          title={expanded.stream.name}
          subtitle={`${expanded.stream.url} · ${expanded.stream.fps} FPS`}
          size="lg"
          close={() => setExpanded(undefined)}
        >
          <StreamStage stream={expanded.stream} snapshot={expanded.snapshot} large />
        </Modal>
      )}

      {item !== undefined && (
        <Modal title={item ? '编辑视频流' : '新建视频流'} close={() => edit(undefined)}>
          <Form
            label="保存视频流"
            cancel={() => edit(undefined)}
            submit={async (f) => {
              await save('streams', {
                ...identity(f, data.streams, item ?? undefined),
                url: str(f, 'url'),
                algorithm_id: str(f, 'algorithm'),
                pipeline_id: str(f, 'pipeline'),
                fps: Number(f.get('fps')),
                cooldown: Number(f.get('cooldown')),
                diff: Number(f.get('diff')),
                threshold: Number(f.get('threshold')),
              })
              refresh()
              edit(undefined)
              notice('视频流配置已保存', 'success')
            }}
          >
            <Identity item={item ?? undefined} idPlaceholder="如：gate-cam-01" />
            <label>
              <div className="row-between">
                <span>视频流地址（支持 RTSP / GB28181 / 内置真实样本流）</span>
                <div className="row" style={{ gap: 4 }}>
                  <button
                    type="button"
                    className="btn-sm ghost"
                    onClick={() => setUrlDraft('sample://cctv_pedestrians.mp4')}
                  >
                    园区安防流
                  </button>
                  <button
                    type="button"
                    className="btn-sm ghost"
                    onClick={() => setUrlDraft('sample://worker_safety.mp4')}
                  >
                    车间作业流
                  </button>
                  <button
                    type="button"
                    className="btn-sm ghost"
                    onClick={() => setUrlDraft('sample://factory_conveyor.mp4')}
                  >
                    产线质检流
                  </button>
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
                placeholder="rtsp://... 或 sample://cctv_pedestrians.mp4 或 synthetic"
              />
            </label>
            <div className="pair">
              <label>
                <span>初筛算法</span>
                <select name="algorithm" required defaultValue={item?.algorithm_id ?? 'detector'}>
                  <Options items={data.algorithms} />
                </select>
              </label>
              <label>
                <span>联动流程</span>
                <select name="pipeline" required defaultValue={item?.pipeline_id ?? 'security'}>
                  <Options items={data.pipelines} />
                </select>
              </label>
              <label>
                <span>采样频率 (FPS)</span>
                <input
                  name="fps"
                  type="number"
                  min=".01"
                  max="120"
                  step="any"
                  defaultValue={item?.fps ?? 1}
                  required
                />
              </label>
              <label>
                <span>告警冷却（秒）</span>
                <input
                  name="cooldown"
                  type="number"
                  min="0"
                  step="any"
                  defaultValue={item?.cooldown ?? 10}
                  required
                />
              </label>
              <label>
                <span>检测触发阈值 (0~1)</span>
                <input
                  name="threshold"
                  type="number"
                  min="0"
                  max="1"
                  step="any"
                  defaultValue={item?.threshold ?? 0.5}
                  required
                />
              </label>
              <label>
                <span>帧差变化阈值 (0 关闭)</span>
                <input
                  name="diff"
                  type="number"
                  min="0"
                  max="1"
                  step="any"
                  defaultValue={item?.diff ?? 0}
                />
              </label>
            </div>
          </Form>
        </Modal>
      )}
    </div>
  )
}
