import { useState } from 'react'
import {
  ArrowRight,
  Cctv,
  ChevronRight,
  Cpu,
  HardDrive,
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
import { request, save, type Log, type PipelineRunResult, type Stream, type Worker } from './api'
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
    return `算法 ${d.algorithm_id} 检出置信度 ${(d.score * 100).toFixed(1)}%`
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
    live === 'connected' ? '实时订阅中' : live === 'reconnecting' ? '重连中…' : '连接中…'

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
            查看全部事件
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
              placeholder="搜索事件类型、流程或内容"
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
                  <ChevronRight style={{ color: 'var(--muted)' }} />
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
  const onlineCount = data.nodes.filter(isWorkerOnline).length
  const totalDevices = data.nodes.reduce((sum, n) => sum + n.devices.length, 0)
  const uniquePlugins = [...new Set(data.nodes.flatMap((n) => n.plugins))]

  return (
    <div className="stack">
      <section className="kpi-strip">
        <div className="kpi-cell">
          <div className="kpi-label">
            <span>在线节点</span>
            <Server style={{ color: onlineCount > 0 ? '#059669' : '#d97706' }} />
          </div>
          <div className="kpi-value">
            {onlineCount} / {data.nodes.length}
          </div>
        </div>
        <div className="kpi-cell">
          <div className="kpi-label">
            <span>算力设备</span>
            <HardDrive style={{ color: '#1d4ed8' }} />
          </div>
          <div className="kpi-value">{totalDevices}</div>
        </div>
        <div className="kpi-cell">
          <div className="kpi-label">
            <span>已加载插件</span>
            <Cpu style={{ color: '#0d9488' }} />
          </div>
          <div className="kpi-value">{uniquePlugins.length}</div>
          {uniquePlugins.length > 0 && <div className="kpi-sub">{uniquePlugins.join('、')}</div>}
        </div>
        <div className="kpi-cell" style={{ alignContent: 'center' }}>
          <Action
            run={async () => {
              const r = await request<{ plugins: string[] }>('algorithms/reload', {})
              notice('已重载插件：' + (r.plugins.join('、') || '无'), 'success')
              refresh()
            }}
            disabled={onlineCount === 0}
          >
            <RefreshCcw />
            重载插件
          </Action>
        </div>
      </section>

      {!data.nodes.length ? (
        <section className="surface">
          <Empty title="暂无在线节点" description="启动 omni-worker 后自动上报" />
        </section>
      ) : (
        <div className="stack">
          {data.nodes.map((n: Worker) => {
            const isUp = isWorkerOnline(n)
            const loadPct = Math.min(100, Math.max(0, Math.round(n.load * 1000) / 10))
            const meterClass = loadPct > 85 ? 'danger' : loadPct > 65 ? 'warn' : 'ok'
            return (
              <section className="surface surface-tight" key={n.id}>
                <div className="surface-head">
                  <div className="row">
                    <span className={`tile ${isUp ? 'tile-emerald' : 'tile-amber'}`}>
                      <Server />
                    </span>
                    <div>
                      <div className="row" style={{ gap: 8 }}>
                        <h2>{n.id}</h2>
                        <Badge tone={isUp ? 'success' : 'danger'}>
                          <i className={`dot ${isUp ? '' : 'bad'}`} />
                          {isUp ? '在线可调度' : '离线 / 不可用'}
                        </Badge>
                      </div>
                      <small className="mono">
                        {n.url} · 最近心跳 {relativeTime(n.seen)}（{time(n.seen)}）
                      </small>
                    </div>
                  </div>
                  <div style={{ minWidth: 200 }}>
                    <div className="row-between" style={{ marginBottom: 4 }}>
                      <small>节点 CPU 负载</small>
                      <strong className="mono" style={{ fontSize: 12.5 }}>
                        {loadPct.toFixed(1)}%
                      </strong>
                    </div>
                    <div className="meter">
                      <div className={`meter-fill ${meterClass}`} style={{ width: `${loadPct}%` }} />
                    </div>
                  </div>
                </div>

                <div>
                  {n.devices.map((d, i) => (
                    <div className="list-row" key={i}>
                      <span className="tile">
                        <HardDrive />
                      </span>
                      <div className="grow">
                        <strong>{d.name}</strong>
                        <small>设备类型：{d.kind.toUpperCase()}</small>
                      </div>
                      <Badge tone={d.kind.toLowerCase().includes('cuda') ? 'indigo' : 'neutral'}>
                        {d.kind.toUpperCase()}
                      </Badge>
                      <span className="mono" style={{ fontSize: 13 }}>
                        可用显存 / 内存 {d.free_mb.toLocaleString()} MB
                      </span>
                    </div>
                  ))}
                  <div className="list-row" style={{ background: 'var(--bg-subtle)' }}>
                    <small style={{ fontWeight: 600, color: 'var(--ink-2)' }}>已加载插件：</small>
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

export function Streams() {
  const { data, refresh, notice } = useConsole()
  const [item, edit] = useState<Stream | null>()
  const [urlDraft, setUrlDraft] = useState('synthetic')

  function openEditor(target: Stream | null) {
    setUrlDraft(target?.url ?? 'synthetic')
    edit(target)
  }

  return (
    <div className="stack">
      <section className="surface surface-tight">
        <div className="surface-head">
          <div className="row">
            <h2>视频源 ({data.streams.length})</h2>
            <Badge tone="neutral">运行中 {data.streams.filter((s) => s.running).length}</Badge>
          </div>
          {data.streams.length > 0 && (
            <button type="button" className="primary btn-sm" onClick={() => openEditor(null)}>
              <Plus />
              新建视频流
            </button>
          )}
        </div>

        {!data.streams.length ? (
          <Empty
            title="暂无视频流"
            action={
              <button type="button" className="primary" onClick={() => openEditor(null)}>
                <Plus />
                新建视频流
              </button>
            }
          />
        ) : (
          <div>
            {data.streams.map((s) => {
              const algName = data.algorithms.find((a) => a.id === s.algorithm_id)?.name ?? s.algorithm_id
              const pipeName = data.pipelines.find((p) => p.id === s.pipeline_id)?.name ?? s.pipeline_id
              return (
                <div key={s.id} className="list-row">
                  <span className={`tile ${s.running ? 'tile-emerald' : ''}`}>
                    <Cctv />
                  </span>
                  <div className="grow">
                    <div className="row" style={{ gap: 8 }}>
                      <strong>{s.name}</strong>
                      <Badge tone={s.running ? 'success' : 'neutral'}>
                        <i className={`dot ${s.running ? 'pulse' : ''}`} style={s.running ? undefined : { background: '#94a3b8', boxShadow: 'none' }} />
                        {s.running ? '运行采样中' : '已停止'}
                      </Badge>
                      <span className="mono-pill">{s.url}</span>
                    </div>
                    <div className="list-meta">
                      <span className="chain-chip" style={{ background: '#f0f9ff', color: '#0284c7' }}>
                        <Cpu />
                        {algName}
                      </span>
                      <ArrowRight className="chain-sep" />
                      <a
                        href={'#pipelines/' + s.pipeline_id}
                        className="chain-chip"
                        style={{ background: '#eff6ff', color: '#1d4ed8' }}
                      >
                        <Workflow />
                        {pipeName}
                      </a>
                      <small>
                        {s.fps} FPS · 触发阈值 {s.threshold} · 冷却 {s.cooldown}s
                        {s.node_id ? ` · 节点 ${s.node_id}` : ''}
                      </small>
                    </div>
                  </div>
                  <div className="row">
                    <Action
                      size="sm"
                      variant={s.running ? 'default' : 'primary'}
                      run={async () => {
                        await request('streams/' + s.id + (s.running ? '/stop' : '/start'), {})
                        refresh()
                        notice(s.running ? `已停止视频流「${s.name}」` : `已启动视频流「${s.name}」`, 'success')
                      }}
                    >
                      {s.running ? <Square /> : <Play />}
                      {s.running ? '停止' : '启动'}
                    </Action>
                    <button
                      type="button"
                      className="btn-sm"
                      disabled={s.running}
                      title={s.running ? '请先停止视频流再编辑' : '编辑配置'}
                      onClick={() => openEditor(s)}
                    >
                      <Pencil />
                      编辑
                    </button>
                    <Delete
                      kind="streams"
                      item={s}
                      disabled={s.running}
                      title={s.running ? '请先停止视频流再删除' : '删除 ' + s.name}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </section>

      <Logs />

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
                <span>视频流地址</span>
                <button
                  type="button"
                  className="btn-sm ghost"
                  onClick={() => setUrlDraft('synthetic')}
                >
                  填入演示流 synthetic
                </button>
              </div>
              <input
                name="url"
                required
                value={urlDraft}
                onChange={(e) => setUrlDraft(e.target.value)}
                placeholder="rtsp://... 或 synthetic"
              />
            </label>
            <div className="pair">
              <label>
                <span>初筛触发算法</span>
                <select name="algorithm" required defaultValue={item?.algorithm_id ?? 'detector'}>
                  <Options items={data.algorithms} />
                </select>
              </label>
              <label>
                <span>达标后联动流程</span>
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
                <span>告警冷却时间（秒）</span>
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
                <span>帧差变化阈值 (0 为关闭)</span>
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
