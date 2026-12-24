import { useEffect, useMemo, useState } from 'react'
import {
  Activity,
  BookOpen,
  ChevronRight,
  Cpu,
  Eye,
  Layers,
  PackageCheck,
  Play,
  ScanLine,
  Server,
  ShieldCheck,
  Workflow,
} from 'lucide-react'
import {
  getClusterOverview,
  request,
  type ClusterOverview,
  type Pipeline,
  type PipelineRunResult,
  type RunRecord,
} from './api'
import {
  Badge,
  Drawer,
  Empty,
  Form,
  isWorkerOnline,
  readImage,
  relativeTime,
  RunResultView,
  STEP_META,
  str,
  time,
  Upload,
  useConsole,
} from './ui'
import { Logs } from './Operations'

function QuickRunDrawer({ pipeline, close }: { pipeline: Pipeline; close: () => void }) {
  const { refresh, notice } = useConsole()
  const [result, setResult] = useState<PipelineRunResult>()
  const [preview, setPreview] = useState<string>()
  const needsImage = pipeline.nodes.some((n) => ['algorithm', 'roi_crop', 'vlm_analyze'].includes(n.type))
  const defaultQuery =
    pipeline.id === 'quality'
      ? '产线检测到表面划痕缺陷，应如何分级处理？'
      : pipeline.id === 'qa'
        ? '发现烟火或人员入侵时如何按规范处置？'
        : '监控区域发现疑似人员入侵，请复核并给出处置建议。'

  return (
    <Drawer title={`试跑 · ${pipeline.name}`} subtitle={pipeline.id} close={close}>
      <Form
        label="执行流程"
        cancel={close}
        submit={async (f) => {
          setResult(undefined)
          const out = await request<PipelineRunResult>('pipelines/' + pipeline.id + '/run', {
            query: str(f, 'query'),
            image: await readImage(f),
          })
          setResult(out)
          refresh()
          notice('流程执行完成', 'success')
        }}
      >
        <label>
          <span>输入内容</span>
          <textarea name="query" defaultValue={defaultQuery} />
        </label>
        {needsImage && <Upload label="输入图片" onPreview={setPreview} />}
      </Form>
      {result && <RunResultView result={result} previewUrl={preview} />}
    </Drawer>
  )
}

export default function Overview() {
  const { data } = useConsole()
  const [runningPipeline, setRunningPipeline] = useState<Pipeline>()
  const [inspectRun, setInspectRun] = useState<RunRecord>()
  const [cluster, setCluster] = useState<ClusterOverview>()

  useEffect(() => {
    const ctrl = new AbortController()
    getClusterOverview(ctrl.signal)
      .then(setCluster)
      .catch(() => {})
    return () => ctrl.abort()
  }, [data.nodes.length, data.streams.length])

  const m = data.metrics
  const chatCalls = m.chat ?? 0
  const embedCalls = m.embedding ?? 0
  const algoCalls = m.algorithm ?? 0
  const totalCalls = chatCalls + embedCalls + algoCalls

  const onlineNodes = cluster?.online_nodes ?? data.nodes.filter(isWorkerOnline).length
  const totalStreams = cluster?.streams.total_streams ?? data.streams.length
  const runningStreams = cluster?.streams.running_streams ?? data.streams.filter((s) => s.running).length
  const aggregateFps = cluster?.streams.aggregate_fps ?? 0
  const delivered = m.delivered ?? 0
  const failed = m.failed ?? 0
  const deliveryTotal = delivered + failed
  const deliveryRate = deliveryTotal ? `${Math.round((delivered / deliveryTotal) * 100)}%` : '—'

  const orderedPipelines = [...data.pipelines].sort((a, b) => {
    const rank = (id: string) => (id === 'security' ? 0 : id === 'quality' ? 1 : id === 'qa' ? 2 : 3)
    return rank(a.id) - rank(b.id)
  })

  const sceneIcon = (id: string) =>
    id === 'security' ? ShieldCheck : id === 'quality' ? ScanLine : id === 'qa' ? BookOpen : Workflow

  const recentRuns = data.runs.slice(0, 6)

  // Build 12-bucket recent activity spark chart from runs & events
  const activityBuckets = useMemo(() => {
    const nowSec = Math.floor(Date.now() / 1000)
    const bucketSec = 300 // 5 min per bucket = last 60 min
    const counts = Array.from({ length: 12 }, (_, i) => {
      const end = nowSec - (11 - i) * bucketSec
      const start = end - bucketSec
      const d = new Date(end * 1000)
      const label = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
      return { start, end, label, count: 0 }
    })
    for (const ev of data.events) {
      const idx = counts.findIndex((b) => ev.created > b.start && ev.created <= b.end)
      if (idx >= 0) counts[idx].count += 1
    }
    const max = Math.max(1, ...counts.map((b) => b.count))
    return { counts, max, total: counts.reduce((s, b) => s + b.count, 0) }
  }, [data.events])

  return (
    <div className="stack">
      {onlineNodes === 0 && (
        <div className="warn-banner">
          <span>当前没有在线的 Worker 计算节点，推理与视频流任务将无法调度</span>
          <a className="button btn-sm" href="#nodes">
            查看计算节点
          </a>
        </div>
      )}

      <section className="kpi-grid" aria-label="核心运行指标">
        <a className="kpi-card" href="#streams">
          <div className="kpi-label">
            <span>集群并发视频流</span>
            <Layers />
          </div>
          <div className="kpi-value">{runningStreams.toLocaleString()}</div>
          <div className="kpi-sub">
            共 {totalStreams.toLocaleString()} 路 · 聚合 {aggregateFps.toLocaleString()} FPS
          </div>
        </a>

        <a className="kpi-card" href="#nodes">
          <div className="kpi-label">
            <span>在线算力集群</span>
            <Server />
          </div>
          <div className="kpi-value">{onlineNodes}</div>
          <div className="kpi-sub">
            容量 {(cluster?.total_capacity ?? 10000).toLocaleString()} 路 · 64 分片一致性哈希
          </div>
        </a>

        <a className="kpi-card" href="#models">
          <div className="kpi-label">
            <span>大小模型推理调用</span>
            <Activity />
          </div>
          <div className="kpi-value">{totalCalls.toLocaleString()}</div>
          <div className="kpi-sub">
            对话 {chatCalls} · 算法 {algoCalls} · 已打通 30+ 引擎
          </div>
        </a>

        <a className="kpi-card" href="#platform">
          <div className="kpi-label">
            <span>告警与回调送达</span>
            <PackageCheck />
          </div>
          <div className="kpi-value">{deliveryRate}</div>
          <div className="kpi-sub">
            确认告警 {(m.alerts ?? 0).toLocaleString()} · 已送达 {delivered}
          </div>
        </a>
      </section>

      <section
        className="surface surface-tight"
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 14,
          flexWrap: 'wrap',
        }}
      >
        <div>
          <strong style={{ fontSize: 15 }}>3 秒快速体验 OmniInfer 工业级推理能力</strong>
          <div style={{ fontSize: 13, color: 'var(--muted)', marginTop: 2 }}>
            开箱内置 YOLOv8n / 华为昇腾 CANN / RKNN / 5 款工业插件、真实监控与产线素材、以及 10 万路并发集群压测验证
          </div>
        </div>
        <div className="row" style={{ flexWrap: 'wrap' }}>
          <a className="button primary pill btn-sm" href="#playground">
            <Play size={14} /> 大小模型视觉联动
          </a>
          <a className="button btn-sm" href="#nodes">
            <Server size={14} /> 10万路集群验证
          </a>
          <a className="button btn-sm" href="#algorithms">
            <Cpu size={14} /> 自定义算法工作台
          </a>
        </div>
      </section>

      <div className="split-wide">
        <section className="surface">
          <div className="surface-head">
            <div>
              <h2>推理流程 ({orderedPipelines.length})</h2>
              <small>点「试跑」立即在侧边验证，或进入画布编排</small>
            </div>
            <a href="#pipelines" className="row" style={{ fontSize: 13 }}>
              全部流程
              <ChevronRight />
            </a>
          </div>
          {orderedPipelines.length ? (
            <div className="scene-list">
              {orderedPipelines.slice(0, 5).map((p) => {
                const Icon = sceneIcon(p.id)
                return (
                  <div className="scene-card" key={p.id}>
                    <div className="row" style={{ flex: 1, minWidth: 0, flexWrap: 'nowrap' }}>
                      <span className="glyph">
                        <Icon />
                      </span>
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div className="row" style={{ gap: 6 }}>
                          <strong>{p.name}</strong>
                          <span className="mono-pill">{p.id}</span>
                        </div>
                        <div className="pipeline-chain" style={{ marginTop: 6 }}>
                          {p.nodes.slice(0, 4).map((n, idx) => {
                            const meta = STEP_META[n.type]
                            const Glyph = meta.icon
                            return (
                              <span key={n.id} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                                {idx > 0 && <ChevronRight className="chain-sep" />}
                                <span className="chain-chip" title={meta.desc}>
                                  <Glyph />
                                  {meta.label}
                                </span>
                              </span>
                            )
                          })}
                          {p.nodes.length > 4 && (
                            <span className="muted-code">+{p.nodes.length - 4}</span>
                          )}
                        </div>
                      </div>
                    </div>
                    <div className="row" style={{ flexWrap: 'nowrap' }}>
                      <button
                        type="button"
                        className="btn-sm primary pill"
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
                )
              })}
            </div>
          ) : (
            <Empty
              title="暂无流程"
              action={
                <a className="button primary pill" href="#pipelines">
                  创建流程
                </a>
              }
            />
          )}
        </section>

        <div className="stack">
          <section className="surface">
            <div className="surface-head">
              <div>
                <h2>近一小时活跃度</h2>
                <small>每 5 分钟事件与执行汇总 · 共 {activityBuckets.total} 次</small>
              </div>
            </div>
            <div className="spark-bars" aria-label="近一小时活跃趋势">
              {activityBuckets.counts.map((b, i) => (
                <div className="spark-col" key={i} title={`${b.label} · ${b.count} 次事件`}>
                  <div
                    className={`spark-bar ${b.count === 0 ? 'is-zero' : ''}`}
                    style={{ height: b.count === 0 ? '4px' : `${Math.max(14, (b.count / activityBuckets.max) * 100)}%` }}
                  />
                  {i % 3 === 2 && <span className="spark-label">{b.label}</span>}
                </div>
              ))}
            </div>
            <div style={{ marginTop: 18 }}>
              <div className="dist-bar" aria-label="调用占比">
                {totalCalls > 0 && (
                  <>
                    {chatCalls > 0 && (
                      <div
                        className="dist-seg"
                        style={{ width: `${(chatCalls / totalCalls) * 100}%`, background: 'var(--accent)' }}
                      />
                    )}
                    {embedCalls > 0 && (
                      <div
                        className="dist-seg"
                        style={{ width: `${(embedCalls / totalCalls) * 100}%`, background: 'var(--indigo)' }}
                      />
                    )}
                    {algoCalls > 0 && (
                      <div
                        className="dist-seg"
                        style={{ width: `${(algoCalls / totalCalls) * 100}%`, background: 'var(--ok-dot)' }}
                      />
                    )}
                  </>
                )}
              </div>
              <div className="dist-legend">
                {[
                  { label: '语言 / 多模态推理', val: chatCalls, color: 'var(--accent)' },
                  { label: '向量嵌入检索', val: embedCalls, color: 'var(--indigo)' },
                  { label: '视觉与算法检测', val: algoCalls, color: 'var(--ok-dot)' },
                ].map((item) => (
                  <div className="dist-row" key={item.label}>
                    <span className="dist-swatch" style={{ background: item.color }} />
                    <span className="grow">{item.label}</span>
                    <strong>{item.val.toLocaleString()}</strong>
                    <small style={{ width: 42, textAlign: 'right' }}>
                      {totalCalls ? `${Math.round((item.val / totalCalls) * 100)}%` : '0%'}
                    </small>
                  </div>
                ))}
              </div>
            </div>
          </section>

          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>最近执行 ({data.runs.length})</h2>
            </div>
            {recentRuns.length ? (
              <div>
                {recentRuns.map((r) => {
                  const pid = r.result?.pipeline_id ?? r.pipeline_id ?? '未知流程'
                  const pname = data.pipelines.find((p) => p.id === pid)?.name ?? pid
                  const summary =
                    r.error ??
                    r.result?.answer ??
                    r.result?.description ??
                    (r.result?.filtered ? '条件分支未命中，已过滤' : '点击查看单步轨迹')
                  const statusBadge = r.error ? (
                    <Badge tone="danger">失败</Badge>
                  ) : r.result?.filtered ? (
                    <Badge tone="neutral">已过滤</Badge>
                  ) : r.result?.confirmed ? (
                    <Badge tone="danger">确认告警</Badge>
                  ) : (
                    <Badge tone="success">成功</Badge>
                  )
                  return (
                    <div className="list-row" key={r.id}>
                      <div className="grow">
                        <div className="row" style={{ gap: 6 }}>
                          <strong>{pname}</strong>
                          {statusBadge}
                        </div>
                        <small
                          style={{
                            marginTop: 3,
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {summary}
                        </small>
                      </div>
                      <small style={{ flex: 'none' }}>{relativeTime(r.created)}</small>
                      <button
                        type="button"
                        className="btn-sm ghost"
                        onClick={() => setInspectRun(r)}
                      >
                        <Eye />
                        轨迹
                      </button>
                    </div>
                  )
                })}
              </div>
            ) : (
              <Empty description="运行一次推理流程后将展示在此处" />
            )}
          </section>
        </div>
      </div>

      <Logs short />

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
