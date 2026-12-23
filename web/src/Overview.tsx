import { useState } from 'react'
import {
  Activity,
  ArrowRight,
  Bell,
  BookOpen,
  Check,
  ChevronRight,
  Eye,
  PackageCheck,
  Play,
  ScanLine,
  Server,
  ShieldCheck,
  Workflow,
} from 'lucide-react'
import { request, type Pipeline, type PipelineRunResult, type RunRecord } from './api'
import {
  Badge,
  Empty,
  Form,
  isWorkerOnline,
  Modal,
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

function QuickRunModal({ pipeline, close }: { pipeline: Pipeline; close: () => void }) {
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
    <Modal title={`试跑 · ${pipeline.name}`} size="lg" close={close}>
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
    </Modal>
  )
}

export default function Overview() {
  const { data, navigate } = useConsole()
  const [runningPipeline, setRunningPipeline] = useState<Pipeline>()
  const [inspectRun, setInspectRun] = useState<RunRecord>()

  const m = data.metrics
  const chatCalls = m.chat ?? 0
  const embedCalls = m.embedding ?? 0
  const algoCalls = m.algorithm ?? 0
  const totalCalls = chatCalls + embedCalls + algoCalls

  const onlineNodes = data.nodes.filter(isWorkerOnline).length
  const runningStreams = data.streams.filter((s) => s.running).length
  const delivered = m.delivered ?? 0
  const failed = m.failed ?? 0
  const deliveryTotal = delivered + failed
  const deliveryRate = deliveryTotal ? ((delivered / deliveryTotal) * 100).toFixed(0) + '%' : '暂无投递'

  const journey = [
    {
      num: 1,
      title: '算力节点上线',
      desc: onlineNodes > 0 ? `${onlineNodes} 个 Worker 在线可调度` : '尚未检测到在线 Worker',
      done: onlineNodes > 0,
      href: '#nodes',
    },
    {
      num: 2,
      title: '接入模型与知识库',
      desc: `${data.models.length} 模型 · ${data.algorithms.length} 算法 · ${data['knowledge-bases'].length} 知识库`,
      done: data.models.length > 0 && data.algorithms.length > 0,
      href: '#models',
    },
    {
      num: 3,
      title: '编排并验证流程',
      desc: data.runs.length > 0 ? `已编排 ${data.pipelines.length} 条 · 累计运行 ${data.runs.length} 次` : `已内置 ${data.pipelines.length} 条场景模板`,
      done: data.runs.length > 0,
      href: '#pipelines',
    },
    {
      num: 4,
      title: '视频流或 API 投产',
      desc: `${runningStreams} 路运行中视频流 · ${data.apps.length} 应用 · ${data.webhooks.length} 回调`,
      done: runningStreams > 0 || data.apps.length > 0 || data.webhooks.length > 0,
      href: '#streams',
    },
  ]

  const orderedPipelines = [...data.pipelines].sort((a, b) => {
    const rank = (id: string) => (id === 'security' ? 0 : id === 'quality' ? 1 : id === 'qa' ? 2 : 3)
    return rank(a.id) - rank(b.id)
  })

  const sceneIcon = (id: string) =>
    id === 'security' ? ShieldCheck : id === 'quality' ? ScanLine : id === 'qa' ? BookOpen : Workflow
  const sceneTileClass = (id: string) =>
    id === 'security' ? 'tile' : id === 'quality' ? 'tile tile-amber' : id === 'qa' ? 'tile tile-teal' : 'tile tile-indigo'

  const recentRuns = data.runs.slice(0, 6)

  return (
    <div className="stack">
      {onlineNodes === 0 && (
        <div className="warn-banner">
          <span>暂无在线 Worker 节点</span>
          <a className="button btn-sm" href="#nodes">
            计算节点
          </a>
        </div>
      )}

      <section className="kpi-strip" aria-label="核心运行指标">
        <a className="kpi-cell" href="#models">
          <div className="kpi-label">
            <span>累计推理调用</span>
            <Activity style={{ color: '#1d4ed8' }} />
          </div>
          <div className="kpi-value">{totalCalls.toLocaleString()}</div>
          <div className="kpi-sub">
            对话 {chatCalls} · 向量 {embedCalls} · 算法 {algoCalls}
          </div>
        </a>

        <a className="kpi-cell" href="#nodes">
          <div className="kpi-label">
            <span>在线计算节点</span>
            <Server style={{ color: onlineNodes > 0 ? '#059669' : '#d97706' }} />
          </div>
          <div className="kpi-value">{onlineNodes}</div>
          <div className="kpi-sub">
            已注册 {data.nodes.length} 个节点 · {data.models.filter((x) => x.deployed_on).length} 个已部署模型
          </div>
        </a>

        <a className="kpi-cell" href="#streams">
          <div className="kpi-label">
            <span>确认告警</span>
            <Bell style={{ color: (m.alerts ?? 0) > 0 ? '#dc2626' : '#64748b' }} />
          </div>
          <div className="kpi-value">{(m.alerts ?? 0).toLocaleString()}</div>
          <div className="kpi-sub">
            运行中视频流 {runningStreams} / {data.streams.length}
          </div>
        </a>

        <a className="kpi-cell" href="#platform">
          <div className="kpi-label">
            <span>回调投递</span>
            <PackageCheck style={{ color: failed > 0 ? '#d97706' : '#059669' }} />
          </div>
          <div className="kpi-value">{delivered.toLocaleString()}</div>
          <div className="kpi-sub">
            成功率 {deliveryRate} · 失败 {failed} 次
          </div>
        </a>
      </section>

      <section className="surface">
        <div className="surface-head">
          <h2>业务状态</h2>
          <button type="button" className="btn-sm" onClick={() => navigate('#pipelines')}>
            编排画布
            <ArrowRight />
          </button>
        </div>
        <div className="journey-grid">
          {journey.map((step) => (
            <a key={step.num} href={step.href} className={`journey-step ${step.done ? 'done' : ''}`}>
              <span className="journey-num">{step.done ? <Check style={{ width: 14, height: 14 }} /> : step.num}</span>
              <div>
                <strong>{step.title}</strong>
                <small>{step.desc}</small>
              </div>
            </a>
          ))}
        </div>
      </section>

      <div className="split-wide">
        <section className="surface">
          <div className="surface-head">
            <h2>推理流程 ({orderedPipelines.length})</h2>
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
                      <span className={sceneTileClass(p.id)}>
                        <Icon />
                      </span>
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <div className="row" style={{ gap: 6 }}>
                          <strong>{p.name}</strong>
                          <span className="mono-pill">{p.id}</span>
                        </div>
                        <div className="pipeline-chain" style={{ marginTop: 6 }}>
                          {p.nodes.slice(0, 5).map((n, idx) => {
                            const meta = STEP_META[n.type]
                            const Glyph = meta.icon
                            return (
                              <span key={n.id} style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                                {idx > 0 && <ChevronRight className="chain-sep" />}
                                <span
                                  className="chain-chip"
                                  style={{ background: meta.tint, color: meta.accent }}
                                  title={meta.desc}
                                >
                                  <Glyph />
                                  {meta.label}
                                </span>
                              </span>
                            )
                          })}
                          {p.nodes.length > 5 && (
                            <span className="muted-code">+{p.nodes.length - 5} 步</span>
                          )}
                        </div>
                      </div>
                    </div>
                    <div className="row" style={{ flexWrap: 'nowrap' }}>
                      <button
                        type="button"
                        className="btn-sm primary"
                        onClick={() => setRunningPipeline(p)}
                      >
                        <Play />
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
                <a className="button primary" href="#pipelines">
                  创建流程
                </a>
              }
            />
          )}
        </section>

        <div className="stack">
          <section className="surface">
            <div className="surface-head">
              <h2>调用分布</h2>
              <small>{totalCalls.toLocaleString()} 次</small>
            </div>
            <div className="dist-bar" aria-label="调用占比">
              {totalCalls > 0 ? (
                <>
                  {chatCalls > 0 && (
                    <div
                      className="dist-seg"
                      style={{ width: `${(chatCalls / totalCalls) * 100}%`, background: '#1d4ed8' }}
                    />
                  )}
                  {embedCalls > 0 && (
                    <div
                      className="dist-seg"
                      style={{ width: `${(embedCalls / totalCalls) * 100}%`, background: '#0d9488' }}
                    />
                  )}
                  {algoCalls > 0 && (
                    <div
                      className="dist-seg"
                      style={{ width: `${(algoCalls / totalCalls) * 100}%`, background: '#d97706' }}
                    />
                  )}
                </>
              ) : null}
            </div>
            <div className="dist-legend">
              {[
                { label: '语言 / 多模态推理', val: chatCalls, color: '#1d4ed8' },
                { label: '向量嵌入检索', val: embedCalls, color: '#0d9488' },
                { label: '视觉与算法检测', val: algoCalls, color: '#d97706' },
              ].map((item) => (
                <div className="dist-row" key={item.label}>
                  <span className="dist-swatch" style={{ background: item.color }} />
                  <span className="grow">{item.label}</span>
                  <strong>{item.val.toLocaleString()}</strong>
                  <small style={{ width: 46, textAlign: 'right' }}>
                    {totalCalls ? ((item.val / totalCalls) * 100).toFixed(0) + '%' : '0%'}
                  </small>
                </div>
              ))}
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
                    (r.result?.filtered ? '规则条件未命中，已自动过滤' : '点击查看执行轨迹')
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
                        className="btn-sm"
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
              <Empty description="暂无执行记录" />
            )}
          </section>
        </div>
      </div>

      <Logs short />

      {runningPipeline && (
        <QuickRunModal pipeline={runningPipeline} close={() => setRunningPipeline(undefined)} />
      )}

      {inspectRun && (
        <Modal
          title="流程执行详情"
          subtitle={`运行 ID: ${inspectRun.id} · ${time(inspectRun.created)}`}
          size="lg"
          close={() => setInspectRun(undefined)}
        >
          <RunResultView result={inspectRun.result} error={inspectRun.error} />
        </Modal>
      )}
    </div>
  )
}
