import { useCallback, useEffect, useState } from 'react'
import {
  ArrowUpRight,
  BarChart3,
  Check,
  Clock,
  Code2,
  Copy,
  Eye,
  Inbox,
  KeyRound,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Send,
  Webhook,
  X,
} from 'lucide-react'
import {
  approveAppRequest,
  getAppUsage,
  listAppRequests,
  rejectAppRequest,
  request,
  retryFailedDeliveries,
  rotateAppKey,
  save,
  submitJob,
  type AppKey,
  type AppKeyRequest,
  type AppUsageResponse,
  type Hook,
  type JobRecord,
} from './api'
import {
  Action,
  Badge,
  CopyButton,
  csv,
  Delete,
  Drawer,
  Empty,
  Form,
  identity,
  Identity,
  Modal,
  Options,
  readImage,
  relativeTime,
  RunResultView,
  SCOPE_META,
  str,
  time,
  Upload,
  useConsole,
  WEBHOOK_FORMAT_LABEL,
} from './ui'
import { Pagination, usePagination } from './Pagination'

const origin = location.origin

const SDK_EXAMPLES = {
  streams: {
    label: '视频流接入',
    code:
      `# 请先为当前业务应用独立申请专属 Key (OMNI_APP_KEY)\n` +
      `curl -X POST ${origin}/open/v1/streams \\\n` +
      `  -H "Authorization: Bearer $OMNI_APP_KEY" \\\n` +
      `  -H "Idempotency-Key: cam-sync-001" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"id":"cam-east-1","name":"东门通道","url":"rtsp://10.0.0.10/live","algorithm_id":"yolo-industrial","pipeline_id":"security","external_id":"BIZ_CAM_001","metadata":{"zone":"A栋"}}'`,
  },
  alerts: {
    label: '告警与复核',
    code:
      `# 拉取告警（自动附带免密签名 evidence_urls）\n` +
      `curl "${origin}/open/v1/alerts?status=pending&page_size=20" \\\n` +
      `  -H "Authorization: Bearer $OMNI_APP_KEY"\n\n` +
      `# 回写人工复核结果\n` +
      `curl -X POST ${origin}/open/v1/alerts/al_xxx/triage \\\n` +
      `  -H "Authorization: Bearer $OMNI_APP_KEY" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"verdict":"confirmed","note":"业务侧值班确认"}'`,
  },
  webhookVerify: {
    label: 'Webhook 验签',
    code:
      `import hashlib, hmac, time\n\n` +
      `def verify_v2(secret: str, raw_body: bytes, sig_header: str) -> bool:\n` +
      `    parts = dict(p.split("=", 1) for p in sig_header.split(","))\n` +
      `    ts = int(parts["t"])\n` +
      `    if abs(time.time() - ts) > 300:\n` +
      `        return False\n` +
      `    mac = hmac.new(secret.encode(), f"{ts}.".encode() + raw_body, hashlib.sha256).hexdigest()\n` +
      `    return hmac.compare_digest(mac, parts["v1"])`,
  },
  asyncJob: {
    label: '异步任务+回调',
    code:
      `curl -X POST ${origin}/open/v1/jobs \\\n` +
      `  -H "Authorization: Bearer $OMNI_APP_KEY" \\\n` +
      `  -H "Idempotency-Key: job-2026-001" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"pipeline_id":"qa","external_id":"ORDER_99","callback_url":"https://biz.example.com/omni/cb","input":{"query":"质检缺陷如何隔离？"}}'`,
  },
  OpenAI: {
    label: 'OpenAI SDK',
    code:
      `import os, openai\n` +
      `client = openai.OpenAI(base_url="${origin}/v1", api_key=os.environ["OMNI_APP_KEY"])\n` +
      `res = client.chat.completions.create(\n` +
      `    model="demo",\n` +
      `    messages=[{"role": "user", "content": "你好"}]\n` +
      `)\n` +
      `print(res.choices[0].message.content)`,
  },
} as const

const EVENT_PRESETS = [
  'alert.confirmed',
  'alert.triaged',
  'pipeline.completed',
  'pipeline.failed',
  'job.completed',
  'job.failed',
  'pipeline.push',
  '*',
]

export default function Platform() {
  const { data, refresh, notice } = useConsole()
  const [tab, setTab] = useState<'apps' | 'requests' | 'webhooks' | 'deliveries' | 'jobs'>('apps')
  const [createdKey, setCreatedKey] = useState('')
  const [appModal, setAppModal] = useState<AppKey | null>()
  const [rotateTarget, setRotateTarget] = useState<AppKey>()
  const [usageDrawer, setUsageDrawer] = useState<AppUsageResponse>()
  const [hookModal, setHookModal] = useState<Hook | null>()
  const [jobModal, setJobModal] = useState(false)
  const [hookEventsDraft, setHookEventsDraft] = useState('alert.confirmed,pipeline.completed')
  const [sdk, setSdk] = useState<keyof typeof SDK_EXAMPLES>('streams')
  const [sdkOpen, setSdkOpen] = useState(false)
  const [inspectJob, setInspectJob] = useState<JobRecord>()
  const [requests, setRequests] = useState<AppKeyRequest[]>([])
  const [rejectTarget, setRejectTarget] = useState<AppKeyRequest>()

  const loadRequests = useCallback(async () => {
    try {
      const list = await listAppRequests()
      setRequests(list)
    } catch {
      // ignore
    }
  }, [])

  useEffect(() => {
    void loadRequests()
  }, [loadRequests, data.apps.length])

  const pagedApps = usePagination(data.apps, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
  })
  const pagedRequests = usePagination(requests, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
  })
  const pagedWebhooks = usePagination(data.webhooks, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
  })
  const pagedDeliveries = usePagination(data.deliveries, {
    defaultPageSize: 20,
    pageSizeOptions: [20, 50, 100],
  })
  const pagedJobs = usePagination(data.jobs, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
  })

  function openHookEditor(target: Hook | null) {
    setHookEventsDraft(target ? target.events.join(',') : 'alert.confirmed,pipeline.completed')
    setHookModal(target)
  }

  function toggleEventPreset(ev: string) {
    const current = csv(hookEventsDraft)
    if (ev === '*') {
      setHookEventsDraft('*')
      return
    }
    const filtered = current.filter((x) => x !== '*')
    const next = filtered.includes(ev) ? filtered.filter((x) => x !== ev) : [...filtered, ev]
    setHookEventsDraft(next.join(','))
  }

  const failedDeliveries = data.deliveries.filter((d) => d.status === 'failed').length
  const pendingRequests = requests.filter((r) => r.status === 'pending').length

  return (
    <div className="stack">
      <div className="row-between">
        <div className="tabs" role="tablist">
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={tab === 'apps'}
            onClick={() => setTab('apps')}
          >
            <KeyRound />
            应用 ({data.apps.length})
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={tab === 'requests'}
            onClick={() => {
              setTab('requests')
              void loadRequests()
            }}
          >
            <Inbox />
            申请审批 ({requests.length})
            {pendingRequests > 0 && <Badge tone="warning">{pendingRequests}</Badge>}
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={tab === 'webhooks'}
            onClick={() => setTab('webhooks')}
          >
            <Webhook />
            Webhook ({data.webhooks.length})
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={tab === 'deliveries'}
            onClick={() => setTab('deliveries')}
          >
            <Send />
            投递记录 ({data.deliveries.length})
            {failedDeliveries > 0 && <Badge tone="danger">{failedDeliveries}</Badge>}
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={tab === 'jobs'}
            onClick={() => setTab('jobs')}
          >
            <Clock />
            异步任务 ({data.jobs.length})
          </button>
        </div>

        <div className="row" style={{ gap: 6 }}>
          <button type="button" className="btn-sm" onClick={() => setSdkOpen(true)}>
            <Code2 />
            对接示例
          </button>
          <a href="/openapi.json" target="_blank" rel="noreferrer" className="button btn-sm">
            OpenAPI 3.1
            <ArrowUpRight />
          </a>
        </div>
      </div>

      {tab === 'apps' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>独立应用密钥 ({data.apps.length})</h2>
              <button type="button" className="primary btn-sm" onClick={() => setAppModal(null)}>
                <Plus />
                签发新应用 Key
              </button>
            </div>
            {!data.apps.length ? (
              <Empty
                title="暂无应用密钥"
                action={
                  <button type="button" className="primary btn-sm" onClick={() => setAppModal(null)}>
                    <Plus />
                    签发新应用 Key
                  </button>
                }
              />
            ) : (
              <div>
                {pagedApps.pageItems.map((a) => {
                  const cbName = a.callback_id
                    ? data.webhooks.find((w) => w.id === a.callback_id)?.name ?? a.callback_id
                    : undefined
                  return (
                    <div className="list-row" key={a.id}>
                      <span className="glyph">
                        <KeyRound />
                      </span>
                      <div className="grow">
                        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                          <strong>{a.name}</strong>
                          <span className="mono-pill">{a.id}</span>
                          {a.tenant_id && <Badge tone="info">租户: {a.tenant_id}</Badge>}
                          <Badge tone="neutral">{a.qps} QPS</Badge>
                          {a.disabled && <Badge tone="danger">已禁用</Badge>}
                          {a.has_secondary_key && <Badge tone="warning">双密钥过渡中</Badge>}
                          {cbName && <Badge tone="info">{cbName}</Badge>}
                        </div>
                        <div className="list-meta" style={{ marginTop: 5, flexWrap: 'wrap' }}>
                          {a.scopes.map((s) => (
                            <Badge key={s} tone="indigo">
                              {SCOPE_META[s]?.label ?? s}
                            </Badge>
                          ))}
                        </div>
                      </div>
                      <div className="row">
                        <Action
                          size="sm"
                          variant="ghost"
                          run={async () => {
                            const u = await getAppUsage(a.id)
                            setUsageDrawer(u)
                          }}
                        >
                          <BarChart3 />
                          用量
                        </Action>
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={() => setRotateTarget(a)}
                        >
                          <RefreshCw />
                          轮换
                        </button>
                        <button type="button" className="btn-sm ghost" onClick={() => setAppModal(a)}>
                          <Pencil />
                          编辑
                        </button>
                        <Delete kind="apps" item={a} />
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </section>

          <Pagination
            page={pagedApps.page}
            pageSize={pagedApps.pageSize}
            total={pagedApps.total}
            onPageChange={pagedApps.setPage}
            onPageSizeChange={pagedApps.setPageSize}
            pageSizeOptions={pagedApps.pageSizeOptions}
            unit="个"
            label="应用"
          />
        </div>
      )}

      {tab === 'requests' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>应用 Key 申请审批 ({requests.length})</h2>
              <button type="button" className="btn-sm" onClick={() => void loadRequests()}>
                <RefreshCw />
                刷新
              </button>
            </div>
            {!requests.length ? (
              <Empty title="暂无应用申请记录" />
            ) : (
              <div>
                {pagedRequests.pageItems.map((r) => (
                <div className="list-row" key={r.id}>
                  <div className="grow">
                    <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                      <Badge
                        tone={
                          r.status === 'approved'
                            ? 'success'
                            : r.status === 'rejected'
                              ? 'danger'
                              : 'warning'
                        }
                      >
                        {r.status === 'approved'
                          ? '已批准'
                          : r.status === 'rejected'
                            ? '已驳回'
                            : '待审批'}
                      </Badge>
                      <strong>{r.name}</strong>
                      <span className="mono-pill">{r.id}</span>
                      {r.tenant_id && <Badge tone="info">租户: {r.tenant_id}</Badge>}
                      <Badge tone="neutral">{r.qps} QPS</Badge>
                      {r.status === 'approved' && r.key_unclaimed && (
                        <Badge tone="warning">待申请人领取</Badge>
                      )}
                    </div>
                    <small style={{ display: 'block', marginTop: 3 }}>
                      申请人：{r.applicant}
                      {r.contact ? ` (${r.contact})` : ''} · {time(r.created)}
                      {r.reason ? ` · 用途：${r.reason}` : ''}
                      {r.reject_reason ? ` · 驳回原因：${r.reject_reason}` : ''}
                    </small>
                    <div className="list-meta" style={{ marginTop: 5, flexWrap: 'wrap' }}>
                      {r.scopes.map((s) => (
                        <Badge key={s} tone="indigo">
                          {SCOPE_META[s]?.label ?? s}
                        </Badge>
                      ))}
                    </div>
                  </div>
                  {r.status === 'pending' && (
                    <div className="row">
                      <Action
                        size="sm"
                        variant="primary"
                        run={async () => {
                          const res = await approveAppRequest(r.id)
                          if (res.app.key) setCreatedKey(res.app.key)
                          await loadRequests()
                          refresh()
                          notice(`已批准并签发 ${r.name} 独立密钥`, 'success')
                        }}
                      >
                        <Check />
                        批准签发
                      </Action>
                      <button
                        type="button"
                        className="btn-sm ghost"
                        onClick={() => setRejectTarget(r)}
                      >
                        <X />
                        驳回
                      </button>
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
          </section>

          <Pagination
            page={pagedRequests.page}
            pageSize={pagedRequests.pageSize}
            total={pagedRequests.total}
            onPageChange={pagedRequests.setPage}
            onPageSizeChange={pagedRequests.setPageSize}
            pageSizeOptions={pagedRequests.pageSizeOptions}
            unit="条"
            label="申请审批"
          />
        </div>
      )}

      {tab === 'webhooks' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>Webhook ({data.webhooks.length})</h2>
              <button type="button" className="primary btn-sm" onClick={() => openHookEditor(null)}>
                <Plus />
                添加通道
              </button>
            </div>
            {!data.webhooks.length ? (
              <Empty
                title="暂无通道"
                action={
                  <button type="button" className="primary btn-sm" onClick={() => openHookEditor(null)}>
                    <Plus />
                    添加通道
                  </button>
                }
              />
            ) : (
              <div>
                {pagedWebhooks.pageItems.map((h) => (
                  <div className="list-row" key={h.id}>
                    <span className="glyph">
                      <Webhook />
                    </span>
                    <div className="grow">
                      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                        <strong>{h.name}</strong>
                        <Badge tone="info">{WEBHOOK_FORMAT_LABEL[h.format] ?? h.format}</Badge>
                        {h.enabled === false && <Badge tone="danger">已暂停</Badge>}
                        {h.tenant_id && <Badge tone="neutral">租户: {h.tenant_id}</Badge>}
                        <small>
                          超时 {h.timeout_sec ?? 10}s · 重试 {h.max_attempts ?? 8} 次
                        </small>
                      </div>
                      <small className="mono" style={{ marginTop: 2 }}>
                        {h.url}
                      </small>
                      <div className="list-meta" style={{ marginTop: 5, flexWrap: 'wrap' }}>
                        {h.events.map((ev) => (
                          <span className="mono-pill" key={ev}>
                            {ev}
                          </span>
                        ))}
                        {h.filters?.risk_levels?.length ? (
                          <Badge tone="warning">风险: {h.filters.risk_levels.join('/')}</Badge>
                        ) : null}
                        {h.filters?.stream_ids?.length ? (
                          <Badge tone="neutral">点位: {h.filters.stream_ids.join(',')}</Badge>
                        ) : null}
                      </div>
                    </div>
                    <div className="row">
                      <Action
                        size="sm"
                        run={async () => {
                          await request('webhooks/' + h.id + '/test', {})
                          refresh()
                          notice('已发送测试回调', 'success')
                        }}
                      >
                        <Send />
                        测试
                      </Action>
                      <button type="button" className="btn-sm ghost" onClick={() => openHookEditor(h)}>
                        <Pencil />
                        编辑
                      </button>
                      <Delete kind="webhooks" item={h} />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          <Pagination
            page={pagedWebhooks.page}
            pageSize={pagedWebhooks.pageSize}
            total={pagedWebhooks.total}
            onPageChange={pagedWebhooks.setPage}
            onPageSizeChange={pagedWebhooks.setPageSize}
            pageSizeOptions={pagedWebhooks.pageSizeOptions}
            unit="个"
            label="Webhook"
          />
        </div>
      )}

      {tab === 'deliveries' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>投递记录 ({data.deliveries.length})</h2>
              {failedDeliveries > 0 && (
                <Action
                  size="sm"
                  variant="primary"
                  run={async () => {
                    const res = await retryFailedDeliveries(undefined, 200)
                    refresh()
                    notice(`已将 ${res.retried} 条失败投递重新入队`, 'success')
                  }}
                >
                  <RotateCcw />
                  批量重试失败项 ({failedDeliveries})
                </Action>
              )}
            </div>
            {!data.deliveries.length ? (
              <Empty title="暂无投递记录" />
            ) : (
              <div>
                {pagedDeliveries.pageItems.map((d) => {
                  const hookName =
                    d.webhook_id === '@ephemeral'
                      ? '任务动态回调'
                      : data.webhooks.find((h) => h.id === d.webhook_id)?.name ?? d.webhook_id
                  const badgeTone =
                    d.status === 'delivered' ? 'success' : d.status === 'failed' ? 'danger' : 'warning'
                  const badgeText =
                    d.status === 'delivered' ? '已送达' : d.status === 'failed' ? '失败' : '待投递'
                  return (
                    <div className="list-row" key={d.id}>
                      <div className="grow">
                        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                          <Badge tone={badgeTone}>{badgeText}</Badge>
                          <strong>{hookName}</strong>
                          <span className="mono-pill">{d.event}</span>
                          <small>
                            {d.attempts}/{d.max_attempts ?? 8} 次
                          </small>
                          {d.http_status ? <span className="mono-pill">HTTP {d.http_status}</span> : null}
                          {d.latency_ms ? <small>{d.latency_ms}ms</small> : null}
                        </div>
                        <small style={{ marginTop: 2, display: 'block' }}>
                          {time(d.created)}
                          {d.error ? ` · ${d.error}` : ''}
                          {d.response_snippet ? ` · 响应: ${d.response_snippet.slice(0, 120)}` : ''}
                        </small>
                      </div>
                      {d.status === 'failed' && (
                        <Action
                          size="sm"
                          run={async () => {
                            await request('deliveries/' + d.id + '/retry', {})
                            refresh()
                            notice('已重新投递', 'success')
                          }}
                        >
                          <RotateCcw />
                          重试
                        </Action>
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </section>

          <Pagination
            page={pagedDeliveries.page}
            pageSize={pagedDeliveries.pageSize}
            total={pagedDeliveries.total}
            onPageChange={pagedDeliveries.setPage}
            onPageSizeChange={pagedDeliveries.setPageSize}
            pageSizeOptions={pagedDeliveries.pageSizeOptions}
            unit="条"
            label="投递记录"
          />
        </div>
      )}

      {tab === 'jobs' && (
        <>
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>异步任务 ({data.jobs.length})</h2>
              <button type="button" className="primary btn-sm" onClick={() => setJobModal(true)}>
                <Play style={{ width: 12, height: 12 }} />
                提交任务
              </button>
            </div>
            {!data.jobs.length ? (
              <Empty
                title="暂无异步任务"
                action={
                  <button type="button" className="primary btn-sm" onClick={() => setJobModal(true)}>
                    <Play style={{ width: 12, height: 12 }} />
                    提交任务
                  </button>
                }
              />
            ) : (
              <div>
                {pagedJobs.pageItems.map((j) => {
                  const pipeName = data.pipelines.find((p) => p.id === j.pipeline_id)?.name ?? j.pipeline_id
                  const ownerName = j.owner.startsWith('@admin')
                    ? '管理员'
                    : data.apps.find((a) => a.id === j.owner)?.name ?? j.owner
                  const tone =
                    j.status === 'completed' ? 'success' : j.status === 'failed' ? 'danger' : 'warning'
                  const label =
                    j.status === 'completed' ? '已完成' : j.status === 'failed' ? '失败' : '运行中'
                  return (
                    <div className="list-row" key={j.id}>
                      <div className="grow">
                        <div className="row" style={{ gap: 6 }}>
                          <Badge tone={tone}>{label}</Badge>
                          <strong>{pipeName}</strong>
                          <span className="mono-pill">{j.id.slice(0, 12)}</span>
                          <small>{ownerName}</small>
                        </div>
                        <small style={{ marginTop: 2 }}>
                          {relativeTime(j.created)}
                          {j.error ? ` · ${j.error}` : ''}
                        </small>
                      </div>
                      {(j.result || j.error) && (
                        <button type="button" className="btn-sm ghost" onClick={() => setInspectJob(j)}>
                          <Eye />
                          输出
                        </button>
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </section>
          <Pagination
            page={pagedJobs.page}
            pageSize={pagedJobs.pageSize}
            total={pagedJobs.total}
            onPageChange={pagedJobs.setPage}
            onPageSizeChange={pagedJobs.setPageSize}
            pageSizeOptions={pagedJobs.pageSizeOptions}
            unit="条"
            label="异步任务"
          />
        </>
      )}

      {appModal !== undefined && (
        <Modal title={appModal ? '编辑应用' : '签发新应用 Key'} close={() => setAppModal(undefined)}>
          <Form
            label={appModal ? '保存' : '创建并签发'}
            cancel={() => setAppModal(undefined)}
            submit={async (f) => {
              const scopes = f.getAll('scope').map(String)
              if (!scopes.length) throw Error('至少选择一项权限')
              const allowedPipelines = csv(str(f, 'allowed_pipelines'))
              const allowedModels = csv(str(f, 'allowed_models'))
              const a = await save('apps', {
                id: appModal?.id,
                name: str(f, 'name'),
                tenant_id: str(f, 'tenant_id') || null,
                disabled: f.get('disabled') === 'on',
                scopes,
                qps: Number(f.get('qps')),
                callback_id: str(f, 'callback') || undefined,
                allowed_pipelines: allowedPipelines.length ? allowedPipelines : undefined,
                allowed_models: allowedModels.length ? allowedModels : undefined,
              })
              setAppModal(undefined)
              if (a.key) setCreatedKey(a.key)
              refresh()
              notice('已保存', 'success')
            }}
          >
            <div className="pair">
              <label>
                <span>应用名称</span>
                <input name="name" required defaultValue={appModal?.name} placeholder="业务系统名称" />
              </label>
              <label>
                <span>所属租户 (tenant_id)</span>
                <input
                  name="tenant_id"
                  defaultValue={appModal?.tenant_id ?? ''}
                  placeholder="留空为跨租户，填值则严格隔离"
                />
              </label>
            </div>
            <div className="pair">
              <label>
                <span>限流 (QPS)</span>
                <input
                  name="qps"
                  type="number"
                  min="1"
                  max="10000"
                  defaultValue={appModal?.qps ?? 30}
                  required
                />
              </label>
              <label>
                <span>默认异步回调通道</span>
                <select name="callback" defaultValue={appModal?.callback_id ?? ''}>
                  <option value="">无</option>
                  <Options items={data.webhooks} />
                </select>
              </label>
            </div>
            <div className="pair">
              <label>
                <span>允许的流程 ID（逗号分隔，留空不限）</span>
                <input
                  name="allowed_pipelines"
                  defaultValue={appModal?.allowed_pipelines?.join(',') ?? ''}
                  placeholder="例如：security,ppe"
                />
              </label>
              <label>
                <span>允许的模型 ID（逗号分隔，留空不限）</span>
                <input
                  name="allowed_models"
                  defaultValue={appModal?.allowed_models?.join(',') ?? ''}
                  placeholder="例如：demo,ollama-qwen3-vl"
                />
              </label>
            </div>
            {appModal && (
              <label className="row" style={{ gap: 8 }}>
                <input type="checkbox" name="disabled" defaultChecked={Boolean(appModal.disabled)} />
                <span>暂时禁用此应用密钥</span>
              </label>
            )}
            <div>
              <span className="field-label" style={{ marginBottom: 6 }}>
                接口权限范围
              </span>
              <div className="scope-grid">
                {Object.entries(SCOPE_META).map(([s, meta]) => (
                  <label className="scope-card" key={s}>
                    <input
                      name="scope"
                      type="checkbox"
                      value={s}
                      defaultChecked={
                        appModal
                          ? appModal.scopes.includes(s)
                          : s === 'streams:read' || s === 'alerts:read' || s === 'alerts:write'
                      }
                    />
                    <div>
                      <strong style={{ display: 'block', fontSize: 12.5 }}>{meta.label}</strong>
                      <small className="mono" style={{ fontSize: 11 }}>
                        {s}
                      </small>
                    </div>
                  </label>
                ))}
              </div>
            </div>
          </Form>
        </Modal>
      )}

      {rotateTarget && (
        <Modal
          title="轮换应用密钥"
          subtitle={`${rotateTarget.name} (${rotateTarget.id})`}
          size="sm"
          close={() => setRotateTarget(undefined)}
        >
          <Form
            label="生成新密钥"
            cancel={() => setRotateTarget(undefined)}
            submit={async (f) => {
              const grace = Number(f.get('grace_period_sec')) || 0
              const rotated = await rotateAppKey(rotateTarget.id, grace)
              setRotateTarget(undefined)
              if (rotated.key) setCreatedKey(rotated.key)
              refresh()
              notice(
                grace > 0 ? `已生成新密钥，旧密钥保留 ${Math.round(grace / 3600)} 小时宽限期` : '已立即作废旧密钥并生成新密钥',
                'success',
              )
            }}
          >
            <label>
              <span>旧密钥宽限期（双密钥平滑过渡）</span>
              <select name="grace_period_sec" defaultValue="86400">
                <option value="86400">24 小时（推荐平滑切换）</option>
                <option value="3600">1 小时</option>
                <option value="604800">7 天</option>
                <option value="0">0 秒（立即作废旧密钥）</option>
              </select>
            </label>
          </Form>
        </Modal>
      )}

      {rejectTarget && (
        <Modal
          title="驳回应用密钥申请"
          subtitle={`${rejectTarget.name} · 申请人 ${rejectTarget.applicant}`}
          size="sm"
          close={() => setRejectTarget(undefined)}
        >
          <Form
            label="确认驳回"
            cancel={() => setRejectTarget(undefined)}
            submit={async (f) => {
              await rejectAppRequest(rejectTarget.id, str(f, 'reason') || undefined)
              setRejectTarget(undefined)
              await loadRequests()
              notice('已驳回该申请', 'info')
            }}
          >
            <label>
              <span>驳回说明</span>
              <textarea name="reason" rows={3} placeholder="填写需要补充的材料或权限调整建议" />
            </label>
          </Form>
        </Modal>
      )}

      {jobModal && (
        <Modal title="提交异步任务" close={() => setJobModal(false)}>
          <Form
            label="提交"
            cancel={() => setJobModal(false)}
            submit={async (f) => {
              const pid = str(f, 'pipeline_id')
              const query = str(f, 'query')
              const image = await readImage(f)
              await submitJob(pid, { query, ...(image ? { image } : {}) })
              setJobModal(false)
              refresh()
              setTimeout(refresh, 1500)
              notice('已提交', 'success')
            }}
          >
            <label>
              <span>流程</span>
              <select name="pipeline_id" required defaultValue={data.pipelines[0]?.id ?? 'qa'}>
                <Options items={data.pipelines} />
              </select>
            </label>
            <label>
              <span>输入</span>
              <textarea name="query" rows={3} defaultValue="发现烟火或异常告警时的应急处置步骤？" required />
            </label>
            <Upload label="图片" />
          </Form>
        </Modal>
      )}

      {createdKey && (
        <Modal title="应用独立密钥" subtitle="仅展示一次，请交给对应业务应用妥善保存" size="sm" close={() => setCreatedKey('')}>
          <pre className="code-block">{createdKey}</pre>
          <div className="form-actions">
            <button type="button" onClick={() => setCreatedKey('')}>
              关闭
            </button>
            <Action
              variant="primary"
              run={async () => {
                await navigator.clipboard.writeText(createdKey)
                setCreatedKey('')
                notice('已复制密钥', 'success')
              }}
            >
              <Copy />
              复制并关闭
            </Action>
          </div>
        </Modal>
      )}

      {hookModal !== undefined && (
        <Modal title={hookModal ? '编辑通道' : '添加通道'} close={() => setHookModal(undefined)}>
          <Form
            label="保存"
            cancel={() => setHookModal(undefined)}
            submit={async (f) => {
              const events = csv(str(f, 'events'))
              if (!events.length) throw Error('至少选择一个事件')
              const headersRaw = str(f, 'headers')
              let headers: Record<string, string> | undefined
              if (headersRaw) {
                const parsed = JSON.parse(headersRaw)
                if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
                  throw Error('自定义请求头必须是 JSON 对象')
                }
                headers = parsed as Record<string, string>
              }
              const riskLevels = csv(str(f, 'filter_risks'))
              const streamIds = csv(str(f, 'filter_streams'))
              const minScoreStr = str(f, 'filter_min_score')
              const filters: Hook['filters'] =
                riskLevels.length || streamIds.length || minScoreStr
                  ? {
                      ...(riskLevels.length ? { risk_levels: riskLevels } : {}),
                      ...(streamIds.length ? { stream_ids: streamIds } : {}),
                      ...(minScoreStr ? { min_score: Number(minScoreStr) } : {}),
                    }
                  : undefined
              await save('webhooks', {
                ...identity(f, data.webhooks, hookModal ?? undefined),
                url: str(f, 'url'),
                format: str(f, 'format') as Hook['format'],
                secret: str(f, 'secret') || undefined,
                enabled: f.get('enabled') === 'on',
                tenant_id: str(f, 'tenant_id') || null,
                timeout_sec: Number(f.get('timeout_sec')) || 10,
                max_attempts: Number(f.get('max_attempts')) || 8,
                headers,
                filters,
                events,
              })
              refresh()
              setHookModal(undefined)
              notice('已保存', 'success')
            }}
          >
            <Identity item={hookModal ?? undefined} idPlaceholder="sec-biz-hook" />
            <label>
              <span>回调 URL</span>
              <input
                type="url"
                name="url"
                required
                defaultValue={hookModal?.url}
                placeholder="https://..."
              />
            </label>
            <div className="pair">
              <label>
                <span>格式</span>
                <select name="format" defaultValue={hookModal?.format ?? 'json'}>
                  {Object.entries(WEBHOOK_FORMAT_LABEL).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span>签名密钥</span>
                <input
                  type="password"
                  name="secret"
                  placeholder={hookModal ? '留空不变' : '可选，启用 V1+V2 HMAC 签名'}
                />
              </label>
            </div>
            <div className="pair">
              <label>
                <span>归属租户 (tenant_id)</span>
                <input
                  name="tenant_id"
                  defaultValue={hookModal?.tenant_id ?? ''}
                  placeholder="留空接收全局事件"
                />
              </label>
              <label className="row" style={{ gap: 8, alignSelf: 'end', paddingBottom: 8 }}>
                <input
                  type="checkbox"
                  name="enabled"
                  defaultChecked={hookModal ? hookModal.enabled !== false : true}
                />
                <span>启用此回调通道</span>
              </label>
            </div>
            <div className="pair">
              <label>
                <span>单次超时 (秒, 3~60)</span>
                <input
                  name="timeout_sec"
                  type="number"
                  min="3"
                  max="60"
                  defaultValue={hookModal?.timeout_sec ?? 10}
                />
              </label>
              <label>
                <span>最大重试次数 (1~12)</span>
                <input
                  name="max_attempts"
                  type="number"
                  min="1"
                  max="12"
                  defaultValue={hookModal?.max_attempts ?? 8}
                />
              </label>
            </div>
            <div className="pair">
              <label>
                <span>过滤风险等级（逗号分隔）</span>
                <input
                  name="filter_risks"
                  defaultValue={hookModal?.filters?.risk_levels?.join(',') ?? ''}
                  placeholder="例如：high,medium"
                />
              </label>
              <label>
                <span>过滤点位 ID（逗号分隔）</span>
                <input
                  name="filter_streams"
                  defaultValue={hookModal?.filters?.stream_ids?.join(',') ?? ''}
                  placeholder="例如：cam-plaza,cam-factory"
                />
              </label>
            </div>
            <label>
              <span>最低置信度过滤 (0~1，可选)</span>
              <input
                name="filter_min_score"
                type="number"
                step="0.05"
                min="0"
                max="1"
                defaultValue={hookModal?.filters?.min_score ?? ''}
                placeholder="例如：0.5"
              />
            </label>
            <label>
              <span>自定义请求头 JSON（可选）</span>
              <textarea
                name="headers"
                rows={2}
                defaultValue={hookModal?.headers ? JSON.stringify(hookModal.headers) : ''}
                placeholder='{"X-Biz-Token":"your-token"}'
              />
            </label>
            <label>
              <span>订阅事件</span>
              <input
                name="events"
                required
                value={hookEventsDraft}
                onChange={(e) => setHookEventsDraft(e.target.value)}
              />
            </label>
            <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
              {EVENT_PRESETS.map((ev) => {
                const selected = csv(hookEventsDraft).includes(ev)
                return (
                  <button
                    key={ev}
                    type="button"
                    className="btn-sm"
                    aria-pressed={selected}
                    onClick={() => toggleEventPreset(ev)}
                  >
                    {ev}
                  </button>
                )
              })}
            </div>
          </Form>
        </Modal>
      )}

      {usageDrawer && (
        <Drawer
          title="应用调用统计"
          subtitle={`${usageDrawer.name ?? usageDrawer.app_id} · ${usageDrawer.qps ?? '-'} QPS`}
          close={() => setUsageDrawer(undefined)}
        >
          {!usageDrawer.daily.length ? (
            <Empty title="暂无调用记录" />
          ) : (
            <div className="stack-sm">
              {usageDrawer.daily.map((row) => (
                <div className="list-row" key={`${row.day}:${row.scope}`}>
                  <div className="grow">
                    <div className="row" style={{ gap: 6 }}>
                      <strong>{row.day}</strong>
                      <Badge tone="indigo">{SCOPE_META[row.scope]?.label ?? row.scope}</Badge>
                    </div>
                    <small style={{ marginTop: 2, display: 'block' }}>
                      请求 {row.requests} · 4xx {row.errors_4xx} · 5xx {row.errors_5xx} · 限流{' '}
                      {row.rate_limited}
                      {row.input_tokens + row.output_tokens > 0
                        ? ` · Tokens ${row.input_tokens}/${row.output_tokens}`
                        : ''}
                    </small>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Drawer>
      )}

      {inspectJob && (
        <Drawer
          title="任务输出"
          subtitle={`${inspectJob.id.slice(0, 12)} · ${time(inspectJob.created)}`}
          close={() => setInspectJob(undefined)}
        >
          <RunResultView result={inspectJob.result} error={inspectJob.error} />
        </Drawer>
      )}

      {sdkOpen && (
        <Drawer title="业务对接示例" close={() => setSdkOpen(false)}>
          <div className="stack-sm">
            <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
              <div className="tabs" role="tablist">
                {(Object.keys(SDK_EXAMPLES) as (keyof typeof SDK_EXAMPLES)[]).map((k) => (
                  <button
                    key={k}
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={sdk === k}
                    onClick={() => setSdk(k)}
                  >
                    {SDK_EXAMPLES[k].label}
                  </button>
                ))}
              </div>
              <CopyButton text={SDK_EXAMPLES[sdk].code} />
            </div>
            <pre className="code-block">{SDK_EXAMPLES[sdk].code}</pre>
          </div>
        </Drawer>
      )}
    </div>
  )
}
