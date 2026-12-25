import { useState } from 'react'
import {
  ArrowUpRight,
  Clock,
  Code2,
  Copy,
  Eye,
  KeyRound,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Send,
  Webhook,
} from 'lucide-react'
import {
  request,
  rotateAppKey,
  save,
  submitJob,
  type AppKey,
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
  curl: {
    label: '同步流程',
    code:
      `curl ${origin}/open/v1/pipelines/qa/run \\\n` +
      `  -H "Authorization: Bearer $OMNI_KEY" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"query":"发现烟火怎么处理？"}'`,
  },
  asyncJob: {
    label: '异步任务',
    code:
      `curl ${origin}/open/v1/jobs \\\n` +
      `  -H "Authorization: Bearer $OMNI_KEY" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"pipeline_id":"qa","input":{"query":"质检缺陷如何隔离？"}}'`,
  },
  OpenAI: {
    label: 'OpenAI SDK',
    code:
      `import os, openai\n` +
      `client = openai.OpenAI(base_url="${origin}/v1", api_key=os.environ["OMNI_KEY"])\n` +
      `res = client.chat.completions.create(\n` +
      `    model="demo",\n` +
      `    messages=[{"role": "user", "content": "你好"}]\n` +
      `)\n` +
      `print(res.choices[0].message.content)`,
  },
  Anthropic: {
    label: 'Anthropic SDK',
    code:
      `import os, anthropic\n` +
      `client = anthropic.Anthropic(base_url="${origin}", api_key=os.environ["OMNI_KEY"])\n` +
      `msg = client.messages.create(\n` +
      `    model="demo",\n` +
      `    max_tokens=512,\n` +
      `    messages=[{"role": "user", "content": "你好"}]\n` +
      `)\n` +
      `print(msg.content[0].text)`,
  },
} as const

const EVENT_PRESETS = [
  'alert.confirmed',
  'pipeline.completed',
  'pipeline.failed',
  'job.completed',
  'pipeline.push',
  '*',
]

export default function Platform() {
  const { data, refresh, notice } = useConsole()
  const [tab, setTab] = useState<'apps' | 'webhooks' | 'deliveries' | 'jobs'>('apps')
  const [createdKey, setCreatedKey] = useState('')
  const [appModal, setAppModal] = useState<AppKey | null>()
  const [hookModal, setHookModal] = useState<Hook | null>()
  const [jobModal, setJobModal] = useState(false)
  const [hookEventsDraft, setHookEventsDraft] = useState('alert.confirmed,pipeline.completed')
  const [sdk, setSdk] = useState<keyof typeof SDK_EXAMPLES>('curl')
  const [inspectJob, setInspectJob] = useState<JobRecord>()

  const pagedApps = usePagination(data.apps, {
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

        <a href="/openapi.json" target="_blank" rel="noreferrer" className="button btn-sm">
          OpenAPI 3.1
          <ArrowUpRight />
        </a>
      </div>

      {tab === 'apps' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>应用密钥 ({data.apps.length})</h2>
              <button type="button" className="primary btn-sm" onClick={() => setAppModal(null)}>
                <Plus />
                创建应用
              </button>
            </div>
            {!data.apps.length ? (
              <Empty
                title="暂无应用"
                action={
                  <button type="button" className="primary btn-sm" onClick={() => setAppModal(null)}>
                    <Plus />
                    创建应用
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
                        <div className="row" style={{ gap: 6 }}>
                          <strong>{a.name}</strong>
                          <span className="mono-pill">{a.id}</span>
                          <Badge tone="neutral">{a.qps} QPS</Badge>
                          {cbName && <Badge tone="info">{cbName}</Badge>}
                        </div>
                        <div className="list-meta" style={{ marginTop: 5 }}>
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
                            const rotated = await rotateAppKey(a.id)
                            if (rotated.key) setCreatedKey(rotated.key)
                            refresh()
                            notice(`已轮换密钥`, 'success')
                          }}
                        >
                          <RefreshCw />
                          轮换
                        </Action>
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

          <section className="surface stack-sm">
            <div className="row-between">
              <div className="row">
                <Code2 style={{ color: 'var(--accent)' }} />
                <h2>调用示例</h2>
              </div>
              <CopyButton text={SDK_EXAMPLES[sdk].code} />
            </div>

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

            <pre className="code-block">{SDK_EXAMPLES[sdk].code}</pre>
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
                      <div className="row" style={{ gap: 6 }}>
                        <strong>{h.name}</strong>
                        <Badge tone="info">{WEBHOOK_FORMAT_LABEL[h.format] ?? h.format}</Badge>
                      </div>
                      <small className="mono" style={{ marginTop: 2 }}>
                        {h.url}
                      </small>
                      <div className="list-meta" style={{ marginTop: 5 }}>
                        {h.events.map((ev) => (
                          <span className="mono-pill" key={ev}>
                            {ev}
                          </span>
                        ))}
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
            </div>
            {!data.deliveries.length ? (
              <Empty title="暂无投递记录" />
            ) : (
              <div>
                {pagedDeliveries.pageItems.map((d) => {
                  const hookName = data.webhooks.find((h) => h.id === d.webhook_id)?.name ?? d.webhook_id
                  const badgeTone =
                    d.status === 'delivered' ? 'success' : d.status === 'failed' ? 'danger' : 'warning'
                  const badgeText =
                    d.status === 'delivered' ? '已送达' : d.status === 'failed' ? '失败' : '待投递'
                  return (
                    <div className="list-row" key={d.id}>
                      <div className="grow">
                        <div className="row" style={{ gap: 6 }}>
                          <Badge tone={badgeTone}>{badgeText}</Badge>
                          <strong>{hookName}</strong>
                          <span className="mono-pill">{d.event}</span>
                          <small>{d.attempts} 次</small>
                        </div>
                        <small style={{ marginTop: 2 }}>
                          {time(d.created)} {d.error ? `· ${d.error}` : ''}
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
                const ownerName =
                  j.owner === '@admin'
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
        <Modal title={appModal ? '编辑应用' : '创建应用'} close={() => setAppModal(undefined)}>
          <Form
            label={appModal ? '保存' : '创建'}
            cancel={() => setAppModal(undefined)}
            submit={async (f) => {
              const scopes = f.getAll('scope').map(String)
              if (!scopes.length) throw Error('至少选择一项权限')
              const a = await save('apps', {
                id: appModal?.id,
                name: str(f, 'name'),
                scopes,
                qps: Number(f.get('qps')),
                callback_id: str(f, 'callback') || undefined,
              })
              setAppModal(undefined)
              if (a.key) setCreatedKey(a.key)
              refresh()
              notice('已保存', 'success')
            }}
          >
            <div className="pair">
              <label>
                <span>名称</span>
                <input name="name" required defaultValue={appModal?.name} placeholder="应用名称" />
              </label>
              <label>
                <span>限流 (QPS)</span>
                <input
                  name="qps"
                  type="number"
                  min="1"
                  max="10000"
                  defaultValue={appModal?.qps ?? 20}
                  required
                />
              </label>
            </div>
            <div>
              <span className="field-label" style={{ marginBottom: 6 }}>
                权限
              </span>
              <div className="scope-grid">
                {Object.entries(SCOPE_META).map(([s, meta]) => (
                  <label className="scope-card" key={s}>
                    <input
                      name="scope"
                      type="checkbox"
                      value={s}
                      defaultChecked={
                        appModal ? appModal.scopes.includes(s) : s === 'chat' || s === 'run'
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
            <label>
              <span>回调通道</span>
              <select name="callback" defaultValue={appModal?.callback_id ?? ''}>
                <option value="">无</option>
                <Options items={data.webhooks} />
              </select>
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
        <Modal title="应用密钥" subtitle="仅展示一次" size="sm" close={() => setCreatedKey('')}>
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
              await save('webhooks', {
                ...identity(f, data.webhooks, hookModal ?? undefined),
                url: str(f, 'url'),
                format: str(f, 'format') as Hook['format'],
                secret: str(f, 'secret') || undefined,
                events,
              })
              refresh()
              setHookModal(undefined)
              notice('已保存', 'success')
            }}
          >
            <Identity item={hookModal ?? undefined} idPlaceholder="sec-dingtalk" />
            <label>
              <span>URL</span>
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
                  placeholder={hookModal ? '留空不变' : '可选'}
                />
              </label>
            </div>
            <label>
              <span>订阅事件</span>
              <input
                name="events"
                required
                value={hookEventsDraft}
                onChange={(e) => setHookEventsDraft(e.target.value)}
              />
            </label>
            <div className="row" style={{ gap: 6 }}>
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

      {inspectJob && (
        <Drawer
          title="任务输出"
          subtitle={`${inspectJob.id.slice(0, 12)} · ${time(inspectJob.created)}`}
          close={() => setInspectJob(undefined)}
        >
          <RunResultView result={inspectJob.result} error={inspectJob.error} />
        </Drawer>
      )}
    </div>
  )
}
