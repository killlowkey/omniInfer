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

const origin = location.origin

const SDK_EXAMPLES = {
  curl: {
    label: '同步流程 (cURL)',
    scope: 'run',
    code:
      `curl ${origin}/open/v1/pipelines/qa/run \\\n` +
      `  -H "Authorization: Bearer $OMNI_KEY" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"query":"发现烟火怎么处理？"}'`,
  },
  asyncJob: {
    label: '异步任务 (cURL)',
    scope: 'jobs',
    code:
      `curl ${origin}/open/v1/jobs \\\n` +
      `  -H "Authorization: Bearer $OMNI_KEY" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"pipeline_id":"qa","input":{"query":"质检缺陷如何隔离？"}}'`,
  },
  OpenAI: {
    label: 'OpenAI SDK',
    scope: 'chat',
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
    scope: 'chat',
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
  const [tab, setTab] = useState<'apps' | 'webhooks' | 'jobs'>('apps')
  const [createdKey, setCreatedKey] = useState('')
  const [appModal, setAppModal] = useState<AppKey | null>()
  const [hookModal, setHookModal] = useState<Hook | null>()
  const [jobModal, setJobModal] = useState(false)
  const [hookEventsDraft, setHookEventsDraft] = useState('alert.confirmed,pipeline.completed')
  const [sdk, setSdk] = useState<keyof typeof SDK_EXAMPLES>('curl')
  const [inspectJob, setInspectJob] = useState<JobRecord>()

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
            应用与密钥 ({data.apps.length})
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
              <h2>已签发应用 ({data.apps.length})</h2>
              <button type="button" className="primary pill btn-sm" onClick={() => setAppModal(null)}>
                <Plus />
                创建应用
              </button>
            </div>
            {!data.apps.length ? (
              <Empty
                title="暂无应用"
                description="签发应用密钥即可通过 OpenAI / Anthropic SDK 或 Open API 调用平台能力"
                action={
                  <button type="button" className="primary pill" onClick={() => setAppModal(null)}>
                    <Plus />
                    创建应用
                  </button>
                }
              />
            ) : (
              <div>
                {data.apps.map((a) => {
                  const cbName = a.callback_id
                    ? data.webhooks.find((w) => w.id === a.callback_id)?.name ?? a.callback_id
                    : undefined
                  return (
                    <div className="list-row" key={a.id}>
                      <span className="glyph">
                        <KeyRound />
                      </span>
                      <div className="grow">
                        <div className="row" style={{ gap: 8 }}>
                          <strong>{a.name}</strong>
                          <span className="mono-pill">{a.id}</span>
                          <Badge tone="neutral">{a.qps} QPS</Badge>
                          {cbName && <Badge tone="info">回调：{cbName}</Badge>}
                        </div>
                        <div className="list-meta" style={{ marginTop: 6 }}>
                          {a.scopes.map((s) => (
                            <Badge key={s} tone="indigo">
                              {SCOPE_META[s]?.label ?? s} ({s})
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
                            notice(`已为「${a.name}」轮换新密钥`, 'success')
                          }}
                        >
                          <RefreshCw />
                          轮换密钥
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

          <section className="surface stack">
            <div className="surface-head" style={{ marginBottom: 0 }}>
              <div className="row">
                <Code2 style={{ color: 'var(--accent)' }} />
                <h2>接入示例</h2>
              </div>
              <CopyButton text={SDK_EXAMPLES[sdk].code} label="复制代码" />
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
        </div>
      )}

      {tab === 'webhooks' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>Webhook 通道 ({data.webhooks.length})</h2>
              <button type="button" className="primary pill btn-sm" onClick={() => openHookEditor(null)}>
                <Plus />
                添加通道
              </button>
            </div>
            {!data.webhooks.length ? (
              <Empty
                title="暂无回调通道"
                action={
                  <button type="button" className="primary pill" onClick={() => openHookEditor(null)}>
                    <Plus />
                    添加通道
                  </button>
                }
              />
            ) : (
              <div>
                {data.webhooks.map((h) => (
                  <div className="list-row" key={h.id}>
                    <span className="glyph">
                      <Webhook />
                    </span>
                    <div className="grow">
                      <div className="row" style={{ gap: 8 }}>
                        <strong>{h.name}</strong>
                        <Badge tone="info">{WEBHOOK_FORMAT_LABEL[h.format] ?? h.format}</Badge>
                      </div>
                      <small className="mono" style={{ marginTop: 2 }}>
                        {h.url}
                      </small>
                      <div className="list-meta" style={{ marginTop: 6 }}>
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

          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>投递记录 ({data.deliveries.length})</h2>
            </div>
            {!data.deliveries.length ? (
              <Empty description="暂无投递记录" />
            ) : (
              <div>
                {data.deliveries.map((d) => {
                  const hookName = data.webhooks.find((h) => h.id === d.webhook_id)?.name ?? d.webhook_id
                  const badgeTone =
                    d.status === 'delivered' ? 'success' : d.status === 'failed' ? 'danger' : 'warning'
                  const badgeText =
                    d.status === 'delivered' ? '已送达' : d.status === 'failed' ? '失败' : '待投递'
                  return (
                    <div className="list-row" key={d.id}>
                      <div className="grow">
                        <div className="row" style={{ gap: 8 }}>
                          <Badge tone={badgeTone}>{badgeText}</Badge>
                          <strong>{hookName}</strong>
                          <span className="mono-pill">{d.event}</span>
                          <small>尝试 {d.attempts} 次</small>
                        </div>
                        <small style={{ marginTop: 3 }}>
                          {time(d.created)} {d.error ? `· ${d.error}` : ''}
                        </small>
                      </div>
                      {d.status === 'failed' && (
                        <Action
                          size="sm"
                          run={async () => {
                            await request('deliveries/' + d.id + '/retry', {})
                            refresh()
                            notice('已重新加入投递队列', 'success')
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
        </div>
      )}

      {tab === 'jobs' && (
        <section className="surface surface-tight">
          <div className="surface-head">
            <h2>异步任务队列 ({data.jobs.length})</h2>
            <button type="button" className="primary pill btn-sm" onClick={() => setJobModal(true)}>
              <Play style={{ width: 12, height: 12 }} />
              提交异步任务
            </button>
          </div>
          {!data.jobs.length ? (
            <Empty
              title="暂无异步任务"
              description="适合耗时较长的多模态推理流程，提交后后台执行并支持 Webhook 回调"
              action={
                <button type="button" className="primary pill" onClick={() => setJobModal(true)}>
                  <Play style={{ width: 12, height: 12 }} />
                  提交任务
                </button>
              }
            />
          ) : (
            <div>
              {data.jobs.map((j) => {
                const pipeName = data.pipelines.find((p) => p.id === j.pipeline_id)?.name ?? j.pipeline_id
                const ownerName =
                  j.owner === '@admin'
                    ? '管理员'
                    : data.apps.find((a) => a.id === j.owner)?.name ?? j.owner
                const tone =
                  j.status === 'completed' ? 'success' : j.status === 'failed' ? 'danger' : 'warning'
                const label =
                  j.status === 'completed' ? '已完成' : j.status === 'failed' ? '执行失败' : '运行中'
                return (
                  <div className="list-row" key={j.id}>
                    <div className="grow">
                      <div className="row" style={{ gap: 8 }}>
                        <Badge tone={tone}>{label}</Badge>
                        <strong>{pipeName}</strong>
                        <span className="mono-pill">{j.id.slice(0, 12)}</span>
                        <small>{ownerName}</small>
                      </div>
                      <small style={{ marginTop: 3 }}>
                        {relativeTime(j.created)}（{time(j.created)}）
                        {j.error ? ` · ${j.error}` : ''}
                      </small>
                    </div>
                    {(j.result || j.error) && (
                      <button type="button" className="btn-sm ghost" onClick={() => setInspectJob(j)}>
                        <Eye />
                        查看输出
                      </button>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </section>
      )}

      {appModal !== undefined && (
        <Modal title={appModal ? '编辑应用' : '创建应用'} close={() => setAppModal(undefined)}>
          <Form
            label={appModal ? '保存修改' : '签发密钥'}
            cancel={() => setAppModal(undefined)}
            submit={async (f) => {
              const scopes = f.getAll('scope').map(String)
              if (!scopes.length) throw Error('请至少勾选一项接口权限')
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
              notice(appModal ? `已更新应用「${a.name}」` : `已创建应用「${a.name}」`, 'success')
            }}
          >
            <div className="pair">
              <label>
                <span>应用名称</span>
                <input name="name" required defaultValue={appModal?.name} placeholder="如：厂区安防大屏" />
              </label>
              <label>
                <span>每秒限流 (QPS)</span>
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
                接口权限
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
                      <strong style={{ display: 'block', fontSize: 13 }}>{meta.label}</strong>
                      <small className="mono" style={{ fontSize: 11 }}>
                        {s}
                      </small>
                    </div>
                  </label>
                ))}
              </div>
            </div>
            <label>
              <span>任务完成回调（可选）</span>
              <select name="callback" defaultValue={appModal?.callback_id ?? ''}>
                <option value="">不绑定回调</option>
                <Options items={data.webhooks} />
              </select>
            </label>
          </Form>
        </Modal>
      )}

      {jobModal && (
        <Modal title="提交异步推理任务" close={() => setJobModal(false)}>
          <Form
            label="提交任务"
            cancel={() => setJobModal(false)}
            submit={async (f) => {
              const pid = str(f, 'pipeline_id')
              const query = str(f, 'query')
              const image = await readImage(f)
              await submitJob(pid, { query, ...(image ? { image } : {}) })
              setJobModal(false)
              refresh()
              setTimeout(refresh, 1500)
              notice('异步任务已提交，后台执行中', 'success')
            }}
          >
            <label>
              <span>目标推理流程</span>
              <select name="pipeline_id" required defaultValue={data.pipelines[0]?.id ?? 'qa'}>
                <Options items={data.pipelines} />
              </select>
            </label>
            <label>
              <span>输入内容</span>
              <textarea name="query" rows={3} defaultValue="发现烟火或异常告警时的应急处置步骤？" required />
            </label>
            <Upload label="输入图片（可选）" />
          </Form>
        </Modal>
      )}

      {createdKey && (
        <Modal title="请妥善保存应用密钥" subtitle="明文密钥仅在此刻展示一次" size="sm" close={() => setCreatedKey('')}>
          <pre className="code-block">{createdKey}</pre>
          <div className="form-actions">
            <button type="button" onClick={() => setCreatedKey('')}>
              我已保存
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
        <Modal title={hookModal ? '编辑回调通道' : '添加回调通道'} close={() => setHookModal(undefined)}>
          <Form
            label="保存通道"
            cancel={() => setHookModal(undefined)}
            submit={async (f) => {
              const events = csv(str(f, 'events'))
              if (!events.length) throw Error('请至少选择一个订阅事件')
              await save('webhooks', {
                ...identity(f, data.webhooks, hookModal ?? undefined),
                url: str(f, 'url'),
                format: str(f, 'format') as Hook['format'],
                secret: str(f, 'secret') || undefined,
                events,
              })
              refresh()
              setHookModal(undefined)
              notice('Webhook 通道已保存', 'success')
            }}
          >
            <Identity item={hookModal ?? undefined} idPlaceholder="如：sec-dingtalk" />
            <label>
              <span>回调地址 (HTTP / HTTPS)</span>
              <input
                type="url"
                name="url"
                required
                defaultValue={hookModal?.url}
                placeholder="https://oapi.dingtalk.com/robot/send?access_token=..."
              />
            </label>
            <div className="pair">
              <label>
                <span>消息格式</span>
                <select name="format" defaultValue={hookModal?.format ?? 'json'}>
                  {Object.entries(WEBHOOK_FORMAT_LABEL).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span>签名密钥（可选）</span>
                <input
                  type="password"
                  name="secret"
                  placeholder={hookModal ? '留空保留原密钥' : 'HMAC-SHA256 签名'}
                />
              </label>
            </div>
            <label>
              <span>订阅事件（逗号分隔，* 表示全部）</span>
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
          title="异步任务输出"
          subtitle={`${inspectJob.id.slice(0, 12)} · ${time(inspectJob.created)}`}
          close={() => setInspectJob(undefined)}
        >
          <RunResultView result={inspectJob.result} error={inspectJob.error} />
        </Drawer>
      )}
    </div>
  )
}
