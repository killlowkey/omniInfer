import { useState } from 'react'
import { Copy, Plus } from 'lucide-react'
import { request, save, type Hook } from './api'
import {
  Action,
  csv,
  Delete,
  Empty,
  Form,
  identity,
  Identity,
  Modal,
  Options,
  str,
  time,
  useConsole,
} from './ui'

const origin = location.origin
const examples = {
  curl:
    'curl ' +
    origin +
    '/open/v1/pipelines/qa/run -H "Authorization: Bearer $OMNI_KEY" -H "Content-Type: application/json" -d \'{"query":"安全规范"}\'',
  OpenAI:
    'import os, openai\nclient = openai.OpenAI(base_url="' +
    origin +
    '/v1", api_key=os.environ["OMNI_KEY"])\nprint(client.chat.completions.create(model="demo", messages=[{"role":"user","content":"你好"}]))',
  Anthropic:
    'import os, anthropic\nclient = anthropic.Anthropic(base_url="' +
    origin +
    '", api_key=os.environ["OMNI_KEY"])\nprint(client.messages.create(model="demo", max_tokens=512, messages=[{"role":"user","content":"你好"}]))',
}
export default function Platform() {
  const { data, refresh, notice } = useConsole()
  const [key, setKey] = useState(''),
    [app, setApp] = useState(false),
    [hook, edit] = useState<Hook | null>()
  const [sdk, setSdk] = useState<keyof typeof examples>('curl')
  return (
    <div className="stack">
      <section>
        <div className="heading">
          <h2>应用密钥</h2>
          <button className="primary" onClick={() => setApp(true)}>
            <Plus />
            创建应用
          </button>
        </div>
        {!data.apps.length && <Empty>创建应用并分配权限，即可使用开放接口</Empty>}
        {data.apps.map((a) => (
          <div className="record" key={a.id}>
            <strong className="grow">{a.name}</strong>
            <span>{a.scopes.join(' · ')}</span>
            <span>{a.qps} QPS</span>
            <Delete kind="apps" item={a} />
          </div>
        ))}
      </section>
      <section>
        <div className="heading">
          <h2>Webhook 回调</h2>
          <button onClick={() => edit(null)}>
            <Plus />
            添加回调
          </button>
        </div>
        {data.webhooks.map((h) => (
          <div className="record" key={h.id}>
            <div className="grow">
              <strong>{h.name}</strong>
              <small>{h.events.join(', ')}</small>
            </div>
            <span className="tag">{h.format}</span>
            <Action
              run={async () => {
                await request('webhooks/' + h.id + '/test', {})
                refresh()
                notice('测试已加入投递队列')
              }}
            >
              发送测试
            </Action>
            <button onClick={() => edit(h)}>编辑</button>
            <Delete kind="webhooks" item={h} />
          </div>
        ))}
        <h3 className="mt-5">投递记录</h3>
        {!data.deliveries.length && <small>暂无投递记录</small>}
        {data.deliveries.map((d) => (
          <div className="record" key={d.id}>
            <div className="grow">
              {d.event} · {data.webhooks.find((h) => h.id === d.webhook_id)?.name ?? d.webhook_id}
              <small>
                {time(d.created)} {d.error}
              </small>
            </div>
            <span>
              {d.attempts} 次 · {{ failed: '失败', pending: '待投递', delivered: '已送达' }[d.status]}
            </span>
            {d.status === 'failed' && (
              <Action
                run={async () => {
                  await request('deliveries/' + d.id + '/retry', {})
                  refresh()
                }}
              >
                重试
              </Action>
            )}
          </div>
        ))}
      </section>
      <section className="stack">
        <div className="heading">
          <h2>接入示例</h2>
          <a href="/openapi.json" target="_blank" rel="noreferrer">
            OpenAPI 文档
          </a>
        </div>
        <div className="row">
          {Object.keys(examples).map((k) => (
            <button key={k} aria-pressed={sdk === k} onClick={() => setSdk(k as typeof sdk)}>
              {k}
            </button>
          ))}
        </div>
        <small>将具备 {sdk === 'curl' ? 'run' : 'chat'} 权限的应用密钥设为环境变量 OMNI_KEY</small>
        <pre>{examples[sdk]}</pre>
      </section>
      {app && (
        <Modal title="创建应用" close={() => setApp(false)}>
          <Form
            label="生成密钥"
            submit={async (f) => {
              const scopes = f.getAll('scope').map(String)
              if (!scopes.length) throw Error('至少选择一项权限')
              const a = await save('apps', {
                name: str(f, 'name'),
                scopes,
                qps: Number(f.get('qps')),
                callback_id: str(f, 'callback') || undefined,
              })
              setApp(false)
              setKey(a.key!)
              refresh()
            }}
          >
            <label>
              应用名称
              <input name="name" required />
            </label>
            <label>
              每秒请求上限
              <input name="qps" type="number" min="1" max="10000" defaultValue="10" required />
            </label>
            <fieldset>
              <legend>接口权限</legend>
              <div className="row">
                {['chat', 'embed', 'kb', 'infer', 'run', 'jobs'].map((s) => (
                  <label className="check" key={s}>
                    <input name="scope" type="checkbox" value={s} />
                    {s}
                  </label>
                ))}
              </div>
            </fieldset>
            <label>
              任务回调
              <select name="callback">
                <option value="">无</option>
                <Options items={data.webhooks} />
              </select>
            </label>
          </Form>
        </Modal>
      )}
      {key && (
        <Modal title="密钥仅显示一次，请立即保存" close={() => setKey('')}>
          <pre>{key}</pre>
          <Action
            run={async () => {
              await navigator.clipboard.writeText(key)
              setKey('')
              notice('已复制密钥')
            }}
          >
            <Copy />
            复制并关闭
          </Action>
        </Modal>
      )}
      {hook !== undefined && (
        <Modal title="配置回调" close={() => edit(undefined)}>
          <Form
            label="保存回调"
            submit={async (f) => {
              await save('webhooks', {
                ...identity(f, data.webhooks, hook ?? undefined),
                url: str(f, 'url'),
                format: str(f, 'format') as Hook['format'],
                secret: str(f, 'secret') || undefined,
                events: csv(str(f, 'events')),
              })
              refresh()
              edit(undefined)
            }}
          >
            <Identity item={hook ?? undefined} />
            <label>
              回调地址
              <input type="url" name="url" required defaultValue={hook?.url} />
            </label>
            <label>
              签名密钥
              <input type="password" name="secret" placeholder="留空保留原密钥" />
            </label>
            <label>
              消息格式
              <select name="format" defaultValue={hook?.format}>
                {['json', 'dingtalk', 'feishu', 'wecom'].map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </label>
            <label>
              订阅事件（逗号分隔，* 表示全部）
              <input
                name="events"
                required
                defaultValue={hook?.events.join(',') ?? 'alert.confirmed,pipeline.completed'}
              />
            </label>
          </Form>
        </Modal>
      )}
    </div>
  )
}
