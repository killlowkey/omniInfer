import { useState } from 'react'
import { Boxes, Cpu, FlaskConical, Plus, RefreshCcw } from 'lucide-react'
import { request, save, type Algorithm, type Model } from './api'
import {
  Action,
  csv,
  Delete,
  Empty,
  Form,
  identity,
  Identity,
  Json,
  Modal,
  Options,
  readImage,
  str,
  Upload,
  useConsole,
} from './ui'

type Kind = 'models' | 'algorithms'
type Item = Model | Algorithm
const cvEngines = ['onnx', 'ultralytics']
function Editor({ kind, item, close }: { kind: Kind; item?: Item; close: () => void }) {
  const { data, notice, refresh } = useConsole()
  const model = kind === 'models'
  const m = item as Model | undefined,
    a = item as Algorithm | undefined
  const [engine, setEngine] = useState<string>(item?.engine ?? (model ? 'openai' : 'onnx'))
  const weights = cvEngines.includes(engine)
  const engines = model
    ? ['openai', 'anthropic', 'vllm', ...cvEngines, 'mock']
    : [...cvEngines, 'plugin', 'http', 'mock']
  return (
    <Modal title={(item ? '编辑' : '添加') + (model ? '模型' : '算法')} close={close}>
      <Form
        label="保存配置"
        submit={async (f) => {
          const config = {
            ...identity(f, data[kind], item),
            ...(weights
              ? {
                  path: str(f, 'path'),
                  device: str(f, 'device') as 'cpu' | 'cuda',
                  labels: csv(str(f, 'labels')),
                }
              : {}),
          }
          if (model)
            await save('models', {
              ...config,
              engine: engine as Model['engine'],
              type: weights ? 'cv' : (str(f, 'type') as Model['type']),
              base_url: str(f, 'base_url') || undefined,
              model: str(f, 'model') || undefined,
              key_env: str(f, 'key_env') || undefined,
              fallback_id: str(f, 'fallback_id') || undefined,
            })
          else
            await save('algorithms', {
              ...config,
              engine: engine as Algorithm['engine'],
              threshold: Number(f.get('threshold')),
              plugin: str(f, 'plugin') || undefined,
              url: str(f, 'url') || undefined,
            })
          close()
          refresh()
          notice('已保存配置')
        }}
      >
        <Identity item={item} />
        <div className="pair">
          <label>
            推理引擎
            <select value={engine} onChange={(e) => setEngine(e.target.value)}>
              {engines.map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </label>
          {weights && (
            <label>
              运行设备
              <select name="device" defaultValue={item?.device}>
                <option>cpu</option>
                <option>cuda</option>
              </select>
            </label>
          )}
          {model && !weights && (
            <label>
              模型类型
              <select name="type" defaultValue={m?.type}>
                <option>llm</option>
                <option>vlm</option>
                <option>embedding</option>
                {engine === 'mock' && <option>cv</option>}
              </select>
            </label>
          )}
        </div>
        {weights && (
          <>
            <label>
              节点上的权重路径
              <input
                required
                name="path"
                defaultValue={item?.path}
                placeholder={engine === 'onnx' ? 'detector.onnx' : 'detector.pt'}
              />
            </label>
            <label>
              分类标签（按索引顺序）
              <input name="labels" placeholder="person, car" defaultValue={item?.labels?.join(', ')} />
            </label>
          </>
        )}
        {model && !weights && engine !== 'mock' && (
          <>
            <label>
              上游模型名称
              <input name="model" defaultValue={m?.model} required />
            </label>
            <label>
              服务地址
              <input
                name="base_url"
                type="url"
                defaultValue={m?.base_url}
                placeholder="留空使用引擎默认地址"
              />
            </label>
            <label>
              密钥环境变量名
              <input
                name="key_env"
                pattern="[A-Za-z_][A-Za-z0-9_]*"
                defaultValue={m?.key_env}
                placeholder="OPENAI_API_KEY"
              />
            </label>
          </>
        )}
        {model && !weights && (
          <label>
            备用模型
            <select name="fallback_id" defaultValue={m?.fallback_id}>
              <option value="">不启用</option>
              <Options items={data.models.filter((x) => x.id !== item?.id)} />
            </select>
          </label>
        )}
        {engine === 'plugin' && (
          <label>
            插件名称
            <input list="plugins" name="plugin" defaultValue={a?.plugin} required />
            <datalist id="plugins">
              {[...new Set(data.nodes.flatMap((n) => n.plugins))].map((p) => (
                <option key={p}>{p}</option>
              ))}
            </datalist>
          </label>
        )}
        {engine === 'http' && (
          <label>
            HTTP 接口
            <input type="url" name="url" defaultValue={a?.url} required />
          </label>
        )}
        {!model && (
          <label>
            置信度阈值
            <input
              type="number"
              min="0"
              max="1"
              step="0.01"
              name="threshold"
              defaultValue={a?.threshold ?? 0.25}
              required
            />
          </label>
        )}
      </Form>
    </Modal>
  )
}

function Test({ kind, item, close }: { kind: Kind; item: Item; close: () => void }) {
  const { refresh } = useConsole()
  const [result, setResult] = useState<unknown>()
  const type =
    kind === 'algorithms' || cvEngines.includes(item.engine) ? 'cv' : ((item as Model).type ?? 'llm')
  return (
    <Modal title={'在线测试 · ' + item.name} close={close}>
      <Form
        label="开始测试"
        submit={async (f) => {
          setResult(undefined)
          const model = item.id,
            text = str(f, 'text'),
            image = await readImage(f, type === 'vlm')
          if (type === 'cv') setResult(await request(kind + '/' + model + '/test', { image }))
          else if (type === 'embedding') setResult(await request('/v1/embeddings', { model, input: text }))
          else {
            const content = image
              ? [
                  { type: 'text', text },
                  { type: 'image_url', image_url: { url: image } },
                ]
              : text
            setResult(
              await request('/v1/chat/completions', {
                model,
                messages: [{ role: 'user', content }],
                stream: false,
                max_tokens: 1024,
              }),
            )
          }
          refresh()
        }}
      >
        {type !== 'cv' && (
          <label>
            输入内容
            <textarea
              name="text"
              defaultValue={type === 'vlm' ? '描述图中的内容' : '你好，请介绍一下自己。'}
              required
            />
          </label>
        )}
        {(type === 'cv' || type === 'vlm') && <Upload />}
      </Form>
      <Json value={result} />
    </Modal>
  )
}

export default function Catalog({ kind }: { kind: Kind }) {
  const { data, refresh, notice } = useConsole()
  const [editor, setEditor] = useState<Item | null>()
  const [test, setTest] = useState<Item>()
  const [filter, setFilter] = useState('')
  const model = kind === 'models',
    name = model ? '模型' : '算法',
    Icon = model ? Boxes : Cpu
  const items = data[kind].filter((i) =>
    [i.name, i.id, i.engine].join(' ').toLowerCase().includes(filter.toLowerCase()),
  )
  return (
    <section>
      <div className="heading">
        <input
          type="search"
          placeholder={'搜索' + name + '名称、ID 或引擎'}
          aria-label="搜索"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
        <div className="row">
          {!model && (
            <Action
              run={async () => {
                const r = await request<{ plugins: string[] }>('algorithms/reload', {})
                notice('已重载插件 · ' + (r.plugins.join('、') || '无可用插件'))
                refresh()
              }}
            >
              <RefreshCcw />
              重载插件
            </Action>
          )}
          <button className="primary" onClick={() => setEditor(null)}>
            <Plus />
            添加{name}
          </button>
        </div>
      </div>
      {items.map((i) => {
        const m = i as Model,
          a = i as Algorithm
        return (
          <div className="record" key={i.id}>
            <span className="tile">
              <Icon />
            </span>
            <div className="grow">
              <strong>{i.name}</strong>
              <small>{i.id}</small>
            </div>
            <span className="tag">{i.engine}</span>
            <div className="grow">
              {model ? m.type?.toUpperCase() : a.plugin || a.url || i.path || '演示检测'}
              <small>
                {model ? (m.deployed_on ? '已部署到 ' + m.deployed_on : m.model || m.path) : i.device}
              </small>
            </div>
            <div className="row">
              {model && (m.type === 'cv' || cvEngines.includes(m.engine)) && (
                <Action
                  run={async () => {
                    await request('models/' + i.id + (m.deployed_on ? '/unload' : '/load'), {})
                    refresh()
                    notice(m.deployed_on ? '已卸载' : '已部署')
                  }}
                >
                  {m.deployed_on ? '卸载' : '部署'}
                </Action>
              )}
              <button onClick={() => setTest(i)}>
                <FlaskConical />
                在线测试
              </button>
              <button disabled={!!m.deployed_on} onClick={() => setEditor(i)}>
                编辑
              </button>
              <Delete kind={kind} item={i} disabled={!!m.deployed_on} />
            </div>
          </div>
        )
      })}
      {!items.length && <Empty>{filter ? '没有匹配的记录' : '添加' + name + '后即可在线测试'}</Empty>}
      {editor !== undefined && (
        <Editor item={editor ?? undefined} kind={kind} close={() => setEditor(undefined)} />
      )}
      {test && <Test item={test} kind={kind} close={() => setTest(undefined)} />}
    </section>
  )
}
