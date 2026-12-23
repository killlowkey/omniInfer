import { useState } from 'react'
import { Cctv, ChevronRight, HardDrive, Plus, Radio } from 'lucide-react'
import { request, save, type Worker, type Stream } from './api'
import {
  Action,
  Delete,
  Empty,
  Form,
  identity,
  Identity,
  Json,
  Modal,
  Options,
  str,
  time,
  useConsole,
} from './ui'

export function Logs({ short = false }: { short?: boolean }) {
  const { data, live } = useConsole()
  const [filter, setFilter] = useState('')
  const list = data.events.filter((e) => e.event.includes(filter)).slice(0, short ? 5 : 100)
  return (
    <section>
      <div className="heading">
        <h2>最新事件</h2>
        {short ? (
          <a href="#streams">查看全部</a>
        ) : (
          <input
            type="search"
            placeholder="筛选事件类型"
            aria-label="筛选事件"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
        )}
        <small className="row">
          <Radio />
          {live}
        </small>
      </div>
      {!list.length && <Empty>暂无匹配事件，运行流程后可在这里查看</Empty>}
      {list.map((e) => (
        <details key={e.id}>
          <summary>
            <span className={'dot ' + (e.event.includes('failed') ? 'bad' : '')} />
            {e.event}
            <small className="ml-auto">{time(e.created)}</small>
            <ChevronRight />
          </summary>
          <Json value={e.data} />
        </details>
      ))}
    </section>
  )
}
export function online(n: Worker) {
  const now = Date.now() / 1000
  return now - n.seen <= 20 && (n.disabled_until ?? 0) <= now
}
export function Nodes() {
  const { data } = useConsole()
  return (
    <div className="stack">
      {!data.nodes.length && (
        <section>
          <Empty>还没有节点上报心跳，请启动推理 Worker</Empty>
        </section>
      )}
      {data.nodes.map((n) => (
        <section key={n.id}>
          <div className="heading">
            <h2>{n.id}</h2>
            <span className={online(n) ? 'ok' : 'muted'}>{online(n) ? '可调度' : '暂不可用'}</span>
            <small>{n.url}</small>
            <small>心跳 {time(n.seen)}</small>
          </div>
          {n.devices.map((d, i) => (
            <div className="record" key={i}>
              <span className="tile">
                <HardDrive />
              </span>
              <strong className="grow">{d.name}</strong>
              <span className="tag">{d.kind}</span>
              <span>可用内存 {d.free_mb.toLocaleString()} MB</span>
            </div>
          ))}
          <div className="row mt-4">
            CPU 负载 {(n.load * 100).toFixed(1)}%　插件 {n.plugins.join('、') || '无'}
          </div>
        </section>
      ))}
    </div>
  )
}
export function Streams() {
  const { data, refresh } = useConsole()
  const [item, edit] = useState<Stream | null>()
  return (
    <div className="stack">
      <section>
        <div className="heading">
          <h2>视频源</h2>
          <button className="primary" onClick={() => edit(null)}>
            <Plus />
            新建视频流
          </button>
        </div>
        {!data.streams.length && <Empty>添加 synthetic 演示流或接入摄像头，触发自动推理</Empty>}
        {data.streams.map((s) => (
          <div key={s.id} className="record">
            <span className="tile">
              <Cctv />
            </span>
            <div className="grow">
              <strong>{s.name}</strong>
              <small>
                {s.algorithm_id} → {s.pipeline_id} · {s.fps} FPS
              </small>
            </div>
            <span className={s.running ? 'ok' : 'muted'}>{s.running ? '运行中' : '已停止'}</span>
            <div className="row">
              <Action
                run={async () => {
                  await request('streams/' + s.id + (s.running ? '/stop' : '/start'), {})
                  refresh()
                }}
              >
                {s.running ? '停止' : '启动'}
              </Action>
              <button disabled={s.running} onClick={() => edit(s)}>
                编辑
              </button>
              <Delete kind="streams" item={s} disabled={s.running} />
            </div>
          </div>
        ))}
      </section>
      <Logs />
      {item !== undefined && (
        <Modal title={item ? '编辑视频流' : '新建视频流'} close={() => edit(undefined)}>
          <Form
            label="保存视频流"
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
            }}
          >
            <Identity item={item ?? undefined} />
            <label>
              视频地址（synthetic 为演示流）
              <input name="url" required defaultValue={item?.url ?? 'synthetic'} />
            </label>
            <div className="pair">
              <label>
                触发算法
                <select name="algorithm" required defaultValue={item?.algorithm_id ?? 'detector'}>
                  <Options items={data.algorithms} />
                </select>
              </label>
              <label>
                联动流程
                <select name="pipeline" required defaultValue={item?.pipeline_id ?? 'security'}>
                  <Options items={data.pipelines} />
                </select>
              </label>
              <label>
                每秒采样帧数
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
                冷却时间（秒）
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
                触发阈值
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
                帧差阈值
                <input name="diff" type="number" min="0" max="1" step="any" defaultValue={item?.diff ?? 0} />
              </label>
            </div>
          </Form>
        </Modal>
      )}
    </div>
  )
}
