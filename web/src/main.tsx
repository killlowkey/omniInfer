import { lazy, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity,
  ArrowUpRight,
  Bell,
  BookOpen,
  Boxes,
  BrainCircuit,
  Cable,
  Cctv,
  ChevronRight,
  Cpu,
  Crop,
  Database,
  Eye,
  GitBranch,
  KeyRound,
  LayoutDashboard,
  Menu,
  Network,
  PackageCheck,
  PanelLeft,
  Play,
  RefreshCw,
  ScanLine,
  Server,
  ShieldCheck,
  Webhook,
  Workflow,
  X,
} from 'lucide-react'
import { eventStream, load, setToken, token, type Data, type Log } from './api'
import { Console, Form, Modal, str, useConsole } from './ui'
import Catalog from './Catalog'
import Knowledge from './Knowledge'
import { Logs, Nodes, online, Streams } from './Operations'
import Platform from './Platform'
import './style.css'

const Flows = lazy(() => import('./Flows'))
const pages = {
  overview: ['运行总览', LayoutDashboard],
  algorithms: ['算法管理', Cpu],
  models: ['模型管理', Boxes],
  knowledge: ['知识库', BookOpen],
  pipelines: ['流程编排', Workflow],
  streams: ['视频流与事件', Cctv],
  platform: ['开放平台', Cable],
  nodes: ['计算节点', Server],
} as const
const ids = Object.keys(pages) as (keyof typeof pages)[]
const stepIcons = {
  input: Play,
  algorithm: ScanLine,
  condition: GitBranch,
  roi_crop: Crop,
  kb_retrieve: Database,
  vlm_analyze: Eye,
  llm_reason: BrainCircuit,
  webhook_push: Webhook,
}

function Overview() {
  const { data } = useConsole()
  const m = data.metrics,
    algorithm = m.algorithm ?? 0,
    model = (m.chat ?? 0) + (m.embedding ?? 0),
    total = model + algorithm
  const proportion = total ? (model / total) * 100 : 0
  const stats = [
    ['推理调用', total, Activity, '模型与算法合计'],
    ['可调度节点', data.nodes.filter(online).length, Server, '已注册 ' + data.nodes.length + ' 个节点'],
    ['确认告警', m.alerts ?? 0, Bell, '运行中视频流 ' + data.streams.filter((s) => s.running).length],
    ['成功投递', m.delivered ?? 0, PackageCheck, '失败 ' + (m.failed ?? 0) + ' 次'],
  ] as const
  const scenes = [
    ['security', ShieldCheck],
    ['quality', ScanLine],
    ['qa', BookOpen],
  ] as const
  return (
    <div className="stack">
      <section className="stats">
        {stats.map(([label, n, Icon, hint], i) => (
          <div key={label} className={'stat tone' + i}>
            <div className="row">
              <Icon />
              {label}
            </div>
            <b>{n.toLocaleString()}</b>
            <small>{hint}</small>
          </div>
        ))}
      </section>
      <div className="dashboard">
        <section>
          <div className="heading">
            <h2>场景流程</h2>
            <a href="#pipelines">
              流程编排 <ChevronRight />
            </a>
          </div>
          {scenes.map(([id, Icon], i) => {
            const p = data.pipelines.find((v) => v.id === id)
            return (
              p && (
                <a className={'scene tone' + i} key={id} href={'#pipelines/' + id}>
                  <span className="tile">
                    <Icon />
                  </span>
                  <div>
                    <strong>{p.name}</strong>
                    <small>{p.nodes.length} 个节点</small>
                  </div>
                  <div className="mini">
                    {p.nodes.slice(0, 8).map((n) => {
                      const Glyph = stepIcons[n.type]
                      return (
                        <span key={n.id} title={n.type}>
                          <Glyph />
                        </span>
                      )
                    })}
                  </div>
                  <ArrowUpRight />
                </a>
              )
            )
          })}
          {!scenes.some(([id]) => data.pipelines.some((p) => p.id === id)) && (
            <a href="#pipelines">创建推理流程</a>
          )}
        </section>
        <section>
          <div className="heading">
            <h2>调用分布</h2>
            <small>累计调用</small>
          </div>
          <div className="distribution">
            <div
              className="ring"
              style={{
                background: total ? 'conic-gradient(#2862ee ' + proportion + '%,#12aa92 0)' : '#e8edf6',
              }}
            >
              <div>
                <b>{total.toLocaleString()}</b>
                <small>总调用</small>
              </div>
            </div>
            <div className="legend">
              {[
                ['模型', model],
                ['算法', algorithm],
              ].map(([k, v]) => (
                <div className="row" key={k}>
                  <i />
                  {k}
                  <strong>{Number(v).toLocaleString()}</strong>
                  <small>{total ? ((Number(v) / total) * 100).toFixed(1) + '%' : '—'}</small>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>
      <Logs short />
    </div>
  )
}
function App() {
  const [route, navigate] = useState(location.hash.slice(1))
  const page = ids.find((id) => id === route.split('/')[0]) ?? 'overview'
  const [data, setData] = useState<Data>(),
    [error, setError] = useState(''),
    [notice, setNotice] = useState('')
  const [version, setVersion] = useState(0),
    [pending, setPending] = useState(false)
  const [live, setLive] = useState('连接中'),
    [auth, setAuth] = useState(!token),
    [menu, setMenu] = useState(false)
  const refresh = () => setVersion((v) => v + 1)
  const active = !!data
  useEffect(() => {
    const go = () => {
      navigate(location.hash.slice(1))
      setMenu(false)
    }
    window.addEventListener('hashchange', go)
    return () => window.removeEventListener('hashchange', go)
  }, [])
  useEffect(() => {
    if (!notice) return
    const t = setTimeout(() => setNotice(''), 3600)
    return () => clearTimeout(t)
  }, [notice])
  useEffect(() => {
    if (!token) return
    const ctrl = new AbortController()
    const sync = async () => {
      try {
        const result = await load(ctrl.signal)
        if (!ctrl.signal.aborted) {
          setData(result)
          setError('')
        }
      } catch (e) {
        if (!ctrl.signal.aborted) setError(String(e))
      } finally {
        if (!ctrl.signal.aborted) setPending(false)
      }
    }
    setPending(true)
    void sync()
    const interval = setInterval(() => {
      if (!document.hidden) void sync()
    }, 12000)
    return () => {
      ctrl.abort()
      clearInterval(interval)
    }
  }, [version])
  useEffect(() => {
    if (!active) return
    const ctrl = new AbortController()
    let retry: number
    function receive(e: Log) {
      setData((d) => (d ? { ...d, events: [e, ...d.events.filter((v) => v.id !== e.id)].slice(0, 500) } : d))
    }
    function connect() {
      const reconnect = () => {
        if (ctrl.signal.aborted) return
        setLive('正在重连')
        retry = window.setTimeout(connect, 3000)
      }
      eventStream(ctrl.signal, receive, () => setLive('实时连接')).then(reconnect, reconnect)
    }
    connect()
    return () => {
      ctrl.abort()
      clearTimeout(retry)
    }
  }, [active])
  return (
    <>
      {menu && <button className="shade" aria-label="收起导航" onClick={() => setMenu(false)} />}
      <nav className={menu ? 'open' : ''}>
        <div className="brand">
          <img src="/mark.svg" alt="" />
          OmniInfer
          <button onClick={() => setMenu(false)} aria-label="关闭导航">
            <X />
          </button>
        </div>
        {ids.map((id, i) => {
          const [name, Icon] = pages[id]
          return (
            <div key={id}>
              {[1, 4, 6].includes(i) && (
                <small>{i === 1 ? '推理资源' : i === 4 ? '场景应用' : '平台管理'}</small>
              )}
              <a
                href={'#' + id}
                aria-current={page === id ? 'page' : undefined}
                onClick={() => setMenu(false)}
              >
                <Icon />
                {name}
              </a>
            </div>
          )
        })}
        <a href="/openapi.json" target="_blank" rel="noreferrer" className="mt-auto">
          <Network />
          接口文档
          <ArrowUpRight className="ml-auto" />
        </a>
      </nav>
      <main>
        <header>
          <div className="row">
            <button className="menu" aria-label="展开导航" onClick={() => setMenu(true)}>
              <Menu />
            </button>
            <PanelLeft className="desktop" />
            推理控制台
            <ChevronRight />
            {pages[page][0]}
          </div>
          <div className="row">
            <span className="health">
              <i className={'dot ' + (error ? 'bad' : '')} />
              {error ? '连接异常' : data ? '服务正常' : '等待连接'}
            </span>
            <button onClick={() => setAuth(true)} aria-label="管理密钥">
              <KeyRound />
              <span>管理密钥</span>
            </button>
          </div>
        </header>
        <div className="body stack">
          <div className="heading">
            <h1>{pages[page][0]}</h1>
            <div className="row">
              <button disabled={pending} onClick={refresh}>
                <RefreshCw className={pending ? 'animate-spin' : ''} />
                刷新
              </button>
              {page === 'overview' && (
                <a className="button primary" href="#pipelines">
                  <Workflow />
                  编排流程
                </a>
              )}
            </div>
          </div>
          {error && (
            <section className="row">
              <span role="alert">{error}</span>
              <button onClick={refresh}>重试</button>
              <button onClick={() => setAuth(true)}>更新密钥</button>
            </section>
          )}
          {data ? (
            <Console.Provider value={{ data, refresh, notice: setNotice, live }}>
              <Suspense fallback="正在加载编排画布…">
                {page === 'overview' ? (
                  <Overview />
                ) : page === 'algorithms' || page === 'models' ? (
                  <Catalog key={page} kind={page} />
                ) : page === 'knowledge' ? (
                  <Knowledge />
                ) : page === 'pipelines' ? (
                  <Flows key={route} />
                ) : page === 'streams' ? (
                  <Streams />
                ) : page === 'platform' ? (
                  <Platform />
                ) : (
                  <Nodes />
                )}
              </Suspense>
            </Console.Provider>
          ) : (
            !error && <small>{token ? '正在加载数据…' : '请输入管理密钥'}</small>
          )}
        </div>
      </main>
      {auth && (
        <Modal title="管理密钥" close={() => setAuth(false)}>
          <Form
            label="连接服务"
            submit={async (f) => {
              if (!str(f, 'token')) throw Error('请输入管理密钥')
              setToken(str(f, 'token'))
              setData(undefined)
              refresh()
              setAuth(false)
            }}
          >
            <label>
              管理员令牌
              <input type="password" name="token" required defaultValue={token} />
            </label>
            <small>仅在当前浏览器标签页中保存</small>
          </Form>
        </Modal>
      )}
      {notice && <div role="status">{notice}</div>}
    </>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
