import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  AlertCircle,
  ArrowUpRight,
  BookOpen,
  Boxes,
  Cable,
  Cctv,
  CheckCircle2,
  ChevronRight,
  Cpu,
  KeyRound,
  LayoutDashboard,
  LoaderCircle,
  Menu,
  Network,
  RefreshCw,
  Server,
  Workflow,
  X,
} from 'lucide-react'
import { eventStream, isLocalHost, load, setToken, token, type Data, type Log } from './api'
import { Console, Form, isWorkerOnline, Modal, str, type Toast } from './ui'
import Overview from './Overview'
import Catalog from './Catalog'
import Knowledge from './Knowledge'
import { Nodes, Streams } from './Operations'
import Platform from './Platform'
import './style.css'

const Flows = lazy(() => import('./Flows'))

type PageId =
  | 'overview'
  | 'pipelines'
  | 'streams'
  | 'models'
  | 'algorithms'
  | 'knowledge'
  | 'platform'
  | 'nodes'

const PAGE_META: Record<
  PageId,
  { title: string; group: string; icon: typeof LayoutDashboard }
> = {
  overview: { title: '运行总览', group: '工作台', icon: LayoutDashboard },
  pipelines: { title: '流程编排', group: '推理编排', icon: Workflow },
  streams: { title: '视频流与告警', group: '推理编排', icon: Cctv },
  models: { title: '模型管理', group: '能力资产', icon: Boxes },
  algorithms: { title: '算法管理', group: '能力资产', icon: Cpu },
  knowledge: { title: '知识库', group: '能力资产', icon: BookOpen },
  platform: { title: '开放平台', group: '开放与算力', icon: Cable },
  nodes: { title: '计算节点', group: '开放与算力', icon: Server },
}

const NAV_GROUPS: { label: string; items: PageId[] }[] = [
  { label: '工作台', items: ['overview'] },
  { label: '推理编排', items: ['pipelines', 'streams'] },
  { label: '能力资产', items: ['models', 'algorithms', 'knowledge'] },
  { label: '开放与算力', items: ['platform', 'nodes'] },
]

const PAGE_IDS = Object.keys(PAGE_META) as PageId[]

function App() {
  const [route, setRoute] = useState(location.hash.slice(1))
  const page: PageId = PAGE_IDS.find((id) => id === route.split('/')[0]) ?? 'overview'
  const [data, setData] = useState<Data>()
  const [error, setError] = useState('')
  const [toast, setToast] = useState<Toast | null>(null)
  const [version, setVersion] = useState(0)
  const [pending, setPending] = useState(false)
  const [live, setLive] = useState<'connected' | 'connecting' | 'reconnecting'>('connecting')
  const [authModal, setAuthModal] = useState(false)
  const [menu, setMenu] = useState(false)

  const refresh = useCallback(() => setVersion((v) => v + 1), [])
  const notice = useCallback((message: string, tone: Toast['tone'] = 'info') => {
    setToast({ message, tone })
  }, [])
  const navigate = useCallback((hash: string) => {
    location.hash = hash
  }, [])

  const active = !!data

  useEffect(() => {
    const go = () => {
      setRoute(location.hash.slice(1))
      setMenu(false)
    }
    window.addEventListener('hashchange', go)
    return () => window.removeEventListener('hashchange', go)
  }, [])

  useEffect(() => {
    if (!toast) return
    const t = setTimeout(() => setToast(null), 3600)
    return () => clearTimeout(t)
  }, [toast])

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
        if (!ctrl.signal.aborted) setError(e instanceof Error ? e.message : String(e))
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
    let retry: number | undefined
    function receive(e: Log) {
      setData((d) =>
        d
          ? {
              ...d,
              events: [e, ...d.events.filter((v) => v.id !== e.id)].slice(0, 500),
            }
          : d,
      )
    }
    function connect() {
      const reconnect = () => {
        if (ctrl.signal.aborted) return
        setLive('reconnecting')
        retry = window.setTimeout(connect, 3000)
      }
      eventStream(ctrl.signal, receive, () => setLive('connected')).then(reconnect, reconnect)
    }
    connect()
    return () => {
      ctrl.abort()
      clearTimeout(retry)
    }
  }, [active])

  function badgeCount(id: PageId): string | undefined {
    if (!data) return undefined
    if (id === 'pipelines') return String(data.pipelines.length)
    if (id === 'streams') {
      const running = data.streams.filter((s) => s.running).length
      return running ? `${running}/${data.streams.length}` : String(data.streams.length)
    }
    if (id === 'models') return String(data.models.length)
    if (id === 'algorithms') return String(data.algorithms.length)
    if (id === 'knowledge') return String(data['knowledge-bases'].length)
    if (id === 'nodes') return `${data.nodes.filter(isWorkerOnline).length}/${data.nodes.length}`
    return undefined
  }

  const meta = PAGE_META[page]
  const onlineWorkers = data ? data.nodes.filter(isWorkerOnline).length : 0

  return (
    <>
      {menu && <button type="button" className="shade" aria-label="收起导航" onClick={() => setMenu(false)} />}
      <aside className={`rail ${menu ? 'open' : ''}`} aria-label="主导航">
        <div className="rail-brand">
          <img src="/mark.svg" alt="OmniInfer" />
          <div className="rail-brand-text">
            <strong>OmniInfer</strong>
          </div>
          <button
            type="button"
            className="icon-btn rail-close"
            onClick={() => setMenu(false)}
            aria-label="关闭导航"
          >
            <X />
          </button>
        </div>

        {NAV_GROUPS.map((group) => (
          <div className="rail-group" key={group.label}>
            <div className="rail-group-title">{group.label}</div>
            {group.items.map((id) => {
              const Icon = PAGE_META[id].icon
              const count = badgeCount(id)
              return (
                <a
                  key={id}
                  href={'#' + id}
                  className="rail-link"
                  aria-current={page === id ? 'page' : undefined}
                  onClick={() => setMenu(false)}
                >
                  <Icon />
                  <span>{PAGE_META[id].title}</span>
                  {count !== undefined && <span className="rail-count">{count}</span>}
                </a>
              )
            })}
          </div>
        ))}

        <div className="rail-footer">
          <div className="rail-status">
            <span
              className={`dot ${
                error ? 'bad' : live === 'connected' ? 'pulse' : 'warn'
              }`}
            />
            <span>
              {error
                ? '控制面异常'
                : live === 'connected'
                  ? `实时推送已连接 · ${onlineWorkers} 节点`
                  : '等待实时推送'}
            </span>
          </div>
          <a href="/openapi.json" target="_blank" rel="noreferrer" className="rail-link">
            <Network />
            <span>OpenAPI 规范</span>
            <ArrowUpRight style={{ marginLeft: 'auto', opacity: 0.6 }} />
          </a>
        </div>
      </aside>

      <div className="shell-main">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn mobile-menu-btn"
              aria-label="展开导航"
              onClick={() => setMenu(true)}
            >
              <Menu />
            </button>
            <div className="breadcrumb">
              <span className="hide-sm">{meta.group}</span>
              <ChevronRight className="hide-sm" />
              <strong>{meta.title}</strong>
            </div>
          </div>

          <div className="topbar-right">
            <span className="status-pill hide-sm">
              <i className={`dot ${error ? 'bad' : data ? '' : 'warn'}`} />
              {error ? '连接异常' : data ? '控制面正常' : '未连接'}
            </span>
            <button
              type="button"
              className="btn-sm"
              disabled={pending || !token}
              onClick={refresh}
              title="立即同步最新状态"
            >
              <RefreshCw className={pending ? 'animate-spin' : ''} />
              <span className="hide-sm">刷新</span>
            </button>
            <button
              type="button"
              className="btn-sm"
              onClick={() => setAuthModal(true)}
              aria-label="管理密钥"
            >
              <KeyRound />
              <span className="hide-sm">管理密钥</span>
            </button>
          </div>
        </header>

        {!token ? (
          <div className="auth-screen">
            <div className="auth-card">
              <div className="row" style={{ gap: 12 }}>
                <img src="/mark.svg" alt="" style={{ width: 34, height: 34 }} />
                <h1 style={{ fontSize: 20 }}>连接 OmniInfer</h1>
              </div>
              <Form
                label="连接"
                submit={async (f) => {
                  const key = str(f, 'token')
                  if (!key) throw Error('请输入管理密钥')
                  setToken(key)
                  setData(undefined)
                  refresh()
                }}
              >
                <label>
                  <span>管理密钥</span>
                  <input
                    type="password"
                    name="token"
                    required
                    autoFocus
                    placeholder={isLocalHost ? '默认 local-admin' : 'OMNI_ADMIN_KEY'}
                  />
                </label>
              </Form>
            </div>
          </div>
        ) : (
          <div className={`page-wrap ${page === 'pipelines' ? 'page-wide' : ''}`}>
            <div className="page-head">
              <h1>{meta.title}</h1>
              {page === 'overview' && (
                <div className="row">
                  <a className="button" href="#streams">
                    <Cctv />
                    视频流监控
                  </a>
                  <a className="button primary" href="#pipelines">
                    <Workflow />
                    编排推理流程
                  </a>
                </div>
              )}
            </div>

            {error && (
              <div className="inline-alert" role="alert">
                <AlertCircle />
                <span className="grow">{error}</span>
                <button type="button" className="btn-sm" onClick={refresh}>
                  重试连接
                </button>
                <button type="button" className="btn-sm" onClick={() => setAuthModal(true)}>
                  更换密钥
                </button>
              </div>
            )}

            {data ? (
              <Console.Provider value={{ data, refresh, notice, live, navigate }}>
                <Suspense
                  fallback={
                    <div className="surface row" style={{ justifyContent: 'center', padding: 48 }}>
                      <LoaderCircle className="animate-spin" />
                      <span>正在加载流程编排画布…</span>
                    </div>
                  }
                >
                  {page === 'overview' ? (
                    <Overview />
                  ) : page === 'pipelines' ? (
                    <Flows key={route} />
                  ) : page === 'streams' ? (
                    <Streams />
                  ) : page === 'models' || page === 'algorithms' ? (
                    <Catalog key={page} kind={page} />
                  ) : page === 'knowledge' ? (
                    <Knowledge />
                  ) : page === 'platform' ? (
                    <Platform />
                  ) : (
                    <Nodes />
                  )}
                </Suspense>
              </Console.Provider>
            ) : (
              !error && (
                <div className="surface row" style={{ justifyContent: 'center', padding: 48 }}>
                  <LoaderCircle className="animate-spin" />
                  <span>正在同步平台资源与运行指标…</span>
                </div>
              )
            )}
          </div>
        )}
      </div>

      {authModal && (
        <Modal title="管理密钥" size="sm" close={() => setAuthModal(false)}>
          <Form
            label="保存并重连"
            cancel={() => setAuthModal(false)}
            submit={async (f) => {
              const key = str(f, 'token')
              if (!key) throw Error('请输入管理密钥')
              setToken(key)
              setData(undefined)
              setError('')
              refresh()
              setAuthModal(false)
              notice('已更新管理密钥', 'success')
            }}
          >
            <label>
              <span>OMNI_ADMIN_KEY</span>
              <input
                type="password"
                name="token"
                required
                defaultValue={token}
                placeholder={isLocalHost ? '默认 local-admin' : '输入管理密钥'}
              />
            </label>
          </Form>
        </Modal>
      )}

      {toast && (
        <div role="status" className={`toast ${toast.tone ? 'toast-' + toast.tone : ''}`}>
          {toast.tone === 'success' ? (
            <CheckCircle2 />
          ) : toast.tone === 'error' ? (
            <AlertCircle />
          ) : null}
          <span>{toast.message}</span>
        </div>
      )}
    </>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
