import { Component, lazy, Suspense, useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import {
  AlertCircle,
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
  Monitor,
  Moon,
  RefreshCw,
  ScrollText,
  Search,
  Server,
  Sparkles,
  Sun,
  Workflow,
  X,
} from 'lucide-react'
import {
  ApiError,
  eventStream,
  getBootstrap,
  isLocalHost,
  load,
  loadSlice,
  setToken,
  token,
  type Data,
  type Log,
} from './api'
import {
  Console,
  Form,
  isWorkerOnline,
  Modal,
  Spotlight,
  str,
  type SpotlightAction,
  type ThemePref,
  type Toast,
} from './ui'
import Overview from './Overview'
import Playground from './Playground'
import Catalog from './Catalog'
import Knowledge from './Knowledge'
import { Nodes, Streams } from './Operations'
import Platform from './Platform'
import SystemLogs from './SystemLogs'
import './style.css'

const Flows = lazy(() => import('./Flows'))

type PageId =
  | 'overview'
  | 'playground'
  | 'pipelines'
  | 'streams'
  | 'models'
  | 'algorithms'
  | 'knowledge'
  | 'platform'
  | 'nodes'
  | 'logs'

const PAGE_META: Record<
  PageId,
  { title: string; group: string; icon: typeof LayoutDashboard }
> = {
  overview: { title: '总览', group: '工作台', icon: LayoutDashboard },
  playground: { title: '推理实验室', group: '工作台', icon: Sparkles },
  pipelines: { title: '流程编排', group: '编排与视觉', icon: Workflow },
  streams: { title: '视频流', group: '编排与视觉', icon: Cctv },
  models: { title: '模型与引擎', group: '资产中心', icon: Boxes },
  algorithms: { title: '算法与插件', group: '资产中心', icon: Cpu },
  knowledge: { title: '知识库', group: '资产中心', icon: BookOpen },
  platform: { title: '开放平台', group: '平台与算力', icon: Cable },
  nodes: { title: '集群算力', group: '平台与算力', icon: Server },
  logs: { title: '系统日志', group: '平台与算力', icon: ScrollText },
}

const NAV_GROUPS: { label: string; items: PageId[] }[] = [
  { label: '工作台', items: ['overview', 'playground'] },
  { label: '编排与视觉', items: ['pipelines', 'streams'] },
  { label: '资产中心', items: ['models', 'algorithms', 'knowledge'] },
  { label: '平台与算力', items: ['platform', 'nodes', 'logs'] },
]

const PAGE_IDS = Object.keys(PAGE_META) as PageId[]

function readThemePref(): ThemePref {
  const saved = localStorage.getItem('omni-theme')
  return saved === 'light' || saved === 'dark' || saved === 'system' ? saved : 'system'
}

function applyTheme(pref: ThemePref) {
  const dark =
    pref === 'dark' ||
    (pref === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches)
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
}

class ErrorBoundary extends Component<
  { resetKey: string; children: ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  componentDidUpdate(prevProps: { resetKey: string }) {
    if (prevProps.resetKey !== this.props.resetKey && this.state.error) {
      this.setState({ error: null })
    }
  }

  render() {
    if (this.state.error) {
      return (
        <section className="surface stack-sm" role="alert">
          <div className="row" style={{ gap: 8 }}>
            <AlertCircle style={{ color: 'var(--danger)' }} />
            <h2>页面渲染异常</h2>
          </div>
          <small className="mono">{this.state.error.message}</small>
          <div className="row">
            <button
              type="button"
              className="primary btn-sm"
              onClick={() => this.setState({ error: null })}
            >
              重试
            </button>
          </div>
        </section>
      )
    }
    return this.props.children
  }
}

function App() {
  const [route, setRoute] = useState(location.hash.slice(1))
  const page: PageId = PAGE_IDS.find((id) => id === route.split('/')[0]) ?? 'overview'
  const [data, setData] = useState<Data>()
  const [error, setError] = useState('')
  const [errorReqId, setErrorReqId] = useState<string>()
  const [authError, setAuthError] = useState(false)
  const [toast, setToast] = useState<Toast | null>(null)
  const [version, setVersion] = useState(0)
  const [pending, setPending] = useState(false)
  const [live, setLive] = useState<'connected' | 'connecting' | 'reconnecting'>('connecting')
  const [authModal, setAuthModal] = useState(false)
  const [spotlightOpen, setSpotlightOpen] = useState(false)
  const [menu, setMenu] = useState(false)
  const [theme, setThemeState] = useState<ThemePref>(readThemePref)

  const setTheme = useCallback((pref: ThemePref) => {
    setThemeState(pref)
    localStorage.setItem('omni-theme', pref)
    applyTheme(pref)
  }, [])

  useEffect(() => {
    applyTheme(theme)
    if (theme !== 'system') return
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const listener = () => applyTheme('system')
    mq.addEventListener('change', listener)
    return () => mq.removeEventListener('change', listener)
  }, [theme])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const typing = target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSpotlightOpen((v) => !v)
      } else if (!typing && e.key === '/' && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault()
        setSpotlightOpen(true)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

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
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', go)
    return () => window.removeEventListener('hashchange', go)
  }, [])

  useEffect(() => {
    if (!toast) return
    const t = setTimeout(() => setToast(null), 2800)
    return () => clearTimeout(t)
  }, [toast])

  useEffect(() => {
    if (!token) return
    const ctrl = new AbortController()
    let interval: number | undefined
    const stopPolling = () => {
      if (interval !== undefined) {
        clearInterval(interval)
        interval = undefined
      }
    }
    const handleErr = (e: unknown) => {
      if (ctrl.signal.aborted) return
      const isAuth =
        (e instanceof ApiError && e.status === 401) ||
        (e instanceof Error && e.message.includes('认证失败'))
      if (isAuth) {
        setAuthError(true)
        stopPolling()
      }
      setError(e instanceof Error ? e.message : String(e))
      setErrorReqId(e instanceof ApiError ? e.requestId : undefined)
    }
    const syncFull = async () => {
      try {
        const result = await load(ctrl.signal)
        if (!ctrl.signal.aborted) {
          setData(result)
          setError('')
          setErrorReqId(undefined)
          setAuthError(false)
        }
      } catch (e) {
        handleErr(e)
      } finally {
        if (!ctrl.signal.aborted) setPending(false)
      }
    }
    // Lightweight single-request background refresh via /api/v1/bootstrap
    // instead of firing 13 parallel endpoints every 12 seconds.
    const syncBootstrap = async () => {
      try {
        const boot = await getBootstrap(ctrl.signal)
        if (!ctrl.signal.aborted) {
          setData((prev) => {
            if (!prev) return prev
            const mergedEvents = [...boot.recent_events, ...prev.events]
              .filter((ev, idx, arr) => arr.findIndex((x) => x.id === ev.id) === idx)
              .slice(0, 500)
            return {
              ...prev,
              nodes: boot.nodes,
              metrics: boot.metrics,
              events: mergedEvents,
            }
          })
          setError('')
          setAuthError(false)
        }
      } catch (e) {
        handleErr(e)
      }
    }
    setPending(true)
    setAuthError(false)
    void syncFull()
    interval = window.setInterval(() => {
      if (!document.hidden) void syncBootstrap()
    }, 15000)
    return () => {
      ctrl.abort()
      stopPolling()
    }
  }, [version])

  // On-demand slice refresh when switching pages (only fetches the active page's dynamic state).
  useEffect(() => {
    if (!active || authError) return
    const PAGE_SLICES: Partial<Record<PageId, readonly (keyof Data)[]>> = {
      streams: ['streams', 'nodes'],
      nodes: ['nodes', 'streams'],
      pipelines: ['pipelines', 'runs'],
      platform: ['apps', 'webhooks', 'deliveries', 'jobs'],
      overview: ['streams', 'nodes', 'runs', 'metrics'],
    }
    const keys = PAGE_SLICES[page]
    if (!keys) return
    const ctrl = new AbortController()
    loadSlice(keys, ctrl.signal)
      .then((slice) => {
        if (!ctrl.signal.aborted) {
          setData((prev) => (prev ? { ...prev, ...slice } : prev))
        }
      })
      .catch(() => {
        // Ignore transient slice refresh errors; main bootstrap heartbeat reports status
      })
    return () => ctrl.abort()
  }, [page, active, authError])

  useEffect(() => {
    if (!active || authError) return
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
      if (e.event === 'stream.reconciled') {
        loadSlice(['streams'], ctrl.signal)
          .then((slice) => {
            if (!ctrl.signal.aborted) {
              setData((prev) => (prev ? { ...prev, ...slice } : prev))
            }
          })
          .catch(() => {})
      }
    }
    function connect() {
      const reconnect = (err?: unknown) => {
        if (ctrl.signal.aborted) return
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          setAuthError(true)
          setLive('reconnecting')
          return
        }
        setLive('reconnecting')
        retry = window.setTimeout(connect, 3000)
      }
      eventStream(ctrl.signal, receive, () => setLive('connected')).then(
        () => reconnect(),
        (err) => reconnect(err),
      )
    }
    connect()
    return () => {
      ctrl.abort()
      clearTimeout(retry)
    }
  }, [active, authError])

  const spotlightActions = useMemo<SpotlightAction[]>(() => {
    const list: SpotlightAction[] = PAGE_IDS.map((id) => ({
      id: `page:${id}`,
      label: PAGE_META[id].title,
      meta: PAGE_META[id].group,
      keywords: id,
      run: () => navigate('#' + id),
    }))
    list.push(
      { id: 'theme:light', label: '浅色主题', meta: '外观', keywords: 'light', run: () => setTheme('light') },
      { id: 'theme:dark', label: '深色主题', meta: '外观', keywords: 'dark', run: () => setTheme('dark') },
      { id: 'theme:system', label: '跟随系统', meta: '外观', keywords: 'auto system', run: () => setTheme('system') },
      { id: 'action:refresh', label: '刷新数据', meta: '操作', keywords: 'sync reload', run: refresh },
    )
    if (data) {
      for (const p of data.pipelines) {
        list.push({
          id: `pipe:${p.id}`,
          label: p.name,
          meta: '流程',
          keywords: `${p.id} pipeline`,
          run: () => navigate('#pipelines/' + p.id),
        })
      }
      for (const m of data.models) {
        list.push({
          id: `model:${m.id}`,
          label: m.name,
          meta: m.engine,
          keywords: `${m.id} model playground`,
          run: () => navigate('#playground/' + m.id),
        })
      }
      for (const a of data.algorithms) {
        list.push({
          id: `algo:${a.id}`,
          label: a.name,
          meta: '算法',
          keywords: `${a.id} ${a.engine}`,
          run: () => navigate('#algorithms'),
        })
      }
      for (const kb of data['knowledge-bases']) {
        list.push({
          id: `kb:${kb.id}`,
          label: kb.name,
          meta: '知识库',
          keywords: `${kb.id} kb`,
          run: () => navigate('#knowledge'),
        })
      }
    }
    return list
  }, [data, navigate, refresh, setTheme])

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
    if (id === 'nodes') {
      const real = data.nodes.filter((n) => !n.virtual)
      return `${real.filter(isWorkerOnline).length}/${real.length}`
    }
    return undefined
  }

  const meta = PAGE_META[page]
  const realNodes = data ? data.nodes.filter((n) => !n.virtual) : []
  const onlineWorkers = realNodes.filter(isWorkerOnline).length

  return (
    <>
      {menu && <button type="button" className="shade" aria-label="收起导航" onClick={() => setMenu(false)} />}
      <aside className={`rail ${menu ? 'open' : ''}`} aria-label="主导航">
        <div className="rail-brand">
          <img src="/mark.svg" alt="OmniInfer" />
          <strong>OmniInfer</strong>
          <button
            type="button"
            className="icon-btn rail-close"
            style={{ marginLeft: 'auto' }}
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
          <div className="theme-switch" role="group" aria-label="外观模式">
            {(
              [
                ['light', '浅色', Sun],
                ['dark', '深色', Moon],
                ['system', '自动', Monitor],
              ] as const
            ).map(([val, label, Icon]) => (
              <button
                key={val}
                type="button"
                aria-pressed={theme === val}
                onClick={() => setTheme(val)}
              >
                <Icon />
                {label}
              </button>
            ))}
          </div>

          <div className="rail-status">
            <span className={`dot ${error ? 'bad' : live === 'connected' ? 'pulse' : 'warn'}`} />
            <span>
              {error ? '连接异常' : live === 'connected' ? `${onlineWorkers} 节点在线` : '连接中'}
            </span>
          </div>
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
            <button
              type="button"
              className="spotlight-trigger"
              onClick={() => setSpotlightOpen(true)}
            >
              <Search style={{ width: 13, height: 13 }} />
              <span className="hide-sm">搜索</span>
              <span className="kbd hide-sm">⌘K</span>
            </button>
            <button
              type="button"
              className="icon-btn btn-sm"
              disabled={pending || !token}
              onClick={refresh}
              title="刷新"
              aria-label="刷新"
            >
              <RefreshCw className={pending ? 'animate-spin' : ''} />
            </button>
            <button
              type="button"
              className="btn-sm"
              onClick={() => setAuthModal(true)}
              aria-label="密钥"
            >
              <KeyRound />
              <span className="hide-sm">密钥</span>
            </button>
          </div>
        </header>

        {!token ? (
          <div className="auth-screen">
            <div className="auth-card">
              <div className="auth-hero">
                <img src="/mark.svg" alt="OmniInfer" />
                <h1>OmniInfer</h1>
              </div>
              <Form
                label="进入控制台"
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
                    defaultValue={isLocalHost ? 'local-admin' : ''}
                    placeholder={isLocalHost ? 'local-admin' : 'OMNI_ADMIN_KEY'}
                  />
                </label>
              </Form>
            </div>
          </div>
        ) : (
          <div className={`page-wrap ${page === 'pipelines' ? 'page-wide' : ''}`}>
            {page === 'overview' && (
              <div className="page-head">
                <h1>{meta.title}</h1>
                <div className="row">
                  <a className="button btn-sm" href="#playground">
                    <Sparkles />
                    推理实验室
                  </a>
                  <a className="button primary btn-sm" href="#pipelines">
                    <Workflow />
                    编排画布
                  </a>
                </div>
              </div>
            )}

            {error && (
              <div className="inline-alert" role="alert">
                <AlertCircle />
                <span className="grow">{error}</span>
                {errorReqId && (
                  <a className="button btn-sm mono" href={`#logs/${encodeURIComponent(errorReqId)}`}>
                    排查 {errorReqId}
                  </a>
                )}
                <button type="button" className="btn-sm" onClick={refresh}>
                  重试
                </button>
                <button type="button" className="btn-sm" onClick={() => setAuthModal(true)}>
                  更换密钥
                </button>
              </div>
            )}

            {data ? (
              <Console.Provider value={{ data, refresh, notice, live, navigate, theme, setTheme }}>
                <ErrorBoundary resetKey={route}>
                  <Suspense
                    fallback={
                      <div className="surface row" style={{ justifyContent: 'center', padding: 48 }}>
                        <LoaderCircle className="animate-spin" />
                        <span>加载中…</span>
                      </div>
                    }
                  >
                    {page === 'overview' ? (
                      <Overview />
                    ) : page === 'playground' ? (
                      <Playground key={route} />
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
                    ) : page === 'logs' ? (
                      <SystemLogs
                        initialRequestId={
                          route.startsWith('logs/')
                            ? decodeURIComponent(route.slice('logs/'.length))
                            : ''
                        }
                      />
                    ) : (
                      <Nodes />
                    )}
                  </Suspense>
                </ErrorBoundary>
              </Console.Provider>
            ) : (
              !error && (
                <div className="surface row" style={{ justifyContent: 'center', padding: 48 }}>
                  <LoaderCircle className="animate-spin" />
                  <span>连接中…</span>
                </div>
              )
            )}
          </div>
        )}
      </div>

      {authModal && (
        <Modal title="管理密钥" size="sm" close={() => setAuthModal(false)}>
          <Form
            label="保存"
            cancel={() => setAuthModal(false)}
            submit={async (f) => {
              const key = str(f, 'token')
              if (!key) throw Error('请输入管理密钥')
              setToken(key)
              setData(undefined)
              setError('')
              setAuthError(false)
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
                placeholder={isLocalHost ? 'local-admin' : '输入管理密钥'}
              />
            </label>
          </Form>
        </Modal>
      )}

      {spotlightOpen && (
        <Spotlight actions={spotlightActions} close={() => setSpotlightOpen(false)} />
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
