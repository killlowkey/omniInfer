import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react'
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
  Monitor,
  Moon,
  Network,
  RefreshCw,
  Search,
  Server,
  Sparkles,
  Sun,
  Workflow,
  X,
} from 'lucide-react'
import { eventStream, isLocalHost, load, setToken, token, type Data, type Log } from './api'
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

const PAGE_META: Record<
  PageId,
  { title: string; subtitle: string; group: string; icon: typeof LayoutDashboard }
> = {
  overview: { title: '总览', subtitle: '集群并发规模、大小模型吞吐与快速体验', group: '工作台', icon: LayoutDashboard },
  playground: { title: '推理实验室', subtitle: '一键体验小模型视觉检测 + 多模态大模型复核与流式对话', group: '工作台', icon: Sparkles },
  pipelines: { title: '流程编排', subtitle: '可视化 DAG 编排、拖拽连线与单步轨迹透视', group: '编排与视觉', icon: Workflow },
  streams: { title: '视频流监控', subtitle: '实时标注预览、多目标追踪与 10万+ 并发流全景检索', group: '编排与视觉', icon: Cctv },
  models: { title: '引擎与模型', subtitle: '国际与国产推理引擎生态、云端大模型与本地权重管理', group: '资产中心', icon: Boxes },
  algorithms: { title: '算法与插件', subtitle: '视觉检测引擎、自定义 Python 插件在线编辑与热重载', group: '资产中心', icon: Cpu },
  knowledge: { title: '知识库', subtitle: '文档切片管理、混合检索与带引用问答', group: '资产中心', icon: BookOpen },
  platform: { title: '开放平台', subtitle: '应用密钥、签名 Webhook 与异步任务队列', group: '平台与算力', icon: Cable },
  nodes: { title: '集群与算力', subtitle: '异构 GPU/国产 NPU 算力池、一致性哈希与 10万+ 流压测', group: '平台与算力', icon: Server },
}

const NAV_GROUPS: { label: string; items: PageId[] }[] = [
  { label: '工作台', items: ['overview', 'playground'] },
  { label: '编排与视觉', items: ['pipelines', 'streams'] },
  { label: '资产中心', items: ['models', 'algorithms', 'knowledge'] },
  { label: '平台与算力', items: ['platform', 'nodes'] },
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
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSpotlightOpen((v) => !v)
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
    const t = setTimeout(() => setToast(null), 3200)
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

  const spotlightActions = useMemo<SpotlightAction[]>(() => {
    const list: SpotlightAction[] = PAGE_IDS.map((id) => ({
      id: `page:${id}`,
      label: PAGE_META[id].title,
      meta: PAGE_META[id].group,
      keywords: `${id} ${PAGE_META[id].subtitle}`,
      run: () => navigate('#' + id),
    }))
    list.push(
      { id: 'theme:light', label: '切换至浅色外观', meta: '外观', keywords: 'light theme', run: () => setTheme('light') },
      { id: 'theme:dark', label: '切换至深色外观', meta: '外观', keywords: 'dark theme', run: () => setTheme('dark') },
      { id: 'theme:system', label: '外观跟随系统', meta: '外观', keywords: 'auto system theme', run: () => setTheme('system') },
      { id: 'action:refresh', label: '立即刷新平台数据', meta: '操作', keywords: 'sync reload', run: refresh },
    )
    if (data) {
      for (const p of data.pipelines) {
        list.push({
          id: `pipe:${p.id}`,
          label: `打开流程 · ${p.name}`,
          meta: p.id,
          keywords: 'pipeline flow',
          run: () => navigate('#pipelines/' + p.id),
        })
      }
      for (const m of data.models) {
        list.push({
          id: `model:${m.id}`,
          label: `模型 · ${m.name}`,
          meta: m.engine,
          keywords: `${m.id} playground`,
          run: () => navigate('#playground/' + m.id),
        })
      }
      for (const kb of data['knowledge-bases']) {
        list.push({
          id: `kb:${kb.id}`,
          label: `知识库 · ${kb.name}`,
          meta: kb.id,
          keywords: 'knowledge rag',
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
            <small>Multimodal Console</small>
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
            <span
              className={`dot ${
                error ? 'bad' : live === 'connected' ? 'pulse' : 'warn'
              }`}
            />
            <span>
              {error
                ? '控制面异常'
                : live === 'connected'
                  ? `实时推送 · ${onlineWorkers} 节点在线`
                  : '正在连接实时推送'}
            </span>
          </div>

          <a href="/openapi.json" target="_blank" rel="noreferrer" className="rail-link">
            <Network />
            <span>OpenAPI 3.1</span>
            <ArrowUpRight style={{ marginLeft: 'auto', opacity: 0.55 }} />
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
            <button
              type="button"
              className="spotlight-trigger"
              onClick={() => setSpotlightOpen(true)}
            >
              <Search style={{ width: 14, height: 14 }} />
              <span className="hide-sm">搜索指令或资源</span>
              <span className="kbd hide-sm">⌘K</span>
            </button>
            <span className="status-pill hide-sm">
              <i className={`dot ${error ? 'bad' : data ? '' : 'warn'}`} />
              {error ? '连接异常' : data ? '在线' : '连接中'}
            </span>
            <button
              type="button"
              className="icon-btn btn-sm"
              disabled={pending || !token}
              onClick={refresh}
              title="立即刷新"
              aria-label="立即刷新"
            >
              <RefreshCw className={pending ? 'animate-spin' : ''} />
            </button>
            <button
              type="button"
              className="btn-sm"
              onClick={() => setAuthModal(true)}
              aria-label="管理密钥"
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
                <h1 style={{ fontSize: 22 }}>连接 OmniInfer</h1>
                <small>输入控制面管理密钥以进入多模态推理控制台</small>
              </div>
              <Form
                label="继续"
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
                    placeholder={isLocalHost ? '默认 local-admin' : 'OMNI_ADMIN_KEY'}
                  />
                </label>
              </Form>
            </div>
          </div>
        ) : (
          <div className={`page-wrap ${page === 'pipelines' ? 'page-wide' : ''}`}>
            <div className="page-head">
              <div className="page-head-copy">
                <h1>{meta.title}</h1>
                <small>{meta.subtitle}</small>
              </div>
              {page === 'overview' && (
                <div className="row">
                  <a className="button pill" href="#playground">
                    <Sparkles />
                    推理实验室
                  </a>
                  <a className="button primary pill" href="#pipelines">
                    <Workflow />
                    打开编排画布
                  </a>
                </div>
              )}
            </div>

            {error && (
              <div className="inline-alert" role="alert">
                <AlertCircle />
                <span className="grow">{error}</span>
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
                <Suspense
                  fallback={
                    <div className="surface row" style={{ justifyContent: 'center', padding: 56 }}>
                      <LoaderCircle className="animate-spin" />
                      <span>正在加载编排工作区…</span>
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
                  ) : (
                    <Nodes />
                  )}
                </Suspense>
              </Console.Provider>
            ) : (
              !error && (
                <div className="surface row" style={{ justifyContent: 'center', padding: 56 }}>
                  <LoaderCircle className="animate-spin" />
                  <span>正在同步平台状态…</span>
                </div>
              )
            )}
          </div>
        )}
      </div>

      {authModal && (
        <Modal title="管理密钥" subtitle="保存在当前会话存储中" size="sm" close={() => setAuthModal(false)}>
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
