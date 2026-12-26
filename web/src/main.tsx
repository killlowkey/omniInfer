import {
  Component,
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import { createRoot } from 'react-dom/client'
import {
  AlertCircle,
  BookOpen,
  Boxes,
  Cable,
  Cctv,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  Eye,
  EyeOff,
  FileCode2,
  KeyRound,
  LayoutDashboard,
  LoaderCircle,
  LogOut,
  Menu,
  Monitor,
  Moon,
  RefreshCw,
  ScrollText,
  Search,
  Server,
  ShieldAlert,
  Sparkles,
  Sun,
  UserCheck,
  Workflow,
  X,
} from 'lucide-react'
import {
  ApiError,
  changeAdminPassword,
  eventStream,
  getAlertStats,
  getAuthMe,
  getBootstrap,
  isLocalHost,
  listAppRequests,
  load,
  loadSlice,
  loginAdmin,
  logoutAdmin,
  type AuthUser,
  type Data,
  type Log,
} from './api'
import {
  ConfirmModalView,
  Console,
  DropdownMenu,
  Form,
  hasOpenOverlay,
  isWorkerOnline,
  Modal,
  Spotlight,
  str,
  type ConfirmOptions,
  type SpotlightAction,
  type ThemePref,
  type Toast,
  type ToastAction,
  type ToastItem,
  type UnsavedGuard,
} from './ui'
import Overview from './Overview'
import Playground from './Playground'
import AlertsPanel from './AlertsPanel'
import DataFlywheel from './DataFlywheel'
import Catalog from './Catalog'
import Knowledge from './Knowledge'
import { Nodes, Streams } from './Operations'
import Platform from './Platform'
import SystemLogs from './SystemLogs'
import './style.css'

const Flows = lazy(() => import('./Flows'))

type PageId =
  | 'overview'
  | 'alerts'
  | 'playground'
  | 'pipelines'
  | 'streams'
  | 'flywheel'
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
  alerts: { title: '告警复核', group: '工作台', icon: ShieldAlert },
  playground: { title: '推理实验室', group: '工作台', icon: Sparkles },
  pipelines: { title: '流程编排', group: '编排与视觉', icon: Workflow },
  streams: { title: '视频流', group: '编排与视觉', icon: Cctv },
  flywheel: { title: '数据飞轮', group: '资产中心', icon: Database },
  models: { title: '模型广场', group: '资产中心', icon: Boxes },
  algorithms: { title: '算法与插件', group: '资产中心', icon: Cpu },
  knowledge: { title: '知识库', group: '资产中心', icon: BookOpen },
  platform: { title: '开放平台', group: '平台与算力', icon: Cable },
  nodes: { title: '集群算力', group: '平台与算力', icon: Server },
  logs: { title: '系统日志', group: '平台与算力', icon: ScrollText },
}

const NAV_GROUPS: { label: string; items: PageId[] }[] = [
  { label: '工作台', items: ['overview', 'alerts', 'playground'] },
  { label: '编排与视觉', items: ['pipelines', 'streams'] },
  { label: '资产中心', items: ['flywheel', 'models', 'algorithms', 'knowledge'] },
  { label: '平台与算力', items: ['platform', 'nodes', 'logs'] },
]

const PAGE_IDS = Object.keys(PAGE_META) as PageId[]

function readThemePref(): ThemePref {
  const saved = localStorage.getItem('omni-theme')
  return saved === 'light' || saved === 'dark' || saved === 'system' ? saved : 'system'
}

function readRailCollapsed(): boolean {
  return localStorage.getItem('omni-rail-collapsed') === '1'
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

function PasswordInput({
  name,
  required,
  defaultValue,
  placeholder,
  minLength,
  autoComplete,
}: {
  name: string
  required?: boolean
  defaultValue?: string
  placeholder?: string
  minLength?: number
  autoComplete?: string
}) {
  const [visible, setVisible] = useState(false)
  return (
    <div className="password-field">
      <input
        type={visible ? 'text' : 'password'}
        name={name}
        required={required}
        defaultValue={defaultValue}
        placeholder={placeholder}
        minLength={minLength}
        autoComplete={autoComplete}
      />
      <button
        type="button"
        className="password-toggle"
        onClick={() => setVisible((v) => !v)}
        aria-label={visible ? '隐藏密码' : '显示密码'}
        title={visible ? '隐藏密码' : '显示密码'}
      >
        {visible ? <EyeOff /> : <Eye />}
      </button>
    </div>
  )
}

function AuthPortal({
  onLoggedIn,
  notice,
}: {
  onLoggedIn: (user: AuthUser) => void
  notice: (msg: string, tone?: Toast['tone']) => void
}) {
  return (
    <div className="auth-screen">
      <div className="auth-card">
        <div className="auth-hero">
          <img src="/mark.svg" alt="OmniInfer" />
          <h1>OmniInfer</h1>
          <small>多模态与视觉智能推理平台</small>
        </div>

        <Form
          label="登录控制台"
          submit={async (f) => {
            const username = str(f, 'username')
            const password = str(f, 'password')
            if (!username || !password) throw Error('请输入用户名和密码')
            const res = await loginAdmin(username, password)
            onLoggedIn({ username: res.username, role: res.role })
            notice(`欢迎回来，${res.username}`, 'success')
          }}
        >
          <label>
            <span>管理员账号</span>
            <input
              name="username"
              required
              autoFocus
              autoComplete="username"
              defaultValue="admin"
              placeholder="admin"
            />
          </label>
          <label>
            <span>密码</span>
            <PasswordInput
              name="password"
              required
              autoComplete="current-password"
              defaultValue={isLocalHost ? 'admin123' : ''}
              placeholder={isLocalHost ? '本地默认 admin123' : '输入管理员密码'}
            />
          </label>
        </Form>
      </div>
    </div>
  )
}

function ToastCard({
  item,
  onDismiss,
}: {
  item: ToastItem
  onDismiss: (id: string) => void
}) {
  const [paused, setPaused] = useState(false)
  const duration = item.durationMs ?? (item.tone === 'error' ? 6000 : 3200)

  useEffect(() => {
    if (paused) return
    const t = window.setTimeout(() => onDismiss(item.id), duration)
    return () => clearTimeout(t)
  }, [item.id, duration, paused, onDismiss])

  return (
    <div
      role={item.tone === 'error' ? 'alert' : 'status'}
      className={`toast ${item.tone ? 'toast-' + item.tone : ''}`}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
    >
      {item.tone === 'success' ? (
        <CheckCircle2 />
      ) : item.tone === 'error' ? (
        <AlertCircle />
      ) : null}
      <span className="toast-msg">{item.message}</span>
      {item.action && (
        <button
          type="button"
          className="toast-action"
          onClick={() => {
            item.action?.onClick()
            onDismiss(item.id)
          }}
        >
          {item.action.label}
        </button>
      )}
      <button
        type="button"
        className="toast-close"
        aria-label="关闭通知"
        onClick={() => onDismiss(item.id)}
      >
        <X />
      </button>
    </div>
  )
}

function App() {
  const [route, setRoute] = useState(location.hash.slice(1))
  const page: PageId = PAGE_IDS.find((id) => id === route.split('/')[0]) ?? 'overview'
  const [authChecked, setAuthChecked] = useState(false)
  const [authUser, setAuthUser] = useState<AuthUser | null>(null)
  const [data, setData] = useState<Data>()
  const [error, setError] = useState('')
  const [errorReqId, setErrorReqId] = useState<string>()
  const [authError, setAuthError] = useState(false)
  const [toasts, setToasts] = useState<ToastItem[]>([])
  const [version, setVersion] = useState(0)
  const [pending, setPending] = useState(false)
  const [live, setLive] = useState<'connected' | 'connecting' | 'reconnecting'>('connecting')
  const [passwordModal, setPasswordModal] = useState(false)
  const [spotlightOpen, setSpotlightOpen] = useState(false)
  const [menu, setMenu] = useState(false)
  const menuTrigger = useRef<HTMLButtonElement>(null)
  const menuClose = useRef<HTMLButtonElement>(null)
  const [railCollapsed, setRailCollapsed] = useState<boolean>(readRailCollapsed)
  const [railTip, setRailTip] = useState<{ text: string; top: number; left: number } | null>(null)
  const [theme, setThemeState] = useState<ThemePref>(readThemePref)
  const [pendingAlertsCount, setPendingAlertsCount] = useState(0)
  const [pendingAppReqCount, setPendingAppReqCount] = useState(0)

  // Global confirm dialog state
  const [confirmState, setConfirmState] = useState<{
    options: ConfirmOptions
    resolve: (ok: boolean) => void
  } | null>(null)

  const confirm = useCallback((options: ConfirmOptions) => {
    return new Promise<boolean>((resolve) => {
      setConfirmState({ options, resolve })
    })
  }, [])

  const handleConfirmResolve = useCallback(
    (ok: boolean) => {
      confirmState?.resolve(ok)
      setConfirmState(null)
    },
    [confirmState],
  )

  // Unsaved navigation guards (registered by Flows, PluginStudio, etc.)
  const guardsRef = useRef<Set<UnsavedGuard>>(new Set())
  const lastHashRef = useRef(location.hash || '#overview')
  const bypassGuardRef = useRef(false)

  const registerUnsavedGuard = useCallback((guard: UnsavedGuard) => {
    guardsRef.current.add(guard)
    return () => {
      guardsRef.current.delete(guard)
    }
  }, [])

  const checkUnsavedBeforeLeave = useCallback(async (): Promise<boolean> => {
    for (const guard of guardsRef.current) {
      const res = guard()
      if (res) {
        const msg =
          typeof res === 'string'
            ? res
            : '当前页面还有未保存的修改，离开将丢失这些更改。确定要离开吗？'
        const ok = await confirm({
          title: '离开当前页面？',
          message: msg,
          confirmText: '放弃修改并离开',
          cancelText: '继续编辑',
          tone: 'warning',
        })
        if (!ok) return false
      }
    }
    return true
  }, [confirm])

  const setTheme = useCallback((pref: ThemePref) => {
    setThemeState(pref)
    localStorage.setItem('omni-theme', pref)
    applyTheme(pref)
  }, [])

  const toggleRailCollapsed = useCallback(() => {
    setRailTip(null)
    setRailCollapsed((prev) => {
      const next = !prev
      localStorage.setItem('omni-rail-collapsed', next ? '1' : '0')
      return next
    })
  }, [])

  const showRailTip = useCallback(
    (el: HTMLElement, text: string) => {
      if (!railCollapsed || menu) return
      const rect = el.getBoundingClientRect()
      setRailTip({ text, top: rect.top + rect.height / 2, left: rect.right + 10 })
    },
    [railCollapsed, menu],
  )

  const hideRailTip = useCallback(() => setRailTip(null), [])

  useEffect(() => {
    if (!railCollapsed || menu) setRailTip(null)
  }, [railCollapsed, menu, page])

  const cycleTheme = useCallback(() => {
    const order: ThemePref[] = ['light', 'dark', 'system']
    const next = order[(order.indexOf(theme) + 1) % order.length]
    setTheme(next)
  }, [theme, setTheme])

  useEffect(() => {
    document.documentElement.dataset.rail = railCollapsed ? 'collapsed' : 'expanded'
  }, [railCollapsed])

  useEffect(() => {
    if (!menu) return
    if (!authUser) {
      setMenu(false)
      return
    }
    const mobile = window.matchMedia('(max-width: 860px)')
    const close = () => setMenu(false)
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') close()
      event.stopPropagation()
    }
    mobile.addEventListener('change', close)
    window.addEventListener('keydown', onKey, true)
    menuClose.current?.focus()
    return () => {
      mobile.removeEventListener('change', close)
      window.removeEventListener('keydown', onKey, true)
      if (mobile.matches && !hasOpenOverlay()) menuTrigger.current?.focus()
    }
  }, [menu, authUser])

  useEffect(() => {
    applyTheme(theme)
    if (theme !== 'system') return
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const listener = () => applyTheme('system')
    mq.addEventListener('change', listener)
    return () => mq.removeEventListener('change', listener)
  }, [theme])

  useEffect(() => {
    const ctrl = new AbortController()
    getAuthMe(ctrl.signal)
      .then((u) => {
        if (!ctrl.signal.aborted) {
          setAuthUser(u)
          setAuthChecked(true)
        }
      })
      .catch(() => {
        if (!ctrl.signal.aborted) {
          setAuthUser(null)
          setAuthChecked(true)
        }
      })
    return () => ctrl.abort()
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const typing =
        target &&
        (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || target.isContentEditable)
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSpotlightOpen((v) => !v)
      } else if (
        !typing &&
        !hasOpenOverlay() &&
        e.key === '/' &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey
      ) {
        e.preventDefault()
        setSpotlightOpen(true)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const refresh = useCallback(() => setVersion((v) => v + 1), [])

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id))
  }, [])

  const notice = useCallback(
    (
      message: string,
      tone: Toast['tone'] = 'info',
      opts?: { action?: ToastAction; durationMs?: number },
    ) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`
      setToasts((prev) => {
        // Deduplicate identical consecutive message to avoid toast spam
        const filtered = prev.filter((t) => t.message !== message)
        return [...filtered.slice(-3), { id, message, tone, ...opts }]
      })
    },
    [],
  )

  const navigate = useCallback(
    (hash: string) => {
      const targetHash = hash.startsWith('#') ? hash : '#' + hash
      const targetPage = targetHash.slice(1).split('/')[0]
      const currentPage = (location.hash.slice(1) || 'overview').split('/')[0]
      if (targetPage !== currentPage && guardsRef.current.size > 0) {
        void checkUnsavedBeforeLeave().then((ok) => {
          if (!ok) return
          bypassGuardRef.current = true
          lastHashRef.current = targetHash
          location.hash = targetHash
        })
        return
      }
      lastHashRef.current = targetHash
      location.hash = targetHash
    },
    [checkUnsavedBeforeLeave],
  )

  const openSpotlight = useCallback(() => setSpotlightOpen(true), [])

  const handleLogout = useCallback(async () => {
    const ok = await confirm({
      title: '退出登录',
      message: `确定退出当前管理员账号（${authUser?.username ?? 'admin'}）吗？`,
      confirmText: '退出登录',
      tone: 'warning',
    })
    if (!ok) return
    try {
      await logoutAdmin()
    } catch {
      // ignore
    }
    setAuthUser(null)
    setData(undefined)
    setError('')
    setAuthError(false)
    notice('已退出登录', 'info')
  }, [authUser, confirm, notice])

  const active = !!data && !!authUser

  useEffect(() => {
    const go = () => {
      const nextHash = location.hash || '#overview'
      const nextRoute = nextHash.slice(1)
      const prevPage = (lastHashRef.current.slice(1) || 'overview').split('/')[0]
      const nextPage = (nextRoute || 'overview').split('/')[0]
      if (!bypassGuardRef.current && nextPage !== prevPage && guardsRef.current.size > 0) {
        // Revert immediately, ask user, then proceed if confirmed
        const revert = lastHashRef.current
        history.replaceState(null, '', revert)
        void checkUnsavedBeforeLeave().then((ok) => {
          if (!ok) return
          bypassGuardRef.current = true
          lastHashRef.current = nextHash
          location.hash = nextHash
        })
        return
      }
      bypassGuardRef.current = false
      lastHashRef.current = nextHash
      setRoute(nextRoute)
      setMenu(false)
      if (nextPage !== prevPage) {
        window.scrollTo(0, 0)
      }
    }
    window.addEventListener('hashchange', go)
    return () => window.removeEventListener('hashchange', go)
  }, [checkUnsavedBeforeLeave])

  useEffect(() => {
    if (!authUser) return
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
      const isAuth = e instanceof ApiError && e.status === 401
      if (isAuth) {
        setAuthError(true)
        setAuthUser(null)
        setData(undefined)
        stopPolling()
        return
      }
      setError(e instanceof Error ? e.message : String(e))
      setErrorReqId(e instanceof ApiError ? e.requestId : undefined)
    }
    const syncBadges = async () => {
      try {
        const [alertStats, appReqs] = await Promise.all([
          getAlertStats().catch(() => null),
          listAppRequests(ctrl.signal).catch(() => null),
        ])
        if (ctrl.signal.aborted) return
        if (alertStats) {
          setPendingAlertsCount(alertStats.pending ?? 0)
        }
        if (appReqs) {
          setPendingAppReqCount(appReqs.filter((r) => r.status === 'pending').length)
        }
      } catch {
        // ignore badge fetch errors
      }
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
        void syncBadges()
      } catch (e) {
        handleErr(e)
      } finally {
        if (!ctrl.signal.aborted) setPending(false)
      }
    }
    const syncBootstrap = async () => {
      try {
        const boot = await getBootstrap(ctrl.signal)
        if (!ctrl.signal.aborted) {
          setData((prev) => {
            if (!prev) return prev
            const seen = new Set<string>()
            const mergedEvents: Log[] = []
            for (const ev of [...boot.recent_events, ...prev.events]) {
              if (!seen.has(ev.id)) {
                seen.add(ev.id)
                mergedEvents.push(ev)
                if (mergedEvents.length >= 500) break
              }
            }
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
        void syncBadges()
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
  }, [authUser, version])

  const lastSlicePageRef = useRef<PageId | null>(null)
  useEffect(() => {
    if (!active || authError) {
      lastSlicePageRef.current = null
      return
    }
    // Skip redundant immediate slice fetch right after initial full load() hydrated all collections.
    if (lastSlicePageRef.current === null) {
      lastSlicePageRef.current = page
      return
    }
    if (lastSlicePageRef.current === page) return
    lastSlicePageRef.current = page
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
      .catch(() => {})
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
      if (e.event === 'alert.confirmed') {
        setPendingAlertsCount((c) => c + 1)
      }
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
          setAuthUser(null)
          setData(undefined)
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

  const realNodes = data ? data.nodes.filter((n) => !n.virtual) : []
  const onlineWorkers = realNodes.filter(isWorkerOnline).length
  const offlineWorkers = Math.max(0, realNodes.length - onlineWorkers)
  const ThemeIcon = theme === 'light' ? Sun : theme === 'dark' ? Moon : Monitor
  const themeTitle = theme === 'light' ? '浅色外观' : theme === 'dark' ? '深色外观' : '跟随系统'

  function getRailBadge(id: PageId): { text: string; tone: 'danger' | 'warn' } | null {
    if (id === 'alerts' && pendingAlertsCount > 0) {
      return { text: pendingAlertsCount > 99 ? '99+' : String(pendingAlertsCount), tone: 'danger' }
    }
    if (id === 'platform' && pendingAppReqCount > 0) {
      return { text: String(pendingAppReqCount), tone: 'warn' }
    }
    if (id === 'nodes' && offlineWorkers > 0) {
      return { text: `${offlineWorkers}离线`, tone: 'warn' }
    }
    return null
  }

  return (
    <>
      {authUser && (
        <header className="topbar" inert={menu}>
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn mobile-menu-btn"
              ref={menuTrigger}
              aria-label="展开导航"
              aria-expanded={menu}
              aria-controls="main-navigation"
              onClick={() => setMenu(true)}
            >
              <Menu />
            </button>
            <a
              href="#overview"
              className="topbar-brand"
              onClick={(e) => {
                e.preventDefault()
                navigate('#overview')
              }}
            >
              <img src="/mark.svg" alt="OmniInfer" />
              <strong>OmniInfer</strong>
            </a>

            <nav className="topbar-breadcrumb" aria-label="当前页面位置">
              <span className="topbar-crumb-group">{PAGE_META[page].group}</span>
              <span className="topbar-crumb-sep" aria-hidden="true">/</span>
              <span className="topbar-crumb-page">{PAGE_META[page].title}</span>
            </nav>
          </div>

          <div className="topbar-right">
            <button
              type="button"
              className="spotlight-trigger"
              onClick={() => setSpotlightOpen(true)}
              aria-label="快捷搜索"
            >
              <Search style={{ width: 14, height: 14 }} />
              <span className="hide-sm">搜索模型、流程或页面</span>
              <span className="kbd hide-sm">⌘K</span>
            </button>

            <a
              href="#nodes"
              onClick={(e) => {
                e.preventDefault()
                navigate('#nodes')
              }}
              className={`topbar-status-pill hide-sm ${error ? 'is-bad' : live === 'connected' ? 'is-ok' : 'is-warn'}`}
              title="查看算力集群状态"
            >
              <span className={`dot ${error ? 'bad' : live === 'connected' ? 'pulse' : 'warn'}`} />
              <span>
                {error ? '连接异常' : live === 'connected' ? `${onlineWorkers} 节点在线` : '连接中'}
              </span>
            </a>

            <button
              type="button"
              className="topbar-circle-btn"
              disabled={pending}
              onClick={refresh}
              title="刷新全局数据"
              aria-label="刷新数据"
            >
              <RefreshCw className={pending ? 'animate-spin' : ''} />
            </button>

            <button
              type="button"
              className="topbar-circle-btn"
              onClick={cycleTheme}
              title={`外观模式：${themeTitle}（点击切换）`}
              aria-label={`外观模式：${themeTitle}`}
            >
              <ThemeIcon />
            </button>

            <DropdownMenu
              ariaLabel="管理员账户菜单"
              trigger={
                <span className="topbar-user-trigger">
                  <UserCheck />
                  <span className="hide-sm">{authUser.username}</span>
                  <ChevronDown style={{ width: 13, height: 13, opacity: 0.65 }} />
                </span>
              }
              items={[
                {
                  label: '修改管理员密码',
                  icon: <KeyRound />,
                  onClick: () => setPasswordModal(true),
                },
                { type: 'divider' },
                {
                  label: '退出登录',
                  icon: <LogOut />,
                  danger: true,
                  onClick: () => void handleLogout(),
                },
              ]}
            />
          </div>
        </header>
      )}

      {authUser && menu && (
        <div className="shade" aria-hidden="true" onClick={() => setMenu(false)} />
      )}

      {authUser && (
        <aside
          id="main-navigation"
          className={`rail ${menu ? 'open' : ''} ${railCollapsed && !menu ? 'collapsed' : ''}`}
          aria-label="主导航"
        >
          <div className="rail-mobile-head">
            <div className="topbar-brand">
              <img src="/mark.svg" alt="OmniInfer" />
              <strong>OmniInfer</strong>
            </div>
            <button
              type="button"
              className="icon-btn rail-close"
              ref={menuClose}
              onClick={() => setMenu(false)}
              aria-label="关闭导航"
            >
              <X />
            </button>
          </div>

          <div className="rail-scroll" onScroll={hideRailTip}>
            {NAV_GROUPS.map((group) => (
              <div className="rail-group" key={group.label}>
                <div className="rail-group-title">{group.label}</div>
                {group.items.map((id) => {
                  const Icon = PAGE_META[id].icon
                  const badge = getRailBadge(id)
                  const tooltipText = badge
                    ? `${PAGE_META[id].title} (${badge.text})`
                    : PAGE_META[id].title
                  return (
                    <a
                      key={id}
                      href={'#' + id}
                      className="rail-link"
                      aria-current={page === id ? 'page' : undefined}
                      aria-label={railCollapsed && !menu ? tooltipText : undefined}
                      onMouseEnter={(e) => showRailTip(e.currentTarget, tooltipText)}
                      onMouseLeave={hideRailTip}
                      onFocus={(e) => showRailTip(e.currentTarget, tooltipText)}
                      onBlur={hideRailTip}
                      onClick={(e) => {
                        e.preventDefault()
                        hideRailTip()
                        setMenu(false)
                        navigate('#' + id)
                      }}
                    >
                      <Icon />
                      <span className="rail-link-text">{PAGE_META[id].title}</span>
                      {badge && (
                        <span className={`rail-badge rail-badge-${badge.tone}`}>{badge.text}</span>
                      )}
                    </a>
                  )
                })}
              </div>
            ))}
          </div>

          <div className="rail-footer">
            <a
              href="/openapi.json"
              target="_blank"
              rel="noreferrer"
              className="rail-footer-link"
              aria-label={railCollapsed && !menu ? 'OpenAPI 规范' : undefined}
              title={!railCollapsed || menu ? '查看 OpenAPI 3.1 接口规范' : undefined}
              onMouseEnter={(e) => showRailTip(e.currentTarget, 'OpenAPI 规范')}
              onMouseLeave={hideRailTip}
              onFocus={(e) => showRailTip(e.currentTarget, 'OpenAPI 规范')}
              onBlur={hideRailTip}
            >
              <FileCode2 />
              <span className="rail-link-text">OpenAPI 规范</span>
            </a>
          </div>

          <button
            type="button"
            className="rail-collapse-handle"
            onClick={toggleRailCollapsed}
            title={railCollapsed ? '展开侧边栏' : '收起侧边栏'}
            aria-label={railCollapsed ? '展开侧边栏' : '收起侧边栏'}
          >
            {railCollapsed ? <ChevronRight /> : <ChevronLeft />}
          </button>
        </aside>
      )}

      {authUser && railTip && railCollapsed && !menu && (
        <div
          className="rail-float-tip"
          role="tooltip"
          style={{ top: railTip.top, left: railTip.left }}
        >
          {railTip.text}
        </div>
      )}

      <div className={`shell-main ${authUser ? '' : 'shell-main-auth'}`} inert={menu}>
        {!authChecked ? (
          <div className="surface row" style={{ justifyContent: 'center', padding: 64 }}>
            <LoaderCircle className="animate-spin" />
            <span>正在校验登录状态…</span>
          </div>
        ) : !authUser ? (
          <AuthPortal
            onLoggedIn={(u) => {
              setAuthUser(u)
              setError('')
              setAuthError(false)
              refresh()
            }}
            notice={notice}
          />
        ) : (
          <div className={`page-wrap ${page === 'pipelines' ? 'page-wide' : ''}`}>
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
              </div>
            )}

            {data ? (
              <Console.Provider
                value={{
                  data,
                  refresh,
                  notice,
                  live,
                  navigate,
                  theme,
                  setTheme,
                  openSpotlight,
                  confirm,
                  registerUnsavedGuard,
                }}
              >
                <ErrorBoundary resetKey={page}>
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
                    ) : page === 'alerts' ? (
                      <AlertsPanel />
                    ) : page === 'flywheel' ? (
                      <DataFlywheel />
                    ) : page === 'playground' ? (
                      <Playground key="playground" />
                    ) : page === 'pipelines' ? (
                      <Flows key="pipelines" />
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

      {passwordModal && (
        <Modal
          title="修改管理员密码"
          subtitle={`账号：${authUser?.username ?? 'admin'}`}
          size="sm"
          close={() => setPasswordModal(false)}
        >
          <Form
            label="保存新密码"
            cancel={() => setPasswordModal(false)}
            submit={async (f) => {
              const oldPw = str(f, 'old_password')
              const newPw = str(f, 'new_password')
              const confirmPw = str(f, 'confirm_password')
              if (newPw.length < 8) throw Error('新密码至少 8 位')
              if (newPw !== confirmPw) throw Error('两次输入的新密码不一致')
              await changeAdminPassword(oldPw, newPw)
              setPasswordModal(false)
              notice('密码已更新，其他终端会话已自动失效', 'success')
            }}
          >
            <label>
              <span>当前密码</span>
              <PasswordInput name="old_password" required autoComplete="current-password" />
            </label>
            <label>
              <span>新密码（至少 8 位）</span>
              <PasswordInput
                name="new_password"
                required
                minLength={8}
                autoComplete="new-password"
              />
            </label>
            <label>
              <span>确认新密码</span>
              <PasswordInput
                name="confirm_password"
                required
                minLength={8}
                autoComplete="new-password"
              />
            </label>
          </Form>
        </Modal>
      )}

      {spotlightOpen && authUser && (
        <Spotlight actions={spotlightActions} close={() => setSpotlightOpen(false)} />
      )}

      {confirmState && (
        <ConfirmModalView options={confirmState.options} onResolve={handleConfirmResolve} />
      )}

      {toasts.length > 0 && (
        <div className="toast-stack" aria-live="polite">
          {toasts.map((t) => (
            <ToastCard key={t.id} item={t} onDismiss={dismissToast} />
          ))}
        </div>
      )}
    </>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
