import { Component, lazy, Suspense, useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import {
  AlertCircle,
  BookOpen,
  Boxes,
  Cable,
  Cctv,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  FileCode2,
  LayoutDashboard,
  LoaderCircle,
  Lock,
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
  applyAppKey,
  changeAdminPassword,
  claimAppKey,
  eventStream,
  getAuthMe,
  getBootstrap,
  isLocalHost,
  load,
  loadSlice,
  loginAdmin,
  logoutAdmin,
  type AuthUser,
  type Data,
  type Log,
} from './api'
import {
  Badge,
  Console,
  CopyButton,
  Form,
  isWorkerOnline,
  Modal,
  SCOPE_META,
  Spotlight,
  str,
  type SpotlightAction,
  type ThemePref,
  type Toast,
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

function AuthPortal({
  onLoggedIn,
  notice,
}: {
  onLoggedIn: (user: AuthUser) => void
  notice: (msg: string, tone?: Toast['tone']) => void
}) {
  const [mode, setMode] = useState<'login' | 'apply' | 'claim'>('login')
  const [receipt, setReceipt] = useState<{ request_id: string; claim_secret: string }>()
  const [claimResult, setClaimResult] = useState<{
    status: string
    key?: string
    app_id?: string
    reject_reason?: string
    message?: string
  }>()

  return (
    <div className="auth-screen">
      <div className="auth-card" style={{ maxWidth: mode === 'apply' ? 560 : 420, width: '100%' }}>
        <div className="auth-hero">
          <img src="/mark.svg" alt="OmniInfer" />
          <h1>OmniInfer</h1>
          <small>多模态与视觉智能推理平台</small>
        </div>

        <div className="tabs" role="tablist" style={{ marginBottom: 14 }}>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={mode === 'login'}
            onClick={() => setMode('login')}
          >
            管理员登录
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={mode === 'apply'}
            onClick={() => setMode('apply')}
          >
            申请应用 Key
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={mode === 'claim'}
            onClick={() => setMode('claim')}
          >
            领取 Key
          </button>
        </div>

        {mode === 'login' && (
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
                defaultValue="admin"
                placeholder="admin"
              />
            </label>
            <label>
              <span>密码</span>
              <input
                type="password"
                name="password"
                required
                defaultValue={isLocalHost ? 'admin123' : ''}
                placeholder={isLocalHost ? '本地默认 admin123' : '输入管理员密码'}
              />
            </label>
          </Form>
        )}

        {mode === 'apply' && (
          <div className="stack-sm">
            {receipt ? (
              <div className="stack-sm">
                <div className="row" style={{ gap: 6 }}>
                  <Badge tone="success">已提交审批</Badge>
                  <small>请妥善保存以下凭证，审批通过后可一次性领取应用密钥</small>
                </div>
                <div className="surface surface-tight stack-sm">
                  <div className="row-between">
                    <small>申请单号 (request_id)</small>
                    <CopyButton text={receipt.request_id} />
                  </div>
                  <pre className="code-block" style={{ margin: 0 }}>{receipt.request_id}</pre>
                  <div className="row-between">
                    <small>领取回执码 (claim_secret)</small>
                    <CopyButton text={receipt.claim_secret} />
                  </div>
                  <pre className="code-block" style={{ margin: 0 }}>{receipt.claim_secret}</pre>
                </div>
                <div className="row" style={{ gap: 8 }}>
                  <button
                    type="button"
                    className="primary btn-sm"
                    onClick={() => setMode('claim')}
                  >
                    前往查询 / 领取
                  </button>
                  <button type="button" className="btn-sm" onClick={() => setReceipt(undefined)}>
                    继续申请其他应用
                  </button>
                </div>
              </div>
            ) : (
              <Form
                label="提交独立 Key 申请"
                submit={async (f) => {
                  const scopes = f.getAll('scope').map(String)
                  if (!scopes.length) throw Error('至少选择一项接口权限')
                  const res = await applyAppKey({
                    name: str(f, 'name'),
                    applicant: str(f, 'applicant'),
                    contact: str(f, 'contact') || undefined,
                    tenant_id: str(f, 'tenant_id') || undefined,
                    scopes,
                    qps: Number(f.get('qps')) || 20,
                    reason: str(f, 'reason') || undefined,
                  })
                  setReceipt({ request_id: res.request_id, claim_secret: res.claim_secret })
                  notice('申请已提交，等待管理员审批', 'success')
                }}
              >
                <div className="pair">
                  <label>
                    <span>业务应用名称</span>
                    <input name="name" required placeholder="例如：园区安防中台" />
                  </label>
                  <label>
                    <span>所属租户 / 业务线</span>
                    <input name="tenant_id" placeholder="例如：park-north（可选）" />
                  </label>
                </div>
                <div className="pair">
                  <label>
                    <span>申请人</span>
                    <input name="applicant" required placeholder="姓名或团队" />
                  </label>
                  <label>
                    <span>联系方式</span>
                    <input name="contact" placeholder="邮箱 / 飞书 / 手机" />
                  </label>
                </div>
                <div className="pair">
                  <label>
                    <span>预期 QPS</span>
                    <input name="qps" type="number" min="1" max="10000" defaultValue={30} required />
                  </label>
                  <label>
                    <span>接入用途</span>
                    <input name="reason" placeholder="简述对接场景" />
                  </label>
                </div>
                <div>
                  <span className="field-label" style={{ marginBottom: 6 }}>
                    申请权限范围
                  </span>
                  <div className="scope-grid">
                    {Object.entries(SCOPE_META).map(([s, meta]) => (
                      <label className="scope-card" key={s}>
                        <input
                          name="scope"
                          type="checkbox"
                          value={s}
                          defaultChecked={
                            s === 'streams:read' || s === 'alerts:read' || s === 'alerts:write'
                          }
                        />
                        <div>
                          <strong style={{ display: 'block', fontSize: 12 }}>{meta.label}</strong>
                          <small className="mono" style={{ fontSize: 10.5 }}>
                            {s}
                          </small>
                        </div>
                      </label>
                    ))}
                  </div>
                </div>
              </Form>
            )}
          </div>
        )}

        {mode === 'claim' && (
          <div className="stack-sm">
            <Form
              label="查询 / 领取应用 Key"
              submit={async (f) => {
                const res = await claimAppKey(str(f, 'request_id'), str(f, 'claim_secret'))
                setClaimResult(res)
              }}
            >
              <label>
                <span>申请单号 (request_id)</span>
                <input
                  name="request_id"
                  required
                  defaultValue={receipt?.request_id ?? ''}
                  placeholder="req_..."
                />
              </label>
              <label>
                <span>领取回执码 (claim_secret)</span>
                <input
                  name="claim_secret"
                  type="password"
                  required
                  defaultValue={receipt?.claim_secret ?? ''}
                  placeholder="claim_..."
                />
              </label>
            </Form>
            {claimResult && (
              <div className="surface surface-tight stack-sm">
                <div className="row" style={{ gap: 6 }}>
                  <Badge
                    tone={
                      claimResult.status === 'approved'
                        ? 'success'
                        : claimResult.status === 'rejected'
                          ? 'danger'
                          : 'warning'
                    }
                  >
                    {claimResult.status === 'approved'
                      ? '已签发（仅展示一次）'
                      : claimResult.status === 'pending'
                        ? '待管理员审批'
                        : claimResult.status === 'rejected'
                          ? '已驳回'
                          : '已领取'}
                  </Badge>
                  {claimResult.app_id && <span className="mono-pill">{claimResult.app_id}</span>}
                </div>
                {claimResult.key && (
                  <>
                    <div className="row-between">
                      <small>专属应用 API Key</small>
                      <CopyButton text={claimResult.key} />
                    </div>
                    <pre className="code-block" style={{ margin: 0 }}>{claimResult.key}</pre>
                  </>
                )}
                {claimResult.reject_reason && <small>驳回原因：{claimResult.reject_reason}</small>}
                {claimResult.message && <small>{claimResult.message}</small>}
              </div>
            )}
          </div>
        )}
      </div>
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
  const [toast, setToast] = useState<Toast | null>(null)
  const [version, setVersion] = useState(0)
  const [pending, setPending] = useState(false)
  const [live, setLive] = useState<'connected' | 'connecting' | 'reconnecting'>('connecting')
  const [passwordModal, setPasswordModal] = useState(false)
  const [spotlightOpen, setSpotlightOpen] = useState(false)
  const [menu, setMenu] = useState(false)
  const [railCollapsed, setRailCollapsed] = useState<boolean>(readRailCollapsed)
  const [theme, setThemeState] = useState<ThemePref>(readThemePref)

  const setTheme = useCallback((pref: ThemePref) => {
    setThemeState(pref)
    localStorage.setItem('omni-theme', pref)
    applyTheme(pref)
  }, [])

  const toggleRailCollapsed = useCallback(() => {
    setRailCollapsed((prev) => {
      const next = !prev
      localStorage.setItem('omni-rail-collapsed', next ? '1' : '0')
      return next
    })
  }, [])

  const cycleTheme = useCallback(() => {
    const order: ThemePref[] = ['light', 'dark', 'system']
    const next = order[(order.indexOf(theme) + 1) % order.length]
    setTheme(next)
  }, [theme, setTheme])

  useEffect(() => {
    document.documentElement.dataset.rail = railCollapsed ? 'collapsed' : 'expanded'
  }, [railCollapsed])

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
  const openSpotlight = useCallback(() => setSpotlightOpen(true), [])

  const handleLogout = useCallback(async () => {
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
  }, [notice])

  const active = !!data && !!authUser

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
  }, [authUser, version])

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
  const ThemeIcon = theme === 'light' ? Sun : theme === 'dark' ? Moon : Monitor
  const themeTitle = theme === 'light' ? '浅色外观' : theme === 'dark' ? '深色外观' : '跟随系统'

  return (
    <>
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
          <a href="#overview" className="topbar-brand">
            <img src="/mark.svg" alt="OmniInfer" />
            <strong>OmniInfer</strong>
          </a>
        </div>

        <div className="topbar-right">
          {authUser && (
            <>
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
                title="刷新数据"
                aria-label="刷新数据"
              >
                <RefreshCw className={pending ? 'animate-spin' : ''} />
              </button>

              <button
                type="button"
                className="topbar-circle-btn"
                onClick={() => setPasswordModal(true)}
                title={`当前管理员：${authUser.username}（点击修改密码）`}
                aria-label="修改密码"
              >
                <UserCheck />
              </button>

              <button
                type="button"
                className="topbar-circle-btn"
                onClick={() => void handleLogout()}
                title="退出登录"
                aria-label="退出登录"
              >
                <LogOut />
              </button>
            </>
          )}

          <button
            type="button"
            className="topbar-circle-btn"
            onClick={cycleTheme}
            title={`外观模式：${themeTitle}（点击切换）`}
            aria-label={`外观模式：${themeTitle}`}
          >
            <ThemeIcon />
          </button>
        </div>
      </header>

      {menu && <button type="button" className="shade" aria-label="收起导航" onClick={() => setMenu(false)} />}

      <aside className={`rail ${menu ? 'open' : ''} ${railCollapsed ? 'collapsed' : ''}`} aria-label="主导航">
        <div className="rail-mobile-head">
          <div className="topbar-brand">
            <img src="/mark.svg" alt="OmniInfer" />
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

        <div className="rail-scroll">
          {NAV_GROUPS.map((group) => (
            <div className="rail-group" key={group.label}>
              <div className="rail-group-title">{group.label}</div>
              {group.items.map((id) => {
                const Icon = PAGE_META[id].icon
                return (
                  <a
                    key={id}
                    href={'#' + id}
                    className="rail-link"
                    aria-current={page === id ? 'page' : undefined}
                    title={railCollapsed ? PAGE_META[id].title : undefined}
                    onClick={() => setMenu(false)}
                  >
                    <Icon />
                    <span className="rail-link-text">{PAGE_META[id].title}</span>
                  </a>
                )
              })}
            </div>
          ))}
        </div>

        <div className="rail-footer">
          <div className="rail-quick-row">
            <button
              type="button"
              className="rail-dock-icon"
              onClick={cycleTheme}
              title={`外观：${themeTitle}`}
              aria-label={`外观：${themeTitle}`}
            >
              <ThemeIcon />
            </button>
            <a
              href="/openapi.json"
              target="_blank"
              rel="noreferrer"
              className="rail-dock-icon"
              title="OpenAPI 3.1 规范"
              aria-label="OpenAPI 3.1 规范"
            >
              <FileCode2 />
            </a>
            <a
              href="#logs"
              className="rail-dock-icon"
              title="系统日志"
              aria-label="系统日志"
            >
              <ScrollText />
            </a>
            {authUser && (
              <button
                type="button"
                className="rail-dock-icon"
                onClick={() => setPasswordModal(true)}
                title="修改管理员密码"
                aria-label="修改管理员密码"
              >
                <Lock />
              </button>
            )}
          </div>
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

      <div className="shell-main">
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
                value={{ data, refresh, notice, live, navigate, theme, setTheme, openSpotlight }}
              >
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
                    ) : page === 'alerts' ? (
                      <AlertsPanel />
                    ) : page === 'flywheel' ? (
                      <DataFlywheel />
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
              const confirm = str(f, 'confirm_password')
              if (newPw.length < 8) throw Error('新密码至少 8 位')
              if (newPw !== confirm) throw Error('两次输入的新密码不一致')
              await changeAdminPassword(oldPw, newPw)
              setPasswordModal(false)
              notice('密码已更新，其他终端会话已自动失效', 'success')
            }}
          >
            <label>
              <span>当前密码</span>
              <input type="password" name="old_password" required />
            </label>
            <label>
              <span>新密码（至少 8 位）</span>
              <input type="password" name="new_password" required minLength={8} />
            </label>
            <label>
              <span>确认新密码</span>
              <input type="password" name="confirm_password" required minLength={8} />
            </label>
          </Form>
        </Modal>
      )}

      {spotlightOpen && authUser && (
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
