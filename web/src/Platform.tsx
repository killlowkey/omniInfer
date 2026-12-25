import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  ArrowUpRight,
  BarChart3,
  Check,
  Clock,
  Code2,
  Copy,
  Eye,
  EyeOff,
  Inbox,
  KeyRound,
  LoaderCircle,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldAlert,
  Sparkles,
  Trash2,
  Webhook,
  X,
} from 'lucide-react'
import {
  approveAppRequest,
  getAppUsage,
  listAppRequests,
  rejectAppRequest,
  request,
  retryFailedDeliveries,
  rotateAppKey,
  save,
  submitJob,
  type AppKey,
  type AppKeyRequest,
  type AppUsageResponse,
  type Delivery,
  type Entity,
  type Hook,
  type JobRecord,
} from './api'
import {
  Action,
  Badge,
  CopyButton,
  copyText,
  csv,
  Delete,
  Drawer,
  Empty,
  Form,
  identity,
  Identity,
  Json,
  Modal,
  NumberInput,
  Options,
  PageHeader,
  readImage,
  relativeTime,
  RunResultView,
  SCOPE_META,
  SearchInput,
  str,
  time,
  Upload,
  useConsole,
  WEBHOOK_FORMAT_LABEL,
} from './ui'
import { Pagination, usePagination } from './Pagination'

const origin = location.origin

type DeliveryDetail = Delivery & {
  payload?: unknown
  updated?: number
  next_at?: number
  url?: string
}

type CreatedKeyInfo = {
  appName: string
  appId?: string
  key: string
  gracePeriodSec?: number
  fromApproval?: boolean
}

type KvEntry = { id: string; key: string; value: string }

const SDK_EXAMPLES = {
  streams: {
    label: '视频流接入',
    code:
      `# 请先为当前业务应用独立申请专属 Key (OMNI_APP_KEY)\n` +
      `curl -X POST ${origin}/open/v1/streams \\\n` +
      `  -H "Authorization: Bearer $OMNI_APP_KEY" \\\n` +
      `  -H "Idempotency-Key: cam-sync-001" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"id":"cam-east-1","name":"东门通道","url":"rtsp://10.0.0.10/live","algorithm_id":"yolo-industrial","pipeline_id":"security","external_id":"BIZ_CAM_001","metadata":{"zone":"A栋"}}'`,
  },
  alerts: {
    label: '告警与复核',
    code:
      `# 拉取告警（自动附带免密签名 evidence_urls）\n` +
      `curl "${origin}/open/v1/alerts?status=pending&page_size=20" \\\n` +
      `  -H "Authorization: Bearer $OMNI_APP_KEY"\n\n` +
      `# 回写人工复核结果\n` +
      `curl -X POST ${origin}/open/v1/alerts/al_xxx/triage \\\n` +
      `  -H "Authorization: Bearer $OMNI_APP_KEY" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"verdict":"confirmed","note":"业务侧值班确认"}'`,
  },
  webhookVerify: {
    label: 'Webhook 验签',
    code:
      `import hashlib, hmac, time\n\n` +
      `def verify_v2(secret: str, raw_body: bytes, sig_header: str) -> bool:\n` +
      `    parts = dict(p.split("=", 1) for p in sig_header.split(","))\n` +
      `    ts = int(parts["t"])\n` +
      `    if abs(time.time() - ts) > 300:\n` +
      `        return False\n` +
      `    mac = hmac.new(secret.encode(), f"{ts}.".encode() + raw_body, hashlib.sha256).hexdigest()\n` +
      `    return hmac.compare_digest(mac, parts["v1"])`,
  },
  asyncJob: {
    label: '异步任务+回调',
    code:
      `curl -X POST ${origin}/open/v1/jobs \\\n` +
      `  -H "Authorization: Bearer $OMNI_APP_KEY" \\\n` +
      `  -H "Idempotency-Key: job-2026-001" \\\n` +
      `  -H "Content-Type: application/json" \\\n` +
      `  -d '{"pipeline_id":"qa","external_id":"ORDER_99","callback_url":"https://biz.example.com/omni/cb","input":{"query":"质检缺陷如何隔离？"}}'`,
  },
  OpenAI: {
    label: 'OpenAI SDK',
    code:
      `import os, openai\n` +
      `client = openai.OpenAI(base_url="${origin}/v1", api_key=os.environ["OMNI_APP_KEY"])\n` +
      `res = client.chat.completions.create(\n` +
      `    model="demo",\n` +
      `    messages=[{"role": "user", "content": "你好"}]\n` +
      `)\n` +
      `print(res.choices[0].message.content)`,
  },
} as const

const EVENT_PRESETS = [
  'alert.confirmed',
  'alert.triaged',
  'pipeline.completed',
  'pipeline.failed',
  'job.completed',
  'job.failed',
  'pipeline.push',
  '*',
]

const RISK_LEVEL_OPTIONS = [
  { value: 'high', label: '高危 (high)' },
  { value: 'medium', label: '中危 (medium)' },
  { value: 'low', label: '低危 (low)' },
] as const

const SCOPE_GROUPS: { title: string; scopes: string[] }[] = [
  { title: '推理与知识', scopes: ['chat', 'embed', 'kb', 'infer', 'run', 'jobs'] },
  { title: '视频流与设备', scopes: ['streams:read', 'streams:write', 'devices:read', 'devices:write'] },
  { title: '告警与平台', scopes: ['alerts:read', 'alerts:write', 'events:read', 'webhooks:manage'] },
]

const ALL_SCOPES = Object.keys(SCOPE_META)

const SCOPE_TEMPLATES: { label: string; scopes: string[] }[] = [
  { label: '只读监控', scopes: ['streams:read', 'devices:read', 'alerts:read', 'events:read'] },
  {
    label: '视觉管控',
    scopes: [
      'streams:read',
      'streams:write',
      'devices:read',
      'devices:write',
      'alerts:read',
      'alerts:write',
      'events:read',
    ],
  },
  { label: '推理对话', scopes: ['chat', 'embed', 'kb', 'infer', 'run', 'jobs'] },
  { label: '全选', scopes: ALL_SCOPES },
  { label: '清空', scopes: [] },
]

function isHighRiskScope(scope: string): boolean {
  return scope.endsWith(':write') || scope === 'webhooks:manage'
}

function generateRandomSecret(length = 32): string {
  const alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
  const bytes = new Uint8Array(length)
  if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
    crypto.getRandomValues(bytes)
  } else {
    for (let i = 0; i < length; i++) bytes[i] = Math.floor(Math.random() * 256)
  }
  return Array.from(bytes, (b) => alphabet[b % alphabet.length]).join('')
}

function formatCountdown(expiresAtSec?: number): string {
  if (!expiresAtSec) return ''
  const rem = Math.floor(expiresAtSec - Date.now() / 1000)
  if (rem <= 0) return '已过期'
  const days = Math.floor(rem / 86400)
  const hours = Math.floor((rem % 86400) / 3600)
  const mins = Math.floor((rem % 3600) / 60)
  if (days > 0) return `剩余 ${days}天 ${hours}小时`
  if (hours > 0) return `剩余 ${hours}小时 ${mins}分`
  return `剩余 ${Math.max(1, mins)}分`
}

function ScopeSelector({
  value,
  onChange,
  highlightRisk = false,
}: {
  value: string[]
  onChange: (next: string[]) => void
  highlightRisk?: boolean
}) {
  const selectedSet = useMemo(() => new Set(value), [value])
  const extraScopes = useMemo(
    () => value.filter((s) => !ALL_SCOPES.includes(s)),
    [value],
  )
  const selectedHighRisk = useMemo(() => value.filter(isHighRiskScope), [value])

  function toggle(scope: string) {
    if (selectedSet.has(scope)) {
      onChange(value.filter((x) => x !== scope))
    } else {
      onChange([...value, scope])
    }
  }

  return (
    <div className="stack-sm">
      <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
        <span className="field-label" style={{ marginBottom: 0 }}>
          接口权限范围（已选 {value.length} 项）
        </span>
        <div className="row" style={{ gap: 4, flexWrap: 'wrap' }}>
          {SCOPE_TEMPLATES.map((tpl) => (
            <button
              key={tpl.label}
              type="button"
              className="btn-sm ghost"
              style={{ minHeight: 24, padding: '2px 8px', fontSize: 11.5 }}
              onClick={() => onChange([...tpl.scopes])}
            >
              {tpl.label}
            </button>
          ))}
        </div>
      </div>

      {highlightRisk && selectedHighRisk.length > 0 && (
        <div className="inline-alert" role="alert">
          <ShieldAlert />
          <span>
            包含 {selectedHighRisk.length} 项高危写/管理权限（
            {selectedHighRisk.map((s) => SCOPE_META[s]?.label ?? s).join('、')}
            ），请核实业务必要性后再签发。
          </span>
        </div>
      )}

      <div className="stack-sm" style={{ gap: 10 }}>
        {SCOPE_GROUPS.map((group) => (
          <div
            key={group.title}
            style={{
              padding: '8px 10px',
              borderRadius: 10,
              border: '1px solid var(--sep)',
              background: 'var(--surface-2)',
            }}
          >
            <small
              style={{
                display: 'block',
                fontWeight: 600,
                color: 'var(--ink-strong)',
                marginBottom: 6,
              }}
            >
              {group.title}
            </small>
            <div className="scope-grid">
              {group.scopes.map((s) => {
                const meta = SCOPE_META[s]
                const checked = selectedSet.has(s)
                const risky = isHighRiskScope(s)
                return (
                  <label
                    className="scope-card"
                    key={s}
                    style={
                      checked && risky
                        ? {
                            borderColor: 'rgba(239, 68, 68, 0.55)',
                            background: 'var(--danger-soft)',
                          }
                        : undefined
                    }
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggle(s)}
                    />
                    <div style={{ minWidth: 0 }}>
                      <div className="row" style={{ gap: 4, flexWrap: 'wrap' }}>
                        <strong
                          style={{
                            fontSize: 12.5,
                            color: risky && checked ? 'var(--danger)' : undefined,
                          }}
                        >
                          {meta?.label ?? s}
                        </strong>
                        {risky && (
                          <Badge tone="danger" title="写权限或管理权限，可修改系统状态">
                            高危
                          </Badge>
                        )}
                      </div>
                      <small className="mono" style={{ fontSize: 11 }}>
                        {s}
                      </small>
                    </div>
                  </label>
                )
              })}
            </div>
          </div>
        ))}

        {extraScopes.length > 0 && (
          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <small>其他已配置权限：</small>
            {extraScopes.map((s) => (
              <button
                key={s}
                type="button"
                className="btn-sm"
                onClick={() => toggle(s)}
                title="点击移除"
              >
                {s} <X style={{ width: 12, height: 12 }} />
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

function MultiPickList({
  label,
  emptyHint,
  items,
  selected,
  onChange,
}: {
  label: string
  emptyHint: string
  items: Entity[]
  selected: string[]
  onChange: (next: string[]) => void
}) {
  const [filter, setFilter] = useState('')
  const selectedSet = useMemo(() => new Set(selected), [selected])
  const knownIds = useMemo(() => new Set(items.map((i) => i.id)), [items])
  const orphanIds = useMemo(() => selected.filter((id) => !knownIds.has(id)), [selected, knownIds])

  const visibleItems = useMemo(() => {
    const q = filter.trim().toLowerCase()
    if (!q) return items
    return items.filter(
      (i) => i.name.toLowerCase().includes(q) || i.id.toLowerCase().includes(q),
    )
  }, [items, filter])

  function toggle(id: string) {
    if (selectedSet.has(id)) {
      onChange(selected.filter((x) => x !== id))
    } else {
      onChange([...selected, id])
    }
  }

  return (
    <div
      className="stack-sm"
      style={{
        padding: '8px 10px',
        borderRadius: 10,
        border: '1px solid var(--sep)',
        background: 'var(--surface-2)',
        gap: 6,
      }}
    >
      <div className="row-between" style={{ gap: 6 }}>
        <span className="field-label" style={{ marginBottom: 0 }}>
          {label}
        </span>
        <div className="row" style={{ gap: 6 }}>
          <Badge tone={selected.length ? 'info' : 'neutral'}>
            {selected.length ? `已选 ${selected.length} 项` : '不限制（全部）'}
          </Badge>
          {selected.length > 0 && (
            <button
              type="button"
              className="btn-sm ghost"
              style={{ minHeight: 22, padding: '0 6px', fontSize: 11.5 }}
              onClick={() => onChange([])}
            >
              清空
            </button>
          )}
        </div>
      </div>

      {items.length > 6 && (
        <SearchInput
          value={filter}
          onChange={setFilter}
          delay={120}
          placeholder="筛选名称或 ID…"
          style={{ width: '100%' }}
        />
      )}

      {!items.length && !orphanIds.length ? (
        <small className="muted">{emptyHint}</small>
      ) : (
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(170px, 1fr))',
            gap: 6,
            maxHeight: 150,
            overflowY: 'auto',
            paddingRight: 2,
          }}
        >
          {visibleItems.map((item) => (
            <label
              key={item.id}
              className="row"
              style={{
                gap: 6,
                padding: '5px 8px',
                borderRadius: 8,
                border: `1px solid ${selectedSet.has(item.id) ? 'var(--accent)' : 'var(--sep)'}`,
                background: selectedSet.has(item.id) ? 'var(--accent-soft)' : 'var(--surface)',
                cursor: 'pointer',
                fontSize: 12,
                minWidth: 0,
              }}
              title={`${item.name} (${item.id})`}
            >
              <input
                type="checkbox"
                checked={selectedSet.has(item.id)}
                onChange={() => toggle(item.id)}
              />
              <span
                style={{
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap',
                  minWidth: 0,
                }}
              >
                {item.name}
              </span>
            </label>
          ))}
          {orphanIds.map((oid) => (
            <label
              key={oid}
              className="row"
              style={{
                gap: 6,
                padding: '5px 8px',
                borderRadius: 8,
                border: '1px solid var(--warn)',
                background: 'var(--warn-soft)',
                cursor: 'pointer',
                fontSize: 12,
                minWidth: 0,
              }}
              title={`已配置的 ID（当前列表未找到）：${oid}`}
            >
              <input type="checkbox" checked onChange={() => toggle(oid)} />
              <span
                className="mono"
                style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
              >
                {oid}
              </span>
            </label>
          ))}
        </div>
      )}
    </div>
  )
}

export default function Platform() {
  const { data, refresh, notice, confirm } = useConsole()
  const [tab, setTab] = useState<'apps' | 'requests' | 'webhooks' | 'deliveries' | 'jobs'>('apps')

  // One-time created key modal state
  const [createdKey, setCreatedKey] = useState<CreatedKeyInfo | null>(null)
  const [keyCopied, setKeyCopied] = useState(false)
  const [bearerCopied, setBearerCopied] = useState(false)

  // Apps tab state
  const [appQuery, setAppQuery] = useState('')
  const [appStatusFilter, setAppStatusFilter] = useState<'all' | 'active' | 'disabled' | 'rotating'>('all')
  const [appModal, setAppModal] = useState<AppKey | null>()
  const [appQps, setAppQps] = useState(30)
  const [appScopes, setAppScopes] = useState<string[]>(['streams:read', 'alerts:read', 'alerts:write'])
  const [appAllowedPipelines, setAppAllowedPipelines] = useState<string[]>([])
  const [appAllowedModels, setAppAllowedModels] = useState<string[]>([])
  const [rotateTarget, setRotateTarget] = useState<AppKey>()
  const [rotateGrace, setRotateGrace] = useState(86400)
  const [usageDrawer, setUsageDrawer] = useState<AppUsageResponse>()

  // Requests tab state
  const [requests, setRequests] = useState<AppKeyRequest[]>([])
  const [requestsLoading, setRequestsLoading] = useState(false)
  const [requestsError, setRequestsError] = useState('')
  const [reqStatusFilter, setReqStatusFilter] = useState<'all' | 'pending' | 'approved' | 'rejected'>('all')
  const [reqQuery, setReqQuery] = useState('')
  const [approveTarget, setApproveTarget] = useState<AppKeyRequest>()
  const [approveQps, setApproveQps] = useState(30)
  const [approveScopes, setApproveScopes] = useState<string[]>([])
  const [approveTenant, setApproveTenant] = useState('')
  const [rejectTarget, setRejectTarget] = useState<AppKeyRequest>()

  // Webhooks tab state
  const [hookModal, setHookModal] = useState<Hook | null>()
  const [hookEventsDraft, setHookEventsDraft] = useState('alert.confirmed,pipeline.completed')
  const [hookSecretDraft, setHookSecretDraft] = useState('')
  const [showHookSecret, setShowHookSecret] = useState(false)
  const [hookTimeout, setHookTimeout] = useState(10)
  const [hookMaxAttempts, setHookMaxAttempts] = useState(8)
  const [hookFilterRisks, setHookFilterRisks] = useState<string[]>([])
  const [hookFilterStreams, setHookFilterStreams] = useState<string[]>([])
  const [hookMinScoreEnabled, setHookMinScoreEnabled] = useState(false)
  const [hookMinScore, setHookMinScore] = useState(0.5)
  const [hookHeaderRows, setHookHeaderRows] = useState<KvEntry[]>([])
  const [testDrawer, setTestDrawer] = useState<{
    hook: Hook
    delivery: DeliveryDetail
    polling: boolean
  } | null>(null)
  const testPollAbortRef = useRef<AbortController | null>(null)

  // Deliveries tab state
  const [deliveryStatusFilter, setDeliveryStatusFilter] = useState<'all' | 'failed' | 'pending' | 'delivered'>('all')
  const [deliveryHookFilter, setDeliveryHookFilter] = useState('')
  const [deliveryQuery, setDeliveryQuery] = useState('')
  const [inspectDelivery, setInspectDelivery] = useState<DeliveryDetail | null>(null)

  // Jobs & SDK state
  const [jobModal, setJobModal] = useState(false)
  const [inspectJob, setInspectJob] = useState<JobRecord>()
  const [sdk, setSdk] = useState<keyof typeof SDK_EXAMPLES>('streams')
  const [sdkOpen, setSdkOpen] = useState(false)

  const openCreatedKeyModal = useCallback((info: CreatedKeyInfo) => {
    setKeyCopied(false)
    setBearerCopied(false)
    setCreatedKey(info)
  }, [])

  const closeCreatedKeyModal = useCallback(async () => {
    if (!keyCopied) {
      const ok = await confirm({
        title: '尚未复制 API 密钥',
        message: '你还没有点击“复制密钥”按钮。关闭弹窗后系统将不再展示明文密钥，确定已妥善保存并关闭吗？',
        tone: 'warning',
        confirmText: '确认已保存并关闭',
        cancelText: '返回复制',
      })
      if (!ok) return
    }
    setCreatedKey(null)
  }, [keyCopied, confirm])

  const loadRequests = useCallback(async () => {
    setRequestsLoading(true)
    setRequestsError('')
    try {
      const list = await listAppRequests()
      setRequests(list)
    } catch (e) {
      setRequestsError(e instanceof Error ? e.message : '加载应用审批列表失败')
    } finally {
      setRequestsLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadRequests()
  }, [loadRequests, data.apps.length])

  // Auto-poll jobs every 3s when active jobs exist and user is on Jobs tab
  const activeJobsCount = useMemo(
    () =>
      data.jobs.filter((j) => {
        const s = j.status as string
        return s === 'pending' || s === 'running'
      }).length,
    [data.jobs],
  )

  useEffect(() => {
    if (tab !== 'jobs' || activeJobsCount === 0) return
    const timer = window.setInterval(() => {
      refresh()
    }, 3000)
    return () => clearInterval(timer)
  }, [tab, activeJobsCount, refresh])

  // Cleanup webhook test polling on unmount
  useEffect(() => {
    return () => {
      testPollAbortRef.current?.abort()
    }
  }, [])

  function openAppEditor(target: AppKey | null) {
    setAppQps(target?.qps ?? 30)
    setAppScopes(
      target ? [...target.scopes] : ['streams:read', 'alerts:read', 'alerts:write'],
    )
    setAppAllowedPipelines(target?.allowed_pipelines ? [...target.allowed_pipelines] : [])
    setAppAllowedModels(target?.allowed_models ? [...target.allowed_models] : [])
    setAppModal(target)
  }

  function openApproveReview(reqItem: AppKeyRequest) {
    setApproveQps(reqItem.qps || 30)
    setApproveScopes([...reqItem.scopes])
    setApproveTenant(reqItem.tenant_id ?? '')
    setApproveTarget(reqItem)
  }

  function openHookEditor(target: Hook | null) {
    setHookEventsDraft(target ? target.events.join(',') : 'alert.confirmed,pipeline.completed')
    setHookSecretDraft('')
    setShowHookSecret(false)
    setHookTimeout(target?.timeout_sec ?? 10)
    setHookMaxAttempts(target?.max_attempts ?? 8)
    setHookFilterRisks(target?.filters?.risk_levels ? [...target.filters.risk_levels] : [])
    setHookFilterStreams(target?.filters?.stream_ids ? [...target.filters.stream_ids] : [])
    if (target?.filters?.min_score !== undefined) {
      setHookMinScoreEnabled(true)
      setHookMinScore(target.filters.min_score)
    } else {
      setHookMinScoreEnabled(false)
      setHookMinScore(0.5)
    }
    const entries = target?.headers
      ? Object.entries(target.headers).map(([k, v], idx) => ({
          id: `kv-${idx}-${Date.now()}`,
          key: k,
          value: v,
        }))
      : []
    setHookHeaderRows(entries)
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

  function toggleRiskChip(risk: string) {
    setHookFilterRisks((prev) =>
      prev.includes(risk) ? prev.filter((x) => x !== risk) : [...prev, risk],
    )
  }

  async function runWebhookTest(h: Hook) {
    testPollAbortRef.current?.abort()
    const created = await request<DeliveryDetail>('webhooks/' + h.id + '/test', {})
    const initial: DeliveryDetail = {
      ...created,
      webhook_id: created?.webhook_id || h.id,
      event: created?.event || 'webhook.test',
      status: created?.status || 'pending',
      attempts: created?.attempts ?? 0,
      max_attempts: created?.max_attempts ?? h.max_attempts ?? 8,
      created: created?.created ?? Math.floor(Date.now() / 1000),
    }
    const isPending = initial.status === 'pending'
    setTestDrawer({ hook: h, delivery: initial, polling: isPending })
    refresh()

    if (!isPending || !initial.id) return

    const ctrl = new AbortController()
    testPollAbortRef.current = ctrl
    for (let i = 0; i < 10; i++) {
      await new Promise((r) => setTimeout(r, 700))
      if (ctrl.signal.aborted) return
      try {
        const list = await request<DeliveryDetail[]>('deliveries', undefined, ctrl.signal)
        const found = list.find((d) => d.id === initial.id)
        if (found) {
          const stillPending = found.status === 'pending'
          setTestDrawer((prev) =>
            prev && prev.delivery.id === initial.id
              ? { ...prev, delivery: found, polling: stillPending && i < 9 }
              : prev,
          )
          if (!stillPending) {
            refresh()
            return
          }
        }
      } catch {
        if (ctrl.signal.aborted) return
      }
    }
    setTestDrawer((prev) => (prev ? { ...prev, polling: false } : null))
    refresh()
  }

  async function refreshTestDelivery() {
    if (!testDrawer) return
    const list = await request<DeliveryDetail[]>('deliveries')
    const found = list.find((d) => d.id === testDrawer.delivery.id)
    if (found) {
      setTestDrawer((prev) => (prev ? { ...prev, delivery: found, polling: false } : null))
    }
    refresh()
  }

  // Filtered lists
  const filteredApps = useMemo(() => {
    const q = appQuery.trim().toLowerCase()
    return data.apps.filter((a) => {
      if (appStatusFilter === 'active' && a.disabled) return false
      if (appStatusFilter === 'disabled' && !a.disabled) return false
      if (appStatusFilter === 'rotating' && !a.has_secondary_key) return false
      if (!q) return true
      const scopeLabels = a.scopes.map((s) => `${s} ${SCOPE_META[s]?.label ?? ''}`).join(' ')
      return `${a.name} ${a.id} ${a.tenant_id ?? ''} ${scopeLabels}`.toLowerCase().includes(q)
    })
  }, [data.apps, appQuery, appStatusFilter])

  const filteredRequests = useMemo(() => {
    const q = reqQuery.trim().toLowerCase()
    const list = requests.filter((r) => {
      if (reqStatusFilter !== 'all' && r.status !== reqStatusFilter) return false
      if (!q) return true
      return `${r.name} ${r.id} ${r.applicant} ${r.contact ?? ''} ${r.tenant_id ?? ''} ${r.reason ?? ''}`
        .toLowerCase()
        .includes(q)
    })
    // Keep pending requests surfaced first, then newest created
    return [...list].sort((a, b) => {
      const pa = a.status === 'pending' ? 0 : 1
      const pb = b.status === 'pending' ? 0 : 1
      if (pa !== pb) return pa - pb
      return (b.created ?? 0) - (a.created ?? 0)
    })
  }, [requests, reqStatusFilter, reqQuery])

  const filteredDeliveries = useMemo(() => {
    const q = deliveryQuery.trim().toLowerCase()
    return (data.deliveries as DeliveryDetail[]).filter((d) => {
      if (deliveryStatusFilter !== 'all' && d.status !== deliveryStatusFilter) return false
      if (deliveryHookFilter && d.webhook_id !== deliveryHookFilter) return false
      if (!q) return true
      const hookName =
        d.webhook_id === '@ephemeral'
          ? '任务动态回调'
          : data.webhooks.find((h) => h.id === d.webhook_id)?.name ?? d.webhook_id
      return `${d.event} ${d.id} ${hookName} ${d.error ?? ''} ${d.response_snippet ?? ''}`
        .toLowerCase()
        .includes(q)
    })
  }, [data.deliveries, data.webhooks, deliveryStatusFilter, deliveryHookFilter, deliveryQuery])

  const pagedApps = usePagination(filteredApps, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
    resetDeps: [appQuery, appStatusFilter],
  })
  const pagedRequests = usePagination(filteredRequests, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
    resetDeps: [reqStatusFilter, reqQuery],
  })
  const pagedWebhooks = usePagination(data.webhooks, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
  })
  const pagedDeliveries = usePagination(filteredDeliveries, {
    defaultPageSize: 20,
    pageSizeOptions: [20, 50, 100],
    resetDeps: [deliveryStatusFilter, deliveryHookFilter, deliveryQuery],
  })
  const pagedJobs = usePagination(data.jobs, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
  })

  const failedDeliveries = data.deliveries.filter((d) => d.status === 'failed').length
  const failedInScope = useMemo(() => {
    if (!deliveryHookFilter || deliveryHookFilter === '@ephemeral') return failedDeliveries
    return data.deliveries.filter(
      (d) => d.status === 'failed' && d.webhook_id === deliveryHookFilter,
    ).length
  }, [data.deliveries, deliveryHookFilter, failedDeliveries])
  const pendingRequests = requests.filter((r) => r.status === 'pending').length

  const advancedHookCount =
    hookFilterRisks.length +
    hookFilterStreams.length +
    (hookMinScoreEnabled ? 1 : 0) +
    hookHeaderRows.filter((r) => r.key.trim()).length

  return (
    <div className="stack">
      <PageHeader
        title="开放平台"
        description="签发应用 API Key、审批接入申请、管理 Webhook 回调通道与异步任务队列"
        secondaryActions={
          <>
            <button type="button" className="btn-sm" onClick={() => setSdkOpen(true)}>
              <Code2 />
              对接示例
            </button>
            <a href="/openapi.json" target="_blank" rel="noreferrer" className="button btn-sm ghost">
              OpenAPI 3.1
              <ArrowUpRight />
            </a>
          </>
        }
        tabs={
          <div className="tabs" role="tablist">
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tab === 'apps'}
              onClick={() => setTab('apps')}
            >
              <KeyRound />
              应用 ({data.apps.length})
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tab === 'requests'}
              onClick={() => {
                setTab('requests')
                void loadRequests()
              }}
            >
              <Inbox />
              申请审批 ({requests.length})
              {pendingRequests > 0 && <Badge tone="warning">{pendingRequests}</Badge>}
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
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tab === 'deliveries'}
              onClick={() => setTab('deliveries')}
            >
              <Send />
              投递记录 ({data.deliveries.length})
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
              {activeJobsCount > 0 && <Badge tone="warning">{activeJobsCount}</Badge>}
            </button>
          </div>
        }
      />

      {/* ==================== APPS TAB ==================== */}
      {tab === 'apps' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>独立应用密钥 ({filteredApps.length}/{data.apps.length})</h2>
              <button
                type="button"
                className="primary btn-sm"
                onClick={() => openAppEditor(null)}
              >
                <Plus />
                签发新应用 Key
              </button>
            </div>
            <div className="toolbar" style={{ flexWrap: 'wrap', gap: 8 }}>
              <SearchInput
                value={appQuery}
                onChange={setAppQuery}
                placeholder="搜索应用名、ID、租户或权限…"
                style={{ flex: '1 1 220px', maxWidth: 340 }}
              />
              <div className="row" style={{ gap: 6 }}>
                <select
                  aria-label="应用状态筛选"
                  value={appStatusFilter}
                  onChange={(e) =>
                    setAppStatusFilter(e.target.value as 'all' | 'active' | 'disabled' | 'rotating')
                  }
                  style={{ width: 'auto', minWidth: 130 }}
                >
                  <option value="all">全部状态</option>
                  <option value="active">正常启用</option>
                  <option value="rotating">双密钥过渡中</option>
                  <option value="disabled">已禁用</option>
                </select>
                {(appQuery || appStatusFilter !== 'all') && (
                  <button
                    type="button"
                    className="btn-sm ghost"
                    onClick={() => {
                      setAppQuery('')
                      setAppStatusFilter('all')
                    }}
                  >
                    重置
                  </button>
                )}
              </div>
            </div>
            {!filteredApps.length ? (
              <Empty
                title={data.apps.length ? '无匹配的应用密钥' : '暂无应用密钥'}
                action={
                  !data.apps.length ? (
                    <button
                      type="button"
                      className="primary btn-sm"
                      onClick={() => openAppEditor(null)}
                    >
                      <Plus />
                      签发新应用 Key
                    </button>
                  ) : undefined
                }
              />
            ) : (
              <div>
                {pagedApps.pageItems.map((a) => {
                  const cbName = a.callback_id
                    ? data.webhooks.find((w) => w.id === a.callback_id)?.name ?? a.callback_id
                    : undefined
                  const visibleScopes = a.scopes.slice(0, 4)
                  const hiddenScopes = a.scopes.slice(4)
                  const hiddenTooltip = hiddenScopes
                    .map((s) => `${SCOPE_META[s]?.label ?? s} (${s})`)
                    .join('、')
                  const countdown = a.has_secondary_key
                    ? formatCountdown(a.secondary_expires_at)
                    : ''
                  const deleteImpacts = [
                    `应用 ID：${a.id}（限流 ${a.qps} QPS）`,
                    `已授权 ${a.scopes.length} 项开放接口权限`,
                    ...(a.tenant_id ? [`所属租户：${a.tenant_id}`] : []),
                    ...(cbName ? [`绑定默认回调通道：${cbName}`] : []),
                  ]

                  return (
                    <div className="list-row" key={a.id}>
                      <span className="glyph">
                        <KeyRound />
                      </span>
                      <div className="grow" style={{ minWidth: 0 }}>
                        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                          <strong>{a.name}</strong>
                          <span className="mono-pill">{a.id}</span>
                          {a.tenant_id && <Badge tone="info">租户: {a.tenant_id}</Badge>}
                          <Badge tone="neutral">{a.qps} QPS</Badge>
                          {a.disabled && <Badge tone="danger">已禁用</Badge>}
                          {a.has_secondary_key && (
                            <Badge
                              tone="warning"
                              title={
                                a.secondary_expires_at
                                  ? `旧密钥到期时间：${time(a.secondary_expires_at)}`
                                  : '新旧双密钥均可鉴权'
                              }
                            >
                              双密钥过渡中{countdown ? ` · ${countdown}` : ''}
                            </Badge>
                          )}
                          {cbName && <Badge tone="info">{cbName}</Badge>}
                        </div>
                        <div className="list-meta" style={{ marginTop: 5, flexWrap: 'wrap' }}>
                          {visibleScopes.map((s) => (
                            <Badge key={s} tone={isHighRiskScope(s) ? 'warning' : 'indigo'}>
                              {SCOPE_META[s]?.label ?? s}
                            </Badge>
                          ))}
                          {hiddenScopes.length > 0 && (
                            <Badge tone="neutral" title={`其余权限：${hiddenTooltip}`}>
                              +{hiddenScopes.length}
                            </Badge>
                          )}
                        </div>
                      </div>
                      <div className="row">
                        <Action
                          size="sm"
                          variant="ghost"
                          run={async () => {
                            const u = await getAppUsage(a.id)
                            setUsageDrawer(u)
                          }}
                        >
                          <BarChart3 />
                          用量
                        </Action>
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={() => {
                            setRotateGrace(86400)
                            setRotateTarget(a)
                          }}
                        >
                          <RefreshCw />
                          轮换
                        </button>
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={() => openAppEditor(a)}
                        >
                          <Pencil />
                          编辑
                        </button>
                        <Delete
                          kind="apps"
                          item={a}
                          warning="删除后，使用该应用密钥的所有外部业务系统将立即鉴权失败（401）并中断调用，请确认业务侧已停用或切换。"
                          impacts={deleteImpacts}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </section>

          <Pagination
            page={pagedApps.page}
            pageSize={pagedApps.pageSize}
            total={pagedApps.total}
            onPageChange={pagedApps.setPage}
            onPageSizeChange={pagedApps.setPageSize}
            pageSizeOptions={pagedApps.pageSizeOptions}
            unit="个"
            label="应用"
          />
        </div>
      )}

      {/* ==================== REQUESTS TAB ==================== */}
      {tab === 'requests' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <div className="row" style={{ gap: 8 }}>
                <h2>应用 Key 申请审批 ({filteredRequests.length}/{requests.length})</h2>
                {pendingRequests > 0 && (
                  <Badge tone="warning">{pendingRequests} 条待审批</Badge>
                )}
              </div>
              <button
                type="button"
                className="btn-sm"
                disabled={requestsLoading}
                onClick={() => void loadRequests()}
              >
                <RefreshCw className={requestsLoading ? 'animate-spin' : ''} />
                刷新
              </button>
            </div>

            <div className="toolbar" style={{ flexWrap: 'wrap', gap: 8 }}>
              <div className="tabs" role="tablist">
                {(
                  [
                    ['all', `全部 (${requests.length})`],
                    ['pending', `待审批 (${pendingRequests})`],
                    ['approved', '已批准'],
                    ['rejected', '已驳回'],
                  ] as const
                ).map(([st, lbl]) => (
                  <button
                    key={st}
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={reqStatusFilter === st}
                    onClick={() => setReqStatusFilter(st)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <SearchInput
                value={reqQuery}
                onChange={setReqQuery}
                placeholder="搜索应用名、申请人、租户或用途…"
                style={{ flex: '1 1 220px', maxWidth: 320 }}
              />
            </div>

            {requestsError && (
              <div className="inline-alert" role="alert" style={{ margin: '10px 14px' }}>
                <AlertTriangle />
                <span className="grow">加载申请记录失败：{requestsError}</span>
                <button
                  type="button"
                  className="btn-sm"
                  onClick={() => void loadRequests()}
                >
                  重试
                </button>
              </div>
            )}

            {requestsLoading && !requests.length ? (
              <Empty title="正在加载申请记录…" />
            ) : !filteredRequests.length ? (
              <Empty title={requests.length ? '无匹配的申请记录' : '暂无应用申请记录'} />
            ) : (
              <div>
                {pagedRequests.pageItems.map((r) => {
                  const hasRisk = r.scopes.some(isHighRiskScope)
                  return (
                    <div
                      className="list-row"
                      key={r.id}
                      style={
                        r.status === 'pending'
                          ? { background: 'var(--warn-soft)' }
                          : undefined
                      }
                    >
                      <div className="grow" style={{ minWidth: 0 }}>
                        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                          <Badge
                            tone={
                              r.status === 'approved'
                                ? 'success'
                                : r.status === 'rejected'
                                  ? 'danger'
                                  : 'warning'
                            }
                          >
                            {r.status === 'approved'
                              ? '已批准'
                              : r.status === 'rejected'
                                ? '已驳回'
                                : '待审批'}
                          </Badge>
                          <strong>{r.name}</strong>
                          <span className="mono-pill">{r.id}</span>
                          {r.tenant_id && <Badge tone="info">租户: {r.tenant_id}</Badge>}
                          <Badge tone="neutral">{r.approved_qps ?? r.qps} QPS</Badge>
                          {r.status === 'pending' && hasRisk && (
                            <Badge tone="danger">含高危权限</Badge>
                          )}
                          {r.status === 'approved' && r.key_unclaimed && (
                            <Badge
                              tone="warning"
                              title="密钥已生成并暂存，申请人可凭申请回执领取码自助领取（仅可领取一次）；若你已在线下交付可忽略"
                            >
                              待申请人自助领取
                            </Badge>
                          )}
                          {r.status === 'approved' && !r.key_unclaimed && r.claimed_at && (
                            <Badge tone="success" title={`领取时间：${time(r.claimed_at)}`}>
                              申请人已领取
                            </Badge>
                          )}
                        </div>
                        <small style={{ display: 'block', marginTop: 3 }}>
                          申请人：{r.applicant}
                          {r.contact ? ` (${r.contact})` : ''} · {time(r.created)}
                          {r.reason ? ` · 用途：${r.reason}` : ''}
                          {r.reject_reason ? ` · 驳回原因：${r.reject_reason}` : ''}
                        </small>
                        <div className="list-meta" style={{ marginTop: 5, flexWrap: 'wrap' }}>
                          {(r.approved_scopes ?? r.scopes).map((s) => (
                            <Badge key={s} tone={isHighRiskScope(s) ? 'danger' : 'indigo'}>
                              {SCOPE_META[s]?.label ?? s}
                            </Badge>
                          ))}
                        </div>
                      </div>
                      {r.status === 'pending' && (
                        <div className="row">
                          <button
                            type="button"
                            className="btn-sm primary"
                            onClick={() => openApproveReview(r)}
                          >
                            <Check />
                            批准签发
                          </button>
                          <button
                            type="button"
                            className="btn-sm ghost"
                            onClick={() => setRejectTarget(r)}
                          >
                            <X />
                            驳回
                          </button>
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </section>

          <Pagination
            page={pagedRequests.page}
            pageSize={pagedRequests.pageSize}
            total={pagedRequests.total}
            onPageChange={pagedRequests.setPage}
            onPageSizeChange={pagedRequests.setPageSize}
            pageSizeOptions={pagedRequests.pageSizeOptions}
            unit="条"
            label="申请审批"
          />
        </div>
      )}

      {/* ==================== WEBHOOKS TAB ==================== */}
      {tab === 'webhooks' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>Webhook ({data.webhooks.length})</h2>
              <button
                type="button"
                className="primary btn-sm"
                onClick={() => openHookEditor(null)}
              >
                <Plus />
                添加通道
              </button>
            </div>
            {!data.webhooks.length ? (
              <Empty
                title="暂无通道"
                action={
                  <button
                    type="button"
                    className="primary btn-sm"
                    onClick={() => openHookEditor(null)}
                  >
                    <Plus />
                    添加通道
                  </button>
                }
              />
            ) : (
              <div>
                {pagedWebhooks.pageItems.map((h) => (
                  <div className="list-row" key={h.id}>
                    <span className="glyph">
                      <Webhook />
                    </span>
                    <div className="grow" style={{ minWidth: 0 }}>
                      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                        <strong>{h.name}</strong>
                        <Badge tone="info">{WEBHOOK_FORMAT_LABEL[h.format] ?? h.format}</Badge>
                        {h.enabled === false && <Badge tone="danger">已暂停</Badge>}
                        {h.has_secret && <Badge tone="success">已启用签名</Badge>}
                        {h.tenant_id && <Badge tone="neutral">租户: {h.tenant_id}</Badge>}
                        <small>
                          超时 {h.timeout_sec ?? 10}s · 重试 {h.max_attempts ?? 8} 次
                        </small>
                      </div>
                      <small
                        className="mono"
                        style={{
                          marginTop: 2,
                          display: 'block',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}
                        title={h.url}
                      >
                        {h.url}
                      </small>
                      <div className="list-meta" style={{ marginTop: 5, flexWrap: 'wrap' }}>
                        {h.events.map((ev) => (
                          <span className="mono-pill" key={ev}>
                            {ev}
                          </span>
                        ))}
                        {h.filters?.risk_levels?.length ? (
                          <Badge tone="warning">风险: {h.filters.risk_levels.join('/')}</Badge>
                        ) : null}
                        {h.filters?.stream_ids?.length ? (
                          <Badge tone="neutral">点位: {h.filters.stream_ids.join(',')}</Badge>
                        ) : null}
                        {h.filters?.min_score !== undefined ? (
                          <Badge tone="neutral">阈值 ≥ {h.filters.min_score}</Badge>
                        ) : null}
                      </div>
                    </div>
                    <div className="row">
                      <Action
                        size="sm"
                        run={() => runWebhookTest(h)}
                      >
                        <Send />
                        测试
                      </Action>
                      <button
                        type="button"
                        className="btn-sm ghost"
                        onClick={() => openHookEditor(h)}
                      >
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

          <Pagination
            page={pagedWebhooks.page}
            pageSize={pagedWebhooks.pageSize}
            total={pagedWebhooks.total}
            onPageChange={pagedWebhooks.setPage}
            onPageSizeChange={pagedWebhooks.setPageSize}
            pageSizeOptions={pagedWebhooks.pageSizeOptions}
            unit="个"
            label="Webhook"
          />
        </div>
      )}

      {/* ==================== DELIVERIES TAB ==================== */}
      {tab === 'deliveries' && (
        <div className="stack">
          <section className="surface surface-tight">
            <div className="surface-head">
              <h2>投递记录 ({filteredDeliveries.length}/{data.deliveries.length})</h2>
              <div className="row" style={{ gap: 6 }}>
                <button type="button" className="btn-sm ghost" onClick={() => refresh()}>
                  <RefreshCw />
                  刷新
                </button>
                {failedInScope > 0 && (
                  <Action
                    size="sm"
                    variant="primary"
                    run={async () => {
                      const targetHookId =
                        deliveryHookFilter && deliveryHookFilter !== '@ephemeral'
                          ? deliveryHookFilter
                          : undefined
                      const targetHookName = targetHookId
                        ? data.webhooks.find((w) => w.id === targetHookId)?.name ?? targetHookId
                        : '全部通道'
                      const ok = await confirm({
                        title: '确认批量重试失败投递',
                        message: `即将把「${targetHookName}」下 ${failedInScope} 条失败投递重新放入投递队列并立即尝试发送，确定继续吗？`,
                        tone: 'warning',
                        impacts: [
                          `目标通道：${targetHookName}`,
                          `待重放失败记录：${failedInScope} 条（单次最多重放 200 条）`,
                          '下游接收端需确保具备幂等去重能力',
                        ],
                        confirmText: `确认重试 (${failedInScope} 条)`,
                      })
                      if (!ok) return
                      const res = await retryFailedDeliveries(targetHookId, 200)
                      refresh()
                      notice(`已将 ${res.retried} 条失败投递重新入队`, 'success')
                    }}
                  >
                    <RotateCcw />
                    批量重试失败项 ({failedInScope})
                  </Action>
                )}
              </div>
            </div>

            <div className="toolbar" style={{ flexWrap: 'wrap', gap: 8 }}>
              <div className="tabs" role="tablist">
                {(
                  [
                    ['all', '全部'],
                    ['failed', `失败 (${failedDeliveries})`],
                    ['pending', '待投递'],
                    ['delivered', '已送达'],
                  ] as const
                ).map(([st, lbl]) => (
                  <button
                    key={st}
                    type="button"
                    role="tab"
                    className="tab-btn"
                    aria-selected={deliveryStatusFilter === st}
                    onClick={() => setDeliveryStatusFilter(st)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <select
                aria-label="按 Webhook 通道筛选"
                value={deliveryHookFilter}
                onChange={(e) => setDeliveryHookFilter(e.target.value)}
                style={{ width: 'auto', minWidth: 160 }}
              >
                <option value="">全部通道</option>
                <option value="@ephemeral">任务动态回调</option>
                {data.webhooks.map((h) => (
                  <option key={h.id} value={h.id}>
                    {h.name}
                  </option>
                ))}
              </select>
              <SearchInput
                value={deliveryQuery}
                onChange={setDeliveryQuery}
                placeholder="搜索事件名、错误信息或响应…"
                style={{ flex: '1 1 200px', maxWidth: 280 }}
              />
              {(deliveryStatusFilter !== 'all' || deliveryHookFilter || deliveryQuery) && (
                <button
                  type="button"
                  className="btn-sm ghost"
                  onClick={() => {
                    setDeliveryStatusFilter('all')
                    setDeliveryHookFilter('')
                    setDeliveryQuery('')
                  }}
                >
                  重置
                </button>
              )}
            </div>

            {!filteredDeliveries.length ? (
              <Empty title={data.deliveries.length ? '无匹配的投递记录' : '暂无投递记录'} />
            ) : (
              <div>
                {pagedDeliveries.pageItems.map((d) => {
                  const hookName =
                    d.webhook_id === '@ephemeral'
                      ? '任务动态回调'
                      : data.webhooks.find((h) => h.id === d.webhook_id)?.name ?? d.webhook_id
                  const badgeTone =
                    d.status === 'delivered' ? 'success' : d.status === 'failed' ? 'danger' : 'warning'
                  const badgeText =
                    d.status === 'delivered' ? '已送达' : d.status === 'failed' ? '失败' : '待投递'
                  return (
                    <div
                      className="list-row"
                      key={d.id}
                      style={{ cursor: 'pointer' }}
                      onClick={() => setInspectDelivery(d)}
                    >
                      <div className="grow" style={{ minWidth: 0 }}>
                        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                          <Badge tone={badgeTone}>{badgeText}</Badge>
                          <strong>{hookName}</strong>
                          <span className="mono-pill">{d.event}</span>
                          <small>
                            {d.attempts}/{d.max_attempts ?? 8} 次
                          </small>
                          {d.http_status ? (
                            <Badge tone={d.http_status >= 200 && d.http_status < 300 ? 'success' : 'danger'}>
                              HTTP {d.http_status}
                            </Badge>
                          ) : null}
                          {d.latency_ms ? <small>{d.latency_ms}ms</small> : null}
                        </div>
                        <small
                          style={{
                            marginTop: 2,
                            display: 'block',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {time(d.created)}
                          {d.error ? ` · ${d.error}` : ''}
                          {d.response_snippet ? ` · 响应: ${d.response_snippet}` : ''}
                        </small>
                      </div>
                      <div
                        className="row"
                        style={{ gap: 6 }}
                        onClick={(e) => e.stopPropagation()}
                      >
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={() => setInspectDelivery(d)}
                        >
                          <Eye />
                          详情
                        </button>
                        {d.status === 'failed' && (
                          <Action
                            size="sm"
                            run={async () => {
                              await request('deliveries/' + d.id + '/retry', {})
                              refresh()
                              notice('已重新投递', 'success')
                            }}
                          >
                            <RotateCcw />
                            重试
                          </Action>
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </section>

          <Pagination
            page={pagedDeliveries.page}
            pageSize={pagedDeliveries.pageSize}
            total={pagedDeliveries.total}
            onPageChange={pagedDeliveries.setPage}
            onPageSizeChange={pagedDeliveries.setPageSize}
            pageSizeOptions={pagedDeliveries.pageSizeOptions}
            unit="条"
            label="投递记录"
          />
        </div>
      )}

      {/* ==================== JOBS TAB ==================== */}
      {tab === 'jobs' && (
        <>
          <section className="surface surface-tight">
            <div className="surface-head">
              <div className="row" style={{ gap: 8 }}>
                <h2>异步任务 ({data.jobs.length})</h2>
                {activeJobsCount > 0 && (
                  <Badge tone="warning">
                    <LoaderCircle className="animate-spin" />
                    自动轮询中 (3s) · {activeJobsCount} 个进行中
                  </Badge>
                )}
              </div>
              <div className="row" style={{ gap: 6 }}>
                <button type="button" className="btn-sm" onClick={() => refresh()}>
                  <RefreshCw />
                  刷新
                </button>
                <button type="button" className="primary btn-sm" onClick={() => setJobModal(true)}>
                  <Play style={{ width: 12, height: 12 }} />
                  提交任务
                </button>
              </div>
            </div>
            {!data.jobs.length ? (
              <Empty
                title="暂无异步任务"
                action={
                  <button type="button" className="primary btn-sm" onClick={() => setJobModal(true)}>
                    <Play style={{ width: 12, height: 12 }} />
                    提交任务
                  </button>
                }
              />
            ) : (
              <div>
                {pagedJobs.pageItems.map((j) => {
                  const pipeName = data.pipelines.find((p) => p.id === j.pipeline_id)?.name ?? j.pipeline_id
                  const ownerName = j.owner.startsWith('@admin')
                    ? '管理员'
                    : data.apps.find((a) => a.id === j.owner)?.name ?? j.owner
                  const tone =
                    j.status === 'completed' ? 'success' : j.status === 'failed' ? 'danger' : 'warning'
                  const label =
                    j.status === 'completed' ? '已完成' : j.status === 'failed' ? '失败' : '运行中'
                  return (
                    <div className="list-row" key={j.id}>
                      <div className="grow">
                        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                          <Badge tone={tone}>{label}</Badge>
                          <strong>{pipeName}</strong>
                          <span className="mono-pill" title={`完整任务 ID：${j.id}`}>
                            {j.id.slice(0, 12)}
                          </span>
                          <CopyButton text={j.id} label="" title="复制完整任务 ID" />
                          <small>{ownerName}</small>
                        </div>
                        <small style={{ marginTop: 2, display: 'block' }} title={time(j.created)}>
                          {relativeTime(j.created)}
                          {j.error ? ` · ${j.error}` : ''}
                        </small>
                      </div>
                      {(j.result || j.error) && (
                        <button type="button" className="btn-sm ghost" onClick={() => setInspectJob(j)}>
                          <Eye />
                          输出
                        </button>
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </section>
          <Pagination
            page={pagedJobs.page}
            pageSize={pagedJobs.pageSize}
            total={pagedJobs.total}
            onPageChange={pagedJobs.setPage}
            onPageSizeChange={pagedJobs.setPageSize}
            pageSizeOptions={pagedJobs.pageSizeOptions}
            unit="条"
            label="异步任务"
          />
        </>
      )}

      {/* ==================== APP CREATE / EDIT MODAL ==================== */}
      {appModal !== undefined && (
        <Modal
          title={appModal ? '编辑应用' : '签发新应用 Key'}
          size="lg"
          close={() => setAppModal(undefined)}
        >
          <Form
            label={appModal ? '保存修改' : '创建并签发'}
            cancel={() => setAppModal(undefined)}
            stickyFooter
            submit={async (f) => {
              if (!appScopes.length) throw Error('至少选择一项接口权限')
              const name = str(f, 'name')
              if (!name) throw Error('请输入应用名称')
              const a = await save('apps', {
                id: appModal?.id,
                name,
                tenant_id: str(f, 'tenant_id') || null,
                disabled: f.get('disabled') === 'on',
                scopes: appScopes,
                qps: appQps,
                callback_id: str(f, 'callback') || undefined,
                allowed_pipelines: appAllowedPipelines.length ? appAllowedPipelines : undefined,
                allowed_models: appAllowedModels.length ? appAllowedModels : undefined,
              })
              setAppModal(undefined)
              if (a.key) {
                openCreatedKeyModal({ appName: a.name, appId: a.id, key: a.key })
              }
              refresh()
              notice('已保存应用配置', 'success')
            }}
          >
            <div className="pair">
              <label>
                <span>应用名称</span>
                <input name="name" required defaultValue={appModal?.name} placeholder="业务系统名称" />
              </label>
              <label>
                <span>所属租户 (tenant_id)</span>
                <input
                  name="tenant_id"
                  defaultValue={appModal?.tenant_id ?? ''}
                  placeholder="留空为跨租户，填值则严格隔离"
                />
              </label>
            </div>
            <div className="pair">
              <label>
                <span>限流 (QPS, 1~10000)</span>
                <NumberInput
                  value={appQps}
                  onChange={setAppQps}
                  min={1}
                  max={10000}
                  integer
                  fallback={30}
                  required
                />
              </label>
              <label>
                <span>默认异步回调通道</span>
                <select name="callback" defaultValue={appModal?.callback_id ?? ''}>
                  <option value="">无</option>
                  <Options items={data.webhooks} />
                </select>
              </label>
            </div>

            {appModal && (
              <label className="row" style={{ gap: 8 }}>
                <input type="checkbox" name="disabled" defaultChecked={Boolean(appModal.disabled)} />
                <span>暂时禁用此应用密钥</span>
              </label>
            )}

            <ScopeSelector value={appScopes} onChange={setAppScopes} />

            <div className="pair">
              <MultiPickList
                label="允许调用的流程（不选则不限）"
                emptyHint="当前暂无编排流程"
                items={data.pipelines}
                selected={appAllowedPipelines}
                onChange={setAppAllowedPipelines}
              />
              <MultiPickList
                label="允许调用的模型（不选则不限）"
                emptyHint="当前暂无可用模型"
                items={data.models}
                selected={appAllowedModels}
                onChange={setAppAllowedModels}
              />
            </div>
          </Form>
        </Modal>
      )}

      {/* ==================== APPROVE REVIEW MODAL ==================== */}
      {approveTarget && (
        <Modal
          title="审批复核并签发密钥"
          subtitle={`${approveTarget.name} · 申请人 ${approveTarget.applicant}${approveTarget.contact ? ` (${approveTarget.contact})` : ''}`}
          size="lg"
          close={() => setApproveTarget(undefined)}
        >
          <Form
            label="确认批准并签发密钥"
            cancel={() => setApproveTarget(undefined)}
            stickyFooter
            submit={async () => {
              if (!approveScopes.length) throw Error('至少保留一项接口权限')
              const res = await approveAppRequest(approveTarget.id, {
                qps: approveQps,
                scopes: approveScopes,
                tenant_id: approveTenant.trim() || undefined,
              })
              const approvedName = approveTarget.name
              setApproveTarget(undefined)
              if (res.app.key) {
                openCreatedKeyModal({
                  appName: approvedName,
                  appId: res.app.id,
                  key: res.app.key,
                  fromApproval: true,
                })
              }
              await loadRequests()
              refresh()
              notice(`已批准并签发 ${approvedName} 独立密钥`, 'success')
            }}
          >
            {approveTarget.reason && (
              <div
                style={{
                  padding: '8px 12px',
                  borderRadius: 10,
                  background: 'var(--surface-2)',
                  border: '1px solid var(--sep)',
                  fontSize: 12.5,
                }}
              >
                <strong>申请用途说明：</strong>
                <span>{approveTarget.reason}</span>
              </div>
            )}

            <div className="pair">
              <label>
                <span>核定限流 (QPS, 1~10000)</span>
                <NumberInput
                  value={approveQps}
                  onChange={setApproveQps}
                  min={1}
                  max={10000}
                  integer
                  fallback={30}
                />
              </label>
              <label>
                <span>核定租户隔离 (tenant_id)</span>
                <input
                  value={approveTenant}
                  onChange={(e) => setApproveTenant(e.target.value)}
                  placeholder="留空为跨租户"
                />
              </label>
            </div>

            <ScopeSelector
              value={approveScopes}
              onChange={setApproveScopes}
              highlightRisk
            />

            <small className="muted">
              批准签发后，系统会在本页一次性展示新密钥明文（你可直接复制给申请人），同时申请人也可凭申请时保存的领取码通过自助接口领取一次。
            </small>
          </Form>
        </Modal>
      )}

      {/* ==================== ROTATE KEY MODAL ==================== */}
      {rotateTarget && (
        <Modal
          title="轮换应用密钥"
          subtitle={`${rotateTarget.name} (${rotateTarget.id})`}
          size="sm"
          close={() => setRotateTarget(undefined)}
        >
          <Form
            label={rotateGrace === 0 ? '立即作废旧密钥并生成新密钥' : '生成新密钥'}
            submitVariant={rotateGrace === 0 ? 'danger' : 'primary'}
            cancel={() => setRotateTarget(undefined)}
            submit={async () => {
              const target = rotateTarget
              const grace = rotateGrace
              const rotated = await rotateAppKey(target.id, grace)
              setRotateTarget(undefined)
              if (rotated.key) {
                openCreatedKeyModal({
                  appName: target.name,
                  appId: target.id,
                  key: rotated.key,
                  gracePeriodSec: grace,
                })
              }
              refresh()
              notice(
                grace > 0
                  ? `已生成新密钥，旧密钥保留 ${Math.round(grace / 3600)} 小时宽限期`
                  : '已立即作废旧密钥并生成新密钥',
                'success',
              )
            }}
          >
            <label>
              <span>旧密钥宽限期（双密钥平滑过渡）</span>
              <select
                value={String(rotateGrace)}
                onChange={(e) => setRotateGrace(Number(e.target.value))}
              >
                <option value="86400">24 小时（推荐平滑切换）</option>
                <option value="3600">1 小时</option>
                <option value="604800">7 天</option>
                <option value="0">0 秒（立即作废旧密钥 · 危险）</option>
              </select>
            </label>
            {rotateGrace === 0 && (
              <div className="inline-alert" role="alert">
                <AlertTriangle />
                <span>
                  选择 0 秒宽限期将立即吊销旧密钥！正在使用旧密钥的线上业务会立刻收到 401 鉴权错误并断流，仅在密钥已确认泄露时使用。
                </span>
              </div>
            )}
          </Form>
        </Modal>
      )}

      {/* ==================== REJECT REQUEST MODAL ==================== */}
      {rejectTarget && (
        <Modal
          title="驳回应用密钥申请"
          subtitle={`${rejectTarget.name} · 申请人 ${rejectTarget.applicant}`}
          size="sm"
          close={() => setRejectTarget(undefined)}
        >
          <Form
            label="确认驳回"
            submitVariant="danger"
            cancel={() => setRejectTarget(undefined)}
            submit={async (f) => {
              await rejectAppRequest(rejectTarget.id, str(f, 'reason') || undefined)
              setRejectTarget(undefined)
              await loadRequests()
              notice('已驳回该申请', 'info')
            }}
          >
            <label>
              <span>驳回说明</span>
              <textarea name="reason" rows={3} placeholder="填写需要补充的材料或权限调整建议" />
            </label>
          </Form>
        </Modal>
      )}

      {/* ==================== SUBMIT JOB MODAL ==================== */}
      {jobModal && (
        <Modal title="提交异步任务" close={() => setJobModal(false)}>
          <Form
            label="提交"
            cancel={() => setJobModal(false)}
            submit={async (f) => {
              const pid = str(f, 'pipeline_id')
              const query = str(f, 'query')
              const image = await readImage(f)
              await submitJob(pid, { query, ...(image ? { image } : {}) })
              setJobModal(false)
              refresh()
              setTimeout(refresh, 1500)
              notice('已提交异步任务', 'success')
            }}
          >
            <label>
              <span>流程</span>
              <select name="pipeline_id" required defaultValue={data.pipelines[0]?.id ?? 'qa'}>
                <Options items={data.pipelines} />
              </select>
            </label>
            <label>
              <span>输入</span>
              <textarea
                name="query"
                rows={3}
                placeholder="输入提交给编排流程的问题或任务指令，例如：检查画面是否存在安全隐患并给出处置建议"
                required
              />
            </label>
            <Upload label="图片（可选）" />
          </Form>
        </Modal>
      )}

      {/* ==================== ONE-TIME CREATED KEY MODAL (HARDENED) ==================== */}
      {createdKey && (
        <Modal
          title="应用独立密钥（仅展示一次）"
          subtitle={`归属应用：${createdKey.appName}${createdKey.appId ? ` (${createdKey.appId})` : ''}`}
          size="md"
          dismissOnBackdrop={false}
          closeOnEsc={false}
          hideCloseButton={true}
          close={() => void closeCreatedKeyModal()}
          footer={
            <div className="row-between" style={{ width: '100%', gap: 8, flexWrap: 'wrap' }}>
              <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className={keyCopied ? '' : 'primary'}
                  style={
                    keyCopied
                      ? {
                          background: 'var(--ok-soft)',
                          borderColor: 'var(--ok-dot)',
                          color: 'var(--ok)',
                        }
                      : undefined
                  }
                  onClick={async () => {
                    const ok = await copyText(createdKey.key)
                    if (ok) {
                      setKeyCopied(true)
                      notice('已复制 API 密钥（弹窗保持打开）', 'success')
                    } else {
                      notice('复制失败，请手动选中上方明文复制', 'error')
                    }
                  }}
                >
                  {keyCopied ? <Check /> : <Copy />}
                  {keyCopied ? '已复制 ✓' : '复制密钥'}
                </button>
                <button
                  type="button"
                  onClick={async () => {
                    const ok = await copyText(`Authorization: Bearer ${createdKey.key}`)
                    if (ok) {
                      setBearerCopied(true)
                      setKeyCopied(true)
                      notice('已复制 Bearer 请求头', 'success')
                      setTimeout(() => setBearerCopied(false), 1800)
                    } else {
                      notice('复制失败，请手动复制', 'error')
                    }
                  }}
                >
                  {bearerCopied ? <Check style={{ color: 'var(--ok-dot)' }} /> : <Copy />}
                  {bearerCopied ? '已复制请求头 ✓' : '复制 Bearer 请求头'}
                </button>
              </div>
              <button
                type="button"
                className={keyCopied ? 'primary' : ''}
                onClick={() => void closeCreatedKeyModal()}
              >
                我已妥善保存，关闭
              </button>
            </div>
          }
        >
          <div className="stack-sm">
            <div className="inline-alert" role="alert">
              <AlertTriangle />
              <span>
                <strong>安全提示：此密钥明文仅展示这一次！</strong>
                关闭后服务端不再保留明文，无法找回，丢失仅能通过“轮换”重新生成。
              </span>
            </div>

            <div
              className="row"
              style={{
                gap: 8,
                flexWrap: 'wrap',
                padding: '6px 10px',
                borderRadius: 8,
                background: 'var(--surface-2)',
                border: '1px solid var(--sep)',
                fontSize: 12.5,
              }}
            >
              <span>
                归属应用：<strong>{createdKey.appName}</strong>
              </span>
              {createdKey.appId && <span className="mono-pill">{createdKey.appId}</span>}
              {createdKey.gracePeriodSec !== undefined && (
                <Badge tone={createdKey.gracePeriodSec === 0 ? 'danger' : 'warning'}>
                  {createdKey.gracePeriodSec === 0
                    ? '旧密钥已立即作废'
                    : `旧密钥宽限 ${Math.round(createdKey.gracePeriodSec / 3600)} 小时`}
                </Badge>
              )}
            </div>

            <pre className="code-block" style={{ userSelect: 'all', wordBreak: 'break-all' }}>
              {createdKey.key}
            </pre>

            {createdKey.fromApproval && (
              <small className="muted">
                交付说明：你可以直接复制此密钥线下交付给业务方；同时该密钥也已关联到自助领取通道，申请人凭申请时的领取码可自助领取一次（领取后服务端立即清除暂存）。
              </small>
            )}
          </div>
        </Modal>
      )}

      {/* ==================== WEBHOOK CREATE / EDIT MODAL ==================== */}
      {hookModal !== undefined && (
        <Modal
          title={hookModal ? '编辑 Webhook 通道' : '添加 Webhook 通道'}
          size="lg"
          close={() => setHookModal(undefined)}
        >
          <Form
            label="保存通道"
            cancel={() => setHookModal(undefined)}
            stickyFooter
            submit={async (f) => {
              const events = csv(hookEventsDraft)
              if (!events.length) throw Error('至少选择一个订阅事件')

              // Build headers from KV rows
              const headersObj: Record<string, string> = {}
              for (const row of hookHeaderRows) {
                const k = row.key.trim()
                const v = row.value.trim()
                if (!k && !v) continue
                if (!k) throw Error('自定义请求头存在已填值但未填 Header 名称的行')
                headersObj[k] = v
              }
              const headers = Object.keys(headersObj).length ? headersObj : undefined

              const filters: Hook['filters'] =
                hookFilterRisks.length || hookFilterStreams.length || hookMinScoreEnabled
                  ? {
                      ...(hookFilterRisks.length ? { risk_levels: hookFilterRisks } : {}),
                      ...(hookFilterStreams.length ? { stream_ids: hookFilterStreams } : {}),
                      ...(hookMinScoreEnabled ? { min_score: hookMinScore } : {}),
                    }
                  : undefined

              await save('webhooks', {
                ...identity(f, data.webhooks, hookModal ?? undefined),
                url: str(f, 'url'),
                format: str(f, 'format') as Hook['format'],
                secret: hookSecretDraft.trim() || undefined,
                enabled: f.get('enabled') === 'on',
                tenant_id: str(f, 'tenant_id') || null,
                timeout_sec: hookTimeout,
                max_attempts: hookMaxAttempts,
                headers,
                filters,
                events,
              })
              refresh()
              setHookModal(undefined)
              notice('已保存 Webhook 通道', 'success')
            }}
          >
            {/* 基础配置 */}
            <Identity item={hookModal ?? undefined} idPlaceholder="sec-biz-hook" />
            <label>
              <span>回调 URL</span>
              <input
                type="url"
                name="url"
                required
                defaultValue={hookModal?.url}
                placeholder="https://biz.example.com/omni/webhook"
              />
            </label>
            <div className="pair">
              <label>
                <span>推送格式</span>
                <select name="format" defaultValue={hookModal?.format ?? 'json'}>
                  {Object.entries(WEBHOOK_FORMAT_LABEL).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
              <label className="row" style={{ gap: 8, alignSelf: 'end', paddingBottom: 8 }}>
                <input
                  type="checkbox"
                  name="enabled"
                  defaultChecked={hookModal ? hookModal.enabled !== false : true}
                />
                <span>启用此回调通道</span>
              </label>
            </div>

            <label>
              <span className="row-between">
                <span>签名密钥（启用 V1+V2 HMAC-SHA256 验签）</span>
                <button
                  type="button"
                  className="btn-sm ghost"
                  style={{ minHeight: 22, padding: '0 6px', fontSize: 11.5 }}
                  onClick={() => {
                    setHookSecretDraft(generateRandomSecret(32))
                    setShowHookSecret(true)
                  }}
                >
                  <Sparkles style={{ width: 12, height: 12 }} />
                  生成随机密钥
                </button>
              </span>
              <div className="row" style={{ gap: 6 }}>
                <input
                  type={showHookSecret ? 'text' : 'password'}
                  value={hookSecretDraft}
                  onChange={(e) => setHookSecretDraft(e.target.value)}
                  placeholder={hookModal ? '留空则保持原签名密钥不变' : '可选，建议点击右侧生成 32 位随机密钥'}
                  style={{ flex: 1 }}
                />
                <button
                  type="button"
                  className="icon-btn"
                  title={showHookSecret ? '隐藏密钥' : '显示密钥'}
                  aria-label={showHookSecret ? '隐藏密钥' : '显示密钥'}
                  onClick={() => setShowHookSecret((v) => !v)}
                >
                  {showHookSecret ? <EyeOff /> : <Eye />}
                </button>
                {hookSecretDraft && <CopyButton text={hookSecretDraft} label="" title="复制密钥" />}
              </div>
            </label>

            <div className="stack-sm" style={{ gap: 6 }}>
              <label>
                <span>订阅事件（可点选下方常用事件，或逗号分隔手填）</span>
                <input
                  name="events"
                  required
                  value={hookEventsDraft}
                  onChange={(e) => setHookEventsDraft(e.target.value)}
                />
              </label>
              <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                {EVENT_PRESETS.map((ev) => {
                  const selected = csv(hookEventsDraft).includes(ev)
                  return (
                    <button
                      key={ev}
                      type="button"
                      className={`overlay-chip ${selected ? 'active' : ''}`}
                      aria-pressed={selected}
                      onClick={() => toggleEventPreset(ev)}
                    >
                      {ev}
                    </button>
                  )
                })}
              </div>
            </div>

            {/* 高级设置（默认折叠） */}
            <details className="stream-cfg-advanced">
              <summary>
                高级设置（过滤规则 / 重试策略 / 自定义请求头 / 租户）
                {advancedHookCount > 0 ? ` · 已配置 ${advancedHookCount} 项` : ''}
              </summary>
              <div className="stream-cfg-advanced-body">
                <div className="pair">
                  <label>
                    <span>归属租户 (tenant_id)</span>
                    <input
                      name="tenant_id"
                      defaultValue={hookModal?.tenant_id ?? ''}
                      placeholder="留空接收全局事件"
                    />
                  </label>
                  <div className="pair">
                    <label>
                      <span>超时 (秒, 3~60)</span>
                      <NumberInput
                        value={hookTimeout}
                        onChange={setHookTimeout}
                        min={3}
                        max={60}
                        integer
                        fallback={10}
                      />
                    </label>
                    <label>
                      <span>最大重试 (1~12)</span>
                      <NumberInput
                        value={hookMaxAttempts}
                        onChange={setHookMaxAttempts}
                        min={1}
                        max={12}
                        integer
                        fallback={8}
                      />
                    </label>
                  </div>
                </div>

                <div className="stack-sm" style={{ gap: 6 }}>
                  <span className="field-label" style={{ marginBottom: 0 }}>
                    过滤风险等级（不选则接收全部等级）
                  </span>
                  <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                    {RISK_LEVEL_OPTIONS.map((opt) => {
                      const active = hookFilterRisks.includes(opt.value)
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          className={`overlay-chip ${active ? 'active' : ''}`}
                          aria-pressed={active}
                          onClick={() => toggleRiskChip(opt.value)}
                        >
                          {opt.label}
                        </button>
                      )
                    })}
                  </div>
                </div>

                <MultiPickList
                  label="过滤点位 / 视频流（不选则接收全部点位）"
                  emptyHint="当前暂无视频流"
                  items={data.streams}
                  selected={hookFilterStreams}
                  onChange={setHookFilterStreams}
                />

                <div className="row" style={{ gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                  <label className="row" style={{ gap: 6 }}>
                    <input
                      type="checkbox"
                      checked={hookMinScoreEnabled}
                      onChange={(e) => setHookMinScoreEnabled(e.target.checked)}
                    />
                    <span>启用最低置信度过滤 (0~1)</span>
                  </label>
                  {hookMinScoreEnabled && (
                    <NumberInput
                      value={hookMinScore}
                      onChange={setHookMinScore}
                      min={0}
                      max={1}
                      step={0.05}
                      fallback={0.5}
                      style={{ width: 110 }}
                    />
                  )}
                </div>

                <div className="stack-sm" style={{ gap: 6 }}>
                  <div className="row-between">
                    <span className="field-label" style={{ marginBottom: 0 }}>
                      自定义 HTTP 请求头
                    </span>
                    <button
                      type="button"
                      className="btn-sm ghost"
                      onClick={() =>
                        setHookHeaderRows((prev) => [
                          ...prev,
                          { id: `kv-${Date.now()}-${Math.random()}`, key: '', value: '' },
                        ])
                      }
                    >
                      <Plus />
                      添加请求头
                    </button>
                  </div>
                  {!hookHeaderRows.length ? (
                    <small className="muted">未配置自定义请求头（例如 X-Biz-Token、Authorization 等）</small>
                  ) : (
                    <div className="stack-sm" style={{ gap: 6 }}>
                      {hookHeaderRows.map((row) => (
                        <div className="kv-row" key={row.id}>
                          <input
                            placeholder="Header 名称，如 X-Biz-Token"
                            value={row.key}
                            onChange={(e) =>
                              setHookHeaderRows((prev) =>
                                prev.map((r) => (r.id === row.id ? { ...r, key: e.target.value } : r)),
                              )
                            }
                          />
                          <input
                            placeholder="Header 值"
                            value={row.value}
                            onChange={(e) =>
                              setHookHeaderRows((prev) =>
                                prev.map((r) =>
                                  r.id === row.id ? { ...r, value: e.target.value } : r,
                                ),
                              )
                            }
                          />
                          <button
                            type="button"
                            className="icon-btn danger-ghost btn-sm"
                            aria-label="删除请求头"
                            title="删除"
                            onClick={() =>
                              setHookHeaderRows((prev) => prev.filter((r) => r.id !== row.id))
                            }
                          >
                            <Trash2 />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </details>
          </Form>
        </Modal>
      )}

      {/* ==================== WEBHOOK TEST RESULT DRAWER ==================== */}
      {testDrawer && (
        <Drawer
          title="Webhook 测试结果"
          subtitle={`${testDrawer.hook.name} · ${WEBHOOK_FORMAT_LABEL[testDrawer.hook.format] ?? testDrawer.hook.format}`}
          close={() => {
            testPollAbortRef.current?.abort()
            setTestDrawer(null)
          }}
        >
          <div className="stack">
            <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
              <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                {testDrawer.delivery.status === 'delivered' ? (
                  <Badge tone="success">投递成功</Badge>
                ) : testDrawer.delivery.status === 'failed' ? (
                  <Badge tone="danger">投递失败</Badge>
                ) : (
                  <Badge tone="warning">
                    {testDrawer.polling && <LoaderCircle className="animate-spin" />}
                    {testDrawer.polling ? '投递中，正在等待响应…' : '待投递 / 队列中'}
                  </Badge>
                )}
                {testDrawer.delivery.http_status ? (
                  <Badge
                    tone={
                      testDrawer.delivery.http_status >= 200 &&
                      testDrawer.delivery.http_status < 300
                        ? 'success'
                        : 'danger'
                    }
                  >
                    HTTP {testDrawer.delivery.http_status}
                  </Badge>
                ) : null}
                {testDrawer.delivery.latency_ms !== undefined && (
                  <Badge tone="neutral">{testDrawer.delivery.latency_ms} ms</Badge>
                )}
                <Badge tone="neutral">
                  尝试 {testDrawer.delivery.attempts}/{testDrawer.delivery.max_attempts ?? 8}
                </Badge>
              </div>
              <div className="row" style={{ gap: 6 }}>
                <button
                  type="button"
                  className="btn-sm"
                  onClick={() => void refreshTestDelivery()}
                >
                  <RefreshCw />
                  刷新状态
                </button>
                <button
                  type="button"
                  className="btn-sm primary"
                  onClick={() => {
                    testPollAbortRef.current?.abort()
                    const hookId = testDrawer.hook.id
                    setTestDrawer(null)
                    setDeliveryHookFilter(hookId)
                    setDeliveryStatusFilter('all')
                    setDeliveryQuery('')
                    setTab('deliveries')
                  }}
                >
                  查看该通道投递记录
                  <ArrowUpRight />
                </button>
              </div>
            </div>

            <div
              className="stack-sm"
              style={{
                padding: '10px 12px',
                borderRadius: 10,
                background: 'var(--surface-2)',
                border: '1px solid var(--sep)',
                fontSize: 12.5,
              }}
            >
              <div className="row-between" style={{ gap: 8 }}>
                <span className="muted">目标地址</span>
                <CopyButton text={testDrawer.hook.url} label="复制 URL" />
              </div>
              <code style={{ wordBreak: 'break-all' }}>{testDrawer.hook.url}</code>
              {testDrawer.delivery.id && (
                <div className="row-between" style={{ gap: 8 }}>
                  <span className="muted">投递 ID：{testDrawer.delivery.id}</span>
                  <CopyButton text={testDrawer.delivery.id} label="复制 ID" />
                </div>
              )}
            </div>

            {testDrawer.delivery.error && (
              <div className="inline-alert" role="alert">
                <AlertTriangle />
                <span className="grow" style={{ wordBreak: 'break-word' }}>
                  {testDrawer.delivery.error}
                </span>
              </div>
            )}

            <div className="stack-sm">
              <div className="row-between">
                <strong>响应体</strong>
                {testDrawer.delivery.response_snippet && (
                  <CopyButton text={testDrawer.delivery.response_snippet} label="复制响应" />
                )}
              </div>
              {testDrawer.delivery.response_snippet ? (
                <pre className="code-block" style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}>
                  {testDrawer.delivery.response_snippet}
                </pre>
              ) : (
                <small className="muted">
                  {testDrawer.delivery.status === 'pending'
                    ? '等待目标服务器返回响应…'
                    : '目标服务器未返回响应正文'}
                </small>
              )}
            </div>

            {testDrawer.delivery.payload !== undefined && (
              <div className="stack-sm">
                <strong>测试请求载荷</strong>
                <Json value={testDrawer.delivery.payload} />
              </div>
            )}
          </div>
        </Drawer>
      )}

      {/* ==================== DELIVERY DETAIL DRAWER ==================== */}
      {inspectDelivery && (
        <Drawer
          title="投递详情"
          subtitle={`${inspectDelivery.event} · ${time(inspectDelivery.created)}`}
          close={() => setInspectDelivery(null)}
        >
          {(() => {
            const hook = data.webhooks.find((h) => h.id === inspectDelivery.webhook_id)
            const hookName =
              inspectDelivery.webhook_id === '@ephemeral'
                ? '任务动态回调'
                : hook?.name ?? inspectDelivery.webhook_id
            const tone =
              inspectDelivery.status === 'delivered'
                ? 'success'
                : inspectDelivery.status === 'failed'
                  ? 'danger'
                  : 'warning'
            const statusText =
              inspectDelivery.status === 'delivered'
                ? '已送达'
                : inspectDelivery.status === 'failed'
                  ? '投递失败'
                  : '待投递'
            return (
              <div className="stack">
                <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
                  <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                    <Badge tone={tone}>{statusText}</Badge>
                    {inspectDelivery.http_status ? (
                      <Badge
                        tone={
                          inspectDelivery.http_status >= 200 && inspectDelivery.http_status < 300
                            ? 'success'
                            : 'danger'
                        }
                      >
                        HTTP {inspectDelivery.http_status}
                      </Badge>
                    ) : null}
                    {inspectDelivery.latency_ms !== undefined && (
                      <Badge tone="neutral">{inspectDelivery.latency_ms} ms</Badge>
                    )}
                    <Badge tone="neutral">
                      重试进度 {inspectDelivery.attempts}/{inspectDelivery.max_attempts ?? 8}
                    </Badge>
                  </div>
                  {inspectDelivery.status === 'failed' && (
                    <Action
                      size="sm"
                      variant="primary"
                      run={async () => {
                        await request('deliveries/' + inspectDelivery.id + '/retry', {})
                        refresh()
                        setInspectDelivery(null)
                        notice('已重新投递该记录', 'success')
                      }}
                    >
                      <RotateCcw />
                      立即重试
                    </Action>
                  )}
                </div>

                <div
                  className="stack-sm"
                  style={{
                    padding: '10px 12px',
                    borderRadius: 10,
                    background: 'var(--surface-2)',
                    border: '1px solid var(--sep)',
                    fontSize: 12.5,
                  }}
                >
                  <div className="row-between" style={{ gap: 8 }}>
                    <span>
                      目标通道：<strong>{hookName}</strong>
                    </span>
                    <CopyButton text={inspectDelivery.id} label="复制投递 ID" />
                  </div>
                  {(hook?.url || inspectDelivery.url) && (
                    <code style={{ wordBreak: 'break-all' }}>{hook?.url ?? inspectDelivery.url}</code>
                  )}
                  <small>
                    创建时间：{time(inspectDelivery.created)}
                    {inspectDelivery.updated ? ` · 最近更新：${time(inspectDelivery.updated)}` : ''}
                    {inspectDelivery.status === 'pending' && inspectDelivery.next_at
                      ? ` · 下次重试：${time(inspectDelivery.next_at)}`
                      : ''}
                  </small>
                </div>

                {inspectDelivery.error && (
                  <div className="inline-alert" role="alert">
                    <AlertTriangle />
                    <span className="grow" style={{ wordBreak: 'break-word' }}>
                      {inspectDelivery.error}
                    </span>
                    <CopyButton text={inspectDelivery.error} label="复制" />
                  </div>
                )}

                <div className="stack-sm">
                  <div className="row-between">
                    <strong>完整响应体</strong>
                    {inspectDelivery.response_snippet && (
                      <CopyButton text={inspectDelivery.response_snippet} label="复制响应体" />
                    )}
                  </div>
                  {inspectDelivery.response_snippet ? (
                    <pre
                      className="code-block"
                      style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-all' }}
                    >
                      {inspectDelivery.response_snippet}
                    </pre>
                  ) : (
                    <small className="muted">无响应内容</small>
                  )}
                </div>

                <div className="stack-sm">
                  <strong>投递载荷与原始记录</strong>
                  <Json
                    value={
                      inspectDelivery.payload !== undefined
                        ? inspectDelivery.payload
                        : inspectDelivery
                    }
                  />
                </div>
              </div>
            )
          })()}
        </Drawer>
      )}

      {/* ==================== USAGE DRAWER ==================== */}
      {usageDrawer && (
        <Drawer
          title="应用调用统计"
          subtitle={`${usageDrawer.name ?? usageDrawer.app_id} · ${usageDrawer.qps ?? '-'} QPS`}
          close={() => setUsageDrawer(undefined)}
        >
          {!usageDrawer.daily.length ? (
            <Empty title="暂无调用记录" />
          ) : (
            <div className="stack-sm">
              {usageDrawer.daily.map((row) => (
                <div className="list-row" key={`${row.day}:${row.scope}`}>
                  <div className="grow">
                    <div className="row" style={{ gap: 6 }}>
                      <strong>{row.day}</strong>
                      <Badge tone="indigo">{SCOPE_META[row.scope]?.label ?? row.scope}</Badge>
                    </div>
                    <small style={{ marginTop: 2, display: 'block' }}>
                      请求 {row.requests} · 4xx {row.errors_4xx} · 5xx {row.errors_5xx} · 限流{' '}
                      {row.rate_limited}
                      {row.input_tokens + row.output_tokens > 0
                        ? ` · Tokens ${row.input_tokens}/${row.output_tokens}`
                        : ''}
                    </small>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Drawer>
      )}

      {/* ==================== JOB INSPECT DRAWER ==================== */}
      {inspectJob && (
        <Drawer
          title="任务输出"
          subtitle={`${inspectJob.id.slice(0, 12)} · ${time(inspectJob.created)}`}
          headerExtra={<CopyButton text={inspectJob.id} label="复制 ID" />}
          close={() => setInspectJob(undefined)}
        >
          <RunResultView result={inspectJob.result} error={inspectJob.error} />
        </Drawer>
      )}

      {/* ==================== SDK EXAMPLES DRAWER ==================== */}
      {sdkOpen && (
        <Drawer title="业务对接示例" close={() => setSdkOpen(false)}>
          <div className="stack-sm">
            <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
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
              <CopyButton text={SDK_EXAMPLES[sdk].code} />
            </div>
            <pre className="code-block">{SDK_EXAMPLES[sdk].code}</pre>
          </div>
        </Drawer>
      )}
    </div>
  )
}
