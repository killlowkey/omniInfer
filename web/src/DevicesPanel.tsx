import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  Cctv,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Link2,
  LoaderCircle,
  Pencil,
  Play,
  Plus,
  Radar,
  Radio,
  RefreshCcw,
  Settings,
  Trash2,
  Video,
} from 'lucide-react'
import {
  batchStreamAction,
  bindDeviceChannels,
  deleteDevice,
  discoverOnvif,
  getEngines,
  getGb28181Config,
  listDevices,
  listPlugins,
  modelSupportsVision,
  isExplicitVisionModel,
  probeOnvif,
  saveDevice,
  syncDevice,
  updateGb28181Config,
  type AnalysisMode,
  type Device,
  type DeviceChannel,
  type EngineDescriptor,
  type Gb28181ConfigResponse,
  type OnvifDiscovered,
  type PluginInfo,
} from './api'
import { resolvePluginMeta } from './EnginesAndPlugins'
import {
  Action,
  Badge,
  CopyButton,
  Empty,
  Form,
  Modal,
  NumberInput,
  Options,
  relativeTime,
  SearchInput,
  StatusDot,
  str,
  useConsole,
} from './ui'
import { Pagination, usePagination } from './Pagination'

const FALLBACK_CV_ENGINES: { id: string; name: string }[] = [
  { id: 'onnx', name: 'ONNX Runtime' },
  { id: 'ultralytics', name: 'Ultralytics YOLO' },
  { id: 'tensorrt', name: 'NVIDIA TensorRT' },
  { id: 'openvino', name: 'Intel OpenVINO' },
  { id: 'ascend_cann', name: '华为昇腾 CANN' },
  { id: 'rknn', name: '瑞芯微 RKNN' },
  { id: 'mock', name: '本地演示 (Mock)' },
]

const FALLBACK_PLUGINS: { name: string; title: string }[] = [
  { name: 'object_detect', title: '通用目标检测' },
  { name: 'ppe_safety', title: '安全帽与反光衣合规' },
  { name: 'fire_smoke', title: '烟火融合检测' },
  { name: 'intrusion', title: '区域入侵越界' },
  { name: 'traffic_count', title: '道路车流统计' },
  { name: 'defect_inspect', title: '产线表面缺陷' },
]

function normalizeEndpoint(raw?: string): string {
  return (raw ?? '').trim().toLowerCase().replace(/\/+$/, '')
}

function formatGbAccessParams(gb: Gb28181ConfigResponse): string {
  const cfg = gb.config
  const rt = gb.runtime
  const host = cfg.public_ip || rt?.public_ip || cfg.listen_host
  const port = rt?.listen_port ?? cfg.listen_port
  return [
    `SIP 服务器国标 ID: ${cfg.sip_id}`,
    `SIP 服务器域: ${cfg.sip_domain}`,
    `SIP 服务器地址: ${host}`,
    `SIP 服务器端口: ${port} (UDP / TCP)`,
    `RTP 端口范围: ${cfg.rtp_port_start} - ${cfg.rtp_port_end}`,
    `鉴权密码: ${cfg.has_password ? '已启用（请填写已配置的 SIP 密码）' : '未启用（免鉴权）'}`,
  ].join('\n')
}

export function DevicesPanel({ onStreamsChanged }: { onStreamsChanged?: () => void }) {
  const { data, refresh, notice, confirm, navigate } = useConsole()
  const [devices, setDevices] = useState<Device[]>([])
  const [gbInfo, setGbInfo] = useState<Gb28181ConfigResponse>()
  const [filterProto, setFilterProto] = useState<'all' | 'onvif' | 'gb28181'>('all')
  const [filterStatus, setFilterStatus] = useState<'all' | 'online' | 'offline' | 'pending'>('all')
  const [query, setQuery] = useState('')
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState('')
  const [gbLoading, setGbLoading] = useState(false)
  const [gbError, setGbError] = useState('')
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [addMenuOpen, setAddMenuOpen] = useState(false)
  const addMenuRef = useRef<HTMLDivElement>(null)

  // Dynamic engines & plugins for Bind modal
  const [cvEngines, setCvEngines] = useState<{ id: string; name: string; disabled?: boolean }[]>(
    FALLBACK_CV_ENGINES,
  )
  const [pluginList, setPluginList] = useState<{ name: string; title: string }[]>(FALLBACK_PLUGINS)

  // Modals
  const [editModal, setEditModal] = useState<{
    protocol: 'onvif' | 'gb28181'
    device?: Device
    prefill?: Partial<Device>
  }>()
  const [discoverOpen, setDiscoverOpen] = useState(false)
  const [discovering, setDiscovering] = useState(false)
  const [discovered, setDiscovered] = useState<OnvifDiscovered[]>([])
  const [gbModalOpen, setGbModalOpen] = useState(false)
  const [bindModal, setBindModal] = useState<{
    device: Device
    selectedChannels: string[]
  }>()
  const [probeResult, setProbeResult] = useState<{
    manufacturer?: string
    model?: string
    firmware?: string
    media_url?: string
    ptz_url?: string
    channels: DeviceChannel[]
  }>()
  const [probing, setProbing] = useState(false)

  // Controlled edit modal drafts
  const [draftEndpoint, setDraftEndpoint] = useState('')
  const [draftUser, setDraftUser] = useState('')
  const [draftPass, setDraftPass] = useState('')
  const [draftGbId, setDraftGbId] = useState('')

  // Controlled GB28181 config modal drafts
  const [gbDraftEnabled, setGbDraftEnabled] = useState(false)
  const [gbDraftSipId, setGbDraftSipId] = useState('')
  const [gbDraftSipDomain, setGbDraftSipDomain] = useState('')
  const [gbDraftHost, setGbDraftHost] = useState('0.0.0.0')
  const [gbDraftPort, setGbDraftPort] = useState(5060)
  const [gbDraftPublicIp, setGbDraftPublicIp] = useState('')
  const [gbDraftPassword, setGbDraftPassword] = useState('')
  const [gbDraftRtpStart, setGbDraftRtpStart] = useState(30000)
  const [gbDraftRtpEnd, setGbDraftRtpEnd] = useState(30500)
  const [gbDraftRtspTpl, setGbDraftRtspTpl] = useState('')

  // Controlled Bind modal state
  const [bindMode, setBindMode] = useState<AnalysisMode>('hybrid')
  const [bindEngine, setBindEngine] = useState('onnx')
  const [bindPlugin, setBindPlugin] = useState('object_detect')
  const [bindVlmModel, setBindVlmModel] = useState('')
  const [bindFps, setBindFps] = useState(2)
  const [bindThreshold, setBindThreshold] = useState(0.35)
  const [bindCooldown, setBindCooldown] = useState(15)
  const [bindPipeline, setBindPipeline] = useState('')
  const [bindAutoStart, setBindAutoStart] = useState(true)
  const [bindChannelQuery, setBindChannelQuery] = useState('')

  // Close "接入设备" dropdown on outside click / Escape
  useEffect(() => {
    if (!addMenuOpen) return
    const onDown = (e: MouseEvent) => {
      if (addMenuRef.current && !addMenuRef.current.contains(e.target as Node)) {
        setAddMenuOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setAddMenuOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [addMenuOpen])

  const syncGbDraftFromInfo = useCallback((info: Gb28181ConfigResponse) => {
    setGbDraftEnabled(Boolean(info.config.enabled))
    setGbDraftSipId(info.config.sip_id ?? '')
    setGbDraftSipDomain(info.config.sip_domain ?? '')
    setGbDraftHost(info.config.listen_host ?? '0.0.0.0')
    setGbDraftPort(info.config.listen_port ?? 5060)
    setGbDraftPublicIp(info.config.public_ip ?? '')
    setGbDraftPassword('')
    setGbDraftRtpStart(info.config.rtp_port_start ?? 30000)
    setGbDraftRtpEnd(info.config.rtp_port_end ?? 30500)
    setGbDraftRtspTpl(info.config.media_server_rtsp_template ?? '')
  }, [])

  const fetchGbConfig = useCallback(async () => {
    setGbLoading(true)
    setGbError('')
    try {
      const gb = await getGb28181Config()
      setGbInfo(gb)
      syncGbDraftFromInfo(gb)
      return gb
    } catch (e) {
      const msg = e instanceof Error ? e.message : '加载国标信令配置失败'
      setGbError(msg)
      return undefined
    } finally {
      setGbLoading(false)
    }
  }, [syncGbDraftFromInfo])

  const reload = useCallback(async () => {
    setLoading(true)
    setLoadError('')
    setGbError('')
    const [devRes, gbRes] = await Promise.allSettled([listDevices(), getGb28181Config()])
    if (devRes.status === 'fulfilled') {
      setDevices(devRes.value)
    } else {
      const msg = devRes.reason instanceof Error ? devRes.reason.message : '加载设备列表失败'
      setLoadError(msg)
    }
    if (gbRes.status === 'fulfilled') {
      setGbInfo(gbRes.value)
      syncGbDraftFromInfo(gbRes.value)
    } else {
      const msg = gbRes.reason instanceof Error ? gbRes.reason.message : '加载国标信令配置失败'
      setGbError(msg)
    }
    setLoading(false)
  }, [syncGbDraftFromInfo])

  useEffect(() => {
    void reload()
  }, [reload])

  // Load dynamic engines & plugins smoothly with fallback
  useEffect(() => {
    let active = true
    Promise.allSettled([getEngines(), listPlugins()]).then(([engRes, plugRes]) => {
      if (!active) return
      if (engRes.status === 'fulfilled' && engRes.value.engines?.length) {
        const cvList = engRes.value.engines
          .filter(
            (e: EngineDescriptor) =>
              e.category === 'cv_general' || e.category === 'cv_domestic' || e.id === 'mock',
          )
          .map((e) => ({ id: e.id, name: e.name, disabled: e.disabled }))
        if (cvList.length > 0) setCvEngines(cvList)
      }
      if (plugRes.status === 'fulfilled' && plugRes.value.length) {
        const mapped = plugRes.value.map((p: PluginInfo) => ({
          name: p.name,
          title: resolvePluginMeta(p.name, p).title,
        }))
        if (mapped.length > 0) setPluginList(mapped)
      }
    })
    return () => {
      active = false
    }
  }, [])

  // Auto debounced reload on device.* SSE events
  const lastDeviceEventIdRef = useRef<string | null>(null)
  const deviceEventInitRef = useRef(false)
  useEffect(() => {
    const latest = data.events.find((ev) => ev.event.startsWith('device.'))
    if (!deviceEventInitRef.current) {
      deviceEventInitRef.current = true
      lastDeviceEventIdRef.current = latest?.id ?? null
      return
    }
    if (!latest || latest.id === lastDeviceEventIdRef.current) return
    lastDeviceEventIdRef.current = latest.id
    const timer = window.setTimeout(() => {
      void reload()
    }, 600)
    return () => window.clearTimeout(timer)
  }, [data.events, reload])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return devices.filter((d) => {
      if (filterProto !== 'all' && d.protocol !== filterProto) return false
      if (filterStatus !== 'all') {
        const normStatus =
          d.status === 'online' ? 'online' : d.status === 'offline' ? 'offline' : 'pending'
        if (normStatus !== filterStatus) return false
      }
      if (!q) return true
      const hay = [
        d.name,
        d.id,
        d.endpoint,
        d.ip,
        d.host,
        d.gb_device_id,
        d.region,
        d.manufacturer,
        d.model,
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase()
      return hay.includes(q)
    })
  }, [devices, filterProto, filterStatus, query])

  const pagedDevices = usePagination(filtered, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
    resetDeps: [filterProto, filterStatus, query],
  })

  const onvifCount = useMemo(
    () => devices.filter((d) => d.protocol === 'onvif').length,
    [devices],
  )
  const gbCount = useMemo(
    () => devices.filter((d) => d.protocol === 'gb28181').length,
    [devices],
  )
  const onlineCount = useMemo(
    () => devices.filter((d) => d.status === 'online').length,
    [devices],
  )
  const offlineCount = useMemo(
    () => devices.filter((d) => d.status === 'offline').length,
    [devices],
  )
  const pendingCount = useMemo(
    () => devices.filter((d) => d.status !== 'online' && d.status !== 'offline').length,
    [devices],
  )
  const gbRuntime = gbInfo?.runtime

  const existingEndpoints = useMemo(() => {
    const set = new Set<string>()
    for (const dev of devices) {
      if (dev.endpoint) set.add(normalizeEndpoint(dev.endpoint))
    }
    return set
  }, [devices])

  function openDeviceModal(
    protocol: 'onvif' | 'gb28181',
    device?: Device,
    prefill?: Partial<Device>,
  ) {
    setProbeResult(undefined)
    setDraftEndpoint(device?.endpoint ?? prefill?.endpoint ?? '')
    setDraftUser(device?.username ?? prefill?.username ?? 'admin')
    setDraftPass('')
    setDraftGbId(device?.gb_device_id ?? prefill?.gb_device_id ?? '')
    setEditModal({ protocol, device, prefill })
  }

  function openGbConfigModal() {
    setGbModalOpen(true)
    if (gbInfo) {
      syncGbDraftFromInfo(gbInfo)
    } else {
      void fetchGbConfig()
    }
  }

  async function onDiscover() {
    setDiscoverOpen(true)
    setDiscovering(true)
    try {
      const res = await discoverOnvif(2.5)
      setDiscovered(res.devices ?? [])
      if (!res.devices?.length) {
        notice('未在当前局域网发现 ONVIF 设备，可手动输入地址探测', 'info')
      }
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setDiscovering(false)
    }
  }

  async function onProbeDraft() {
    if (!draftEndpoint.trim()) {
      notice('请先填写 ONVIF 服务地址', 'error')
      return
    }
    setProbing(true)
    try {
      const res = await probeOnvif({
        device_id: editModal?.device?.id,
        endpoint: draftEndpoint.trim(),
        username: draftUser.trim(),
        password: draftPass,
      })
      setProbeResult({
        manufacturer: res.manufacturer,
        model: res.model,
        firmware: res.firmware,
        media_url: res.media_url,
        ptz_url: res.ptz_url,
        channels: res.channels ?? [],
      })
      notice(`探测成功，发现 ${res.channels?.length ?? 0} 个媒体通道`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setProbing(false)
    }
  }

  const getBoundStreamsForDevice = useCallback(
    (deviceId: string) => data.streams.filter((s) => s.device_id === deviceId),
    [data.streams],
  )

  const getBoundChannelMap = useCallback(
    (deviceId: string) => {
      const map = new Map<string, { total: number; running: number }>()
      for (const s of data.streams) {
        if (s.device_id !== deviceId || !s.channel_id) continue
        const cur = map.get(s.channel_id) ?? { total: 0, running: 0 }
        cur.total += 1
        if (s.running) cur.running += 1
        map.set(s.channel_id, cur)
      }
      return map
    },
    [data.streams],
  )

  function openBind(device: Device, explicitChannels?: string[]) {
    const allIds = (device.channels ?? []).map((c) => c.id || c.token || '').filter(Boolean)
    const boundMap = getBoundChannelMap(device.id)
    const defaultSelected = explicitChannels
      ? explicitChannels
      : allIds.filter((cid) => !boundMap.has(cid))

    const defaultVlm =
      data.models.find((m) => !m.disabled && m.id === 'ollama-qwen3-vl' && modelSupportsVision(m))?.id ??
      data.models.find((m) => !m.disabled && isExplicitVisionModel(m))?.id ??
      data.models.find((m) => !m.disabled && modelSupportsVision(m))?.id ??
      ''

    setBindMode('hybrid')
    setBindEngine(cvEngines.find((e) => !e.disabled)?.id ?? 'onnx')
    setBindPlugin(pluginList[0]?.name ?? 'object_detect')
    setBindVlmModel(defaultVlm)
    setBindFps(2)
    setBindThreshold(0.35)
    setBindCooldown(15)
    setBindPipeline('')
    setBindAutoStart(true)
    setBindChannelQuery('')
    setBindModal({
      device,
      selectedChannels: defaultSelected,
    })
  }

  async function handleDeleteDevice(dev: Device) {
    if (deletingId === dev.id) return
    const boundStreams = getBoundStreamsForDevice(dev.id)
    const runningBound = boundStreams.filter((s) => s.running)
    const impacts: string[] = []
    if (boundStreams.length > 0) {
      impacts.push(
        `该设备当前关联 ${boundStreams.length} 路分析流${runningBound.length > 0 ? `（其中 ${runningBound.length} 路正在运行）` : '（均已停止）'}`,
      )
      if (runningBound.length > 0) {
        impacts.push(
          `确认删除后将先自动停止这 ${runningBound.length} 路运行中的分析流，实时监控与告警将中断`,
        )
      }
      impacts.push('删除设备后，原关联流将无法继续从该设备拉流或执行云台 PTZ 控制')
    } else {
      impacts.push('该设备当前未关联分析流，删除后可随时重新接入')
    }

    const ok = await confirm({
      title: `确认删除设备「${dev.name}」`,
      message: `确定要永久移除${dev.protocol === 'onvif' ? ' ONVIF ' : ' GB/T 28181 '}设备「${dev.name}」吗？此操作无法撤销。`,
      impacts,
      tone: 'danger',
      confirmText: runningBound.length > 0 ? '停止关联流并删除' : '确认删除',
    })
    if (!ok) return

    setDeletingId(dev.id)
    try {
      if (runningBound.length > 0) {
        await batchStreamAction(
          'stop',
          runningBound.map((s) => s.id),
        )
      }
      await deleteDevice(dev.id)
      await reload()
      refresh()
      notice(`已删除设备「${dev.name}」`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setDeletingId(null)
    }
  }

  function jumpToLiveMonitor() {
    if (onStreamsChanged) {
      onStreamsChanged()
    } else {
      navigate('#streams')
    }
  }

  const bindBoundMap = useMemo(
    () => (bindModal ? getBoundChannelMap(bindModal.device.id) : new Map()),
    [bindModal, getBoundChannelMap],
  )

  const filteredBindChannels = useMemo(() => {
    if (!bindModal?.device.channels) return []
    const q = bindChannelQuery.trim().toLowerCase()
    if (!q) return bindModal.device.channels
    return bindModal.device.channels.filter((ch) => {
      const cid = ch.id || ch.token || ''
      return `${ch.name || ''} ${cid} ${ch.rtsp_url || ''}`.toLowerCase().includes(q)
    })
  }, [bindModal, bindChannelQuery])

  const gbSipIdValid = /^\d{20}$/.test(gbDraftSipId.trim())
  const gbDomainValid = /^\d{10}$/.test(gbDraftSipDomain.trim())
  const gbRtpValid = gbDraftRtpStart < gbDraftRtpEnd
  const draftGbIdValid = /^\d{20}$/.test(draftGbId.trim())

  return (
    <div className="stack">
      <section className="surface surface-tight">
        <div className="surface-head">
          <div className="row" style={{ gap: 10, minWidth: 0 }}>
            <span className={`glyph ${gbRuntime?.running ? 'glyph-ok' : ''}`}>
              <Radio />
            </span>
            <div style={{ minWidth: 0 }}>
              <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
                <h2>GB/T 28181 国标信令服务</h2>
                <StatusDot
                  tone={gbRuntime?.running ? 'success' : gbError ? 'danger' : 'neutral'}
                  pulse={Boolean(gbRuntime?.running)}
                  label={gbRuntime?.running ? '运行中' : gbError ? '加载失败' : '未启用'}
                />
              </div>
              <small className="mono" style={{ display: 'block', marginTop: 2 }}>
                {gbInfo?.config
                  ? `SIP ID ${gbInfo.config.sip_id} · 域 ${gbInfo.config.sip_domain} · UDP/TCP ${gbInfo.config.listen_host}:${gbRuntime?.listen_port ?? gbInfo.config.listen_port}${gbRuntime?.running ? ` · 在线 ${gbRuntime.online_devices} 台 · 推流 ${gbRuntime.active_sessions} 路` : ''}`
                  : gbError
                    ? `信令状态获取失败：${gbError}`
                    : '加载信令服务状态…'}
              </small>
            </div>
          </div>
          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            {gbError && (
              <button
                type="button"
                className="btn-sm"
                disabled={gbLoading}
                onClick={() => void fetchGbConfig()}
              >
                <RefreshCcw className={gbLoading ? 'animate-spin' : ''} />
                重试
              </button>
            )}
            {gbInfo?.config && (
              <CopyButton
                text={formatGbAccessParams(gbInfo)}
                label="复制接入参数"
                copiedLabel="已复制参数"
                className="btn-sm"
                title="一键复制国标 SIP ID、域、地址端口与 RTP 端口段"
              />
            )}
            <button type="button" className="btn-sm" onClick={openGbConfigModal}>
              <Settings />
              信令配置
            </button>
          </div>
        </div>
      </section>

      {loadError && (
        <div className="inline-alert" role="alert">
          <AlertCircle />
          <span className="grow">加载设备列表失败：{loadError}</span>
          <button type="button" className="btn-sm" onClick={() => void reload()}>
            <RefreshCcw />
            重试
          </button>
        </div>
      )}

      <div className="row-between" style={{ flexWrap: 'wrap', gap: 10 }}>
        <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
          <div className="tabs" role="tablist" aria-label="按协议筛选设备">
            {(
              [
                ['all', `全部 (${devices.length})`],
                ['onvif', `ONVIF (${onvifCount})`],
                ['gb28181', `GB/T 28181 (${gbCount})`],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={filterProto === k}
                onClick={() => setFilterProto(k)}
              >
                {label}
              </button>
            ))}
          </div>

          <select
            aria-label="按在线状态筛选"
            value={filterStatus}
            onChange={(e) => setFilterStatus(e.target.value as typeof filterStatus)}
            style={{ minHeight: 34, width: 'auto' }}
          >
            <option value="all">全部状态</option>
            <option value="online">在线 ({onlineCount})</option>
            <option value="offline">离线 ({offlineCount})</option>
            <option value="pending">待同步 ({pendingCount})</option>
          </select>

          <SearchInput
            value={query}
            onChange={setQuery}
            placeholder="搜索名称 / IP / GB ID / 区域…"
            style={{ minWidth: 210 }}
          />
        </div>

        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
          <button type="button" className="btn-sm" onClick={() => void reload()} disabled={loading}>
            <RefreshCcw className={loading ? 'animate-spin' : ''} />
            刷新
          </button>
          <button type="button" className="btn-sm" onClick={() => void onDiscover()}>
            <Radar />
            发现 ONVIF
          </button>
          <div className="dropdown-wrap" ref={addMenuRef}>
            <button
              type="button"
              className="btn-sm primary"
              aria-haspopup="menu"
              aria-expanded={addMenuOpen}
              onClick={() => setAddMenuOpen((v) => !v)}
            >
              <Plus />
              接入设备
              <ChevronDown style={{ width: 13, height: 13 }} />
            </button>
            {addMenuOpen && (
              <div role="menu" className="dropdown-menu align-right" style={{ minWidth: 196 }}>
                <button
                  type="button"
                  role="menuitem"
                  className="dropdown-item"
                  onClick={() => {
                    setAddMenuOpen(false)
                    openDeviceModal('onvif')
                  }}
                >
                  <Cctv />
                  <span>接入 ONVIF 设备</span>
                </button>
                <button
                  type="button"
                  role="menuitem"
                  className="dropdown-item"
                  onClick={() => {
                    setAddMenuOpen(false)
                    openDeviceModal('gb28181')
                  }}
                >
                  <Radio />
                  <span>接入 GB/T 28181 设备</span>
                </button>
                <div className="dropdown-divider" />
                <button
                  type="button"
                  role="menuitem"
                  className="dropdown-item"
                  onClick={() => {
                    setAddMenuOpen(false)
                    void onDiscover()
                  }}
                >
                  <Radar />
                  <span>扫描局域网 ONVIF</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </div>

      {loading && !devices.length && !loadError ? (
        <div className="stack-sm">
          {[1, 2, 3].map((idx) => (
            <section className="surface surface-tight" key={idx} style={{ padding: 16 }}>
              <div className="row-between" style={{ gap: 12 }}>
                <div className="row" style={{ gap: 10, flex: 1 }}>
                  <div className="skeleton-box" style={{ width: 32, height: 32 }} />
                  <div style={{ flex: 1, display: 'grid', gap: 6 }}>
                    <div className="skeleton-box" style={{ width: '36%', height: 15 }} />
                    <div className="skeleton-box" style={{ width: '58%', height: 12 }} />
                  </div>
                </div>
                <div className="skeleton-box" style={{ width: 180, height: 28 }} />
              </div>
            </section>
          ))}
        </div>
      ) : loadError && !devices.length ? (
        <section className="surface">
          <Empty
            title="设备列表加载失败"
            description={loadError}
            action={
              <button type="button" className="btn-sm primary" onClick={() => void reload()}>
                <RefreshCcw />
                重新加载
              </button>
            }
          />
        </section>
      ) : !devices.length ? (
        <section className="surface">
          <Empty
            title="暂无已接入设备"
            description="支持局域网扫描 ONVIF 摄像机，或启用 GB/T 28181 信令接入国标 NVR / 平台"
            action={
              <div className="row" style={{ gap: 8, flexWrap: 'wrap', justifyContent: 'center' }}>
                <button type="button" className="btn-sm" onClick={() => void onDiscover()}>
                  <Radar />
                  扫描局域网 ONVIF
                </button>
                <button
                  type="button"
                  className="btn-sm primary"
                  onClick={() => openDeviceModal('onvif')}
                >
                  <Plus />
                  手动接入 ONVIF
                </button>
                <button type="button" className="btn-sm" onClick={openGbConfigModal}>
                  <Settings />
                  开启 GB28181 信令
                </button>
              </div>
            }
          />
        </section>
      ) : !filtered.length ? (
        <section className="surface">
          <Empty
            title="没有匹配的设备"
            description="请调整搜索关键词或协议/状态筛选条件"
            action={
              <button
                type="button"
                className="btn-sm"
                onClick={() => {
                  setFilterProto('all')
                  setFilterStatus('all')
                  setQuery('')
                }}
              >
                重置筛选
              </button>
            }
          />
        </section>
      ) : (
        <div className="stack-sm">
          {pagedDevices.pageItems.map((dev) => {
            const isOnline = dev.status === 'online'
            const channels = dev.channels ?? []
            const hasChannels = channels.length > 0
            const isOpen = Boolean(expanded[dev.id])
            const boundStreams = getBoundStreamsForDevice(dev.id)
            const boundChMap = getBoundChannelMap(dev.id)
            const toggleExpand = () =>
              setExpanded((prev) => ({ ...prev, [dev.id]: !prev[dev.id] }))

            return (
              <section className="surface surface-tight" key={dev.id}>
                <div className="surface-head">
                  <div
                    className="row grow"
                    role="button"
                    tabIndex={0}
                    aria-expanded={isOpen}
                    title={isOpen ? '点击收起通道列表' : '点击展开通道列表'}
                    style={{ gap: 10, minWidth: 0, cursor: 'pointer', userSelect: 'none' }}
                    onClick={toggleExpand}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault()
                        toggleExpand()
                      }
                    }}
                  >
                    <span className="icon-btn btn-sm" aria-hidden="true">
                      {isOpen ? <ChevronDown /> : <ChevronRight />}
                    </span>
                    <span className={`glyph ${isOnline ? 'glyph-ok' : ''}`}>
                      <Cctv />
                    </span>
                    <div style={{ minWidth: 0 }}>
                      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                        <strong>{dev.name}</strong>
                        <Badge tone={dev.protocol === 'onvif' ? 'indigo' : 'info'}>
                          {dev.protocol === 'onvif' ? 'ONVIF' : 'GB/T 28181'}
                        </Badge>
                        <Badge
                          tone={
                            isOnline ? 'success' : dev.status === 'offline' ? 'danger' : 'warning'
                          }
                        >
                          <i className={`dot ${isOnline ? '' : 'bad'}`} />
                          {isOnline ? '在线' : dev.status === 'offline' ? '离线' : '待同步'}
                        </Badge>
                        <Badge tone="neutral">{channels.length} 通道</Badge>
                        {boundStreams.length > 0 && (
                          <Badge tone="success">已绑定 {boundStreams.length} 路分析</Badge>
                        )}
                        {dev.region && <Badge tone="neutral">{dev.region}</Badge>}
                      </div>
                      <small className="mono" style={{ display: 'block', marginTop: 2 }}>
                        {dev.protocol === 'onvif'
                          ? dev.endpoint
                          : `${dev.gb_device_id}${dev.ip ? ` @ ${dev.ip}:${dev.port}` : ''}`}
                        {dev.manufacturer || dev.model
                          ? ` · ${[dev.manufacturer, dev.model].filter(Boolean).join(' ')}`
                          : ''}
                        {dev.last_seen ? ` · ${relativeTime(dev.last_seen)}` : ''}
                      </small>
                    </div>
                  </div>

                  <div
                    className="row"
                    style={{ gap: 6, flexWrap: 'wrap' }}
                    onClick={(e) => e.stopPropagation()}
                  >
                    <Action
                      size="sm"
                      variant={hasChannels ? 'default' : 'primary'}
                      run={async () => {
                        await syncDevice(dev.id)
                        await reload()
                        setExpanded((prev) => ({ ...prev, [dev.id]: true }))
                        notice(
                          dev.protocol === 'onvif'
                            ? `已同步「${dev.name}」媒体通道`
                            : `已向「${dev.name}」发送国标目录查询`,
                          'success',
                        )
                      }}
                    >
                      <RefreshCcw />
                      {dev.protocol === 'onvif' ? '探测通道' : '同步目录'}
                    </Action>
                    <button
                      type="button"
                      className="btn-sm"
                      disabled={!hasChannels}
                      title={
                        hasChannels
                          ? '将设备通道绑定为实时 AI 分析流'
                          : dev.protocol === 'onvif'
                            ? '请先探测通道后再绑定分析'
                            : '请先同步目录后再绑定分析'
                      }
                      onClick={() => openBind(dev)}
                    >
                      <Link2 />
                      绑定分析
                    </button>
                    <button
                      type="button"
                      className="btn-sm ghost"
                      title="编辑设备"
                      onClick={() => openDeviceModal(dev.protocol, dev)}
                    >
                      <Pencil />
                      编辑
                    </button>
                    <button
                      type="button"
                      className="icon-btn btn-sm danger-ghost"
                      title="删除设备"
                      aria-label={`删除设备 ${dev.name}`}
                      disabled={deletingId === dev.id}
                      onClick={() => void handleDeleteDevice(dev)}
                    >
                      {deletingId === dev.id ? (
                        <LoaderCircle className="animate-spin" />
                      ) : (
                        <Trash2 />
                      )}
                    </button>
                  </div>
                </div>

                {isOpen && (
                  <div style={{ borderTop: '1px solid var(--sep)' }}>
                    {!channels.length ? (
                      <div className="list-row">
                        <small className="grow">
                          {dev.protocol === 'onvif'
                            ? '暂无媒体通道，请先探测通道'
                            : '暂无目录，请启动国标信令并同步目录'}
                        </small>
                      </div>
                    ) : (
                      channels.map((ch) => {
                        const cid = ch.id || ch.token || ''
                        const resolution =
                          ch.width && ch.height ? `${ch.width}×${ch.height}` : undefined
                        const chBound = boundChMap.get(cid)
                        return (
                          <div className="list-row" key={cid}>
                            <span className="glyph">
                              <Video />
                            </span>
                            <div className="grow" style={{ minWidth: 0 }}>
                              <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                                <strong>{ch.name || cid}</strong>
                                <span className="mono-pill">{cid}</span>
                                {ch.codec && <Badge tone="neutral">{ch.codec}</Badge>}
                                {resolution && <Badge tone="neutral">{resolution}</Badge>}
                                {ch.ptz_supported && <Badge tone="indigo">PTZ</Badge>}
                                {chBound && (
                                  <Badge tone={chBound.running > 0 ? 'success' : 'neutral'}>
                                    <i
                                      className={`dot ${chBound.running > 0 ? 'pulse' : 'muted'}`}
                                    />
                                    {chBound.running > 0
                                      ? `运行中 (${chBound.running}/${chBound.total})`
                                      : `已绑定 · 已停止 (${chBound.total})`}
                                  </Badge>
                                )}
                              </div>
                              {ch.rtsp_url && (
                                <small
                                  className="mono"
                                  style={{
                                    display: 'block',
                                    marginTop: 2,
                                    overflow: 'hidden',
                                    textOverflow: 'ellipsis',
                                    whiteSpace: 'nowrap',
                                  }}
                                  title={ch.rtsp_url}
                                >
                                  {ch.rtsp_url}
                                </small>
                              )}
                            </div>
                            <div className="row" style={{ gap: 6, flexShrink: 0 }}>
                              {chBound && (
                                <button
                                  type="button"
                                  className="btn-sm ghost"
                                  title="前往实时监控画面查看该通道"
                                  onClick={jumpToLiveMonitor}
                                >
                                  <ExternalLink style={{ width: 12, height: 12 }} />
                                  查看监控
                                </button>
                              )}
                              <button
                                type="button"
                                className="btn-sm"
                                onClick={() => openBind(dev, [cid])}
                              >
                                <Play style={{ width: 12, height: 12 }} />
                                {chBound ? '追加分析' : '一键分析'}
                              </button>
                            </div>
                          </div>
                        )
                      })
                    )}
                  </div>
                )}
              </section>
            )
          })}
        </div>
      )}

      <Pagination
        page={pagedDevices.page}
        pageSize={pagedDevices.pageSize}
        total={pagedDevices.total}
        onPageChange={pagedDevices.setPage}
        onPageSizeChange={pagedDevices.setPageSize}
        pageSizeOptions={pagedDevices.pageSizeOptions}
        unit="台"
        label="接入设备"
      />

      {discoverOpen && (
        <Modal
          title="局域网 ONVIF 设备发现"
          dismissOnBackdrop
          close={() => setDiscoverOpen(false)}
        >
          <div className="stack-sm">
            <div className="row-between">
              <small>共发现 {discovered.length} 台设备</small>
              <button
                type="button"
                className="btn-sm"
                disabled={discovering}
                onClick={() => void onDiscover()}
              >
                <RefreshCcw className={discovering ? 'animate-spin' : ''} />
                重新扫描
              </button>
            </div>
            {!discovered.length ? (
              <Empty title={discovering ? '正在扫描局域网…' : '未发现设备'} />
            ) : (
              <div>
                {discovered.map((d) => {
                  const alreadyAdded = existingEndpoints.has(normalizeEndpoint(d.endpoint))
                  return (
                    <div className="list-row" key={d.endpoint}>
                      <div className="grow" style={{ minWidth: 0 }}>
                        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                          <strong>{d.name}</strong>
                          {d.hardware && <Badge tone="neutral">{d.hardware}</Badge>}
                          {alreadyAdded && <Badge tone="success">已接入</Badge>}
                        </div>
                        <small className="mono">{d.endpoint}</small>
                      </div>
                      <button
                        type="button"
                        className={`btn-sm ${alreadyAdded ? '' : 'primary'}`}
                        disabled={alreadyAdded}
                        title={alreadyAdded ? '该设备地址已接入，避免重复添加' : '填入参数并接入'}
                        onClick={() => {
                          setDiscoverOpen(false)
                          openDeviceModal('onvif', undefined, {
                            name: d.name,
                            endpoint: d.endpoint,
                            region: d.location || '默认园区',
                          })
                        }}
                      >
                        {alreadyAdded ? '已接入' : '接入'}
                      </button>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        </Modal>
      )}

      {editModal && (
        <Modal
          title={
            editModal.device
              ? `编辑 ${editModal.protocol === 'onvif' ? 'ONVIF' : 'GB/T 28181'} 设备`
              : `接入 ${editModal.protocol === 'onvif' ? 'ONVIF 设备' : 'GB/T 28181 设备'}`
          }
          close={() => setEditModal(undefined)}
        >
          <Form
            label="保存设备"
            cancel={() => setEditModal(undefined)}
            submit={async (f) => {
              if (editModal.protocol === 'onvif') {
                if (!draftEndpoint.trim()) {
                  throw Error('请填写 ONVIF 服务地址')
                }
                const saved = await saveDevice({
                  id: editModal.device?.id,
                  protocol: 'onvif',
                  name: str(f, 'name'),
                  endpoint: draftEndpoint.trim(),
                  username: draftUser.trim(),
                  ...(draftPass ? { password: draftPass } : {}),
                  transport: str(f, 'transport') || 'rtsp',
                  region: str(f, 'region') || '默认园区',
                  ...(probeResult
                    ? {
                        manufacturer: probeResult.manufacturer,
                        model: probeResult.model,
                        firmware: probeResult.firmware,
                        media_url: probeResult.media_url,
                        ptz_url: probeResult.ptz_url,
                        channels: probeResult.channels,
                        status: 'online',
                      }
                    : {}),
                })
                setExpanded((prev) => ({ ...prev, [saved.id]: true }))
              } else {
                const gbId = draftGbId.trim()
                if (!/^\d{20}$/.test(gbId)) {
                  throw Error(`国标设备编号必须为 20 位纯数字（当前 ${gbId.length} 位）`)
                }
                const pwd = str(f, 'password')
                await saveDevice({
                  id: editModal.device?.id,
                  protocol: 'gb28181',
                  name: str(f, 'name'),
                  gb_device_id: gbId,
                  transport: str(f, 'transport') || 'udp',
                  media_url: str(f, 'media_url'),
                  region: str(f, 'region') || '默认园区',
                  ...(pwd ? { password: pwd } : {}),
                })
              }
              await reload()
              setEditModal(undefined)
              notice('设备已保存', 'success')
            }}
          >
            {editModal.protocol === 'gb28181' && !gbRuntime?.running && (
              <div
                className="inline-alert"
                style={{
                  background: 'var(--warn-soft)',
                  borderColor: 'rgba(245, 158, 11, 0.35)',
                  color: 'var(--warn)',
                }}
              >
                <AlertTriangle />
                <span className="grow">
                  内置 GB/T 28181 信令服务当前未运行，设备将无法主动注册上线。
                </span>
                <button
                  type="button"
                  className="btn-sm"
                  onClick={() => {
                    setEditModal(undefined)
                    openGbConfigModal()
                  }}
                >
                  前往开启信令
                </button>
              </div>
            )}

            <div className="pair">
              <label>
                <span>设备名称</span>
                <input
                  name="name"
                  required
                  defaultValue={editModal.device?.name ?? editModal.prefill?.name ?? ''}
                  placeholder={
                    editModal.protocol === 'onvif' ? '东门球机 ONVIF' : '园区 NVR 国标设备'
                  }
                />
              </label>
              <label>
                <span>所属区域</span>
                <input
                  name="region"
                  defaultValue={editModal.device?.region ?? editModal.prefill?.region ?? '默认园区'}
                />
              </label>
            </div>

            {editModal.protocol === 'onvif' ? (
              <>
                <label>
                  <div className="row-between">
                    <span>ONVIF 服务地址 (Device Service XAddr)</span>
                    <button
                      type="button"
                      className="btn-sm ghost"
                      disabled={probing || !draftEndpoint.trim()}
                      onClick={() => void onProbeDraft()}
                    >
                      <RefreshCcw className={probing ? 'animate-spin' : ''} />
                      立即探测通道
                    </button>
                  </div>
                  <input
                    name="endpoint"
                    required
                    value={draftEndpoint}
                    onChange={(e) => setDraftEndpoint(e.target.value)}
                    placeholder="例如 http://192.168.1.100:80/onvif/device_service"
                  />
                </label>
                <div className="pair">
                  <label>
                    <span>用户名</span>
                    <input
                      name="username"
                      value={draftUser}
                      onChange={(e) => setDraftUser(e.target.value)}
                      placeholder="admin"
                    />
                  </label>
                  <label>
                    <span>密码 {editModal.device?.has_password ? '（留空保持不变）' : ''}</span>
                    <input
                      name="password"
                      type="password"
                      value={draftPass}
                      onChange={(e) => setDraftPass(e.target.value)}
                      placeholder="WS-Security / Digest 密码"
                    />
                  </label>
                </div>
                <label>
                  <span>拉流模式</span>
                  <select name="transport" defaultValue={editModal.device?.transport ?? 'rtsp'}>
                    <option value="rtsp">RTSP 实时流（失败自动回退抓图）</option>
                    <option value="snapshot">ONVIF Snapshot 定时抓图（低带宽）</option>
                  </select>
                </label>
                {probeResult && (
                  <div className="surface surface-tight" style={{ padding: 10 }}>
                    <div className="row-between">
                      <strong>
                        探测结果：{probeResult.manufacturer || 'ONVIF'} {probeResult.model || ''}
                      </strong>
                      <Badge tone="success">{probeResult.channels.length} 个通道</Badge>
                    </div>
                  </div>
                )}
              </>
            ) : (
              <>
                <div className="pair">
                  <label>
                    <span className="row-between">
                      <span>国标设备编号 (20位数字)</span>
                      <small
                        className="mono"
                        style={{
                          color: draftGbIdValid
                            ? 'var(--ok)'
                            : draftGbId.length > 0
                              ? 'var(--warn)'
                              : 'var(--muted)',
                        }}
                      >
                        {draftGbIdValid ? (
                          <span className="row" style={{ gap: 3 }}>
                            <CheckCircle2 style={{ width: 12, height: 12 }} />
                            20/20
                          </span>
                        ) : (
                          `${draftGbId.trim().length}/20 位`
                        )}
                      </small>
                    </span>
                    <input
                      name="gb_device_id"
                      required
                      maxLength={20}
                      className="mono"
                      value={draftGbId}
                      onChange={(e) => setDraftGbId(e.target.value.replace(/\s+/g, ''))}
                      placeholder="34020000001320000001"
                    />
                    {draftGbId.length > 0 && !draftGbIdValid && (
                      <small style={{ color: 'var(--warn)' }}>
                        请输入 20 位纯数字国标编码（不含字母或符号）
                      </small>
                    )}
                  </label>
                  <label>
                    <span>传输协议</span>
                    <select name="transport" defaultValue={editModal.device?.transport ?? 'udp'}>
                      <option value="udp">UDP (内置 SIP+RTP/PS)</option>
                      <option value="tcp">TCP Passive (内置 SIP+RTP/PS)</option>
                    </select>
                  </label>
                </div>
                <label>
                  <span>外部媒体转发流地址（可选，适配 ZLMediaKit / SRS / WVP）</span>
                  <input
                    name="media_url"
                    defaultValue={editModal.device?.media_url ?? ''}
                    placeholder="留空则使用内置 GB28181 SIP+RTP/PS 拉流；也可填 rtsp://..."
                  />
                </label>
                <label>
                  <span>接入密码（可选，留空使用全局信令密码）</span>
                  <input
                    name="password"
                    type="password"
                    placeholder={editModal.device?.has_password ? '已配置，留空保持不变' : '可选'}
                  />
                </label>
              </>
            )}
          </Form>
        </Modal>
      )}

      {gbModalOpen && (
        <Modal
          title="GB/T 28181 国标信令服务配置"
          close={() => setGbModalOpen(false)}
        >
          {gbLoading && !gbInfo ? (
            <div className="row" style={{ justifyContent: 'center', padding: '28px 0', gap: 8 }}>
              <LoaderCircle className="animate-spin" />
              <span>正在加载信令服务配置…</span>
            </div>
          ) : !gbInfo ? (
            <div className="stack-sm">
              <div className="inline-alert" role="alert">
                <AlertCircle />
                <span className="grow">{gbError || '未能获取到国标信令服务配置'}</span>
              </div>
              <div className="form-actions">
                <button type="button" onClick={() => setGbModalOpen(false)}>
                  关闭
                </button>
                <button
                  type="button"
                  className="primary"
                  disabled={gbLoading}
                  onClick={() => void fetchGbConfig()}
                >
                  <RefreshCcw className={gbLoading ? 'animate-spin' : ''} />
                  重新加载
                </button>
              </div>
            </div>
          ) : (
            <Form
              label="保存并生效"
              cancel={() => setGbModalOpen(false)}
              submit={async () => {
                const sipId = gbDraftSipId.trim()
                const sipDomain = gbDraftSipDomain.trim()
                if (!/^\d{20}$/.test(sipId)) {
                  throw Error(`SIP 服务器国标 ID 必须为 20 位纯数字（当前 ${sipId.length} 位）`)
                }
                if (!/^\d{10}$/.test(sipDomain)) {
                  throw Error(`SIP 服务器域必须为 10 位纯数字（当前 ${sipDomain.length} 位）`)
                }
                if (gbDraftRtpStart >= gbDraftRtpEnd) {
                  throw Error('RTP 起始端口必须小于结束端口')
                }
                await updateGb28181Config({
                  enabled: gbDraftEnabled,
                  sip_id: sipId,
                  sip_domain: sipDomain,
                  listen_host: gbDraftHost.trim() || '0.0.0.0',
                  listen_port: gbDraftPort,
                  public_ip: gbDraftPublicIp.trim(),
                  rtp_port_start: gbDraftRtpStart,
                  rtp_port_end: gbDraftRtpEnd,
                  media_server_rtsp_template: gbDraftRtspTpl.trim(),
                  ...(gbDraftPassword ? { password: gbDraftPassword } : {}),
                })
                await reload()
                setGbModalOpen(false)
                notice('GB/T 28181 信令配置已应用', 'success')
              }}
            >
              <label className="row" style={{ gap: 8 }}>
                <input
                  type="checkbox"
                  checked={gbDraftEnabled}
                  onChange={(e) => setGbDraftEnabled(e.target.checked)}
                />
                <span>启用内置 GB/T 28181 SIP 信令服务器</span>
              </label>
              <div className="pair">
                <label>
                  <span className="row-between">
                    <span>SIP 服务器国标 ID (20位)</span>
                    <small
                      className="mono"
                      style={{ color: gbSipIdValid ? 'var(--ok)' : 'var(--warn)' }}
                    >
                      {gbDraftSipId.trim().length}/20
                    </small>
                  </span>
                  <input
                    required
                    maxLength={20}
                    className="mono"
                    value={gbDraftSipId}
                    onChange={(e) => setGbDraftSipId(e.target.value.replace(/\s+/g, ''))}
                    placeholder="34020000002000000001"
                  />
                  {!gbSipIdValid && (
                    <small style={{ color: 'var(--warn)' }}>需为 20 位纯数字</small>
                  )}
                </label>
                <label>
                  <span className="row-between">
                    <span>SIP 服务器域 (10位)</span>
                    <small
                      className="mono"
                      style={{ color: gbDomainValid ? 'var(--ok)' : 'var(--warn)' }}
                    >
                      {gbDraftSipDomain.trim().length}/10
                    </small>
                  </span>
                  <input
                    required
                    maxLength={10}
                    className="mono"
                    value={gbDraftSipDomain}
                    onChange={(e) => setGbDraftSipDomain(e.target.value.replace(/\s+/g, ''))}
                    placeholder="3402000000"
                  />
                  {!gbDomainValid && (
                    <small style={{ color: 'var(--warn)' }}>需为 10 位纯数字</small>
                  )}
                </label>
                <label>
                  <span>监听地址</span>
                  <input
                    required
                    value={gbDraftHost}
                    onChange={(e) => setGbDraftHost(e.target.value)}
                  />
                </label>
                <label>
                  <span>SIP 监听端口（UDP + TCP）</span>
                  <NumberInput
                    value={gbDraftPort}
                    onChange={setGbDraftPort}
                    min={1}
                    max={65535}
                    integer
                    fallback={5060}
                  />
                </label>
                <label>
                  <span>对外通告 IP（留空自动探测）</span>
                  <input
                    value={gbDraftPublicIp}
                    onChange={(e) => setGbDraftPublicIp(e.target.value)}
                    placeholder="例如 192.168.1.20"
                  />
                </label>
                <label>
                  <span>
                    SIP 鉴权密码 {gbInfo.config.has_password ? '（已设置）' : '（留空免鉴权）'}
                  </span>
                  <input
                    type="password"
                    value={gbDraftPassword}
                    onChange={(e) => setGbDraftPassword(e.target.value)}
                    placeholder="Digest MD5 注册密码"
                  />
                </label>
                <label>
                  <span>RTP 起始端口</span>
                  <NumberInput
                    value={gbDraftRtpStart}
                    onChange={setGbDraftRtpStart}
                    min={1024}
                    max={65535}
                    integer
                    fallback={30000}
                  />
                </label>
                <label>
                  <span>RTP 结束端口</span>
                  <NumberInput
                    value={gbDraftRtpEnd}
                    onChange={setGbDraftRtpEnd}
                    min={1024}
                    max={65535}
                    integer
                    fallback={30500}
                  />
                </label>
              </div>
              {!gbRtpValid && (
                <div className="inline-alert">
                  <AlertTriangle />
                  <span>RTP 起始端口（{gbDraftRtpStart}）必须小于结束端口（{gbDraftRtpEnd}）</span>
                </div>
              )}
              <label>
                <span>外部媒体服务器 RTSP 模板（可选，如 ZLMediaKit）</span>
                <input
                  value={gbDraftRtspTpl}
                  onChange={(e) => setGbDraftRtspTpl(e.target.value)}
                  placeholder="留空用内置 RTP/PS 解码；例 rtsp://127.0.0.1:554/rtp/{stream_id}"
                />
              </label>
            </Form>
          )}
        </Modal>
      )}

      {bindModal && (
        <Modal
          title={`绑定分析流 · ${bindModal.device.name}`}
          size="md"
          close={() => setBindModal(undefined)}
        >
          <Form
            label="创建并绑定"
            cancel={() => setBindModal(undefined)}
            submit={async () => {
              if (
                (bindModal.device.channels?.length ?? 0) > 0 &&
                bindModal.selectedChannels.length === 0
              ) {
                throw Error('请至少选择一个通道')
              }
              const res = await bindDeviceChannels(bindModal.device.id, {
                channels: bindModal.selectedChannels,
                analysis_mode: bindMode,
                engine_config:
                  bindMode === 'large_only'
                    ? undefined
                    : {
                        engine: bindEngine || 'onnx',
                        weight: 'weights/yolov8n.onnx',
                        device: 'auto',
                        precision: 'fp32',
                        threshold: 0.25,
                      },
                plugins:
                  bindMode === 'large_only'
                    ? []
                    : [{ plugin: bindPlugin || 'object_detect', enabled: true }],
                vlm_review:
                  bindMode === 'small_only'
                    ? undefined
                    : {
                        model: bindVlmModel || undefined,
                        trigger_strategy: 'gray_zone',
                        low_threshold: 0.35,
                        high_threshold: 0.8,
                        evidence_mode: 'full_and_crops',
                        decision_mode: 'vlm_veto',
                      },
                pipeline_id: bindPipeline,
                fps: bindFps,
                threshold: bindThreshold,
                cooldown: bindCooldown,
                auto_start: bindAutoStart,
              })
              refresh()
              onStreamsChanged?.()
              setBindModal(undefined)
              if (res.start_errors?.length) {
                notice(
                  `已创建 ${res.count} 路流，启动失败 ${res.start_errors.length} 路：${res.start_errors[0].error}`,
                  'error',
                )
              } else {
                notice(
                  `已绑定 ${res.count} 路分析流${res.started ? `（已启动 ${res.started} 路）` : ''}`,
                  'success',
                )
              }
            }}
          >
            {(bindModal.device.channels?.length ?? 0) > 0 && (
              <div className="stack-sm">
                <div className="row-between" style={{ gap: 8, flexWrap: 'wrap' }}>
                  <div className="row" style={{ gap: 6 }}>
                    <strong style={{ fontSize: 13 }}>选择通道</strong>
                    <Badge tone={bindModal.selectedChannels.length > 0 ? 'info' : 'neutral'}>
                      已选 {bindModal.selectedChannels.length} / {bindModal.device.channels!.length}
                    </Badge>
                  </div>
                  <div className="row" style={{ gap: 4 }}>
                    <button
                      type="button"
                      className="btn-sm ghost"
                      onClick={() => {
                        const visibleIds = filteredBindChannels
                          .map((c) => c.id || c.token || '')
                          .filter((cid) => cid && !bindBoundMap.has(cid))
                        const merged = Array.from(
                          new Set([...bindModal.selectedChannels, ...visibleIds]),
                        )
                        setBindModal({ ...bindModal, selectedChannels: merged })
                      }}
                    >
                      全选未绑定
                    </button>
                    <button
                      type="button"
                      className="btn-sm ghost"
                      onClick={() => {
                        const visibleIds = filteredBindChannels
                          .map((c) => c.id || c.token || '')
                          .filter(Boolean)
                        const merged = Array.from(
                          new Set([...bindModal.selectedChannels, ...visibleIds]),
                        )
                        setBindModal({ ...bindModal, selectedChannels: merged })
                      }}
                    >
                      全选
                    </button>
                    <button
                      type="button"
                      className="btn-sm ghost"
                      onClick={() => setBindModal({ ...bindModal, selectedChannels: [] })}
                    >
                      清空
                    </button>
                  </div>
                </div>

                {(bindModal.device.channels?.length ?? 0) > 4 && (
                  <SearchInput
                    value={bindChannelQuery}
                    onChange={setBindChannelQuery}
                    placeholder="过滤通道名称或编号…"
                    delay={150}
                  />
                )}

                <div
                  style={{
                    maxHeight: 180,
                    overflow: 'auto',
                    display: 'grid',
                    gap: 4,
                    padding: 8,
                    borderRadius: 10,
                    border: '1px solid var(--sep)',
                    background: 'var(--surface-2)',
                  }}
                >
                  {filteredBindChannels.length === 0 ? (
                    <small style={{ textAlign: 'center', padding: 10 }}>无匹配通道</small>
                  ) : (
                    filteredBindChannels.map((ch) => {
                      const cid = ch.id || ch.token || ''
                      const checked = bindModal.selectedChannels.includes(cid)
                      const boundInfo = bindBoundMap.get(cid)
                      return (
                        <div
                          key={cid}
                          className="row-between"
                          style={{
                            gap: 8,
                            padding: '4px 6px',
                            borderRadius: 8,
                            opacity: boundInfo && !checked ? 0.68 : 1,
                          }}
                        >
                          <label className="row grow" style={{ gap: 8, minWidth: 0, cursor: 'pointer' }}>
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={(e) => {
                                const next = e.target.checked
                                  ? [...bindModal.selectedChannels, cid]
                                  : bindModal.selectedChannels.filter((x) => x !== cid)
                                setBindModal({ ...bindModal, selectedChannels: next })
                              }}
                            />
                            <span
                              style={{
                                overflow: 'hidden',
                                textOverflow: 'ellipsis',
                                whiteSpace: 'nowrap',
                              }}
                            >
                              {ch.name || cid}
                            </span>
                            <span className="mono-pill">{cid}</span>
                            {boundInfo && (
                              <Badge tone={boundInfo.running > 0 ? 'success' : 'neutral'}>
                                已绑定
                              </Badge>
                            )}
                          </label>
                          {boundInfo && (
                            <button
                              type="button"
                              className="btn-sm ghost"
                              style={{ padding: '0 6px', minHeight: 24, fontSize: 11.5 }}
                              onClick={() => {
                                setBindModal(undefined)
                                jumpToLiveMonitor()
                              }}
                            >
                              查看监控
                            </button>
                          )}
                        </div>
                      )
                    })
                  )}
                </div>
              </div>
            )}

            <div className="pair">
              <label>
                <span>分析模式</span>
                <select
                  value={bindMode}
                  onChange={(e) => setBindMode(e.target.value as AnalysisMode)}
                >
                  <option value="small_only">仅小模型</option>
                  <option value="hybrid">大小模型协同</option>
                  <option value="large_only">仅大模型</option>
                </select>
              </label>

              {bindMode !== 'large_only' && (
                <label>
                  <span>推理引擎</span>
                  <select value={bindEngine} onChange={(e) => setBindEngine(e.target.value)}>
                    {cvEngines.map((eng) => (
                      <option key={eng.id} value={eng.id} disabled={eng.disabled}>
                        {eng.name}
                        {eng.disabled ? '（已禁用）' : ''}
                      </option>
                    ))}
                  </select>
                </label>
              )}

              {bindMode !== 'large_only' && (
                <label>
                  <span>默认算法插件</span>
                  <select value={bindPlugin} onChange={(e) => setBindPlugin(e.target.value)}>
                    {pluginList.map((p) => (
                      <option key={p.name} value={p.name}>
                        {p.title}
                      </option>
                    ))}
                  </select>
                </label>
              )}

              {bindMode !== 'small_only' && (
                <label>
                  <span>复核大模型（可选）</span>
                  <select value={bindVlmModel} onChange={(e) => setBindVlmModel(e.target.value)}>
                    <option value="">自动选择默认 VLM</option>
                    <Options
                      items={data.models.filter((m) => !m.disabled && modelSupportsVision(m))}
                    />
                  </select>
                </label>
              )}

              <label>
                <span>分析帧率 (FPS)</span>
                <NumberInput
                  value={bindFps}
                  onChange={setBindFps}
                  min={0.1}
                  max={30}
                  step={0.5}
                  fallback={2}
                />
              </label>

              {bindMode !== 'large_only' && (
                <label>
                  <span>触发阈值</span>
                  <NumberInput
                    value={bindThreshold}
                    onChange={setBindThreshold}
                    min={0}
                    max={1}
                    step={0.05}
                    fallback={0.35}
                  />
                </label>
              )}

              <label>
                <span>告警冷却 (秒)</span>
                <NumberInput
                  value={bindCooldown}
                  onChange={setBindCooldown}
                  min={0}
                  max={3600}
                  step={1}
                  integer
                  fallback={15}
                />
              </label>

              <label>
                <span>自定义流程（可选）</span>
                <select value={bindPipeline} onChange={(e) => setBindPipeline(e.target.value)}>
                  <option value="">不挂载（使用流自包含策略）</option>
                  <Options items={data.pipelines} />
                </select>
              </label>
            </div>

            <label className="row" style={{ gap: 8 }}>
              <input
                type="checkbox"
                checked={bindAutoStart}
                onChange={(e) => setBindAutoStart(e.target.checked)}
              />
              <span>创建后立即启动实时分析</span>
            </label>
          </Form>
        </Modal>
      )}
    </div>
  )
}
