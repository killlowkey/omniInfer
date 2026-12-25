import { useCallback, useEffect, useState } from 'react'
import {
  Cctv,
  ChevronDown,
  ChevronRight,
  Link2,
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
  bindDeviceChannels,
  deleteDevice,
  discoverOnvif,
  getGb28181Config,
  listDevices,
  probeOnvif,
  saveDevice,
  syncDevice,
  updateGb28181Config,
  type Device,
  type DeviceChannel,
  type Gb28181ConfigResponse,
  type OnvifDiscovered,
} from './api'
import { Action, Badge, Empty, Form, Modal, Options, relativeTime, str, useConsole } from './ui'
import { Pagination, usePagination } from './Pagination'

export function DevicesPanel({ onStreamsChanged }: { onStreamsChanged?: () => void }) {
  const { data, refresh, notice } = useConsole()
  const [devices, setDevices] = useState<Device[]>([])
  const [gbInfo, setGbInfo] = useState<Gb28181ConfigResponse>()
  const [filterProto, setFilterProto] = useState<'all' | 'onvif' | 'gb28181'>('all')
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})
  const [loading, setLoading] = useState(false)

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
  const [draftEndpoint, setDraftEndpoint] = useState('')
  const [draftUser, setDraftUser] = useState('')
  const [draftPass, setDraftPass] = useState('')

  const reload = useCallback(async () => {
    setLoading(true)
    try {
      const [list, gb] = await Promise.all([listDevices(), getGb28181Config()])
      setDevices(list)
      setGbInfo(gb)
    } catch {
      // ignore transient errors
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void reload()
  }, [reload])

  const filtered = devices.filter(
    (d) => filterProto === 'all' || d.protocol === filterProto,
  )
  const pagedDevices = usePagination(filtered, {
    defaultPageSize: 10,
    pageSizeOptions: [10, 20, 50],
    resetDeps: [filterProto],
  })
  const onvifCount = devices.filter((d) => d.protocol === 'onvif').length
  const gbCount = devices.filter((d) => d.protocol === 'gb28181').length
  const gbRuntime = gbInfo?.runtime

  function openDeviceModal(
    protocol: 'onvif' | 'gb28181',
    device?: Device,
    prefill?: Partial<Device>,
  ) {
    setProbeResult(undefined)
    setDraftEndpoint(device?.endpoint ?? prefill?.endpoint ?? 'http://192.168.1.100/onvif/device_service')
    setDraftUser(device?.username ?? prefill?.username ?? 'admin')
    setDraftPass('')
    setEditModal({ protocol, device, prefill })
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

  function openBind(device: Device, channels?: string[]) {
    const allIds = (device.channels ?? []).map((c) => c.id || c.token || '').filter(Boolean)
    setBindModal({
      device,
      selectedChannels: channels ?? allIds,
    })
  }

  return (
    <div className="stack">
      <section className="surface surface-tight">
        <div className="surface-head">
          <div className="row" style={{ gap: 10 }}>
            <span className={`glyph ${gbRuntime?.running ? 'glyph-ok' : ''}`}>
              <Radio />
            </span>
            <div>
              <div className="row" style={{ gap: 6 }}>
                <h2>GB/T 28181 国标信令服务</h2>
                <Badge tone={gbRuntime?.running ? 'success' : 'neutral'}>
                  <i className={`dot ${gbRuntime?.running ? 'pulse' : 'muted'}`} />
                  {gbRuntime?.running ? '运行中' : '未启用'}
                </Badge>
              </div>
              <small className="mono">
                {gbInfo?.config
                  ? `SIP ID ${gbInfo.config.sip_id} · 域 ${gbInfo.config.sip_domain} · UDP/TCP ${gbInfo.config.listen_host}:${gbRuntime?.listen_port ?? gbInfo.config.listen_port}${gbRuntime?.running ? ` · 在线 ${gbRuntime.online_devices} 台 · 推流 ${gbRuntime.active_sessions} 路` : ''}`
                  : '加载信令服务状态…'}
              </small>
            </div>
          </div>
          <div className="row" style={{ gap: 6 }}>
            <button type="button" className="btn-sm" onClick={() => setGbModalOpen(true)}>
              <Settings />
              信令配置
            </button>
          </div>
        </div>
      </section>

      <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
        <div className="tabs" role="tablist">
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

        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
          <button type="button" className="btn-sm" onClick={() => void reload()} disabled={loading}>
            <RefreshCcw className={loading ? 'animate-spin' : ''} />
            刷新
          </button>
          <button type="button" className="btn-sm" onClick={() => void onDiscover()}>
            <Radar />
            发现 ONVIF
          </button>
          <button
            type="button"
            className="btn-sm primary"
            onClick={() => openDeviceModal('onvif')}
          >
            <Plus />
            接入 ONVIF
          </button>
          <button
            type="button"
            className="btn-sm primary"
            onClick={() => openDeviceModal('gb28181')}
          >
            <Plus />
            接入 GB28181
          </button>
        </div>
      </div>

      {!filtered.length ? (
        <section className="surface">
          <Empty
            title="暂无已接入设备"
            action={
              <div className="row" style={{ gap: 8 }}>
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
                <button type="button" className="btn-sm" onClick={() => setGbModalOpen(true)}>
                  <Settings />
                  开启 GB28181 信令
                </button>
              </div>
            }
          />
        </section>
      ) : (
        <div className="stack-sm">
          {pagedDevices.pageItems.map((dev) => {
            const isOnline = dev.status === 'online'
            const channels = dev.channels ?? []
            const isOpen = Boolean(expanded[dev.id])
            const boundStreams = data.streams.filter((s) => s.device_id === dev.id)
            return (
              <section className="surface surface-tight" key={dev.id}>
                <div className="surface-head">
                  <div className="row" style={{ gap: 10, minWidth: 0 }}>
                    <button
                      type="button"
                      className="icon-btn btn-sm"
                      aria-label="展开通道"
                      onClick={() =>
                        setExpanded((prev) => ({ ...prev, [dev.id]: !prev[dev.id] }))
                      }
                    >
                      {isOpen ? <ChevronDown /> : <ChevronRight />}
                    </button>
                    <span className={`glyph ${isOnline ? 'glyph-ok' : ''}`}>
                      <Cctv />
                    </span>
                    <div style={{ minWidth: 0 }}>
                      <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                        <strong>{dev.name}</strong>
                        <Badge tone={dev.protocol === 'onvif' ? 'indigo' : 'info'}>
                          {dev.protocol === 'onvif' ? 'ONVIF' : 'GB/T 28181'}
                        </Badge>
                        <Badge tone={isOnline ? 'success' : dev.status === 'offline' ? 'danger' : 'warning'}>
                          <i className={`dot ${isOnline ? '' : 'bad'}`} />
                          {isOnline ? '在线' : dev.status === 'offline' ? '离线' : '待同步'}
                        </Badge>
                        <Badge tone="neutral">{channels.length} 通道</Badge>
                        {boundStreams.length > 0 && (
                          <Badge tone="success">已绑定 {boundStreams.length} 路分析</Badge>
                        )}
                      </div>
                      <small className="mono">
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

                  <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                    <Action
                      size="sm"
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
                      className="btn-sm primary"
                      onClick={() => openBind(dev)}
                    >
                      <Link2 />
                      绑定分析
                    </button>
                    <button
                      type="button"
                      className="btn-sm ghost"
                      onClick={() => openDeviceModal(dev.protocol, dev)}
                    >
                      <Pencil />
                      编辑
                    </button>
                    <Action
                      size="sm"
                      variant="ghost"
                      run={async () => {
                        await deleteDevice(dev.id)
                        await reload()
                        notice(`已删除设备「${dev.name}」`, 'info')
                      }}
                    >
                      <Trash2 />
                    </Action>
                  </div>
                </div>

                {isOpen && (
                  <div style={{ borderTop: '1px solid var(--sep)' }}>
                    {!channels.length ? (
                      <div className="list-row">
                        <small>
                          {dev.protocol === 'onvif' ? '尚未探测到媒体通道' : '尚未收到设备目录'}
                        </small>
                      </div>
                    ) : (
                      channels.map((ch) => {
                        const cid = ch.id || ch.token || ''
                        const resolution =
                          ch.width && ch.height ? `${ch.width}×${ch.height}` : undefined
                        return (
                          <div className="list-row" key={cid}>
                            <span className="glyph">
                              <Video />
                            </span>
                            <div className="grow" style={{ minWidth: 0 }}>
                              <div className="row" style={{ gap: 6 }}>
                                <strong>{ch.name || cid}</strong>
                                <span className="mono-pill">{cid}</span>
                                {ch.codec && <Badge tone="neutral">{ch.codec}</Badge>}
                                {resolution && <Badge tone="neutral">{resolution}</Badge>}
                                {ch.ptz_supported && <Badge tone="indigo">PTZ</Badge>}
                              </div>
                              {ch.rtsp_url && (
                                <small className="mono" style={{ display: 'block', marginTop: 2 }}>
                                  {ch.rtsp_url}
                                </small>
                              )}
                            </div>
                            <button
                              type="button"
                              className="btn-sm"
                              onClick={() => openBind(dev, [cid])}
                            >
                              <Play style={{ width: 12, height: 12 }} />
                              一键分析
                            </button>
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
                {discovered.map((d) => (
                  <div className="list-row" key={d.endpoint}>
                    <div className="grow" style={{ minWidth: 0 }}>
                      <div className="row" style={{ gap: 6 }}>
                        <strong>{d.name}</strong>
                        {d.hardware && <Badge tone="neutral">{d.hardware}</Badge>}
                      </div>
                      <small className="mono">{d.endpoint}</small>
                    </div>
                    <button
                      type="button"
                      className="btn-sm primary"
                      onClick={() => {
                        setDiscoverOpen(false)
                        openDeviceModal('onvif', undefined, {
                          name: d.name,
                          endpoint: d.endpoint,
                          region: d.location || '默认园区',
                        })
                      }}
                    >
                      接入
                    </button>
                  </div>
                ))}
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
              : `接入 ${editModal.protocol === 'onvif' ? 'ONVIF 服务' : 'GB/T 28181 设备'}`
          }
          close={() => setEditModal(undefined)}
        >
          <Form
            label="保存设备"
            cancel={() => setEditModal(undefined)}
            submit={async (f) => {
              if (editModal.protocol === 'onvif') {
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
                const pwd = str(f, 'password')
                await saveDevice({
                  id: editModal.device?.id,
                  protocol: 'gb28181',
                  name: str(f, 'name'),
                  gb_device_id: str(f, 'gb_device_id'),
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
            <div className="pair">
              <label>
                <span>设备名称</span>
                <input
                  name="name"
                  required
                  defaultValue={editModal.device?.name ?? editModal.prefill?.name ?? ''}
                  placeholder={editModal.protocol === 'onvif' ? '东门球机 ONVIF' : '园区 NVR 国标设备'}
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
                      disabled={probing}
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
                    placeholder="http://192.168.1.100:80/onvif/device_service"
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
                    <span>国标设备编号 (20位 GB ID)</span>
                    <input
                      name="gb_device_id"
                      required
                      defaultValue={editModal.device?.gb_device_id ?? ''}
                      placeholder="34020000001320000001"
                    />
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

      {gbModalOpen && gbInfo && (
        <Modal
          title="GB/T 28181 国标信令服务配置"
          close={() => setGbModalOpen(false)}
        >
          <Form
            label="保存并生效"
            cancel={() => setGbModalOpen(false)}
            submit={async (f) => {
              const pwd = str(f, 'password')
              await updateGb28181Config({
                enabled: f.get('enabled') === 'on',
                sip_id: str(f, 'sip_id'),
                sip_domain: str(f, 'sip_domain'),
                listen_host: str(f, 'listen_host'),
                listen_port: Number(f.get('listen_port')),
                public_ip: str(f, 'public_ip'),
                rtp_port_start: Number(f.get('rtp_port_start')),
                rtp_port_end: Number(f.get('rtp_port_end')),
                media_server_rtsp_template: str(f, 'media_server_rtsp_template'),
                ...(pwd ? { password: pwd } : {}),
              })
              await reload()
              setGbModalOpen(false)
              notice('GB/T 28181 信令配置已应用', 'success')
            }}
          >
            <label className="row" style={{ gap: 8 }}>
              <input
                type="checkbox"
                name="enabled"
                defaultChecked={gbInfo.config.enabled}
              />
              <span>启用内置 GB/T 28181 SIP 信令服务器</span>
            </label>
            <div className="pair">
              <label>
                <span>SIP 服务器国标 ID (20位)</span>
                <input name="sip_id" required defaultValue={gbInfo.config.sip_id} />
              </label>
              <label>
                <span>SIP 服务器域 (10位)</span>
                <input name="sip_domain" required defaultValue={gbInfo.config.sip_domain} />
              </label>
              <label>
                <span>监听地址</span>
                <input name="listen_host" required defaultValue={gbInfo.config.listen_host} />
              </label>
              <label>
                <span>SIP 监听端口（UDP + TCP）</span>
                <input
                  name="listen_port"
                  type="number"
                  min="1"
                  max="65535"
                  required
                  defaultValue={gbInfo.config.listen_port}
                />
              </label>
              <label>
                <span>对外通告 IP（留空自动探测）</span>
                <input
                  name="public_ip"
                  defaultValue={gbInfo.config.public_ip}
                  placeholder="例如 192.168.1.20"
                />
              </label>
              <label>
                <span>SIP 鉴权密码 {gbInfo.config.has_password ? '（已设置）' : '（留空免鉴权）'}</span>
                <input name="password" type="password" placeholder="Digest MD5 注册密码" />
              </label>
              <label>
                <span>RTP 起始端口</span>
                <input
                  name="rtp_port_start"
                  type="number"
                  min="1024"
                  max="65535"
                  defaultValue={gbInfo.config.rtp_port_start}
                />
              </label>
              <label>
                <span>RTP 结束端口</span>
                <input
                  name="rtp_port_end"
                  type="number"
                  min="1024"
                  max="65535"
                  defaultValue={gbInfo.config.rtp_port_end}
                />
              </label>
            </div>
            <label>
              <span>外部媒体服务器 RTSP 模板（可选，如 ZLMediaKit）</span>
              <input
                name="media_server_rtsp_template"
                defaultValue={gbInfo.config.media_server_rtsp_template}
                placeholder="留空用内置 RTP/PS 解码；例 rtsp://127.0.0.1:554/rtp/{stream_id}"
              />
            </label>
          </Form>
        </Modal>
      )}

      {bindModal && (
        <Modal
          title={`绑定分析流 · ${bindModal.device.name}`}
          close={() => setBindModal(undefined)}
        >
          <Form
            label="创建并绑定"
            cancel={() => setBindModal(undefined)}
            submit={async (f) => {
              if (
                (bindModal.device.channels?.length ?? 0) > 0 &&
                bindModal.selectedChannels.length === 0
              ) {
                throw Error('请至少选择一个通道')
              }
              const mode = (str(f, 'analysis_mode') || 'hybrid') as 'small_only' | 'hybrid' | 'large_only'
              const eng = str(f, 'engine') || 'onnx'
              const plug = str(f, 'plugin') || 'object_detect'
              const vlmModel = str(f, 'vlm_model')
              const res = await bindDeviceChannels(bindModal.device.id, {
                channels: bindModal.selectedChannels,
                analysis_mode: mode,
                engine_config: mode === 'large_only' ? undefined : { engine: eng, weight: 'weights/yolov8n.onnx', device: 'auto', precision: 'fp32', threshold: 0.25 },
                plugins: mode === 'large_only' ? [] : [{ plugin: plug, enabled: true }],
                vlm_review:
                  mode === 'small_only'
                    ? undefined
                    : {
                        model: vlmModel || undefined,
                        trigger_strategy: 'gray_zone',
                        low_threshold: 0.35,
                        high_threshold: 0.8,
                        evidence_mode: 'full_and_crops',
                        decision_mode: 'vlm_veto',
                      },
                pipeline_id: str(f, 'pipeline'),
                fps: Number(f.get('fps')),
                threshold: Number(f.get('threshold')),
                cooldown: Number(f.get('cooldown')),
                auto_start: f.get('auto_start') === 'on',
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
                <small>选择通道（已选 {bindModal.selectedChannels.length} 个）</small>
                <div style={{ maxHeight: 150, overflow: 'auto', display: 'grid', gap: 4 }}>
                  {bindModal.device.channels!.map((ch) => {
                    const cid = ch.id || ch.token || ''
                    const checked = bindModal.selectedChannels.includes(cid)
                    return (
                      <label key={cid} className="row" style={{ gap: 8 }}>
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
                        <span>{ch.name || cid}</span>
                        <span className="mono-pill">{cid}</span>
                      </label>
                    )
                  })}
                </div>
              </div>
            )}
            <div className="pair">
              <label>
                <span>分析模式</span>
                <select name="analysis_mode" defaultValue="hybrid">
                  <option value="small_only">只小模型（高速直出）</option>
                  <option value="hybrid">大小模型协同（灰区复核）</option>
                  <option value="large_only">只大模型（零样本巡检）</option>
                </select>
              </label>
              <label>
                <span>推理引擎</span>
                <select name="engine" defaultValue="onnx">
                  <option value="onnx">ONNX Runtime</option>
                  <option value="ultralytics">Ultralytics YOLO</option>
                  <option value="tensorrt">NVIDIA TensorRT</option>
                  <option value="openvino">Intel OpenVINO</option>
                  <option value="ascend_cann">华为昇腾 CANN</option>
                  <option value="rknn">瑞芯微 RKNN</option>
                  <option value="mock">本地演示 (Mock)</option>
                </select>
              </label>
              <label>
                <span>默认算法插件</span>
                <select name="plugin" defaultValue="object_detect">
                  <option value="object_detect">通用目标检测</option>
                  <option value="ppe_safety">安全帽与反光衣合规</option>
                  <option value="fire_smoke">烟火融合检测</option>
                  <option value="intrusion">区域入侵越界</option>
                  <option value="traffic_count">道路车流统计</option>
                  <option value="defect_inspect">产线表面缺陷</option>
                </select>
              </label>
              <label>
                <span>复核大模型（可选）</span>
                <select
                  name="vlm_model"
                  defaultValue={
                    data.models.find((m) => !m.disabled && m.id === 'ollama-qwen3-vl')?.id ??
                    data.models.find((m) => !m.disabled && m.type === 'vlm')?.id ??
                    ''
                  }
                >
                  <option value="">自动选择默认 VLM</option>
                  <Options
                    items={data.models.filter(
                      (m) => !m.disabled && (!m.type || m.type === 'vlm' || m.type === 'llm'),
                    )}
                  />
                </select>
              </label>
              <label>
                <span>分析帧率 (FPS)</span>
                <input name="fps" type="number" min="0.1" max="30" step="any" defaultValue={2} />
              </label>
              <label>
                <span>触发阈值</span>
                <input
                  name="threshold"
                  type="number"
                  min="0"
                  max="1"
                  step="any"
                  defaultValue={0.35}
                />
              </label>
              <label>
                <span>告警冷却 (秒)</span>
                <input name="cooldown" type="number" min="0" step="any" defaultValue={15} />
              </label>
              <label>
                <span>自定义流程（可选）</span>
                <select name="pipeline" defaultValue="">
                  <option value="">不挂载（使用流自包含策略）</option>
                  <Options items={data.pipelines} />
                </select>
              </label>
            </div>
            <label className="row" style={{ gap: 8 }}>
              <input type="checkbox" name="auto_start" defaultChecked />
              <span>创建后立即启动实时分析</span>
            </label>
          </Form>
        </Modal>
      )}
    </div>
  )
}
