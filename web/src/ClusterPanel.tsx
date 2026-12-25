import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  LoaderCircle,
  Play,
  Plus,
  RefreshCcw,
  Shuffle,
  Square,
  Trash2,
  Zap,
} from 'lucide-react'
import {
  batchCreateStreams,
  batchStreamAction,
  getClusterOverview,
  getStreamsPage,
  rebalanceCluster,
  registerClusterNode,
  removeClusterNode,
  runClusterBenchmark,
  type ClusterBenchmarkResult,
  type ClusterOverview,
  type Stream,
  type StreamPageResponse,
  type Worker,
} from './api'
import {
  Badge,
  CopyButton,
  ENGINE_LABEL,
  Empty,
  Form,
  Modal,
  NumberInput,
  SearchInput,
  StatusDot,
  useConsole,
} from './ui'
import { Pagination, usePagination } from './Pagination'

const BENCH_STORAGE_KEY = 'omni_cluster_last_bench'

function loadSavedBench(): ClusterBenchmarkResult | undefined {
  try {
    const raw = sessionStorage.getItem(BENCH_STORAGE_KEY)
    if (!raw) return undefined
    return JSON.parse(raw) as ClusterBenchmarkResult
  } catch {
    return undefined
  }
}

function saveBench(res?: ClusterBenchmarkResult) {
  try {
    if (res) {
      sessionStorage.setItem(BENCH_STORAGE_KEY, JSON.stringify(res))
    } else {
      sessionStorage.removeItem(BENCH_STORAGE_KEY)
    }
  } catch {
    // ignore storage quota errors
  }
}

export function ClusterScaleManager({
  overview,
  onReload,
}: {
  overview?: ClusterOverview
  onReload: () => Promise<void>
}) {
  const { notice, confirm } = useConsole()
  const [bench, setBench] = useState<ClusterBenchmarkResult | undefined>(() => loadSavedBench())
  const [targetStreams, setTargetStreams] = useState(100000)
  const [targetNodes, setTargetNodes] = useState(16)
  const [runningBench, setRunningBench] = useState(false)
  const [rebalancing, setRebalancing] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [removingNodeId, setRemovingNodeId] = useState('')
  const [addNodeOpen, setAddNodeOpen] = useState(false)
  const [nodeKind, setNodeKind] = useState('ascend')
  const [nodeZone, setNodeZone] = useState('cn-east-1')
  const [nodeCap, setNodeCap] = useState(10000)

  // Virtual node pool filters & sort
  const [poolKindFilter, setPoolKindFilter] = useState('')
  const [poolZoneFilter, setPoolZoneFilter] = useState('')
  const [poolSort, setPoolSort] = useState<'default' | 'util_desc' | 'util_asc' | 'streams_desc'>('default')

  const streamStats = overview?.streams
  const virtualNodes = useMemo(
    () => (overview?.nodes ?? []).filter((n) => n.virtual),
    [overview?.nodes],
  )
  const realOnlineNodes =
    overview?.real_online_nodes ?? (overview?.nodes ?? []).filter((n) => !n.virtual && n.online).length
  const virtualNodeCount = overview?.virtual_nodes ?? virtualNodes.length
  const simulatedStreams = overview?.simulated_streams ?? streamStats?.multiplexed_streams ?? 0
  const realStreams = overview?.real_streams ?? streamStats?.realtime_streams ?? 0
  const runningStreams = streamStats?.running_streams ?? 0

  const poolKindOptions = useMemo(() => {
    const set = new Set<string>()
    for (const n of virtualNodes) {
      const k = n.devices[0]?.kind
      if (k) set.add(k)
    }
    return [...set].sort()
  }, [virtualNodes])

  const poolZoneOptions = useMemo(() => {
    const set = new Set<string>()
    for (const n of virtualNodes) {
      if (n.zone) set.add(n.zone)
    }
    return [...set].sort()
  }, [virtualNodes])

  const filteredVirtualNodes = useMemo(() => {
    const list = virtualNodes.filter((n) => {
      if (poolKindFilter && n.devices[0]?.kind !== poolKindFilter) return false
      if (poolZoneFilter && (n.zone ?? '') !== poolZoneFilter) return false
      return true
    })
    if (poolSort === 'util_desc') {
      return [...list].sort((a, b) => (b.utilization ?? 0) - (a.utilization ?? 0))
    }
    if (poolSort === 'util_asc') {
      return [...list].sort((a, b) => (a.utilization ?? 0) - (b.utilization ?? 0))
    }
    if (poolSort === 'streams_desc') {
      return [...list].sort((a, b) => (b.assigned_streams ?? 0) - (a.assigned_streams ?? 0))
    }
    return list
  }, [virtualNodes, poolKindFilter, poolZoneFilter, poolSort])

  const pagedVirtualNodes = usePagination(filteredVirtualNodes, {
    defaultPageSize: 12,
    pageSizeOptions: [12, 24, 48],
    resetDeps: [poolKindFilter, poolZoneFilter, poolSort],
  })

  async function onBenchmark() {
    const ok = await confirm({
      title: '确认启动大规模模拟压测',
      message: `即将创建并调度 ${targetStreams.toLocaleString()} 路模拟视频流与 ${targetNodes} 个虚拟算力节点进行路由、分片、检索与故障漂移压测，确定执行吗？`,
      tone: 'warning',
      impacts: [
        `压测规模：${targetStreams.toLocaleString()} 路模拟流 / ${targetNodes} 个虚拟节点`,
        '压测过程会占用较高 CPU 与内存调度资源，控制台短时间内可能略有延迟',
        `不影响真实生产流（当前 ${realStreams.toLocaleString()} 路真实生产流与真实节点不受改动）`,
      ],
      confirmText: '开始压测',
    })
    if (!ok) return

    setRunningBench(true)
    try {
      const res = await runClusterBenchmark({
        streams: targetStreams,
        nodes: targetNodes,
        fps: 1.0,
        keep: true,
      })
      setBench(res)
      saveBench(res)
      await onReload()
      notice(
        `已完成 ${res.registered_streams.toLocaleString()} 路压测（${res.schedule_throughput_per_sec.toLocaleString()} 路/s）`,
        'success',
      )
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setRunningBench(false)
    }
  }

  async function onRebalance() {
    const ok = await confirm({
      title: '确认执行全集群重平衡',
      message: '全集群重平衡将依据一致性哈希重新计算所有在线视频流的归属节点并触发迁移，确定继续吗？',
      tone: 'warning',
      impacts: [
        `当前调度总流数：${runningStreams.toLocaleString()} 路运行中（真实流 ${realStreams.toLocaleString()} 路，模拟流 ${simulatedStreams.toLocaleString()} 路）`,
        realStreams > 0
          ? `会影响真实生产流：部分真实生产流可能跨节点迁移并出现数秒级短暂重连`
          : '当前无运行中的真实生产流，仅迁移模拟压测流',
      ],
      confirmText: '确认重平衡',
    })
    if (!ok) return

    setRebalancing(true)
    try {
      const res = await rebalanceCluster()
      await onReload()
      notice(
        `已迁移 ${res.migrated_streams.toLocaleString()} 路（${res.elapsed_ms}ms）`,
        'success',
      )
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setRebalancing(false)
    }
  }

  async function onClearCluster() {
    const ok = await confirm({
      title: '确认清空模拟压测流',
      message: `确定要清空当前集群中全部 ${simulatedStreams.toLocaleString()} 路模拟压测流与虚拟压测数据吗？`,
      tone: 'danger',
      impacts: [
        `受影响模拟流：${simulatedStreams.toLocaleString()} 路（将被彻底清除）`,
        `不影响真实生产流：当前 ${realStreams.toLocaleString()} 路真实摄像头生产流保持运行与配置不变`,
      ],
      confirmText: '确认清空',
    })
    if (!ok) return

    setClearing(true)
    try {
      await batchStreamAction('clear_cluster')
      setBench(undefined)
      saveBench(undefined)
      await onReload()
      notice('已清空模拟压测流', 'info')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setClearing(false)
    }
  }

  async function onRemoveNode(node: Worker) {
    const assigned = node.assigned_streams ?? 0
    const ok = await confirm({
      title: '确认下线虚拟节点',
      message: `确定要模拟下线虚拟算力节点 ${node.id} 吗？其承载的模拟流将触发故障漂移至其他节点。`,
      tone: 'warning',
      impacts: [
        `目标节点：${node.id}（${node.devices[0]?.name ?? 'Accelerator'} · ${node.zone ?? 'default'}）`,
        `受影响流数：约 ${assigned.toLocaleString()} 路模拟流将重新路由漂移`,
        '仅影响虚拟压测节点，不会影响真实物理算力节点与真实生产流',
      ],
      confirmText: '确认下线',
    })
    if (!ok) return

    setRemovingNodeId(node.id)
    try {
      const res = await removeClusterNode(node.id)
      await onReload()
      notice(`${node.id} 已下线，漂移 ${res.migrated.toLocaleString()} 路`, 'info')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setRemovingNodeId('')
    }
  }

  return (
    <div className="stack">
      <section className="surface stack-sm">
        <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="row" style={{ gap: 10, flexWrap: 'wrap' }}>
            <Zap style={{ color: 'var(--accent)' }} />
            <h2>集群压测与调度</h2>
            <StatusDot tone="success" label={`真实节点 ${realOnlineNodes}`} />
            <StatusDot tone={virtualNodeCount > 0 ? 'warning' : 'neutral'} label={`虚拟节点 ${virtualNodeCount}`} />
            <small className="muted">
              真实流 {realStreams.toLocaleString()} · 模拟流 {simulatedStreams.toLocaleString()}
            </small>
          </div>
          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <a
              className="button btn-sm ghost"
              href="/metrics"
              target="_blank"
              rel="noreferrer"
              title="在新标签页打开 Prometheus 格式集群监控指标端点 (/metrics)，可用于 Prometheus / Grafana 采集"
            >
              <Activity /> /metrics
            </a>
            <button type="button" className="btn-sm" onClick={() => setAddNodeOpen(true)}>
              <Plus /> 添加虚拟节点
            </button>
            <button
              type="button"
              className="btn-sm"
              disabled={rebalancing}
              onClick={() => void onRebalance()}
            >
              <Shuffle /> {rebalancing ? '重平衡中…' : '重平衡'}
            </button>
          </div>
        </div>

        <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
          <select
            value={targetStreams}
            onChange={(e) => setTargetStreams(Number(e.target.value))}
            style={{ maxWidth: 180 }}
            aria-label="压测流规模"
          >
            <option value={10000}>10,000 路（模拟）</option>
            <option value={50000}>50,000 路（模拟）</option>
            <option value={100000}>100,000 路（模拟）</option>
            <option value={120000}>120,000 路（模拟）</option>
          </select>
          <select
            value={targetNodes}
            onChange={(e) => setTargetNodes(Number(e.target.value))}
            style={{ maxWidth: 160 }}
            aria-label="虚拟节点数"
          >
            <option value={8}>8 虚拟节点</option>
            <option value={16}>16 虚拟节点</option>
            <option value={32}>32 虚拟节点</option>
          </select>
          <button
            type="button"
            className="primary btn-sm"
            disabled={runningBench || clearing}
            onClick={() => void onBenchmark()}
          >
            {runningBench ? <LoaderCircle className="animate-spin" /> : <Play />}
            {runningBench ? '压测中…' : '开始模拟压测'}
          </button>
          {simulatedStreams > 0 && (
            <button
              type="button"
              className="btn-sm danger-ghost"
              disabled={clearing || runningBench}
              onClick={() => void onClearCluster()}
            >
              <Trash2 /> {clearing ? '清空中…' : '清空模拟压测流'}
            </button>
          )}
        </div>

        {bench && (
          <div className="bench-grid">
            <div>
              <small>调度吞吐</small>
              <div className="bench-val" style={{ color: 'var(--ok)' }}>
                {bench.schedule_throughput_per_sec.toLocaleString()} /s
              </div>
              <small>规模 {bench.registered_streams.toLocaleString()} 路</small>
            </div>
            <div>
              <small>哈希路由</small>
              <div className="bench-val">{bench.route_ms} ms</div>
            </div>
            <div>
              <small>分片写入</small>
              <div className="bench-val">{bench.register_ms} ms</div>
            </div>
            <div>
              <small>检索分页</small>
              <div className="bench-val">{bench.query_ms} ms</div>
            </div>
            <div>
              <small>故障漂移</small>
              <div className="bench-val">{bench.rebalance_ms} ms</div>
              <small>迁移 {bench.failover_migrated.toLocaleString()} 路</small>
            </div>
          </div>
        )}
      </section>

      {virtualNodes.length > 0 && (
        <section className="surface surface-tight">
          <div className="surface-head" style={{ flexWrap: 'wrap', gap: 8 }}>
            <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
              <h2>
                模拟弹性算力池 ({filteredVirtualNodes.length}/{virtualNodes.length})
              </h2>
              <Badge tone="warning">虚拟节点</Badge>
            </div>
            <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
              <select
                aria-label="按算力芯片筛选"
                value={poolKindFilter}
                onChange={(e) => setPoolKindFilter(e.target.value)}
                style={{ width: 'auto', minWidth: 120 }}
              >
                <option value="">全部芯片</option>
                {poolKindOptions.map((k) => (
                  <option key={k} value={k}>
                    {k.toUpperCase()}
                  </option>
                ))}
              </select>
              <select
                aria-label="按区域筛选"
                value={poolZoneFilter}
                onChange={(e) => setPoolZoneFilter(e.target.value)}
                style={{ width: 'auto', minWidth: 120 }}
              >
                <option value="">全部区域</option>
                {poolZoneOptions.map((z) => (
                  <option key={z} value={z}>
                    {z}
                  </option>
                ))}
              </select>
              <select
                aria-label="节点排序方式"
                value={poolSort}
                onChange={(e) =>
                  setPoolSort(
                    e.target.value as 'default' | 'util_desc' | 'util_asc' | 'streams_desc',
                  )
                }
                style={{ width: 'auto', minWidth: 135 }}
              >
                <option value="default">默认排序</option>
                <option value="util_desc">利用率从高到低</option>
                <option value="util_asc">利用率从低到高</option>
                <option value="streams_desc">承载流数最多</option>
              </select>
              <button type="button" className="btn-sm ghost" onClick={() => void onReload()}>
                <RefreshCcw /> 刷新
              </button>
            </div>
          </div>
          <div className="surface-body">
            {!filteredVirtualNodes.length ? (
              <Empty title="当前筛选条件下无匹配虚拟节点" />
            ) : (
              <div className="engine-grid">
                {pagedVirtualNodes.pageItems.map((n) => {
                  const dev = n.devices[0]
                  const util = Math.min(100, Math.round(n.utilization ?? 0))
                  return (
                    <div key={n.id} className="engine-card">
                      <div className="row-between">
                        <strong className="mono" style={{ fontSize: 12.5 }}>
                          {n.id}
                        </strong>
                        <div className="row" style={{ gap: 4 }}>
                          {dev?.domestic && <Badge tone="warning">国产</Badge>}
                          <Badge tone="neutral">{util}%</Badge>
                          <button
                            type="button"
                            className="icon-btn danger-ghost btn-sm"
                            title="模拟下线该虚拟节点"
                            aria-label={`下线 ${n.id}`}
                            disabled={removingNodeId === n.id}
                            onClick={() => void onRemoveNode(n)}
                          >
                            <Trash2 />
                          </button>
                        </div>
                      </div>
                      <small>
                        {dev?.name ?? 'Accelerator'} · {n.zone ?? 'default'}
                      </small>
                      <div className="stack-sm" style={{ gap: 4 }}>
                        <div className="row-between" style={{ fontSize: 12 }}>
                          <span className="muted">流数</span>
                          <strong>
                            {(n.assigned_streams ?? 0).toLocaleString()} /{' '}
                            {(n.max_streams ?? 10000).toLocaleString()}
                          </strong>
                        </div>
                        <div className="meter">
                          <div
                            className={`meter-fill ${util > 85 ? 'danger' : util > 65 ? 'warn' : 'ok'}`}
                            style={{ width: `${util}%` }}
                          />
                        </div>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        </section>
      )}

      {filteredVirtualNodes.length > 0 && (
        <Pagination
          page={pagedVirtualNodes.page}
          pageSize={pagedVirtualNodes.pageSize}
          total={pagedVirtualNodes.total}
          onPageChange={pagedVirtualNodes.setPage}
          onPageSizeChange={pagedVirtualNodes.setPageSize}
          pageSizeOptions={pagedVirtualNodes.pageSizeOptions}
          unit="个"
          label="虚拟节点"
        />
      )}

      {addNodeOpen && (
        <Modal title="添加虚拟算力节点" close={() => setAddNodeOpen(false)}>
          <Form
            label="注册虚拟节点"
            cancel={() => setAddNodeOpen(false)}
            submit={async () => {
              const trimmedZone = nodeZone.trim()
              if (!trimmedZone) throw Error('请输入节点所属区域')
              if (nodeCap < 100 || nodeCap > 100000) {
                throw Error('节点容量需在 100 ~ 100,000 路之间')
              }
              await registerClusterNode({
                device_kind: nodeKind,
                zone: trimmedZone,
                max_streams: nodeCap,
              })
              setAddNodeOpen(false)
              await onReload()
              notice('已注册模拟算力节点', 'success')
            }}
          >
            <label>
              <span>算力芯片</span>
              <select value={nodeKind} onChange={(e) => setNodeKind(e.target.value)}>
                <option value="ascend">华为昇腾 Ascend NPU</option>
                <option value="cuda">NVIDIA GPU</option>
                <option value="sophgo">算能 Sophgo TPU</option>
                <option value="rknn">瑞芯微 RK3588</option>
                <option value="cambricon">寒武纪 MLU</option>
                <option value="hygon">海光 DCU</option>
                <option value="musa">摩尔线程 MUSA</option>
                <option value="metax">沐曦 MACA</option>
              </select>
            </label>
            <div className="pair">
              <label>
                <span>区域（必填）</span>
                <input
                  value={nodeZone}
                  required
                  placeholder="例如：cn-east-1"
                  onChange={(e) => setNodeZone(e.target.value)}
                />
              </label>
              <label>
                <span>承载容量（100 ~ 100,000 路）</span>
                <NumberInput
                  value={nodeCap}
                  onChange={setNodeCap}
                  min={100}
                  max={100000}
                  step={500}
                  integer
                  fallback={10000}
                  required
                />
              </label>
            </div>
          </Form>
        </Modal>
      )}
    </div>
  )
}

export function ClusterStreamsExplorer() {
  const { data, refresh, notice, confirm } = useConsole()
  const [pageData, setPageData] = useState<StreamPageResponse>()
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(20)
  const [q, setQ] = useState('')
  const [status, setStatus] = useState('')
  const [engine, setEngine] = useState('')
  const [loading, setLoading] = useState(false)
  const [fetchError, setFetchError] = useState('')
  const [selectedIds, setSelectedIds] = useState<Set<string>>(() => new Set())
  const [rowBusyId, setRowBusyId] = useState('')

  const [batchOpen, setBatchOpen] = useState(false)
  const [batchCount, setBatchCount] = useState(10000)
  const [batchRegion, setBatchRegion] = useState('华东工厂')
  const [batchEngine, setBatchEngine] = useState('ascend_cann')
  const [batchFps, setBatchFps] = useState(1)
  const [batchAutoStart, setBatchAutoStart] = useState(true)
  const [actionBusy, setActionBusy] = useState<'start' | 'stop' | ''>('')
  const fetchCtrlRef = useRef<AbortController | null>(null)

  const fetchPage = useCallback(async () => {
    fetchCtrlRef.current?.abort()
    const ctrl = new AbortController()
    fetchCtrlRef.current = ctrl
    setLoading(true)
    setFetchError('')
    try {
      const res = await getStreamsPage(
        { page, page_size: pageSize, q, status, engine },
        ctrl.signal,
      )
      if (!ctrl.signal.aborted) {
        setPageData(res)
      }
    } catch (e) {
      if (ctrl.signal.aborted || (e instanceof DOMException && e.name === 'AbortError')) {
        return
      }
      setFetchError(e instanceof Error ? e.message : '加载集群通道失败')
    } finally {
      if (!ctrl.signal.aborted) setLoading(false)
    }
  }, [page, pageSize, q, status, engine])

  useEffect(() => {
    void fetchPage()
    return () => {
      fetchCtrlRef.current?.abort()
    }
  }, [fetchPage, data.streams.length])

  // Clear selection when page or filters change
  useEffect(() => {
    setSelectedIds(new Set())
  }, [page, pageSize, q, status, engine])

  useEffect(() => {
    if (!pageData) return
    const maxPage = Math.max(1, Math.ceil(pageData.total / pageSize))
    if (page > maxPage) setPage(maxPage)
  }, [pageData, page, pageSize])

  const items = pageData?.items ?? []
  const summary = pageData?.summary
  const allPageSelected = items.length > 0 && items.every((s) => selectedIds.has(s.id))

  function toggleSelectAllPage() {
    if (allPageSelected) {
      setSelectedIds(new Set())
    } else {
      setSelectedIds(new Set(items.map((s) => s.id)))
    }
  }

  function toggleSelectOne(id: string) {
    setSelectedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  async function runGlobalBatchAction(action: 'start' | 'stop') {
    const total = summary?.total_streams ?? 0
    const running = summary?.running_streams ?? 0
    const realCount = summary?.realtime_streams ?? data.streams.length
    const simCount = summary?.multiplexed_streams ?? Math.max(0, total - realCount)

    const ok = await confirm({
      title: action === 'stop' ? '确认停止集群全部视频流' : '确认启动集群全部视频流',
      message:
        action === 'stop'
          ? '此操作将一次性停止集群内全部运行中的视频流，包含真实生产摄像头流！确定继续吗？'
          : '此操作将批量启动集群内全部已停止的视频流，包含真实生产摄像头流与模拟压测流，确定继续吗？',
      tone: action === 'stop' ? 'danger' : 'warning',
      impacts: [
        `集群总流数：${total.toLocaleString()} 路（当前运行中 ${running.toLocaleString()} 路）`,
        `真实生产流：${realCount.toLocaleString()} 路（会直接受此操作影响！）`,
        `模拟压测流：${simCount.toLocaleString()} 路`,
      ],
      confirmText: action === 'stop' ? '确认全部停止' : '确认全部启动',
    })
    if (!ok) return

    setActionBusy(action)
    try {
      const r = await batchStreamAction(action)
      await fetchPage()
      refresh()
      notice(
        action === 'start'
          ? `已启动 ${r.affected.toLocaleString()} 路`
          : `已停止 ${r.affected.toLocaleString()} 路`,
        action === 'start' ? 'success' : 'info',
      )
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setActionBusy('')
    }
  }

  async function runSelectedBatchAction(action: 'start' | 'stop') {
    const ids = [...selectedIds]
    if (!ids.length) return
    const selectedItems = items.filter((s) => selectedIds.has(s.id))
    const realSelected = selectedItems.filter((s) => s.persisted !== false).length
    const simSelected = selectedItems.length - realSelected

    const ok = await confirm({
      title: action === 'stop' ? `确认停止所选 ${ids.length} 路视频流` : `确认启动所选 ${ids.length} 路视频流`,
      message:
        realSelected > 0
          ? `所选通道中包含 ${realSelected} 路真实生产流，确定要执行批量${action === 'stop' ? '停止' : '启动'}吗？`
          : `即将批量${action === 'stop' ? '停止' : '启动'} ${ids.length} 路模拟通道，确定继续吗？`,
      tone: action === 'stop' && realSelected > 0 ? 'danger' : 'warning',
      impacts: [
        `受影响通道：${ids.length} 路`,
        realSelected > 0
          ? `包含真实生产流 ${realSelected} 路（会直接影响真实监控分析）`
          : `全部为模拟通道（${simSelected} 路），不影响真实生产流`,
      ],
      confirmText: action === 'stop' ? '确认停止' : '确认启动',
    })
    if (!ok) return

    setActionBusy(action)
    try {
      const r = await batchStreamAction(action, ids)
      setSelectedIds(new Set())
      await fetchPage()
      refresh()
      notice(
        action === 'start'
          ? `已启动 ${r.affected.toLocaleString()} 路`
          : `已停止 ${r.affected.toLocaleString()} 路`,
        action === 'start' ? 'success' : 'info',
      )
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setActionBusy('')
    }
  }

  async function toggleSingleStream(s: Stream) {
    const action: 'start' | 'stop' = s.running ? 'stop' : 'start'
    if (action === 'stop' && s.persisted !== false) {
      const ok = await confirm({
        title: '确认停止真实视频流',
        message: `通道「${s.name}」为真实生产流，停止后将中断实时检测与告警，确定停止吗？`,
        tone: 'danger',
        impacts: [`通道 ID：${s.id}`, '影响真实生产流监控'],
        confirmText: '确认停止',
      })
      if (!ok) return
    }
    setRowBusyId(s.id)
    try {
      await batchStreamAction(action, [s.id])
      await fetchPage()
      refresh()
      notice(action === 'start' ? `已启动 ${s.name}` : `已停止 ${s.name}`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setRowBusyId('')
    }
  }

  return (
    <>
      <section className="surface surface-tight">
        <div className="toolbar" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="row" style={{ flex: 1, gap: 8, flexWrap: 'wrap' }}>
            <SearchInput
              value={q}
              delay={300}
              onChange={(next) => {
                setQ(next)
                setPage(1)
              }}
              placeholder="搜索通道 ID、名称或区域…"
              style={{ flex: '1 1 200px', maxWidth: 320 }}
            />
            <select
              value={status}
              onChange={(e) => {
                setStatus(e.target.value)
                setPage(1)
              }}
              style={{ maxWidth: 120 }}
              aria-label="状态"
            >
              <option value="">全部状态</option>
              <option value="running">运行中</option>
              <option value="stopped">已停止</option>
            </select>
            <select
              value={engine}
              onChange={(e) => {
                setEngine(e.target.value)
                setPage(1)
              }}
              style={{ maxWidth: 155 }}
              aria-label="引擎"
            >
              <option value="">全部引擎</option>
              <option value="onnx">ONNX Runtime</option>
              <option value="ascend_cann">华为昇腾 CANN</option>
              <option value="rknn">瑞芯微 RKNN</option>
              <option value="sophgo">算能 Sophgo</option>
              <option value="cambricon">寒武纪</option>
              <option value="tensorrt">TensorRT</option>
              <option value="plugin">自定义插件</option>
            </select>
          </div>

          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <Badge tone="neutral">
              {(summary?.running_streams ?? 0).toLocaleString()} /{' '}
              {(summary?.total_streams ?? 0).toLocaleString()} 路
              {(summary?.multiplexed_streams ?? 0) > 0
                ? `（模拟 ${(summary?.multiplexed_streams ?? 0).toLocaleString()}）`
                : ''}
            </Badge>
            {(summary?.total_streams ?? 0) > 0 && (
              <>
                <button
                  type="button"
                  className="btn-sm"
                  disabled={actionBusy !== ''}
                  onClick={() => void runGlobalBatchAction('start')}
                >
                  <Play /> {actionBusy === 'start' ? '启动中…' : '全部启动'}
                </button>
                <button
                  type="button"
                  className="btn-sm danger-ghost"
                  disabled={actionBusy !== ''}
                  onClick={() => void runGlobalBatchAction('stop')}
                >
                  <Square /> {actionBusy === 'stop' ? '停止中…' : '全部停止'}
                </button>
              </>
            )}
            <button type="button" className="btn-sm primary" onClick={() => setBatchOpen(true)}>
              <Plus /> 批量模拟接入
            </button>
            <button
              type="button"
              className="icon-btn btn-sm"
              disabled={loading}
              onClick={() => void fetchPage()}
              title="刷新"
            >
              <RefreshCcw className={loading ? 'animate-spin' : ''} />
            </button>
          </div>
        </div>

        {selectedIds.size > 0 && (
          <div className="feed-buffer-bar" style={{ margin: '0 14px 10px' }}>
            <span>已勾选本页 {selectedIds.size} 路通道</span>
            <div className="row" style={{ gap: 6 }}>
              <button
                type="button"
                className="btn-sm"
                disabled={actionBusy !== ''}
                onClick={() => void runSelectedBatchAction('start')}
              >
                <Play /> 批量启动
              </button>
              <button
                type="button"
                className="btn-sm danger-ghost"
                disabled={actionBusy !== ''}
                onClick={() => void runSelectedBatchAction('stop')}
              >
                <Square /> 批量停止
              </button>
              <button
                type="button"
                className="btn-sm ghost"
                onClick={() => setSelectedIds(new Set())}
              >
                取消选择
              </button>
            </div>
          </div>
        )}

        {fetchError && (
          <div className="inline-alert" role="alert" style={{ margin: '0 14px 10px' }}>
            <AlertTriangle />
            <span className="grow">加载通道列表失败：{fetchError}</span>
            <button type="button" className="btn-sm" onClick={() => void fetchPage()}>
              重试
            </button>
          </div>
        )}

        {loading && !items.length ? (
          <Empty title="正在加载集群通道…" />
        ) : items.length ? (
          <div className="table-wrap" style={{ opacity: loading ? 0.65 : 1 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th style={{ width: 34 }}>
                    <input
                      type="checkbox"
                      aria-label="全选本页"
                      checked={allPageSelected}
                      onChange={toggleSelectAllPage}
                    />
                  </th>
                  <th>通道</th>
                  <th>区域</th>
                  <th>引擎</th>
                  <th>节点</th>
                  <th>帧率</th>
                  <th>状态</th>
                  <th style={{ width: 150 }}>操作</th>
                </tr>
              </thead>
              <tbody>
                {items.map((s) => {
                  const isRowBusy = rowBusyId === s.id
                  return (
                    <tr key={s.id}>
                      <td>
                        <input
                          type="checkbox"
                          aria-label={`选择 ${s.name}`}
                          checked={selectedIds.has(s.id)}
                          onChange={() => toggleSelectOne(s.id)}
                        />
                      </td>
                      <td style={{ maxWidth: 320 }}>
                        <div className="row" style={{ gap: 6 }}>
                          <strong
                            style={{
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                            }}
                            title={s.name}
                          >
                            {s.name}
                          </strong>
                          {s.persisted === false && <Badge tone="warning">模拟</Badge>}
                        </div>
                        <div className="row" style={{ gap: 4, marginTop: 2 }}>
                          <span
                            className="mono"
                            style={{
                              fontSize: 11,
                              color: 'var(--muted)',
                              maxWidth: 250,
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                              display: 'inline-block',
                            }}
                            title={`${s.id} · ${s.url}`}
                          >
                            {s.id} · {s.url}
                          </span>
                          <CopyButton text={s.id} label="" title={`复制通道 ID：${s.id}`} />
                          {s.url && (
                            <CopyButton text={s.url} label="" title={`复制流地址：${s.url}`} />
                          )}
                        </div>
                      </td>
                      <td>{s.region ?? '默认'}</td>
                      <td>
                        <Badge tone="info">{ENGINE_LABEL[s.engine ?? 'onnx'] ?? s.engine}</Badge>
                      </td>
                      <td className="mono" style={{ fontSize: 12 }}>
                        {s.node_id ?? '—'}
                      </td>
                      <td>{s.fps} FPS</td>
                      <td>
                        <Badge tone={s.running ? 'success' : 'neutral'}>
                          {s.running ? '运行中' : '已停止'}
                        </Badge>
                      </td>
                      <td>
                        <div className="row" style={{ gap: 4 }}>
                          <button
                            type="button"
                            className={`btn-sm ${s.running ? 'danger-ghost' : 'ghost'}`}
                            disabled={isRowBusy || actionBusy !== ''}
                            onClick={() => void toggleSingleStream(s)}
                          >
                            {isRowBusy ? (
                              <LoaderCircle className="animate-spin" />
                            ) : s.running ? (
                              <Square />
                            ) : (
                              <Play />
                            )}
                            {s.running ? '停止' : '启动'}
                          </button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <Empty title={q || status || engine ? '无匹配的集群通道' : '暂无通道'} />
        )}

        {batchOpen && (
          <Modal
            title="批量模拟接入（压测专用）"
            subtitle="仅生成虚拟压测通道，不会建立真实摄像头拉流"
            close={() => setBatchOpen(false)}
          >
            <Form
              label={`模拟接入 ${batchCount.toLocaleString()} 路`}
              cancel={() => setBatchOpen(false)}
              submit={async () => {
                if (!batchRegion.trim()) throw Error('请输入模拟区域名称')
                const res = await batchCreateStreams({
                  count: batchCount,
                  prefix: 'gb',
                  region: batchRegion.trim(),
                  engine: batchEngine,
                  algorithm_id: data.algorithms[0]?.id ?? 'yolo-industrial',
                  pipeline_id: data.pipelines[0]?.id ?? 'security',
                  auto_start: batchAutoStart,
                  fps: batchFps,
                })
                setBatchOpen(false)
                setPage(1)
                await fetchPage()
                refresh()
                notice(`已模拟接入 ${res.created.toLocaleString()} 路压测通道`, 'success')
              }}
            >
              <div className="inline-alert" role="note">
                <AlertTriangle />
                <span>
                  此功能<strong>仅用于压测模拟</strong>，不会创建真实摄像头连接，也不会影响现有真实生产视频流；压测完成后可在「集群算力」页一键清空模拟流。
                </span>
              </div>
              <div className="pair">
                <label>
                  <span>模拟路数</span>
                  <select
                    value={batchCount}
                    onChange={(e) => setBatchCount(Number(e.target.value))}
                  >
                    <option value={100}>100 路</option>
                    <option value={1000}>1,000 路</option>
                    <option value={10000}>10,000 路</option>
                    <option value={100000}>100,000 路</option>
                  </select>
                </label>
                <label>
                  <span>推理引擎</span>
                  <select value={batchEngine} onChange={(e) => setBatchEngine(e.target.value)}>
                    <option value="ascend_cann">华为昇腾 CANN</option>
                    <option value="rknn">瑞芯微 RKNN</option>
                    <option value="sophgo">算能 Sophgo</option>
                    <option value="cambricon">寒武纪</option>
                    <option value="onnx">ONNX Runtime</option>
                    <option value="tensorrt">TensorRT</option>
                  </select>
                </label>
              </div>
              <div className="pair">
                <label>
                  <span>模拟区域</span>
                  <input
                    value={batchRegion}
                    required
                    onChange={(e) => setBatchRegion(e.target.value)}
                  />
                </label>
                <label>
                  <span>模拟帧率 (FPS, 0.1~30)</span>
                  <NumberInput
                    value={batchFps}
                    onChange={setBatchFps}
                    min={0.1}
                    max={30}
                    step={0.5}
                    fallback={1}
                  />
                </label>
              </div>
              <label className="row" style={{ gap: 8 }}>
                <input
                  type="checkbox"
                  checked={batchAutoStart}
                  onChange={(e) => setBatchAutoStart(e.target.checked)}
                />
                <span>创建后自动启动模拟调度</span>
              </label>
            </Form>
          </Modal>
        )}
      </section>
      <Pagination
        page={page}
        pageSize={pageSize}
        total={pageData?.total ?? 0}
        onPageChange={setPage}
        onPageSizeChange={(nextSize) => {
          setPageSize(nextSize)
          setPage(1)
        }}
        pageSizeOptions={[20, 50, 100, 200]}
        unit="路"
        label="集群通道"
      />
    </>
  )
}

export { getClusterOverview }
