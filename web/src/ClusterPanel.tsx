import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  Play,
  Plus,
  RefreshCcw,
  Search,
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
  type StreamPageResponse,
} from './api'
import { Badge, ENGINE_LABEL, Empty, Modal, useConsole } from './ui'
import { Pagination, usePagination } from './Pagination'

export function ClusterScaleManager({
  overview,
  onReload,
}: {
  overview?: ClusterOverview
  onReload: () => Promise<void>
}) {
  const { notice } = useConsole()
  const [bench, setBench] = useState<ClusterBenchmarkResult>()
  const [targetStreams, setTargetStreams] = useState(100000)
  const [targetNodes, setTargetNodes] = useState(16)
  const [runningBench, setRunningBench] = useState(false)
  const [rebalancing, setRebalancing] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [addingNode, setAddingNode] = useState(false)
  const [removingNodeId, setRemovingNodeId] = useState('')
  const [addNodeOpen, setAddNodeOpen] = useState(false)
  const [nodeKind, setNodeKind] = useState('ascend')
  const [nodeZone, setNodeZone] = useState('cn-east-1')
  const [nodeCap, setNodeCap] = useState(10000)

  async function onBenchmark() {
    setRunningBench(true)
    try {
      const res = await runClusterBenchmark({
        streams: targetStreams,
        nodes: targetNodes,
        fps: 1.0,
        keep: true,
      })
      setBench(res)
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

  async function onAddNode() {
    setAddingNode(true)
    try {
      await registerClusterNode({
        device_kind: nodeKind,
        zone: nodeZone,
        max_streams: nodeCap,
      })
      setAddNodeOpen(false)
      await onReload()
      notice('已注册模拟算力节点', 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setAddingNode(false)
    }
  }

  async function onClearCluster() {
    setClearing(true)
    try {
      await batchStreamAction('clear_cluster')
      setBench(undefined)
      await onReload()
      notice('已清空模拟压测流', 'info')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setClearing(false)
    }
  }

  async function onRemoveNode(id: string) {
    setRemovingNodeId(id)
    try {
      const res = await removeClusterNode(id)
      await onReload()
      notice(`${id} 已下线，漂移 ${res.migrated.toLocaleString()} 路`, 'info')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setRemovingNodeId('')
    }
  }

  const streamStats = overview?.streams
  const virtualNodes = (overview?.nodes ?? []).filter((n) => n.virtual)
  const pagedVirtualNodes = usePagination(virtualNodes, {
    defaultPageSize: 12,
    pageSizeOptions: [12, 24, 48],
  })
  const realOnlineNodes =
    overview?.real_online_nodes ?? (overview?.nodes ?? []).filter((n) => !n.virtual && n.online).length
  const virtualNodeCount = overview?.virtual_nodes ?? virtualNodes.length
  const simulatedStreams = overview?.simulated_streams ?? streamStats?.multiplexed_streams ?? 0
  const realStreams = overview?.real_streams ?? streamStats?.realtime_streams ?? 0

  return (
    <div className="stack">
      <section className="surface stack-sm">
        <div className="row-between">
          <div className="row" style={{ gap: 8 }}>
            <Zap style={{ color: 'var(--accent)' }} />
            <h2>集群压测与调度</h2>
            <Badge tone="success">真实节点 {realOnlineNodes}</Badge>
            <Badge tone="warning">虚拟节点 {virtualNodeCount}</Badge>
            <Badge tone="neutral">
              真实流 {realStreams.toLocaleString()} · 模拟流 {simulatedStreams.toLocaleString()}
            </Badge>
          </div>
          <div className="row">
            <a className="button btn-sm ghost" href="/metrics" target="_blank" rel="noreferrer">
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

        <div className="row" style={{ gap: 8 }}>
          <select
            value={targetStreams}
            onChange={(e) => setTargetStreams(Number(e.target.value))}
            style={{ maxWidth: 180 }}
            aria-label="流规模"
          >
            <option value={10000}>10,000 路</option>
            <option value={50000}>50,000 路</option>
            <option value={100000}>100,000 路</option>
            <option value={120000}>120,000 路</option>
          </select>
          <select
            value={targetNodes}
            onChange={(e) => setTargetNodes(Number(e.target.value))}
            style={{ maxWidth: 160 }}
            aria-label="节点数"
          >
            <option value={8}>8 节点</option>
            <option value={16}>16 节点</option>
            <option value={32}>32 节点</option>
          </select>
          <button
            type="button"
            className="primary btn-sm"
            disabled={runningBench || clearing}
            onClick={() => void onBenchmark()}
          >
            <Play />
            {runningBench ? '压测中…' : '开始模拟压测'}
          </button>
          {simulatedStreams > 0 && (
            <button
              type="button"
              className="btn-sm ghost"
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
          <div className="surface-head">
            <div className="row" style={{ gap: 8 }}>
              <h2>模拟弹性算力池 ({virtualNodes.length})</h2>
              <Badge tone="warning">虚拟节点</Badge>
            </div>
            <button type="button" className="btn-sm ghost" onClick={() => void onReload()}>
              <RefreshCcw /> 刷新
            </button>
          </div>
          <div className="surface-body">
            <div className="engine-grid">
              {pagedVirtualNodes.pageItems.map((n) => {
                const dev = n.devices[0]
                const util = Math.min(100, n.utilization ?? 0)
                return (
                  <div key={n.id} className="engine-card">
                    <div className="row-between">
                      <strong className="mono" style={{ fontSize: 12.5 }}>{n.id}</strong>
                      <div className="row" style={{ gap: 4 }}>
                        {dev?.domestic && <Badge tone="warning">国产</Badge>}
                        <Badge tone="neutral">虚拟</Badge>
                        <button
                          type="button"
                          className="icon-btn danger-ghost btn-sm"
                          title="模拟下线"
                          aria-label={`下线 ${n.id}`}
                          disabled={removingNodeId === n.id}
                          onClick={() => void onRemoveNode(n.id)}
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
                          {(n.assigned_streams ?? 0).toLocaleString()} / {(n.max_streams ?? 10000).toLocaleString()}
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
          </div>
        </section>
      )}

      {virtualNodes.length > 0 && (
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
        <Modal title="添加算力节点" close={() => setAddNodeOpen(false)}>
          <div className="form-stack">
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
                <span>区域</span>
                <input value={nodeZone} onChange={(e) => setNodeZone(e.target.value)} />
              </label>
              <label>
                <span>容量（路）</span>
                <input
                  type="number"
                  min={100}
                  max={100000}
                  value={nodeCap}
                  onChange={(e) => setNodeCap(Number(e.target.value))}
                />
              </label>
            </div>
            <div className="form-actions">
              <button type="button" disabled={addingNode} onClick={() => setAddNodeOpen(false)}>
                取消
              </button>
              <button
                type="button"
                className="primary"
                disabled={addingNode}
                onClick={() => void onAddNode()}
              >
                {addingNode ? '注册中…' : '注册'}
              </button>
            </div>
          </div>
        </Modal>
      )}
    </div>
  )
}

export function ClusterStreamsExplorer() {
  const { data, notice } = useConsole()
  const [pageData, setPageData] = useState<StreamPageResponse>()
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(20)
  const [q, setQ] = useState('')
  const [status, setStatus] = useState('')
  const [engine, setEngine] = useState('')
  const [batchOpen, setBatchOpen] = useState(false)
  const [batchCount, setBatchCount] = useState(10000)
  const [batchRegion, setBatchRegion] = useState('华东工厂')
  const [batchEngine, setBatchEngine] = useState('ascend_cann')
  const [busy, setBusy] = useState(false)
  const [actionBusy, setActionBusy] = useState<'start' | 'stop' | ''>('')
  const fetchCtrlRef = useRef<AbortController | null>(null)

  const fetchPage = useCallback(async () => {
    fetchCtrlRef.current?.abort()
    const ctrl = new AbortController()
    fetchCtrlRef.current = ctrl
    try {
      const res = await getStreamsPage({ page, page_size: pageSize, q, status, engine }, ctrl.signal)
      if (!ctrl.signal.aborted) setPageData(res)
    } catch {
      // ignore aborted or transient errors
    }
  }, [page, pageSize, q, status, engine])

  useEffect(() => {
    void fetchPage()
    return () => {
      fetchCtrlRef.current?.abort()
    }
  }, [fetchPage, data.streams.length])

  useEffect(() => {
    if (!pageData) return
    const maxPage = Math.max(1, Math.ceil(pageData.total / pageSize))
    if (page > maxPage) setPage(maxPage)
  }, [pageData, page, pageSize])

  async function runBatchAction(action: 'start' | 'stop') {
    setActionBusy(action)
    try {
      const r = await batchStreamAction(action)
      await fetchPage()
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

  const summary = pageData?.summary

  async function onBatchImport() {
    setBusy(true)
    try {
      const res = await batchCreateStreams({
        count: batchCount,
        prefix: 'gb',
        region: batchRegion,
        engine: batchEngine,
        algorithm_id: data.algorithms[0]?.id ?? 'yolo-industrial',
        pipeline_id: data.pipelines[0]?.id ?? 'security',
        auto_start: true,
        fps: 1.0,
      })
      setBatchOpen(false)
      setPage(1)
      await fetchPage()
      notice(`已接入 ${res.created.toLocaleString()} 路`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <section className="surface surface-tight">
      <div className="toolbar">
        <div className="row" style={{ flex: 1 }}>
          <div className="search-box" style={{ flex: '1 1 200px', maxWidth: 320 }}>
            <Search />
            <input
              type="search"
              value={q}
              onChange={(e) => {
                setQ(e.target.value)
                setPage(1)
              }}
              placeholder="搜索通道 ID、名称或区域"
            />
          </div>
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

        <div className="row">
          <Badge tone="neutral">
            {(summary?.running_streams ?? 0).toLocaleString()} / {(summary?.total_streams ?? 0).toLocaleString()} 路
            {(summary?.multiplexed_streams ?? 0) > 0
              ? `（模拟 ${(summary?.multiplexed_streams ?? 0).toLocaleString()}）`
              : ''}
          </Badge>
          {(summary?.total_streams ?? 0) > data.streams.length && (
            <>
              <button
                type="button"
                className="btn-sm"
                disabled={actionBusy !== ''}
                onClick={() => void runBatchAction('start')}
              >
                <Play /> {actionBusy === 'start' ? '启动中…' : '全部启动'}
              </button>
              <button
                type="button"
                className="btn-sm"
                disabled={actionBusy !== ''}
                onClick={() => void runBatchAction('stop')}
              >
                <Square /> {actionBusy === 'stop' ? '停止中…' : '全部停止'}
              </button>
            </>
          )}
          <button type="button" className="btn-sm primary" onClick={() => setBatchOpen(true)}>
            <Plus /> 批量模拟接入
          </button>
          <button type="button" className="icon-btn btn-sm" onClick={() => void fetchPage()} title="刷新">
            <RefreshCcw />
          </button>
        </div>
      </div>

      {(pageData?.items ?? []).length ? (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>通道</th>
                <th>区域</th>
                <th>引擎</th>
                <th>节点</th>
                <th>帧率</th>
                <th>状态</th>
              </tr>
            </thead>
            <tbody>
              {(pageData?.items ?? []).map((s) => (
                <tr key={s.id}>
                  <td>
                    <div className="row" style={{ gap: 6 }}>
                      <strong>{s.name}</strong>
                      {s.persisted === false && <Badge tone="warning">模拟</Badge>}
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
                      {s.id} · {s.url}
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
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Empty title="暂无通道" />
      )}

      {batchOpen && (
        <Modal title="批量接入视频流" close={() => setBatchOpen(false)}>
          <div className="form-stack">
            <div className="pair">
              <label>
                <span>路数</span>
                <select value={batchCount} onChange={(e) => setBatchCount(Number(e.target.value))}>
                  <option value={100}>100 路</option>
                  <option value={1000}>1,000 路</option>
                  <option value={10000}>10,000 路</option>
                  <option value={100000}>100,000 路</option>
                </select>
              </label>
              <label>
                <span>引擎</span>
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
            <label>
              <span>区域</span>
              <input value={batchRegion} onChange={(e) => setBatchRegion(e.target.value)} />
            </label>
            <div className="form-actions">
              <button type="button" onClick={() => setBatchOpen(false)}>
                取消
              </button>
              <button
                type="button"
                className="primary"
                disabled={busy}
                onClick={() => void onBatchImport()}
              >
                {busy ? '接入中…' : `接入 ${batchCount.toLocaleString()} 路`}
              </button>
            </div>
          </div>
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
