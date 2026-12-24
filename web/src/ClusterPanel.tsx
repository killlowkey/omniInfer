import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Gauge,
  Layers,
  Play,
  Plus,
  RefreshCcw,
  Search,
  Server,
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
import { Badge, ENGINE_LABEL, Modal, useConsole } from './ui'

export function ClusterScaleManager() {
  const { notice } = useConsole()
  const [overview, setOverview] = useState<ClusterOverview>()
  const [bench, setBench] = useState<ClusterBenchmarkResult>()
  const [targetStreams, setTargetStreams] = useState(100000)
  const [targetNodes, setTargetNodes] = useState(16)
  const [runningBench, setRunningBench] = useState(false)
  const [rebalancing, setRebalancing] = useState(false)
  const [addNodeOpen, setAddNodeOpen] = useState(false)
  const [nodeKind, setNodeKind] = useState('ascend')
  const [nodeZone, setNodeZone] = useState('cn-east-1')
  const [nodeCap, setNodeCap] = useState(10000)

  const loadOverview = useCallback(async () => {
    try {
      setOverview(await getClusterOverview())
    } catch {
      // ignore transient poll errors
    }
  }, [])

  useEffect(() => {
    void loadOverview()
  }, [loadOverview])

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
      await loadOverview()
      notice(
        `已完成 ${res.registered_streams.toLocaleString()} 路并发集群调度验证（吞吐 ${res.schedule_throughput_per_sec.toLocaleString()} 路/秒）`,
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
      await loadOverview()
      notice(
        `集群一致性哈希重平衡完成：处理 ${res.running_streams.toLocaleString()} 路，迁移 ${res.migrated_streams.toLocaleString()} 路（耗时 ${res.elapsed_ms}ms）`,
        'success',
      )
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setRebalancing(false)
    }
  }

  async function onAddNode() {
    try {
      await registerClusterNode({
        device_kind: nodeKind,
        zone: nodeZone,
        max_streams: nodeCap,
      })
      setAddNodeOpen(false)
      await loadOverview()
      notice('已扩容注册集群算力节点', 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    }
  }

  const streamStats = overview?.streams

  return (
    <div className="stack">
      {/* Cluster Hero KPIs */}
      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">
            <span>在线算力节点</span>
            <Server />
          </div>
          <div className="kpi-value">{overview?.online_nodes ?? 0}</div>
          <div className="kpi-sub">
            总容量 {(overview?.total_capacity ?? 0).toLocaleString()} 路并发
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>集群运行中视频流</span>
            <Layers />
          </div>
          <div className="kpi-value">
            {(streamStats?.running_streams ?? 0).toLocaleString()}
          </div>
          <div className="kpi-sub">
            总注册 {(streamStats?.total_streams ?? 0).toLocaleString()} 路 · 64 分片无锁索引
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>集群聚合推理帧率</span>
            <Gauge />
          </div>
          <div className="kpi-value">
            {(streamStats?.aggregate_fps ?? 0).toLocaleString()}
          </div>
          <div className="kpi-sub">FPS · 动态微批 + 时间轮多路复用</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>异构算力分布</span>
            <Cpu />
          </div>
          <div className="kpi-value">{Object.keys(overview?.accelerators ?? {}).length}</div>
          <div className="kpi-sub">
            {Object.entries(overview?.accelerators ?? {})
              .map(([k, v]) => `${k.toUpperCase()}×${v}`)
              .join(' · ') || 'CPU'}
          </div>
        </div>
      </section>

      {/* One-Click 100k+ Cluster Verification Panel */}
      <section className="surface surface-tight">
        <div className="row-between" style={{ gap: 12, flexWrap: 'wrap', marginBottom: 12 }}>
          <div>
            <h2 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
              <Zap size={18} style={{ color: 'var(--accent)' }} />
              10万+ 并发流异构集群压测与弹性调度
            </h2>
            <small style={{ color: 'var(--muted)' }}>
              真实触发 Rust 64 分片注册表 + FNV-1a SplitMix64 一致性哈希环 + 单节点故障漂移重平衡测试
            </small>
          </div>
          <div className="row" style={{ flexWrap: 'wrap' }}>
            <a
              className="button btn-sm ghost"
              href="/metrics"
              target="_blank"
              rel="noreferrer"
            >
              <Activity size={14} /> Prometheus /metrics
            </a>
            <button type="button" className="btn-sm" onClick={() => setAddNodeOpen(true)}>
              <Plus size={14} /> 添加算力节点
            </button>
            <button
              type="button"
              className="btn-sm"
              disabled={rebalancing}
              onClick={() => void onRebalance()}
            >
              <Shuffle size={14} /> {rebalancing ? '重平衡中…' : '弹性重平衡'}
            </button>
          </div>
        </div>

        <div className="row" style={{ gap: 10, flexWrap: 'wrap', marginBottom: bench ? 14 : 0 }}>
          <select
            value={targetStreams}
            onChange={(e) => setTargetStreams(Number(e.target.value))}
            style={{ maxWidth: 200 }}
            aria-label="压测流规模"
          >
            <option value={10000}>10,000 路并发流</option>
            <option value={50000}>50,000 路并发流</option>
            <option value={100000}>100,000 路并发流 (10w+)</option>
            <option value={120000}>120,000 路极限压测</option>
          </select>
          <select
            value={targetNodes}
            onChange={(e) => setTargetNodes(Number(e.target.value))}
            style={{ maxWidth: 220 }}
            aria-label="异构算力节点数"
          >
            <option value={8}>8 节点异构池（昇腾/GPU/边缘）</option>
            <option value={16}>16 节点异构池（推荐）</option>
            <option value={32}>32 节点超大规模池</option>
          </select>
          <button
            type="button"
            className="primary pill btn-sm"
            disabled={runningBench}
            onClick={() => void onBenchmark()}
          >
            <Play size={14} />
            {runningBench ? '正在压测调度…' : `一键压测 ${targetStreams.toLocaleString()} 路`}
          </button>
          {(streamStats?.multiplexed_streams ?? 0) > 0 && (
            <button
              type="button"
              className="btn-sm ghost"
              onClick={async () => {
                await batchStreamAction('clear_cluster')
                setBench(undefined)
                await loadOverview()
                notice('已清理集群压测流（保留本地真实视频流）', 'info')
              }}
            >
              <Trash2 size={14} /> 清空压测流
            </button>
          )}
        </div>

        {bench && (
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
              gap: 10,
              padding: 12,
              borderRadius: 12,
              background: 'var(--surface-2)',
              border: '1px solid var(--sep)',
            }}
          >
            <div>
              <small>调度吞吐</small>
              <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--ok)' }}>
                {bench.schedule_throughput_per_sec.toLocaleString()} 路/s
              </div>
            </div>
            <div>
              <small>哈希路由耗时</small>
              <div style={{ fontSize: 18, fontWeight: 700 }}>{bench.route_ms} ms</div>
            </div>
            <div>
              <small>64 分片写入耗时</small>
              <div style={{ fontSize: 18, fontWeight: 700 }}>{bench.register_ms} ms</div>
            </div>
            <div>
              <small>10万路检索分页</small>
              <div style={{ fontSize: 18, fontWeight: 700 }}>{bench.query_ms} ms</div>
            </div>
            <div>
              <small>单节点故障重平衡</small>
              <div style={{ fontSize: 18, fontWeight: 700 }}>{bench.rebalance_ms} ms</div>
              <small style={{ color: 'var(--muted)' }}>
                仅漂移 {bench.failover_migrated.toLocaleString()} 路
              </small>
            </div>
          </div>
        )}
      </section>

      {/* Heterogeneous Cluster Pool Node Cards */}
      {(overview?.nodes ?? []).some((n) => n.virtual) && (
        <section className="surface surface-tight">
          <div className="row-between" style={{ marginBottom: 12 }}>
            <div>
              <h3 style={{ margin: 0, fontSize: 15 }}>弹性算力池节点分布 ({overview?.nodes.filter((n) => n.virtual).length})</h3>
              <small style={{ color: 'var(--muted)' }}>一致性哈希自动按算力容量加权分片，单节点离线自动毫秒级漂移</small>
            </div>
            <button type="button" className="btn-sm ghost" onClick={() => void loadOverview()}>
              <RefreshCcw size={13} /> 刷新拓扑
            </button>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: 10 }}>
            {(overview?.nodes ?? [])
              .filter((n) => n.virtual)
              .map((n) => {
                const dev = n.devices[0]
                const util = Math.min(100, n.utilization ?? 0)
                return (
                  <div
                    key={n.id}
                    style={{
                      border: '1px solid var(--sep)',
                      borderRadius: 12,
                      padding: 12,
                      background: 'var(--surface-2)',
                    }}
                  >
                    <div className="row-between" style={{ marginBottom: 6 }}>
                      <strong style={{ fontSize: 13 }}>{n.id}</strong>
                      <div className="row" style={{ gap: 4 }}>
                        {dev?.domestic && <Badge tone="warning">国产</Badge>}
                        <Badge tone="success">在线</Badge>
                        <button
                          type="button"
                          className="icon-btn btn-sm"
                          title="模拟节点下线并触发故障漂移"
                          onClick={async () => {
                            const res = await removeClusterNode(n.id)
                            await loadOverview()
                            notice(
                              `节点 ${n.id} 已下线，自动漂移 ${res.migrated.toLocaleString()} 路流至健康节点`,
                              'info',
                            )
                          }}
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 8 }}>
                      {dev?.name ?? 'Accelerator'} · {n.zone ?? 'default'}
                    </div>
                    <div className="row-between" style={{ fontSize: 12, marginBottom: 4 }}>
                      <span>承载流数</span>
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
                )
              })}
          </div>
        </section>
      )}

      {addNodeOpen && (
        <Modal title="扩容注册算力节点" close={() => setAddNodeOpen(false)}>
          <div className="form-stack">
            <label>
              <span>算力芯片 / 国产加速卡类型</span>
              <select value={nodeKind} onChange={(e) => setNodeKind(e.target.value)}>
                <option value="ascend">华为昇腾 Ascend 910B / 310P NPU（国产）</option>
                <option value="cuda">NVIDIA L40S / A100 / T4 GPU</option>
                <option value="sophgo">算能 Sophgo BM1684X TPU（国产）</option>
                <option value="rknn">瑞芯微 RK3588 边缘计算盒（国产）</option>
                <option value="cambricon">寒武纪 MLU370（国产）</option>
                <option value="hygon">海光深算 DCU（国产）</option>
                <option value="musa">摩尔线程 MUSA GPU（国产）</option>
                <option value="metax">沐曦 MACA GPU（国产）</option>
              </select>
            </label>
            <div className="pair">
              <label>
                <span>可用区 / 机房</span>
                <input value={nodeZone} onChange={(e) => setNodeZone(e.target.value)} />
              </label>
              <label>
                <span>最大承载并发流数</span>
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
              <button type="button" className="ghost" onClick={() => setAddNodeOpen(false)}>
                取消
              </button>
              <button type="button" className="primary" onClick={() => void onAddNode()}>
                注册节点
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
  const [q, setQ] = useState('')
  const [status, setStatus] = useState('')
  const [engine, setEngine] = useState('')
  const [batchOpen, setBatchOpen] = useState(false)
  const [batchCount, setBatchCount] = useState(10000)
  const [batchRegion, setBatchRegion] = useState('华东智慧工厂')
  const [batchEngine, setBatchEngine] = useState('ascend_cann')
  const [busy, setBusy] = useState(false)

  const fetchPage = useCallback(async () => {
    try {
      const res = await getStreamsPage({ page, page_size: 20, q, status, engine })
      setPageData(res)
    } catch {
      // ignore
    }
  }, [page, q, status, engine])

  useEffect(() => {
    void fetchPage()
  }, [fetchPage, data.streams.length])

  const summary = pageData?.summary
  const totalPages = Math.max(1, Math.ceil((pageData?.total ?? 0) / 20))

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
      notice(`已批量接入并启动 ${res.created.toLocaleString()} 路视频流`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="surface surface-tight">
      <div className="row-between" style={{ gap: 10, flexWrap: 'wrap', marginBottom: 12 }}>
        <div>
          <h3 style={{ margin: 0, fontSize: 15 }}>
            集群视频流全景检索（共 {(summary?.total_streams ?? 0).toLocaleString()} 路 · 运行中{' '}
            {(summary?.running_streams ?? 0).toLocaleString()} 路 · 聚合 {(summary?.aggregate_fps ?? 0).toLocaleString()} FPS）
          </h3>
          <small style={{ color: 'var(--muted)' }}>
            后端 64 分片毫秒级分页检索，支持 10 万+ 通道批量接入、启停与按算力引擎筛选
          </small>
        </div>
        <div className="row" style={{ flexWrap: 'wrap' }}>
          <button type="button" className="btn-sm primary" onClick={() => setBatchOpen(true)}>
            <Plus size={14} /> 批量接入视频流
          </button>
          {(summary?.total_streams ?? 0) > data.streams.length && (
            <>
              <button
                type="button"
                className="btn-sm"
                onClick={async () => {
                  const r = await batchStreamAction('start')
                  await fetchPage()
                  notice(`已批量启动 ${r.affected.toLocaleString()} 路`, 'success')
                }}
              >
                <Play size={13} /> 全部启动
              </button>
              <button
                type="button"
                className="btn-sm"
                onClick={async () => {
                  const r = await batchStreamAction('stop')
                  await fetchPage()
                  notice(`已批量停止 ${r.affected.toLocaleString()} 路`, 'info')
                }}
              >
                <Square size={13} /> 全部停止
              </button>
            </>
          )}
        </div>
      </div>

      <div className="row" style={{ gap: 8, flexWrap: 'wrap', marginBottom: 12 }}>
        <div className="search-box" style={{ flex: '1 1 220px' }}>
          <Search />
          <input
            type="search"
            value={q}
            onChange={(e) => {
              setQ(e.target.value)
              setPage(1)
            }}
            placeholder="搜索通道 ID、名称、国标地址或区域…"
          />
        </div>
        <select
          value={status}
          onChange={(e) => {
            setStatus(e.target.value)
            setPage(1)
          }}
          style={{ maxWidth: 130 }}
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
          style={{ maxWidth: 170 }}
        >
          <option value="">全部推理引擎</option>
          <option value="onnx">ONNX Runtime</option>
          <option value="ascend_cann">华为昇腾 CANN</option>
          <option value="rknn">瑞芯微 RKNN</option>
          <option value="sophgo">算能 Sophgo</option>
          <option value="cambricon">寒武纪</option>
          <option value="tensorrt">TensorRT</option>
          <option value="plugin">自定义插件</option>
        </select>
        <button type="button" className="btn-sm ghost" onClick={() => void fetchPage()}>
          <RefreshCcw size={13} />
        </button>
      </div>

      <div style={{ overflowX: 'auto' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
          <thead>
            <tr style={{ borderBottom: '1px solid var(--sep)', color: 'var(--muted)', textAlign: 'left' }}>
              <th style={{ padding: '8px 10px' }}>通道名称 / ID</th>
              <th style={{ padding: '8px 10px' }}>区域</th>
              <th style={{ padding: '8px 10px' }}>推理引擎</th>
              <th style={{ padding: '8px 10px' }}>调度节点</th>
              <th style={{ padding: '8px 10px' }}>帧率</th>
              <th style={{ padding: '8px 10px' }}>状态</th>
            </tr>
          </thead>
          <tbody>
            {(pageData?.items ?? []).map((s) => (
              <tr key={s.id} style={{ borderBottom: '1px solid var(--sep)' }}>
                <td style={{ padding: '8px 10px' }}>
                  <strong>{s.name}</strong>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
                    {s.id} · {s.url}
                  </div>
                </td>
                <td style={{ padding: '8px 10px' }}>{s.region ?? '默认'}</td>
                <td style={{ padding: '8px 10px' }}>
                  <Badge tone="info">{ENGINE_LABEL[s.engine ?? 'onnx'] ?? s.engine}</Badge>
                </td>
                <td style={{ padding: '8px 10px' }} className="mono">
                  {s.node_id ?? '—'}
                </td>
                <td style={{ padding: '8px 10px' }}>{s.fps} FPS</td>
                <td style={{ padding: '8px 10px' }}>
                  <Badge tone={s.running ? 'success' : 'neutral'}>
                    {s.running ? '运行中' : '已停止'}
                  </Badge>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="row-between" style={{ marginTop: 12 }}>
        <small style={{ color: 'var(--muted)' }}>
          匹配 {(pageData?.total ?? 0).toLocaleString()} 路 · 第 {page} / {totalPages.toLocaleString()} 页
        </small>
        <div className="row">
          <button
            type="button"
            className="btn-sm"
            disabled={page <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
          >
            <ChevronLeft size={14} /> 上一页
          </button>
          <button
            type="button"
            className="btn-sm"
            disabled={page >= totalPages}
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
          >
            下一页 <ChevronRight size={14} />
          </button>
        </div>
      </div>

      {batchOpen && (
        <Modal title="批量接入集群视频流（支持 GB28181 / RTSP / 10万+ 并发）" close={() => setBatchOpen(false)}>
          <div className="form-stack">
            <div className="pair">
              <label>
                <span>接入路数</span>
                <select value={batchCount} onChange={(e) => setBatchCount(Number(e.target.value))}>
                  <option value={100}>100 路（小型园区）</option>
                  <option value={1000}>1,000 路（中型厂区）</option>
                  <option value={10000}>10,000 路（万路级城市安防）</option>
                  <option value={100000}>100,000 路（10w+ 超大规模集群）</option>
                </select>
              </label>
              <label>
                <span>绑定推理引擎</span>
                <select value={batchEngine} onChange={(e) => setBatchEngine(e.target.value)}>
                  <option value="ascend_cann">华为昇腾 CANN（国产）</option>
                  <option value="rknn">瑞芯微 RKNN（国产）</option>
                  <option value="sophgo">算能 Sophgo（国产）</option>
                  <option value="cambricon">寒武纪 MagicMind（国产）</option>
                  <option value="onnx">ONNX Runtime</option>
                  <option value="tensorrt">NVIDIA TensorRT</option>
                </select>
              </label>
            </div>
            <label>
              <span>所属业务区域</span>
              <input value={batchRegion} onChange={(e) => setBatchRegion(e.target.value)} />
            </label>
            <div className="form-actions">
              <button type="button" className="ghost" onClick={() => setBatchOpen(false)}>
                取消
              </button>
              <button
                type="button"
                className="primary"
                disabled={busy}
                onClick={() => void onBatchImport()}
              >
                {busy ? '正在批量分片接入…' : `立即接入 ${batchCount.toLocaleString()} 路`}
              </button>
            </div>
          </div>
        </Modal>
      )}
    </section>
  )
}
