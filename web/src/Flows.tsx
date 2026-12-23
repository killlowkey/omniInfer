import { useCallback, useMemo, useState } from 'react'
import {
  ReactFlow,
  Background,
  BackgroundVariant,
  Controls,
  Handle,
  MiniMap,
  MarkerType,
  Position,
  addEdge,
  useEdgesState,
  useNodesState,
  type Edge,
  type Node,
  type NodeProps,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  Eye,
  History,
  LayoutGrid,
  Play,
  Plus,
  Save,
  SlidersHorizontal,
  Sparkles,
  Trash2,
} from 'lucide-react'
import {
  request,
  save,
  type Data,
  type Pipeline,
  type PipelineEdge,
  type PipelineRunResult,
  type RunRecord,
  type Step,
  type StepType,
  type TraceEntry,
} from './api'
import {
  Action,
  Badge,
  Delete,
  Empty,
  Form,
  Modal,
  Options,
  readImage,
  relativeTime,
  RunResultView,
  STEP_META,
  str,
  time,
  Upload,
  useConsole,
} from './ui'

type NodeDisplayData = {
  step: Step
  summary: string
  missing: boolean
  traceState?: 'ok' | 'false'
}

type FlowNode = Node<NodeDisplayData, 'omni'>
type FlowEdge = Edge<{ when?: boolean }>

const PALETTE_GROUPS: { title: string; types: StepType[] }[] = [
  { title: '入口与视觉', types: ['input', 'algorithm', 'roi_crop'] },
  { title: '逻辑分支', types: ['condition'] },
  { title: '知识与大模型', types: ['kb_retrieve', 'vlm_analyze', 'llm_reason'] },
  { title: '业务通知', types: ['webhook_push'] },
]

function computeAutoLayout(steps: Step[], edges: PipelineEdge[]): Map<string, { x: number; y: number }> {
  const indeg = new Map<string, number>()
  const adj = new Map<string, string[]>()
  for (const s of steps) {
    indeg.set(s.id, 0)
    adj.set(s.id, [])
  }
  for (const e of edges) {
    if (adj.has(e.source) && indeg.has(e.target)) {
      adj.get(e.source)!.push(e.target)
      indeg.set(e.target, (indeg.get(e.target) ?? 0) + 1)
    }
  }
  const depth = new Map<string, number>()
  const queue: string[] = []
  for (const s of steps) {
    if ((indeg.get(s.id) ?? 0) === 0) {
      depth.set(s.id, 0)
      queue.push(s.id)
    }
  }
  while (queue.length) {
    const cur = queue.shift()!
    const d = depth.get(cur) ?? 0
    for (const next of adj.get(cur) ?? []) {
      depth.set(next, Math.max(depth.get(next) ?? 0, d + 1))
      const rem = (indeg.get(next) ?? 1) - 1
      indeg.set(next, rem)
      if (rem === 0) queue.push(next)
    }
  }
  for (const s of steps) {
    if (!depth.has(s.id)) depth.set(s.id, 0)
  }

  const columns = new Map<number, Step[]>()
  for (const s of steps) {
    const col = depth.get(s.id) ?? 0
    if (!columns.has(col)) columns.set(col, [])
    columns.get(col)!.push(s)
  }

  const positions = new Map<string, { x: number; y: number }>()
  const maxCol = Math.max(0, ...columns.keys())
  const maxPerCol = Math.max(1, ...Array.from(columns.values(), (list) => list.length))

  // Wrap long linear chains into clean 4-column rows so fitView stays crisp and readable
  if (maxPerCol === 1 && maxCol >= 4) {
    const ordered = Array.from(columns.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([, list]) => list[0])
    const colsPerRow = 4
    const COL_GAP = 270
    const ROW_GAP = 165
    ordered.forEach((s, idx) => {
      const row = Math.floor(idx / colsPerRow)
      const col = idx % colsPerRow
      positions.set(s.id, {
        x: 40 + col * COL_GAP,
        y: 60 + row * ROW_GAP,
      })
    })
    return positions
  }

  const COL_GAP = 270
  const ROW_GAP = 128
  for (const [col, list] of columns.entries()) {
    const totalH = (list.length - 1) * ROW_GAP
    list.forEach((s, idx) => {
      positions.set(s.id, {
        x: 40 + col * COL_GAP,
        y: 120 + idx * ROW_GAP - totalH / 2,
      })
    })
  }
  return positions
}

function describeStep(step: Step, data: Data): { summary: string; missing: boolean } {
  switch (step.type) {
    case 'input':
      return { summary: '接收问题文本或图像帧', missing: false }
    case 'algorithm': {
      if (!step.algorithm_id) return { summary: '未选择检测算法', missing: true }
      const item = data.algorithms.find((a) => a.id === step.algorithm_id)
      return { summary: item ? item.name : step.algorithm_id, missing: false }
    }
    case 'roi_crop':
      return { summary: '裁剪主目标边界框', missing: false }
    case 'condition': {
      if (step.field === 'confirmed') {
        return { summary: `视觉复核 = ${step.value ? '确认异常' : '非异常'}`, missing: false }
      }
      const op = step.op === 'eq' ? '=' : '≥'
      return { summary: `置信度 ${op} ${step.value ?? 0.5}`, missing: false }
    }
    case 'kb_retrieve': {
      if (!step.kb_id) return { summary: '未选择知识库', missing: true }
      const kb = data['knowledge-bases'].find((k) => k.id === step.kb_id)
      return { summary: `${kb ? kb.name : step.kb_id} · Top ${step.top_k ?? 3}`, missing: false }
    }
    case 'vlm_analyze':
    case 'llm_reason': {
      if (!step.model) return { summary: '未选择推理模型', missing: true }
      const m = data.models.find((x) => x.id === step.model)
      return { summary: m ? m.name : step.model, missing: false }
    }
    case 'webhook_push': {
      if (!step.webhook_id) return { summary: '未选择回调通道', missing: true }
      const h = data.webhooks.find((w) => w.id === step.webhook_id)
      return { summary: `${h ? h.name : step.webhook_id} (${step.event ?? 'pipeline.push'})`, missing: false }
    }
  }
}

function OmniNode({ data, selected }: NodeProps<FlowNode>) {
  const meta = STEP_META[data.step.type]
  const Icon = meta.icon
  const cls = [
    'omni-node',
    selected ? 'selected' : '',
    data.missing ? 'warn' : '',
    data.traceState === 'ok' ? 'traced-ok' : '',
    data.traceState === 'false' ? 'traced-false' : '',
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <div className={cls}>
      {data.step.type !== 'input' && <Handle type="target" position={Position.Left} />}
      <div className="omni-node-accent" style={{ background: meta.accent }} />
      <div className="omni-node-body">
        <span className="omni-node-icon" style={{ background: meta.tint, color: meta.accent }}>
          <Icon />
        </span>
        <div className="omni-node-copy">
          <div className="omni-node-title">
            <span>{meta.label}</span>
            {data.missing && <AlertTriangle style={{ width: 13, height: 13, color: '#d97706' }} />}
            {data.traceState === 'ok' && <CheckCircle2 style={{ width: 13, height: 13, color: '#059669' }} />}
          </div>
          <div className={`omni-node-sub ${data.missing ? 'missing' : ''}`}>{data.summary}</div>
        </div>
      </div>
      <Handle type="source" position={Position.Right} />
    </div>
  )
}

const nodeTypes = { omni: OmniNode }

function blankPipeline(): Pipeline {
  return {
    id: '',
    name: '未命名流程',
    nodes: [{ id: 'n_input', type: 'input', x: 60, y: 140 }],
    edges: [],
  }
}

function buildNodes(p: Pipeline, data: Data): FlowNode[] {
  const hasAllCoords = p.nodes.every((s) => typeof s.x === 'number' && typeof s.y === 'number')
  const layout = hasAllCoords ? null : computeAutoLayout(p.nodes, p.edges)
  return p.nodes.map((step, i) => {
    const pos = layout?.get(step.id) ?? {
      x: step.x ?? 40 + i * 260,
      y: step.y ?? 140,
    }
    const info = describeStep(step, data)
    return {
      id: step.id,
      type: 'omni',
      position: pos,
      data: { step, ...info },
    }
  })
}

function buildEdges(p: Pipeline): FlowEdge[] {
  return p.edges.map((e, i) => ({
    id: `edge_${e.source}_${e.target}_${i}`,
    source: e.source,
    target: e.target,
    data: { when: e.when },
  }))
}

export default function Flows() {
  const { data, refresh, notice } = useConsole()
  const list = data.pipelines
  const hashId = location.hash.split('/')[1]
  const initial =
    list.find((p) => p.id === hashId) ??
    list.find((p) => p.id === 'security') ??
    list[0] ??
    blankPipeline()

  const [id, setId] = useState(initial.id)
  const [name, setName] = useState(initial.name)
  const [dirty, setDirty] = useState(false)
  const [viewKey, setViewKey] = useState(0)
  const [inspectorTab, setInspectorTab] = useState<'config' | 'runs'>('config')
  const [pendingSwitch, setPendingSwitch] = useState<Pipeline | null>(null)
  const [runOpen, setRunOpen] = useState(false)
  const [runResult, setRunResult] = useState<PipelineRunResult>()
  const [runPreview, setRunPreview] = useState<string>()
  const [activeTrace, setActiveTrace] = useState<TraceEntry[] | undefined>()
  const [inspectRun, setInspectRun] = useState<RunRecord>()

  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNode>(buildNodes(initial, data))
  const [edges, setEdges, onEdgesChange] = useEdgesState<FlowEdge>(buildEdges(initial))

  const selectedNode = nodes.find((n) => n.selected)
  const selectedStep = selectedNode?.data.step
  const selectedEdge = edges.find((e) => e.selected)
  const currentPipeline = list.find((p) => p.id === id)

  const pipelineRuns = useMemo(
    () =>
      data.runs
        .filter((r) => (r.result?.pipeline_id ?? r.pipeline_id) === id)
        .slice(0, 12),
    [data.runs, id],
  )

  const applyPipeline = useCallback(
    (p: Pipeline) => {
      setId(p.id)
      setName(p.name)
      setNodes(buildNodes(p, data))
      setEdges(buildEdges(p))
      setDirty(false)
      setActiveTrace(undefined)
      setViewKey((v) => v + 1)
    },
    [data, setEdges, setNodes],
  )

  function requestLoad(p: Pipeline) {
    if (dirty) {
      setPendingSwitch(p)
      return
    }
    applyPipeline(p)
  }

  function patchStep(fields: Partial<Step>) {
    if (!selectedNode) return
    setDirty(true)
    setNodes((ns) =>
      ns.map((n) => {
        if (n.id !== selectedNode.id) return n
        const updated = { ...n.data.step, ...fields }
        return {
          ...n,
          data: { ...n.data, step: updated, ...describeStep(updated, data) },
        }
      }),
    )
  }

  function addNode(type: StepType) {
    const newId = 'n' + Date.now().toString(36)
    const step: Step = { id: newId, type }
    if (type === 'algorithm') step.algorithm_id = data.algorithms[0]?.id
    if (type === 'condition') Object.assign(step, { field: 'score', op: 'gte', value: 0.5 })
    if (type === 'kb_retrieve') Object.assign(step, { kb_id: data['knowledge-bases'][0]?.id, top_k: 3 })
    if (type === 'webhook_push')
      Object.assign(step, { webhook_id: data.webhooks[0]?.id, event: 'pipeline.push' })
    if (type === 'llm_reason' || type === 'vlm_analyze') {
      step.model = data.models.find((m) => !m.type || ['llm', 'vlm'].includes(m.type))?.id ?? data.models[0]?.id
    }

    const anchor = selectedNode ?? nodes[nodes.length - 1]
    const pos = anchor
      ? { x: anchor.position.x + 265, y: anchor.position.y }
      : { x: 80, y: 140 }

    const created: FlowNode = {
      id: newId,
      type: 'omni',
      position: pos,
      selected: true,
      data: { step, ...describeStep(step, data) },
    }

    setNodes((ns) => [...ns.map((n) => ({ ...n, selected: false })), created])
    if (anchor && type !== 'input') {
      setEdges((es) => [
        ...es.map((e) => ({ ...e, selected: false })),
        {
          id: `edge_${anchor.id}_${newId}`,
          source: anchor.id,
          target: newId,
          data: { when: anchor.data.step.type === 'condition' ? true : undefined },
        },
      ])
    } else {
      setEdges((es) => es.map((e) => ({ ...e, selected: false })))
    }
    setDirty(true)
    setInspectorTab('config')
  }

  function handleAutoLayout() {
    const steps = nodes.map((n) => n.data.step)
    const links: PipelineEdge[] = edges.map((e) => ({
      source: e.source,
      target: e.target,
      when: e.data?.when,
    }))
    const posMap = computeAutoLayout(steps, links)
    setNodes((ns) =>
      ns.map((n) => ({
        ...n,
        position: posMap.get(n.id) ?? n.position,
      })),
    )
    setDirty(true)
    setViewKey((v) => v + 1)
    notice('已按拓扑层级重新排版', 'success')
  }

  function removeSelection() {
    if (selectedNode) {
      setNodes((ns) => ns.filter((n) => n.id !== selectedNode.id))
      setEdges((es) => es.filter((e) => e.source !== selectedNode.id && e.target !== selectedNode.id))
      setDirty(true)
    } else if (selectedEdge) {
      setEdges((es) => es.filter((e) => e.id !== selectedEdge.id))
      setDirty(true)
    }
  }

  async function saveCurrent(): Promise<string> {
    if (!name.trim()) throw Error('请输入流程名称')
    const saved = await save('pipelines', {
      id: id || undefined,
      name: name.trim(),
      nodes: nodes.map((n) => ({
        ...n.data.step,
        x: Math.round(n.position.x),
        y: Math.round(n.position.y),
      })),
      edges: edges.map((e) => ({
        source: e.source,
        target: e.target,
        when: e.data?.when,
      })),
    })
    setId(saved.id)
    setDirty(false)
    refresh()
    return saved.id
  }

  const traceMap = useMemo(() => {
    const map = new Map<string, 'ok' | 'false'>()
    for (const t of activeTrace ?? []) {
      map.set(t.id, t.condition === false ? 'false' : 'ok')
    }
    return map
  }, [activeTrace])

  const renderedNodes = useMemo(
    () =>
      nodes.map((n) => ({
        ...n,
        data: {
          ...n.data,
          ...describeStep(n.data.step, data),
          traceState: traceMap.get(n.id),
        },
      })),
    [nodes, data, traceMap],
  )

  const isConditionEdge = (e: FlowEdge) =>
    nodes.find((n) => n.id === e.source)?.data.step.type === 'condition'

  const renderedEdges = useMemo(
    () =>
      edges.map((e) => {
        const cond = isConditionEdge(e)
        const whenFalse = e.data?.when === false
        const color = cond ? (whenFalse ? '#d97706' : '#059669') : '#64748b'
        return {
          ...e,
          type: 'smoothstep',
          animated: Boolean(activeTrace && traceMap.has(e.source) && traceMap.has(e.target)),
          label: cond ? (whenFalse ? '否 · 拦截' : '是 · 通过') : undefined,
          labelStyle: cond ? { fill: color, fontWeight: 600, fontSize: 11 } : undefined,
          labelBgStyle: cond ? { fill: '#ffffff', fillOpacity: 0.92 } : undefined,
          style: { stroke: color, strokeWidth: e.selected ? 2.4 : 1.8 },
          markerEnd: { type: MarkerType.ArrowClosed, color },
        }
      }),
    [edges, nodes, activeTrace, traceMap],
  )

  // Validation diagnostics
  const issues = useMemo(() => {
    const msgs: string[] = []
    if (!nodes.some((n) => n.data.step.type === 'input')) {
      msgs.push('缺少「流程入口」节点，建议添加一个入口节点')
    }
    const missing = renderedNodes.filter((n) => n.data.missing)
    if (missing.length) {
      msgs.push(`有 ${missing.length} 个节点尚未绑定算法/模型/知识库/回调`)
    }
    return msgs
  }, [nodes, renderedNodes])

  const needsImage = nodes.some((n) =>
    ['algorithm', 'roi_crop', 'vlm_analyze'].includes(n.data.step.type),
  )

  return (
    <div className="stack">
      <section className="studio-shell">
        <div className="studio-bar">
          <div className="row" style={{ flex: 1 }}>
            <select
              aria-label="切换推理流程"
              value={id}
              onChange={(e) => {
                const target = list.find((p) => p.id === e.target.value) ?? blankPipeline()
                requestLoad(target)
              }}
              style={{ minWidth: 190 }}
            >
              <option value="">＋ 新建空白流程</option>
              <Options items={list} />
            </select>
            <input
              aria-label="流程名称"
              value={name}
              placeholder="输入流程名称"
              style={{ width: 210 }}
              onChange={(e) => {
                setName(e.target.value)
                setDirty(true)
              }}
            />
            {dirty && <Badge tone="warning">未保存修改</Badge>}
            {activeTrace && (
              <button
                type="button"
                className="btn-sm ghost"
                onClick={() => setActiveTrace(undefined)}
              >
                清除轨迹高亮
              </button>
            )}
          </div>

          <div className="row">
            <button type="button" className="btn-sm" onClick={handleAutoLayout} title="按拓扑顺序自动整理画布">
              <LayoutGrid />
              自动排版
            </button>
            {currentPipeline && (
              <button
                type="button"
                className="btn-sm"
                onClick={() => {
                  setId('')
                  setName(name + ' 副本')
                  setDirty(true)
                  notice('已复制为新流程，点击保存即可创建')
                }}
              >
                <Copy />
                复制
              </button>
            )}
            {currentPipeline && (
              <Delete
                kind="pipelines"
                item={currentPipeline}
                done={() => applyPipeline(list.find((p) => p.id !== currentPipeline.id) ?? blankPipeline())}
              />
            )}
            <Action
              size="sm"
              run={async () => {
                await saveCurrent()
                notice('流程已保存', 'success')
              }}
            >
              <Save />
              {dirty ? '保存修改' : '保存'}
            </Action>
            <Action
              size="sm"
              variant="primary"
              run={async () => {
                if (!id || dirty) {
                  await saveCurrent()
                  notice('已自动保存，准备运行流程', 'info')
                }
                setRunResult(undefined)
                setRunOpen(true)
              }}
            >
              <Play />
              {!id || dirty ? '保存并试跑' : '试跑流程'}
            </Action>
          </div>
        </div>

        <div className="studio-grid">
          <div className="studio-palette">
            <h3>节点组件</h3>
            {PALETTE_GROUPS.map((g) => (
              <div key={g.title}>
                <div className="palette-group-label">{g.title}</div>
                {g.types.map((t) => {
                  const meta = STEP_META[t]
                  const Icon = meta.icon
                  return (
                    <button
                      type="button"
                      key={t}
                      className="palette-item"
                      onClick={() => addNode(t)}
                    >
                      <span className="palette-icon" style={{ background: meta.tint, color: meta.accent }}>
                        <Icon />
                      </span>
                      <strong>{meta.label}</strong>
                      <Plus style={{ marginLeft: 'auto', color: '#94a3b8' }} />
                    </button>
                  )
                })}
              </div>
            ))}
          </div>

          <div className="studio-canvas">
            <ReactFlow
              key={viewKey}
              nodes={renderedNodes}
              edges={renderedEdges}
              nodeTypes={nodeTypes}
              onNodesChange={(cs) => {
                onNodesChange(cs)
                if (cs.some((c) => c.type === 'remove' || c.type === 'position')) setDirty(true)
              }}
              onEdgesChange={(cs) => {
                onEdgesChange(cs)
                if (cs.some((c) => c.type === 'remove')) setDirty(true)
              }}
              onConnect={(c) => {
                const sourceNode = nodes.find((n) => n.id === c.source)
                const isCond = sourceNode?.data.step.type === 'condition'
                setEdges((es) =>
                  addEdge(
                    {
                      ...c,
                      data: isCond ? { when: true } : undefined,
                    },
                    es,
                  ),
                )
                setDirty(true)
              }}
              fitView
              fitViewOptions={{ padding: 0.18, maxZoom: 1.05 }}
              deleteKeyCode={['Backspace', 'Delete']}
            >
              <Background variant={BackgroundVariant.Dots} gap={18} size={1.2} color="#cbd5e1" />
              <Controls showInteractive={false} />
              <MiniMap
                pannable
                zoomable
                nodeColor={(n) => {
                  const s = (n.data as NodeDisplayData | undefined)?.step
                  return s ? STEP_META[s.type].accent : '#94a3b8'
                }}
              />
            </ReactFlow>
          </div>

          <aside className="studio-inspector">
            <div className="tabs" role="tablist">
              <button
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={inspectorTab === 'config'}
                onClick={() => setInspectorTab('config')}
              >
                <SlidersHorizontal />
                属性配置
              </button>
              <button
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={inspectorTab === 'runs'}
                onClick={() => setInspectorTab('runs')}
              >
                <History />
                运行记录 ({pipelineRuns.length})
              </button>
            </div>

            {inspectorTab === 'runs' ? (
              <div className="stack-sm">
                {pipelineRuns.length ? (
                  pipelineRuns.map((r) => (
                    <div
                      key={r.id}
                      style={{
                        border: '1px solid var(--line)',
                        borderRadius: 8,
                        padding: 10,
                        display: 'grid',
                        gap: 6,
                      }}
                    >
                      <div className="row-between">
                        {r.error ? (
                          <Badge tone="danger">失败</Badge>
                        ) : r.result?.filtered ? (
                          <Badge tone="neutral">已过滤</Badge>
                        ) : r.result?.confirmed ? (
                          <Badge tone="danger">确认告警</Badge>
                        ) : (
                          <Badge tone="success">完成</Badge>
                        )}
                        <small>{relativeTime(r.created)}</small>
                      </div>
                      <small style={{ color: 'var(--ink-2)' }}>
                        {r.error ??
                          r.result?.answer?.slice(0, 72) ??
                          r.result?.description?.slice(0, 72) ??
                          `已执行 ${r.result?.trace?.length ?? 0} 步`}
                      </small>
                      <div className="row">
                        {r.result?.trace && (
                          <button
                            type="button"
                            className="btn-sm"
                            onClick={() => {
                              setActiveTrace(r.result?.trace)
                              notice('已在画布高亮该次执行路径')
                            }}
                          >
                            <Sparkles />
                            高亮轨迹
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={() => setInspectRun(r)}
                        >
                          <Eye />
                          详情
                        </button>
                      </div>
                    </div>
                  ))
                ) : (
                  <Empty description="暂无运行记录" />
                )}
              </div>
            ) : selectedStep ? (
              <div className="form-stack">
                <div className="row-between">
                  <div className="row" style={{ gap: 8 }}>
                    <span
                      className="palette-icon"
                      style={{
                        background: STEP_META[selectedStep.type].tint,
                        color: STEP_META[selectedStep.type].accent,
                      }}
                    >
                      {(() => {
                        const Icon = STEP_META[selectedStep.type].icon
                        return <Icon />
                      })()}
                    </span>
                    <div>
                      <h3>{STEP_META[selectedStep.type].label}</h3>
                      <small className="mono">{selectedStep.id}</small>
                    </div>
                  </div>
                  <button
                    type="button"
                    className="icon-btn danger-ghost btn-sm"
                    title="删除该节点"
                    aria-label="删除该节点"
                    onClick={removeSelection}
                  >
                    <Trash2 />
                  </button>
                </div>

                {selectedStep.type === 'algorithm' && (
                  <label>
                    <span>检测算法</span>
                    <select
                      value={selectedStep.algorithm_id ?? ''}
                      onChange={(e) => patchStep({ algorithm_id: e.target.value })}
                    >
                      <option value="">请选择算法</option>
                      <Options items={data.algorithms} />
                    </select>
                  </label>
                )}

                {selectedStep.type === 'condition' && (
                  <>
                    <label>
                      <span>判断依据</span>
                      <select
                        value={selectedStep.field ?? 'score'}
                        onChange={(e) =>
                          patchStep(
                            e.target.value === 'score'
                              ? { field: 'score', op: 'gte', value: 0.5 }
                              : { field: 'confirmed', op: 'eq', value: true },
                          )
                        }
                      >
                        <option value="score">算法最高置信度 (score)</option>
                        <option value="confirmed">视觉复核确认状态 (confirmed)</option>
                      </select>
                    </label>
                    {selectedStep.field === 'confirmed' ? (
                      <label>
                        <span>期望结论</span>
                        <select
                          value={String(selectedStep.value ?? true)}
                          onChange={(e) => patchStep({ value: e.target.value === 'true' })}
                        >
                          <option value="true">确认存在异常 (true)</option>
                          <option value="false">未发现异常 (false)</option>
                        </select>
                      </label>
                    ) : (
                      <div className="pair">
                        <label>
                          <span>比较规则</span>
                          <select
                            value={selectedStep.op ?? 'gte'}
                            onChange={(e) => patchStep({ op: e.target.value })}
                          >
                            <option value="gte">大于等于 (≥)</option>
                            <option value="eq">等于 (=)</option>
                          </select>
                        </label>
                        <label>
                          <span>置信度阈值</span>
                          <input
                            type="number"
                            min="0"
                            max="1"
                            step="0.01"
                            value={Number(selectedStep.value ?? 0.5)}
                            onChange={(e) => patchStep({ value: Number(e.target.value) })}
                          />
                        </label>
                      </div>
                    )}
                  </>
                )}

                {selectedStep.type === 'kb_retrieve' && (
                  <>
                    <label>
                      <span>目标知识库</span>
                      <select
                        value={selectedStep.kb_id ?? ''}
                        onChange={(e) => patchStep({ kb_id: e.target.value })}
                      >
                        <option value="">请选择知识库</option>
                        <Options items={data['knowledge-bases']} />
                      </select>
                    </label>
                    <label>
                      <span>召回片段数 (Top-K)</span>
                      <input
                        type="number"
                        min="1"
                        max="20"
                        value={selectedStep.top_k ?? 3}
                        onChange={(e) => patchStep({ top_k: Number(e.target.value) })}
                      />
                    </label>
                  </>
                )}

                {selectedStep.type === 'webhook_push' && (
                  <>
                    <label>
                      <span>回调通道</span>
                      <select
                        value={selectedStep.webhook_id ?? ''}
                        onChange={(e) => patchStep({ webhook_id: e.target.value })}
                      >
                        <option value="">请选择 Webhook</option>
                        <Options items={data.webhooks} />
                      </select>
                    </label>
                    <label>
                      <span>事件标识</span>
                      <input
                        value={selectedStep.event ?? 'pipeline.push'}
                        onChange={(e) => patchStep({ event: e.target.value })}
                        placeholder="pipeline.push"
                      />
                    </label>
                  </>
                )}

                {(selectedStep.type === 'llm_reason' || selectedStep.type === 'vlm_analyze') && (
                  <>
                    <label>
                      <span>调用模型</span>
                      <select
                        value={selectedStep.model ?? ''}
                        onChange={(e) => patchStep({ model: e.target.value })}
                      >
                        <option value="">请选择模型</option>
                        <Options
                          items={data.models.filter((m) => !m.type || ['llm', 'vlm'].includes(m.type))}
                        />
                      </select>
                    </label>
                    <label>
                      <span>系统提示词</span>
                      <textarea
                        rows={5}
                        value={selectedStep.prompt ?? ''}
                        placeholder={
                          selectedStep.type === 'vlm_analyze'
                            ? '复核异常，返回 JSON，包含 confirmed 布尔值和 description 描述。'
                            : '依据检索的制度与检测结果回答，注明来源。'
                        }
                        onChange={(e) => patchStep({ prompt: e.target.value || undefined })}
                      />
                    </label>
                  </>
                )}

                {selectedStep.type === 'input' && <small>无额外参数</small>}
                {selectedStep.type === 'roi_crop' && <small>按检测结果自动裁剪</small>}
              </div>
            ) : selectedEdge ? (
              <div className="form-stack">
                <div className="row-between">
                  <h3>连线属性</h3>
                  <button
                    type="button"
                    className="icon-btn danger-ghost btn-sm"
                    title="删除该连线"
                    aria-label="删除该连线"
                    onClick={removeSelection}
                  >
                    <Trash2 />
                  </button>
                </div>
                {isConditionEdge(selectedEdge) ? (
                  <label>
                    <span>分支条件</span>
                    <select
                      value={String(selectedEdge.data?.when ?? true)}
                      onChange={(e) => {
                        const val = e.target.value === 'true'
                        setEdges((es) =>
                          es.map((x) => (x.id === selectedEdge.id ? { ...x, data: { when: val } } : x)),
                        )
                        setDirty(true)
                      }}
                    >
                      <option value="true">是 · 通过</option>
                      <option value="false">否 · 拦截</option>
                    </select>
                  </label>
                ) : (
                  <small>顺序连线</small>
                )}
              </div>
            ) : (
              <div className="stack-sm">
                <div>
                  <h3>流程概况</h3>
                  <small>
                    {nodes.length} 节点 · {edges.length} 连线
                  </small>
                </div>
                {issues.length > 0 && (
                  <div className="warn-banner" style={{ padding: 12 }}>
                    <div className="stack-sm" style={{ gap: 4 }}>
                      {issues.map((msg) => (
                        <span key={msg}>{msg}</span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </aside>
        </div>
      </section>

      {runOpen && (
        <Modal title={`试跑 · ${name}`} size="lg" close={() => setRunOpen(false)}>
          <Form
            label="开始执行"
            cancel={() => setRunOpen(false)}
            submit={async (f) => {
              setRunResult(undefined)
              const out = await request<PipelineRunResult>('pipelines/' + id + '/run', {
                query: str(f, 'query'),
                image: await readImage(f),
              })
              setRunResult(out)
              if (out.trace) setActiveTrace(out.trace)
              refresh()
              notice('运行完成', 'success')
            }}
          >
            <label>
              <span>输入内容</span>
              <textarea
                name="query"
                defaultValue={
                  id === 'quality'
                    ? '产线检测到表面缺陷，应如何分级处理？'
                    : id === 'qa'
                      ? '发现烟火或人员入侵后如何按规范处置？'
                      : '监控区域疑似人员入侵，请复核并给出处置建议。'
                }
              />
            </label>
            {needsImage && <Upload label="输入图片" onPreview={setRunPreview} />}
          </Form>
          {runResult && <RunResultView result={runResult} previewUrl={runPreview} />}
        </Modal>
      )}

      {inspectRun && (
        <Modal
          title="历史执行详情"
          subtitle={`运行 ID: ${inspectRun.id} · ${time(inspectRun.created)}`}
          size="lg"
          close={() => setInspectRun(undefined)}
        >
          <RunResultView result={inspectRun.result} error={inspectRun.error} />
        </Modal>
      )}

      {pendingSwitch && (
        <Modal title="放弃未保存修改？" size="sm" close={() => setPendingSwitch(null)}>
          <p className="confirm-text">切换到「{pendingSwitch.name}」将丢失当前未保存修改。</p>
          <div className="form-actions">
            <button type="button" onClick={() => setPendingSwitch(null)}>
              继续编辑
            </button>
            <button
              type="button"
              className="danger"
              onClick={() => {
                const target = pendingSwitch
                setPendingSwitch(null)
                applyPipeline(target)
              }}
            >
              放弃并切换
            </button>
          </div>
        </Modal>
      )}
    </div>
  )
}
