import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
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
  type ReactFlowInstance,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  Download,
  Eye,
  History,
  LayoutGrid,
  Play,
  Plus,
  Redo2,
  Save,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Undo2,
  Upload as UploadIcon,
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
  Drawer,
  Empty,
  Form,
  Json,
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
  durationMs?: number
}

type FlowNode = Node<NodeDisplayData, 'omni'>
type FlowEdge = Edge<{ when?: boolean }>
type Snapshot = { nodes: FlowNode[]; edges: FlowEdge[] }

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

  if (maxPerCol === 1 && maxCol >= 4) {
    const ordered = Array.from(columns.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([, list]) => list[0])
    const colsPerRow = 4
    const COL_GAP = 276
    const ROW_GAP = 160
    ordered.forEach((s, idx) => {
      const row = Math.floor(idx / colsPerRow)
      const col = idx % colsPerRow
      positions.set(s.id, { x: 44 + col * COL_GAP, y: 60 + row * ROW_GAP })
    })
    return positions
  }

  const COL_GAP = 276
  const ROW_GAP = 128
  for (const [col, list] of columns.entries()) {
    const totalH = (list.length - 1) * ROW_GAP
    list.forEach((s, idx) => {
      positions.set(s.id, {
        x: 44 + col * COL_GAP,
        y: 130 + idx * ROW_GAP - totalH / 2,
      })
    })
  }
  return positions
}

function describeStep(step: Step, data: Data): { summary: string; missing: boolean } {
  switch (step.type) {
    case 'input':
      return { summary: '接收文本问题或图像帧', missing: false }
    case 'algorithm': {
      if (!step.algorithm_id) return { summary: '未选择检测算法', missing: true }
      const item = data.algorithms.find((a) => a.id === step.algorithm_id)
      return { summary: item ? item.name : step.algorithm_id, missing: false }
    }
    case 'roi_crop':
      return { summary: '按主目标框裁剪区域', missing: false }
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
      <div className="omni-node-body">
        <span className="omni-node-icon" style={{ background: meta.tint, color: meta.accent }}>
          <Icon />
        </span>
        <div className="omni-node-copy">
          <div className="omni-node-title">
            <span>{meta.label}</span>
            {data.missing && <AlertTriangle style={{ width: 13, height: 13, color: 'var(--warn-dot)' }} />}
            {data.traceState === 'ok' && <CheckCircle2 style={{ width: 13, height: 13, color: 'var(--ok-dot)' }} />}
            {data.durationMs !== undefined && (
              <span className="omni-node-ms">{data.durationMs}ms</span>
            )}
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
      x: step.x ?? 44 + i * 270,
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
  const [inspectorTab, setInspectorTab] = useState<'config' | 'run' | 'runs'>('config')
  const [pendingSwitch, setPendingSwitch] = useState<Pipeline | null>(null)
  const [runResult, setRunResult] = useState<PipelineRunResult>()
  const [runPreview, setRunPreview] = useState<string>()
  const [activeTrace, setActiveTrace] = useState<TraceEntry[] | undefined>()
  const [inspectRun, setInspectRun] = useState<RunRecord>()
  const [past, setPast] = useState<Snapshot[]>([])
  const [future, setFuture] = useState<Snapshot[]>([])

  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNode>(buildNodes(initial, data))
  const [edges, setEdges, onEdgesChange] = useEdgesState<FlowEdge>(buildEdges(initial))

  const rfRef = useRef<ReactFlowInstance<FlowNode, FlowEdge> | null>(null)
  const importRef = useRef<HTMLInputElement>(null)

  const selectedNode = nodes.find((n) => n.selected)
  const selectedStep = selectedNode?.data.step
  const selectedEdge = edges.find((e) => e.selected)
  const currentPipeline = list.find((p) => p.id === id)

  const pushHistory = useCallback(() => {
    setPast((p) => [...p.slice(-24), { nodes, edges }])
    setFuture([])
  }, [nodes, edges])

  const undo = useCallback(() => {
    setPast((p) => {
      if (!p.length) return p
      const prev = p[p.length - 1]
      setFuture((f) => [{ nodes, edges }, ...f.slice(0, 24)])
      setNodes(prev.nodes)
      setEdges(prev.edges)
      setDirty(true)
      return p.slice(0, -1)
    })
  }, [nodes, edges, setEdges, setNodes])

  const redo = useCallback(() => {
    setFuture((f) => {
      if (!f.length) return f
      const next = f[0]
      setPast((p) => [...p.slice(-24), { nodes, edges }])
      setNodes(next.nodes)
      setEdges(next.edges)
      setDirty(true)
      return f.slice(1)
    })
  }, [nodes, edges, setEdges, setNodes])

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
      setPast([])
      setFuture([])
      setDirty(false)
      setActiveTrace(undefined)
      setRunResult(undefined)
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
    pushHistory()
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

  function createStep(type: StepType): Step {
    const newId = 'n' + Date.now().toString(36)
    const step: Step = { id: newId, type }
    if (type === 'algorithm') step.algorithm_id = data.algorithms[0]?.id
    if (type === 'condition') Object.assign(step, { field: 'score', op: 'gte', value: 0.5 })
    if (type === 'kb_retrieve') Object.assign(step, { kb_id: data['knowledge-bases'][0]?.id, top_k: 3 })
    if (type === 'webhook_push')
      Object.assign(step, { webhook_id: data.webhooks[0]?.id, event: 'pipeline.push' })
    if (type === 'llm_reason' || type === 'vlm_analyze') {
      step.model =
        data.models.find((m) => !m.type || ['llm', 'vlm'].includes(m.type))?.id ?? data.models[0]?.id
    }
    return step
  }

  function addNode(type: StepType, position?: { x: number; y: number }, autoLink = true) {
    pushHistory()
    const step = createStep(type)
    const anchor = selectedNode ?? nodes[nodes.length - 1]
    const pos =
      position ??
      (anchor ? { x: anchor.position.x + 272, y: anchor.position.y } : { x: 80, y: 140 })

    const created: FlowNode = {
      id: step.id,
      type: 'omni',
      position: pos,
      selected: true,
      data: { step, ...describeStep(step, data) },
    }

    setNodes((ns) => [...ns.map((n) => ({ ...n, selected: false })), created])
    if (autoLink && anchor && type !== 'input') {
      setEdges((es) => [
        ...es.map((e) => ({ ...e, selected: false })),
        {
          id: `edge_${anchor.id}_${step.id}`,
          source: anchor.id,
          target: step.id,
          data: { when: anchor.data.step.type === 'condition' ? true : undefined },
        },
      ])
    } else {
      setEdges((es) => es.map((e) => ({ ...e, selected: false })))
    }
    setDirty(true)
    setInspectorTab('config')
  }

  function onDragStart(e: DragEvent, type: StepType) {
    e.dataTransfer.setData('application/omni-step', type)
    e.dataTransfer.effectAllowed = 'move'
  }

  function onDrop(e: DragEvent) {
    e.preventDefault()
    const type = e.dataTransfer.getData('application/omni-step') as StepType
    if (!type || !(type in STEP_META)) return
    const pos = rfRef.current?.screenToFlowPosition({ x: e.clientX, y: e.clientY })
    addNode(type, pos, false)
  }

  function handleAutoLayout() {
    pushHistory()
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
    pushHistory()
    if (selectedNode) {
      setNodes((ns) => ns.filter((n) => n.id !== selectedNode.id))
      setEdges((es) => es.filter((e) => e.source !== selectedNode.id && e.target !== selectedNode.id))
      setDirty(true)
    } else if (selectedEdge) {
      setEdges((es) => es.filter((e) => e.id !== selectedEdge.id))
      setDirty(true)
    }
  }

  const saveCurrent = useCallback(async (): Promise<string> => {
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
  }, [edges, id, name, nodes, refresh])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null
      const editing =
        target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
        e.preventDefault()
        saveCurrent()
          .then(() => notice('流程已保存', 'success'))
          .catch((err) => notice(err instanceof Error ? err.message : String(err), 'error'))
      } else if (!editing && (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) redo()
        else undo()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [notice, redo, saveCurrent, undo])

  function exportJson() {
    const payload = {
      name: name.trim() || 'flow',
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
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${id || 'pipeline'}.json`
    a.click()
    URL.revokeObjectURL(url)
    notice('已导出流程 JSON', 'success')
  }

  async function importJson(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    try {
      const parsed = JSON.parse(await file.text()) as Pipeline
      if (!Array.isArray(parsed.nodes) || !Array.isArray(parsed.edges)) {
        throw Error('缺少 nodes 或 edges 数组')
      }
      pushHistory()
      setId('')
      setName(parsed.name || file.name.replace(/\.json$/i, ''))
      setNodes(buildNodes(parsed, data))
      setEdges(buildEdges(parsed))
      setDirty(true)
      setViewKey((v) => v + 1)
      notice('已导入流程，点击保存即可持久化', 'success')
    } catch (err) {
      notice(`导入失败：${err instanceof Error ? err.message : String(err)}`, 'error')
    }
  }

  const traceEntryMap = useMemo(() => {
    const map = new Map<string, TraceEntry>()
    for (const t of activeTrace ?? []) map.set(t.id, t)
    return map
  }, [activeTrace])

  const renderedNodes = useMemo<FlowNode[]>(
    () =>
      nodes.map((n) => {
        const t = traceEntryMap.get(n.id)
        return {
          ...n,
          data: {
            ...n.data,
            ...describeStep(n.data.step, data),
            traceState: t ? (t.condition === false ? 'false' : 'ok') : undefined,
            durationMs: t?.duration_ms,
          },
        }
      }),
    [nodes, data, traceEntryMap],
  )

  const isConditionEdge = (e: FlowEdge) =>
    nodes.find((n) => n.id === e.source)?.data.step.type === 'condition'

  const renderedEdges = useMemo<FlowEdge[]>(
    () =>
      edges.map((e) => {
        const cond = isConditionEdge(e)
        const whenFalse = e.data?.when === false
        const color = cond ? (whenFalse ? '#ff9500' : '#34c759') : '#8e8e93'
        return {
          ...e,
          type: 'smoothstep',
          animated: Boolean(activeTrace && traceEntryMap.has(e.source) && traceEntryMap.has(e.target)),
          label: cond ? (whenFalse ? '否 · 拦截' : '是 · 通过') : undefined,
          labelStyle: cond ? { fill: color, fontWeight: 600, fontSize: 11 } : undefined,
          labelBgStyle: cond ? { fill: 'var(--surface)', fillOpacity: 0.92 } : undefined,
          style: { stroke: color, strokeWidth: e.selected ? 2.4 : 1.7 },
          markerEnd: { type: MarkerType.ArrowClosed, color },
        }
      }),
    [edges, nodes, activeTrace, traceEntryMap],
  )

  const issues = useMemo(() => {
    const msgs: string[] = []
    const inputs = nodes.filter((n) => n.data.step.type === 'input')
    if (inputs.length === 0) msgs.push('缺少「流程入口」节点')
    if (inputs.length > 1) msgs.push('流程只能包含一个入口节点')
    const missing = renderedNodes.filter((n) => n.data.missing)
    if (missing.length) msgs.push(`有 ${missing.length} 个节点尚未绑定算法/模型/知识库/回调`)
    const connected = new Set(edges.flatMap((e) => [e.source, e.target]))
    const orphans = nodes.filter((n) => n.data.step.type !== 'input' && !connected.has(n.id))
    if (orphans.length) msgs.push(`有 ${orphans.length} 个节点未连线接入主流程`)
    return msgs
  }, [nodes, renderedNodes, edges])

  const needsImage = nodes.some((n) =>
    ['algorithm', 'roi_crop', 'vlm_analyze'].includes(n.data.step.type),
  )

  const selectedTrace = selectedNode ? traceEntryMap.get(selectedNode.id) : undefined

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
              style={{ minWidth: 184 }}
            >
              <option value="">＋ 新建空白流程</option>
              <Options items={list} />
            </select>
            <input
              aria-label="流程名称"
              value={name}
              placeholder="输入流程名称"
              style={{ width: 200 }}
              onChange={(e) => {
                setName(e.target.value)
                setDirty(true)
              }}
            />
            {dirty && <Badge tone="warning">未保存</Badge>}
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
            <button
              type="button"
              className="icon-btn btn-sm"
              disabled={!past.length}
              title="撤销 (⌘Z)"
              aria-label="撤销"
              onClick={undo}
            >
              <Undo2 />
            </button>
            <button
              type="button"
              className="icon-btn btn-sm"
              disabled={!future.length}
              title="重做 (⌘⇧Z)"
              aria-label="重做"
              onClick={redo}
            >
              <Redo2 />
            </button>
            <button type="button" className="btn-sm" onClick={handleAutoLayout} title="按拓扑顺序整理">
              <LayoutGrid />
              整理排版
            </button>
            <input
              ref={importRef}
              type="file"
              accept=".json"
              style={{ display: 'none' }}
              onChange={importJson}
            />
            <button
              type="button"
              className="icon-btn btn-sm"
              title="导入流程 JSON"
              aria-label="导入 JSON"
              onClick={() => importRef.current?.click()}
            >
              <UploadIcon />
            </button>
            <button
              type="button"
              className="icon-btn btn-sm"
              title="导出流程 JSON"
              aria-label="导出 JSON"
              onClick={exportJson}
            >
              <Download />
            </button>
            {currentPipeline && (
              <button
                type="button"
                className="icon-btn btn-sm"
                title="复制流程"
                aria-label="复制流程"
                onClick={() => {
                  setId('')
                  setName(name + ' 副本')
                  setDirty(true)
                  notice('已复制为新流程，点击保存即可创建')
                }}
              >
                <Copy />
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
              保存
            </Action>
            <button
              type="button"
              className="btn-sm primary pill"
              onClick={() => setInspectorTab('run')}
            >
              <Play style={{ width: 12, height: 12 }} />
              试跑
            </button>
          </div>
        </div>

        <div className="studio-grid">
          <div className="studio-palette">
            <div>
              <h3>节点组件</h3>
              <small>点击追加或拖入画布</small>
            </div>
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
                      draggable
                      onDragStart={(e) => onDragStart(e, t)}
                      className="palette-item"
                      onClick={() => addNode(t)}
                    >
                      <span className="palette-icon" style={{ background: meta.tint, color: meta.accent }}>
                        <Icon />
                      </span>
                      <strong>{meta.label}</strong>
                      <Plus style={{ marginLeft: 'auto', color: 'var(--tertiary)' }} />
                    </button>
                  )
                })}
              </div>
            ))}
          </div>

          <div
            className="studio-canvas"
            onDragOver={(e) => {
              e.preventDefault()
              e.dataTransfer.dropEffect = 'move'
            }}
            onDrop={onDrop}
          >
            <ReactFlow
              key={viewKey}
              nodes={renderedNodes}
              edges={renderedEdges}
              nodeTypes={nodeTypes}
              onInit={(inst) => {
                rfRef.current = inst
              }}
              onNodesChange={(cs) => {
                onNodesChange(cs)
                if (cs.some((c) => c.type === 'remove' || c.type === 'position')) setDirty(true)
              }}
              onEdgesChange={(cs) => {
                onEdgesChange(cs)
                if (cs.some((c) => c.type === 'remove')) setDirty(true)
              }}
              onConnect={(c) => {
                pushHistory()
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
              <Background variant={BackgroundVariant.Dots} gap={20} size={1.1} color="var(--sep-strong)" />
              <Controls showInteractive={false} />
              <MiniMap
                pannable
                zoomable
                nodeColor={(n) => {
                  const s = (n.data as NodeDisplayData | undefined)?.step
                  return s ? STEP_META[s.type].accent : '#8e8e93'
                }}
              />
            </ReactFlow>
          </div>

          <aside className="studio-inspector">
            <div className="tabs tabs-3" role="tablist">
              <button
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={inspectorTab === 'config'}
                onClick={() => setInspectorTab('config')}
              >
                <SlidersHorizontal />
                属性
              </button>
              <button
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={inspectorTab === 'run'}
                onClick={() => setInspectorTab('run')}
              >
                <Play />
                试跑
              </button>
              <button
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={inspectorTab === 'runs'}
                onClick={() => setInspectorTab('runs')}
              >
                <History />
                记录 ({pipelineRuns.length})
              </button>
            </div>

            {inspectorTab === 'run' ? (
              <div className="stack-sm">
                <Form
                  label={!id || dirty ? '保存并运行' : '运行流程'}
                  submit={async (f) => {
                    setRunResult(undefined)
                    const activeId = !id || dirty ? await saveCurrent() : id
                    const out = await request<PipelineRunResult>('pipelines/' + activeId + '/run', {
                      query: str(f, 'query'),
                      image: await readImage(f),
                    })
                    setRunResult(out)
                    if (out.trace) setActiveTrace(out.trace)
                    refresh()
                    notice('流程执行完成，画布已高亮路径', 'success')
                  }}
                >
                  <label>
                    <span>输入文本</span>
                    <textarea
                      name="query"
                      rows={3}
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
              </div>
            ) : inspectorTab === 'runs' ? (
              <div className="stack-sm">
                {pipelineRuns.length ? (
                  pipelineRuns.map((r) => (
                    <div
                      key={r.id}
                      style={{
                        border: '1px solid var(--sep)',
                        borderRadius: 12,
                        padding: 12,
                        display: 'grid',
                        gap: 6,
                        background: 'var(--surface-2)',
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
                    title="删除节点"
                    aria-label="删除节点"
                    onClick={removeSelection}
                  >
                    <Trash2 />
                  </button>
                </div>

                {selectedTrace && (
                  <div className="result-block">
                    <div className="result-block-head">
                      <strong>本次轨迹产出</strong>
                      {selectedTrace.duration_ms !== undefined && (
                        <Badge tone="success">{selectedTrace.duration_ms} ms</Badge>
                      )}
                    </div>
                    {selectedTrace.output ? (
                      <Json value={selectedTrace.output} />
                    ) : (
                      <small>该节点无增量字段输出</small>
                    )}
                  </div>
                )}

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
                        <option value="confirmed">视觉复核状态 (confirmed)</option>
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
                          <span>规则</span>
                          <select
                            value={selectedStep.op ?? 'gte'}
                            onChange={(e) => patchStep({ op: e.target.value })}
                          >
                            <option value="gte">大于等于 (≥)</option>
                            <option value="eq">等于 (=)</option>
                          </select>
                        </label>
                        <label>
                          <span>阈值</span>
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

                {selectedStep.type === 'input' && <small>作为流程唯一起点，接收输入文本与图像</small>}
                {selectedStep.type === 'roi_crop' && <small>按上游首个检测框坐标自动裁切 ROI 图像</small>}
              </div>
            ) : selectedEdge ? (
              <div className="form-stack">
                <div className="row-between">
                  <h3>连线属性</h3>
                  <button
                    type="button"
                    className="icon-btn danger-ghost btn-sm"
                    title="删除连线"
                    aria-label="删除连线"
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
                        pushHistory()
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
                  <small>顺序连接上游与下游节点</small>
                )}
              </div>
            ) : (
              <div className="stack-sm">
                <div>
                  <h3>流程概况</h3>
                  <small>
                    {nodes.length} 节点 · {edges.length} 连线 · 点击节点可配置参数或查看单步耗时
                  </small>
                </div>
                {issues.length > 0 ? (
                  <div className="warn-banner" style={{ padding: 12 }}>
                    <div className="stack-sm" style={{ gap: 4 }}>
                      {issues.map((msg) => (
                        <span key={msg}>{msg}</span>
                      ))}
                    </div>
                  </div>
                ) : (
                  <Badge tone="success">
                    <CheckCircle2 /> 拓扑校验通过
                  </Badge>
                )}
              </div>
            )}
          </aside>
        </div>
      </section>

      {inspectRun && (
        <Drawer
          title="历史执行详情"
          subtitle={`${inspectRun.id.slice(0, 12)} · ${time(inspectRun.created)}`}
          close={() => setInspectRun(undefined)}
        >
          <RunResultView result={inspectRun.result} error={inspectRun.error} />
        </Drawer>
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
