import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from 'react'
import {
  ReactFlow,
  Background,
  BackgroundVariant,
  BaseEdge,
  EdgeLabelRenderer,
  Handle,
  MiniMap,
  MarkerType,
  Panel,
  Position,
  addEdge,
  getSmoothStepPath,
  useEdgesState,
  useNodesState,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
  type ReactFlowInstance,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import {
  AlertCircle,
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  Copy,
  CopyPlus,
  Download,
  Eye,
  History,
  LayoutGrid,
  LoaderCircle,
  Maximize2,
  MoreHorizontal,
  Play,
  Plus,
  Redo2,
  RotateCcw,
  Save,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Undo2,
  Upload as UploadIcon,
  Wand2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import {
  fetchSampleAsBase64,
  getSampleManifest,
  isExplicitVisionModel,
  modelSupportsVision,
  remove,
  request,
  save,
  type Data,
  type Pipeline,
  type PipelineEdge,
  type PipelineRunResult,
  type RunRecord,
  type SampleImage,
  type Step,
  type StepType,
  type TraceEntry,
} from './api'
import {
  Badge,
  Drawer,
  DropdownMenu,
  Empty,
  hasOpenOverlay,
  Json,
  MediaDropzone,
  NumberInput,
  Options,
  relativeTime,
  RunResultView,
  STEP_META,
  time,
  useConsole,
} from './ui'

type NodeDisplayData = {
  step: Step
  summary: string
  missing: boolean
  traceState?: 'ok' | 'false'
  durationMs?: number
}

type FlowEdgeData = {
  when?: boolean
  isCondition?: boolean
  onToggleWhen?: (edgeId: string) => void
}

type FlowNode = Node<NodeDisplayData, 'omni'>
type FlowEdge = Edge<FlowEdgeData>
type Snapshot = { name: string; nodes: FlowNode[]; edges: FlowEdge[] }

type ValidationIssue = {
  id: string
  severity: 'error' | 'warning'
  message: string
  nodeId?: string
}

type StoredDraft = {
  id: string
  name: string
  nodes: Step[]
  edges: PipelineEdge[]
  savedAt: number
}

const DRAFT_PREFIX = 'omni-flow-draft:'
const IS_MAC =
  typeof navigator !== 'undefined' &&
  /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent)
const UNDO_HINT = IS_MAC ? '⌘Z' : 'Ctrl+Z'
const REDO_HINT = IS_MAC ? '⌘⇧Z / ⌘Y' : 'Ctrl+Shift+Z / Ctrl+Y'
const SAVE_HINT = IS_MAC ? '⌘S' : 'Ctrl+S'
const CLONE_HINT = IS_MAC ? '⌘D' : 'Ctrl+D'

const PALETTE_GROUPS: { title: string; types: StepType[] }[] = [
  { title: '入口与视觉', types: ['input', 'algorithm', 'roi_crop'] },
  { title: '逻辑', types: ['condition'] },
  { title: '知识与模型', types: ['kb_retrieve', 'vlm_analyze', 'llm_reason'] },
  { title: '输出', types: ['webhook_push'] },
]

type ConditionOpOption = { value: string; label: string }

const CONDITION_FIELD_CONFIG: Record<
  string,
  {
    label: string
    kind: 'number' | 'boolean' | 'detections' | 'text'
    ops: ConditionOpOption[]
    defaultOp: string
    defaultValue: boolean | number | string | number[]
    min?: number
    max?: number
    step?: number
  }
> = {
  score: {
    label: '小模型置信度 (score)',
    kind: 'number',
    ops: [
      { value: 'gte', label: '≥ (大于等于)' },
      { value: 'gt', label: '> (大于)' },
      { value: 'lte', label: '≤ (小于等于)' },
      { value: 'lt', label: '< (小于)' },
      { value: 'eq', label: '= (等于)' },
      { value: 'ne', label: '≠ (不等于)' },
      { value: 'between', label: '∈ 灰区区间 [低, 高)' },
    ],
    defaultOp: 'gte',
    defaultValue: 0.5,
    min: 0,
    max: 1,
    step: 0.05,
  },
  max_dwell_sec: {
    label: '最长停留时长 (max_dwell_sec)',
    kind: 'number',
    ops: [
      { value: 'gte', label: '≥ (大于等于)' },
      { value: 'gt', label: '> (大于)' },
      { value: 'lte', label: '≤ (小于等于)' },
      { value: 'lt', label: '< (小于)' },
      { value: 'eq', label: '= (等于)' },
      { value: 'ne', label: '≠ (不等于)' },
      { value: 'between', label: '∈ 时长区间 [低, 高)' },
    ],
    defaultOp: 'gte',
    defaultValue: 5,
    min: 0,
    step: 1,
  },
  confirmed: {
    label: 'VLM 复核状态 (confirmed)',
    kind: 'boolean',
    ops: [
      { value: 'eq', label: '= (等于)' },
      { value: 'ne', label: '≠ (不等于)' },
    ],
    defaultOp: 'eq',
    defaultValue: true,
  },
  detections: {
    label: '检测目标列表 (detections)',
    kind: 'detections',
    ops: [
      { value: 'len_gte', label: '目标数量 ≥' },
      { value: 'contains', label: '包含指定类别' },
    ],
    defaultOp: 'len_gte',
    defaultValue: 1,
  },
  description: {
    label: 'VLM 描述文本 (description)',
    kind: 'text',
    ops: [
      { value: 'contains', label: '包含关键词' },
      { value: 'eq', label: '= (完全等于)' },
      { value: 'ne', label: '≠ (不等于)' },
    ],
    defaultOp: 'contains',
    defaultValue: '异常',
  },
}

const VLM_PROMPT_TEMPLATES: { label: string; prompt: string }[] = [
  {
    label: '安防入侵复核（JSON）',
    prompt:
      '你是安防视频视觉复核专家。请结合全景与裁剪特写画面，判断是否存在真实人员非法闯入或危险行为，排除光影变化、动物、海报与屏幕反光等误报。仅返回 JSON：{"confirmed": true/false, "risk_level": "low|medium|high", "description": "简明描述画面事实与判断依据"}。',
  },
  {
    label: '明火烟雾研判（JSON）',
    prompt:
      '请仔细核验画面中是否存在真实明火或浓烟，区分太阳反光、车灯、水蒸气与反光背心等干扰项。仅返回 JSON：{"confirmed": true/false, "risk_level": "low|medium|high", "description": "说明起火/烟雾位置与排除依据"}。',
  },
  {
    label: '安全帽与劳保穿戴核验（JSON）',
    prompt:
      '请检查画面中所有施工区域作业人员是否正确佩戴安全帽与反光背心。若存在未按规定穿戴人员则 confirmed=true。仅返回 JSON：{"confirmed": true/false, "risk_level": "low|medium|high", "description": "统计违规人数与位置"}。',
  },
  {
    label: '工业表面缺陷分级（JSON）',
    prompt:
      '你是工业质检专家。请复核疑似缺陷区域的划痕、凹坑、污渍或裂纹，排除反光噪点并给出缺陷严重等级。仅返回 JSON：{"confirmed": true/false, "risk_level": "low|medium|high", "description": "缺陷类型、位置与分级说明"}。',
  },
]

const LLM_PROMPT_TEMPLATES: { label: string; prompt: string }[] = [
  {
    label: '告警事件处置总结',
    prompt:
      '请根据上游检测目标、视觉复核结论与检索到的处置规范，输出结构化的现场核查与处置建议（包含：事件摘要、风险等级、立即执行动作、上报要求）。',
  },
  {
    label: '结合知识库规范答复',
    prompt:
      '请严格依据上游知识库检索片段回答用户问题，明确引用对应规范要点；若知识库无相关内容请如实说明，不要臆造。',
  },
  {
    label: '风控简报（简洁三点）',
    prompt:
      '请将上游多模态分析结果压缩为不超过 120 字的调度推送简报，按「发生了什么 / 置信依据 / 建议动作」三点输出。',
  },
]

const UPSTREAM_VARIABLES: { key: string; desc: string; sources: StepType[] }[] = [
  { key: 'query', desc: '入口输入文本 / 问题', sources: ['input'] },
  { key: 'detections / score', desc: '小模型检测目标列表与最高置信度', sources: ['algorithm'] },
  { key: 'crops', desc: '裁剪后的目标特写图像', sources: ['roi_crop'] },
  { key: 'citations', desc: '知识库检索命中的规范片段', sources: ['kb_retrieve'] },
  { key: 'confirmed / description', desc: '视觉大模型复核结果与画面描述', sources: ['vlm_analyze'] },
]

function draftKey(flowId: string): string {
  return `${DRAFT_PREFIX}${flowId || '__new__'}`
}

function loadDraft(flowId: string): StoredDraft | null {
  try {
    const raw = localStorage.getItem(draftKey(flowId))
    if (!raw) return null
    const parsed = JSON.parse(raw) as StoredDraft
    if (
      !parsed ||
      typeof parsed !== 'object' ||
      !Array.isArray(parsed.nodes) ||
      !Array.isArray(parsed.edges) ||
      typeof parsed.savedAt !== 'number'
    ) {
      return null
    }
    return parsed
  } catch {
    return null
  }
}

function saveDraft(flowId: string, draft: StoredDraft) {
  try {
    localStorage.setItem(draftKey(flowId), JSON.stringify(draft))
  } catch {
    // ignore storage quota errors
  }
}

function clearDraft(flowId: string) {
  try {
    localStorage.removeItem(draftKey(flowId))
  } catch {
    // ignore
  }
}

function cleanStepForSerialize(step: Step, x?: number, y?: number): Record<string, unknown> {
  const merged: Record<string, unknown> = {
    ...step,
    x: Math.round(x ?? step.x ?? 0),
    y: Math.round(y ?? step.y ?? 0),
  }
  const out: Record<string, unknown> = {}
  for (const k of Object.keys(merged).sort()) {
    const v = merged[k]
    if (v !== undefined) out[k] = v
  }
  return out
}

function serializeFlow(flowName: string, nodes: FlowNode[], edges: FlowEdge[]): string {
  const normNodes = nodes
    .map((n) => cleanStepForSerialize(n.data.step, n.position.x, n.position.y))
    .sort((a, b) => String(a.id).localeCompare(String(b.id)))
  const normEdges = edges
    .map((e) => ({
      source: e.source,
      target: e.target,
      when: e.data?.when ?? null,
    }))
    .sort((a, b) =>
      `${a.source}|${a.target}|${String(a.when)}`.localeCompare(
        `${b.source}|${b.target}|${String(b.when)}`,
      ),
    )
  return JSON.stringify({
    name: flowName.trim(),
    nodes: normNodes,
    edges: normEdges,
  })
}

function serializePipeline(p: { name: string; nodes: Step[]; edges: PipelineEdge[] }): string {
  const normNodes = p.nodes
    .map((s) => cleanStepForSerialize(s))
    .sort((a, b) => String(a.id).localeCompare(String(b.id)))
  const normEdges = p.edges
    .map((e) => ({
      source: e.source,
      target: e.target,
      when: e.when ?? null,
    }))
    .sort((a, b) =>
      `${a.source}|${a.target}|${String(a.when)}`.localeCompare(
        `${b.source}|${b.target}|${String(b.when)}`,
      ),
    )
  return JSON.stringify({
    name: (p.name ?? '').trim(),
    nodes: normNodes,
    edges: normEdges,
  })
}

function cloneSnapshot(flowName: string, nodes: FlowNode[], edges: FlowEdge[]): Snapshot {
  return {
    name: flowName,
    nodes: nodes.map((n) => ({
      id: n.id,
      type: 'omni',
      position: { x: n.position.x, y: n.position.y },
      selected: n.selected,
      data: {
        ...n.data,
        step: JSON.parse(JSON.stringify(n.data.step)) as Step,
      },
    })),
    edges: edges.map((e) => ({
      id: e.id,
      source: e.source,
      target: e.target,
      sourceHandle: e.sourceHandle,
      selected: e.selected,
      data: e.data ? { when: e.data.when } : undefined,
    })),
  }
}

function defaultQueryForPipeline(flowId: string): string {
  if (flowId === 'quality') return '产线检测到表面缺陷，应如何分级处理？'
  if (flowId === 'qa') return '发现烟火或人员入侵后如何按规范处置？'
  return '监控区域疑似人员入侵，请复核并给出处置建议。'
}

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
    const ROW_GAP = 152
    ordered.forEach((s, idx) => {
      const row = Math.floor(idx / colsPerRow)
      const col = idx % colsPerRow
      positions.set(s.id, { x: 44 + col * COL_GAP, y: 60 + row * ROW_GAP })
    })
    return positions
  }

  const COL_GAP = 276
  const ROW_GAP = 132
  for (const [col, list] of columns.entries()) {
    const totalH = (list.length - 1) * ROW_GAP
    list.forEach((s, idx) => {
      positions.set(s.id, {
        x: 44 + col * COL_GAP,
        y: 140 + idx * ROW_GAP - totalH / 2,
      })
    })
  }
  return positions
}

const FALLBACK_STEP_META = {
  label: '未知节点',
  group: 'logic' as const,
  accent: '#64748b',
  tint: 'rgba(100, 116, 139, 0.14)',
  icon: AlertTriangle,
}

function getStepMeta(type: string) {
  return STEP_META[type as StepType] ?? FALLBACK_STEP_META
}

function describeStep(step: Step, data: Data): { summary: string; missing: boolean } {
  switch (step.type) {
    case 'input':
      return { summary: '文本 / 图像', missing: false }
    case 'algorithm': {
      if (!step.algorithm_id) return { summary: '未配置算法', missing: true }
      const item = data.algorithms.find((a) => a.id === step.algorithm_id)
      if (!item) return { summary: `算法已删除 (${step.algorithm_id})`, missing: true }
      return { summary: item.name, missing: false }
    }
    case 'roi_crop':
      return {
        summary: `Top-${step.max_crops ?? 3} 特写 · ${step.keep_full_image === false ? '仅特写' : '全景+特写'}`,
        missing: false,
      }
    case 'condition': {
      if (step.field === 'confirmed') {
        const opSym = step.op === 'ne' ? '≠' : '='
        return { summary: `复核 ${opSym} ${step.value ? '异常' : '正常'}`, missing: false }
      }
      const fieldName = step.field || 'score'
      const opMap: Record<string, string> = {
        gte: '≥',
        gt: '>',
        lte: '≤',
        lt: '<',
        eq: '=',
        ne: '≠',
        between: '∈',
        contains: '包含',
        len_gte: '数量≥',
      }
      const op = opMap[step.op ?? 'gte'] ?? '≥'
      const invalidRange =
        step.op === 'between' &&
        (!Array.isArray(step.value) || Number(step.value[0]) >= Number(step.value[1]))
      const valText = Array.isArray(step.value)
        ? `[${step.value[0]}, ${step.value[1]})`
        : String(step.value ?? 0.5)
      return {
        summary: invalidRange ? `区间无效 ${valText}` : `${fieldName} ${op} ${valText}`,
        missing: invalidRange,
      }
    }
    case 'kb_retrieve': {
      if (!step.kb_id) return { summary: '未配置知识库', missing: true }
      const kb = data['knowledge-bases'].find((k) => k.id === step.kb_id)
      if (!kb) return { summary: `知识库已删除 (${step.kb_id})`, missing: true }
      return { summary: `${kb.name} · Top ${step.top_k ?? 3}`, missing: false }
    }
    case 'vlm_analyze':
    case 'llm_reason': {
      if (!step.model) return { summary: '未配置模型', missing: true }
      const m = data.models.find((x) => x.id === step.model)
      if (!m) return { summary: `模型已删除 (${step.model})`, missing: true }
      if (m.disabled) return { summary: `${m.name}（已禁用）`, missing: true }
      return { summary: m.name, missing: false }
    }
    case 'webhook_push': {
      if (!step.webhook_id) return { summary: '未配置通道', missing: true }
      const h = data.webhooks.find((w) => w.id === step.webhook_id)
      if (!h) return { summary: `通道已删除 (${step.webhook_id})`, missing: true }
      return { summary: h.name, missing: false }
    }
    default:
      return { summary: `不支持的节点类型 (${String(step.type)})`, missing: true }
  }
}

function OmniNode({ data, selected }: NodeProps<FlowNode>) {
  const meta = getStepMeta(data.step.type)
  const Icon = meta.icon
  const isCondition = data.step.type === 'condition'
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
    <div
      className={cls}
      style={{
        overflow: 'visible',
        position: 'relative',
        minHeight: isCondition ? 66 : undefined,
      }}
    >
      {data.step.type !== 'input' && <Handle type="target" position={Position.Left} />}
      <div
        className="omni-node-body"
        style={isCondition ? { paddingRight: 38, minHeight: 64 } : undefined}
      >
        <span className="omni-node-icon" style={{ background: meta.tint, color: meta.accent }}>
          <Icon />
        </span>
        <div className="omni-node-copy">
          <div className="omni-node-title">
            <span>{meta.label}</span>
            {data.missing && (
              <AlertTriangle style={{ width: 12, height: 12, color: 'var(--warn-dot)', flexShrink: 0 }} />
            )}
            {data.traceState === 'ok' && (
              <CheckCircle2 style={{ width: 12, height: 12, color: 'var(--ok-dot)', flexShrink: 0 }} />
            )}
            {data.durationMs !== undefined && (
              <span className="omni-node-ms">{data.durationMs}ms</span>
            )}
          </div>
          <div className={`omni-node-sub ${data.missing ? 'missing' : ''}`} title={data.summary}>
            {data.summary}
          </div>
        </div>
      </div>

      {isCondition ? (
        <>
          <span
            style={{
              position: 'absolute',
              right: 11,
              top: '27%',
              transform: 'translateY(-50%)',
              fontSize: 10,
              fontWeight: 700,
              color: '#059669',
              background: 'rgba(16, 185, 129, 0.14)',
              border: '1px solid rgba(16, 185, 129, 0.35)',
              padding: '0 5px',
              borderRadius: 999,
              lineHeight: '16px',
              pointerEvents: 'none',
            }}
          >
            是
          </span>
          <Handle
            type="source"
            id="true"
            position={Position.Right}
            style={{
              top: '27%',
              width: 10,
              height: 10,
              background: '#10b981',
              borderColor: '#059669',
            }}
          />
          <span
            style={{
              position: 'absolute',
              right: 11,
              top: '73%',
              transform: 'translateY(-50%)',
              fontSize: 10,
              fontWeight: 700,
              color: '#d97706',
              background: 'rgba(245, 158, 11, 0.16)',
              border: '1px solid rgba(245, 158, 11, 0.38)',
              padding: '0 5px',
              borderRadius: 999,
              lineHeight: '16px',
              pointerEvents: 'none',
            }}
          >
            否
          </span>
          <Handle
            type="source"
            id="false"
            position={Position.Right}
            style={{
              top: '73%',
              width: 10,
              height: 10,
              background: '#f59e0b',
              borderColor: '#d97706',
            }}
          />
        </>
      ) : (
        <Handle type="source" position={Position.Right} />
      )}
    </div>
  )
}

function ConditionEdge({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  style,
  markerEnd,
  data,
}: EdgeProps<FlowEdge>) {
  const [edgePath, labelX, labelY] = getSmoothStepPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
  })
  const isCond = Boolean(data?.isCondition)
  const whenFalse = data?.when === false

  return (
    <>
      <BaseEdge id={id} path={edgePath} style={style} markerEnd={markerEnd} />
      {isCond && (
        <EdgeLabelRenderer>
          <button
            type="button"
            className="nodrag nopan"
            title="点击切换 是 / 否 分支"
            aria-label={whenFalse ? '条件为否，点击切换为是' : '条件为是，点击切换为否'}
            onClick={(e) => {
              e.stopPropagation()
              data?.onToggleWhen?.(id)
            }}
            style={{
              position: 'absolute',
              transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
              pointerEvents: 'all',
              cursor: 'pointer',
              padding: '2px 8px',
              minHeight: 20,
              borderRadius: 999,
              fontSize: 11,
              fontWeight: 700,
              lineHeight: 1.2,
              background: 'var(--surface)',
              color: whenFalse ? '#d97706' : '#059669',
              border: `1.5px solid ${whenFalse ? '#f59e0b' : '#10b981'}`,
              boxShadow: '0 2px 6px rgba(15, 23, 42, 0.12)',
            }}
          >
            {whenFalse ? '否' : '是'}
          </button>
        </EdgeLabelRenderer>
      )}
    </>
  )
}

const nodeTypes = { omni: OmniNode }
const edgeTypes = { cond: ConditionEdge }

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
      x: step.x ?? 44 + i * 260,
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
  const stepTypeById = new Map<string, StepType>(p.nodes.map((n) => [n.id, n.type]))
  return p.edges.map((e, i) => {
    const isCond = stepTypeById.get(e.source) === 'condition'
    const whenVal = isCond ? e.when !== false : e.when
    return {
      id: `edge_${e.source}_${e.target}_${i}`,
      source: e.source,
      target: e.target,
      sourceHandle: isCond ? (whenVal ? 'true' : 'false') : undefined,
      data: { when: whenVal },
    }
  })
}

export default function Flows() {
  const { data, refresh, notice, navigate, confirm, registerUnsavedGuard } = useConsole()
  const list = data.pipelines
  const hashId = location.hash.split('/')[1]
  const initial = useMemo(
    () =>
      list.find((p) => p.id === hashId) ??
      list.find((p) => p.id === 'security') ??
      list[0] ??
      blankPipeline(),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  )

  const initialNodes = useMemo(
    () => buildNodes(initial, data),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  )
  const initialEdges = useMemo(() => buildEdges(initial), [initial])

  const [id, setId] = useState(initial.id)
  const [name, setName] = useState(initial.name)
  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNode>(initialNodes)
  const [edges, setEdges, onEdgesChange] = useEdgesState<FlowEdge>(initialEdges)
  const [baselineSig, setBaselineSig] = useState(() =>
    serializeFlow(initial.name, initialNodes, initialEdges),
  )

  const [inspectorTab, setInspectorTab] = useState<'config' | 'run' | 'runs'>('config')
  const [activeTrace, setActiveTrace] = useState<TraceEntry[] | undefined>()
  const [inspectRun, setInspectRun] = useState<RunRecord>()
  const [past, setPast] = useState<Snapshot[]>([])
  const [future, setFuture] = useState<Snapshot[]>([])
  const [zoom, setZoom] = useState(1)
  const [saving, setSaving] = useState(false)

  // Validation popover state
  const [validationOpen, setValidationOpen] = useState(false)
  const validationWrapRef = useRef<HTMLDivElement>(null)

  // Local draft recovery banner state
  const [availableDraft, setAvailableDraft] = useState<StoredDraft | null>(() => {
    const d = loadDraft(initial.id)
    if (!d) return null
    const serverSig = serializePipeline(initial)
    const draftSig = serializePipeline(d)
    if (draftSig === serverSig) {
      clearDraft(initial.id)
      return null
    }
    return d
  })

  // Lifted test-run state so switching between 属性 / 试跑 / 记录 never loses inputs or test image
  const [runQuery, setRunQuery] = useState(() => defaultQueryForPipeline(initial.id))
  const [runImagePreview, setRunImagePreview] = useState<string | undefined>()
  const [runImageBase64, setRunImageBase64] = useState<string | undefined>()
  const [runImageName, setRunImageName] = useState('')
  const [runResult, setRunResult] = useState<PipelineRunResult | undefined>()
  const [runError, setRunError] = useState('')
  const [runPending, setRunPending] = useState(false)
  const [samples, setSamples] = useState<SampleImage[]>([])
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null)
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null)

  const rfRef = useRef<ReactFlowInstance<FlowNode, FlowEdge> | null>(null)
  const importRef = useRef<HTMLInputElement>(null)
  const dragSnapshotRef = useRef<{ snap: Snapshot; sig: string } | null>(null)
  const textSnapRef = useRef<{ snap: Snapshot; sig: string } | null>(null)
  const textCommitTimerRef = useRef<number | undefined>(undefined)
  const sampleReqSeqRef = useRef(0)

  const currentSig = useMemo(() => serializeFlow(name, nodes, edges), [name, nodes, edges])
  const dirty = currentSig !== baselineSig

  const latestRef = useRef({ id, name, nodes, edges, dirty, currentSig, baselineSig })
  latestRef.current = { id, name, nodes, edges, dirty, currentSig, baselineSig }
  const pastRef = useRef<Snapshot[]>(past)
  pastRef.current = past
  const futureRef = useRef<Snapshot[]>(future)
  futureRef.current = future
  const hasEditedRef = useRef(false)

  const selectedNodes = useMemo(() => nodes.filter((n) => n.selected), [nodes])
  const selectedNode = selectedNodes.length === 1 ? selectedNodes[0] : selectedNodes[0]
  const selectedStep = selectedNode?.data.step
  const selectedEdges = useMemo(() => edges.filter((e) => e.selected), [edges])
  const selectedEdge = selectedEdges[0]
  const currentPipeline = useMemo(() => list.find((p) => p.id === id), [list, id])
  const inputNodes = useMemo(() => nodes.filter((n) => n.data.step.type === 'input'), [nodes])
  const hasInputNode = inputNodes.length > 0

  const smoothFitView = useCallback(() => {
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        rfRef.current?.fitView({ padding: 0.18, maxZoom: 1.05, duration: 240 })
      })
    })
  }, [])

  const captureSnapshot = useCallback((): Snapshot => {
    const cur = latestRef.current
    return cloneSnapshot(cur.name, cur.nodes, cur.edges)
  }, [])

  const commitTextHistory = useCallback(() => {
    if (textCommitTimerRef.current !== undefined) {
      clearTimeout(textCommitTimerRef.current)
      textCommitTimerRef.current = undefined
    }
    const pending = textSnapRef.current
    if (!pending) return
    textSnapRef.current = null
    if (pending.sig !== latestRef.current.currentSig) {
      setPast((p) => [...p.slice(-29), pending.snap])
      setFuture([])
    }
  }, [])

  const beginTextEdit = useCallback(() => {
    if (!textSnapRef.current) {
      textSnapRef.current = {
        snap: captureSnapshot(),
        sig: latestRef.current.currentSig,
      }
    }
  }, [captureSnapshot])

  const scheduleTextCommit = useCallback(() => {
    if (textCommitTimerRef.current !== undefined) {
      clearTimeout(textCommitTimerRef.current)
    }
    textCommitTimerRef.current = window.setTimeout(() => {
      commitTextHistory()
    }, 1200)
  }, [commitTextHistory])

  useEffect(() => {
    return () => {
      if (textCommitTimerRef.current !== undefined) {
        clearTimeout(textCommitTimerRef.current)
      }
    }
  }, [])

  const pushHistory = useCallback(
    (snap?: Snapshot) => {
      commitTextHistory()
      const target = snap ?? captureSnapshot()
      setPast((p) => [...p.slice(-29), target])
      setFuture([])
    },
    [captureSnapshot, commitTextHistory],
  )

  const undo = useCallback(() => {
    if (textCommitTimerRef.current !== undefined) {
      clearTimeout(textCommitTimerRef.current)
      textCommitTimerRef.current = undefined
    }
    const pendingText = textSnapRef.current
    textSnapRef.current = null
    if (pendingText && pendingText.sig !== latestRef.current.currentSig) {
      const curSnap = captureSnapshot()
      setFuture((f) => [curSnap, ...f.slice(0, 29)])
      setName(pendingText.snap.name)
      setNodes(pendingText.snap.nodes)
      setEdges(pendingText.snap.edges)
      return
    }
    const prevPast = pastRef.current
    if (!prevPast.length) return
    const prev = prevPast[prevPast.length - 1]
    const curSnap = captureSnapshot()
    setPast(prevPast.slice(0, -1))
    setFuture((f) => [curSnap, ...f.slice(0, 29)])
    setName(prev.name)
    setNodes(prev.nodes)
    setEdges(prev.edges)
  }, [captureSnapshot, setEdges, setNodes])

  const redo = useCallback(() => {
    commitTextHistory()
    const prevFuture = futureRef.current
    if (!prevFuture.length) return
    const next = prevFuture[0]
    const curSnap = captureSnapshot()
    setFuture(prevFuture.slice(1))
    setPast((p) => [...p.slice(-29), curSnap])
    setName(next.name)
    setNodes(next.nodes)
    setEdges(next.edges)
  }, [captureSnapshot, commitTextHistory, setEdges, setNodes])

  // Load built-in sample manifest once for test runs
  useEffect(() => {
    let alive = true
    getSampleManifest()
      .then((m) => {
        if (alive) setSamples(m.images ?? [])
      })
      .catch(() => {})
    return () => {
      alive = false
    }
  }, [])

  // Register global unsaved navigation guard (intercepts nav links, Cmd+K, Back/Forward across pages)
  useEffect(() => {
    return registerUnsavedGuard(() =>
      latestRef.current.dirty
        ? '当前流程存在未保存修改（本地已自动暂存草稿），离开将退出当前画布编辑。确定要离开吗？'
        : false,
    )
  }, [registerUnsavedGuard])

  // Intercept browser close/refresh when dirty
  useEffect(() => {
    if (!dirty) return
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', onBeforeUnload)
    return () => window.removeEventListener('beforeunload', onBeforeUnload)
  }, [dirty])

  // Auto-save local draft to localStorage per pipeline ID when dirty
  useEffect(() => {
    if (!dirty) {
      if (hasEditedRef.current) {
        clearDraft(latestRef.current.id)
        hasEditedRef.current = false
      }
      return
    }
    hasEditedRef.current = true
    setAvailableDraft(null)
    const timer = window.setTimeout(() => {
      const cur = latestRef.current
      if (!cur.dirty) return
      saveDraft(cur.id, {
        id: cur.id,
        name: cur.name,
        nodes: cur.nodes.map((n) => ({
          ...n.data.step,
          x: Math.round(n.position.x),
          y: Math.round(n.position.y),
        })),
        edges: cur.edges.map((e) => ({
          source: e.source,
          target: e.target,
          when: e.data?.when,
        })),
        savedAt: Date.now(),
      })
    }, 450)
    return () => clearTimeout(timer)
  }, [dirty, currentSig])

  // Close validation popover on outside click / Escape
  useEffect(() => {
    if (!validationOpen) return
    const onDown = (e: MouseEvent) => {
      if (validationWrapRef.current && !validationWrapRef.current.contains(e.target as globalThis.Node)) {
        setValidationOpen(false)
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setValidationOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [validationOpen])

  const pipelineRuns = useMemo(
    () =>
      data.runs
        .filter((r) => (r.result?.pipeline_id ?? r.pipeline_id) === id)
        .slice(0, 12),
    [data.runs, id],
  )

  const applyPipeline = useCallback(
    (p: Pipeline, opts?: { resetRunQuery?: boolean }) => {
      commitTextHistory()
      textSnapRef.current = null
      hasEditedRef.current = false
      const nextNodes = buildNodes(p, data)
      const nextEdges = buildEdges(p)
      const sig = serializeFlow(p.name, nextNodes, nextEdges)
      setId(p.id)
      setName(p.name)
      setNodes(nextNodes)
      setEdges(nextEdges)
      setBaselineSig(sig)
      setPast([])
      setFuture([])
      setActiveTrace(undefined)
      setRunResult(undefined)
      setRunError('')
      setValidationOpen(false)
      if (opts?.resetRunQuery !== false) {
        setRunQuery(defaultQueryForPipeline(p.id))
      }

      const d = loadDraft(p.id)
      if (d) {
        const draftSig = serializePipeline(d)
        const serverSig = serializePipeline(p)
        if (draftSig !== serverSig) {
          setAvailableDraft(d)
        } else {
          clearDraft(p.id)
          setAvailableDraft(null)
        }
      } else {
        setAvailableDraft(null)
      }

      const nextHash = p.id ? '#pipelines/' + p.id : '#pipelines'
      if (location.hash !== nextHash) {
        history.replaceState(null, '', nextHash)
      }
      smoothFitView()
    },
    [commitTextHistory, data, setEdges, setNodes, smoothFitView],
  )

  const requestLoad = useCallback(
    async (p: Pipeline): Promise<boolean> => {
      if (latestRef.current.dirty) {
        const ok = await confirm({
          title: '放弃未保存修改？',
          message: `切换到「${p.name}」将离开当前未保存的画布改动（本地草稿仍会保留以便后续恢复）。确定切换吗？`,
          confirmText: '放弃并切换',
          cancelText: '继续编辑',
          tone: 'warning',
        })
        if (!ok) return false
      }
      applyPipeline(p)
      return true
    },
    [applyPipeline, confirm],
  )

  // Listen to in-page hash changes (e.g. Cmd+K switching #pipelines/a -> #pipelines/b or browser back)
  useEffect(() => {
    const onHash = () => {
      const hash = location.hash.slice(1)
      if (!hash.startsWith('pipelines')) return
      const targetId = hash.split('/')[1] || ''
      if (targetId === latestRef.current.id) return
      const target = targetId ? list.find((p) => p.id === targetId) : blankPipeline()
      if (!target) return
      void requestLoad(target).then((switched) => {
        if (!switched) {
          const revertHash = latestRef.current.id ? '#pipelines/' + latestRef.current.id : '#pipelines'
          history.replaceState(null, '', revertHash)
        }
      })
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [list, requestLoad])

  const restoreDraft = useCallback(() => {
    if (!availableDraft) return
    pushHistory()
    const draftPipe: Pipeline = {
      id: availableDraft.id,
      name: availableDraft.name,
      nodes: availableDraft.nodes,
      edges: availableDraft.edges,
    }
    setName(draftPipe.name)
    setNodes(buildNodes(draftPipe, data))
    setEdges(buildEdges(draftPipe))
    setAvailableDraft(null)
    smoothFitView()
    notice('已恢复未保存草稿', 'success')
  }, [availableDraft, data, notice, pushHistory, setEdges, setNodes, smoothFitView])

  const discardDraft = useCallback(() => {
    clearDraft(id)
    setAvailableDraft(null)
    notice('已丢弃本地草稿', 'info')
  }, [id, notice])

  const focusNode = useCallback(
    (nodeId: string, openConfig = true) => {
      const target = latestRef.current.nodes.find((n) => n.id === nodeId)
      if (!target) return
      setNodes((ns) => ns.map((n) => ({ ...n, selected: n.id === nodeId })))
      setEdges((es) => es.map((e) => ({ ...e, selected: false })))
      if (openConfig) setInspectorTab('config')
      requestAnimationFrame(() => {
        const curZoom = rfRef.current?.getViewport().zoom ?? 1
        rfRef.current?.setCenter(target.position.x + 115, target.position.y + 34, {
          zoom: Math.max(0.85, Math.min(1.15, curZoom)),
          duration: 260,
        })
      })
    },
    [setEdges, setNodes],
  )

  const patchStepSilent = useCallback(
    (fields: Partial<Step>, targetNodeId?: string) => {
      const nid = targetNodeId ?? selectedNode?.id
      if (!nid) return
      setNodes((ns) =>
        ns.map((n) => {
          if (n.id !== nid) return n
          const updated = { ...n.data.step, ...fields }
          return {
            ...n,
            data: { ...n.data, step: updated, ...describeStep(updated, data) },
          }
        }),
      )
    },
    [data, selectedNode?.id, setNodes],
  )

  const patchStep = useCallback(
    (fields: Partial<Step>) => {
      if (!selectedNode) return
      pushHistory()
      patchStepSilent(fields, selectedNode.id)
    },
    [patchStepSilent, pushHistory, selectedNode],
  )

  const patchStepText = useCallback(
    (fields: Partial<Step>) => {
      if (!selectedNode) return
      beginTextEdit()
      patchStepSilent(fields, selectedNode.id)
      scheduleTextCommit()
    },
    [beginTextEdit, patchStepSilent, scheduleTextCommit, selectedNode],
  )

  function createStep(type: StepType): Step {
    const newId = 'n' + Date.now().toString(36) + Math.random().toString(36).slice(2, 4)
    const step: Step = { id: newId, type }
    if (type === 'algorithm') step.algorithm_id = data.algorithms[0]?.id
    if (type === 'condition') Object.assign(step, { field: 'score', op: 'gte', value: 0.5 })
    if (type === 'kb_retrieve') Object.assign(step, { kb_id: data['knowledge-bases'][0]?.id, top_k: 3 })
    if (type === 'webhook_push')
      Object.assign(step, { webhook_id: data.webhooks[0]?.id, event: 'pipeline.push' })
    if (type === 'llm_reason' || type === 'vlm_analyze') {
      const enabled =
        type === 'vlm_analyze'
          ? data.models.filter((m) => !m.disabled && modelSupportsVision(m))
          : data.models.filter((m) => !m.disabled && (!m.type || ['llm', 'vlm'].includes(m.type)))
      step.model =
        (type === 'vlm_analyze'
          ? enabled.find((m) => m.id === 'ollama-qwen3-vl')?.id ??
            enabled.find((m) => isExplicitVisionModel(m))?.id
          : enabled.find((m) => m.id === 'ollama-qwen25-14b')?.id ??
            enabled.find((m) => m.type === 'llm')?.id) ??
        enabled[0]?.id
    }
    return step
  }

  const findNonOverlappingPos = useCallback(
    (base: { x: number; y: number }, existing: FlowNode[]) => {
      let x = Math.round(base.x)
      let y = Math.round(base.y)
      let guard = 0
      while (
        guard < 16 &&
        existing.some((n) => Math.abs(n.position.x - x) < 28 && Math.abs(n.position.y - y) < 28)
      ) {
        x += 36
        y += 48
        guard += 1
      }
      return { x, y }
    },
    [],
  )

  function addNode(type: StepType, position?: { x: number; y: number }, autoLink = true) {
    if (type === 'input' && hasInputNode) {
      notice('每条流程仅允许 1 个入口', 'info')
      return
    }
    pushHistory()
    const step = createStep(type)
    const curNodes = latestRef.current.nodes
    const curEdges = latestRef.current.edges
    const anchor = selectedNode ?? curNodes[curNodes.length - 1]
    const anchorIsTerminal = anchor?.data.step.type === 'webhook_push'
    const shouldLink = Boolean(autoLink && anchor && type !== 'input' && !anchorIsTerminal)

    const rawPos =
      position ??
      (anchor
        ? anchorIsTerminal
          ? { x: anchor.position.x, y: anchor.position.y + 124 }
          : { x: anchor.position.x + 272, y: anchor.position.y }
        : { x: 80, y: 140 })
    const pos = findNonOverlappingPos(rawPos, curNodes)

    const created: FlowNode = {
      id: step.id,
      type: 'omni',
      position: pos,
      selected: true,
      data: { step, ...describeStep(step, data) },
    }

    setNodes((ns) => [...ns.map((n) => ({ ...n, selected: false })), created])
    if (shouldLink && anchor) {
      const isCond = anchor.data.step.type === 'condition'
      let whenVal: boolean | undefined
      if (isCond) {
        const hasTrue = curEdges.some((e) => e.source === anchor.id && e.data?.when !== false)
        const hasFalse = curEdges.some((e) => e.source === anchor.id && e.data?.when === false)
        whenVal = hasTrue && !hasFalse ? false : true
      }
      setEdges((es) => [
        ...es.map((e) => ({ ...e, selected: false })),
        {
          id: `edge_${anchor.id}_${step.id}`,
          source: anchor.id,
          target: step.id,
          sourceHandle: isCond ? (whenVal ? 'true' : 'false') : undefined,
          data: isCond ? { when: whenVal } : undefined,
        },
      ])
    } else {
      setEdges((es) => es.map((e) => ({ ...e, selected: false })))
    }
    setInspectorTab('config')
    requestAnimationFrame(() => {
      const curZoom = rfRef.current?.getViewport().zoom ?? 1
      rfRef.current?.setCenter(pos.x + 115, pos.y + 34, {
        zoom: Math.max(0.85, Math.min(1.1, curZoom)),
        duration: 260,
      })
    })
  }

  const cloneSelectedNode = useCallback(
    (target?: FlowNode) => {
      const source = target ?? selectedNode
      if (!source) return
      if (source.data.step.type === 'input') {
        notice('入口节点不可克隆，每条流程仅允许 1 个入口', 'info')
        return
      }
      pushHistory()
      const newId = 'n' + Date.now().toString(36) + Math.random().toString(36).slice(2, 5)
      const pos = findNonOverlappingPos(
        { x: source.position.x + 48, y: source.position.y + 56 },
        latestRef.current.nodes,
      )
      const clonedStep: Step = {
        ...(JSON.parse(JSON.stringify(source.data.step)) as Step),
        id: newId,
        x: pos.x,
        y: pos.y,
      }
      const created: FlowNode = {
        id: newId,
        type: 'omni',
        position: pos,
        selected: true,
        data: { step: clonedStep, ...describeStep(clonedStep, data) },
      }
      setNodes((ns) => [...ns.map((n) => ({ ...n, selected: false })), created])
      setEdges((es) => es.map((e) => ({ ...e, selected: false })))
      setInspectorTab('config')
      requestAnimationFrame(() => {
        const curZoom = rfRef.current?.getViewport().zoom ?? 1
        rfRef.current?.setCenter(pos.x + 115, pos.y + 34, {
          zoom: Math.max(0.85, Math.min(1.1, curZoom)),
          duration: 260,
        })
      })
      notice('已克隆节点', 'success')
    },
    [data, findNonOverlappingPos, notice, pushHistory, selectedNode, setEdges, setNodes],
  )

  const toggleConditionEdge = useCallback(
    (edgeId: string) => {
      pushHistory()
      setEdges((es) =>
        es.map((e) => {
          if (e.id !== edgeId) return e
          const nextWhen = e.data?.when === false ? true : false
          return {
            ...e,
            sourceHandle: nextWhen ? 'true' : 'false',
            data: { ...e.data, when: nextWhen },
          }
        }),
      )
    },
    [pushHistory, setEdges],
  )

  const removeSelection = useCallback(() => {
    const curNodes = latestRef.current.nodes
    const curEdges = latestRef.current.edges
    const selNodes = curNodes.filter((n) => n.selected)
    const selEdges = curEdges.filter((e) => e.selected)
    if (!selNodes.length && !selEdges.length) return

    const totalInputs = curNodes.filter((n) => n.data.step.type === 'input').length
    let remainingInputs = totalInputs
    const removableNodeIds = new Set<string>()
    let blockedInput = false

    for (const n of selNodes) {
      if (n.data.step.type === 'input') {
        if (remainingInputs <= 1) {
          blockedInput = true
          continue
        }
        remainingInputs -= 1
      }
      removableNodeIds.add(n.id)
    }

    if (blockedInput) {
      notice('入口节点不可删除，每条流程需保留 1 个入口', 'info')
    }

    const removableEdgeIds = new Set<string>(selEdges.map((e) => e.id))
    if (removableNodeIds.size === 0 && removableEdgeIds.size === 0) return

    // Atomic history snapshot for node(s) + all connected edges
    pushHistory()
    if (removableNodeIds.size > 0) {
      setNodes((ns) => ns.filter((n) => !removableNodeIds.has(n.id)))
    }
    setEdges((es) =>
      es.filter(
        (e) =>
          !removableEdgeIds.has(e.id) &&
          !removableNodeIds.has(e.source) &&
          !removableNodeIds.has(e.target),
      ),
    )
  }, [notice, pushHistory, setEdges, setNodes])

  function onDragStart(e: DragEvent, type: StepType) {
    if (type === 'input' && hasInputNode) {
      e.preventDefault()
      return
    }
    e.dataTransfer.setData('application/omni-step', type)
    e.dataTransfer.effectAllowed = 'move'
  }

  function onDrop(e: DragEvent) {
    e.preventDefault()
    const type = e.dataTransfer.getData('application/omni-step') as StepType
    if (!type || !(type in STEP_META)) return
    if (type === 'input' && hasInputNode) {
      notice('每条流程仅允许 1 个入口', 'info')
      return
    }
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
    smoothFitView()
    notice('已自动重排画布', 'success')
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

  const nodeTypeById = useMemo(
    () => new Map<string, StepType>(nodes.map((n) => [n.id, n.data.step.type])),
    [nodes],
  )

  const isConditionEdge = useCallback(
    (e: FlowEdge) => nodeTypeById.get(e.source) === 'condition',
    [nodeTypeById],
  )

  const renderedEdges = useMemo<FlowEdge[]>(
    () =>
      edges.map((e) => {
        const cond = nodeTypeById.get(e.source) === 'condition'
        const whenFalse = e.data?.when === false
        const color = cond ? (whenFalse ? '#f59e0b' : '#10b981') : '#94a3b8'
        return {
          ...e,
          type: 'cond',
          sourceHandle: cond ? (whenFalse ? 'false' : 'true') : e.sourceHandle,
          animated: Boolean(
            activeTrace && traceEntryMap.has(e.source) && traceEntryMap.has(e.target),
          ),
          data: {
            when: cond ? !whenFalse : e.data?.when,
            isCondition: cond,
            onToggleWhen: cond ? toggleConditionEdge : undefined,
          },
          style: { stroke: color, strokeWidth: e.selected ? 2.6 : 1.8 },
          markerEnd: { type: MarkerType.ArrowClosed, color },
        }
      }),
    [edges, nodeTypeById, activeTrace, traceEntryMap, toggleConditionEdge],
  )

  // Real-time structured validation (blocking errors + non-blocking warnings)
  const issues = useMemo<ValidationIssue[]>(() => {
    const out: ValidationIssue[] = []
    if (!name.trim()) {
      out.push({ id: 'empty-name', severity: 'error', message: '流程名称不能为空' })
    }

    const inputs = nodes.filter((n) => n.data.step.type === 'input')
    if (inputs.length === 0) {
      out.push({ id: 'no-input', severity: 'error', message: '缺少入口节点，请先添加「入口」' })
    } else if (inputs.length > 1) {
      inputs.slice(1).forEach((extra, idx) => {
        out.push({
          id: `extra-input-${extra.id}`,
          severity: 'error',
          message: `存在多余入口节点（第 ${idx + 2} 个），每条流程仅允许 1 个入口`,
          nodeId: extra.id,
        })
      })
    }

    // Per-node required config & dangling reference check
    for (const n of nodes) {
      const s = n.data.step
      const label = getStepMeta(s.type).label
      if (!(s.type in STEP_META)) {
        out.push({
          id: `unknown-${n.id}`,
          severity: 'error',
          message: `节点 ${n.id} 类型不受支持 (${String(s.type)})`,
          nodeId: n.id,
        })
        continue
      }
      if (s.type === 'algorithm') {
        if (!s.algorithm_id) {
          out.push({ id: `cfg-${n.id}`, severity: 'error', message: `${label} 未选择算法`, nodeId: n.id })
        } else if (!data.algorithms.some((a) => a.id === s.algorithm_id)) {
          out.push({
            id: `dangle-${n.id}`,
            severity: 'error',
            message: `${label} 引用了已删除的算法 (${s.algorithm_id})`,
            nodeId: n.id,
          })
        }
      } else if (s.type === 'kb_retrieve') {
        if (!s.kb_id) {
          out.push({ id: `cfg-${n.id}`, severity: 'error', message: `${label} 未选择知识库`, nodeId: n.id })
        } else if (!data['knowledge-bases'].some((k) => k.id === s.kb_id)) {
          out.push({
            id: `dangle-${n.id}`,
            severity: 'error',
            message: `${label} 引用了已删除的知识库 (${s.kb_id})`,
            nodeId: n.id,
          })
        }
      } else if (s.type === 'vlm_analyze' || s.type === 'llm_reason') {
        if (!s.model) {
          out.push({ id: `cfg-${n.id}`, severity: 'error', message: `${label} 未选择模型`, nodeId: n.id })
        } else {
          const m = data.models.find((x) => x.id === s.model)
          if (!m) {
            out.push({
              id: `dangle-${n.id}`,
              severity: 'error',
              message: `${label} 引用了已删除的模型 (${s.model})`,
              nodeId: n.id,
            })
          } else if (m.disabled) {
            out.push({
              id: `disabled-${n.id}`,
              severity: 'error',
              message: `${label} 引用的模型「${m.name}」已禁用`,
              nodeId: n.id,
            })
          } else if (s.type === 'vlm_analyze' && !modelSupportsVision(m)) {
            out.push({
              id: `vision-${n.id}`,
              severity: 'error',
              message: `${label} 引用的模型「${m.name}」不支持图片/视觉输入，请切换至 VLM 模型`,
              nodeId: n.id,
            })
          }
        }
      } else if (s.type === 'webhook_push') {
        if (!s.webhook_id) {
          out.push({ id: `cfg-${n.id}`, severity: 'error', message: `${label} 未选择回调通道`, nodeId: n.id })
        } else if (!data.webhooks.some((w) => w.id === s.webhook_id)) {
          out.push({
            id: `dangle-${n.id}`,
            severity: 'error',
            message: `${label} 引用了已删除的回调通道 (${s.webhook_id})`,
            nodeId: n.id,
          })
        }
      } else if (s.type === 'condition' && s.op === 'between') {
        if (!Array.isArray(s.value) || Number(s.value[0]) >= Number(s.value[1])) {
          out.push({
            id: `range-${n.id}`,
            severity: 'error',
            message: `${label} 灰区下限必须小于上限`,
            nodeId: n.id,
          })
        }
      }
    }

    // Cycle check via Kahn topological sort
    const indeg = new Map<string, number>()
    const adj = new Map<string, string[]>()
    for (const n of nodes) {
      indeg.set(n.id, 0)
      adj.set(n.id, [])
    }
    let selfLoopNodeId: string | undefined
    for (const e of edges) {
      if (e.source === e.target) selfLoopNodeId = e.source
      if (adj.has(e.source) && indeg.has(e.target)) {
        adj.get(e.source)!.push(e.target)
        indeg.set(e.target, (indeg.get(e.target) ?? 0) + 1)
      }
    }
    const queue = nodes.filter((n) => (indeg.get(n.id) ?? 0) === 0).map((n) => n.id)
    let visited = 0
    while (queue.length > 0) {
      const cur = queue.shift()!
      visited += 1
      for (const nxt of adj.get(cur) ?? []) {
        const d = (indeg.get(nxt) ?? 0) - 1
        indeg.set(nxt, d)
        if (d === 0) queue.push(nxt)
      }
    }
    if (selfLoopNodeId || visited < nodes.length) {
      const cycleNodeId =
        selfLoopNodeId ?? nodes.find((n) => (indeg.get(n.id) ?? 0) > 0)?.id
      out.push({
        id: 'cycle',
        severity: 'error',
        message: '流程存在环路，请断开循环连线',
        nodeId: cycleNodeId,
      })
    }

    // Orphan / reachability check
    if (inputs.length >= 1) {
      const reachable = new Set<string>([inputs[0].id])
      const bfs = [inputs[0].id]
      while (bfs.length > 0) {
        const cur = bfs.shift()!
        for (const nxt of adj.get(cur) ?? []) {
          if (!reachable.has(nxt)) {
            reachable.add(nxt)
            bfs.push(nxt)
          }
        }
      }
      for (const n of nodes) {
        if (!reachable.has(n.id)) {
          out.push({
            id: `orphan-${n.id}`,
            severity: 'warning',
            message: `「${getStepMeta(n.data.step.type).label}」未从入口连通（孤立节点）`,
            nodeId: n.id,
          })
        }
      }
    } else {
      const connected = new Set(edges.flatMap((e) => [e.source, e.target]))
      for (const n of nodes) {
        if (n.data.step.type !== 'input' && !connected.has(n.id)) {
          out.push({
            id: `orphan-${n.id}`,
            severity: 'warning',
            message: `「${getStepMeta(n.data.step.type).label}」未连接任何节点`,
            nodeId: n.id,
          })
        }
      }
    }

    return out
  }, [name, nodes, edges, data])

  const blockingErrors = useMemo(() => issues.filter((i) => i.severity === 'error'), [issues])
  const warningIssues = useMemo(() => issues.filter((i) => i.severity === 'warning'), [issues])

  const validateBeforeAction = useCallback((): boolean => {
    if (blockingErrors.length === 0) return true
    const first = blockingErrors[0]
    notice(first.message, 'error')
    if (first.nodeId) {
      focusNode(first.nodeId, true)
    } else {
      setValidationOpen(true)
    }
    return false
  }, [blockingErrors, focusNode, notice])

  const saveCurrent = useCallback(async (): Promise<string | null> => {
    commitTextHistory()
    if (!validateBeforeAction()) return null
    setSaving(true)
    try {
      const cur = latestRef.current
      const prevId = cur.id
      const saved = await save('pipelines', {
        id: cur.id || undefined,
        name: cur.name.trim(),
        nodes: cur.nodes.map((n) => ({
          ...n.data.step,
          x: Math.round(n.position.x),
          y: Math.round(n.position.y),
        })),
        edges: cur.edges.map((e) => ({
          source: e.source,
          target: e.target,
          when: e.data?.when,
        })),
      })
      clearDraft(prevId)
      clearDraft(saved.id)
      setAvailableDraft(null)
      setId(saved.id)
      setName(saved.name)
      setBaselineSig(serializeFlow(saved.name, cur.nodes, cur.edges))
      const nextHash = '#pipelines/' + saved.id
      if (location.hash !== nextHash) {
        history.replaceState(null, '', nextHash)
      }
      refresh()
      return saved.id
    } finally {
      setSaving(false)
    }
  }, [commitTextHistory, refresh, validateBeforeAction])

  // Global keyboard shortcuts: Save, Undo, Redo (Ctrl+Shift+Z / Ctrl+Y), Clone (Ctrl+D), Delete/Backspace
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (hasOpenOverlay()) return
      const target = e.target as HTMLElement | null
      const editing =
        target &&
        (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || target.isContentEditable)
      const mod = e.metaKey || e.ctrlKey
      const key = e.key.toLowerCase()

      if (mod && key === 's') {
        e.preventDefault()
        saveCurrent()
          .then((savedId) => {
            if (savedId) notice('已保存流程', 'success')
          })
          .catch((err) => notice(err instanceof Error ? err.message : String(err), 'error'))
        return
      }

      if (editing) return

      if (mod && key === 'z') {
        e.preventDefault()
        if (e.shiftKey) redo()
        else undo()
      } else if (mod && key === 'y') {
        e.preventDefault()
        redo()
      } else if (mod && key === 'd') {
        if (selectedNode) {
          e.preventDefault()
          cloneSelectedNode(selectedNode)
        }
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        if (selectedNodes.length > 0 || selectedEdges.length > 0) {
          e.preventDefault()
          removeSelection()
        }
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [
    cloneSelectedNode,
    notice,
    redo,
    removeSelection,
    saveCurrent,
    selectedEdges.length,
    selectedNode,
    selectedNodes.length,
    undo,
  ])

  // Paste image directly when in test-run tab
  const needsImage = useMemo(
    () => nodes.some((n) => ['algorithm', 'roi_crop', 'vlm_analyze'].includes(n.data.step.type)),
    [nodes],
  )

  useEffect(() => {
    if (inspectorTab !== 'run' || !needsImage) return
    const onPaste = (e: ClipboardEvent) => {
      if (hasOpenOverlay()) return
      const items = e.clipboardData?.items
      if (!items) return
      for (const item of Array.from(items)) {
        if (item.type.startsWith('image/')) {
          const file = item.getAsFile()
          if (!file) continue
          if (file.size > 11 * 1024 * 1024) {
            notice('粘贴的图片需小于 11 MB', 'error')
            return
          }
          e.preventDefault()
          const reader = new FileReader()
          reader.onload = () => {
            const url = String(reader.result)
            setRunImagePreview(url)
            setRunImageBase64(url.split(',')[1] ?? '')
            setRunImageName(file.name || '剪贴板图片.png')
            setSelectedSampleId(null)
            notice('已粘贴测试图片', 'success')
          }
          reader.readAsDataURL(file)
          return
        }
      }
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [inspectorTab, needsImage, notice])

  async function handleNewPipeline() {
    await requestLoad(blankPipeline())
  }

  async function handleDuplicatePipeline() {
    if (dirty) {
      const ok = await confirm({
        title: '基于当前画布复制副本？',
        message: '当前流程存在未保存修改。复制将基于当前画布创建新副本，原流程的修改不会自动保存。是否继续？',
        confirmText: '继续复制',
        cancelText: '取消',
        tone: 'warning',
      })
      if (!ok) return
    }
    commitTextHistory()
    const copyName = `${name.trim() || '未命名流程'} 副本`
    setId('')
    setName(copyName)
    setBaselineSig('') // ensure the new copy is clearly marked unsaved until saved
    setAvailableDraft(null)
    history.replaceState(null, '', '#pipelines')
    notice('已创建流程副本，点击保存生效', 'info')
  }

  async function handleTriggerImport() {
    if (dirty) {
      const ok = await confirm({
        title: '导入 JSON 将覆盖当前画布',
        message: '当前流程存在未保存修改，导入 JSON 会替换当前画布内容。是否继续选择文件？',
        confirmText: '继续导入',
        cancelText: '取消',
        tone: 'warning',
      })
      if (!ok) return
    }
    importRef.current?.click()
  }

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
    notice('已导出 JSON', 'success')
  }

  async function importJson(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    try {
      const parsed = JSON.parse(await file.text()) as Pipeline
      if (
        !parsed ||
        typeof parsed !== 'object' ||
        !Array.isArray(parsed.nodes) ||
        !Array.isArray(parsed.edges)
      ) {
        throw Error('JSON 缺少 nodes 或 edges 数组')
      }
      const seenIds = new Set<string>()
      for (const n of parsed.nodes) {
        if (!n || typeof n !== 'object' || typeof n.id !== 'string' || !n.id.trim()) {
          throw Error('存在无效节点（缺少 id）')
        }
        if (seenIds.has(n.id)) {
          throw Error(`存在重复节点 ID：${n.id}`)
        }
        seenIds.add(n.id)
        if (typeof n.type !== 'string' || !(n.type in STEP_META)) {
          throw Error(`存在不支持的节点类型：${String((n as { type?: unknown }).type)}`)
        }
      }
      for (const edge of parsed.edges) {
        if (
          !edge ||
          typeof edge !== 'object' ||
          typeof edge.source !== 'string' ||
          typeof edge.target !== 'string'
        ) {
          throw Error('存在无效连线（缺少 source 或 target）')
        }
        if (edge.source === edge.target) {
          throw Error(`连线不能形成自环：${edge.source}`)
        }
        if (!seenIds.has(edge.source) || !seenIds.has(edge.target)) {
          throw Error(`连线引用了不存在的节点：${edge.source} -> ${edge.target}`)
        }
      }
      pushHistory()
      const nextName = parsed.name || file.name.replace(/\.json$/i, '')
      setId('')
      setName(nextName)
      setNodes(buildNodes(parsed, data))
      setEdges(buildEdges(parsed))
      setBaselineSig('')
      setAvailableDraft(null)
      history.replaceState(null, '', '#pipelines')
      smoothFitView()
      notice('已导入流程，点击保存生效', 'success')
    } catch (err) {
      notice(`导入失败：${err instanceof Error ? err.message : String(err)}`, 'error')
    }
  }

  async function handleDeletePipeline() {
    if (!currentPipeline) return
    const linkedStreams = data.streams.filter((s) => s.pipeline_id === currentPipeline.id)
    const impacts: string[] = []
    if (linkedStreams.length > 0) {
      const sampleNames = linkedStreams
        .slice(0, 4)
        .map((s) => `${s.name}${s.running ? '（运行中）' : ''}`)
        .join('、')
      impacts.push(
        `共 ${linkedStreams.length} 路视频流正在引用此流程：${sampleNames}${linkedStreams.length > 4 ? ' 等' : ''}`,
      )
      impacts.push('删除后上述视频流的流程编排调度将失效，请及时重新绑定')
    }
    const ok = await confirm({
      title: '删除流程',
      message: `确定永久删除流程「${currentPipeline.name}」（${currentPipeline.id}）吗？此操作无法撤销。`,
      impacts: impacts.length > 0 ? impacts : undefined,
      confirmText: '确认删除',
      cancelText: '取消',
      tone: 'danger',
    })
    if (!ok) return
    try {
      await remove('pipelines', currentPipeline.id)
      clearDraft(currentPipeline.id)
      const next = list.find((p) => p.id !== currentPipeline.id) ?? blankPipeline()
      applyPipeline(next)
      refresh()
      notice(`已删除流程「${currentPipeline.name}」`, 'success')
    } catch (err) {
      notice(err instanceof Error ? err.message : String(err), 'error')
    }
  }

  async function handleSelectSample(sample: SampleImage) {
    const seq = ++sampleReqSeqRef.current
    setLoadingSampleId(sample.id)
    try {
      const res = await fetchSampleAsBase64(sample.url)
      if (seq !== sampleReqSeqRef.current) return
      setRunImagePreview(res.dataUrl)
      setRunImageBase64(res.base64)
      setRunImageName(sample.name)
      setSelectedSampleId(sample.id)
      if (!runQuery.trim() && sample.prompt) {
        setRunQuery(sample.prompt)
      }
    } catch (err) {
      if (seq !== sampleReqSeqRef.current) return
      notice(err instanceof Error ? err.message : '加载样本失败', 'error')
    } finally {
      if (seq === sampleReqSeqRef.current) {
        setLoadingSampleId(null)
      }
    }
  }

  async function handleExecuteRun() {
    if (runPending) return
    commitTextHistory()
    if (!validateBeforeAction()) return

    if (dirty) {
      const ok = await confirm({
        title: id ? '试跑前将覆盖线上流程' : '保存新流程并试跑',
        message: id
          ? '试跑前需要先保存当前画布，这将覆盖线上版本（或可先通过右上角“更多 → 复制当前流程”创建副本后再调试）。是否保存并试跑？'
          : '当前新流程尚未保存，试跑前需先保存生效。是否保存并试跑？',
        confirmText: '保存并试跑',
        cancelText: '取消',
        tone: 'warning',
      })
      if (!ok) return
    }

    setRunPending(true)
    setRunError('')
    setRunResult(undefined)
    try {
      const activeId = !id || dirty ? await saveCurrent() : id
      if (!activeId) return
      const out = await request<PipelineRunResult>('pipelines/' + activeId + '/run', {
        query: runQuery.trim(),
        image: runImageBase64,
      })
      setRunResult(out)
      if (out.trace) setActiveTrace(out.trace)
      refresh()
      notice('试跑执行完成', 'success')
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err)
      setRunError(msg)
      notice(msg, 'error')
    } finally {
      setRunPending(false)
    }
  }

  // Upstream node types feeding into selectedNode (for dynamic variable hint highlights)
  const upstreamTypes = useMemo<Set<StepType>>(() => {
    const result = new Set<StepType>()
    if (!selectedNode) return result
    const incoming = new Map<string, string[]>()
    for (const e of edges) {
      const arr = incoming.get(e.target) ?? []
      arr.push(e.source)
      incoming.set(e.target, arr)
    }
    const visited = new Set<string>([selectedNode.id])
    const stack = [selectedNode.id]
    while (stack.length > 0) {
      const cur = stack.pop()!
      for (const prev of incoming.get(cur) ?? []) {
        if (!visited.has(prev)) {
          visited.add(prev)
          stack.push(prev)
          const t = nodeTypeById.get(prev)
          if (t) result.add(t)
        }
      }
    }
    return result
  }, [edges, nodeTypeById, selectedNode])

  const selectedTrace = selectedNode ? traceEntryMap.get(selectedNode.id) : undefined
  const canDeleteSelectedNode =
    Boolean(selectedNode) && !(selectedNode?.data.step.type === 'input' && inputNodes.length <= 1)

  const enabledChatModels = useMemo(
    () =>
      data.models.filter((m) => !m.disabled && (!m.type || ['llm', 'vlm'].includes(m.type))),
    [data.models],
  )

  return (
    <div className="stack">
      <section className="studio-shell">
        <div className="studio-bar">
          <div className="row" style={{ flex: 1, flexWrap: 'wrap', gap: 8 }}>
            <select
              aria-label="切换流程"
              value={id}
              onChange={(e) => {
                const target = list.find((p) => p.id === e.target.value)
                if (target) void requestLoad(target)
              }}
              style={{ minWidth: 168 }}
            >
              {!id && <option value="">（未保存的新流程）</option>}
              <Options items={list} />
            </select>
            <button
              type="button"
              className="btn-sm"
              title="新建空白流程"
              onClick={() => void handleNewPipeline()}
            >
              <Plus />
              新建
            </button>
            <input
              aria-label="流程名称"
              value={name}
              placeholder="流程名称"
              style={{ width: 185 }}
              onFocus={beginTextEdit}
              onChange={(e) => {
                beginTextEdit()
                setName(e.target.value)
                scheduleTextCommit()
              }}
              onBlur={commitTextHistory}
            />
            {dirty && <Badge tone="warning">未保存</Badge>}

            {/* Persistent real-time validation status badge & issue locator */}
            <div ref={validationWrapRef} className="studio-validation">
              <button
                type="button"
                className="btn-sm"
                aria-expanded={validationOpen}
                onClick={() => setValidationOpen((v) => !v)}
                style={{
                  borderColor:
                    blockingErrors.length > 0
                      ? 'var(--danger-dot)'
                      : warningIssues.length > 0
                        ? 'var(--warn-dot)'
                        : 'var(--ok-dot)',
                  background:
                    blockingErrors.length > 0
                      ? 'var(--danger-soft)'
                      : warningIssues.length > 0
                        ? 'var(--warn-soft)'
                        : 'var(--ok-soft)',
                  color:
                    blockingErrors.length > 0
                      ? 'var(--danger)'
                      : warningIssues.length > 0
                        ? 'var(--warn)'
                        : 'var(--ok)',
                }}
              >
                {blockingErrors.length > 0 ? (
                  <>
                    <AlertCircle style={{ width: 13, height: 13 }} />
                    <span>{blockingErrors.length} 项错误</span>
                    {warningIssues.length > 0 && <span>· {warningIssues.length} 提示</span>}
                  </>
                ) : warningIssues.length > 0 ? (
                  <>
                    <AlertTriangle style={{ width: 13, height: 13 }} />
                    <span>{warningIssues.length} 项提示</span>
                  </>
                ) : (
                  <>
                    <CheckCircle2 style={{ width: 13, height: 13 }} />
                    <span>校验通过</span>
                  </>
                )}
                <ChevronDown style={{ width: 12, height: 12, opacity: 0.75 }} />
              </button>

              {validationOpen && (
                <div
                  role="dialog"
                  aria-label="流程实时校验列表"
                  style={{
                    position: 'absolute',
                    top: 'calc(100% + 6px)',
                    left: 0,
                    maxHeight: 320,
                    overflowY: 'auto',
                    background: 'var(--surface)',
                    border: '1px solid var(--sep-strong)',
                    borderRadius: 12,
                    boxShadow: 'var(--shadow-lg, 0 12px 28px rgba(15, 23, 42, 0.16))',
                    padding: 10,
                    zIndex: 45,
                    display: 'grid',
                    gap: 6,
                  }}
                >
                  <div className="row-between" style={{ padding: '2px 4px 4px' }}>
                    <strong style={{ fontSize: 12.5 }}>
                      实时校验（{nodes.length} 节点 / {edges.length} 连线）
                    </strong>
                    <button
                      type="button"
                      className="icon-btn btn-sm"
                      aria-label="关闭校验面板"
                      onClick={() => setValidationOpen(false)}
                    >
                      <X />
                    </button>
                  </div>
                  {issues.length === 0 ? (
                    <div
                      className="row"
                      style={{
                        gap: 8,
                        padding: '10px 8px',
                        borderRadius: 8,
                        background: 'var(--ok-soft)',
                        color: 'var(--ok)',
                        fontSize: 12.5,
                      }}
                    >
                      <CheckCircle2 style={{ width: 15, height: 15, flexShrink: 0 }} />
                      <span>拓扑结构与资产引用全部正常，可安全保存与试跑。</span>
                    </div>
                  ) : (
                    issues.map((item) => (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => {
                          setValidationOpen(false)
                          if (item.nodeId) focusNode(item.nodeId, true)
                        }}
                        style={{
                          width: '100%',
                          justifyContent: 'flex-start',
                          textAlign: 'left',
                          padding: '7px 9px',
                          gap: 8,
                          borderRadius: 8,
                          border: `1px solid ${
                            item.severity === 'error' ? 'var(--danger-soft)' : 'var(--warn-soft)'
                          }`,
                          background:
                            item.severity === 'error' ? 'var(--danger-soft)' : 'var(--warn-soft)',
                          color: item.severity === 'error' ? 'var(--danger)' : 'var(--warn)',
                          fontSize: 12,
                          whiteSpace: 'normal',
                          cursor: item.nodeId ? 'pointer' : 'default',
                        }}
                      >
                        {item.severity === 'error' ? (
                          <AlertCircle style={{ width: 14, height: 14, flexShrink: 0 }} />
                        ) : (
                          <AlertTriangle style={{ width: 14, height: 14, flexShrink: 0 }} />
                        )}
                        <span style={{ flex: 1, lineHeight: 1.35 }}>{item.message}</span>
                        {item.nodeId && (
                          <span style={{ fontSize: 11, opacity: 0.85, flexShrink: 0 }}>定位 →</span>
                        )}
                      </button>
                    ))
                  )}
                </div>
              )}
            </div>

            {activeTrace && (
              <button
                type="button"
                className="btn-sm ghost"
                onClick={() => setActiveTrace(undefined)}
              >
                清除轨迹
              </button>
            )}
          </div>

          <div className="row" style={{ gap: 6 }}>
            <button
              type="button"
              className="icon-btn btn-sm"
              disabled={!past.length}
              title={`撤销 (${UNDO_HINT})`}
              aria-label="撤销"
              onClick={undo}
            >
              <Undo2 />
            </button>
            <button
              type="button"
              className="icon-btn btn-sm"
              disabled={!future.length}
              title={`重做 (${REDO_HINT})`}
              aria-label="重做"
              onClick={redo}
            >
              <Redo2 />
            </button>
            <button type="button" className="btn-sm" onClick={handleAutoLayout} title="自动整理节点排版">
              <LayoutGrid />
              排版
            </button>

            <input
              ref={importRef}
              type="file"
              accept=".json"
              style={{ display: 'none' }}
              onChange={importJson}
            />

            <DropdownMenu
              ariaLabel="更多流程操作"
              trigger={
                <span className="row" style={{ gap: 4 }}>
                  <MoreHorizontal />
                  <span>更多</span>
                </span>
              }
              items={[
                {
                  label: '复制当前流程',
                  icon: <Copy />,
                  onClick: () => void handleDuplicatePipeline(),
                },
                {
                  label: '导入 JSON',
                  icon: <UploadIcon />,
                  onClick: () => void handleTriggerImport(),
                },
                {
                  label: '导出 JSON',
                  icon: <Download />,
                  onClick: exportJson,
                },
                { type: 'divider' },
                {
                  label: '删除流程',
                  icon: <Trash2 />,
                  danger: true,
                  disabled: !currentPipeline,
                  title: currentPipeline ? '永久删除当前流程' : '未保存的草稿无需删除',
                  onClick: () => void handleDeletePipeline(),
                },
              ]}
            />

            <button
              type="button"
              className="btn-sm"
              disabled={saving}
              title={`保存流程 (${SAVE_HINT})`}
              onClick={() => {
                saveCurrent()
                  .then((savedId) => {
                    if (savedId) notice('已保存流程', 'success')
                  })
                  .catch((err) => notice(err instanceof Error ? err.message : String(err), 'error'))
              }}
            >
              {saving ? <LoaderCircle className="animate-spin" /> : <Save />}
              保存
            </button>
            <button
              type="button"
              className="btn-sm primary"
              onClick={() => setInspectorTab('run')}
            >
              <Play style={{ width: 12, height: 12 }} />
              试跑
            </button>
          </div>
        </div>

        {/* Local draft recovery bar */}
        {availableDraft && (
          <div
            className="row-between"
            role="status"
            style={{
              padding: '8px 16px',
              background: 'var(--warn-soft)',
              borderBottom: '1px solid var(--sep)',
              gap: 12,
              flexWrap: 'wrap',
            }}
          >
            <div className="row" style={{ gap: 8, color: 'var(--warn)', fontSize: 12.5 }}>
              <RotateCcw style={{ width: 14, height: 14, flexShrink: 0 }} />
              <span>
                检测到未保存的本地草稿（暂存于{' '}
                <strong>{time(Math.floor(availableDraft.savedAt / 1000))}</strong>，
                {availableDraft.nodes.length} 个节点），是否恢复？
              </span>
            </div>
            <div className="row" style={{ gap: 6 }}>
              <button type="button" className="btn-sm primary" onClick={restoreDraft}>
                恢复未保存草稿
              </button>
              <button type="button" className="btn-sm ghost" onClick={discardDraft}>
                丢弃
              </button>
            </div>
          </div>
        )}

        <div className="studio-grid">
          <div className="studio-palette">
            {PALETTE_GROUPS.map((g) => (
              <div key={g.title}>
                <div className="palette-group-label">{g.title}</div>
                {g.types.map((t) => {
                  const meta = STEP_META[t]
                  const Icon = meta.icon
                  const disabledInput = t === 'input' && hasInputNode
                  return (
                    <button
                      type="button"
                      key={t}
                      draggable={!disabledInput}
                      disabled={disabledInput}
                      title={
                        disabledInput
                          ? '每条流程仅允许 1 个入口'
                          : `点击添加或拖拽「${meta.label}」到画布`
                      }
                      onDragStart={(e) => onDragStart(e, t)}
                      className="palette-item"
                      style={
                        disabledInput
                          ? { opacity: 0.48, cursor: 'not-allowed' }
                          : undefined
                      }
                      onClick={() => addNode(t)}
                    >
                      <span
                        className="palette-icon"
                        style={{ background: meta.tint, color: meta.accent }}
                      >
                        <Icon />
                      </span>
                      <div style={{ minWidth: 0, flex: 1 }}>
                        <strong>{meta.label}</strong>
                        {disabledInput && (
                          <small style={{ fontSize: 10.5, color: 'var(--tertiary)' }}>
                            每条流程仅允许 1 个入口
                          </small>
                        )}
                      </div>
                      {!disabledInput && (
                        <Plus style={{ marginLeft: 'auto', color: 'var(--tertiary)', flexShrink: 0 }} />
                      )}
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
              nodes={renderedNodes}
              edges={renderedEdges}
              nodeTypes={nodeTypes}
              edgeTypes={edgeTypes}
              onInit={(inst) => {
                rfRef.current = inst
                setZoom(inst.getViewport().zoom)
              }}
              onMove={(_, vp) => setZoom(vp.zoom)}
              onNodeDragStart={() => {
                commitTextHistory()
                dragSnapshotRef.current = {
                  snap: captureSnapshot(),
                  sig: latestRef.current.currentSig,
                }
              }}
              onNodeDragStop={() => {
                const start = dragSnapshotRef.current
                dragSnapshotRef.current = null
                if (start && start.sig !== latestRef.current.currentSig) {
                  pushHistory(start.snap)
                }
              }}
              onNodesChange={(cs) => {
                // Protect sole input node from accidental programmatic remove
                const filtered = cs.filter((c) => {
                  if (c.type !== 'remove') return true
                  const target = latestRef.current.nodes.find((n) => n.id === c.id)
                  if (target?.data.step.type === 'input' && inputNodes.length <= 1) {
                    notice('入口节点不可删除，每条流程需保留 1 个入口', 'info')
                    return false
                  }
                  return true
                })
                if (filtered.length) onNodesChange(filtered)
              }}
              onEdgesChange={(cs) => {
                onEdgesChange(cs)
              }}
              onConnect={(c) => {
                if (!c.source || !c.target) return
                if (c.source === c.target) {
                  notice('不允许节点连接到自身', 'error')
                  return
                }
                // Check if target can already reach source (would introduce a cycle)
                const adj = new Map<string, string[]>()
                for (const e of edges) {
                  const arr = adj.get(e.source) ?? []
                  arr.push(e.target)
                  adj.set(e.source, arr)
                }
                const seen = new Set<string>([c.target])
                const stack = [c.target]
                while (stack.length > 0) {
                  const cur = stack.pop()!
                  if (cur === c.source) {
                    notice('不允许形成环路连接', 'error')
                    return
                  }
                  for (const nxt of adj.get(cur) ?? []) {
                    if (!seen.has(nxt)) {
                      seen.add(nxt)
                      stack.push(nxt)
                    }
                  }
                }
                const sourceNode = nodes.find((n) => n.id === c.source)
                const isCond = sourceNode?.data.step.type === 'condition'
                const whenVal = isCond ? c.sourceHandle !== 'false' : undefined
                const normalizedSourceHandle = isCond ? (whenVal ? 'true' : 'false') : undefined

                const duplicate = edges.some(
                  (e) =>
                    e.source === c.source &&
                    e.target === c.target &&
                    (!isCond || (e.data?.when !== false) === whenVal),
                )
                if (duplicate) {
                  notice('相同连线已存在', 'info')
                  return
                }

                pushHistory()
                const newEdge: FlowEdge = {
                  id: `edge_${c.source}_${c.target}_${Date.now().toString(36)}`,
                  source: c.source,
                  target: c.target,
                  sourceHandle: normalizedSourceHandle,
                  targetHandle: c.targetHandle ?? undefined,
                  data: isCond ? { when: whenVal } : undefined,
                }
                setEdges((es) => addEdge(newEdge, es))
              }}
              fitView
              minZoom={0.1}
              fitViewOptions={{ padding: 0.18, maxZoom: 1.05 }}
              deleteKeyCode={null}
            >
              <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="var(--sep-strong)" />

              {/* Unified canvas viewport controls with live zoom percentage & smooth fitView */}
              <Panel position="bottom-left">
                <div
                  className="row"
                  style={{
                    gap: 2,
                    padding: 4,
                    borderRadius: 10,
                    background: 'var(--surface)',
                    border: '1px solid var(--sep)',
                    boxShadow: 'var(--shadow-card)',
                  }}
                >
                  <button
                    type="button"
                    className="icon-btn btn-sm"
                    title="缩小画布"
                    aria-label="缩小画布"
                    onClick={() => rfRef.current?.zoomOut({ duration: 180 })}
                  >
                    <ZoomOut />
                  </button>
                  <button
                    type="button"
                    className="ghost btn-sm mono"
                    title="点击重置为 100% 缩放"
                    style={{ minWidth: 48, paddingInline: 6, justifyContent: 'center', fontSize: 11.5 }}
                    onClick={() => rfRef.current?.zoomTo(1, { duration: 180 })}
                  >
                    {Math.round(zoom * 100)}%
                  </button>
                  <button
                    type="button"
                    className="icon-btn btn-sm"
                    title="放大画布"
                    aria-label="放大画布"
                    onClick={() => rfRef.current?.zoomIn({ duration: 180 })}
                  >
                    <ZoomIn />
                  </button>
                  <div style={{ width: 1, height: 18, background: 'var(--sep)', marginInline: 2 }} />
                  <button
                    type="button"
                    className="btn-sm ghost"
                    title="适配画布全部节点"
                    onClick={() => rfRef.current?.fitView({ padding: 0.18, maxZoom: 1.05, duration: 240 })}
                  >
                    <Maximize2 style={{ width: 13, height: 13 }} />
                    适配
                  </button>
                </div>
              </Panel>

              <MiniMap
                pannable
                zoomable
                nodeColor={(n) => {
                  const s = (n.data as NodeDisplayData | undefined)?.step
                  return s ? getStepMeta(s.type).accent : '#94a3b8'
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
                <form
                  className="form-stack"
                  onSubmit={(e) => {
                    e.preventDefault()
                    void handleExecuteRun()
                  }}
                >
                  <label>
                    <span>输入文本</span>
                    <textarea
                      rows={3}
                      value={runQuery}
                      placeholder="输入业务问题描述或上下文…"
                      onChange={(e) => setRunQuery(e.target.value)}
                    />
                  </label>

                  {needsImage && (
                    <div className="stack-sm" style={{ gap: 8 }}>
                      <span className="field-label">测试图片（切换属性 Tab 不会丢失）</span>
                      <MediaDropzone
                        compact
                        previewUrl={runImagePreview}
                        fileName={runImageName}
                        hint="上传、拖入或粘贴图片"
                        onSelect={(file, dataUrl) => {
                          setRunImagePreview(dataUrl)
                          setRunImageBase64(dataUrl.split(',')[1] ?? '')
                          setRunImageName(`${file.name} (${Math.round(file.size / 1024)} KB)`)
                          setSelectedSampleId(null)
                        }}
                        onClear={() => {
                          setRunImagePreview(undefined)
                          setRunImageBase64(undefined)
                          setRunImageName('')
                          setSelectedSampleId(null)
                        }}
                        onError={(msg) => notice(msg, 'error')}
                      />

                      {samples.length > 0 && (
                        <div className="stack-sm" style={{ gap: 4 }}>
                          <small style={{ color: 'var(--tertiary)' }}>样本图</small>
                          <div
                            style={{
                              display: 'grid',
                              gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
                              gap: 6,
                            }}
                          >
                            {samples.map((s) => {
                              const active = selectedSampleId === s.id
                              const loading = loadingSampleId === s.id
                              return (
                                <button
                                  key={s.id}
                                  type="button"
                                  disabled={loading}
                                  title={`${s.name} · ${s.scene}`}
                                  onClick={() => void handleSelectSample(s)}
                                  style={{
                                    padding: 4,
                                    borderRadius: 8,
                                    border: `1.5px solid ${active ? 'var(--accent)' : 'var(--sep)'}`,
                                    background: active ? 'var(--accent-soft)' : 'var(--surface-2)',
                                    display: 'grid',
                                    gap: 4,
                                    textAlign: 'left',
                                    minHeight: 'auto',
                                  }}
                                >
                                  <div
                                    style={{
                                      position: 'relative',
                                      aspectRatio: '16 / 10',
                                      borderRadius: 5,
                                      overflow: 'hidden',
                                      background: 'var(--fill-2)',
                                    }}
                                  >
                                    <img
                                      src={s.url}
                                      alt={s.name}
                                      style={{
                                        width: '100%',
                                        height: '100%',
                                        objectFit: 'cover',
                                        display: 'block',
                                      }}
                                    />
                                    {loading && (
                                      <div
                                        style={{
                                          position: 'absolute',
                                          inset: 0,
                                          display: 'grid',
                                          placeItems: 'center',
                                          background: 'rgba(15, 23, 42, 0.45)',
                                          color: '#fff',
                                        }}
                                      >
                                        <LoaderCircle className="animate-spin" style={{ width: 14, height: 14 }} />
                                      </div>
                                    )}
                                  </div>
                                  <span
                                    style={{
                                      fontSize: 10.5,
                                      lineHeight: 1.2,
                                      overflow: 'hidden',
                                      textOverflow: 'ellipsis',
                                      whiteSpace: 'nowrap',
                                      color: 'var(--ink-2)',
                                    }}
                                  >
                                    {s.name}
                                  </span>
                                </button>
                              )
                            })}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {dirty && (
                    <div
                      className="row"
                      style={{
                        gap: 6,
                        padding: '7px 9px',
                        borderRadius: 8,
                        background: 'var(--warn-soft)',
                        color: 'var(--warn)',
                        fontSize: 11.5,
                        lineHeight: 1.35,
                      }}
                    >
                      <AlertTriangle style={{ width: 13, height: 13, flexShrink: 0 }} />
                      <span>
                        {id
                          ? '画布有未保存改动，试跑前会提示确认保存并覆盖线上版本。'
                          : '新流程试跑前会先保存。'}
                      </span>
                    </div>
                  )}

                  {runError && (
                    <div className="inline-alert" role="alert">
                      <AlertCircle />
                      <span className="grow">{runError}</span>
                      <button
                        type="button"
                        className="icon-btn btn-sm"
                        aria-label="关闭报错"
                        onClick={() => setRunError('')}
                      >
                        <X />
                      </button>
                    </div>
                  )}

                  <div className="form-actions" style={{ marginTop: 2 }}>
                    <button type="submit" className="primary" disabled={runPending} style={{ width: '100%' }}>
                      {runPending ? <LoaderCircle className="animate-spin" /> : <Play />}
                      {runPending ? '运行中…' : !id || dirty ? '保存并试跑' : '开始试跑'}
                    </button>
                  </div>
                </form>

                {runResult && <RunResultView result={runResult} previewUrl={runImagePreview} />}
              </div>
            ) : inspectorTab === 'runs' ? (
              <div className="stack-sm">
                {pipelineRuns.length ? (
                  pipelineRuns.map((r) => (
                    <div
                      key={r.id}
                      style={{
                        border: '1px solid var(--sep)',
                        borderRadius: 10,
                        padding: 10,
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
                          <Badge tone="danger">告警</Badge>
                        ) : (
                          <Badge tone="success">完成</Badge>
                        )}
                        <small>{relativeTime(r.created)}</small>
                      </div>
                      <small style={{ color: 'var(--ink-2)' }}>
                        {r.error ??
                          r.result?.answer?.slice(0, 72) ??
                          r.result?.description?.slice(0, 72) ??
                          `${r.result?.trace?.length ?? 0} 步`}
                      </small>
                      <div className="row">
                        {r.result?.trace && (
                          <button
                            type="button"
                            className="btn-sm"
                            onClick={() => {
                              setActiveTrace(r.result?.trace)
                              notice('已高亮执行轨迹')
                            }}
                          >
                            <Sparkles />
                            轨迹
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
                  <Empty title="暂无记录" />
                )}
              </div>
            ) : selectedStep ? (
              <div className="form-stack">
                <div className="row-between">
                  <div className="row" style={{ gap: 8, minWidth: 0 }}>
                    <span
                      className="palette-icon"
                      style={{
                        background: getStepMeta(selectedStep.type).tint,
                        color: getStepMeta(selectedStep.type).accent,
                      }}
                    >
                      {(() => {
                        const Icon = getStepMeta(selectedStep.type).icon
                        return <Icon />
                      })()}
                    </span>
                    <div style={{ minWidth: 0 }}>
                      <h3>{getStepMeta(selectedStep.type).label}</h3>
                      <small className="mono">{selectedStep.id}</small>
                    </div>
                  </div>
                  <div className="row" style={{ gap: 4 }}>
                    {selectedStep.type !== 'input' && (
                      <button
                        type="button"
                        className="icon-btn btn-sm"
                        title={`克隆节点 (${CLONE_HINT})`}
                        aria-label="克隆节点"
                        onClick={() => cloneSelectedNode(selectedNode)}
                      >
                        <CopyPlus />
                      </button>
                    )}
                    <button
                      type="button"
                      className="icon-btn danger-ghost btn-sm"
                      disabled={!canDeleteSelectedNode}
                      title={canDeleteSelectedNode ? '删除节点 (Delete)' : '入口节点不可删除'}
                      aria-label="删除节点"
                      onClick={removeSelection}
                    >
                      <Trash2 />
                    </button>
                  </div>
                </div>

                {selectedTrace && (
                  <div className="result-block">
                    <div className="result-block-head">
                      <strong>本次运行产出</strong>
                      {selectedTrace.duration_ms !== undefined && (
                        <Badge tone="success">{selectedTrace.duration_ms} ms</Badge>
                      )}
                    </div>
                    {selectedTrace.output ? <Json value={selectedTrace.output} /> : <small>无输出</small>}
                  </div>
                )}

                {selectedStep.type === 'input' && (
                  <div
                    style={{
                      padding: 10,
                      borderRadius: 10,
                      background: 'var(--surface-2)',
                      border: '1px solid var(--sep)',
                      fontSize: 12,
                      color: 'var(--ink-2)',
                      lineHeight: 1.5,
                    }}
                  >
                    流程唯一入口，接收外部调用或视频流传入的图像帧与文本输入（<code>query</code>）。
                  </div>
                )}

                {selectedStep.type === 'algorithm' && (
                  <div className="stack-sm">
                    <label>
                      <span>算法</span>
                      <select
                        value={selectedStep.algorithm_id ?? ''}
                        onChange={(e) => patchStep({ algorithm_id: e.target.value })}
                      >
                        <option value="">选择算法</option>
                        {selectedStep.algorithm_id &&
                          !data.algorithms.some((a) => a.id === selectedStep.algorithm_id) && (
                            <option value={selectedStep.algorithm_id}>
                              已删除算法 ({selectedStep.algorithm_id})
                            </option>
                          )}
                        <Options items={data.algorithms} />
                      </select>
                    </label>
                    {selectedStep.algorithm_id &&
                      !data.algorithms.some((a) => a.id === selectedStep.algorithm_id) && (
                        <div className="inline-alert">
                          <AlertCircle />
                          <span>当前引用的算法已被删除，请重新选择或前往创建。</span>
                        </div>
                      )}
                    {data.algorithms.length === 0 && (
                      <div className="row-between" style={{ padding: '6px 8px', borderRadius: 8, background: 'var(--surface-2)', border: '1px solid var(--sep)' }}>
                        <small>暂无可用算法</small>
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={() => navigate('#algorithms')}
                        >
                          前往创建
                          <ArrowUpRight style={{ width: 13, height: 13 }} />
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {selectedStep.type === 'roi_crop' && (
                  <div className="form-stack">
                    <div className="pair">
                      <label>
                        <span>最大裁剪目标数</span>
                        <NumberInput
                          min={1}
                          max={8}
                          step={1}
                          integer
                          fallback={3}
                          value={Number(selectedStep.max_crops ?? 3)}
                          onChange={(val) => patchStepText({ max_crops: val })}
                          onBlurCommit={() => commitTextHistory()}
                        />
                      </label>
                      <label>
                        <span>扩边留白比例</span>
                        <NumberInput
                          min={0}
                          max={0.5}
                          step={0.05}
                          fallback={0.15}
                          value={Number(selectedStep.pad_ratio ?? 0.15)}
                          onChange={(val) => patchStepText({ pad_ratio: val })}
                          onBlurCommit={() => commitTextHistory()}
                        />
                      </label>
                    </div>
                    <label className="row" style={{ gap: 8 }}>
                      <input
                        type="checkbox"
                        checked={selectedStep.keep_full_image !== false}
                        onChange={(e) => patchStep({ keep_full_image: e.target.checked })}
                      />
                      <span>保留全景画面（全景 + 局部特写双图送入 VLM）</span>
                    </label>
                  </div>
                )}

                {selectedStep.type === 'condition' && (() => {
                  const fieldKey = selectedStep.field ?? 'score'
                  const fieldSpec = CONDITION_FIELD_CONFIG[fieldKey] ?? CONDITION_FIELD_CONFIG.score
                  const activeOp = selectedStep.op ?? fieldSpec.defaultOp
                  const opKnown = fieldSpec.ops.some((o) => o.value === activeOp)
                  const opsList = opKnown
                    ? fieldSpec.ops
                    : [...fieldSpec.ops, { value: activeOp, label: activeOp }]

                  return (
                    <>
                      <label>
                        <span>判断字段</span>
                        <select
                          value={fieldKey}
                          onChange={(e) => {
                            const f = e.target.value
                            const nextSpec = CONDITION_FIELD_CONFIG[f] ?? CONDITION_FIELD_CONFIG.score
                            patchStep({
                              field: f,
                              op: nextSpec.defaultOp,
                              value: nextSpec.defaultValue,
                            })
                          }}
                        >
                          {Object.entries(CONDITION_FIELD_CONFIG).map(([k, cfg]) => (
                            <option key={k} value={k}>
                              {cfg.label}
                            </option>
                          ))}
                        </select>
                      </label>

                      <label>
                        <span>规则操作符</span>
                        <select
                          value={activeOp}
                          onChange={(e) => {
                            const nextOp = e.target.value
                            if (nextOp === 'between') {
                              patchStep({
                                op: nextOp,
                                value: fieldKey === 'max_dwell_sec' ? [3, 15] : [0.35, 0.8],
                              })
                            } else if (nextOp === 'contains') {
                              patchStep({
                                op: nextOp,
                                value: fieldKey === 'detections' ? 'person' : '异常',
                              })
                            } else if (fieldSpec.kind === 'boolean') {
                              patchStep({
                                op: nextOp,
                                value: typeof selectedStep.value === 'boolean' ? selectedStep.value : true,
                              })
                            } else if (nextOp === 'len_gte') {
                              patchStep({ op: nextOp, value: 1 })
                            } else if (fieldSpec.kind === 'text') {
                              patchStep({
                                op: nextOp,
                                value: typeof selectedStep.value === 'string' ? selectedStep.value : '',
                              })
                            } else {
                              patchStep({
                                op: nextOp,
                                value: Array.isArray(selectedStep.value)
                                  ? Number(selectedStep.value[0] ?? fieldSpec.defaultValue)
                                  : typeof selectedStep.value === 'number'
                                    ? selectedStep.value
                                    : Number(fieldSpec.defaultValue),
                              })
                            }
                          }}
                        >
                          {opsList.map((op) => (
                            <option key={op.value} value={op.value}>
                              {op.label}
                            </option>
                          ))}
                        </select>
                      </label>

                      {fieldSpec.kind === 'boolean' ? (
                        <label>
                          <span>目标状态</span>
                          <select
                            value={String(selectedStep.value ?? true)}
                            onChange={(e) => patchStep({ value: e.target.value === 'true' })}
                          >
                            <option value="true">异常 (true)</option>
                            <option value="false">正常 (false)</option>
                          </select>
                        </label>
                      ) : activeOp === 'between' ? (
                        <div className="pair">
                          <label>
                            <span>下限 (含)</span>
                            <NumberInput
                              min={fieldSpec.min}
                              max={fieldSpec.max}
                              step={fieldSpec.step ?? 0.05}
                              fallback={fieldKey === 'max_dwell_sec' ? 3 : 0.35}
                              value={
                                Array.isArray(selectedStep.value)
                                  ? Number(selectedStep.value[0])
                                  : 0.35
                              }
                              onChange={(lo) => {
                                const hi = Array.isArray(selectedStep.value)
                                  ? Number(selectedStep.value[1])
                                  : 0.8
                                patchStepText({ value: [lo, hi] })
                              }}
                              onBlurCommit={() => commitTextHistory()}
                            />
                          </label>
                          <label>
                            <span>上限 (不含)</span>
                            <NumberInput
                              min={fieldSpec.min}
                              max={fieldSpec.max}
                              step={fieldSpec.step ?? 0.05}
                              fallback={fieldKey === 'max_dwell_sec' ? 15 : 0.8}
                              value={
                                Array.isArray(selectedStep.value)
                                  ? Number(selectedStep.value[1])
                                  : 0.8
                              }
                              onChange={(hi) => {
                                const lo = Array.isArray(selectedStep.value)
                                  ? Number(selectedStep.value[0])
                                  : 0.35
                                patchStepText({ value: [lo, hi] })
                              }}
                              onBlurCommit={() => commitTextHistory()}
                            />
                          </label>
                        </div>
                      ) : fieldSpec.kind === 'text' || activeOp === 'contains' ? (
                        <label>
                          <span>匹配值</span>
                          <input
                            type="text"
                            value={String(selectedStep.value ?? '')}
                            onFocus={beginTextEdit}
                            onChange={(e) => patchStepText({ value: e.target.value })}
                            onBlur={commitTextHistory}
                            placeholder={fieldKey === 'detections' ? '如 person / fire / smoke' : '输入关键词'}
                          />
                        </label>
                      ) : (
                        <label>
                          <span>{activeOp === 'len_gte' ? '最少目标数量' : '阈值'}</span>
                          <NumberInput
                            min={activeOp === 'len_gte' ? 0 : fieldSpec.min}
                            max={activeOp === 'len_gte' ? 999 : fieldSpec.max}
                            step={activeOp === 'len_gte' ? 1 : (fieldSpec.step ?? 0.05)}
                            integer={activeOp === 'len_gte'}
                            fallback={activeOp === 'len_gte' ? 1 : Number(fieldSpec.defaultValue)}
                            value={Number(selectedStep.value ?? fieldSpec.defaultValue)}
                            onChange={(val) => patchStepText({ value: val })}
                            onBlurCommit={() => commitTextHistory()}
                          />
                        </label>
                      )}

                      <small style={{ color: 'var(--tertiary)', lineHeight: 1.45 }}>
                        点击连线标签切换「是 / 否」分支。
                      </small>
                    </>
                  )
                })()}

                {selectedStep.type === 'kb_retrieve' && (
                  <div className="stack-sm">
                    <label>
                      <span>知识库</span>
                      <select
                        value={selectedStep.kb_id ?? ''}
                        onChange={(e) => patchStep({ kb_id: e.target.value })}
                      >
                        <option value="">选择知识库</option>
                        {selectedStep.kb_id &&
                          !data['knowledge-bases'].some((k) => k.id === selectedStep.kb_id) && (
                            <option value={selectedStep.kb_id}>
                              已删除知识库 ({selectedStep.kb_id})
                            </option>
                          )}
                        <Options items={data['knowledge-bases']} />
                      </select>
                    </label>
                    {selectedStep.kb_id &&
                      !data['knowledge-bases'].some((k) => k.id === selectedStep.kb_id) && (
                        <div className="inline-alert">
                          <AlertCircle />
                          <span>引用的知识库已删除，请重新选择。</span>
                        </div>
                      )}
                    {data['knowledge-bases'].length === 0 && (
                      <div className="row-between" style={{ padding: '6px 8px', borderRadius: 8, background: 'var(--surface-2)', border: '1px solid var(--sep)' }}>
                        <small>暂无可用知识库</small>
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={() => navigate('#knowledge')}
                        >
                          前往创建
                          <ArrowUpRight style={{ width: 13, height: 13 }} />
                        </button>
                      </div>
                    )}
                    <label>
                      <span>Top-K 召回条数</span>
                      <NumberInput
                        min={1}
                        max={20}
                        step={1}
                        integer
                        fallback={3}
                        value={Number(selectedStep.top_k ?? 3)}
                        onChange={(val) => patchStepText({ top_k: val })}
                        onBlurCommit={() => commitTextHistory()}
                      />
                    </label>
                  </div>
                )}

                {selectedStep.type === 'webhook_push' && (
                  <div className="stack-sm">
                    <label>
                      <span>回调通道</span>
                      <select
                        value={selectedStep.webhook_id ?? ''}
                        onChange={(e) => patchStep({ webhook_id: e.target.value })}
                      >
                        <option value="">选择通道</option>
                        {selectedStep.webhook_id &&
                          !data.webhooks.some((w) => w.id === selectedStep.webhook_id) && (
                            <option value={selectedStep.webhook_id}>
                              已删除通道 ({selectedStep.webhook_id})
                            </option>
                          )}
                        <Options items={data.webhooks} />
                      </select>
                    </label>
                    {selectedStep.webhook_id &&
                      !data.webhooks.some((w) => w.id === selectedStep.webhook_id) && (
                        <div className="inline-alert">
                          <AlertCircle />
                          <span>引用的回调通道已删除，请重新选择或新建通道。</span>
                        </div>
                      )}
                    {data.webhooks.length === 0 && (
                      <div className="row-between" style={{ padding: '6px 8px', borderRadius: 8, background: 'var(--surface-2)', border: '1px solid var(--sep)' }}>
                        <small>暂无回调通道</small>
                        <button
                          type="button"
                          className="btn-sm ghost"
                          onClick={() => navigate('#platform')}
                        >
                          前往创建
                          <ArrowUpRight style={{ width: 13, height: 13 }} />
                        </button>
                      </div>
                    )}
                    <label>
                      <span>事件名</span>
                      <input
                        value={selectedStep.event ?? 'pipeline.push'}
                        onFocus={beginTextEdit}
                        onChange={(e) => patchStepText({ event: e.target.value })}
                        onBlur={commitTextHistory}
                        placeholder="pipeline.push"
                      />
                    </label>
                  </div>
                )}

                {(selectedStep.type === 'llm_reason' || selectedStep.type === 'vlm_analyze') && (() => {
                  const isVlm = selectedStep.type === 'vlm_analyze'
                  const templates = isVlm ? VLM_PROMPT_TEMPLATES : LLM_PROMPT_TEMPLATES
                  const selectedModelObj = data.models.find((m) => m.id === selectedStep.model)
                  const missingModel = Boolean(selectedStep.model && !selectedModelObj)
                  const disabledModel = Boolean(selectedModelObj?.disabled)
                  const unsupportedVisionModel = Boolean(
                    isVlm && selectedModelObj && !modelSupportsVision(selectedModelObj),
                  )

                  return (
                    <div className="stack-sm">
                      <label>
                        <span>{isVlm ? '视觉大模型 (VLM)' : '推理大模型 (LLM)'}</span>
                        <select
                          value={selectedStep.model ?? ''}
                          onChange={(e) => patchStep({ model: e.target.value })}
                        >
                          <option value="">选择模型</option>
                          {missingModel && (
                            <option value={selectedStep.model}>
                              已删除模型 ({selectedStep.model})
                            </option>
                          )}
                          <Options
                            items={data.models
                              .filter(
                                (m) =>
                                  (isVlm
                                    ? modelSupportsVision(m)
                                    : !m.type || ['llm', 'vlm'].includes(m.type)) &&
                                  (!m.disabled || m.id === selectedStep.model),
                              )
                              .concat(
                                unsupportedVisionModel && selectedModelObj
                                  ? [selectedModelObj]
                                  : [],
                              )
                              .map((m) => ({
                                ...m,
                                name: `${m.name}${m.type ? ` [${m.type.toUpperCase()}]` : ''}${m.disabled ? '（已禁用）' : ''}${isVlm && !modelSupportsVision(m) ? '（不支持视觉）' : ''}`,
                              }))}
                          />
                        </select>
                      </label>

                      {unsupportedVisionModel && (
                        <div className="inline-alert">
                          <AlertTriangle />
                          <span>该模型不支持图片/视觉输入，无法用于 VLM 视觉分析节点，请重新选择多模态模型。</span>
                        </div>
                      )}

                      {missingModel && (
                        <div className="inline-alert">
                          <AlertCircle />
                          <span>当前引用的模型已被删除，请重新选择。</span>
                        </div>
                      )}
                      {disabledModel && (
                        <div className="inline-alert">
                          <AlertTriangle />
                          <span>该模型当前已禁用，运行将失败。请切换模型或前往模型广场启用。</span>
                        </div>
                      )}
                      {enabledChatModels.length === 0 && (
                        <div className="row-between" style={{ padding: '6px 8px', borderRadius: 8, background: 'var(--surface-2)', border: '1px solid var(--sep)' }}>
                          <small>暂无已启用的对话/视觉模型</small>
                          <button
                            type="button"
                            className="btn-sm ghost"
                            onClick={() => navigate('#models')}
                          >
                            前往创建
                            <ArrowUpRight style={{ width: 13, height: 13 }} />
                          </button>
                        </div>
                      )}

                      <div className="stack-sm" style={{ gap: 6 }}>
                        <div className="row-between">
                          <span className="field-label" style={{ margin: 0 }}>
                            Prompt 提示词
                          </span>
                          <DropdownMenu
                            ariaLabel="填入推荐 Prompt 模板"
                            trigger={
                              <span className="row" style={{ gap: 4, fontSize: 11.5 }}>
                                <Wand2 style={{ width: 12, height: 12 }} />
                                <span>填入推荐模板</span>
                              </span>
                            }
                            items={templates.map((tpl) => ({
                              label: tpl.label,
                              onClick: async () => {
                                if (selectedStep.prompt?.trim()) {
                                  const ok = await confirm({
                                    title: '覆盖当前 Prompt？',
                                    message: `填入「${tpl.label}」将替换当前已编写的 Prompt 内容，是否继续？`,
                                    confirmText: '覆盖填入',
                                    cancelText: '取消',
                                    tone: 'warning',
                                  })
                                  if (!ok) return
                                }
                                patchStep({ prompt: tpl.prompt })
                                notice(`已填入模板：${tpl.label}`, 'success')
                              },
                            }))}
                          />
                        </div>
                        <textarea
                          rows={5}
                          value={selectedStep.prompt ?? ''}
                          placeholder={
                            isVlm
                              ? '返回 JSON: { confirmed, risk_level, description }'
                              : '输入推理总结提示词…'
                          }
                          onFocus={beginTextEdit}
                          onChange={(e) => patchStepText({ prompt: e.target.value || undefined })}
                          onBlur={commitTextHistory}
                        />
                      </div>

                      {/* Upstream available context variables guide */}
                      <div
                        style={{
                          padding: '8px 10px',
                          borderRadius: 9,
                          background: 'var(--surface-2)',
                          border: '1px solid var(--sep)',
                          display: 'grid',
                          gap: 5,
                        }}
                      >
                        <small style={{ fontWeight: 600, color: 'var(--ink-strong)' }}>
                          上游自动注入上下文说明
                        </small>
                        <div style={{ display: 'grid', gap: 4 }}>
                          {UPSTREAM_VARIABLES.map((v) => {
                            const active = v.sources.some((src) => upstreamTypes.has(src))
                            return (
                              <div
                                key={v.key}
                                className="row"
                                style={{
                                  gap: 6,
                                  fontSize: 11.5,
                                  color: active ? 'var(--ink-2)' : 'var(--tertiary)',
                                }}
                              >
                                <span
                                  style={{
                                    width: 6,
                                    height: 6,
                                    borderRadius: 999,
                                    flexShrink: 0,
                                    background: active ? 'var(--ok-dot)' : 'var(--sep-strong)',
                                  }}
                                  title={active ? '当前节点上游已连通此产出' : '未在上游连入此类型节点'}
                                />
                                <code style={{ fontSize: 11 }}>{v.key}</code>
                                <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                  {v.desc}
                                </span>
                              </div>
                            )
                          })}
                        </div>
                      </div>
                    </div>
                  )
                })()}
              </div>
            ) : selectedEdge ? (
              <div className="form-stack">
                <div className="row-between">
                  <h3>连线属性</h3>
                  <button
                    type="button"
                    className="icon-btn danger-ghost btn-sm"
                    title="删除连线 (Delete)"
                    aria-label="删除连线"
                    onClick={removeSelection}
                  >
                    <Trash2 />
                  </button>
                </div>
                {isConditionEdge(selectedEdge) ? (
                  <label>
                    <span>条件分支出口</span>
                    <select
                      value={String(selectedEdge.data?.when !== false)}
                      onChange={(e) => {
                        pushHistory()
                        const val = e.target.value === 'true'
                        setEdges((es) =>
                          es.map((x) =>
                            x.id === selectedEdge.id
                              ? {
                                  ...x,
                                  sourceHandle: val ? 'true' : 'false',
                                  data: { ...x.data, when: val },
                                }
                              : x,
                          ),
                        )
                      }}
                    >
                      <option value="true">是 · 条件满足（绿出口）</option>
                      <option value="false">否 · 条件不满足（橙出口）</option>
                    </select>
                  </label>
                ) : (
                  <small style={{ color: 'var(--muted)' }}>
                    普通顺序连线：{selectedEdge.source} → {selectedEdge.target}
                  </small>
                )}
              </div>
            ) : (
              <div className="stack-sm">
                <div className="row-between">
                  <h3>拓扑校验</h3>
                  <small>
                    {nodes.length} 节点 / {edges.length} 连线
                  </small>
                </div>
                {issues.length > 0 ? (
                  <div className="stack-sm" style={{ gap: 6 }}>
                    {issues.map((item) => (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => item.nodeId && focusNode(item.nodeId, true)}
                        style={{
                          width: '100%',
                          justifyContent: 'flex-start',
                          textAlign: 'left',
                          padding: '8px 10px',
                          gap: 8,
                          borderRadius: 9,
                          border: `1px solid ${
                            item.severity === 'error' ? 'var(--danger-soft)' : 'var(--warn-soft)'
                          }`,
                          background:
                            item.severity === 'error' ? 'var(--danger-soft)' : 'var(--warn-soft)',
                          color: item.severity === 'error' ? 'var(--danger)' : 'var(--warn)',
                          fontSize: 12,
                          whiteSpace: 'normal',
                          cursor: item.nodeId ? 'pointer' : 'default',
                        }}
                      >
                        {item.severity === 'error' ? (
                          <AlertCircle style={{ width: 14, height: 14, flexShrink: 0 }} />
                        ) : (
                          <AlertTriangle style={{ width: 14, height: 14, flexShrink: 0 }} />
                        )}
                        <span style={{ flex: 1 }}>{item.message}</span>
                        {item.nodeId && <span style={{ fontSize: 11 }}>定位 →</span>}
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="row">
                    <Badge tone="success">
                      <CheckCircle2 /> 校验通过
                    </Badge>
                  </div>
                )}
                <small style={{ color: 'var(--tertiary)', lineHeight: 1.5 }}>
                  选择节点或连线进行编辑
                </small>
              </div>
            )}
          </aside>
        </div>
      </section>

      {inspectRun && (
        <Drawer
          title="执行详情"
          subtitle={`${inspectRun.id.slice(0, 12)} · ${time(inspectRun.created)}`}
          close={() => setInspectRun(undefined)}
        >
          <RunResultView result={inspectRun.result} error={inspectRun.error} />
        </Drawer>
      )}
    </div>
  )
}
