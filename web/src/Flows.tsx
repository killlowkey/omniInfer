import { useState } from 'react'
import {
  ReactFlow,
  Background,
  Controls,
  addEdge,
  useEdgesState,
  useNodesState,
  MarkerType,
  Position,
  type Node,
  type Edge,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { Play, Plus, Save } from 'lucide-react'
import { request, save, type Pipeline, type Step } from './api'
import { Action, Delete, Form, Json, Modal, Options, readImage, str, Upload, useConsole } from './ui'

const names = {
  input: '输入',
  algorithm: '算法检测',
  condition: '条件判断',
  roi_crop: '区域裁剪',
  kb_retrieve: '知识检索',
  vlm_analyze: '视觉复核',
  llm_reason: '模型推理',
  webhook_push: '回调通知',
}
type Block = Node<{ step: Step }>
type Link = Edge<{ when?: boolean }>
const arrow = { type: MarkerType.ArrowClosed, color: '#5583ef' }
function block(step: Step, i: number): Block {
  return {
    id: step.id,
    position: { x: step.x ?? (i % 3) * 230, y: step.y ?? Math.floor(i / 3) * 140 },
    sourcePosition: Position.Right,
    targetPosition: Position.Left,
    data: { step },
  }
}
function blank(): Pipeline {
  return { id: '', name: '', nodes: [{ id: '0', type: 'input' }], edges: [] }
}

export default function Flows() {
  const { data, refresh, notice } = useConsole()
  const list = data.pipelines
  const initial =
    list.find((p) => p.id === location.hash.split('/')[1]) ??
    list.find((p) => p.id === 'security') ??
    list[0] ??
    blank()
  const [id, setId] = useState(initial.id),
    [name, setName] = useState(initial.name)
  const [dirty, setDirty] = useState(false),
    [run, setRun] = useState(false),
    [result, setResult] = useState<unknown>()
  const [type, setType] = useState<Step['type']>('algorithm')
  const [view, reset] = useState(0)
  function links(p: Pipeline): Link[] {
    return p.edges.map((e, i) => ({
      id: 'edge' + i,
      source: e.source,
      target: e.target,
      data: { when: e.when },
    }))
  }
  const [nodes, setNodes, changeNodes] = useNodesState<Block>(initial.nodes.map(block))
  const [edges, setEdges, changeEdges] = useEdgesState<Link>(links(initial))
  const node = nodes.find((n) => n.selected),
    step = node?.data.step,
    edge = edges.find((e) => e.selected)
  const current = list.find((p) => p.id === id)
  function load(p: Pipeline, force = false) {
    if (!force && dirty && !confirm('放弃未保存的修改？')) return
    setId(p.id)
    setName(p.name)
    setNodes(p.nodes.map(block))
    setEdges(links(p))
    setDirty(false)
    reset((v) => v + 1)
  }
  function patch(fields: Partial<Step>) {
    setDirty(true)
    setNodes((ns) =>
      ns.map((n) => (n === node ? { ...n, data: { step: { ...n.data.step, ...fields } } } : n)),
    )
  }
  function add() {
    const step: Step = { id: 'n' + Date.now(), type }
    if (type === 'algorithm') step.algorithm_id = data.algorithms[0]?.id
    if (type === 'condition') Object.assign(step, { field: 'score', op: 'gte', value: 0.5 })
    if (type === 'kb_retrieve') step.kb_id = data['knowledge-bases'][0]?.id
    if (type === 'webhook_push') step.webhook_id = data.webhooks[0]?.id
    if (type === 'llm_reason' || type === 'vlm_analyze') step.model = data.models[0]?.id
    setNodes([
      ...nodes.map((n) => ({ ...n, selected: false })),
      { ...block(step, nodes.length), selected: true },
    ])
    setEdges(edges.map((e) => ({ ...e, selected: false })))
    setDirty(true)
    reset((v) => v + 1)
  }
  function removeSelection() {
    setNodes(nodes.filter((n) => n !== node))
    setEdges(edges.filter((e) => e !== edge && e.source !== node?.id && e.target !== node?.id))
    setDirty(true)
  }
  const visuals = nodes.map((n) => {
    const s = n.data.step
    return {
      ...n,
      data: {
        ...n.data,
        label: (
          <>
            <strong>{names[s.type]}</strong>
            <small>
              {s.algorithm_id ||
                s.model ||
                s.kb_id ||
                s.webhook_id ||
                (s.field ? s.field + ' ' + (s.op === 'eq' ? '=' : '≥') + ' ' + s.value : s.type)}
            </small>
          </>
        ),
      },
    }
  })
  const condition = (e: Link) => nodes.find((n) => n.id === e.source)?.data.step.type === 'condition'
  return (
    <section className="stack">
      <div className="heading">
        <div className="row">
          <select
            aria-label="加载流程模板"
            value={id}
            onChange={(e) => load(list.find((p) => p.id === e.target.value) ?? blank())}
          >
            <option value="">新建流程</option>
            <Options items={list} />
          </select>
          <input
            aria-label="流程名称"
            value={name}
            placeholder="流程名称"
            onChange={(e) => {
              setName(e.target.value)
              setDirty(true)
            }}
          />
        </div>
        <div className="row">
          {current && (
            <button
              onClick={() => {
                setId('')
                setName(name + ' 副本')
                setDirty(true)
              }}
            >
              复制为新流程
            </button>
          )}
          {current && <Delete kind="pipelines" item={current} done={() => load(blank(), true)} />}
          <Action
            run={async () => {
              if (!name.trim()) throw Error('请输入流程名称')
              const saved = await save('pipelines', {
                id,
                name,
                nodes: nodes.map((n) => ({ ...n.data.step, ...n.position })),
                edges: edges.map((e) => ({ source: e.source, target: e.target, when: e.data?.when })),
              })
              setId(saved.id)
              setDirty(false)
              refresh()
              notice('流程已保存')
            }}
          >
            <Save />
            {dirty ? '保存修改' : '保存'}
          </Action>
          <button
            className="primary"
            disabled={!id || dirty}
            onClick={() => {
              setRun(true)
              setResult(undefined)
            }}
          >
            <Play />
            运行
          </button>
        </div>
      </div>
      <div className="workspace">
        <div className="canvas">
          <ReactFlow
            key={view}
            nodes={visuals}
            edges={edges.map((e) => ({
              ...e,
              label: condition(e) ? (e.data?.when === false ? '否' : '是') : undefined,
              markerEnd: arrow,
            }))}
            onNodesChange={(cs) => {
              changeNodes(cs)
              if (cs.some((c) => c.type === 'remove' || c.type === 'position')) setDirty(true)
            }}
            onEdgesChange={(cs) => {
              changeEdges(cs)
              if (cs.some((c) => c.type === 'remove')) setDirty(true)
            }}
            onConnect={(c) => {
              setEdges((es) => addEdge(c, es))
              setDirty(true)
            }}
            fitView
            fitViewOptions={{ padding: 0.13, maxZoom: 1.15 }}
          >
            <Background gap={18} />
            <Controls />
          </ReactFlow>
        </div>
        <aside className="stack">
          <h3>节点工具</h3>
          <div className="row">
            <select
              aria-label="节点类型"
              value={type}
              onChange={(e) => setType(e.target.value as Step['type'])}
            >
              {Object.entries(names).map(([k, v]) => (
                <option value={k} key={k}>
                  {v}
                </option>
              ))}
            </select>
            <button onClick={add}>
              <Plus />
              添加
            </button>
          </div>
          <small>拖动节点调整布局，从右侧圆点连到下一个节点左侧。选中节点或连线可编辑。</small>
          {step && (
            <>
              <h3>{names[step.type]}</h3>
              {step.type === 'algorithm' && (
                <label>
                  算法
                  <select
                    value={step.algorithm_id ?? ''}
                    onChange={(e) => patch({ algorithm_id: e.target.value })}
                  >
                    <option value="">选择算法</option>
                    <Options items={data.algorithms} />
                  </select>
                </label>
              )}
              {step.type === 'condition' && (
                <>
                  <label>
                    判断字段
                    <select
                      value={step.field}
                      onChange={(e) =>
                        patch(
                          e.target.value === 'score'
                            ? { field: 'score', op: 'gte', value: 0.5 }
                            : { field: 'confirmed', op: 'eq', value: true },
                        )
                      }
                    >
                      <option>score</option>
                      <option>confirmed</option>
                    </select>
                  </label>
                  {step.field === 'score' ? (
                    <>
                      <label>
                        比较方式
                        <select value={step.op} onChange={(e) => patch({ op: e.target.value })}>
                          <option value="gte">大于等于</option>
                          <option value="eq">等于</option>
                        </select>
                      </label>
                      <label>
                        阈值
                        <input
                          type="number"
                          step="0.01"
                          value={Number(step.value)}
                          onChange={(e) => patch({ value: Number(e.target.value) })}
                        />
                      </label>
                    </>
                  ) : (
                    <label>
                      确认结果
                      <select
                        value={String(step.value)}
                        onChange={(e) => patch({ value: e.target.value === 'true' })}
                      >
                        <option>true</option>
                        <option>false</option>
                      </select>
                    </label>
                  )}
                </>
              )}
              {step.type === 'kb_retrieve' && (
                <>
                  <label>
                    知识库
                    <select value={step.kb_id ?? ''} onChange={(e) => patch({ kb_id: e.target.value })}>
                      <option value="">选择知识库</option>
                      <Options items={data['knowledge-bases']} />
                    </select>
                  </label>
                  <label>
                    召回数量
                    <input
                      type="number"
                      min="1"
                      value={step.top_k ?? 3}
                      onChange={(e) => patch({ top_k: Number(e.target.value) })}
                    />
                  </label>
                </>
              )}
              {step.type === 'webhook_push' && (
                <>
                  <label>
                    回调
                    <select
                      value={step.webhook_id ?? ''}
                      onChange={(e) => patch({ webhook_id: e.target.value })}
                    >
                      <option value="">选择回调</option>
                      <Options items={data.webhooks} />
                    </select>
                  </label>
                  <label>
                    事件名称
                    <input
                      value={step.event ?? 'pipeline.push'}
                      onChange={(e) => patch({ event: e.target.value })}
                    />
                  </label>
                </>
              )}
              {['llm_reason', 'vlm_analyze'].includes(step.type) && (
                <>
                  <label>
                    模型
                    <select value={step.model ?? ''} onChange={(e) => patch({ model: e.target.value })}>
                      <option value="">选择模型</option>
                      <Options items={data.models} />
                    </select>
                  </label>
                  <label>
                    提示词
                    <textarea
                      value={step.prompt ?? ''}
                      onChange={(e) => patch({ prompt: e.target.value || undefined })}
                    />
                  </label>
                </>
              )}
            </>
          )}
          {edge && condition(edge) && (
            <label>
              分支
              <select
                value={String(edge.data?.when ?? true)}
                onChange={(e) => {
                  setEdges(
                    edges.map((x) => (x === edge ? { ...x, data: { when: e.target.value === 'true' } } : x)),
                  )
                  setDirty(true)
                }}
              >
                <option value="true">条件成立</option>
                <option value="false">条件不成立</option>
              </select>
            </label>
          )}
          {(node || edge) && <button onClick={removeSelection}>删除选中项</button>}
        </aside>
      </div>
      {run && (
        <Modal title={'运行 · ' + name} close={() => setRun(false)}>
          <Form
            label="开始运行"
            submit={async (f) => {
              setResult(undefined)
              setResult(
                await request('pipelines/' + id + '/run', {
                  query: str(f, 'query'),
                  image: await readImage(f),
                }),
              )
              refresh()
            }}
          >
            <label>
              输入内容
              <textarea
                name="query"
                defaultValue={id === 'quality' ? '发现缺陷，如何处理？' : '人员入侵后如何处置？'}
              />
            </label>
            <Upload />
          </Form>
          <Json value={result} />
        </Modal>
      )}
    </section>
  )
}
