import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react'
import {
  Ban,
  CheckCircle2,
  Play,
  Plus,
  Power,
  RefreshCw,
  Save,
  Search,
  Trash2,
} from 'lucide-react'
import {
  ApiError,
  deletePlugin,
  fetchSampleAsBase64,
  getEngines,
  getSampleManifest,
  listPlugins,
  remove,
  request,
  save,
  savePlugin,
  setEngineDisabled,
  type EngineDescriptor,
  type EnginesResponse,
  type InferResult,
  type PluginInfo,
  type SampleImage,
} from './api'
import { Badge, DetectionList, ENGINE_LABEL, useConsole } from './ui'
import { Pagination, usePagination } from './Pagination'

const PLUGIN_TEMPLATE = (name: string) => `from typing import Any, ClassVar
from omni_worker.engines import (
    AlgorithmPlugin,
    Data,
    OnnxEngine,
    annotate_frame,
    decode,
    encode,
    find_default_onnx_weight,
    should_annotate,
)
from omni_worker.schemas import AlgorithmSpec


class Plugin(AlgorithmPlugin):
    name = "${name}"
    description = ""
    version = "1.0.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "threshold": {"type": "number", "default": 0.3, "label": "阈值"},
    }

    def infer(self, data: Data) -> Data:
        if not data.get("image"):
            return {"detections": [], "score": 0.0}
        frame = decode(data["image"])
        weight = find_default_onnx_weight()
        if not weight:
            return {"detections": [], "score": 0.0}
        det = OnnxEngine(
            AlgorithmSpec(
                id="_custom_base",
                name="base",
                engine="onnx",
                path=str(weight),
                threshold=self.spec.threshold or 0.3,
            ),
            path_override=weight,
        )
        res = det.infer({"image": data["image"]})
        detections = res.get("detections", [])
        out: Data = {
            "detections": detections,
            "score": max((float(d["score"]) for d in detections), default=0.0),
            "engine": f"plugin:{self.name}",
            "custom_count": len(detections),
        }
        if should_annotate(data, self.spec):
            out["annotated_image"] = encode(
                annotate_frame(frame, detections, hud_text=f"{self.name.upper()} | {len(detections)}")
            )
        return out
`

const STATUS_LABEL: Record<string, { label: string; tone: 'success' | 'info' | 'warning' | 'neutral' }> = {
  native: { label: '原生', tone: 'success' },
  onnx_compat: { label: 'ONNX 兼容', tone: 'info' },
  remote_ready: { label: 'API 就绪', tone: 'info' },
  sdk_ready: { label: 'SDK 就绪', tone: 'neutral' },
  unavailable: { label: '未安装', tone: 'warning' },
  offline: { label: '离线', tone: 'warning' },
}

const DEFAULT_MODEL_BY_ENGINE: Record<string, string | undefined> = {
  local_vision: undefined,
  openai: 'gpt-4o-mini',
  anthropic: 'claude-sonnet-4-20250514',
  deepseek: 'deepseek-chat',
  dashscope: 'qwen2.5-vl-72b-instruct',
  zhipu: 'glm-4v-plus',
  volcengine: 'doubao-1-5-vision-pro-32k',
  moonshot: 'moonshot-v1-8k',
  siliconflow: 'Qwen/Qwen2.5-VL-72B-Instruct',
  spark: 'generalv3.5',
  ollama: 'qwen3-vl:2b',
  vllm: 'Qwen/Qwen2.5-7B-Instruct',
  sglang: 'Qwen/Qwen2.5-7B-Instruct',
  lmdeploy: 'Qwen/Qwen2.5-7B-Instruct',
  mindie: 'Qwen/Qwen2.5-7B-Instruct',
  xinference: 'qwen2.5-instruct',
  tensorrt_llm: 'Qwen/Qwen2.5-7B-Instruct',
  llama_cpp: 'qwen2.5-7b-instruct',
}

export function defaultModelForEngine(engineId: string): string | undefined {
  if (engineId in DEFAULT_MODEL_BY_ENGINE) return DEFAULT_MODEL_BY_ENGINE[engineId]
  return 'gpt-4o-mini'
}

export function EngineMatrix({ onQuickAdd }: { onQuickAdd?: (eng: EngineDescriptor) => void }) {
  const { refresh, notice } = useConsole()
  const [info, setInfo] = useState<EnginesResponse>()
  const [tab, setTab] = useState<'all' | 'domestic' | 'cv' | 'llm'>('all')
  const [q, setQ] = useState('')
  const [busyId, setBusyId] = useState('')
  const [toggleId, setToggleId] = useState('')

  const reloadEngines = useCallback((signal?: AbortSignal) => {
    getEngines(signal)
      .then(setInfo)
      .catch(() => {})
  }, [])

  useEffect(() => {
    const ctrl = new AbortController()
    reloadEngines(ctrl.signal)
    return () => ctrl.abort()
  }, [reloadEngines])

  async function toggleEngine(eng: EngineDescriptor) {
    setToggleId(eng.id)
    try {
      const nextDisabled = !eng.disabled
      const res = await setEngineDisabled(eng.id, nextDisabled)
      reloadEngines()
      refresh()
      notice(
        nextDisabled
          ? `已禁用 ${eng.name}${res.affected_models > 0 ? `（联动禁用 ${res.affected_models} 个模型）` : ''}`
          : `已启用 ${eng.name}`,
        'success',
      )
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setToggleId('')
    }
  }

  const list = (info?.engines ?? []).filter((e) => {
    if (tab === 'domestic' && !e.domestic) return false
    if (tab === 'cv' && !(e.category === 'cv_general' || e.category === 'cv_domestic' || e.category === 'custom'))
      return false
    if (tab === 'llm' && !e.category.startsWith('llm_')) return false
    if (!q.trim()) return true
    const needle = q.toLowerCase()
    return `${e.name} ${e.id} ${e.vendor}`.toLowerCase().includes(needle)
  })

  const paged = usePagination(list, {
    defaultPageSize: 12,
    pageSizeOptions: [12, 24, 48],
    resetDeps: [tab, q],
  })

  async function quickCreate(eng: EngineDescriptor) {
    if (eng.disabled) {
      notice(`${eng.name} 已禁用，请先启用引擎`, 'error')
      return
    }
    if (onQuickAdd) {
      onQuickAdd(eng)
      return
    }
    setBusyId(eng.id)
    try {
      const isLlm = eng.category.startsWith('llm_')
      if (isLlm) {
        await save('models', {
          id: `model-${eng.id}`.replace(/[^a-zA-Z0-9_-]/g, '-'),
          name: `${eng.name}`,
          type: eng.id === 'local_vision' || eng.id === 'ollama' ? 'vlm' : 'llm',
          engine: eng.id,
          model: defaultModelForEngine(eng.id),
          base_url: eng.default_base_url || undefined,
          key_env: eng.default_key_env || undefined,
        })
        notice(`已接入 ${eng.name}`, 'success')
      } else {
        await save('algorithms', {
          id: `alg-${eng.id}`.replace(/[^a-zA-Z0-9_-]/g, '-'),
          name: `${eng.name}`,
          engine: eng.id,
          path: eng.id === 'plugin' || eng.id === 'http' || eng.id === 'triton' ? undefined : 'weights/yolov8n.onnx',
          plugin: eng.id === 'plugin' ? 'intrusion' : undefined,
          url:
            eng.id === 'triton'
              ? 'http://127.0.0.1:8000/v2/models/yolo/infer'
              : eng.id === 'http'
                ? 'http://127.0.0.1:9000/detect'
                : undefined,
          threshold: 0.28,
          annotate: true,
        })
        notice(`已接入 ${eng.name}`, 'success')
      }
      refresh()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setBusyId('')
    }
  }

  return (
    <>
      <section className="surface surface-tight">
      <div className="toolbar">
        <div className="row">
          <div className="tabs" role="tablist">
            {[
              ['all', `全部 (${info?.engines.length ?? 0})`],
              ['domestic', '国产'],
              ['cv', '视觉'],
              ['llm', '大模型'],
            ].map(([k, label]) => (
              <button
                key={k}
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={tab === k}
                onClick={() => setTab(k as typeof tab)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="search-box">
            <Search />
            <input
              type="search"
              placeholder="筛选引擎"
              aria-label="筛选引擎"
              value={q}
              onChange={(e) => setQ(e.target.value)}
            />
          </div>
        </div>
        {info?.ort_providers?.length ? (
          <span className="mono-pill">{info.ort_providers.join(' / ')}</span>
        ) : null}
      </div>

      <div className="surface-body">
        <div className="engine-grid">
          {paged.pageItems.map((eng) => {
            const st = STATUS_LABEL[eng.runtime_status] ?? STATUS_LABEL.sdk_ready
            const isDisabled = Boolean(eng.disabled)
            return (
              <div key={eng.id} className={`engine-card${isDisabled ? ' is-disabled' : ''}`}>
                <div className="row-between" style={{ alignItems: 'flex-start' }}>
                  <div style={{ minWidth: 0 }}>
                    <strong style={{ fontSize: 15, display: 'block', lineHeight: 1.35 }}>
                      {eng.name}
                    </strong>
                    <small style={{ marginTop: 2 }}>{eng.vendor}</small>
                  </div>
                  <button
                    type="button"
                    className="mkt-card-plus"
                    disabled={isDisabled || busyId === eng.id}
                    title={isDisabled ? '引擎已禁用' : `快速接入 ${eng.name}`}
                    aria-label={`接入 ${eng.name}`}
                    onClick={() => void quickCreate(eng)}
                  >
                    <Plus />
                  </button>
                </div>

                <div className="row" style={{ gap: 6 }}>
                  {isDisabled ? (
                    <Badge tone="danger">已禁用</Badge>
                  ) : (
                    <>
                      {eng.domestic && <Badge tone="warning">国产算力</Badge>}
                      <Badge tone={st.tone}>{st.label}</Badge>
                    </>
                  )}
                  <span className="mono-pill">
                    {eng.weight_exts?.length
                      ? eng.weight_exts.slice(0, 3).join(' ')
                      : eng.default_key_env || '本地推理'}
                  </span>
                </div>

                <div
                  className="row-between"
                  style={{ marginTop: 'auto', paddingTop: 12, borderTop: '1px solid var(--sep)' }}
                >
                  <button
                    type="button"
                    className={isDisabled ? 'btn-sm' : 'btn-sm ghost'}
                    disabled={toggleId === eng.id}
                    onClick={() => void toggleEngine(eng)}
                  >
                    {isDisabled ? <Power /> : <Ban />}
                    {toggleId === eng.id ? '处理中' : isDisabled ? '启用' : '禁用'}
                  </button>
                  <button
                    type="button"
                    className="btn-sm primary"
                    disabled={isDisabled || busyId === eng.id}
                    title={isDisabled ? '引擎已禁用' : '接入'}
                    onClick={() => void quickCreate(eng)}
                  >
                    <Plus />
                    {busyId === eng.id ? '接入中' : '立即接入'}
                  </button>
                </div>
              </div>
            )
          })}
        </div>
      </div>
      </section>
      <Pagination
        page={paged.page}
        pageSize={paged.pageSize}
        total={paged.total}
        onPageChange={paged.setPage}
        onPageSizeChange={paged.setPageSize}
        pageSizeOptions={paged.pageSizeOptions}
        unit="个"
        label="引擎"
      />
    </>
  )
}

export function PluginStudio() {
  const { data, refresh, notice } = useConsole()
  const [plugins, setPlugins] = useState<PluginInfo[]>([])
  const [selected, setSelected] = useState<string>('')
  const [code, setCode] = useState<string>('')
  const [savedCode, setSavedCode] = useState<string>('')
  const [newName, setNewName] = useState('')
  const [creating, setCreating] = useState(false)
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [samples, setSamples] = useState<SampleImage[]>([])
  const [sampleUrl, setSampleUrl] = useState('/samples/street_bus.jpg')
  const [testOut, setTestOut] = useState<InferResult>()
  const selectedRef = useRef(selected)
  selectedRef.current = selected

  const formatPluginError = useCallback((e: unknown) => {
    const msg = e instanceof Error ? e.message : String(e)
    if (
      (e instanceof ApiError && e.status === 403) ||
      /OMNI_ALLOW_PLUGIN_EDIT|plugin edit|disabled|forbidden/i.test(msg)
    ) {
      return `服务端未开启插件在线编辑（请设置环境变量 OMNI_ALLOW_PLUGIN_EDIT=1）：${msg}`
    }
    return msg
  }, [])

  const loadAll = useCallback(async (preferName?: string) => {
    try {
      const list = await listPlugins()
      setPlugins(list)
      const desired = preferName ?? selectedRef.current
      const hit = list.find((p) => p.name === desired) ?? list[0]
      if (hit) {
        setSelected(hit.name)
        setCode(hit.code)
        setSavedCode(hit.code)
      } else {
        setSelected('')
        setCode('')
        setSavedCode('')
      }
      return list
    } catch {
      return []
    }
  }, [])

  useEffect(() => {
    void loadAll()
    getSampleManifest().then((m) => {
      setSamples(m.images)
      if (m.images[0]) setSampleUrl(m.images[0].url)
    })
  }, [loadAll])

  function pickPlugin(p: PluginInfo) {
    setCreating(false)
    setConfirmDelete(false)
    setSelected(p.name)
    setCode(p.code)
    setSavedCode(p.code)
    setTestOut(undefined)
  }

  function startCreate() {
    const slug = 'custom_algo'
    const tpl = PLUGIN_TEMPLATE(slug)
    setCreating(true)
    setConfirmDelete(false)
    setNewName(slug)
    setSelected(slug)
    setCode(tpl)
    setSavedCode('')
    setTestOut(undefined)
  }

  const onSave = useCallback(async () => {
    const targetName = (creating ? newName : selected).trim()
    if (!targetName) {
      notice('请输入插件标识', 'error')
      return
    }
    setSaving(true)
    try {
      await savePlugin(targetName, code)
      const algId = `plugin-${targetName}`
      if (!data.algorithms.some((a) => a.id === algId)) {
        await save('algorithms', {
          id: algId,
          name: targetName,
          engine: 'plugin',
          plugin: targetName,
          threshold: 0.25,
          annotate: true,
        })
      }
      notice(`${targetName} 已重载`, 'success')
      setCreating(false)
      setSelected(targetName)
      setSavedCode(code)
      await loadAll(targetName)
      refresh()
    } catch (e) {
      notice(formatPluginError(e), 'error')
    } finally {
      setSaving(false)
    }
  }, [code, creating, data.algorithms, formatPluginError, loadAll, newName, notice, refresh, selected])

  async function onDelete(name: string) {
    try {
      await deletePlugin(name)
      const algId = `plugin-${name}`
      if (data.algorithms.some((a) => a.id === algId)) {
        await remove('algorithms', algId).catch(() => {})
      }
      notice(`已删除 ${name}`, 'success')
      setConfirmDelete(false)
      setTestOut(undefined)
      const fresh = await listPlugins()
      setPlugins(fresh)
      if (fresh.length) {
        setSelected(fresh[0].name)
        setCode(fresh[0].code)
        setSavedCode(fresh[0].code)
      } else {
        setSelected('')
        setCode('')
        setSavedCode('')
      }
      refresh()
    } catch (e) {
      notice(formatPluginError(e), 'error')
    }
  }

  async function onDryRun() {
    const targetName = (creating ? newName : selected).trim()
    if (!targetName) {
      notice('请输入插件标识', 'error')
      return
    }
    setTesting(true)
    setTestOut(undefined)
    const algId = `plugin-${targetName}`
    const existed = data.algorithms.some((a) => a.id === algId)
    let createdOrphan = false
    try {
      if (creating || code !== savedCode) {
        await savePlugin(targetName, code)
        setCreating(false)
        setSelected(targetName)
        setSavedCode(code)
        await loadAll(targetName)
      }
      if (!existed) {
        await save('algorithms', {
          id: algId,
          name: targetName,
          engine: 'plugin',
          plugin: targetName,
          threshold: 0.25,
          annotate: true,
        })
        createdOrphan = true
      }
      const { base64 } = await fetchSampleAsBase64(sampleUrl)
      const res = await request<InferResult>(`algorithms/${algId}/test`, {
        image: base64,
        annotate: true,
      })
      createdOrphan = false
      setTestOut(res)
      refresh()
      notice(`检出 ${res.detections.length} 个目标`, 'success')
    } catch (e) {
      if (createdOrphan) {
        await remove('algorithms', algId).catch(() => {})
      }
      notice(formatPluginError(e), 'error')
    } finally {
      setTesting(false)
    }
  }

  function handleEditorKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 's') {
      e.preventDefault()
      void onSave()
      return
    }
    if (e.key === 'Tab') {
      e.preventDefault()
      const el = e.currentTarget
      const start = el.selectionStart
      const end = el.selectionEnd
      const next = code.slice(0, start) + '    ' + code.slice(end)
      setCode(next)
      requestAnimationFrame(() => {
        el.selectionStart = el.selectionEnd = start + 4
      })
    }
  }

  const activePlugin = plugins.find((p) => p.name === selected)

  return (
    <section className="surface surface-tight">
      <div className="toolbar">
        <div className="row">
          {creating ? (
            <input
              value={newName}
              onChange={(e) => {
                const val = e.target.value.toLowerCase().replace(/[^a-z0-9_]/g, '')
                const prevName = newName
                setNewName(val)
                setSelected(val)
                setCode((prev) =>
                  prev.replace(
                    new RegExp(`^(\\s*name\\s*=\\s*["'])${prevName}(["'])`, 'm'),
                    `$1${val}$2`,
                  ),
                )
              }}
              placeholder="插件标识 (snake_case)"
              style={{ maxWidth: 200 }}
            />
          ) : (
            <Badge tone="info">{selected || '未选择'}</Badge>
          )}
          <select
            value={sampleUrl}
            onChange={(e) => setSampleUrl(e.target.value)}
            style={{ maxWidth: 180 }}
            aria-label="测试样本"
          >
            {samples.map((s) => (
              <option key={s.id} value={s.url}>
                {s.name}
              </option>
            ))}
          </select>
        </div>

        <div className="row">
          <button type="button" className="btn-sm ghost" onClick={() => void loadAll()} title="刷新">
            <RefreshCw />
          </button>
          <button type="button" className="btn-sm" onClick={startCreate}>
            <Plus /> 新建
          </button>
          <button type="button" className="btn-sm" onClick={() => void onDryRun()} disabled={testing || !selected}>
            <Play /> {testing ? '运行中…' : '试跑'}
          </button>
          <button type="button" className="primary btn-sm" onClick={() => void onSave()} disabled={saving}>
            <Save /> {saving ? '重载中…' : '保存重载'}
          </button>
          {!creating && activePlugin?.editable && (
            confirmDelete ? (
              <button type="button" className="danger btn-sm" onClick={() => void onDelete(selected)}>
                确认删除
              </button>
            ) : (
              <button
                type="button"
                className="icon-btn danger-ghost btn-sm"
                title="删除插件"
                onClick={() => setConfirmDelete(true)}
              >
                <Trash2 />
              </button>
            )
          )}
        </div>
      </div>

      <div className="surface-body plugin-grid">
        <div className="stack-sm" style={{ gap: 6 }}>
          {plugins.map((p) => (
            <button
              key={p.name}
              type="button"
              className={`plugin-item ${selected === p.name && !creating ? 'active' : ''}`}
              onClick={() => pickPlugin(p)}
            >
              <strong style={{ fontSize: 12.5 }}>{p.name}</strong>
              <small>v{p.version}</small>
            </button>
          ))}
        </div>

        <div className="stack-sm">
          <textarea
            className="code-editor"
            value={code}
            onChange={(e) => setCode(e.target.value)}
            onKeyDown={handleEditorKey}
            spellCheck={false}
          />

          {testOut && (
            <div
              className="vision-grid"
              style={{
                gridTemplateColumns: testOut.annotated_image ? 'minmax(0, 1.2fr) minmax(0, 1fr)' : '1fr',
                padding: 12,
                borderRadius: 10,
                background: 'var(--surface-2)',
                border: '1px solid var(--sep)',
              }}
            >
              {testOut.annotated_image && (
                <img
                  src={`data:image/jpeg;base64,${testOut.annotated_image}`}
                  alt="试跑结果"
                  style={{ width: '100%', borderRadius: 8, objectFit: 'contain', maxHeight: 280, background: 'var(--stage-bg)' }}
                />
              )}
              <div className="stack-sm">
                <div className="row" style={{ gap: 6 }}>
                  <Badge tone="success">
                    <CheckCircle2 /> {testOut.detections.length} 目标
                  </Badge>
                  <Badge tone="info">{(testOut.score * 100).toFixed(1)}%</Badge>
                  {testOut.engine && <Badge tone="neutral">{ENGINE_LABEL[testOut.engine] ?? testOut.engine}</Badge>}
                </div>
                <DetectionList detections={testOut.detections} score={testOut.score} />
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}
