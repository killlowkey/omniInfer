import { useEffect, useState } from 'react'
import {
  CheckCircle2,
  Code2,
  Cpu,
  FlaskConical,
  Play,
  Plus,
  RefreshCw,
  Save,
  Sparkles,
  Trash2,
} from 'lucide-react'
import {
  deletePlugin,
  fetchSampleAsBase64,
  getEngines,
  getSampleManifest,
  listPlugins,
  request,
  save,
  savePlugin,
  type EngineDescriptor,
  type EnginesResponse,
  type InferResult,
  type PluginInfo,
  type SampleImage,
} from './api'
import { Badge, DetectionList, ENGINE_LABEL, useConsole } from './ui'

const PLUGIN_TEMPLATE = (name: string) => `from typing import Any, ClassVar
from omni_worker.engines import (
    AlgorithmPlugin,
    Data,
    OnnxEngine,
    annotate_frame,
    decode,
    encode,
    find_default_onnx_weight,
)
from omni_worker.schemas import AlgorithmSpec


class Plugin(AlgorithmPlugin):
    """自定义工业检测算法插件"""

    name = "${name}"
    description = "自定义目标过滤与告警逻辑"
    version = "1.0.0"
    params_schema: ClassVar[dict[str, Any]] = {
        "threshold": {"type": "number", "default": 0.3, "label": "置信度阈值"},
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
        if data.get("annotate") or self.spec.annotate:
            out["annotated_image"] = encode(
                annotate_frame(frame, detections, hud_text=f"{self.name.upper()} | {len(detections)} objs")
            )
        return out
`

const STATUS_LABEL: Record<string, { label: string; tone: 'success' | 'info' | 'warning' | 'neutral' }> = {
  native: { label: '原生就绪', tone: 'success' },
  onnx_compat: { label: 'ONNX 兼容就绪', tone: 'info' },
  remote_ready: { label: 'API / 集群就绪', tone: 'info' },
  sdk_ready: { label: 'SDK 适配就绪', tone: 'neutral' },
  unavailable: { label: '未检测运行环境', tone: 'warning' },
}

export function EngineMatrix({ onQuickAdd }: { onQuickAdd?: (eng: EngineDescriptor) => void }) {
  const { refresh, notice } = useConsole()
  const [info, setInfo] = useState<EnginesResponse>()
  const [tab, setTab] = useState<'all' | 'domestic' | 'cv' | 'llm'>('all')
  const [busyId, setBusyId] = useState('')

  useEffect(() => {
    const ctrl = new AbortController()
    getEngines(ctrl.signal)
      .then(setInfo)
      .catch(() => {})
    return () => ctrl.abort()
  }, [])

  const list = (info?.engines ?? []).filter((e) => {
    if (tab === 'domestic') return e.domestic
    if (tab === 'cv') return e.category === 'cv_general' || e.category === 'cv_domestic' || e.category === 'custom'
    if (tab === 'llm') return e.category.startsWith('llm_')
    return true
  })

  async function quickCreate(eng: EngineDescriptor) {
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
          type: eng.id === 'local_vision' ? 'vlm' : 'llm',
          engine: eng.id,
          model: eng.id === 'deepseek' ? 'deepseek-chat' : eng.id === 'dashscope' ? 'qwen2.5-vl-72b-instruct' : eng.id,
          base_url: eng.default_base_url || undefined,
          key_env: eng.default_key_env || undefined,
        })
        notice(`已一键接入大模型引擎 ${eng.name}`, 'success')
      } else {
        await save('algorithms', {
          id: `alg-${eng.id}`.replace(/[^a-zA-Z0-9_-]/g, '-'),
          name: `${eng.name} 检测`,
          engine: eng.id,
          path: eng.id === 'plugin' || eng.id === 'http' || eng.id === 'triton' ? undefined : 'weights/yolov8n.onnx',
          plugin: eng.id === 'plugin' ? 'intrusion' : undefined,
          url: eng.id === 'http' || eng.id === 'triton' ? 'http://127.0.0.1:8000/v2/models/yolo/infer' : undefined,
          threshold: 0.28,
          annotate: true,
        })
        notice(`已一键接入视觉引擎 ${eng.name}`, 'success')
      }
      refresh()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setBusyId('')
    }
  }

  return (
    <section className="surface surface-tight">
      <div className="row-between" style={{ gap: 12, flexWrap: 'wrap', marginBottom: 14 }}>
        <div>
          <h3 style={{ margin: 0, fontSize: 16, fontWeight: 600 }}>全栈推理引擎生态（国际 + 国产算力）</h3>
          <small style={{ color: 'var(--muted)' }}>
            已打通 {info?.engines.length ?? 30}+ 款推理引擎 · 当前 Worker ORT 后端：
            {(info?.ort_providers ?? ['CPUExecutionProvider']).join(' / ')}
          </small>
        </div>
        <div className="tabs" role="tablist">
          {[
            ['all', `全部 (${info?.engines.length ?? 0})`],
            ['domestic', '国产算力与模型'],
            ['cv', '视觉小模型引擎'],
            ['llm', '大模型与 VLM 引擎'],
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
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(260px, 1fr))', gap: 12 }}>
        {list.map((eng) => {
          const st = STATUS_LABEL[eng.runtime_status] ?? STATUS_LABEL.sdk_ready
          return (
            <div
              key={eng.id}
              style={{
                border: '1px solid var(--sep)',
                borderRadius: 12,
                padding: 14,
                background: 'var(--surface-2)',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8 }}>
                <div>
                  <div style={{ fontWeight: 600, fontSize: 14 }}>{eng.name}</div>
                  <div style={{ fontSize: 12, color: 'var(--muted)' }}>{eng.vendor}</div>
                </div>
                <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
                  {eng.domestic && <Badge tone="warning">国产</Badge>}
                  <Badge tone={st.tone}>{st.label}</Badge>
                </div>
              </div>
              <div style={{ fontSize: 12, color: 'var(--ink-2)', lineHeight: 1.5, flex: 1 }}>
                {eng.description}
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, paddingTop: 4 }}>
                <span style={{ fontSize: 11, color: 'var(--tertiary)' }}>
                  {eng.weight_exts?.length
                    ? eng.weight_exts.join(' ')
                    : eng.default_key_env || '免密钥 / 本地'}
                </span>
                <button
                  type="button"
                  className="btn-sm"
                  disabled={busyId === eng.id}
                  onClick={() => void quickCreate(eng)}
                >
                  <Plus size={13} />
                  {busyId === eng.id ? '接入中…' : '一键接入'}
                </button>
              </div>
            </div>
          )
        })}
      </div>
    </section>
  )
}

export function PluginStudio() {
  const { refresh, notice } = useConsole()
  const [plugins, setPlugins] = useState<PluginInfo[]>([])
  const [selected, setSelected] = useState<string>('')
  const [code, setCode] = useState<string>('')
  const [newName, setNewName] = useState('')
  const [creating, setCreating] = useState(false)
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [samples, setSamples] = useState<SampleImage[]>([])
  const [sampleUrl, setSampleUrl] = useState('/samples/street_bus.jpg')
  const [testOut, setTestOut] = useState<InferResult>()

  const loadAll = async () => {
    try {
      const list = await listPlugins()
      setPlugins(list)
      if (list.length && !selected) {
        setSelected(list[0].name)
        setCode(list[0].code)
      }
    } catch {
      // worker may be booting
    }
  }

  useEffect(() => {
    void loadAll()
    getSampleManifest().then((m) => {
      setSamples(m.images)
      if (m.images[0]) setSampleUrl(m.images[0].url)
    })
  }, [])

  function pickPlugin(p: PluginInfo) {
    setCreating(false)
    setSelected(p.name)
    setCode(p.code)
    setTestOut(undefined)
  }

  function startCreate() {
    const slug = 'my_custom_algo'
    setCreating(true)
    setNewName(slug)
    setSelected(slug)
    setCode(PLUGIN_TEMPLATE(slug))
    setTestOut(undefined)
  }

  async function onSave() {
    const targetName = (creating ? newName : selected).trim()
    if (!targetName) {
      notice('请填写插件标识（小写字母与下划线）', 'error')
      return
    }
    setSaving(true)
    try {
      await savePlugin(targetName, code)
      // Also ensure an algorithm entry exists for effortless testing
      await save('algorithms', {
        id: `plugin-${targetName}`,
        name: `自定义插件 · ${targetName}`,
        engine: 'plugin',
        plugin: targetName,
        threshold: 0.25,
        annotate: true,
      })
      notice(`插件 ${targetName} 已保存并热重载生效`, 'success')
      setCreating(false)
      setSelected(targetName)
      await loadAll()
      refresh()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setSaving(false)
    }
  }

  async function onDelete(name: string) {
    try {
      await deletePlugin(name)
      notice(`已删除插件 ${name}`, 'success')
      setSelected('')
      setCode('')
      await loadAll()
      refresh()
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    }
  }

  async function onDryRun() {
    if (!selected) return
    setTesting(true)
    setTestOut(undefined)
    try {
      // Ensure plugin algorithm exists before test
      await save('algorithms', {
        id: `plugin-${selected}`,
        name: `自定义插件 · ${selected}`,
        engine: 'plugin',
        plugin: selected,
        threshold: 0.25,
        annotate: true,
      })
      const { base64 } = await fetchSampleAsBase64(sampleUrl)
      const res = await request<InferResult>(`algorithms/plugin-${selected}/test`, {
        image: base64,
        annotate: true,
      })
      setTestOut(res)
      notice(`试跑完成：检出 ${res.detections.length} 个目标`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setTesting(false)
    }
  }

  return (
    <section className="surface surface-tight">
      <div className="row-between" style={{ gap: 12, flexWrap: 'wrap', marginBottom: 14 }}>
        <div>
          <h3 style={{ margin: 0, fontSize: 16, fontWeight: 600, display: 'flex', alignItems: 'center', gap: 8 }}>
            <Code2 size={18} />
            自定义算法插件工作台（在线编写 · 安全校验 · 零停机热重载）
          </h3>
          <small style={{ color: 'var(--muted)' }}>
            内置安全帽劳保、烟火融合、区域入侵、交通车流、工业缺陷等插件，支持任意扩展 Python 前后处理逻辑
          </small>
        </div>
        <div className="row">
          <button type="button" className="btn-sm" onClick={() => void loadAll()}>
            <RefreshCw size={14} /> 刷新插件
          </button>
          <button type="button" className="primary pill btn-sm" onClick={startCreate}>
            <Plus size={14} /> 新建自定义插件
          </button>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '230px minmax(0, 1fr)', gap: 14 }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {plugins.map((p) => (
            <button
              key={p.name}
              type="button"
              onClick={() => pickPlugin(p)}
              style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'stretch',
                gap: 4,
                width: '100%',
                height: 'auto',
                whiteSpace: 'normal',
                textAlign: 'left',
                padding: '10px 12px',
                borderRadius: 10,
                border: `1px solid ${selected === p.name && !creating ? 'var(--accent)' : 'var(--sep)'}`,
                background: selected === p.name && !creating ? 'var(--accent-soft)' : 'var(--surface-2)',
                color: 'var(--ink)',
                cursor: 'pointer',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong style={{ fontSize: 13 }}>{p.name}</strong>
                <span style={{ fontSize: 11, color: 'var(--muted)' }}>v{p.version}</span>
              </div>
              <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 2 }}>
                {p.description || 'Python 算法插件'}
              </div>
            </button>
          ))}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            {creating ? (
              <input
                value={newName}
                onChange={(e) => {
                  const val = e.target.value.toLowerCase().replace(/[^a-z0-9_]/g, '')
                  setNewName(val)
                  setSelected(val)
                }}
                placeholder="插件标识（如 helmet_v2）"
                style={{ maxWidth: 220 }}
              />
            ) : (
              <Badge tone="info">插件：{selected || '未选择'}</Badge>
            )}
            <select
              value={sampleUrl}
              onChange={(e) => setSampleUrl(e.target.value)}
              style={{ maxWidth: 210 }}
              aria-label="选择测试样本"
            >
              {samples.map((s) => (
                <option key={s.id} value={s.url}>
                  测试图：{s.name}
                </option>
              ))}
            </select>
            <button type="button" className="primary btn-sm" onClick={() => void onSave()} disabled={saving}>
              <Save size={14} /> {saving ? '重载中…' : '保存并热重载'}
            </button>
            <button type="button" className="btn-sm" onClick={() => void onDryRun()} disabled={testing || !selected}>
              <Play size={14} /> {testing ? '推理中…' : '真实素材试跑'}
            </button>
            {!creating && selected && !['intrusion', 'ppe_safety', 'fire_smoke', 'traffic_count', 'defect_inspect'].includes(selected) && (
              <button type="button" className="btn-sm ghost" onClick={() => void onDelete(selected)}>
                <Trash2 size={14} /> 删除
              </button>
            )}
          </div>

          <textarea
            value={code}
            onChange={(e) => setCode(e.target.value)}
            spellCheck={false}
            style={{
              fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
              fontSize: 12.5,
              minHeight: 240,
              background: 'var(--code-bg)',
              color: 'var(--code-ink)',
              borderRadius: 10,
              padding: 12,
              lineHeight: 1.5,
            }}
          />

          {testOut && (
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: testOut.annotated_image ? 'minmax(0, 1.2fr) minmax(0, 1fr)' : '1fr',
                gap: 12,
                padding: 12,
                borderRadius: 12,
                background: 'var(--surface-2)',
                border: '1px solid var(--sep)',
              }}
            >
              {testOut.annotated_image && (
                <img
                  src={`data:image/jpeg;base64,${testOut.annotated_image}`}
                  alt="插件试跑标注结果"
                  style={{ width: '100%', borderRadius: 8, objectFit: 'contain', maxHeight: 300, background: '#111' }}
                />
              )}
              <div>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 8 }}>
                  <Badge tone="success">
                    <CheckCircle2 size={12} /> 检出 {testOut.detections.length} 个目标
                  </Badge>
                  <Badge tone="info">最高分 {(testOut.score * 100).toFixed(1)}%</Badge>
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

export { Cpu, FlaskConical, Sparkles }
