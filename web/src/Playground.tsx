import { useEffect, useRef, useState, type ChangeEvent, type ClipboardEvent } from 'react'
import {
  CheckCircle2,
  Copy,
  Cpu,
  ImagePlus,
  Layers,
  Play,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react'
import {
  fetchSampleAsBase64,
  getSampleManifest,
  request,
  streamChat,
  type ChatTurn,
  type InferResult,
  type SampleImage,
} from './api'
import { Badge, DetectionList, ENGINE_LABEL, useConsole } from './ui'

type UiMessage = {
  id: string
  role: 'user' | 'assistant'
  text: string
  image?: string
  ttftMs?: number
  totalMs?: number
  error?: string
}

const STARTERS = [
  '帮我设计一套「昇腾 CANN 小模型初筛 + Qwen2.5-VL 复核 + 知识库 SOP 研判」的工业降误报方案。',
  '10 万路视频流并发推理集群应该如何做一致性哈希分片与动态批处理调度？',
  '当产线质检发现表面划痕缺陷时，建议按怎样的流程分级与复检？',
]

function VisionCascadeLab() {
  const { data, notice, refresh } = useConsole()
  const [samples, setSamples] = useState<SampleImage[]>([])
  const [activeSample, setActiveSample] = useState<SampleImage>()
  const [customImage, setCustomImage] = useState<{ dataUrl: string; base64: string; name: string }>()
  const [algoId, setAlgoId] = useState(
    data.algorithms.find((a) => a.id === 'yolo-industrial')?.id ??
      data.algorithms.find((a) => a.engine !== 'mock')?.id ??
      data.algorithms[0]?.id ??
      'detector',
  )
  const [enableVlm, setEnableVlm] = useState(true)
  const [vlmModel, setVlmModel] = useState(
    data.models.find((m) => m.id === 'local-vlm')?.id ??
      data.models.find((m) => m.type === 'vlm')?.id ??
      data.models[0]?.id ??
      'demo',
  )
  const [running, setRunning] = useState(false)
  const [cvResult, setCvResult] = useState<InferResult>()
  const [vlmText, setVlmText] = useState('')
  const [vlmMs, setVlmMs] = useState<number>()
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    getSampleManifest().then((m) => {
      setSamples(m.images)
      if (m.images[0]) setActiveSample(m.images[0])
    })
  }, [])

  function onUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = String(reader.result)
      setCustomImage({ dataUrl, base64: dataUrl.split(',')[1] ?? '', name: file.name })
      setCvResult(undefined)
      setVlmText('')
    }
    reader.readAsDataURL(file)
    e.target.value = ''
  }

  async function runCascade() {
    setRunning(true)
    setCvResult(undefined)
    setVlmText('')
    setVlmMs(undefined)
    try {
      const media = customImage ?? (activeSample ? await fetchSampleAsBase64(activeSample.url) : null)
      if (!media) {
        notice('请先选择一张测试样本或上传本地图片', 'error')
        return
      }
      // Step 1: Small Model Fast Detection (YOLO / Ascend CANN / RKNN / Custom Plugin)
      const cv = await request<InferResult>(`algorithms/${algoId}/test`, {
        image: media.base64,
        annotate: true,
      })
      setCvResult(cv)

      // Step 2: Optional VLM Secondary Semantic Verification
      if (enableVlm && vlmModel) {
        const t0 = performance.now()
        const prompt =
          activeSample?.prompt ??
          '请结合小模型检测结果复核画面中的目标与潜在工业/安防风险，并给出简洁可执行的处置建议。'
        const detSummary = cv.detections
          .slice(0, 12)
          .map((d) => `${d.label}(${((d.score ?? 0) * 100).toFixed(0)}%)`)
          .join('、')
        let out = ''
        await streamChat({
          protocol: 'openai',
          model: vlmModel,
          messages: [
            {
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: `${prompt}\n小模型初筛检出 ${cv.detections.length} 个目标：${detSummary || '无'}。`,
                },
                {
                  type: 'image_url',
                  image_url: { url: media.dataUrl },
                },
              ],
            },
          ],
          temperature: 0.2,
          maxTokens: 512,
          signal: new AbortController().signal,
          onDelta: (chunk) => {
            out += chunk
            setVlmText(out)
          },
        })
        setVlmMs(Math.round(performance.now() - t0))
      }
      refresh()
      notice(`大小模型联动推理完成（检出 ${cv.detections.length} 个目标）`, 'success')
    } catch (e) {
      notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      setRunning(false)
    }
  }

  const previewSrc = cvResult?.annotated_image
    ? `data:image/jpeg;base64,${cvResult.annotated_image}`
    : customImage?.dataUrl ?? activeSample?.url

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Simple 1-row control bar */}
      <section
        className="surface surface-tight"
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flex: '1 1 220px' }}>
          <Cpu size={15} style={{ color: 'var(--accent)' }} />
          <select
            value={algoId}
            onChange={(e) => setAlgoId(e.target.value)}
            aria-label="选择视觉小模型引擎"
            style={{ width: '100%' }}
          >
            {data.algorithms.map((a) => (
              <option key={a.id} value={a.id}>
                小模型：{a.name}（{ENGINE_LABEL[a.engine] ?? a.engine}）
              </option>
            ))}
          </select>
        </div>

        <label
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
            fontSize: 13,
            cursor: 'pointer',
            margin: 0,
            flexDirection: 'row',
          }}
        >
          <input
            type="checkbox"
            checked={enableVlm}
            onChange={(e) => setEnableVlm(e.target.checked)}
            style={{ width: 'auto' }}
          />
          <span>联动 VLM 大模型复核</span>
        </label>

        {enableVlm && (
          <select
            value={vlmModel}
            onChange={(e) => setVlmModel(e.target.value)}
            aria-label="选择复核大模型"
            style={{ maxWidth: 230 }}
          >
            {data.models
              .filter((m) => !m.type || m.type === 'vlm' || m.type === 'llm')
              .map((m) => (
                <option key={m.id} value={m.id}>
                  大模型：{m.name}（{ENGINE_LABEL[m.engine] ?? m.engine}）
                </option>
              ))}
          </select>
        )}

        <input ref={fileRef} type="file" accept="image/*" hidden onChange={onUpload} />
        <button type="button" className="btn-sm" onClick={() => fileRef.current?.click()}>
          <ImagePlus size={14} /> 上传图片
        </button>
        <button type="button" className="primary pill btn-sm" onClick={() => void runCascade()} disabled={running}>
          <Play size={14} /> {running ? '推理中…' : '一键大小模型推理'}
        </button>
      </section>

      {/* Real sample image strip */}
      <div style={{ display: 'flex', gap: 10, overflowX: 'auto', paddingBottom: 4 }}>
        {samples.map((s) => {
          const on = !customImage && activeSample?.id === s.id
          return (
            <button
              key={s.id}
              type="button"
              onClick={() => {
                setCustomImage(undefined)
                setActiveSample(s)
                setCvResult(undefined)
                setVlmText('')
              }}
              style={{
                flex: '0 0 184px',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'stretch',
                gap: 4,
                height: 'auto',
                whiteSpace: 'normal',
                padding: 8,
                borderRadius: 12,
                border: `1.5px solid ${on ? 'var(--accent)' : 'var(--sep)'}`,
                background: on ? 'var(--accent-soft)' : 'var(--surface)',
                cursor: 'pointer',
                textAlign: 'left',
              }}
            >
              <img
                src={s.url}
                alt={s.name}
                style={{ width: '100%', height: 86, objectFit: 'cover', borderRadius: 8, display: 'block' }}
              />
              <div style={{ fontSize: 12, fontWeight: 600, marginTop: 6, color: 'var(--ink)' }}>{s.name}</div>
              <div style={{ fontSize: 11, color: 'var(--muted)' }}>{s.scene}</div>
            </button>
          )
        })}
      </div>

      {/* Side-by-side result stage */}
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.35fr) minmax(0, 1fr)', gap: 16 }}>
        <section className="surface surface-tight" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong style={{ fontSize: 14 }}>实时视觉标注画布</strong>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {cvResult?.engine && (
                <Badge tone="info">{ENGINE_LABEL[cvResult.engine] ?? cvResult.engine}</Badge>
              )}
              {cvResult?.runtime_mode && (
                <Badge tone={cvResult.runtime_mode === 'native' ? 'success' : 'neutral'}>
                  {cvResult.runtime_mode === 'native' ? '原生推理' : 'ONNX 兼容验证'}
                </Badge>
              )}
              {cvResult?.latency_ms !== undefined && (
                <Badge tone="success">{cvResult.latency_ms} ms</Badge>
              )}
            </div>
          </div>
          <div
            style={{
              background: '#111318',
              borderRadius: 12,
              minHeight: 340,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              overflow: 'hidden',
            }}
          >
            {previewSrc ? (
              <img
                src={previewSrc}
                alt="视觉推理预览"
                style={{ width: '100%', maxHeight: 460, objectFit: 'contain', display: 'block' }}
              />
            ) : (
              <span style={{ color: '#8e8e93', fontSize: 13 }}>选择上方真实样本或上传图片</span>
            )}
          </div>
        </section>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <section className="surface surface-tight">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <strong style={{ fontSize: 14 }}>1. 小模型实时检测结果</strong>
              {cvResult && (
                <Badge tone={cvResult.detections.length ? 'success' : 'neutral'}>
                  <CheckCircle2 size={12} /> {cvResult.detections.length} 个目标
                </Badge>
              )}
            </div>
            {cvResult ? (
              <DetectionList detections={cvResult.detections} score={cvResult.score} />
            ) : (
              <div style={{ color: 'var(--muted)', fontSize: 13 }}>
                点击「一键大小模型推理」，立即对画面执行实时目标检测、边界框标注与置信度分析。
              </div>
            )}
          </section>

          <section className="surface surface-tight" style={{ flex: 1 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <strong style={{ fontSize: 14 }}>2. 多模态大模型语义复核</strong>
              {vlmMs !== undefined && <Badge tone="info">{vlmMs} ms</Badge>}
            </div>
            {vlmText ? (
              <pre
                style={{
                  margin: 0,
                  whiteSpace: 'pre-wrap',
                  fontFamily: 'inherit',
                  fontSize: 13.5,
                  lineHeight: 1.65,
                  color: 'var(--ink)',
                }}
              >
                {vlmText}
              </pre>
            ) : (
              <div style={{ color: 'var(--muted)', fontSize: 13 }}>
                开启 VLM 复核后，系统自动将画面与小模型检测框送入内置视觉大模型或 Qwen-VL / GLM-4V / MindIE 进行二次降误报研判。
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}

function ChatLab() {
  const { data, refresh, notice } = useConsole()
  const chatModels = data.models.filter((m) => !m.type || ['llm', 'vlm'].includes(m.type))
  const hashModel = location.hash.split('/')[1]
  const initialModel =
    chatModels.find((m) => m.id === hashModel)?.id ??
    chatModels.find((m) => m.id === 'local-vlm')?.id ??
    chatModels.find((m) => m.engine !== 'mock')?.id ??
    chatModels[0]?.id ??
    'demo'

  const [model, setModel] = useState(initialModel)
  const [protocol, setProtocol] = useState<'openai' | 'anthropic'>('openai')
  const [systemPrompt, setSystemPrompt] = useState(
    '你是 OmniInfer 工业多模态推理助手，回答简洁、结构清晰，直接给出可执行结论。',
  )
  const [temperature, setTemperature] = useState(0.4)
  const [maxTokens, setMaxTokens] = useState(1024)
  const [messages, setMessages] = useState<UiMessage[]>([])
  const [draft, setDraft] = useState('')
  const [attachedImage, setAttachedImage] = useState<string>()
  const [streaming, setStreaming] = useState(false)

  const abortRef = useRef<AbortController | null>(null)
  const feedRef = useRef<HTMLDivElement>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    feedRef.current?.scrollTo({ top: feedRef.current.scrollHeight, behavior: 'smooth' })
  }, [messages])

  useEffect(() => () => abortRef.current?.abort(), [])

  function loadImageFile(file: File) {
    if (file.size > 11 * 1024 * 1024) {
      notice('请选择小于 11 MB 的图片', 'error')
      return
    }
    const reader = new FileReader()
    reader.onload = () => setAttachedImage(String(reader.result))
    reader.readAsDataURL(file)
  }

  function handleFile(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (file) loadImageFile(file)
    e.target.value = ''
  }

  function handlePaste(e: ClipboardEvent<HTMLTextAreaElement>) {
    const item = Array.from(e.clipboardData.items).find((x) => x.type.startsWith('image/'))
    const file = item?.getAsFile()
    if (file) {
      e.preventDefault()
      loadImageFile(file)
      notice('已从剪贴板粘贴图片', 'info')
    }
  }

  async function runCompletion(history: UiMessage[]) {
    if (streaming) return
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setStreaming(true)

    const assistantId = 'a_' + Date.now().toString(36)
    setMessages([...history, { id: assistantId, role: 'assistant', text: '' }])

    const turns: ChatTurn[] = []
    if (systemPrompt.trim()) {
      turns.push({ role: 'system', content: systemPrompt.trim() })
    }
    for (const msg of history) {
      if (msg.image) {
        turns.push({
          role: msg.role,
          content: [
            { type: 'text', text: msg.text || '请分析这张图片。' },
            { type: 'image_url', image_url: { url: msg.image } },
          ],
        })
      } else {
        turns.push({ role: msg.role, content: msg.text })
      }
    }

    const started = performance.now()
    let ttft: number | undefined
    let acc = ''

    try {
      await streamChat({
        protocol,
        model,
        messages: turns,
        temperature,
        maxTokens,
        signal: ctrl.signal,
        onDelta: (chunk) => {
          if (ttft === undefined) ttft = Math.round(performance.now() - started)
          acc += chunk
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, text: acc, ttftMs: ttft } : m)),
          )
        },
      })
      const total = Math.round(performance.now() - started)
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? { ...m, text: acc || '（空响应）', ttftMs: ttft, totalMs: total }
            : m,
        ),
      )
      refresh()
    } catch (e) {
      if (ctrl.signal.aborted) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, text: acc || '（已停止生成）', totalMs: Math.round(performance.now() - started) }
              : m,
          ),
        )
      } else {
        const msg = e instanceof Error ? e.message : String(e)
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, error: msg } : m)),
        )
        notice(msg, 'error')
      }
    } finally {
      setStreaming(false)
      abortRef.current = null
    }
  }

  function send(text = draft) {
    const content = text.trim()
    if ((!content && !attachedImage) || streaming) return
    const next: UiMessage[] = [
      ...messages,
      {
        id: 'u_' + Date.now().toString(36),
        role: 'user',
        text: content || '请描述并分析这张图片。',
        image: attachedImage,
      },
    ]
    setDraft('')
    setAttachedImage(undefined)
    void runCompletion(next)
  }

  return (
    <div className="playground-shell">
      <div className="playground-main surface surface-tight">
        <div className="row-between" style={{ paddingBottom: 12, borderBottom: '1px solid var(--sep)', gap: 8, flexWrap: 'wrap' }}>
          <div className="row">
            <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="选择模型">
              {chatModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}（{ENGINE_LABEL[m.engine] ?? m.engine}）
                </option>
              ))}
            </select>
            <div className="tabs" role="tablist">
              <button
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={protocol === 'openai'}
                onClick={() => setProtocol('openai')}
              >
                OpenAI 协议
              </button>
              <button
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={protocol === 'anthropic'}
                onClick={() => setProtocol('anthropic')}
              >
                Anthropic 协议
              </button>
            </div>
          </div>
          <div className="row">
            <button
              type="button"
              className="btn-sm ghost"
              disabled={!messages.length || streaming}
              onClick={() => {
                const idx = [...messages].reverse().findIndex((m) => m.role === 'user')
                if (idx >= 0) void runCompletion(messages.slice(0, messages.length - idx))
              }}
            >
              <RotateCcw size={14} /> 重试
            </button>
            <button
              type="button"
              className="btn-sm ghost"
              disabled={!messages.length || streaming}
              onClick={() => setMessages([])}
            >
              <Trash2 size={14} /> 清空
            </button>
          </div>
        </div>

        <div style={{ flex: 1, overflowY: 'auto', padding: '16px 4px', display: 'flex', flexDirection: 'column', gap: 12, minHeight: 320 }} ref={feedRef}>
          {!messages.length ? (
            <div style={{ textAlign: 'center', padding: '32px 16px' }}>
              <Sparkles size={28} style={{ color: 'var(--accent)', marginBottom: 8 }} />
              <h3 style={{ margin: '0 0 6px' }}>大模型与多模态流式推理</h3>
              <p style={{ color: 'var(--muted)', maxWidth: 520, margin: '0 auto 18px' }}>
                统一 OpenAI / Anthropic 网关，无缝路由 DeepSeek、通义千问、智谱 GLM、昇腾 MindIE、vLLM 与内置离线视觉引擎。
              </p>
              <div style={{ display: 'grid', gap: 8, maxWidth: 560, margin: '0 auto' }}>
                {STARTERS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    className="btn-sm"
                    style={{ justifyContent: 'flex-start', textAlign: 'left', padding: '10px 14px', height: 'auto' }}
                    onClick={() => send(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => (
              <div
                key={m.id}
                style={{
                  display: 'flex',
                  justifyContent: m.role === 'user' ? 'flex-end' : 'flex-start',
                }}
              >
                <div
                  style={{
                    maxWidth: '82%',
                    padding: '10px 14px',
                    borderRadius: 14,
                    background: m.role === 'user' ? 'var(--accent)' : 'var(--surface-2)',
                    color: m.role === 'user' ? '#fff' : 'var(--ink)',
                    border: m.role === 'user' ? 'none' : '1px solid var(--sep)',
                  }}
                >
                  {m.image && (
                    <img
                      src={m.image}
                      alt="附带图片"
                      style={{ maxWidth: 260, maxHeight: 180, borderRadius: 8, display: 'block', marginBottom: 8 }}
                    />
                  )}
                  {m.error ? (
                    <div style={{ color: 'var(--danger)' }}>{m.error}</div>
                  ) : (
                    <div style={{ whiteSpace: 'pre-wrap', lineHeight: 1.6 }}>{m.text || '…'}</div>
                  )}
                  {m.role === 'assistant' && !m.error && (m.ttftMs || m.totalMs) && (
                    <div className="row" style={{ marginTop: 8, gap: 6 }}>
                      {m.ttftMs !== undefined && <Badge tone="neutral">首字 {m.ttftMs}ms</Badge>}
                      {m.totalMs !== undefined && <Badge tone="neutral">总耗时 {m.totalMs}ms</Badge>}
                      <button
                        type="button"
                        className="icon-btn btn-sm"
                        title="复制回复"
                        onClick={() => {
                          void navigator.clipboard.writeText(m.text)
                          notice('已复制回复内容', 'info')
                        }}
                      >
                        <Copy size={13} />
                      </button>
                    </div>
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        <div style={{ borderTop: '1px solid var(--sep)', paddingTop: 12 }}>
          {attachedImage && (
            <div className="row" style={{ marginBottom: 8 }}>
              <img src={attachedImage} alt="待发送图片" style={{ height: 56, borderRadius: 8 }} />
              <button type="button" className="icon-btn btn-sm" onClick={() => setAttachedImage(undefined)}>
                <X size={14} />
              </button>
            </div>
          )}
          <div className="row" style={{ alignItems: 'flex-end', gap: 8 }}>
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={handleFile} />
            <button
              type="button"
              className="icon-btn"
              title="上传图片（支持 Ctrl+V 粘贴）"
              onClick={() => fileRef.current?.click()}
            >
              <ImagePlus size={18} />
            </button>
            <textarea
              rows={2}
              style={{ flex: 1 }}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onPaste={handlePaste}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  send()
                }
              }}
              placeholder="输入问题，或粘贴图片执行多模态问答（Enter 发送）…"
            />
            {streaming ? (
              <button type="button" className="danger" onClick={() => abortRef.current?.abort()}>
                <Square size={14} /> 停止
              </button>
            ) : (
              <button type="button" className="primary" onClick={() => send()}>
                <Send size={14} /> 发送
              </button>
            )}
          </div>
        </div>
      </div>

      <aside className="playground-side surface surface-tight form-stack">
        <h4 style={{ margin: '0 0 8px', fontSize: 13 }}>推理参数</h4>
        <label>
          <span>系统提示词</span>
          <textarea
            rows={4}
            value={systemPrompt}
            onChange={(e) => setSystemPrompt(e.target.value)}
          />
        </label>
        <label>
          <span>温度 Temperature · {temperature.toFixed(1)}</span>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.1}
            value={temperature}
            onChange={(e) => setTemperature(Number(e.target.value))}
          />
        </label>
        <label>
          <span>最大输出 Token · {maxTokens}</span>
          <input
            type="range"
            min={128}
            max={4096}
            step={128}
            value={maxTokens}
            onChange={(e) => setMaxTokens(Number(e.target.value))}
          />
        </label>
      </aside>
    </div>
  )
}

export default function Playground() {
  const [mode, setMode] = useState<'vision' | 'chat'>('vision')
  return (
    <div className="stack">
      <div className="row-between" style={{ flexWrap: 'wrap', gap: 10 }}>
        <div className="tabs" role="tablist">
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={mode === 'vision'}
            onClick={() => setMode('vision')}
          >
            <Layers size={14} />
            大小模型视觉联动
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={mode === 'chat'}
            onClick={() => setMode('chat')}
          >
            <Sparkles size={14} />
            大模型流式对话
          </button>
        </div>
        <small style={{ color: 'var(--muted)' }}>
          {mode === 'vision'
            ? '选一张真实工业/交通素材，1 键体验小模型高速检测 + VLM 语义复核'
            : '支持 OpenAI / Anthropic 双协议，打通 DeepSeek、Qwen、GLM、昇腾 MindIE 与 vLLM'}
        </small>
      </div>

      {mode === 'vision' ? <VisionCascadeLab /> : <ChatLab />}
    </div>
  )
}
