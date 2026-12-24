import { useCallback, useEffect, useRef, useState, type ChangeEvent, type ClipboardEvent, type DragEvent } from 'react'
import {
  CheckCircle2,
  Cpu,
  ImagePlus,
  Layers,
  Play,
  RotateCcw,
  Send,
  SlidersHorizontal,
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
import { Badge, CopyButton, DetectionList, ENGINE_LABEL, useConsole } from './ui'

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
  '设计一套小模型初筛 + VLM 复核 + 知识库研判的降误报方案',
  '10 万路视频流并发推理如何做一致性哈希分片与调度？',
  '产线发现表面划痕缺陷如何分级与复检？',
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
  const [dragging, setDragging] = useState(false)
  const [cvResult, setCvResult] = useState<InferResult>()
  const [vlmText, setVlmText] = useState('')
  const [vlmMs, setVlmMs] = useState<number>()
  const fileRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => () => abortRef.current?.abort(), [])

  useEffect(() => {
    getSampleManifest().then((m) => {
      setSamples(m.images)
      if (m.images[0]) setActiveSample(m.images[0])
    })
  }, [])

  const applyFile = useCallback((file: File) => {
    if (!file.type.startsWith('image/')) return
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = String(reader.result)
      setCustomImage({ dataUrl, base64: dataUrl.split(',')[1] ?? '', name: file.name })
      setCvResult(undefined)
      setVlmText('')
    }
    reader.readAsDataURL(file)
  }, [])

  function onUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (file) applyFile(file)
    e.target.value = ''
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) applyFile(file)
  }

  const runCascade = useCallback(async () => {
    if (running) return
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setRunning(true)
    setCvResult(undefined)
    setVlmText('')
    setVlmMs(undefined)
    try {
      const media = customImage ?? (activeSample ? await fetchSampleAsBase64(activeSample.url) : null)
      if (ctrl.signal.aborted) return
      if (!media) {
        notice('请先选择样本或上传图片', 'error')
        return
      }
      const cv = await request<InferResult>(
        `algorithms/${algoId}/test`,
        {
          image: media.base64,
          annotate: true,
        },
        ctrl.signal,
      )
      if (ctrl.signal.aborted) return
      setCvResult(cv)

      if (enableVlm && vlmModel) {
        const t0 = performance.now()
        const prompt =
          activeSample?.prompt ??
          '请结合小模型检测结果复核画面目标与潜在风险，给出简洁可执行的处置建议。'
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
                  text: `${prompt}\n初筛检出 ${cv.detections.length} 个目标：${detSummary || '无'}。`,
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
          signal: ctrl.signal,
          onDelta: (chunk) => {
            out += chunk
            setVlmText(out)
          },
        })
        if (!ctrl.signal.aborted) setVlmMs(Math.round(performance.now() - t0))
      }
      if (!ctrl.signal.aborted) {
        refresh()
        notice(`检出 ${cv.detections.length} 个目标`, 'success')
      }
    } catch (e) {
      if (ctrl.signal.aborted) {
        notice('已停止推理', 'info')
      } else {
        notice(e instanceof Error ? e.message : String(e), 'error')
      }
    } finally {
      if (abortRef.current === ctrl) abortRef.current = null
      setRunning(false)
    }
  }, [activeSample, algoId, customImage, enableVlm, notice, refresh, running, vlmModel])

  useEffect(() => {
    const hasOverlayOpen = () =>
      Boolean(document.querySelector('dialog[open], .spotlight-backdrop, .drawer-backdrop'))
    const onPaste = (e: globalThis.ClipboardEvent) => {
      if (hasOverlayOpen()) return
      const item = Array.from(e.clipboardData?.items ?? []).find((x) => x.type.startsWith('image/'))
      const file = item?.getAsFile()
      if (file) {
        applyFile(file)
        notice('已粘贴图片', 'info')
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (hasOverlayOpen()) return
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        e.preventDefault()
        void runCascade()
      }
    }
    window.addEventListener('paste', onPaste)
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('paste', onPaste)
      window.removeEventListener('keydown', onKey)
    }
  }, [applyFile, notice, runCascade])

  const previewSrc = cvResult?.annotated_image
    ? `data:image/jpeg;base64,${cvResult.annotated_image}`
    : customImage?.dataUrl ?? activeSample?.url

  return (
    <div className="stack">
      <section className="surface row" style={{ gap: 10 }}>
        <div className="row" style={{ flex: '1 1 220px', flexWrap: 'nowrap' }}>
          <Cpu style={{ color: 'var(--accent)' }} />
          <select
            value={algoId}
            onChange={(e) => setAlgoId(e.target.value)}
            aria-label="检测算法"
            style={{ width: '100%' }}
          >
            {data.algorithms.map((a) => (
              <option key={a.id} value={a.id}>
                {a.name} · {ENGINE_LABEL[a.engine] ?? a.engine}
              </option>
            ))}
          </select>
        </div>

        <label className="row" style={{ gap: 6, fontSize: 13, cursor: 'pointer', flexWrap: 'nowrap' }}>
          <input
            type="checkbox"
            checked={enableVlm}
            onChange={(e) => setEnableVlm(e.target.checked)}
          />
          <span>VLM 复核</span>
        </label>

        {enableVlm && (
          <select
            value={vlmModel}
            onChange={(e) => setVlmModel(e.target.value)}
            aria-label="复核模型"
            style={{ maxWidth: 220 }}
          >
            {data.models
              .filter((m) => !m.type || m.type === 'vlm' || m.type === 'llm')
              .map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} · {ENGINE_LABEL[m.engine] ?? m.engine}
                </option>
              ))}
          </select>
        )}

        <input ref={fileRef} type="file" accept="image/*" hidden onChange={onUpload} />
        <button type="button" className="btn-sm" onClick={() => fileRef.current?.click()}>
          <ImagePlus /> 上传
        </button>
        {running ? (
          <button
            type="button"
            className="danger btn-sm"
            onClick={() => abortRef.current?.abort()}
          >
            <Square /> 停止
          </button>
        ) : (
          <button
            type="button"
            className="primary btn-sm"
            onClick={() => void runCascade()}
          >
            <Play /> 运行
          </button>
        )}
      </section>

      {samples.length > 0 && (
        <div className="sample-strip">
          {samples.map((s) => {
            const on = !customImage && activeSample?.id === s.id
            return (
              <button
                key={s.id}
                type="button"
                className={`sample-tile ${on ? 'active' : ''}`}
                onClick={() => {
                  setCustomImage(undefined)
                  setActiveSample(s)
                  setCvResult(undefined)
                  setVlmText('')
                }}
              >
                <img src={s.url} alt={s.name} />
                <strong>{s.name}</strong>
              </button>
            )
          })}
        </div>
      )}

      <div className="vision-grid">
        <section className="surface stack-sm">
          <div className="row-between">
            <h2>标注画面</h2>
            <div className="row" style={{ gap: 6 }}>
              {customImage && (
                <Badge tone="neutral">
                  {customImage.name}
                  <button
                    type="button"
                    className="icon-btn"
                    style={{ minWidth: 16, minHeight: 16, padding: 0 }}
                    aria-label="恢复样本"
                    onClick={() => {
                      setCustomImage(undefined)
                      setCvResult(undefined)
                      setVlmText('')
                    }}
                  >
                    <X style={{ width: 11, height: 11 }} />
                  </button>
                </Badge>
              )}
              {cvResult?.engine && (
                <Badge tone="info">{ENGINE_LABEL[cvResult.engine] ?? cvResult.engine}</Badge>
              )}
              {cvResult?.runtime_mode && (
                <Badge tone={cvResult.runtime_mode === 'native' ? 'success' : 'neutral'}>
                  {cvResult.runtime_mode === 'native' ? '原生' : 'ONNX'}
                </Badge>
              )}
              {cvResult?.latency_ms !== undefined && (
                <Badge tone="success">{cvResult.latency_ms} ms</Badge>
              )}
            </div>
          </div>

          <div
            className={`vision-stage ${dragging ? 'dragging' : ''}`}
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
          >
            {previewSrc ? (
              <img src={previewSrc} alt="视觉推理画面" />
            ) : (
              <small style={{ color: '#94a3b8' }}>选择样本或拖入图片</small>
            )}
          </div>
        </section>

        <div className="stack">
          <section className="surface stack-sm">
            <div className="row-between">
              <h2>视觉检测</h2>
              {cvResult && (
                <Badge tone={cvResult.detections.length ? 'success' : 'neutral'}>
                  <CheckCircle2 /> {cvResult.detections.length} 个目标
                </Badge>
              )}
            </div>
            {cvResult ? (
              <DetectionList detections={cvResult.detections} score={cvResult.score} />
            ) : (
              <small>待运行</small>
            )}
          </section>

          {enableVlm && (
            <section className="surface stack-sm">
              <div className="row-between">
                <h2>语义复核</h2>
                {vlmMs !== undefined && <Badge tone="info">{vlmMs} ms</Badge>}
              </div>
              {vlmText ? <pre className="prose-out">{vlmText}</pre> : <small>待运行</small>}
            </section>
          )}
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
  const [showParams, setShowParams] = useState(false)
  const [systemPrompt, setSystemPrompt] = useState(
    '你是 OmniInfer 工业多模态推理助手，回答简洁直接。',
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
      notice('图片需小于 11 MB', 'error')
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
      notice('已粘贴图片', 'info')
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
              ? { ...m, text: acc || '（已停止）', totalMs: Math.round(performance.now() - started) }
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
    <div className={`playground-shell ${showParams ? '' : 'no-side'}`}>
      <div className="playground-main">
        <div className="toolbar">
          <div className="row">
            <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="模型">
              {chatModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} · {ENGINE_LABEL[m.engine] ?? m.engine}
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
                OpenAI
              </button>
              <button
                type="button"
                role="tab"
                className="tab-btn"
                aria-selected={protocol === 'anthropic'}
                onClick={() => setProtocol('anthropic')}
              >
                Anthropic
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
              <RotateCcw /> 重试
            </button>
            <button
              type="button"
              className="btn-sm ghost"
              disabled={!messages.length || streaming}
              onClick={() => setMessages([])}
            >
              <Trash2 /> 清空
            </button>
            <button
              type="button"
              className="btn-sm"
              aria-pressed={showParams}
              onClick={() => setShowParams((v) => !v)}
            >
              <SlidersHorizontal /> 参数
            </button>
          </div>
        </div>

        <div className="chat-feed" ref={feedRef}>
          {!messages.length ? (
            <div className="empty" style={{ margin: 'auto' }}>
              <div className="stack-sm" style={{ maxWidth: 460, width: '100%' }}>
                {STARTERS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    className="btn-sm"
                    style={{
                      justifyContent: 'flex-start',
                      textAlign: 'left',
                      padding: '9px 12px',
                      height: 'auto',
                      whiteSpace: 'normal',
                    }}
                    onClick={() => send(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => (
              <div key={m.id} className={`chat-msg ${m.role}`}>
                <div className="chat-bubble">
                  {m.image && <img src={m.image} alt="附带图片" className="chat-img" />}
                  {m.error ? (
                    <div style={{ color: 'var(--danger)' }}>{m.error}</div>
                  ) : (
                    <div>{m.text || '…'}</div>
                  )}
                  {m.role === 'assistant' && !m.error && (m.ttftMs || m.totalMs) && (
                    <div className="row" style={{ marginTop: 8, gap: 6 }}>
                      {m.ttftMs !== undefined && <Badge tone="neutral">TTFT {m.ttftMs}ms</Badge>}
                      {m.totalMs !== undefined && <Badge tone="neutral">{m.totalMs}ms</Badge>}
                      <CopyButton text={m.text} />
                    </div>
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        <div className="chat-composer">
          {attachedImage && (
            <div className="row">
              <img src={attachedImage} alt="待发送图片" style={{ height: 48, borderRadius: 6 }} />
              <button type="button" className="icon-btn btn-sm" onClick={() => setAttachedImage(undefined)}>
                <X />
              </button>
            </div>
          )}
          <div className="chat-composer-row">
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={handleFile} />
            <button
              type="button"
              className="icon-btn"
              title="上传图片"
              aria-label="上传图片"
              onClick={() => fileRef.current?.click()}
            >
              <ImagePlus />
            </button>
            <textarea
              rows={1}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onPaste={handlePaste}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  send()
                }
              }}
              placeholder="输入消息，Enter 发送…"
            />
            {streaming ? (
              <button type="button" className="danger" onClick={() => abortRef.current?.abort()}>
                <Square /> 停止
              </button>
            ) : (
              <button type="button" className="primary" onClick={() => send()}>
                <Send /> 发送
              </button>
            )}
          </div>
        </div>
      </div>

      {showParams && (
        <aside className="playground-side form-stack">
          <div className="row-between">
            <h3>参数</h3>
            <button type="button" className="icon-btn btn-sm" onClick={() => setShowParams(false)}>
              <X />
            </button>
          </div>
          <label>
            <span>System Prompt</span>
            <textarea
              rows={4}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
            />
          </label>
          <label>
            <span>Temperature · {temperature.toFixed(1)}</span>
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
            <span>Max Tokens · {maxTokens}</span>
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
      )}
    </div>
  )
}

export default function Playground() {
  const hashModel = location.hash.split('/')[1]
  const [mode, setMode] = useState<'vision' | 'chat'>(hashModel ? 'chat' : 'vision')
  return (
    <div className="stack">
      <div className="row">
        <div className="tabs" role="tablist">
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={mode === 'vision'}
            onClick={() => setMode('vision')}
          >
            <Layers />
            视觉联动
          </button>
          <button
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={mode === 'chat'}
            onClick={() => setMode('chat')}
          >
            <Sparkles />
            流式对话
          </button>
        </div>
      </div>

      {mode === 'vision' ? <VisionCascadeLab /> : <ChatLab />}
    </div>
  )
}
