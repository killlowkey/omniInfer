import { useEffect, useRef, useState, type ChangeEvent, type ClipboardEvent } from 'react'
import {
  Copy,
  ImagePlus,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react'
import { streamChat, type ChatTurn } from './api'
import { Badge, useConsole } from './ui'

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
  '请概括 OmniInfer 适合解决哪类工业与安防推理场景？',
  '当产线质检发现表面划痕缺陷时，建议按怎样的流程分级与复检？',
  '帮我设计一套「视觉初筛 + 多模态复核 + SOP 检索」的报警降噪方案。',
]

export default function Playground() {
  const { data, refresh, notice } = useConsole()
  const chatModels = data.models.filter((m) => !m.type || ['llm', 'vlm'].includes(m.type))
  const hashModel = location.hash.split('/')[1]
  const initialModel =
    chatModels.find((m) => m.id === hashModel)?.id ??
    chatModels.find((m) => m.engine !== 'mock')?.id ??
    chatModels[0]?.id ??
    'demo'

  const [model, setModel] = useState(initialModel)
  const [protocol, setProtocol] = useState<'openai' | 'anthropic'>('openai')
  const [systemPrompt, setSystemPrompt] = useState(
    '你是 OmniInfer 多模态推理助手，回答简洁、结构清晰，优先给出可执行建议。',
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
    let firstAt: number | undefined

    try {
      await streamChat({
        protocol,
        model,
        messages: turns,
        temperature,
        maxTokens,
        signal: ctrl.signal,
        onDelta: (chunk) => {
          if (firstAt === undefined) firstAt = performance.now()
          const ttftMs = Math.round(firstAt - started)
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, text: m.text + chunk, ttftMs } : m)),
          )
        },
      })
      const totalMs = Math.round(performance.now() - started)
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, totalMs } : m)),
      )
      refresh()
    } catch (err) {
      if (!ctrl.signal.aborted) {
        const msg = err instanceof Error ? err.message : String(err)
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, error: msg } : m)),
        )
        notice(msg, 'error')
      }
    } finally {
      abortRef.current = null
      setStreaming(false)
    }
  }

  function send(textOverride?: string) {
    const content = (textOverride ?? draft).trim()
    if (!content && !attachedImage) return
    const userMsg: UiMessage = {
      id: 'u_' + Date.now().toString(36),
      role: 'user',
      text: content || '请描述并分析这张图片中的关键信息。',
      image: attachedImage,
    }
    setDraft('')
    setAttachedImage(undefined)
    void runCompletion([...messages, userMsg])
  }

  function regenerate() {
    if (streaming || !messages.length) return
    const lastUserIdx = [...messages].reverse().findIndex((m) => m.role === 'user')
    if (lastUserIdx === -1) return
    const cut = messages.length - lastUserIdx
    void runCompletion(messages.slice(0, cut))
  }

  const activeModel = chatModels.find((m) => m.id === model)

  return (
    <div className="playground-shell">
      <aside className="playground-side">
        <div className="row-between">
          <h2>推理参数</h2>
          {activeModel && <Badge tone="info">{activeModel.engine}</Badge>}
        </div>

        <div className="form-stack">
          <label>
            <span>目标模型</span>
            <select value={model} onChange={(e) => setModel(e.target.value)}>
              {chatModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.id})
                </option>
              ))}
            </select>
          </label>

          <div>
            <span className="field-label" style={{ marginBottom: 6 }}>
              接口协议
            </span>
            <div className="tabs tabs-2">
              <button
                type="button"
                className="tab-btn"
                aria-selected={protocol === 'openai'}
                onClick={() => setProtocol('openai')}
              >
                OpenAI
              </button>
              <button
                type="button"
                className="tab-btn"
                aria-selected={protocol === 'anthropic'}
                onClick={() => setProtocol('anthropic')}
              >
                Anthropic
              </button>
            </div>
          </div>

          <label>
            <div className="row-between">
              <span>Temperature</span>
              <span className="mono">{temperature.toFixed(1)}</span>
            </div>
            <input
              type="range"
              min="0"
              max="2"
              step="0.1"
              value={temperature}
              style={{ padding: 0, minHeight: 24, border: 0, background: 'transparent' }}
              onChange={(e) => setTemperature(Number(e.target.value))}
            />
          </label>

          <label>
            <span>最大输出 Token</span>
            <input
              type="number"
              min="64"
              max="8192"
              step="64"
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
            />
          </label>

          <label>
            <span>系统提示词</span>
            <textarea
              rows={5}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
            />
          </label>
        </div>
      </aside>

      <section className="playground-main">
        <div className="toolbar" style={{ background: 'var(--surface)' }}>
          <div className="row">
            <strong>{activeModel?.name ?? model}</strong>
            <span className="mono-pill">
              {protocol === 'anthropic' ? 'POST /v1/messages' : 'POST /v1/chat/completions'}
            </span>
            <Badge tone="success">SSE 流式</Badge>
          </div>
          <div className="row">
            <button
              type="button"
              className="btn-sm ghost"
              disabled={streaming || !messages.some((m) => m.role === 'user')}
              onClick={regenerate}
            >
              <RotateCcw />
              重新生成
            </button>
            <button
              type="button"
              className="btn-sm ghost"
              disabled={streaming || !messages.length}
              onClick={() => setMessages([])}
            >
              <Trash2 />
              清空对话
            </button>
          </div>
        </div>

        <div className="chat-feed" ref={feedRef}>
          {!messages.length ? (
            <div className="empty" style={{ margin: 'auto 0' }}>
              <div className="empty-icon">
                <Sparkles />
              </div>
              <strong>开始多模态流式推理</strong>
              <small>输入文本或粘贴 / 上传图片，实时测试当前接入的大模型与视觉模型</small>
              <div className="row" style={{ justifyContent: 'center', marginTop: 12, maxWidth: 640 }}>
                {STARTERS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="btn-sm"
                    style={{ whiteSpace: 'normal', textAlign: 'left', height: 'auto', padding: '8px 12px' }}
                    onClick={() => send(prompt)}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => (
              <div key={m.id} className={`chat-msg ${m.role}`}>
                <div className="chat-bubble">
                  {m.image && <img src={m.image} alt="对话附件" className="chat-img" />}
                  {m.error ? (
                    <span style={{ color: 'var(--danger)' }}>请求失败：{m.error}</span>
                  ) : m.text ? (
                    m.text
                  ) : (
                    <span className="muted">正在思考…</span>
                  )}
                </div>
                {m.role === 'assistant' && (m.ttftMs !== undefined || m.text) && (
                  <div className="row" style={{ paddingInline: 4, gap: 10 }}>
                    {m.ttftMs !== undefined && <small>首字 {m.ttftMs} ms</small>}
                    {m.totalMs !== undefined && <small>总计 {m.totalMs} ms</small>}
                    {m.text && (
                      <button
                        type="button"
                        className="ghost btn-sm"
                        style={{ minHeight: 22, padding: '0 6px', fontSize: 11.5 }}
                        onClick={async () => {
                          await navigator.clipboard.writeText(m.text)
                          notice('已复制回复', 'success')
                        }}
                      >
                        <Copy style={{ width: 12, height: 12 }} />
                        复制
                      </button>
                    )}
                  </div>
                )}
              </div>
            ))
          )}
        </div>

        <div className="chat-composer">
          {attachedImage && (
            <div className="row">
              <img src={attachedImage} alt="待发送图片" className="upload-thumb" />
              <div className="grow">
                <strong style={{ fontSize: 13 }}>已附加视觉图片</strong>
                <small>将随本轮消息一起发送给模型</small>
              </div>
              <button
                type="button"
                className="icon-btn btn-sm"
                aria-label="移除图片"
                onClick={() => setAttachedImage(undefined)}
              >
                <X />
              </button>
            </div>
          )}
          <div className="chat-composer-row">
            <input
              ref={fileRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              style={{ display: 'none' }}
              onChange={handleFile}
            />
            <button
              type="button"
              className="icon-btn"
              title="上传图片（也支持直接粘贴）"
              aria-label="上传图片"
              disabled={streaming}
              onClick={() => fileRef.current?.click()}
            >
              <ImagePlus />
            </button>
            <textarea
              rows={1}
              value={draft}
              disabled={streaming}
              placeholder="输入消息，Enter 发送，Shift+Enter 换行，支持粘贴图片…"
              onPaste={handlePaste}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  send()
                }
              }}
            />
            {streaming ? (
              <button
                type="button"
                className="danger pill"
                onClick={() => abortRef.current?.abort()}
              >
                <Square style={{ width: 13, height: 13 }} />
                停止
              </button>
            ) : (
              <button
                type="button"
                className="primary pill"
                disabled={!draft.trim() && !attachedImage}
                onClick={() => send()}
              >
                <Send style={{ width: 14, height: 14 }} />
                发送
              </button>
            )}
          </div>
        </div>
      </section>
    </div>
  )
}
