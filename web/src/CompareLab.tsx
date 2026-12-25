import { useEffect, useMemo, useRef, useState } from 'react'
import { CheckCircle2, Play, Scale, Upload, XCircle } from 'lucide-react'
import {
  fetchSampleAsBase64,
  getSampleManifest,
  request,
  type InferResult,
  type SampleImage,
} from './api'
import { localizeLabel } from './DetectionOverlay'
import { Badge, useConsole } from './ui'

type VlmRunOutcome = {
  modelId: string
  modelName: string
  confirmed?: boolean
  description: string
  latencyMs: number
  error?: string
}

function parseVlmOutcome(raw: string): { confirmed?: boolean; description: string } {
  const trimmed = raw.trim()
  try {
    const start = trimmed.indexOf('{')
    const end = trimmed.lastIndexOf('}')
    if (start >= 0 && end > start) {
      const parsed = JSON.parse(trimmed.slice(start, end + 1)) as Record<string, unknown>
      return {
        confirmed: typeof parsed.confirmed === 'boolean' ? parsed.confirmed : undefined,
        description:
          typeof parsed.description === 'string' && parsed.description.trim()
            ? parsed.description
            : trimmed,
      }
    }
  } catch {
    // Fallback to raw text
  }
  return { description: trimmed }
}

export function CompareLab() {
  const { data, notice } = useConsole()
  const enabledVlms = useMemo(
    () =>
      data.models.filter(
        (m) => !m.disabled && (!m.type || m.type === 'vlm' || m.type === 'llm'),
      ),
    [data.models],
  )
  const [samples, setSamples] = useState<SampleImage[]>([])
  const [imageUrl, setImageUrl] = useState<string>('')
  const [imageB64, setImageB64] = useState<string>('')
  const [algoId, setAlgoId] = useState(data.algorithms[0]?.id ?? 'yolo-industrial')
  const [vlmA, setVlmA] = useState(enabledVlms[0]?.id ?? '')
  const [vlmB, setVlmB] = useState(enabledVlms[1]?.id ?? enabledVlms[0]?.id ?? '')
  const [prompt, setPrompt] = useState(
    '请结合小模型检测结果复核画面是否存在真实安全异常，返回 JSON：{"confirmed": true/false, "description": "简明判断依据"}',
  )
  const [running, setRunning] = useState(false)
  const [smallRes, setSmallRes] = useState<(InferResult & { elapsedMs: number }) | null>(null)
  const [resA, setResA] = useState<VlmRunOutcome | null>(null)
  const [resB, setResB] = useState<VlmRunOutcome | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    getSampleManifest()
      .then((m) => {
        setSamples(m.images)
        if (m.images[0]) {
          setImageUrl(m.images[0].url)
          fetchSampleAsBase64(m.images[0].url)
            .then((b) => setImageB64(b.dataUrl))
            .catch(() => {})
        }
      })
      .catch(() => {})
  }, [])

  const pickSample = async (s: SampleImage) => {
    setImageUrl(s.url)
    try {
      const b = await fetchSampleAsBase64(s.url)
      setImageB64(b.dataUrl)
    } catch {
      notice('加载样本失败', 'error')
    }
  }

  const onUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = String(reader.result ?? '')
      setImageUrl(dataUrl)
      setImageB64(dataUrl)
    }
    reader.readAsDataURL(file)
  }

  const runCompare = async () => {
    if (!imageB64) {
      notice('请先选择或上传测试图片', 'error')
      return
    }
    setRunning(true)
    setSmallRes(null)
    setResA(null)
    setResB(null)
    try {
      const t0 = performance.now()
      const det = await request<InferResult>(`algorithms/${encodeURIComponent(algoId)}/test`, {
        image: imageB64,
        annotate: true,
      })
      const detMs = Math.round(performance.now() - t0)
      setSmallRes({ ...det, elapsedMs: detMs })

      const detSummary = JSON.stringify(det.detections ?? [])
      const dataUri = imageB64.startsWith('data:')
        ? imageB64
        : `data:image/jpeg;base64,${imageB64}`

      const runVlm = async (mid: string): Promise<VlmRunOutcome | null> => {
        if (!mid) return null
        const mName = data.models.find((m) => m.id === mid)?.name ?? mid
        const s0 = performance.now()
        try {
          const resp = await request<{
            choices?: { message?: { content?: string } }[]
          }>('/api/v1/chat/completions', {
            model: mid,
            max_tokens: 512,
            temperature: 0.1,
            stream: false,
            messages: [
              {
                role: 'user',
                content: [
                  { type: 'text', text: `${prompt}\n小模型检测结果：${detSummary}` },
                  { type: 'image_url', image_url: { url: dataUri } },
                ],
              },
            ],
          })
          const text = resp.choices?.[0]?.message?.content ?? ''
          const parsed = parseVlmOutcome(text)
          return {
            modelId: mid,
            modelName: mName,
            confirmed: parsed.confirmed,
            description: parsed.description,
            latencyMs: Math.round(performance.now() - s0),
          }
        } catch (err) {
          return {
            modelId: mid,
            modelName: mName,
            description: '',
            latencyMs: Math.round(performance.now() - s0),
            error: err instanceof Error ? err.message : '调用失败',
          }
        }
      }

      const [outA, outB] = await Promise.all([runVlm(vlmA), runVlm(vlmB)])
      setResA(outA)
      setResB(outB)
    } catch (err) {
      notice(err instanceof Error ? err.message : 'A/B 评测失败', 'error')
    } finally {
      setRunning(false)
    }
  }

  return (
    <div className="stack" style={{ gap: 14 }}>
      <section className="surface stack" style={{ gap: 12 }}>
        <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="row" style={{ gap: 8 }}>
            <Scale size={16} />
            <strong>大小模型 A/B 协同对比评测</strong>
            <span className="muted" style={{ fontSize: 12 }}>
              同一画面并行对比「纯小模型」与两款 VLM 复核模型的准确性、拦截效果和耗时
            </span>
          </div>
          <div className="row" style={{ gap: 8 }}>
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={onUpload} />
            <button type="button" className="btn-sm" onClick={() => fileRef.current?.click()}>
              <Upload size={14} /> 上传图片
            </button>
            <button
              type="button"
              className="primary btn-sm"
              disabled={running}
              onClick={runCompare}
            >
              <Play size={14} /> {running ? '并行评测中…' : '开始 A/B 对比'}
            </button>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 10 }}>
          <label className="field">
            <span>小模型初筛算法</span>
            <select value={algoId} onChange={(e) => setAlgoId(e.target.value)}>
              {data.algorithms.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>对比 VLM · A</span>
            <select value={vlmA} onChange={(e) => setVlmA(e.target.value)}>
              <option value="">不启用</option>
              {enabledVlms.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.engine})
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>对比 VLM · B</span>
            <select value={vlmB} onChange={(e) => setVlmB(e.target.value)}>
              <option value="">不启用</option>
              {enabledVlms.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.engine})
                </option>
              ))}
            </select>
          </label>
        </div>

        <label className="field">
          <span>统一复核 Prompt</span>
          <input value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        </label>

        {samples.length > 0 && (
          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <span className="muted" style={{ fontSize: 12 }}>快速素材：</span>
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                className={imageUrl === s.url ? 'primary btn-sm' : 'ghost btn-sm'}
                onClick={() => pickSample(s)}
              >
                {s.name}
              </button>
            ))}
          </div>
        )}
      </section>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 14 }}>
        {/* Column 1: Small Model */}
        <section className="surface stack" style={{ gap: 10 }}>
          <div className="row-between">
            <strong>纯小模型结果</strong>
            {smallRes && <Badge tone="info">{smallRes.elapsedMs} ms</Badge>}
          </div>
          {(smallRes?.annotated_image || imageUrl) && (
            <img
              src={
                smallRes?.annotated_image
                  ? smallRes.annotated_image.startsWith('data:')
                    ? smallRes.annotated_image
                    : `data:image/jpeg;base64,${smallRes.annotated_image}`
                  : imageUrl
              }
              alt="对比输入"
              style={{ width: '100%', height: 210, objectFit: 'contain', borderRadius: 8, background: '#0f172a' }}
            />
          )}
          {smallRes ? (
            <div className="stack" style={{ gap: 6, fontSize: 12.5 }}>
              <div>最高置信度：{((smallRes.score ?? 0) * 100).toFixed(1)}% · 目标数：{smallRes.detections?.length ?? 0}</div>
              {(smallRes.detections ?? []).slice(0, 6).map((d, i) => (
                <div key={i} className="muted">
                  • {localizeLabel(d.label)} ({((d.score ?? 0) * 100).toFixed(0)}%)
                </div>
              ))}
            </div>
          ) : (
            <div className="muted" style={{ fontSize: 12 }}>点击「开始 A/B 对比」查看结果</div>
          )}
        </section>

        {/* Column 2 & 3: VLM A / VLM B */}
        {[
          { title: 'VLM 复核 · A', res: resA },
          { title: 'VLM 复核 · B', res: resB },
        ].map(({ title, res }) => (
          <section key={title} className="surface stack" style={{ gap: 10 }}>
            <div className="row-between">
              <strong>{res?.modelName || title}</strong>
              {res && <Badge tone={res.error ? 'danger' : 'info'}>{res.latencyMs} ms</Badge>}
            </div>
            {res ? (
              res.error ? (
                <div style={{ color: 'var(--danger, #ef4444)', fontSize: 12.5 }}>{res.error}</div>
              ) : (
                <div className="stack" style={{ gap: 8 }}>
                  <div className="row" style={{ gap: 6 }}>
                    {res.confirmed === true ? (
                      <Badge tone="danger">
                        <CheckCircle2 size={12} /> 确认真警 (confirmed=true)
                      </Badge>
                    ) : res.confirmed === false ? (
                      <Badge tone="success">
                        <XCircle size={12} /> 拦截误报 (confirmed=false)
                      </Badge>
                    ) : (
                      <Badge tone="neutral">自由文本输出</Badge>
                    )}
                  </div>
                  <div style={{ fontSize: 13, lineHeight: 1.6, whiteSpace: 'pre-wrap' }}>
                    {res.description}
                  </div>
                </div>
              )
            ) : (
              <div className="muted" style={{ fontSize: 12 }}>等待运行…</div>
            )}
          </section>
        ))}
      </div>
    </div>
  )
}
