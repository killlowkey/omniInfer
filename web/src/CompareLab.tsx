import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  Code2,
  Eye,
  Maximize2,
  Play,
  RotateCcw,
  Scale,
  Square,
  XCircle,
} from 'lucide-react'
import {
  fetchSampleAsBase64,
  getSampleManifest,
  request,
  type InferResult,
  type SampleImage,
} from './api'
import { localizeLabel } from './DetectionOverlay'
import {
  Badge,
  CopyButton,
  hasOpenOverlay,
  ImageLightbox,
  MediaDropzone,
  useConsole,
} from './ui'

export type ExternalCompareImage = {
  url: string
  base64: string
  name?: string
}

type VlmRunOutcome = {
  modelId: string
  modelName: string
  confirmed?: boolean
  description: string
  rawText: string
  latencyMs: number
  error?: string
}

const DEFAULT_COMPARE_PROMPT =
  '请结合小模型检测结果复核画面是否存在真实安全异常，返回 JSON：{"confirmed": true/false, "description": "简明判断依据"}'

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

function formatVerdictText(res: VlmRunOutcome | null): string {
  if (!res) return '未启用'
  if (res.error) return `调用失败（${res.error}）`
  if (res.confirmed === true) return '确认真警'
  if (res.confirmed === false) return '拦截误报'
  return '自由文本输出'
}

export function CompareLab({
  externalImage,
  onExternalImageConsumed,
  active = true,
}: {
  externalImage?: ExternalCompareImage | null
  onExternalImageConsumed?: () => void
  active?: boolean
} = {}) {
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
  const [imageName, setImageName] = useState<string>('')
  const [activeSampleId, setActiveSampleId] = useState<string>('')

  const [algoId, setAlgoId] = useState(
    data.algorithms.find((a) => a.id === 'yolo-industrial')?.id ??
      data.algorithms.find((a) => a.engine !== 'mock')?.id ??
      data.algorithms[0]?.id ??
      'yolo-industrial',
  )
  const [threshold, setThreshold] = useState(0.28)
  const [vlmA, setVlmA] = useState(enabledVlms[0]?.id ?? '')
  const [vlmB, setVlmB] = useState(enabledVlms[1]?.id ?? enabledVlms[0]?.id ?? '')
  const [prompt, setPrompt] = useState(DEFAULT_COMPARE_PROMPT)

  const [running, setRunning] = useState(false)
  const [runningSmall, setRunningSmall] = useState(false)
  const [runningA, setRunningA] = useState(false)
  const [runningB, setRunningB] = useState(false)

  const [smallRes, setSmallRes] = useState<(InferResult & { elapsedMs: number }) | null>(null)
  const [smallError, setSmallError] = useState('')
  const [resA, setResA] = useState<VlmRunOutcome | null>(null)
  const [resB, setResB] = useState<VlmRunOutcome | null>(null)
  const [showRawA, setShowRawA] = useState(false)
  const [showRawB, setShowRawB] = useState(false)
  const [lightboxOpen, setLightboxOpen] = useState(false)

  const [nowTick, setNowTick] = useState(() => performance.now())
  const startTimesRef = useRef({ small: 0, a: 0, b: 0 })
  const abortRef = useRef<AbortController | null>(null)
  const sampleLoadSeqRef = useRef(0)
  const vlmInitedRef = useRef(enabledVlms.length > 0)

  // Fallback algorithm selection if list changes
  useEffect(() => {
    if (data.algorithms.length && !data.algorithms.some((a) => a.id === algoId)) {
      setAlgoId(data.algorithms[0].id)
    }
  }, [data.algorithms, algoId])

  // Fallback enabledVlms selection cleanly
  useEffect(() => {
    if (!enabledVlms.length) {
      if (vlmA) setVlmA('')
      if (vlmB) setVlmB('')
      return
    }
    if (!vlmInitedRef.current) {
      vlmInitedRef.current = true
      setVlmA(enabledVlms[0]?.id ?? '')
      setVlmB(enabledVlms[1]?.id ?? '')
      return
    }
    if (vlmA && !enabledVlms.some((m) => m.id === vlmA)) {
      setVlmA(enabledVlms[0]?.id ?? '')
    }
    if (vlmB && !enabledVlms.some((m) => m.id === vlmB)) {
      setVlmB(enabledVlms[1]?.id ?? '')
    }
  }, [enabledVlms, vlmA, vlmB])

  // Live timer ticker while any column is running
  useEffect(() => {
    if (!running) return
    setNowTick(performance.now())
    const timer = window.setInterval(() => setNowTick(performance.now()), 100)
    return () => window.clearInterval(timer)
  }, [running])

  // Cleanup abort on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort()
    }
  }, [])

  const clearResults = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    setRunning(false)
    setRunningSmall(false)
    setRunningA(false)
    setRunningB(false)
    setSmallRes(null)
    setSmallError('')
    setResA(null)
    setResB(null)
    setShowRawA(false)
    setShowRawB(false)
  }, [])

  // Load initial sample manifest
  useEffect(() => {
    let mounted = true
    getSampleManifest()
      .then((m) => {
        if (!mounted) return
        setSamples(m.images)
        if (m.images[0] && !imageUrl) {
          const first = m.images[0]
          setImageUrl(first.url)
          setImageName(first.name)
          setActiveSampleId(first.id)
          const seq = ++sampleLoadSeqRef.current
          fetchSampleAsBase64(first.url)
            .then((b) => {
              if (mounted && sampleLoadSeqRef.current === seq) {
                setImageB64(b.dataUrl)
              }
            })
            .catch(() => {})
        }
      })
      .catch(() => {})
    return () => {
      mounted = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Accept external image passed from Vision or Video tab
  useEffect(() => {
    if (!externalImage) return
    sampleLoadSeqRef.current++
    clearResults()
    const uri = externalImage.base64.startsWith('data:')
      ? externalImage.base64
      : `data:image/jpeg;base64,${externalImage.base64}`
    setImageUrl(externalImage.url || uri)
    setImageB64(uri)
    setImageName(externalImage.name || '来自实验室画面')
    setActiveSampleId('')
    onExternalImageConsumed?.()
  }, [externalImage, onExternalImageConsumed, clearResults])

  const pickSample = useCallback(
    async (s: SampleImage) => {
      const seq = ++sampleLoadSeqRef.current
      clearResults()
      setImageUrl(s.url)
      setImageB64('')
      setImageName(s.name)
      setActiveSampleId(s.id)
      try {
        const b = await fetchSampleAsBase64(s.url)
        if (sampleLoadSeqRef.current === seq) {
          setImageB64(b.dataUrl)
        }
      } catch {
        if (sampleLoadSeqRef.current === seq) {
          notice('加载样本失败', 'error')
        }
      }
    },
    [clearResults, notice],
  )

  const handleSelectImage = useCallback(
    (file: File, dataUrl: string) => {
      sampleLoadSeqRef.current++
      clearResults()
      setImageUrl(dataUrl)
      setImageB64(dataUrl)
      setImageName(file.name)
      setActiveSampleId('')
    },
    [clearResults],
  )

  const handleClearImage = useCallback(() => {
    sampleLoadSeqRef.current++
    clearResults()
    setImageUrl('')
    setImageB64('')
    setImageName('')
    setActiveSampleId('')
  }, [clearResults])

  // Global Ctrl+V paste support when Compare tab is active and no modal/drawer is open
  useEffect(() => {
    if (!active) return
    const onPaste = (e: globalThis.ClipboardEvent) => {
      if (hasOpenOverlay()) return
      const target = e.target as HTMLElement | null
      if (target && (target.tagName === 'TEXTAREA' || target.tagName === 'INPUT')) {
        const hasImg = Array.from(e.clipboardData?.items ?? []).some((x) =>
          x.type.startsWith('image/'),
        )
        if (!hasImg) return
      }
      const item = Array.from(e.clipboardData?.items ?? []).find((x) => x.type.startsWith('image/'))
      const file = item?.getAsFile()
      if (!file) return
      if (file.size > 11 * 1024 * 1024) {
        notice('图片不能超过 11 MB', 'error')
        return
      }
      e.preventDefault()
      const reader = new FileReader()
      reader.onload = () => {
        handleSelectImage(file, String(reader.result))
        notice('已粘贴图片到 A/B 对比', 'info')
      }
      reader.readAsDataURL(file)
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [active, handleSelectImage, notice])

  const stopCompare = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    setRunning(false)
    setRunningSmall(false)
    setRunningA(false)
    setRunningB(false)
    notice('已停止本次 A/B 评测', 'info')
  }, [notice])

  const runCompare = useCallback(async () => {
    if (running) {
      stopCompare()
      return
    }
    if (!imageB64) {
      notice('请先选择或上传测试图片', 'error')
      return
    }
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setRunning(true)
    setSmallRes(null)
    setSmallError('')
    setResA(null)
    setResB(null)
    setShowRawA(false)
    setShowRawB(false)
    setRunningSmall(true)
    setRunningA(Boolean(vlmA))
    setRunningB(Boolean(vlmB))

    const t0 = performance.now()
    startTimesRef.current = { small: t0, a: t0, b: t0 }

    try {
      const det = await request<InferResult>(
        `algorithms/${encodeURIComponent(algoId)}/test`,
        {
          image: imageB64,
          annotate: true,
          threshold,
        },
        ctrl.signal,
      )
      if (ctrl.signal.aborted) return
      const detMs = Math.round(performance.now() - t0)
      setSmallRes({ ...det, elapsedMs: detMs })
      setRunningSmall(false)

      const detSummary = JSON.stringify(det.detections ?? [])
      const dataUri = imageB64.startsWith('data:')
        ? imageB64
        : `data:image/jpeg;base64,${imageB64}`

      const runOneVlm = async (mid: string, slot: 'A' | 'B') => {
        if (!mid) return
        const mName = data.models.find((m) => m.id === mid)?.name ?? mid
        const s0 = performance.now()
        if (slot === 'A') startTimesRef.current.a = s0
        else startTimesRef.current.b = s0

        try {
          const resp = await request<{
            choices?: { message?: { content?: string } }[]
          }>(
            '/api/v1/chat/completions',
            {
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
            },
            ctrl.signal,
          )
          if (ctrl.signal.aborted) return
          const text = resp.choices?.[0]?.message?.content ?? ''
          const parsed = parseVlmOutcome(text)
          const outcome: VlmRunOutcome = {
            modelId: mid,
            modelName: mName,
            confirmed: parsed.confirmed,
            description: parsed.description,
            rawText: text,
            latencyMs: Math.round(performance.now() - s0),
          }
          if (slot === 'A') setResA(outcome)
          else setResB(outcome)
        } catch (err) {
          if (ctrl.signal.aborted) return
          const outcome: VlmRunOutcome = {
            modelId: mid,
            modelName: mName,
            description: '',
            rawText: '',
            latencyMs: Math.round(performance.now() - s0),
            error: err instanceof Error ? err.message : '调用失败',
          }
          if (slot === 'A') setResA(outcome)
          else setResB(outcome)
        } finally {
          if (slot === 'A') setRunningA(false)
          else setRunningB(false)
        }
      }

      await Promise.allSettled([
        vlmA ? runOneVlm(vlmA, 'A') : Promise.resolve(),
        vlmB ? runOneVlm(vlmB, 'B') : Promise.resolve(),
      ])
    } catch (err) {
      if (!ctrl.signal.aborted) {
        const msg = err instanceof Error ? err.message : 'A/B 评测失败'
        setSmallError(msg)
        notice(msg, 'error')
      }
      setRunningSmall(false)
      setRunningA(false)
      setRunningB(false)
    } finally {
      if (abortRef.current === ctrl) {
        abortRef.current = null
        setRunning(false)
        setRunningSmall(false)
        setRunningA(false)
        setRunningB(false)
      }
    }
  }, [algoId, data.models, imageB64, notice, prompt, running, stopCompare, threshold, vlmA, vlmB])

  const sameVlmWarning = Boolean(vlmA && vlmB && vlmA === vlmB)
  const noVlmWarning = !vlmA && !vlmB

  // Comparison summary bar metrics
  const summaryInfo = useMemo(() => {
    if (!resA && !resB) return null
    let verdictLabel = ''
    let verdictTone: 'success' | 'warning' | 'danger' | 'info' | 'neutral' = 'info'

    if (resA && resB) {
      if (resA.error || resB.error) {
        verdictLabel = '部分模型调用出错，请检查模型配置或网络状态'
        verdictTone = 'danger'
      } else if (resA.confirmed !== undefined && resB.confirmed !== undefined) {
        if (resA.confirmed === resB.confirmed) {
          verdictLabel = resA.confirmed
            ? '结论一致：VLM A 与 VLM B 均确认存在安全异常'
            : '结论一致：VLM A 与 VLM B 均判定为误报并拦截'
          verdictTone = resA.confirmed ? 'warning' : 'success'
        } else {
          verdictLabel = `结论分歧：${resA.modelName} 判定「${resA.confirmed ? '真警' : '误报'}」，而 ${resB.modelName} 判定「${resB.confirmed ? '真警' : '误报'}」`
          verdictTone = 'danger'
        }
      } else {
        verdictLabel = '至少一方返回自由文本，未输出标准 confirmed 字段，请人工比对正文'
        verdictTone = 'neutral'
      }
    } else {
      const done = resA ?? resB
      verdictLabel = `${done?.modelName} 已返回：${formatVerdictText(done)}`
      verdictTone = done?.error ? 'danger' : 'info'
    }

    let speedLabel = ''
    if (resA && resB && !resA.error && !resB.error && resA.latencyMs > 0 && resB.latencyMs > 0) {
      const faster = resA.latencyMs <= resB.latencyMs ? 'A' : 'B'
      const ratio =
        Math.max(resA.latencyMs, resB.latencyMs) / Math.max(1, Math.min(resA.latencyMs, resB.latencyMs))
      speedLabel =
        ratio < 1.08
          ? `耗时相近（A ${resA.latencyMs}ms · B ${resB.latencyMs}ms）`
          : `耗时对比：A ${resA.latencyMs}ms vs B ${resB.latencyMs}ms（VLM ${faster} 快 ${ratio.toFixed(1)}x）`
    }

    return { verdictLabel, verdictTone, speedLabel }
  }, [resA, resB])

  const markdownReport = useMemo(() => {
    if (!smallRes && !resA && !resB) return ''
    const algoName = data.algorithms.find((a) => a.id === algoId)?.name ?? algoId
    const detLines = (smallRes?.detections ?? [])
      .slice(0, 12)
      .map((d) => `${localizeLabel(d.label)} (${((d.score ?? 0) * 100).toFixed(0)}%)`)
      .join('、')
    const lines = [
      `## 大小模型 A/B 协同对比报告`,
      ``,
      `- **测试素材**：${imageName || '自定义图片'}`,
      `- **小模型算法**：${algoName}（阈值 ${threshold.toFixed(2)}）`,
      `- **小模型结果**：${smallRes ? `耗时 ${smallRes.elapsedMs}ms，检出 ${smallRes.detections?.length ?? 0} 个目标（最高置信度 ${((smallRes.score ?? 0) * 100).toFixed(1)}%）${detLines ? `：${detLines}` : ''}` : '未运行'}`,
      ``,
      `| 评测项 | 模型 | 结论 | 耗时 | 说明 |`,
      `| --- | --- | --- | --- | --- |`,
    ]
    if (resA) {
      lines.push(
        `| VLM A | ${resA.modelName} | ${formatVerdictText(resA)} | ${resA.latencyMs}ms | ${(resA.error || resA.description).replace(/\n+/g, ' ')} |`,
      )
    }
    if (resB) {
      lines.push(
        `| VLM B | ${resB.modelName} | ${formatVerdictText(resB)} | ${resB.latencyMs}ms | ${(resB.error || resB.description).replace(/\n+/g, ' ')} |`,
      )
    }
    if (summaryInfo) {
      lines.push('', `> **对比摘要**：${summaryInfo.verdictLabel}${summaryInfo.speedLabel ? `；${summaryInfo.speedLabel}` : ''}`)
    }
    return lines.join('\n')
  }, [algoId, data.algorithms, imageName, resA, resB, smallRes, summaryInfo, threshold])

  const displayPreview = smallRes?.annotated_image
    ? smallRes.annotated_image.startsWith('data:')
      ? smallRes.annotated_image
      : `data:image/jpeg;base64,${smallRes.annotated_image}`
    : imageUrl

  const smallElapsedSec = runningSmall
    ? Math.max(0, (nowTick - startTimesRef.current.small) / 1000).toFixed(1)
    : null
  const aElapsedSec = runningA
    ? Math.max(0, (nowTick - startTimesRef.current.a) / 1000).toFixed(1)
    : null
  const bElapsedSec = runningB
    ? Math.max(0, (nowTick - startTimesRef.current.b) / 1000).toFixed(1)
    : null

  return (
    <div className="stack" style={{ gap: 14 }}>
      <section className="surface stack" style={{ gap: 12 }}>
        <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="row" style={{ gap: 8 }}>
            <Scale size={16} />
            <strong>大小模型 A/B 协同对比评测</strong>
          </div>
          <div className="row" style={{ gap: 8 }}>
            {markdownReport && (
              <CopyButton
                text={markdownReport}
                label="复制 Markdown 对比报告"
                className="btn-sm"
              />
            )}
            {running ? (
              <button type="button" className="danger btn-sm" onClick={stopCompare}>
                <Square size={14} /> 停止评测
              </button>
            ) : (
              <button
                type="button"
                className="primary btn-sm"
                disabled={!imageB64}
                onClick={() => void runCompare()}
              >
                <Play size={14} /> 开始 A/B 对比
              </button>
            )}
          </div>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
            gap: 10,
          }}
        >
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
            <span>检测置信度阈值 · {threshold.toFixed(2)}</span>
            <div className="row" style={{ minHeight: 36 }}>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                style={{ width: '100%' }}
              />
            </div>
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

        {(sameVlmWarning || noVlmWarning) && (
          <div className="inline-alert" role="status">
            <AlertTriangle />
            <span>
              {noVlmWarning
                ? '当前未启用任何 VLM 对比模型，本次运行仅执行小模型初筛检测。'
                : 'VLM A 与 VLM B 当前选择了同一模型，建议选择两个不同模型以观察复核差异。'}
            </span>
          </div>
        )}

        <label className="field">
          <span className="row-between">
            <span>统一复核 Prompt</span>
            {prompt !== DEFAULT_COMPARE_PROMPT && (
              <button
                type="button"
                className="ghost btn-sm"
                style={{ minHeight: 22, padding: '0 6px', fontSize: 11.5 }}
                onClick={() => setPrompt(DEFAULT_COMPARE_PROMPT)}
              >
                <RotateCcw size={12} /> 恢复默认
              </button>
            )}
          </span>
          <textarea
            rows={3}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="输入统一的复核提示词，支持要求返回 JSON 格式以便自动对比结论"
          />
        </label>

        <div className="stack-sm">
          <MediaDropzone
            compact
            previewUrl={imageUrl || undefined}
            fileName={imageName || undefined}
            hint="点击、拖入图片或按 Ctrl+V 粘贴（JPG / PNG / WebP，≤ 11 MB）"
            onSelect={handleSelectImage}
            onClear={imageUrl ? handleClearImage : undefined}
            onError={(msg) => notice(msg, 'error')}
          />

          {samples.length > 0 && (
            <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
              <span className="muted" style={{ fontSize: 12 }}>
                快速素材：
              </span>
              {samples.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={activeSampleId === s.id ? 'primary btn-sm' : 'ghost btn-sm'}
                  onClick={() => void pickSample(s)}
                >
                  {s.name}
                </button>
              ))}
            </div>
          )}
        </div>
      </section>

      {summaryInfo && (
        <section
          className="surface row-between"
          style={{
            padding: '12px 16px',
            gap: 10,
            flexWrap: 'wrap',
            borderColor:
              summaryInfo.verdictTone === 'danger'
                ? 'var(--danger-dot)'
                : summaryInfo.verdictTone === 'success'
                  ? 'var(--ok-dot)'
                  : 'var(--sep-strong)',
          }}
        >
          <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
            <Badge tone={summaryInfo.verdictTone}>对比摘要</Badge>
            <strong style={{ fontSize: 13 }}>{summaryInfo.verdictLabel}</strong>
          </div>
          {summaryInfo.speedLabel && <Badge tone="neutral">{summaryInfo.speedLabel}</Badge>}
        </section>
      )}

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
          gap: 14,
        }}
      >
        {/* Column 1: Small Model */}
        <section className="surface stack" style={{ gap: 10 }}>
          <div className="row-between">
            <strong>纯小模型结果</strong>
            <div className="row" style={{ gap: 6 }}>
              {runningSmall && smallElapsedSec !== null && (
                <Badge tone="info">推理中 {smallElapsedSec}s…</Badge>
              )}
              {smallRes && <Badge tone="info">{smallRes.elapsedMs} ms</Badge>}
              {smallRes && (
                <CopyButton
                  text={JSON.stringify(smallRes.detections ?? [], null, 2)}
                  label="JSON"
                />
              )}
            </div>
          </div>

          {displayPreview ? (
            <div style={{ position: 'relative' }}>
              <img
                src={displayPreview}
                alt="对比输入"
                onClick={() => setLightboxOpen(true)}
                style={{
                  width: '100%',
                  height: 210,
                  objectFit: 'contain',
                  borderRadius: 8,
                  background: '#0f172a',
                  cursor: 'zoom-in',
                  display: 'block',
                }}
              />
              <button
                type="button"
                className="stream-stage-expand"
                title="放大查看图片"
                aria-label="放大查看图片"
                onClick={() => setLightboxOpen(true)}
              >
                <Maximize2 />
              </button>
            </div>
          ) : (
            <div
              style={{
                height: 210,
                borderRadius: 8,
                background: 'var(--surface-2)',
                border: '1px dashed var(--sep-strong)',
                display: 'grid',
                placeItems: 'center',
              }}
            >
              <small>未选择对比图片</small>
            </div>
          )}

          {runningSmall ? (
            <div className="stack-sm">
              <div className="skeleton-box" style={{ height: 18, width: '65%' }} />
              <div className="skeleton-box" style={{ height: 14, width: '90%' }} />
              <div className="skeleton-box" style={{ height: 14, width: '75%' }} />
            </div>
          ) : smallError ? (
            <div style={{ color: 'var(--danger)', fontSize: 12.5 }}>{smallError}</div>
          ) : smallRes ? (
            <div className="stack" style={{ gap: 6, fontSize: 12.5 }}>
              <div>
                最高置信度：{((smallRes.score ?? 0) * 100).toFixed(1)}% · 目标数：
                {smallRes.detections?.length ?? 0}
              </div>
              {(smallRes.detections ?? []).length > 0 ? (
                (smallRes.detections ?? []).slice(0, 8).map((d, i) => (
                  <div key={i} className="muted">
                    • {localizeLabel(d.label)} ({((d.score ?? 0) * 100).toFixed(0)}%)
                  </div>
                ))
              ) : (
                <small>未检出超过阈值 ({threshold.toFixed(2)}) 的目标</small>
              )}
            </div>
          ) : (
            <div className="muted" style={{ fontSize: 12 }}>
              点击「开始 A/B 对比」查看结果
            </div>
          )}
        </section>

        {/* Column 2 & 3: VLM A / VLM B */}
        {[
          {
            slot: 'A' as const,
            title: 'VLM 复核 · A',
            modelId: vlmA,
            res: resA,
            isRunning: runningA,
            elapsedSec: aElapsedSec,
            showRaw: showRawA,
            toggleRaw: () => setShowRawA((v) => !v),
          },
          {
            slot: 'B' as const,
            title: 'VLM 复核 · B',
            modelId: vlmB,
            res: resB,
            isRunning: runningB,
            elapsedSec: bElapsedSec,
            showRaw: showRawB,
            toggleRaw: () => setShowRawB((v) => !v),
          },
        ].map(({ slot, title, modelId, res, isRunning, elapsedSec, showRaw, toggleRaw }) => {
          const selectedName =
            res?.modelName || data.models.find((m) => m.id === modelId)?.name || title
          return (
            <section key={slot} className="surface stack" style={{ gap: 10 }}>
              <div className="row-between" style={{ gap: 6, flexWrap: 'wrap' }}>
                <strong>{selectedName}</strong>
                <div className="row" style={{ gap: 4 }}>
                  {isRunning && elapsedSec !== null && (
                    <Badge tone="info">
                      {runningSmall ? '等待初筛…' : `推理中 ${elapsedSec}s…`}
                    </Badge>
                  )}
                  {res && <Badge tone={res.error ? 'danger' : 'info'}>{res.latencyMs} ms</Badge>}
                  {res && !res.error && res.rawText && (
                    <>
                      <button
                        type="button"
                        className="ghost btn-sm"
                        title={showRaw ? '切换结构化视图' : '查看模型原始输出'}
                        onClick={toggleRaw}
                      >
                        {showRaw ? <Eye size={13} /> : <Code2 size={13} />}
                        {showRaw ? '结构化' : '原文'}
                      </button>
                      <CopyButton text={showRaw ? res.rawText : res.description} label="复制" />
                    </>
                  )}
                </div>
              </div>

              {!modelId && !res ? (
                <div className="muted" style={{ fontSize: 12 }}>
                  未启用该对比槽位，可在上方选择模型。
                </div>
              ) : isRunning && !res ? (
                <div className="stack-sm">
                  <div className="skeleton-box" style={{ height: 22, width: '48%' }} />
                  <div className="skeleton-box" style={{ height: 15, width: '100%' }} />
                  <div className="skeleton-box" style={{ height: 15, width: '92%' }} />
                  <div className="skeleton-box" style={{ height: 15, width: '74%' }} />
                </div>
              ) : res ? (
                res.error ? (
                  <div className="inline-alert" role="alert">
                    <span>{res.error}</span>
                  </div>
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
                    {showRaw ? (
                      <pre
                        className="code-block"
                        style={{
                          margin: 0,
                          fontSize: 12,
                          whiteSpace: 'pre-wrap',
                          wordBreak: 'break-word',
                        }}
                      >
                        {res.rawText}
                      </pre>
                    ) : (
                      <div style={{ fontSize: 13, lineHeight: 1.65, whiteSpace: 'pre-wrap' }}>
                        {res.description}
                      </div>
                    )}
                  </div>
                )
              ) : (
                <div className="muted" style={{ fontSize: 12 }}>
                  等待运行…
                </div>
              )}
            </section>
          )
        })}
      </div>

      {lightboxOpen && displayPreview && (
        <ImageLightbox
          src={imageUrl || displayPreview}
          altSrc={smallRes?.annotated_image ? displayPreview : undefined}
          title={imageName || '对比画面预览'}
          close={() => setLightboxOpen(false)}
        />
      )}
    </div>
  )
}
