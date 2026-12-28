import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type ClipboardEvent,
  type DragEvent,
} from 'react'
import {
  AlertCircle,
  ArrowDown,
  Camera,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Download,
  Eye,
  Film,
  History,
  ImagePlus,
  Layers,
  LoaderCircle,
  Maximize2,
  MessageSquare,
  Play,
  RotateCcw,
  Scale,
  ScanLine,
  Send,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import {
  fetchSampleAsBase64,
  getSampleManifest,
  isExplicitVisionModel,
  modelSupportsVision,
  request,
  streamChat,
  type ChatTurn,
  type InferResult,
  type SampleImage,
  type SampleVideo,
} from './api'
import {
  ClientIoUTracker,
  DEFAULT_OVERLAY_OPTIONS,
  DetectionOverlay,
  OverlayControls,
  TargetInspectorList,
  enrichDetections,
  filterTrackedDetections,
  resolveSampleVideoUrl,
  type OverlayOptions,
  type TrackedDetection,
} from './DetectionOverlay'
import {
  Badge,
  CopyButton,
  ENGINE_LABEL,
  hasOpenOverlay,
  ImageLightbox,
  isImeComposing,
  MarkdownView,
  PageHeader,
  useConsole,
} from './ui'
import { CompareLab, type ExternalCompareImage } from './CompareLab'

type UiMessage = {
  id: string
  role: 'user' | 'assistant'
  text: string
  image?: string
  ttftMs?: number
  totalMs?: number
  error?: string
}

type ExternalChatImage = {
  dataUrl: string
  prompt?: string
}

type VisionSnapshot = {
  id: string
  ts: string
  imageUrl: string
  imageName: string
  base64: string
  algoId: string
  algoName: string
  threshold: number
  cvResult: InferResult
  vlmText: string
  vlmMs?: number
}

const STARTERS = [
  '设计一套小模型初筛 + VLM 复核 + 知识库研判的降误报方案',
  '10 万路视频流并发推理如何做一致性哈希分片与调度？',
  '产线发现表面划痕缺陷如何分级与复检？',
]

const DEFAULT_SYSTEM_PROMPT = '你是 OmniInfer 工业多模态推理助手，回答简洁直接。'
const DEFAULT_TEMPERATURE = 0.4
const DEFAULT_MAX_TOKENS = 1024
const DEFAULT_VISION_PROMPT =
  '请结合小模型检测结果复核画面目标与潜在风险，给出简洁可执行的处置建议。'
const DEFAULT_VIDEO_VLM_PROMPT =
  '请结合实时视频当前帧检测结果分析画面中的人体与物体状态及潜在风险。'

function formatVideoTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '实时'
  const mins = Math.floor(sec / 60)
  const rem = sec - mins * 60
  return `${String(mins).padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`
}

function VideoInferenceLab({
  active,
  onSendToCompare,
  onSendToChat,
}: {
  active: boolean
  onSendToCompare: (img: ExternalCompareImage) => void
  onSendToChat: (img: ExternalChatImage) => void
}) {
  const { data, notice } = useConsole()
  const [samples, setSamples] = useState<SampleVideo[]>([])
  const [activeSample, setActiveSample] = useState<SampleVideo>()
  const [customVideo, setCustomVideo] = useState<{ url: string; name: string }>()
  const [cameraActive, setCameraActive] = useState(false)
  const [dragging, setDragging] = useState(false)

  const [algoId, setAlgoId] = useState(
    data.algorithms.find((a) => a.id === 'yolo-industrial')?.id ??
      data.algorithms.find((a) => a.engine !== 'mock')?.id ??
      data.algorithms[0]?.id ??
      'detector',
  )
  const [targetFps, setTargetFps] = useState(5)
  const [threshold, setThreshold] = useState(0.28)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [overlayOpts, setOverlayOpts] = useState<OverlayOptions>(DEFAULT_OVERLAY_OPTIONS)

  const [inferring, setInferring] = useState(false)
  const [singleRunning, setSingleRunning] = useState(false)
  const [loopError, setLoopError] = useState('')
  const [frameSize, setFrameSize] = useState({ w: 0, h: 0 })
  const [detections, setDetections] = useState<TrackedDetection[]>([])
  const [highlightedKey, setHighlightedKey] = useState<string | null>(null)
  const [latencyMs, setLatencyMs] = useState<number>()
  const [actualFps, setActualFps] = useState<number>(0)
  const [framesDone, setFramesDone] = useState<number>(0)
  const [engineUsed, setEngineUsed] = useState<string>()

  const enabledVlmCandidates = useMemo(
    () => data.models.filter((m) => !m.disabled && modelSupportsVision(m)),
    [data.models],
  )
  const pickDefaultVlm = useCallback(
    () =>
      enabledVlmCandidates.find((m) => m.id === 'ollama-qwen3-vl')?.id ??
      enabledVlmCandidates.find((m) => isExplicitVisionModel(m) && m.engine !== 'local_vision')?.id ??
      enabledVlmCandidates.find((m) => m.id === 'local-vlm')?.id ??
      enabledVlmCandidates.find((m) => isExplicitVisionModel(m))?.id ??
      enabledVlmCandidates[0]?.id ??
      '',
    [enabledVlmCandidates],
  )
  const [vlmModel, setVlmModel] = useState(pickDefaultVlm)
  useEffect(() => {
    if (!enabledVlmCandidates.length) {
      if (vlmModel) setVlmModel('')
      return
    }
    if (!enabledVlmCandidates.some((m) => m.id === vlmModel)) {
      setVlmModel(pickDefaultVlm())
    }
  }, [enabledVlmCandidates, vlmModel, pickDefaultVlm])

  const [vlmBusy, setVlmBusy] = useState(false)
  const [vlmText, setVlmText] = useState('')
  const [vlmMs, setVlmMs] = useState<number>()
  const [vlmPrompt, setVlmPrompt] = useState(DEFAULT_VIDEO_VLM_PROMPT)
  const [vlmPromptOpen, setVlmPromptOpen] = useState(false)
  const [vlmSnap, setVlmSnap] = useState<{ dataUrl: string; timeLabel: string } | null>(null)
  const [snapLightbox, setSnapLightbox] = useState(false)

  const videoRef = useRef<HTMLVideoElement>(null)
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const trackerRef = useRef(new ClientIoUTracker())
  const abortRef = useRef<AbortController | null>(null)
  const singleAbortRef = useRef<AbortController | null>(null)
  const vlmAbortRef = useRef<AbortController | null>(null)
  const cameraStreamRef = useRef<MediaStream | null>(null)
  const fpsTimestampsRef = useRef<number[]>([])
  const algoIdRef = useRef(algoId)
  const targetFpsRef = useRef(targetFps)
  const thresholdRef = useRef(threshold)

  useEffect(() => {
    algoIdRef.current = algoId
  }, [algoId])
  useEffect(() => {
    targetFpsRef.current = targetFps
  }, [targetFps])
  useEffect(() => {
    thresholdRef.current = threshold
  }, [threshold])

  useEffect(() => {
    let mounted = true
    getSampleManifest().then((m) => {
      if (mounted && m.videos.length > 0) {
        setSamples(m.videos)
        setActiveSample(m.videos[0])
      }
    })
    return () => {
      mounted = false
    }
  }, [])

  const stopCamera = useCallback(() => {
    if (cameraStreamRef.current) {
      cameraStreamRef.current.getTracks().forEach((t) => t.stop())
      cameraStreamRef.current = null
    }
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject = null
    }
    setCameraActive(false)
  }, [])

  const stopInference = useCallback(() => {
    abortRef.current?.abort()
    abortRef.current = null
    singleAbortRef.current?.abort()
    singleAbortRef.current = null
    setInferring(false)
    setSingleRunning(false)
    setActualFps(0)
  }, [])

  // Pause background inference loop when hidden under another tab
  useEffect(() => {
    if (!active) {
      if (abortRef.current) {
        stopInference()
      }
      if (videoRef.current && !videoRef.current.paused && !cameraActive) {
        videoRef.current.pause()
      }
    }
  }, [active, cameraActive, stopInference])

  useEffect(() => {
    return () => {
      abortRef.current?.abort()
      singleAbortRef.current?.abort()
      vlmAbortRef.current?.abort()
      if (cameraStreamRef.current) {
        cameraStreamRef.current.getTracks().forEach((t) => t.stop())
      }
    }
  }, [])

  useEffect(() => {
    const url = customVideo?.url
    return () => {
      if (url) URL.revokeObjectURL(url)
    }
  }, [customVideo?.url])

  useEffect(() => {
    if (!cameraActive) return
    const video = videoRef.current
    const stream = cameraStreamRef.current
    if (video && stream) {
      video.srcObject = stream
      void video.play().catch(() => {})
    }
  }, [cameraActive])

  const captureCurrentFrame = useCallback((): {
    base64: string
    dataUrl: string
    capW: number
    capH: number
    origW: number
    origH: number
    timeLabel: string
  } | null => {
    const video = videoRef.current
    if (!video || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
      return null
    }
    const origW = video.videoWidth
    const origH = video.videoHeight
    const maxSide = 960
    const scale = Math.min(1, maxSide / Math.max(origW, origH))
    const capW = Math.max(1, Math.round(origW * scale))
    const capH = Math.max(1, Math.round(origH * scale))

    let canvas = captureCanvasRef.current
    if (!canvas) {
      canvas = document.createElement('canvas')
      captureCanvasRef.current = canvas
    }
    if (canvas.width !== capW || canvas.height !== capH) {
      canvas.width = capW
      canvas.height = capH
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return null
    ctx.drawImage(video, 0, 0, capW, capH)
    const dataUrl = canvas.toDataURL('image/jpeg', 0.85)
    const timeLabel = cameraActive
      ? new Date().toLocaleTimeString('zh-CN', { hour12: false })
      : formatVideoTime(video.currentTime)
    return {
      dataUrl,
      base64: dataUrl.split(',')[1] ?? '',
      capW,
      capH,
      origW,
      origH,
      timeLabel,
    }
  }, [cameraActive])

  const inferOneFrame = useCallback(
    async (signal: AbortSignal) => {
      const cap = captureCurrentFrame()
      if (!cap) return false

      const t0 = performance.now()
      const res = await request<InferResult>(
        `algorithms/${algoIdRef.current}/test`,
        {
          image: cap.base64,
          annotate: false,
          threshold: thresholdRef.current,
        },
        signal,
      )
      if (signal.aborted) return false

      const srcW = res.frame_width && res.frame_width > 0 ? res.frame_width : cap.capW
      const srcH = res.frame_height && res.frame_height > 0 ? res.frame_height : cap.capH
      const sx = cap.origW / srcW
      const sy = cap.origH / srcH

      const scaled = (res.detections ?? [])
        .filter((d) => Array.isArray(d.box) && d.box.length >= 4)
        .map((d) => ({
          ...d,
          box: [d.box![0] * sx, d.box![1] * sy, d.box![2] * sx, d.box![3] * sy],
        }))

      const tracked = trackerRef.current.update(scaled, cap.origW, cap.origH)
      const nowTs = performance.now()
      const recent = fpsTimestampsRef.current
      recent.push(nowTs)
      while (recent.length > 0 && nowTs - recent[0] > 3000) recent.shift()
      const spanSec = recent.length >= 2 ? (recent[recent.length - 1] - recent[0]) / 1000 : 0

      setFrameSize((prev) =>
        prev.w === cap.origW && prev.h === cap.origH ? prev : { w: cap.origW, h: cap.origH },
      )
      setDetections(tracked)
      setLatencyMs(res.latency_ms ?? Math.round(nowTs - t0))
      setEngineUsed(res.engine)
      setFramesDone((n) => n + 1)
      if (spanSec > 0.15) {
        setActualFps(Number(((recent.length - 1) / spanSec).toFixed(1)))
      }
      return true
    },
    [captureCurrentFrame],
  )

  const startInference = useCallback(async () => {
    if (inferring) return
    const video = videoRef.current
    if (!video) return

    setLoopError('')
    if (video.paused && !cameraActive) {
      try {
        await video.play()
      } catch {
        // user can click play manually if browser blocks autoplay
      }
    }

    const ctrl = new AbortController()
    abortRef.current = ctrl
    fpsTimestampsRef.current = []
    setInferring(true)

    let consecutiveErrors = 0
    try {
      while (!ctrl.signal.aborted) {
        const tickStart = performance.now()
        try {
          const ran = await inferOneFrame(ctrl.signal)
          if (ran) consecutiveErrors = 0
        } catch (err) {
          if (ctrl.signal.aborted) break
          consecutiveErrors += 1
          if (consecutiveErrors >= 3) {
            const msg = err instanceof Error ? err.message : String(err)
            setLoopError(`连续 3 次推理失败，已自动停止：${msg}`)
            notice(msg, 'error')
            break
          }
          await new Promise((r) => setTimeout(r, 400))
        }
        if (ctrl.signal.aborted) break
        const intervalMs = 1000 / Math.max(1, targetFpsRef.current)
        const waitMs = Math.max(20, intervalMs - (performance.now() - tickStart))
        await new Promise((r) => setTimeout(r, waitMs))
      }
    } finally {
      if (abortRef.current === ctrl) {
        abortRef.current = null
        setInferring(false)
        setActualFps(0)
      }
    }
  }, [cameraActive, inferOneFrame, inferring, notice])

  const runSingleFrame = useCallback(async () => {
    if (singleRunning) return
    singleAbortRef.current?.abort()
    const ctrl = new AbortController()
    singleAbortRef.current = ctrl
    setSingleRunning(true)
    setLoopError('')
    try {
      const ok = await inferOneFrame(ctrl.signal)
      if (!ok && !ctrl.signal.aborted) notice('视频帧尚未就绪，请先播放或选择视频', 'info')
    } catch (err) {
      if (!ctrl.signal.aborted) notice(err instanceof Error ? err.message : String(err), 'error')
    } finally {
      if (singleAbortRef.current === ctrl) {
        singleAbortRef.current = null
        setSingleRunning(false)
      }
    }
  }, [inferOneFrame, notice, singleRunning])

  const runVlmOnFrame = useCallback(async () => {
    if (vlmBusy) {
      vlmAbortRef.current?.abort()
      return
    }
    const cap = captureCurrentFrame()
    if (!cap) {
      notice('请先加载并播放视频画面', 'error')
      return
    }
    if (!vlmModel || !enabledVlmCandidates.some((m) => m.id === vlmModel)) {
      notice('暂无可用的视觉多模态模型，请先在模型广场启用 VLM 模型', 'error')
      return
    }
    const ctrl = new AbortController()
    vlmAbortRef.current = ctrl
    setVlmBusy(true)
    setVlmText('')
    setVlmMs(undefined)
    setVlmSnap({ dataUrl: cap.dataUrl, timeLabel: cap.timeLabel })
    const t0 = performance.now()
    try {
      const summary = detections
        .slice(0, 12)
        .map(
          (d) =>
            `${d.displayLabel}${d.track_id !== undefined ? `#${d.track_id}` : ''}(${((d.score ?? 0) * 100).toFixed(0)}%, ${d.widthPx}x${d.heightPx}px)`,
        )
        .join('、')
      const activePrompt = vlmPrompt.trim() || DEFAULT_VIDEO_VLM_PROMPT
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
                text: `${activePrompt}\n当前检出 ${detections.length} 个目标：${summary || '无'}。`,
              },
              {
                type: 'image_url',
                image_url: { url: cap.dataUrl },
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
    } catch (e) {
      if (!ctrl.signal.aborted) notice(e instanceof Error ? e.message : String(e), 'error')
    } finally {
      if (vlmAbortRef.current === ctrl) vlmAbortRef.current = null
      setVlmBusy(false)
    }
  }, [captureCurrentFrame, detections, notice, vlmBusy, vlmModel, vlmPrompt])

  const transferFrame = useCallback(
    (dest: 'compare' | 'chat') => {
      const cap = captureCurrentFrame()
      if (!cap) {
        notice('当前视频帧尚未就绪，请先加载或播放视频', 'error')
        return
      }
      const srcName = cameraActive
        ? `摄像头帧 ${cap.timeLabel}`
        : `${customVideo?.name || activeSample?.name || '视频帧'} (${cap.timeLabel})`
      if (dest === 'compare') {
        onSendToCompare({ url: cap.dataUrl, base64: cap.dataUrl, name: srcName })
      } else {
        onSendToChat({ dataUrl: cap.dataUrl, prompt: `请分析这帧视频画面（${srcName}）中的场景与目标风险。` })
      }
    },
    [activeSample?.name, cameraActive, captureCurrentFrame, customVideo?.name, notice, onSendToChat, onSendToCompare],
  )

  const applyVideoFile = useCallback(
    (file: File) => {
      if (!file.type.startsWith('video/')) {
        notice('请上传 MP4 / WebM / MOV 等视频文件', 'error')
        return
      }
      stopInference()
      stopCamera()
      trackerRef.current.reset()
      setDetections([])
      setFramesDone(0)
      setLoopError('')
      setVlmText('')
      setVlmSnap(null)
      const url = URL.createObjectURL(file)
      setCustomVideo({ url, name: file.name })
    },
    [notice, stopCamera, stopInference],
  )

  const toggleCamera = useCallback(async () => {
    if (cameraActive) {
      stopInference()
      stopCamera()
      trackerRef.current.reset()
      setDetections([])
      return
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      notice('当前浏览器不支持摄像头采集', 'error')
      return
    }
    stopInference()
    trackerRef.current.reset()
    setDetections([])
    setFramesDone(0)
    setLoopError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      })
      cameraStreamRef.current = stream
      setCustomVideo(undefined)
      setCameraActive(true)
      notice('摄像头已就绪，点击「开始推理」实时标注', 'success')
    } catch (err) {
      notice(err instanceof Error ? err.message : '无法打开摄像头', 'error')
    }
  }, [cameraActive, notice, stopCamera, stopInference])

  function onUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (file) applyVideoFile(file)
    e.target.value = ''
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) applyVideoFile(file)
  }

  const videoSrc = cameraActive
    ? undefined
    : customVideo?.url ?? (activeSample ? resolveSampleVideoUrl(activeSample.url) : undefined)

  const visibleDetections = useMemo(
    () => filterTrackedDetections(detections, overlayOpts.filterCategory),
    [detections, overlayOpts.filterCategory],
  )
  const personCount = useMemo(
    () => detections.filter((d) => d.category === 'person' || d.category === 'alert').length,
    [detections],
  )
  const objectCount = useMemo(
    () => detections.filter((d) => d.category === 'object').length,
    [detections],
  )

  return (
    <div className="stack">
      <div className="stack-sm">
        <section className="pg-bar">
          <div className="pg-bar-group" style={{ flex: '1 1 240px', minWidth: 0 }}>
            <Cpu size={15} style={{ color: 'var(--accent)', flexShrink: 0 }} />
            <select
              value={algoId}
              onChange={(e) => {
                setAlgoId(e.target.value)
                trackerRef.current.reset()
              }}
              aria-label="检测算法"
              style={{ flex: '1 1 180px', minWidth: 0, width: '100%', maxWidth: 'min(100%, 320px)' }}
            >
              {data.algorithms.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name} · {ENGINE_LABEL[a.engine] ?? a.engine}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="ghost btn-sm"
              aria-expanded={showAdvanced}
              aria-pressed={showAdvanced}
              onClick={() => setShowAdvanced((v) => !v)}
            >
              <SlidersHorizontal size={13} />
              参数 ({targetFps} FPS · {threshold.toFixed(2)})
            </button>
          </div>

          <div className="pg-bar-group">
            <input ref={fileRef} type="file" accept="video/*" hidden onChange={onUpload} />
            <button type="button" className="btn-sm" onClick={() => fileRef.current?.click()}>
              <Upload /> 上传视频
            </button>
            <button
              type="button"
              className={`btn-sm ${cameraActive ? 'danger' : ''}`}
              onClick={() => void toggleCamera()}
            >
              <Camera /> {cameraActive ? '关闭摄像头' : '摄像头'}
            </button>

            {!inferring && (
              <button
                type="button"
                className="ghost btn-sm"
                disabled={singleRunning}
                onClick={() => void runSingleFrame()}
              >
                {singleRunning ? <LoaderCircle className="animate-spin" /> : <ScanLine />}
                {singleRunning ? '检测中…' : '单帧'}
              </button>
            )}

            {inferring ? (
              <button type="button" className="danger btn-sm" onClick={stopInference}>
                <Square /> 停止推理
              </button>
            ) : (
              <button type="button" className="primary btn-sm" onClick={() => void startInference()}>
                <Play /> 开始推理
              </button>
            )}
          </div>
        </section>

        {showAdvanced && (
          <div className="pg-adv-panel">
            <div className="row" style={{ gap: 18, flexWrap: 'wrap' }}>
              <label className="row" style={{ gap: 8, fontSize: 12.5, flexWrap: 'nowrap' }}>
                <span style={{ color: 'var(--ink-2)', whiteSpace: 'nowrap' }}>采样帧率</span>
                <select
                  value={targetFps}
                  onChange={(e) => setTargetFps(Number(e.target.value))}
                  aria-label="推理帧率"
                  style={{ width: 96 }}
                >
                  <option value={2}>2 FPS</option>
                  <option value={5}>5 FPS</option>
                  <option value={8}>8 FPS</option>
                  <option value={12}>12 FPS</option>
                </select>
              </label>

              <label className="row" style={{ gap: 8, fontSize: 12.5, flexWrap: 'nowrap' }}>
                <span style={{ color: 'var(--ink-2)', whiteSpace: 'nowrap' }}>
                  置信度阈值 {threshold.toFixed(2)}
                </span>
                <input
                  type="range"
                  min={0.15}
                  max={0.85}
                  step={0.05}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  style={{ width: 120 }}
                />
              </label>
            </div>
          </div>
        )}
      </div>

      {loopError && (
        <div className="inline-alert" role="alert">
          <AlertCircle />
          <span className="grow">{loopError}</span>
          <button type="button" className="btn-sm" onClick={() => void startInference()}>
            <RotateCcw /> 重试推理
          </button>
          <button
            type="button"
            className="icon-btn btn-sm"
            aria-label="关闭错误提示"
            onClick={() => setLoopError('')}
          >
            <X />
          </button>
        </div>
      )}

      {samples.length > 0 && (
        <div className="sample-strip">
          {samples.map((s) => {
            const on = !cameraActive && !customVideo && activeSample?.id === s.id
            return (
              <button
                key={s.id}
                type="button"
                className={`sample-tile ${on ? 'active' : ''}`}
                onClick={() => {
                  stopInference()
                  stopCamera()
                  setCustomVideo(undefined)
                  setActiveSample(s)
                  trackerRef.current.reset()
                  setDetections([])
                  setFramesDone(0)
                  setLoopError('')
                  setVlmText('')
                  setVlmSnap(null)
                }}
              >
                {s.preview ? (
                  <img src={s.preview} alt={s.name} />
                ) : (
                  <div className="sample-video-fallback">
                    <Film />
                  </div>
                )}
                <strong>{s.name}</strong>
              </button>
            )
          })}
        </div>
      )}

      <div className="vision-grid">
        <section className="surface stack-sm">
          <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
            <div className="row" style={{ gap: 8 }}>
              <h2>实时推理画面</h2>
              {cameraActive && <Badge tone="info">摄像头实时源</Badge>}
              {customVideo && (
                <Badge tone="neutral">
                  {customVideo.name}
                  <button
                    type="button"
                    className="icon-btn"
                    style={{ minWidth: 16, minHeight: 16, padding: 0 }}
                    aria-label="恢复样本视频"
                    onClick={() => {
                      stopInference()
                      setCustomVideo(undefined)
                      trackerRef.current.reset()
                      setDetections([])
                    }}
                  >
                    <X style={{ width: 11, height: 11 }} />
                  </button>
                </Badge>
              )}
            </div>
            <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
              {engineUsed && (
                <Badge tone="info">{ENGINE_LABEL[engineUsed] ?? engineUsed}</Badge>
              )}
              {latencyMs !== undefined && <Badge tone="success">{latencyMs} ms</Badge>}
              {inferring && actualFps > 0 && <Badge tone="indigo">{actualFps} FPS</Badge>}
              <button
                type="button"
                className="ghost btn-sm"
                title="截取当前画面发往 A/B 对比实验室"
                onClick={() => transferFrame('compare')}
              >
                <Scale /> 发往 A/B 对比
              </button>
              <button
                type="button"
                className="ghost btn-sm"
                title="截取当前画面带入流式对话"
                onClick={() => transferFrame('chat')}
              >
                <MessageSquare /> 带图对话
              </button>
            </div>
          </div>

          <div
            className={`video-infer-stage ${dragging ? 'dragging' : ''}`}
            onDragOver={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
          >
            <video
              ref={videoRef}
              key={cameraActive ? 'camera' : videoSrc}
              src={videoSrc}
              poster={!cameraActive && !customVideo ? activeSample?.preview : undefined}
              preload="auto"
              controls={!cameraActive}
              muted
              loop={!cameraActive}
              playsInline
              crossOrigin="anonymous"
              onLoadedMetadata={(e) => {
                const v = e.currentTarget
                if (v.videoWidth > 0 && v.videoHeight > 0) {
                  setFrameSize({ w: v.videoWidth, h: v.videoHeight })
                }
              }}
              onError={() => {
                if (!cameraActive && videoSrc) {
                  notice(
                    '视频加载或解码失败，请确认编码为浏览器支持的 H.264 (MP4) / WebM 格式',
                    'error',
                  )
                }
              }}
              onSeeked={() => {
                if (!inferring && videoRef.current?.paused) {
                  void runSingleFrame()
                }
              }}
            />

            <DetectionOverlay
              detections={detections}
              frameWidth={frameSize.w}
              frameHeight={frameSize.h}
              options={overlayOpts}
              highlightedKey={highlightedKey}
            />

            <div className="stream-hud-top">
              <span className="stream-hud-pill">
                <i className={`dot ${inferring ? 'pulse' : 'muted'}`} />
                {inferring ? '实时推理中' : singleRunning ? '单帧检测中…' : '待推理'}
              </span>
              <span className="stream-hud-pill mono">
                人体 {personCount} · 物体 {objectCount}
                {latencyMs !== undefined ? ` · ${latencyMs}ms` : ''}
                {framesDone > 0 ? ` · #${framesDone}f` : ''}
              </span>
            </div>
          </div>

          <OverlayControls options={overlayOpts} onChange={setOverlayOpts} />
        </section>

        <div className="stack">
          <section className="surface stack-sm">
            <div className="row-between">
              <h2>实时目标数据</h2>
              <Badge tone={visibleDetections.length ? 'success' : 'neutral'}>
                <CheckCircle2 /> {visibleDetections.length} 个目标
              </Badge>
            </div>

            <div className="video-stat-grid">
              <div className="video-stat-cell">
                <small>人体</small>
                <strong style={{ color: '#10b981' }}>{personCount}</strong>
              </div>
              <div className="video-stat-cell">
                <small>物体</small>
                <strong style={{ color: '#3b82f6' }}>{objectCount}</strong>
              </div>
              <div className="video-stat-cell">
                <small>推理耗时</small>
                <strong className="mono">{latencyMs !== undefined ? `${latencyMs}ms` : '—'}</strong>
              </div>
              <div className="video-stat-cell">
                <small>实测帧率</small>
                <strong className="mono">{actualFps > 0 ? `${actualFps} fps` : '—'}</strong>
              </div>
            </div>

            <TargetInspectorList
              detections={visibleDetections}
              highlightedKey={highlightedKey}
              onHighlight={setHighlightedKey}
              emptyText={
                inferring
                  ? '当前帧未检出目标'
                  : '等待推理结果'
              }
            />
          </section>

          <section className="surface stack-sm">
            <div className="row-between" style={{ flexWrap: 'wrap', gap: 6 }}>
              <h2>当前帧语义复核</h2>
              <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                {vlmMs !== undefined && <Badge tone="info">{vlmMs} ms</Badge>}
                {vlmText && <CopyButton text={vlmText} label="复制" />}
                <select
                  value={vlmModel}
                  onChange={(e) => setVlmModel(e.target.value)}
                  aria-label="复核模型"
                  style={{ maxWidth: 165 }}
                >
                  {enabledVlmCandidates.length === 0 ? (
                    <option value="">无可用视觉模型</option>
                  ) : (
                    enabledVlmCandidates.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name}
                      </option>
                    ))
                  )}
                </select>
                <button
                  type="button"
                  className={vlmBusy ? 'danger btn-sm' : 'btn-sm'}
                  disabled={!vlmBusy && !vlmModel}
                  onClick={() => void runVlmOnFrame()}
                >
                  {vlmBusy ? <Square /> : <Eye />}
                  {vlmBusy ? '停止' : '复核当前帧'}
                </button>
              </div>
            </div>

            <div>
              <button
                type="button"
                className="ghost btn-sm"
                style={{ padding: '2px 6px', minHeight: 24, fontSize: 12 }}
                onClick={() => setVlmPromptOpen((v) => !v)}
              >
                {vlmPromptOpen ? <ChevronDown /> : <ChevronRight />}
                编辑复核 Prompt
              </button>
              {vlmPromptOpen && (
                <div className="stack-sm" style={{ marginTop: 6 }}>
                  <textarea
                    rows={2}
                    value={vlmPrompt}
                    onChange={(e) => setVlmPrompt(e.target.value)}
                    placeholder="输入自定义复核提示词…"
                  />
                  {vlmPrompt !== DEFAULT_VIDEO_VLM_PROMPT && (
                    <div className="row" style={{ justifyContent: 'flex-end' }}>
                      <button
                        type="button"
                        className="ghost btn-sm"
                        onClick={() => setVlmPrompt(DEFAULT_VIDEO_VLM_PROMPT)}
                      >
                        <RotateCcw /> 恢复默认
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>

            {vlmSnap && (
              <div
                className="row"
                style={{
                  gap: 10,
                  padding: '8px 10px',
                  borderRadius: 10,
                  background: 'var(--surface-2)',
                  border: '1px solid var(--sep)',
                }}
              >
                <img
                  src={vlmSnap.dataUrl}
                  alt="复核截帧"
                  onClick={() => setSnapLightbox(true)}
                  style={{
                    width: 84,
                    height: 52,
                    objectFit: 'cover',
                    borderRadius: 6,
                    cursor: 'zoom-in',
                    border: '1px solid var(--sep)',
                  }}
                />
                <div className="stack-sm" style={{ gap: 2 }}>
                  <strong style={{ fontSize: 12.5 }}>已截取复核帧</strong>
                  <small className="mono">时间点：{vlmSnap.timeLabel}（点击缩略图查看大图）</small>
                </div>
              </div>
            )}

            {vlmBusy && !vlmText ? (
              <div className="row" style={{ gap: 8, color: 'var(--muted)', padding: '6px 0' }}>
                <LoaderCircle className="animate-spin" />
                <span>视觉大模型正在分析当前帧…</span>
              </div>
            ) : vlmText ? (
              <MarkdownView text={vlmText} />
            ) : (
              <small>点击「复核当前帧」将截取当前视频画面并结合小模型目标进行语义分析。</small>
            )}
          </section>
        </div>
      </div>

      {snapLightbox && vlmSnap && (
        <ImageLightbox
          src={vlmSnap.dataUrl}
          title={`视频复核截帧 · ${vlmSnap.timeLabel}`}
          close={() => setSnapLightbox(false)}
        />
      )}
    </div>
  )
}

function VisionCascadeLab({
  active,
  onSendToCompare,
  onSendToChat,
}: {
  active: boolean
  onSendToCompare: (img: ExternalCompareImage) => void
  onSendToChat: (img: ExternalChatImage) => void
}) {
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
  const [threshold, setThreshold] = useState(0.28)
  const [enableVlm, setEnableVlm] = useState(true)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [customVlmPrompt, setCustomVlmPrompt] = useState('')
  const [promptDirty, setPromptDirty] = useState(false)

  const enabledVlmCandidates = useMemo(
    () => data.models.filter((m) => !m.disabled && modelSupportsVision(m)),
    [data.models],
  )
  const pickDefaultVisionVlm = useCallback(
    () =>
      enabledVlmCandidates.find((m) => m.id === 'ollama-qwen3-vl')?.id ??
      enabledVlmCandidates.find((m) => isExplicitVisionModel(m) && m.engine !== 'local_vision')?.id ??
      enabledVlmCandidates.find((m) => m.id === 'local-vlm')?.id ??
      enabledVlmCandidates.find((m) => isExplicitVisionModel(m))?.id ??
      enabledVlmCandidates[0]?.id ??
      '',
    [enabledVlmCandidates],
  )
  const [vlmModel, setVlmModel] = useState(pickDefaultVisionVlm)
  useEffect(() => {
    if (!enabledVlmCandidates.length) {
      if (vlmModel) setVlmModel('')
      return
    }
    if (!enabledVlmCandidates.some((m) => m.id === vlmModel)) {
      setVlmModel(pickDefaultVisionVlm())
    }
  }, [enabledVlmCandidates, vlmModel, pickDefaultVisionVlm])

  const [runStage, setRunStage] = useState<'idle' | 'cv' | 'vlm'>('idle')
  const running = runStage !== 'idle'
  const [dragging, setDragging] = useState(false)
  const [cvResult, setCvResult] = useState<InferResult>()
  const [imgSize, setImgSize] = useState({ w: 0, h: 0 })
  const [overlayOpts, setOverlayOpts] = useState<OverlayOptions>(DEFAULT_OVERLAY_OPTIONS)
  const [highlightedKey, setHighlightedKey] = useState<string | null>(null)
  const [vlmText, setVlmText] = useState('')
  const [vlmMs, setVlmMs] = useState<number>()
  const [lightboxOpen, setLightboxOpen] = useState(false)
  const [snapshots, setSnapshots] = useState<VisionSnapshot[]>([])
  const [activeSnapId, setActiveSnapId] = useState<string | null>(null)

  const fileRef = useRef<HTMLInputElement>(null)
  const previewImgRef = useRef<HTMLImageElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => () => abortRef.current?.abort(), [])

  useEffect(() => {
    getSampleManifest().then((m) => {
      setSamples(m.images)
      if (m.images[0]) setActiveSample(m.images[0])
    })
  }, [])

  const defaultPromptForCurrent = activeSample?.prompt || DEFAULT_VISION_PROMPT
  const effectiveVlmPrompt = promptDirty ? customVlmPrompt : defaultPromptForCurrent

  const applyFile = useCallback(
    (file: File) => {
      if (!file.type.startsWith('image/')) {
        notice('仅支持 JPG/PNG/WebP 图片格式', 'error')
        return
      }
      if (file.size > 11 * 1024 * 1024) {
        notice('图片需小于 11 MB', 'error')
        return
      }
      abortRef.current?.abort()
      const reader = new FileReader()
      reader.onload = () => {
        const dataUrl = String(reader.result)
        setCustomImage({ dataUrl, base64: dataUrl.split(',')[1] ?? '', name: file.name })
        setCvResult(undefined)
        setVlmText('')
        setVlmMs(undefined)
        setActiveSnapId(null)
      }
      reader.readAsDataURL(file)
    },
    [notice],
  )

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
    setRunStage('cv')
    setCvResult(undefined)
    setVlmText('')
    setVlmMs(undefined)
    setActiveSnapId(null)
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
          annotate: false,
          threshold,
        },
        ctrl.signal,
      )
      if (ctrl.signal.aborted) return
      setCvResult(cv)

      let finalVlmText = ''
      let finalVlmMs: number | undefined
      if (enableVlm && (!vlmModel || !enabledVlmCandidates.some((m) => m.id === vlmModel))) {
        notice('当前无可用的视觉多模态模型，请先启用 VLM 模型或关闭 VLM 复核', 'error')
      } else if (enableVlm && vlmModel) {
        setRunStage('vlm')
        const t0 = performance.now()
        const prompt = effectiveVlmPrompt.trim() || DEFAULT_VISION_PROMPT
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
        if (!ctrl.signal.aborted) {
          finalVlmText = out
          finalVlmMs = Math.round(performance.now() - t0)
          setVlmMs(finalVlmMs)
        }
      }

      if (!ctrl.signal.aborted) {
        const algoName = data.algorithms.find((a) => a.id === algoId)?.name ?? algoId
        const snap: VisionSnapshot = {
          id: 'snap_' + Date.now().toString(36),
          ts: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
          imageUrl: media.dataUrl,
          imageName: customImage?.name ?? activeSample?.name ?? '测试图片',
          base64: media.base64,
          algoId,
          algoName,
          threshold,
          cvResult: cv,
          vlmText: finalVlmText,
          vlmMs: finalVlmMs,
        }
        setSnapshots((prev) => [snap, ...prev].slice(0, 8))
        setActiveSnapId(snap.id)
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
      setRunStage('idle')
    }
  }, [
    activeSample,
    algoId,
    customImage,
    data.algorithms,
    effectiveVlmPrompt,
    enableVlm,
    notice,
    refresh,
    running,
    threshold,
    vlmModel,
  ])

  useEffect(() => {
    if (!active) return
    const onPaste = (e: globalThis.ClipboardEvent) => {
      if (hasOpenOverlay()) return
      const item = Array.from(e.clipboardData?.items ?? []).find((x) => x.type.startsWith('image/'))
      const file = item?.getAsFile()
      if (file) {
        applyFile(file)
        notice('已粘贴图片', 'info')
      }
    }
    const onKey = (e: KeyboardEvent) => {
      if (hasOpenOverlay()) return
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
  }, [active, applyFile, notice, runCascade])

  const previewSrc = customImage?.dataUrl ?? activeSample?.url
  const fw = cvResult?.frame_width || imgSize.w
  const fh = cvResult?.frame_height || imgSize.h

  const enriched = useMemo(
    () => (cvResult && fw > 0 && fh > 0 ? enrichDetections(cvResult.detections, fw, fh) : []),
    [cvResult, fw, fh],
  )
  const visible = useMemo(
    () => filterTrackedDetections(enriched, overlayOpts.filterCategory),
    [enriched, overlayOpts.filterCategory],
  )

  const transferCurrentImage = useCallback(
    async (dest: 'compare' | 'chat') => {
      try {
        const media =
          customImage ?? (activeSample ? await fetchSampleAsBase64(activeSample.url) : null)
        if (!media) {
          notice('请先选择样本或上传图片', 'error')
          return
        }
        const name = customImage?.name ?? activeSample?.name ?? '视觉图片'
        if (dest === 'compare') {
          onSendToCompare({ url: media.dataUrl, base64: media.dataUrl, name })
        } else {
          onSendToChat({ dataUrl: media.dataUrl, prompt: `请分析这张图片（${name}）中的目标与异常情况。` })
        }
      } catch {
        notice('读取图片失败', 'error')
      }
    },
    [activeSample, customImage, notice, onSendToChat, onSendToCompare],
  )

  const downloadAnnotated = useCallback(() => {
    const img = previewImgRef.current
    if (!img || !img.naturalWidth || !img.naturalHeight) {
      notice('图片尚未加载完成', 'error')
      return
    }
    const w = img.naturalWidth
    const h = img.naturalHeight
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    try {
      ctx.drawImage(img, 0, 0, w, h)
      const sx = fw > 0 ? w / fw : 1
      const sy = fh > 0 ? h / fh : 1
      for (const det of visible) {
        if (!det.box || det.box.length < 4) continue
        const [x1, y1, x2, y2] = det.box
        const rx = x1 * sx
        const ry = y1 * sy
        const rw = (x2 - x1) * sx
        const rh = (y2 - y1) * sy
        const color =
          det.category === 'alert'
            ? '#ef4444'
            : det.category === 'person'
              ? '#10b981'
              : '#3b82f6'
        ctx.strokeStyle = color
        ctx.lineWidth = Math.max(2, Math.round(Math.min(w, h) / 280))
        ctx.strokeRect(rx, ry, rw, rh)
        const label = `${det.displayLabel} ${((det.score ?? 0) * 100).toFixed(0)}%`
        const fontSize = Math.max(13, Math.round(Math.min(w, h) / 42))
        ctx.font = `600 ${fontSize}px sans-serif`
        const tw = ctx.measureText(label).width + 10
        const th = fontSize + 8
        const ly = ry - th >= 0 ? ry - th : ry
        ctx.fillStyle = color
        ctx.fillRect(rx, ly, tw, th)
        ctx.fillStyle = '#ffffff'
        ctx.fillText(label, rx + 5, ly + fontSize)
      }
      const link = document.createElement('a')
      link.href = canvas.toDataURL('image/png')
      link.download = `omniinfer-annotated-${Date.now()}.png`
      link.click()
      notice('已导出标注图', 'success')
    } catch {
      notice('导出标注图失败（可能受跨域图片限制）', 'error')
    }
  }, [fh, fw, notice, visible])

  const restoreSnapshot = useCallback((snap: VisionSnapshot) => {
    abortRef.current?.abort()
    setCustomImage({ dataUrl: snap.imageUrl, base64: snap.base64, name: snap.imageName })
    setAlgoId(snap.algoId)
    setThreshold(snap.threshold)
    setCvResult(snap.cvResult)
    setVlmText(snap.vlmText)
    setVlmMs(snap.vlmMs)
    setActiveSnapId(snap.id)
  }, [])

  return (
    <div className="stack">
      <div className="stack-sm">
        <section className="pg-bar">
          <div className="pg-bar-group" style={{ flex: '1 1 240px', minWidth: 0 }}>
            <Cpu size={15} style={{ color: 'var(--accent)', flexShrink: 0 }} />
            <select
              value={algoId}
              onChange={(e) => setAlgoId(e.target.value)}
              aria-label="检测算法"
              style={{ flex: '1 1 180px', minWidth: 0, width: '100%', maxWidth: 'min(100%, 320px)' }}
            >
              {data.algorithms.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name} · {ENGINE_LABEL[a.engine] ?? a.engine}
                </option>
              ))}
            </select>

            <button
              type="button"
              className="ghost btn-sm"
              aria-expanded={showAdvanced}
              aria-pressed={showAdvanced}
              onClick={() => setShowAdvanced((v) => !v)}
            >
              <SlidersHorizontal size={13} />
              高级参数（阈值 {threshold.toFixed(2)} · {enableVlm ? 'VLM 开' : 'VLM 关'}）
            </button>
          </div>

          <div className="pg-bar-group">
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={onUpload} />
            <button type="button" className="btn-sm" onClick={() => fileRef.current?.click()}>
              <ImagePlus /> 上传图片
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
              <button type="button" className="primary btn-sm" onClick={() => void runCascade()}>
                <Play /> 运行推理
              </button>
            )}
          </div>
        </section>

        {showAdvanced && (
          <div className="pg-adv-panel">
            <div className="row" style={{ gap: 16, flexWrap: 'wrap' }}>
              <label className="row" style={{ gap: 8, fontSize: 12.5, flexWrap: 'nowrap' }}>
                <span style={{ color: 'var(--ink-2)', whiteSpace: 'nowrap' }}>
                  置信度阈值 {threshold.toFixed(2)}
                </span>
                <input
                  type="range"
                  min={0.05}
                  max={0.95}
                  step={0.05}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  style={{ width: 110 }}
                />
              </label>

              <label
                className="row"
                style={{ gap: 6, fontSize: 12.5, cursor: 'pointer', flexWrap: 'nowrap' }}
              >
                <input
                  type="checkbox"
                  checked={enableVlm}
                  onChange={(e) => setEnableVlm(e.target.checked)}
                />
                <span>启用 VLM 复核</span>
              </label>

              {enableVlm && (
                <select
                  value={vlmModel}
                  onChange={(e) => setVlmModel(e.target.value)}
                  aria-label="复核模型"
                  style={{ minWidth: 0, maxWidth: 'min(100%, 240px)' }}
                >
                  {enabledVlmCandidates.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} · {ENGINE_LABEL[m.engine] ?? m.engine}
                    </option>
                  ))}
                </select>
              )}
            </div>

            {enableVlm && (
              <div className="stack-sm">
                <div className="row-between">
                  <small>VLM 复核提示词（自动附带小模型检出目标）</small>
                  {promptDirty && (
                    <button
                      type="button"
                      className="ghost btn-sm"
                      onClick={() => {
                        setPromptDirty(false)
                        setCustomVlmPrompt('')
                      }}
                    >
                      <RotateCcw /> 恢复默认
                    </button>
                  )}
                </div>
                <textarea
                  rows={2}
                  value={effectiveVlmPrompt}
                  onChange={(e) => {
                    setPromptDirty(true)
                    setCustomVlmPrompt(e.target.value)
                  }}
                  placeholder="输入 VLM 复核指令…"
                />
              </div>
            )}
          </div>
        )}

        {running && (
          <div className="row" style={{ gap: 8, color: 'var(--accent)', fontSize: 12.5 }}>
            <LoaderCircle className="animate-spin" />
            <span>
              {runStage === 'cv'
                ? '阶段 1/2：小模型检测中…'
                : '阶段 2/2：小模型已完成，VLM 复核中…'}
            </span>
          </div>
        )}
      </div>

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
                  abortRef.current?.abort()
                  setCustomImage(undefined)
                  setActiveSample(s)
                  setCvResult(undefined)
                  setVlmText('')
                  setVlmMs(undefined)
                  setActiveSnapId(null)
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
          <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
            <h2>标注画面</h2>
            <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
              {customImage && (
                <Badge tone="neutral">
                  {customImage.name}
                  <button
                    type="button"
                    className="icon-btn"
                    style={{ minWidth: 16, minHeight: 16, padding: 0 }}
                    aria-label="恢复样本"
                    onClick={() => {
                      abortRef.current?.abort()
                      setCustomImage(undefined)
                      setCvResult(undefined)
                      setVlmText('')
                      setVlmMs(undefined)
                      setActiveSnapId(null)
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
              {previewSrc && (
                <>
                  {cvResult && (
                    <button
                      type="button"
                      className="ghost btn-sm"
                      title="导出当前带检测框的 PNG 图片"
                      onClick={downloadAnnotated}
                    >
                      <Download /> 下载标注图
                    </button>
                  )}
                  <button
                    type="button"
                    className="ghost btn-sm"
                    onClick={() => void transferCurrentImage('compare')}
                  >
                    <Scale /> 发往 A/B 对比
                  </button>
                  <button
                    type="button"
                    className="ghost btn-sm"
                    onClick={() => void transferCurrentImage('chat')}
                  >
                    <MessageSquare /> 带图对话
                  </button>
                </>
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
              <>
                <img
                  ref={previewImgRef}
                  src={previewSrc}
                  crossOrigin="anonymous"
                  alt="视觉推理画面"
                  onLoad={(e) => {
                    const w = e.currentTarget.naturalWidth
                    const h = e.currentTarget.naturalHeight
                    if (w > 0 && h > 0) setImgSize({ w, h })
                  }}
                />
                {cvResult && (
                  <DetectionOverlay
                    detections={enriched}
                    frameWidth={fw}
                    frameHeight={fh}
                    options={overlayOpts}
                    highlightedKey={highlightedKey}
                  />
                )}
                <button
                  type="button"
                  className="stream-stage-expand"
                  title="放大查看原图"
                  aria-label="放大查看原图"
                  onClick={() => setLightboxOpen(true)}
                >
                  <Maximize2 />
                </button>
              </>
            ) : (
              <small style={{ color: '#94a3b8' }}>选择样本、拖入或粘贴图片</small>
            )}
          </div>

          {cvResult && <OverlayControls options={overlayOpts} onChange={setOverlayOpts} />}
        </section>

        <div className="stack">
          <section className="surface stack-sm">
            <div className="row-between">
              <h2>视觉检测</h2>
              <div className="row" style={{ gap: 6 }}>
                {runStage === 'cv' && (
                  <Badge tone="info">
                    <LoaderCircle className="animate-spin" /> 小模型检测中…
                  </Badge>
                )}
                {cvResult && (
                  <>
                    <Badge tone={visible.length ? 'success' : 'neutral'}>
                      <CheckCircle2 /> {visible.length} 个目标
                    </Badge>
                    <CopyButton
                      text={JSON.stringify(cvResult, null, 2)}
                      label="复制 JSON"
                    />
                  </>
                )}
              </div>
            </div>
            {runStage === 'cv' ? (
              <div className="stack-sm">
                <div className="skeleton-box" style={{ height: 42 }} />
                <div className="skeleton-box" style={{ height: 42 }} />
              </div>
            ) : cvResult ? (
              <TargetInspectorList
                detections={visible}
                highlightedKey={highlightedKey}
                onHighlight={setHighlightedKey}
              />
            ) : (
              <small>点击「运行」或按 Ctrl+Enter 启动检测</small>
            )}
          </section>

          {enableVlm && (
            <section className="surface stack-sm">
              <div className="row-between">
                <h2>语义复核</h2>
                <div className="row" style={{ gap: 6 }}>
                  {runStage === 'vlm' && (
                    <Badge tone="info">
                      <LoaderCircle className="animate-spin" /> VLM 复核中…
                    </Badge>
                  )}
                  {vlmMs !== undefined && <Badge tone="info">{vlmMs} ms</Badge>}
                  {vlmText && <CopyButton text={vlmText} label="复制" />}
                </div>
              </div>
              {runStage === 'vlm' && !vlmText ? (
                <div className="stack-sm">
                  <div className="skeleton-box" style={{ height: 16, width: '90%' }} />
                  <div className="skeleton-box" style={{ height: 16, width: '72%' }} />
                </div>
              ) : vlmText ? (
                <MarkdownView text={vlmText} />
              ) : (
                <small>待运行</small>
              )}
            </section>
          )}
        </div>
      </div>

      {snapshots.length > 0 && (
        <section className="surface stack-sm">
          <div className="row-between">
            <div className="row" style={{ gap: 6 }}>
              <History size={15} style={{ color: 'var(--accent)' }} />
              <h2>最近试跑快照 ({snapshots.length}/8)</h2>
            </div>
            <button
              type="button"
              className="ghost btn-sm"
              onClick={() => {
                setSnapshots([])
                setActiveSnapId(null)
              }}
            >
              清空记录
            </button>
          </div>
          <div className="sample-strip">
            {snapshots.map((snap) => (
              <button
                key={snap.id}
                type="button"
                className={`sample-tile ${activeSnapId === snap.id ? 'active' : ''}`}
                style={{ flex: '0 0 185px' }}
                onClick={() => restoreSnapshot(snap)}
              >
                <img src={snap.imageUrl} alt={snap.imageName} />
                <div className="row-between" style={{ width: '100%' }}>
                  <strong
                    style={{
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                      maxWidth: 112,
                    }}
                  >
                    {snap.imageName}
                  </strong>
                  <span className="mono" style={{ fontSize: 10.5, color: 'var(--muted)' }}>
                    {snap.ts}
                  </span>
                </div>
                <small style={{ fontSize: 11 }}>
                  {snap.cvResult.detections.length} 目标 · 阈值 {snap.threshold.toFixed(2)}
                </small>
              </button>
            ))}
          </div>
        </section>
      )}

      {lightboxOpen && previewSrc && (
        <ImageLightbox
          src={previewSrc}
          title={customImage?.name ?? activeSample?.name ?? '图片预览'}
          close={() => setLightboxOpen(false)}
        />
      )}
    </div>
  )
}

function ChatLab({
  requestedModel,
  externalImage,
  onExternalImageConsumed,
}: {
  requestedModel?: string
  externalImage?: ExternalChatImage | null
  onExternalImageConsumed?: () => void
}) {
  const { data, refresh, notice, confirm } = useConsole()
  const chatModels = useMemo(
    () => data.models.filter((m) => !m.disabled && (!m.type || ['llm', 'vlm'].includes(m.type))),
    [data.models],
  )
  const initialModel =
    chatModels.find((m) => m.id === requestedModel)?.id ??
    chatModels.find((m) => m.id === 'ollama-qwen3-vl')?.id ??
    chatModels.find((m) => m.id === 'ollama-qwen25-14b')?.id ??
    chatModels.find((m) => m.id === 'local-vlm')?.id ??
    chatModels.find((m) => m.engine !== 'mock')?.id ??
    chatModels[0]?.id ??
    'demo'

  const [model, setModel] = useState(initialModel)
  const appliedRouteModelRef = useRef<string | undefined>(undefined)
  useEffect(() => {
    if (!requestedModel) {
      appliedRouteModelRef.current = undefined
      return
    }
    if (appliedRouteModelRef.current === requestedModel) return
    if (chatModels.some((m) => m.id === requestedModel)) {
      appliedRouteModelRef.current = requestedModel
      setModel(requestedModel)
    }
  }, [requestedModel, chatModels])

  useEffect(() => {
    if (chatModels.length && !chatModels.some((m) => m.id === model)) {
      setModel(chatModels[0].id)
    }
  }, [chatModels, model])

  const currentModelObj = useMemo(
    () => chatModels.find((m) => m.id === model),
    [chatModels, model],
  )
  const supportsVision = modelSupportsVision(currentModelObj)

  const [protocol, setProtocol] = useState<'openai' | 'anthropic'>('openai')
  const [showParams, setShowParams] = useState(false)
  const [systemPrompt, setSystemPrompt] = useState(DEFAULT_SYSTEM_PROMPT)
  const [temperature, setTemperature] = useState(DEFAULT_TEMPERATURE)
  const [maxTokens, setMaxTokens] = useState(DEFAULT_MAX_TOKENS)
  const [messages, setMessages] = useState<UiMessage[]>([])
  const [draft, setDraft] = useState('')
  const [attachedImage, setAttachedImage] = useState<string>()
  const [streaming, setStreaming] = useState(false)
  const [composerDragging, setComposerDragging] = useState(false)
  const [showScrollBottom, setShowScrollBottom] = useState(false)

  const abortRef = useRef<AbortController | null>(null)
  const feedRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const fileRef = useRef<HTMLInputElement>(null)
  const isNearBottomRef = useRef(true)

  // Receive image transferred from Vision / Video labs
  useEffect(() => {
    if (!externalImage) return
    if (!supportsVision) {
      const vlm =
        chatModels.find((m) => isExplicitVisionModel(m)) ??
        chatModels.find((m) => modelSupportsVision(m))
      if (vlm) {
        setModel(vlm.id)
        notice(`已自动切换至多模态模型「${vlm.name}」以支持图片对话`, 'info')
      } else {
        notice('当前未配置多模态模型，请先在模型广场启用支持视觉的模型后再发送图片', 'error')
        onExternalImageConsumed?.()
        return
      }
    }
    setAttachedImage(externalImage.dataUrl)
    if (externalImage.prompt && !draft.trim()) {
      setDraft(externalImage.prompt)
    }
    onExternalImageConsumed?.()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalImage])

  // Smart scroll follow: only stick to bottom when user is within 80px of bottom
  useEffect(() => {
    const el = feedRef.current
    if (!el) return
    if (isNearBottomRef.current) {
      el.scrollTop = el.scrollHeight
      setShowScrollBottom(false)
    } else if (messages.length > 0) {
      setShowScrollBottom(true)
    }
  }, [messages])

  // Auto-grow composer textarea (1-6 lines)
  useEffect(() => {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    const next = Math.min(Math.max(36, el.scrollHeight), 152)
    el.style.height = `${next}px`
  }, [draft])

  useEffect(() => () => abortRef.current?.abort(), [])

  const handleFeedScroll = useCallback(() => {
    const el = feedRef.current
    if (!el) return
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight
    const near = distance < 80
    isNearBottomRef.current = near
    setShowScrollBottom(!near && messages.length > 0)
  }, [messages.length])

  const scrollToBottom = useCallback(() => {
    const el = feedRef.current
    if (!el) return
    isNearBottomRef.current = true
    setShowScrollBottom(false)
    el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' })
  }, [])

  function loadImageFile(file: File) {
    if (!supportsVision) {
      notice('当前模型为纯文本模型，不支持图片输入', 'error')
      return
    }
    if (!file.type.startsWith('image/')) {
      notice('仅支持 JPG/PNG/WebP 图片格式', 'error')
      return
    }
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
      if (supportsVision) notice('已粘贴图片', 'info')
    }
  }

  function handleComposerDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setComposerDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) loadImageFile(file)
  }

  async function handleClearMessages() {
    if (!messages.length || streaming) return
    const ok = await confirm({
      title: '清空对话记录',
      message: `确定要清空当前全部 ${messages.length} 条对话消息吗？此操作无法撤销。`,
      confirmText: '确认清空',
      cancelText: '取消',
      tone: 'danger',
    })
    if (ok) {
      setMessages([])
      setShowScrollBottom(false)
      isNearBottomRef.current = true
    }
  }

  async function runCompletion(history: UiMessage[]) {
    if (streaming) return
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setStreaming(true)
    isNearBottomRef.current = true

    const assistantId = 'a_' + Date.now().toString(36)
    setMessages([...history, { id: assistantId, role: 'assistant', text: '' }])

    const turns: ChatTurn[] = []
    if (systemPrompt.trim()) {
      turns.push({ role: 'system', content: systemPrompt.trim() })
    }
    for (const msg of history) {
      if (msg.image && supportsVision) {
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
              ? {
                  ...m,
                  text: acc || '（已停止）',
                  totalMs: Math.round(performance.now() - started),
                }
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
    if (!supportsVision && attachedImage) {
      notice('当前模型不支持图片输入，请先移除图片或切换至多模态模型', 'error')
      return
    }
    const effectiveImg = supportsVision ? attachedImage : undefined
    if ((!content && !effectiveImg) || streaming) return
    const next: UiMessage[] = [
      ...messages,
      {
        id: 'u_' + Date.now().toString(36),
        role: 'user',
        text: content || '请描述并分析这张图片。',
        image: effectiveImg,
      },
    ]
    setDraft('')
    setAttachedImage(undefined)
    void runCompletion(next)
  }

  const canSend = Boolean(
    (!attachedImage || supportsVision) && (draft.trim() || (supportsVision && attachedImage)),
  )
  const paramsModified =
    systemPrompt !== DEFAULT_SYSTEM_PROMPT ||
    temperature !== DEFAULT_TEMPERATURE ||
    maxTokens !== DEFAULT_MAX_TOKENS

  return (
    <div className={`playground-shell ${showParams ? '' : 'no-side'}`}>
      <div className="playground-main">
        <div className="toolbar">
          <div className="row" style={{ flexWrap: 'wrap' }}>
            <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="模型">
              {chatModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} · {ENGINE_LABEL[m.engine] ?? m.engine}
                  {modelSupportsVision(m) ? '（多模态）' : '（纯文本）'}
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
              onClick={() => void handleClearMessages()}
            >
              <Trash2 /> 清空对话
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

        <div style={{ position: 'relative', flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column' }}>
          <div className="chat-feed" ref={feedRef} onScroll={handleFeedScroll} style={{ flex: 1 }}>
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
                    ) : m.role === 'assistant' ? (
                      m.text ? (
                        <MarkdownView text={m.text} />
                      ) : (
                        <div className="row" style={{ gap: 6, color: 'var(--muted)' }}>
                          <LoaderCircle className="animate-spin" />
                          <span>正在思考生成…</span>
                        </div>
                      )
                    ) : (
                      <div style={{ whiteSpace: 'pre-wrap' }}>{m.text}</div>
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

          {showScrollBottom && (
            <button
              type="button"
              className="btn-sm"
              onClick={scrollToBottom}
              style={{
                position: 'absolute',
                right: 18,
                bottom: 14,
                zIndex: 6,
                borderRadius: 999,
                boxShadow: 'var(--shadow-hover)',
                background: 'var(--surface)',
              }}
            >
              <ArrowDown /> 回到底部
            </button>
          )}
        </div>

        <div
          className="chat-composer"
          onDragOver={(e) => {
            e.preventDefault()
            setComposerDragging(true)
          }}
          onDragLeave={() => setComposerDragging(false)}
          onDrop={handleComposerDrop}
          style={
            composerDragging
              ? { outline: '2px dashed var(--accent)', outlineOffset: -4, background: 'var(--accent-soft)' }
              : undefined
          }
        >
          {attachedImage && (
            <div className="row" style={{ gap: 8 }}>
              <img
                src={attachedImage}
                alt="待发送图片"
                style={{ height: 48, borderRadius: 6, border: '1px solid var(--sep)' }}
              />
              {!supportsVision && (
                <>
                  <small style={{ color: 'var(--warn)' }}>
                    当前为纯文本模型，不支持图片输入；请移除图片或切换多模态模型
                  </small>
                  {chatModels.some((m) => modelSupportsVision(m)) && (
                    <button
                      type="button"
                      className="btn-sm"
                      onClick={() => {
                        const vlm =
                          chatModels.find((m) => isExplicitVisionModel(m)) ??
                          chatModels.find((m) => modelSupportsVision(m))
                        if (vlm) setModel(vlm.id)
                      }}
                    >
                      切回多模态
                    </button>
                  )}
                </>
              )}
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
              hidden
              onChange={handleFile}
            />
            <button
              type="button"
              className="icon-btn"
              disabled={!supportsVision}
              title={supportsVision ? '上传图片（或拖拽/粘贴到输入区）' : '当前模型为纯文本模型，不支持图片输入'}
              aria-label={supportsVision ? '上传图片' : '当前模型为纯文本模型，不支持图片输入'}
              onClick={() => fileRef.current?.click()}
            >
              <ImagePlus />
            </button>
            <textarea
              ref={textareaRef}
              rows={1}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onPaste={handlePaste}
              onKeyDown={(e) => {
                if (!isImeComposing(e) && e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  send()
                }
              }}
              style={{ minHeight: 36, maxHeight: 152, resize: 'none', overflowY: 'auto' }}
              placeholder={
                supportsVision
                  ? '输入消息或粘贴图片'
                  : '输入消息'
              }
            />
            {streaming ? (
              <button type="button" className="danger" onClick={() => abortRef.current?.abort()}>
                <Square /> 停止
              </button>
            ) : (
              <button
                type="button"
                className="primary"
                disabled={!canSend}
                onClick={() => send()}
              >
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
            <div className="row" style={{ gap: 4 }}>
              <button
                type="button"
                className="ghost btn-sm"
                disabled={!paramsModified}
                onClick={() => {
                  setSystemPrompt(DEFAULT_SYSTEM_PROMPT)
                  setTemperature(DEFAULT_TEMPERATURE)
                  setMaxTokens(DEFAULT_MAX_TOKENS)
                  notice('已恢复默认对话参数', 'info')
                }}
              >
                <RotateCcw /> 恢复默认
              </button>
              <button
                type="button"
                className="icon-btn btn-sm"
                aria-label="收起参数栏"
                onClick={() => setShowParams(false)}
              >
                <X />
              </button>
            </div>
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
  const { notice } = useConsole()
  const initialHashModel = location.hash.split('/')[1]
  const [requestedModel, setRequestedModel] = useState<string | undefined>(initialHashModel)
  const [mode, setMode] = useState<'video' | 'vision' | 'compare' | 'chat'>(
    initialHashModel ? 'chat' : 'video',
  )
  const [pendingCompareImage, setPendingCompareImage] = useState<ExternalCompareImage | null>(null)
  const [pendingChatImage, setPendingChatImage] = useState<ExternalChatImage | null>(null)

  useEffect(() => {
    const onHash = () => {
      const m = location.hash.split('/')[1]
      if (m) {
        setRequestedModel(m)
        setMode('chat')
      }
    }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const handleSendToCompare = useCallback(
    (img: ExternalCompareImage) => {
      setPendingCompareImage(img)
      setMode('compare')
      notice('已将画面发送到「大小模型 A/B 对比」', 'info')
    },
    [notice],
  )

  const handleSendToChat = useCallback(
    (img: ExternalChatImage) => {
      setPendingChatImage(img)
      setMode('chat')
      notice('已带图进入「流式对话」', 'info')
    },
    [notice],
  )

  return (
    <div className="stack">
      <PageHeader
        title="推理实验室"
        description="实时视频流检测、图片大小模型级联复核、A/B 评测与多模态流式对话"
        tabs={
          <div className="tabs" role="tablist">
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={mode === 'video'}
              onClick={() => setMode('video')}
            >
              <Film />
              视频推理
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={mode === 'vision'}
              onClick={() => setMode('vision')}
            >
              <Layers />
              图片视觉
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={mode === 'compare'}
              onClick={() => setMode('compare')}
            >
              <Scale />
              大小模型 A/B 对比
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
        }
      />

      {/* Keep all 4 labs mounted so tab switches never destroy chat history, uploads, or results */}
      <div style={{ display: mode === 'video' ? undefined : 'none' }}>
        <VideoInferenceLab
          active={mode === 'video'}
          onSendToCompare={handleSendToCompare}
          onSendToChat={handleSendToChat}
        />
      </div>
      <div style={{ display: mode === 'vision' ? undefined : 'none' }}>
        <VisionCascadeLab
          active={mode === 'vision'}
          onSendToCompare={handleSendToCompare}
          onSendToChat={handleSendToChat}
        />
      </div>
      <div style={{ display: mode === 'compare' ? undefined : 'none' }}>
        <CompareLab
          active={mode === 'compare'}
          externalImage={pendingCompareImage}
          onExternalImageConsumed={() => setPendingCompareImage(null)}
        />
      </div>
      <div style={{ display: mode === 'chat' ? undefined : 'none' }}>
        <ChatLab
          requestedModel={requestedModel}
          externalImage={pendingChatImage}
          onExternalImageConsumed={() => setPendingChatImage(null)}
        />
      </div>
    </div>
  )
}
