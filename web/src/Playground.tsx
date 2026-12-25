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
  Camera,
  CheckCircle2,
  Cpu,
  Eye,
  Film,
  ImagePlus,
  Layers,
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
import { Badge, CopyButton, ENGINE_LABEL, useConsole } from './ui'
import { CompareLab } from './CompareLab'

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

function VideoInferenceLab() {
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
  const [overlayOpts, setOverlayOpts] = useState<OverlayOptions>(DEFAULT_OVERLAY_OPTIONS)

  const [inferring, setInferring] = useState(false)
  const [frameSize, setFrameSize] = useState({ w: 0, h: 0 })
  const [detections, setDetections] = useState<TrackedDetection[]>([])
  const [highlightedKey, setHighlightedKey] = useState<string | null>(null)
  const [latencyMs, setLatencyMs] = useState<number>()
  const [actualFps, setActualFps] = useState<number>(0)
  const [framesDone, setFramesDone] = useState<number>(0)
  const [engineUsed, setEngineUsed] = useState<string>()

  const enabledVlmCandidates = useMemo(
    () =>
      data.models.filter((m) => !m.disabled && (!m.type || m.type === 'vlm' || m.type === 'llm')),
    [data.models],
  )
  const [vlmModel, setVlmModel] = useState(
    enabledVlmCandidates.find((m) => m.id === 'ollama-qwen3-vl')?.id ??
      enabledVlmCandidates.find((m) => m.type === 'vlm' && m.engine !== 'local_vision')?.id ??
      enabledVlmCandidates.find((m) => m.id === 'local-vlm')?.id ??
      enabledVlmCandidates.find((m) => m.type === 'vlm')?.id ??
      enabledVlmCandidates[0]?.id ??
      'demo',
  )
  useEffect(() => {
    if (enabledVlmCandidates.length && !enabledVlmCandidates.some((m) => m.id === vlmModel)) {
      setVlmModel(enabledVlmCandidates[0].id)
    }
  }, [enabledVlmCandidates, vlmModel])
  const [vlmBusy, setVlmBusy] = useState(false)
  const [vlmText, setVlmText] = useState('')
  const [vlmMs, setVlmMs] = useState<number>()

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
    setActualFps(0)
  }, [])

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
    const dataUrl = canvas.toDataURL('image/jpeg', 0.8)
    return {
      dataUrl,
      base64: dataUrl.split(',')[1] ?? '',
      capW,
      capH,
      origW,
      origH,
    }
  }, [])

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
            notice(err instanceof Error ? err.message : String(err), 'error')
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
    singleAbortRef.current?.abort()
    const ctrl = new AbortController()
    singleAbortRef.current = ctrl
    try {
      const ok = await inferOneFrame(ctrl.signal)
      if (!ok && !ctrl.signal.aborted) notice('视频帧尚未就绪，请先播放或选择视频', 'info')
    } catch (err) {
      if (!ctrl.signal.aborted) notice(err instanceof Error ? err.message : String(err), 'error')
    } finally {
      if (singleAbortRef.current === ctrl) singleAbortRef.current = null
    }
  }, [inferOneFrame, notice])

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
    const ctrl = new AbortController()
    vlmAbortRef.current = ctrl
    setVlmBusy(true)
    setVlmText('')
    setVlmMs(undefined)
    const t0 = performance.now()
    try {
      const summary = detections
        .slice(0, 12)
        .map(
          (d) =>
            `${d.displayLabel}${d.track_id !== undefined ? `#${d.track_id}` : ''}(${((d.score ?? 0) * 100).toFixed(0)}%, ${d.widthPx}x${d.heightPx}px)`,
        )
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
                text: `请结合实时视频当前帧检测结果分析画面中的人体与物体状态及潜在风险。\n当前检出 ${detections.length} 个目标：${summary || '无'}。`,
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
  }, [captureCurrentFrame, detections, notice, vlmBusy, vlmModel])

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
      setVlmText('')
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
      <section className="surface row" style={{ gap: 10 }}>
        <div className="row" style={{ flex: '1 1 210px', flexWrap: 'nowrap' }}>
          <Cpu style={{ color: 'var(--accent)' }} />
          <select
            value={algoId}
            onChange={(e) => {
              setAlgoId(e.target.value)
              trackerRef.current.reset()
            }}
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

        <label className="row" style={{ gap: 6, fontSize: 12.5, flexWrap: 'nowrap' }}>
          <span style={{ color: 'var(--ink-2)', whiteSpace: 'nowrap' }}>采样</span>
          <select
            value={targetFps}
            onChange={(e) => setTargetFps(Number(e.target.value))}
            aria-label="推理帧率"
            style={{ width: 92 }}
          >
            <option value={2}>2 FPS</option>
            <option value={5}>5 FPS</option>
            <option value={8}>8 FPS</option>
            <option value={12}>12 FPS</option>
          </select>
        </label>

        <label className="row" style={{ gap: 6, fontSize: 12.5, flexWrap: 'nowrap' }}>
          <span style={{ color: 'var(--ink-2)', whiteSpace: 'nowrap' }}>
            阈值 {threshold.toFixed(2)}
          </span>
          <input
            type="range"
            min={0.15}
            max={0.85}
            step={0.05}
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            style={{ width: 82 }}
          />
        </label>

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
          <button type="button" className="btn-sm" onClick={() => void runSingleFrame()}>
            <ScanLine /> 单帧检测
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
      </section>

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
                  setVlmText('')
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
          <div className="row-between">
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
            <div className="row" style={{ gap: 6 }}>
              {engineUsed && (
                <Badge tone="info">{ENGINE_LABEL[engineUsed] ?? engineUsed}</Badge>
              )}
              {latencyMs !== undefined && <Badge tone="success">{latencyMs} ms</Badge>}
              {inferring && actualFps > 0 && <Badge tone="indigo">{actualFps} FPS</Badge>}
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
                  notice('视频加载或解码失败，请确认编码为浏览器支持的 H.264 (MP4) / WebM 格式', 'error')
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
                {inferring ? '实时推理中' : '待推理'}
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
              emptyText={inferring ? '当前帧未检出目标' : '点击「开始推理」或「单帧检测」查看目标框与数据'}
            />
          </section>

          <section className="surface stack-sm">
            <div className="row-between">
              <h2>当前帧语义复核</h2>
              <div className="row" style={{ gap: 6 }}>
                {vlmMs !== undefined && <Badge tone="info">{vlmMs} ms</Badge>}
                <select
                  value={vlmModel}
                  onChange={(e) => setVlmModel(e.target.value)}
                  aria-label="复核模型"
                  style={{ maxWidth: 165 }}
                >
                  {enabledVlmCandidates.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className={vlmBusy ? 'danger btn-sm' : 'btn-sm'}
                  onClick={() => void runVlmOnFrame()}
                >
                  {vlmBusy ? <Square /> : <Eye />}
                  {vlmBusy ? '停止' : '复核当前帧'}
                </button>
              </div>
            </div>
            {vlmText ? (
              <pre className="prose-out">{vlmText}</pre>
            ) : (
              <small>可随时抓拍当前视频帧并结合检测框交给 VLM 复核</small>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}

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
  const enabledVlmCandidates = useMemo(
    () =>
      data.models.filter((m) => !m.disabled && (!m.type || m.type === 'vlm' || m.type === 'llm')),
    [data.models],
  )
  const [vlmModel, setVlmModel] = useState(
    enabledVlmCandidates.find((m) => m.id === 'ollama-qwen3-vl')?.id ??
      enabledVlmCandidates.find((m) => m.type === 'vlm' && m.engine !== 'local_vision')?.id ??
      enabledVlmCandidates.find((m) => m.id === 'local-vlm')?.id ??
      enabledVlmCandidates.find((m) => m.type === 'vlm')?.id ??
      enabledVlmCandidates[0]?.id ??
      'demo',
  )
  useEffect(() => {
    if (enabledVlmCandidates.length && !enabledVlmCandidates.some((m) => m.id === vlmModel)) {
      setVlmModel(enabledVlmCandidates[0].id)
    }
  }, [enabledVlmCandidates, vlmModel])
  const [running, setRunning] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [cvResult, setCvResult] = useState<InferResult>()
  const [imgSize, setImgSize] = useState({ w: 0, h: 0 })
  const [overlayOpts, setOverlayOpts] = useState<OverlayOptions>(DEFAULT_OVERLAY_OPTIONS)
  const [highlightedKey, setHighlightedKey] = useState<string | null>(null)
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
    abortRef.current?.abort()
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
          annotate: false,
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
            {enabledVlmCandidates.map((m) => (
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
                  abortRef.current?.abort()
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
                      abortRef.current?.abort()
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
              <>
                <img
                  src={previewSrc}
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
              </>
            ) : (
              <small style={{ color: '#94a3b8' }}>选择样本或拖入图片</small>
            )}
          </div>

          {cvResult && <OverlayControls options={overlayOpts} onChange={setOverlayOpts} />}
        </section>

        <div className="stack">
          <section className="surface stack-sm">
            <div className="row-between">
              <h2>视觉检测</h2>
              {cvResult && (
                <Badge tone={visible.length ? 'success' : 'neutral'}>
                  <CheckCircle2 /> {visible.length} 个目标
                </Badge>
              )}
            </div>
            {cvResult ? (
              <TargetInspectorList
                detections={visible}
                highlightedKey={highlightedKey}
                onHighlight={setHighlightedKey}
              />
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
  const chatModels = useMemo(
    () => data.models.filter((m) => !m.disabled && (!m.type || ['llm', 'vlm'].includes(m.type))),
    [data.models],
  )
  const hashModel = location.hash.split('/')[1]
  const initialModel =
    chatModels.find((m) => m.id === hashModel)?.id ??
    chatModels.find((m) => m.id === 'ollama-qwen3-vl')?.id ??
    chatModels.find((m) => m.id === 'ollama-qwen25-14b')?.id ??
    chatModels.find((m) => m.id === 'local-vlm')?.id ??
    chatModels.find((m) => m.engine !== 'mock')?.id ??
    chatModels[0]?.id ??
    'demo'

  const [model, setModel] = useState(initialModel)
  useEffect(() => {
    if (chatModels.length && !chatModels.some((m) => m.id === model)) {
      setModel(chatModels[0].id)
    }
  }, [chatModels, model])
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
  const [mode, setMode] = useState<'video' | 'vision' | 'compare' | 'chat'>(
    hashModel ? 'chat' : 'video',
  )
  return (
    <div className="stack">
      <div className="row">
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
      </div>

      {mode === 'video' ? (
        <VideoInferenceLab />
      ) : mode === 'vision' ? (
        <VisionCascadeLab />
      ) : mode === 'compare' ? (
        <CompareLab />
      ) : (
        <ChatLab />
      )}
    </div>
  )
}
