import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  Check,
  Eraser,
  GitCommitHorizontal,
  ImagePlus,
  LoaderCircle,
  Pentagon,
  Redo2,
  RefreshCw,
  ShieldOff,
  Trash2,
  Undo2,
  X,
} from 'lucide-react'
import { request, type Stream, type StreamSnapshot, type StreamTripwire } from './api'
import { Badge, Modal, useConsole } from './ui'

type DrawTool = 'roi' | 'exclude' | 'tripwire'
type TripDirection = 'both' | 'a_to_b' | 'b_to_a'

type EditorState = {
  roi: number[][]
  excludes: number[][][]
  draftExclude: number[][]
  tripwire: StreamTripwire | null
}

type VertexRef =
  | { kind: 'roi'; ptIdx: number }
  | { kind: 'exclude'; polyIdx: number; ptIdx: number }
  | { kind: 'draftExclude'; ptIdx: number }
  | { kind: 'tripwire'; ptIdx: number }

type HoverRule =
  | { kind: 'roi' }
  | { kind: 'exclude'; polyIdx: number }
  | { kind: 'draftExclude' }
  | { kind: 'tripwire' }
  | null

type DrawRect = { x: number; y: number; w: number; h: number }

const CANVAS_W = 760
const CANVAS_H = 428
const MAX_HISTORY = 60

function cloneState(s: EditorState): EditorState {
  return {
    roi: s.roi.map((p) => [p[0], p[1]]),
    excludes: s.excludes.map((poly) => poly.map((p) => [p[0], p[1]])),
    draftExclude: s.draftExclude.map((p) => [p[0], p[1]]),
    tripwire: s.tripwire
      ? {
          points: s.tripwire.points.map((p) => [p[0], p[1]]),
          direction: s.tripwire.direction ?? 'both',
        }
      : null,
  }
}

function serializeState(s: EditorState): string {
  return JSON.stringify(s)
}

function computeDrawRect(bgImg: HTMLImageElement | null): DrawRect {
  if (!bgImg || bgImg.naturalWidth <= 0 || bgImg.naturalHeight <= 0) {
    return { x: 0, y: 0, w: CANVAS_W, h: CANVAS_H }
  }
  const imgRatio = bgImg.naturalWidth / bgImg.naturalHeight
  const boxRatio = CANVAS_W / CANVAS_H
  if (imgRatio > boxRatio) {
    const w = CANVAS_W
    const h = CANVAS_W / imgRatio
    return { x: 0, y: (CANVAS_H - h) / 2, w, h }
  }
  const h = CANVAS_H
  const w = CANVAS_H * imgRatio
  return { x: (CANVAS_W - w) / 2, y: 0, w, h }
}

function drawClampedPill(
  ctx: CanvasRenderingContext2D,
  text: string,
  anchorX: number,
  anchorY: number,
  bgColor: string,
  textColor = '#ffffff',
) {
  ctx.save()
  ctx.font = '600 11.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
  const padX = 7
  const h = 20
  const w = Math.ceil(ctx.measureText(text).width + padX * 2)
  const x = Math.max(6, Math.min(CANVAS_W - w - 6, anchorX))
  const y = Math.max(6, Math.min(CANVAS_H - h - 6, anchorY))
  const r = 4

  ctx.beginPath()
  ctx.moveTo(x + r, y)
  ctx.arcTo(x + w, y, x + w, y + h, r)
  ctx.arcTo(x + w, y + h, x, y + h, r)
  ctx.arcTo(x, y + h, x, y, r)
  ctx.arcTo(x, y, x + w, y, r)
  ctx.closePath()
  ctx.fillStyle = bgColor
  ctx.fill()

  ctx.fillStyle = textColor
  ctx.textBaseline = 'middle'
  ctx.fillText(text, x + padX, y + h / 2 + 0.5)
  ctx.restore()
}

function drawArrowHead(
  ctx: CanvasRenderingContext2D,
  tipX: number,
  tipY: number,
  dirX: number,
  dirY: number,
  size: number,
) {
  const angle = Math.atan2(dirY, dirX)
  ctx.beginPath()
  ctx.moveTo(tipX, tipY)
  ctx.lineTo(tipX - size * Math.cos(angle - Math.PI / 6), tipY - size * Math.sin(angle - Math.PI / 6))
  ctx.lineTo(tipX - size * Math.cos(angle + Math.PI / 6), tipY - size * Math.sin(angle + Math.PI / 6))
  ctx.closePath()
  ctx.fill()
}

function drawTripwireArrow(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  dir: TripDirection,
  color: string,
  alpha = 1,
) {
  const vx = x2 - x1
  const vy = y2 - y1
  const len = Math.hypot(vx, vy)
  if (len < 16) return

  const mx = (x1 + x2) * 0.5
  const my = (y1 + y2) * 0.5
  const nx = -vy / len
  const ny = vx / len
  const arrowHalf = 18
  const headSize = 9

  ctx.save()
  ctx.globalAlpha = alpha
  ctx.strokeStyle = color
  ctx.fillStyle = color
  ctx.lineWidth = 2.4

  if (dir === 'both') {
    const sx = mx - nx * arrowHalf
    const sy = my - ny * arrowHalf
    const ex = mx + nx * arrowHalf
    const ey = my + ny * arrowHalf
    ctx.beginPath()
    ctx.moveTo(sx, sy)
    ctx.lineTo(ex, ey)
    ctx.stroke()
    drawArrowHead(ctx, ex, ey, nx, ny, headSize)
    drawArrowHead(ctx, sx, sy, -nx, -ny, headSize)
  } else if (dir === 'a_to_b') {
    const sx = mx - nx * (arrowHalf * 0.45)
    const sy = my - ny * (arrowHalf * 0.45)
    const ex = mx + nx * arrowHalf
    const ey = my + ny * arrowHalf
    ctx.beginPath()
    ctx.moveTo(sx, sy)
    ctx.lineTo(ex, ey)
    ctx.stroke()
    drawArrowHead(ctx, ex, ey, nx, ny, headSize)
  } else {
    const sx = mx + nx * (arrowHalf * 0.45)
    const sy = my + ny * (arrowHalf * 0.45)
    const ex = mx - nx * arrowHalf
    const ey = my - ny * arrowHalf
    ctx.beginPath()
    ctx.moveTo(sx, sy)
    ctx.lineTo(ex, ey)
    ctx.stroke()
    drawArrowHead(ctx, ex, ey, -nx, -ny, headSize)
  }
  ctx.restore()
}

function dirLabel(dir?: TripDirection): string {
  if (dir === 'a_to_b') return '正向 (A→B)'
  if (dir === 'b_to_a') return '反向 (B→A)'
  return '双向越界'
}

function sameVertex(a: VertexRef | null, b: VertexRef | null): boolean {
  if (!a || !b || a.kind !== b.kind || a.ptIdx !== b.ptIdx) return false
  if (a.kind === 'exclude' && b.kind === 'exclude') return a.polyIdx === b.polyIdx
  return true
}

export function RoiEditorModal({
  stream,
  onClose,
  onSave,
}: {
  stream: Stream
  onClose: () => void
  onSave: (patch: {
    roi: number[][] | null
    exclude_rois: number[][][]
    tripwire: StreamTripwire | null
  }) => Promise<void>
}) {
  const { confirm, notice } = useConsole()

  const initialState = useMemo<EditorState>(
    () =>
      cloneState({
        roi: stream.roi ?? [],
        excludes: stream.exclude_rois ?? [],
        draftExclude: [],
        tripwire: stream.tripwire
          ? {
              points: stream.tripwire.points ?? [],
              direction: stream.tripwire.direction ?? 'both',
            }
          : null,
      }),
    [stream.roi, stream.exclude_rois, stream.tripwire],
  )
  const initialSig = useMemo(() => serializeState(initialState), [initialState])

  const [tool, setTool] = useState<DrawTool>('roi')
  const [state, setState] = useState<EditorState>(() => cloneState(initialState))
  const [past, setPast] = useState<EditorState[]>([])
  const [future, setFuture] = useState<EditorState[]>([])
  const [tripDir, setTripDir] = useState<TripDirection>(stream.tripwire?.direction ?? 'both')

  // Background image state
  const [bgImg, setBgImg] = useState<HTMLImageElement | null>(null)
  const [bgSource, setBgSource] = useState<'none' | 'live' | 'local'>('none')
  const [bgLoading, setBgLoading] = useState(false)
  const [bgError, setBgError] = useState('')
  const [bgFetchTick, setBgFetchTick] = useState(0)

  // Interactive pointer / hover state
  const [cursorCanvas, setCursorCanvas] = useState<{ x: number; y: number } | null>(null)
  const [hoverVertex, setHoverVertex] = useState<VertexRef | null>(null)
  const [hoverRule, setHoverRule] = useState<HoverRule>(null)
  const [snapCloseStart, setSnapCloseStart] = useState(false)

  // Saving & error state
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState('')

  const canvasRef = useRef<HTMLCanvasElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const dragRef = useRef<{
    vertex: VertexRef
    startClientX: number
    startClientY: number
    snapshotBefore: EditorState
    moved: boolean
    isCloseCandidate: boolean
  } | null>(null)
  const suppressClickRef = useRef(false)

  const drawRect = useMemo(() => computeDrawRect(bgImg), [bgImg])
  const isDirty = useMemo(() => serializeState(state) !== initialSig, [state, initialSig])

  // Load live snapshot when stream is running or user clicks refresh/retry
  useEffect(() => {
    let alive = true
    const ctrl = new AbortController()
    if (!stream.running) {
      setBgLoading(false)
      setBgError('')
      return
    }
    setBgLoading(true)
    setBgError('')
    request<StreamSnapshot>(
      `streams/${encodeURIComponent(stream.id)}/snapshot?include_image=1&max_width=960`,
      undefined,
      ctrl.signal,
    )
      .then((snap) => {
        if (!alive) return
        if (!snap.image) {
          setBgLoading(false)
          setBgError('暂未获取到实时画面帧，流可能仍在首帧缓冲中，可重试抓图或上传本地参考帧。')
          return
        }
        const img = new Image()
        img.onload = () => {
          if (!alive) return
          setBgImg(img)
          setBgSource('live')
          setBgLoading(false)
          setBgError('')
        }
        img.onerror = () => {
          if (!alive) return
          setBgLoading(false)
          setBgError('实时画面帧解码失败，请重试抓图或上传本地参考帧。')
        }
        img.src = snap.image.startsWith('data:') ? snap.image : `data:image/jpeg;base64,${snap.image}`
      })
      .catch((err) => {
        if (!alive || ctrl.signal.aborted) return
        setBgLoading(false)
        setBgError(
          `抓图失败：${err instanceof Error ? err.message : String(err)}（可重试抓图或上传本地参考帧）`,
        )
      })
    return () => {
      alive = false
      ctrl.abort()
    }
  }, [stream.id, stream.running, bgFetchTick])

  const commitState = useCallback((updater: (prev: EditorState) => EditorState) => {
    setSaveError('')
    setState((prev) => {
      const next = updater(prev)
      if (serializeState(next) === serializeState(prev)) return prev
      setPast((h) => [...h.slice(-(MAX_HISTORY - 1)), cloneState(prev)])
      setFuture([])
      return next
    })
  }, [])

  const handleUndo = useCallback(() => {
    if (saving || past.length === 0) return
    setSaveError('')
    const previous = past[past.length - 1]
    setPast((h) => h.slice(0, -1))
    setFuture((f) => [cloneState(state), ...f.slice(0, MAX_HISTORY - 1)])
    setState(cloneState(previous))
    if (previous.tripwire?.direction) {
      setTripDir(previous.tripwire.direction)
    }
  }, [past, saving, state])

  const handleRedo = useCallback(() => {
    if (saving || future.length === 0) return
    setSaveError('')
    const next = future[0]
    setFuture((f) => f.slice(1))
    setPast((h) => [...h.slice(-(MAX_HISTORY - 1)), cloneState(state)])
    setState(cloneState(next))
    if (next.tripwire?.direction) {
      setTripDir(next.tripwire.direction)
    }
  }, [future, saving, state])

  // Keyboard shortcuts: Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (saving) return
      const tag = (e.target as HTMLElement | null)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      const mod = e.ctrlKey || e.metaKey
      if (!mod) return
      const k = e.key.toLowerCase()
      if (k === 'z' && !e.shiftKey) {
        e.preventDefault()
        handleUndo()
      } else if ((k === 'z' && e.shiftKey) || k === 'y') {
        e.preventDefault()
        handleRedo()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [handleUndo, handleRedo, saving])

  const toCanvasPt = useCallback(
    (nx: number, ny: number): [number, number] => [
      drawRect.x + nx * drawRect.w,
      drawRect.y + ny * drawRect.h,
    ],
    [drawRect],
  )

  const clientToCanvas = useCallback((clientX: number, clientY: number): { x: number; y: number } => {
    const canvas = canvasRef.current
    if (!canvas) return { x: 0, y: 0 }
    const rect = canvas.getBoundingClientRect()
    const scaleX = CANVAS_W / Math.max(1, rect.width)
    const scaleY = CANVAS_H / Math.max(1, rect.height)
    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top) * scaleY,
    }
  }, [])

  const canvasToNorm = useCallback(
    (cx: number, cy: number): [number, number] => {
      const nx = Math.max(0, Math.min(1, (cx - drawRect.x) / Math.max(1, drawRect.w)))
      const ny = Math.max(0, Math.min(1, (cy - drawRect.y) / Math.max(1, drawRect.h)))
      return [Number(nx.toFixed(4)), Number(ny.toFixed(4))]
    },
    [drawRect],
  )

  const findHitVertex = useCallback(
    (cx: number, cy: number): VertexRef | null => {
      const hitRadius = 11
      const candidates: Array<{ ref: VertexRef; dist: number; prio: number }> = []

      const check = (pts: number[][], makeRef: (idx: number) => VertexRef, prio: number) => {
        pts.forEach(([nx, ny], idx) => {
          const [px, py] = toCanvasPt(nx, ny)
          const d = Math.hypot(cx - px, cy - py)
          if (d <= hitRadius) {
            candidates.push({ ref: makeRef(idx), dist: d, prio })
          }
        })
      }

      check(state.draftExclude, (ptIdx) => ({ kind: 'draftExclude', ptIdx }), tool === 'exclude' ? 0 : 3)
      check(state.roi, (ptIdx) => ({ kind: 'roi', ptIdx }), tool === 'roi' ? 0 : 2)
      state.excludes.forEach((poly, polyIdx) => {
        check(poly, (ptIdx) => ({ kind: 'exclude', polyIdx, ptIdx }), tool === 'exclude' ? 1 : 2)
      })
      if (state.tripwire) {
        check(state.tripwire.points, (ptIdx) => ({ kind: 'tripwire', ptIdx }), tool === 'tripwire' ? 0 : 2)
      }

      if (!candidates.length) return null
      candidates.sort((a, b) => a.prio - b.prio || a.dist - b.dist)
      return candidates[0].ref
    },
    [state, tool, toCanvasPt],
  )

  const isNearDraftStart = useCallback(
    (cx: number, cy: number): boolean => {
      if (tool !== 'exclude' || state.draftExclude.length < 3) return false
      const [sx, sy] = toCanvasPt(state.draftExclude[0][0], state.draftExclude[0][1])
      return Math.hypot(cx - sx, cy - sy) <= 14
    },
    [tool, state.draftExclude, toCanvasPt],
  )

  const finishExclude = useCallback(() => {
    commitState((prev) => {
      if (prev.draftExclude.length < 3) return prev
      return {
        ...prev,
        excludes: [...prev.excludes, prev.draftExclude.map((p) => [p[0], p[1]])],
        draftExclude: [],
      }
    })
  }, [commitState])

  // Render canvas
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H)

    // Letterbox backdrop
    ctx.fillStyle = '#0b1120'
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H)

    if (bgImg) {
      ctx.drawImage(bgImg, drawRect.x, drawRect.y, drawRect.w, drawRect.h)
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)'
      ctx.lineWidth = 1
      ctx.strokeRect(drawRect.x + 0.5, drawRect.y + 0.5, drawRect.w - 1, drawRect.h - 1)
    } else {
      ctx.fillStyle = '#0f172a'
      ctx.fillRect(0, 0, CANVAS_W, CANVAS_H)
      ctx.strokeStyle = 'rgba(148,163,184,0.14)'
      ctx.lineWidth = 1
      for (let x = 0; x <= CANVAS_W; x += 48) {
        ctx.beginPath()
        ctx.moveTo(x, 0)
        ctx.lineTo(x, CANVAS_H)
        ctx.stroke()
      }
      for (let y = 0; y <= CANVAS_H; y += 48) {
        ctx.beginPath()
        ctx.moveTo(0, y)
        ctx.lineTo(CANVAS_W, y)
        ctx.stroke()
      }
      ctx.fillStyle = 'rgba(226,232,240,0.68)'
      ctx.font = '13px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
      ctx.fillText(
        stream.running
          ? '正在等待实时底图，也可直接点击标定或上传本地参考帧'
          : '视频流未启动：可点击上方「上传本地参考帧」辅助标定，或启动流后自动抓拍实时底图',
        18,
        28,
      )
    }

    const drawPoly = (
      pts: number[][],
      stroke: string,
      fill: string,
      label: string | undefined,
      close: boolean,
      refMatcher: (ptIdx: number) => VertexRef,
      highlighted: boolean,
      dashed = false,
    ) => {
      if (pts.length === 0) return
      const canvasPts = pts.map(([nx, ny]) => toCanvasPt(nx, ny))

      ctx.save()
      ctx.beginPath()
      canvasPts.forEach(([x, y], i) => {
        if (i === 0) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      })
      if (close && canvasPts.length >= 3) {
        ctx.closePath()
        ctx.fillStyle = fill
        ctx.fill()
      }
      ctx.strokeStyle = stroke
      ctx.lineWidth = highlighted ? 3.2 : 2.2
      if (dashed) ctx.setLineDash([6, 4])
      ctx.stroke()
      ctx.restore()

      canvasPts.forEach(([x, y], idx) => {
        const ref = refMatcher(idx)
        const isHovered = sameVertex(hoverVertex, ref)
        const isStartSnap =
          ref.kind === 'draftExclude' && idx === 0 && snapCloseStart && pts.length >= 3

        if (isHovered || isStartSnap) {
          ctx.beginPath()
          ctx.arc(x, y, isStartSnap ? 11 : 9, 0, Math.PI * 2)
          ctx.fillStyle = isStartSnap ? 'rgba(249, 115, 22, 0.3)' : 'rgba(255, 255, 255, 0.25)'
          ctx.fill()
          ctx.strokeStyle = isStartSnap ? '#fb923c' : '#ffffff'
          ctx.lineWidth = 1.5
          ctx.stroke()
        }

        ctx.beginPath()
        ctx.arc(x, y, isHovered || isStartSnap ? 6 : 4.5, 0, Math.PI * 2)
        ctx.fillStyle = stroke
        ctx.fill()
        ctx.strokeStyle = '#ffffff'
        ctx.lineWidth = 1.5
        ctx.stroke()
      })

      if (label && canvasPts.length > 0) {
        const [lx, ly] = canvasPts[0]
        drawClampedPill(ctx, label, lx + 8, ly - 24, stroke)
      }
    }

    // 1. ROI polygon (green #10b981)
    const roiHot = hoverRule?.kind === 'roi'
    drawPoly(
      state.roi,
      '#10b981',
      roiHot ? 'rgba(16, 185, 129, 0.34)' : 'rgba(16, 185, 129, 0.2)',
      state.roi.length >= 3 ? '检测区 ROI' : state.roi.length > 0 ? `检测区 (${state.roi.length}/3点)` : undefined,
      true,
      (ptIdx) => ({ kind: 'roi', ptIdx }),
      roiHot,
    )

    // 2. Saved exclude polygons (red #ef4444 dashed)
    state.excludes.forEach((poly, i) => {
      const hot = hoverRule?.kind === 'exclude' && hoverRule.polyIdx === i
      drawPoly(
        poly,
        '#ef4444',
        hot ? 'rgba(239, 68, 68, 0.38)' : 'rgba(239, 68, 68, 0.22)',
        `屏蔽区 #${i + 1}`,
        true,
        (ptIdx) => ({ kind: 'exclude', polyIdx: i, ptIdx }),
        hot,
        true,
      )
    })

    // 2b. Draft exclude polygon (orange)
    if (state.draftExclude.length > 0) {
      drawPoly(
        state.draftExclude,
        '#f97316',
        'rgba(249, 115, 22, 0.18)',
        `绘制中屏蔽区 (${state.draftExclude.length}点)`,
        false,
        (ptIdx) => ({ kind: 'draftExclude', ptIdx }),
        hoverRule?.kind === 'draftExclude',
      )
    }

    // 3. Tripwire (amber #f59e0b + perpendicular arrow)
    if (state.tripwire && state.tripwire.points.length > 0) {
      const pts = state.tripwire.points.map(([nx, ny]) => toCanvasPt(nx, ny))
      const hot = hoverRule?.kind === 'tripwire'
      const dir = state.tripwire.direction ?? tripDir

      if (pts.length >= 2) {
        ctx.save()
        ctx.beginPath()
        ctx.moveTo(pts[0][0], pts[0][1])
        ctx.lineTo(pts[1][0], pts[1][1])
        ctx.strokeStyle = '#f59e0b'
        ctx.lineWidth = hot ? 4 : 3
        ctx.stroke()
        ctx.restore()

        drawTripwireArrow(ctx, pts[0][0], pts[0][1], pts[1][0], pts[1][1], dir, '#f59e0b', 1)

        const mx = (pts[0][0] + pts[1][0]) * 0.5
        const my = (pts[0][1] + pts[1][1]) * 0.5
        drawClampedPill(ctx, `越界拌线 · ${dirLabel(dir)}`, mx + 10, my - 26, '#d97706')
      }

      pts.forEach(([x, y], i) => {
        const isHovered = sameVertex(hoverVertex, { kind: 'tripwire', ptIdx: i })
        if (isHovered) {
          ctx.beginPath()
          ctx.arc(x, y, 10, 0, Math.PI * 2)
          ctx.fillStyle = 'rgba(255, 255, 255, 0.25)'
          ctx.fill()
        }
        ctx.beginPath()
        ctx.arc(x, y, isHovered ? 6.5 : 5.5, 0, Math.PI * 2)
        ctx.fillStyle = '#f59e0b'
        ctx.fill()
        ctx.strokeStyle = '#ffffff'
        ctx.lineWidth = 1.5
        ctx.stroke()
        drawClampedPill(ctx, i === 0 ? 'A' : 'B', x + 8, y - 22, 'rgba(15, 23, 42, 0.84)', '#fbbf24')
      })
    }

    // 4. Rubber-band preview line when moving cursor (and not dragging a vertex)
    if (cursorCanvas && !dragRef.current && !saving) {
      const clampedX = Math.max(drawRect.x, Math.min(drawRect.x + drawRect.w, cursorCanvas.x))
      const clampedY = Math.max(drawRect.y, Math.min(drawRect.y + drawRect.h, cursorCanvas.y))

      if (tool === 'roi' && state.roi.length >= 1 && !hoverVertex) {
        const [lx, ly] = toCanvasPt(state.roi[state.roi.length - 1][0], state.roi[state.roi.length - 1][1])
        ctx.save()
        ctx.setLineDash([5, 4])
        ctx.strokeStyle = 'rgba(16, 185, 129, 0.8)'
        ctx.lineWidth = 1.8
        ctx.beginPath()
        ctx.moveTo(lx, ly)
        ctx.lineTo(clampedX, clampedY)
        if (state.roi.length >= 2) {
          const [fx, fy] = toCanvasPt(state.roi[0][0], state.roi[0][1])
          ctx.lineTo(fx, fy)
        }
        ctx.stroke()
        ctx.restore()
      } else if (tool === 'exclude' && state.draftExclude.length >= 1) {
        const last = state.draftExclude[state.draftExclude.length - 1]
        const [lx, ly] = toCanvasPt(last[0], last[1])
        const target = snapCloseStart
          ? toCanvasPt(state.draftExclude[0][0], state.draftExclude[0][1])
          : [clampedX, clampedY]
        ctx.save()
        ctx.setLineDash([5, 4])
        ctx.strokeStyle = snapCloseStart ? '#fb923c' : 'rgba(249, 115, 22, 0.85)'
        ctx.lineWidth = snapCloseStart ? 2.4 : 1.8
        ctx.beginPath()
        ctx.moveTo(lx, ly)
        ctx.lineTo(target[0], target[1])
        ctx.stroke()
        ctx.restore()

        if (snapCloseStart) {
          drawClampedPill(ctx, '点击闭合屏蔽区', target[0] + 12, target[1] - 24, '#ea580c')
        }
      } else if (tool === 'tripwire' && state.tripwire?.points.length === 1 && !hoverVertex) {
        const [ax, ay] = toCanvasPt(state.tripwire.points[0][0], state.tripwire.points[0][1])
        ctx.save()
        ctx.setLineDash([6, 4])
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)'
        ctx.lineWidth = 2.2
        ctx.beginPath()
        ctx.moveTo(ax, ay)
        ctx.lineTo(clampedX, clampedY)
        ctx.stroke()
        ctx.restore()
        drawTripwireArrow(ctx, ax, ay, clampedX, clampedY, tripDir, '#f59e0b', 0.72)
      }
    }
  }, [
    bgImg,
    drawRect,
    state,
    tripDir,
    tool,
    cursorCanvas,
    hoverVertex,
    hoverRule,
    snapCloseStart,
    saving,
    stream.running,
    toCanvasPt,
  ])

  const updateVertexInState = useCallback(
    (prev: EditorState, ref: VertexRef, normPt: [number, number]): EditorState => {
      if (ref.kind === 'roi') {
        const roi = prev.roi.map((p, i) => (i === ref.ptIdx ? normPt : p))
        return { ...prev, roi }
      }
      if (ref.kind === 'exclude') {
        const excludes = prev.excludes.map((poly, pi) =>
          pi === ref.polyIdx ? poly.map((p, i) => (i === ref.ptIdx ? normPt : p)) : poly,
        )
        return { ...prev, excludes }
      }
      if (ref.kind === 'draftExclude') {
        const draftExclude = prev.draftExclude.map((p, i) => (i === ref.ptIdx ? normPt : p))
        return { ...prev, draftExclude }
      }
      if (ref.kind === 'tripwire' && prev.tripwire) {
        const points = prev.tripwire.points.map((p, i) => (i === ref.ptIdx ? normPt : p))
        return { ...prev, tripwire: { ...prev.tripwire, points } }
      }
      return prev
    },
    [],
  )

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (saving || e.button !== 0) return
    const pt = clientToCanvas(e.clientX, e.clientY)
    const nearStart = isNearDraftStart(pt.x, pt.y)
    const hit = findHitVertex(pt.x, pt.y)

    if (hit) {
      e.currentTarget.setPointerCapture(e.pointerId)
      dragRef.current = {
        vertex: hit,
        startClientX: e.clientX,
        startClientY: e.clientY,
        snapshotBefore: cloneState(state),
        moved: false,
        isCloseCandidate: nearStart && hit.kind === 'draftExclude' && hit.ptIdx === 0,
      }
    }
  }

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (saving) return
    const pt = clientToCanvas(e.clientX, e.clientY)
    setCursorCanvas(pt)

    if (dragRef.current) {
      const dist = Math.hypot(
        e.clientX - dragRef.current.startClientX,
        e.clientY - dragRef.current.startClientY,
      )
      if (dist > 3) {
        dragRef.current.moved = true
      }
      if (dragRef.current.moved) {
        const norm = canvasToNorm(pt.x, pt.y)
        const vRef = dragRef.current.vertex
        setState((prev) => updateVertexInState(prev, vRef, norm))
      }
      return
    }

    setSnapCloseStart(isNearDraftStart(pt.x, pt.y))
    setHoverVertex(findHitVertex(pt.x, pt.y))
  }

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!dragRef.current) return
    const drag = dragRef.current
    dragRef.current = null
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId)
    }

    if (drag.moved) {
      // Commit pre-drag snapshot to history stack
      setPast((h) => [...h.slice(-(MAX_HISTORY - 1)), drag.snapshotBefore])
      setFuture([])
      suppressClickRef.current = true
      return
    }

    // Clicked start vertex of draftExclude without dragging => close polygon
    if (drag.isCloseCandidate && state.draftExclude.length >= 3) {
      suppressClickRef.current = true
      finishExclude()
    }
  }

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (saving) return
    if (suppressClickRef.current) {
      suppressClickRef.current = false
      return
    }
    // Ignore 2nd click of a double-click (handled by onDoubleClick)
    if (e.detail >= 2) return

    const pt = clientToCanvas(e.clientX, e.clientY)

    // Snap-close draft exclude when clicking near start point
    if (isNearDraftStart(pt.x, pt.y)) {
      finishExclude()
      return
    }

    // Avoid adding a point directly on top of an existing vertex just clicked
    if (findHitVertex(pt.x, pt.y)) return

    const [nx, ny] = canvasToNorm(pt.x, pt.y)

    if (tool === 'roi') {
      commitState((prev) => {
        if (prev.roi.length > 0) {
          const [lx, ly] = toCanvasPt(prev.roi[prev.roi.length - 1][0], prev.roi[prev.roi.length - 1][1])
          if (Math.hypot(pt.x - lx, pt.y - ly) < 4) return prev
        }
        return { ...prev, roi: [...prev.roi, [nx, ny]] }
      })
    } else if (tool === 'exclude') {
      commitState((prev) => {
        if (prev.draftExclude.length > 0) {
          const [lx, ly] = toCanvasPt(
            prev.draftExclude[prev.draftExclude.length - 1][0],
            prev.draftExclude[prev.draftExclude.length - 1][1],
          )
          if (Math.hypot(pt.x - lx, pt.y - ly) < 4) return prev
        }
        return { ...prev, draftExclude: [...prev.draftExclude, [nx, ny]] }
      })
    } else {
      commitState((prev) => {
        if (!prev.tripwire || prev.tripwire.points.length >= 2) {
          return { ...prev, tripwire: { points: [[nx, ny]], direction: tripDir } }
        }
        return {
          ...prev,
          tripwire: { points: [prev.tripwire.points[0], [nx, ny]], direction: tripDir },
        }
      })
    }
  }

  const handleCanvasDoubleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (saving) return
    e.preventDefault()
    if (tool === 'exclude' && state.draftExclude.length >= 3) {
      finishExclude()
    }
  }

  const clearCurrent = async () => {
    if (saving) return
    const hasContent =
      tool === 'roi'
        ? state.roi.length > 0
        : tool === 'exclude'
          ? state.excludes.length > 0 || state.draftExclude.length > 0
          : Boolean(state.tripwire)
    if (!hasContent) return

    const label = tool === 'roi' ? '检测区 ROI' : tool === 'exclude' ? '全部屏蔽区' : '越界拌线'
    const ok = await confirm({
      title: `清空${label}？`,
      message: `确定要清空当前已绘制的${label}吗？（清空后仍可按 Ctrl+Z 撤销恢复）`,
      confirmText: '确认清空',
      cancelText: '取消',
      tone: 'warning',
    })
    if (!ok) return

    commitState((prev) => {
      if (tool === 'roi') return { ...prev, roi: [] }
      if (tool === 'exclude') return { ...prev, excludes: [], draftExclude: [] }
      return { ...prev, tripwire: null }
    })
  }

  const handleLocalFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    if (!file.type.startsWith('image/')) {
      notice('请选择 JPG / PNG / WebP 等图片文件作为参考帧', 'error')
      return
    }
    const reader = new FileReader()
    reader.onload = () => {
      const img = new Image()
      img.onload = () => {
        setBgImg(img)
        setBgSource('local')
        setBgError('')
        notice(`已载入本地参考帧 (${img.naturalWidth}×${img.naturalHeight})`, 'success')
      }
      img.onerror = () => notice('图片解码失败，请更换文件重试', 'error')
      img.src = String(reader.result)
    }
    reader.readAsDataURL(file)
  }

  // Detect incomplete polygons/lines before saving
  const incompleteIssues = useMemo(() => {
    const issues: string[] = []
    if (state.roi.length > 0 && state.roi.length < 3) {
      issues.push(`检测区 ROI 当前仅标注了 ${state.roi.length} 个点（至少需 3 个点构成多边形）`)
    }
    if (state.draftExclude.length > 0 && state.draftExclude.length < 3) {
      issues.push(`绘制中的屏蔽区仅标注了 ${state.draftExclude.length} 个点（至少需 3 个点并闭合）`)
    }
    if (state.tripwire && state.tripwire.points.length === 1) {
      issues.push('越界拌线当前仅标注了起点 A（需点击第 2 个点 B 完成画线）')
    }
    return issues
  }, [state])

  const clearIncompleteShapes = () => {
    commitState((prev) => ({
      ...prev,
      roi: prev.roi.length > 0 && prev.roi.length < 3 ? [] : prev.roi,
      draftExclude: prev.draftExclude.length > 0 && prev.draftExclude.length < 3 ? [] : prev.draftExclude,
      tripwire: prev.tripwire && prev.tripwire.points.length < 2 ? null : prev.tripwire,
    }))
    setSaveError('')
  }

  const handleSave = async () => {
    if (saving) return
    setSaveError('')

    if (incompleteIssues.length > 0) {
      setSaveError(`存在未完成的图形，无法保存：${incompleteIssues.join('；')}。请继续补全顶点或清除未完成图形后再保存。`)
      return
    }

    setSaving(true)
    try {
      const finalExcludes =
        state.draftExclude.length >= 3
          ? [...state.excludes, state.draftExclude]
          : state.excludes
      const finalTripwire =
        state.tripwire && state.tripwire.points.length === 2
          ? { points: state.tripwire.points, direction: tripDir }
          : null
      await onSave({
        roi: state.roi.length >= 3 ? state.roi : null,
        exclude_rois: finalExcludes,
        tripwire: finalTripwire,
      })
      onClose()
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : String(err))
    } finally {
      setSaving(false)
    }
  }

  const handleBeforeClose = useCallback(async () => {
    if (saving) return false
    if (!isDirty) return true
    return confirm({
      title: '放弃未保存的区域规则？',
      message: '画板中有尚未保存的标注修改，关闭后这些更改将丢失。',
      confirmText: '放弃修改',
      cancelText: '继续编辑',
      tone: 'warning',
    })
  }, [saving, isDirty, confirm])

  const handleCancelClick = async () => {
    if (await handleBeforeClose()) {
      onClose()
    }
  }

  const canvasCursor = saving
    ? 'not-allowed'
    : dragRef.current?.moved
      ? 'grabbing'
      : snapCloseStart
        ? 'pointer'
        : hoverVertex
          ? 'grab'
          : 'crosshair'

  const tripwireSet = Boolean(state.tripwire && state.tripwire.points.length === 2)
  const totalRulesCount =
    (state.roi.length >= 3 ? 1 : 0) + state.excludes.length + (tripwireSet ? 1 : 0)

  return (
    <Modal
      title={`区域与规则画板 · ${stream.name}`}
      subtitle="单击加点，拖动调整，双击或点起点闭合"
      size="xl"
      close={onClose}
      beforeClose={handleBeforeClose}
      closeOnEsc={!saving}
      hideCloseButton={saving}
      footer={
        <div className="row-between" style={{ width: '100%', gap: 12, flexWrap: 'wrap' }}>
          <div className="row" style={{ gap: 8, flexWrap: 'wrap', fontSize: 12 }}>
            <span className="muted">
              <span style={{ color: '#10b981', fontWeight: 600 }}>● 绿=检测区</span>
              {' · '}
              <span style={{ color: '#ef4444', fontWeight: 600 }}>● 红=屏蔽区</span>
              {' · '}
              <span style={{ color: '#f59e0b', fontWeight: 600 }}>● 黄=越界拌线</span>
            </span>
            {stream.running && (
              <Badge tone="warning">运行中 · 保存后自动短暂重启生效</Badge>
            )}
          </div>
          <div className="row" style={{ gap: 8 }}>
            <button type="button" onClick={handleCancelClick} disabled={saving}>
              取消
            </button>
            <button
              type="button"
              className="primary"
              disabled={saving}
              onClick={handleSave}
            >
              {saving && <LoaderCircle className="animate-spin" />}
              {saving ? '保存中…' : '保存区域规则'}
            </button>
          </div>
        </div>
      }
    >
      <div className="stack" style={{ gap: 12 }}>
        {/* Error / Incomplete warning bar */}
        {saveError && (
          <div className="inline-alert" role="alert">
            <AlertCircle style={{ flexShrink: 0 }} />
            <div className="grow" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
              <span>{saveError}</span>
              {incompleteIssues.length > 0 && (
                <button
                  type="button"
                  className="btn-sm"
                  disabled={saving}
                  onClick={clearIncompleteShapes}
                >
                  清除未完成图形
                </button>
              )}
            </div>
            <button
              type="button"
              className="icon-btn btn-sm"
              aria-label="关闭提示"
              onClick={() => setSaveError('')}
            >
              <X />
            </button>
          </div>
        )}

        {/* Top toolbar: Draw mode tabs + Undo/Redo/Clear + Background controls */}
        <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="tabs" role="tablist">
            <button
              type="button"
              role="tab"
              className="tab-btn"
              disabled={saving}
              aria-selected={tool === 'roi'}
              onClick={() => setTool('roi')}
            >
              <Pentagon size={14} /> 检测区 ROI ({state.roi.length}点)
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              disabled={saving}
              aria-selected={tool === 'exclude'}
              onClick={() => setTool('exclude')}
            >
              <ShieldOff size={14} /> 屏蔽区 ({state.excludes.length}个)
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              disabled={saving}
              aria-selected={tool === 'tripwire'}
              onClick={() => setTool('tripwire')}
            >
              <GitCommitHorizontal size={14} /> 越界拌线
              {tripwireSet ? ' (已设)' : state.tripwire?.points.length === 1 ? ' (1/2点)' : ''}
            </button>
          </div>

          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            {tool === 'exclude' && state.draftExclude.length >= 3 && (
              <button
                type="button"
                className="accent-btn btn-sm"
                disabled={saving}
                onClick={finishExclude}
              >
                <Check size={13} /> 闭合屏蔽区
              </button>
            )}
            <button
              type="button"
              className="ghost btn-sm"
              disabled={saving || past.length === 0}
              title="撤销 (Ctrl+Z)"
              onClick={handleUndo}
            >
              <Undo2 size={13} /> 撤销
            </button>
            <button
              type="button"
              className="ghost btn-sm"
              disabled={saving || future.length === 0}
              title="重做 (Ctrl+Shift+Z / Ctrl+Y)"
              onClick={handleRedo}
            >
              <Redo2 size={13} /> 重做
            </button>
            <button
              type="button"
              className="ghost btn-sm"
              disabled={saving}
              onClick={clearCurrent}
            >
              <Eraser size={13} /> 清空本类
            </button>
          </div>
        </div>

        {/* Background source toolbar + tripwire direction selector */}
        <div
          className="row-between"
          style={{
            flexWrap: 'wrap',
            gap: 8,
            padding: '8px 12px',
            borderRadius: 10,
            background: 'var(--surface-2)',
            border: '1px solid var(--sep)',
          }}
        >
          <div className="row" style={{ gap: 8, flexWrap: 'wrap', fontSize: 12.5 }}>
            {tool === 'tripwire' ? (
              <>
                <span style={{ fontWeight: 500 }}>越界方向：</span>
                <select
                  value={tripDir}
                  disabled={saving}
                  style={{ minHeight: 30, padding: '3px 24px 3px 8px', fontSize: 12.5 }}
                  onChange={(e) => {
                    const d = e.target.value as TripDirection
                    setTripDir(d)
                    if (state.tripwire) {
                      commitState((prev) =>
                        prev.tripwire ? { ...prev, tripwire: { ...prev.tripwire, direction: d } } : prev,
                      )
                    }
                  }}
                >
                  <option value="both">双向越界触发</option>
                  <option value="a_to_b">仅正向 (A→B 法线方向)</option>
                  <option value="b_to_a">仅反向 (B→A 法线方向)</option>
                </select>
                <span className="muted">点击 A、B 两点画线，可拖动端点微调</span>
              </>
            ) : (
              <span className="muted">
                {bgSource === 'live' && bgImg
                  ? `实时画面底图 (${bgImg.naturalWidth}×${bgImg.naturalHeight}，等比自适应)`
                  : bgSource === 'local' && bgImg
                    ? `本地参考帧 (${bgImg.naturalWidth}×${bgImg.naturalHeight}，等比自适应)`
                    : stream.running
                      ? '实时底图加载中或未就绪'
                      : '当前流未启动，可上传本地参考帧辅助标定，或启动流后刷新抓图'}
              </span>
            )}
          </div>

          <div className="row" style={{ gap: 6 }}>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              style={{ display: 'none' }}
              onChange={handleLocalFile}
            />
            <button
              type="button"
              className="btn-sm"
              disabled={saving}
              onClick={() => fileInputRef.current?.click()}
              title="即使视频流未启动，也可载入一张本地截图作为标定底图"
            >
              <ImagePlus size={13} /> 上传本地参考帧
            </button>
            <button
              type="button"
              className="btn-sm"
              disabled={saving || !stream.running || bgLoading}
              title={stream.running ? '重新抓拍当前实时视频帧作为底图' : '启动视频流后可抓拍实时底图'}
              onClick={() => setBgFetchTick((t) => t + 1)}
            >
              <RefreshCw size={13} className={bgLoading ? 'animate-spin' : undefined} /> 刷新画面
            </button>
          </div>
        </div>

        {/* Snapshot fetch error banner */}
        {bgError && (
          <div className="warn-banner" style={{ padding: '8px 12px' }}>
            <span style={{ fontSize: 12.5 }}>{bgError}</span>
            <div className="row" style={{ gap: 6 }}>
              {stream.running && (
                <button
                  type="button"
                  className="btn-sm"
                  disabled={bgLoading}
                  onClick={() => setBgFetchTick((t) => t + 1)}
                >
                  <RefreshCw size={12} /> 重试抓图
                </button>
              )}
              <button
                type="button"
                className="btn-sm"
                onClick={() => fileInputRef.current?.click()}
              >
                <ImagePlus size={12} /> 上传本地参考帧
              </button>
            </div>
          </div>
        )}

        {/* Main 2-column workspace: Canvas + Drawn Rules List */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'minmax(0, 1fr) 232px',
            gap: 12,
            alignItems: 'start',
          }}
        >
          {/* Canvas container */}
          <div style={{ position: 'relative', minWidth: 0 }}>
            <canvas
              ref={canvasRef}
              width={CANVAS_W}
              height={CANVAS_H}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={() => {
                setCursorCanvas(null)
                if (!dragRef.current) {
                  setHoverVertex(null)
                  setSnapCloseStart(false)
                }
              }}
              onClick={handleCanvasClick}
              onDoubleClick={handleCanvasDoubleClick}
              style={{
                width: '100%',
                height: 'auto',
                borderRadius: 10,
                cursor: canvasCursor,
                border: '1px solid var(--sep-strong)',
                display: 'block',
                touchAction: 'none',
                opacity: saving ? 0.65 : 1,
              }}
            />
            {bgLoading && (
              <div
                style={{
                  position: 'absolute',
                  top: 10,
                  right: 10,
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '5px 10px',
                  borderRadius: 999,
                  background: 'rgba(15, 23, 42, 0.82)',
                  color: '#f8fafc',
                  fontSize: 12,
                  pointerEvents: 'none',
                }}
              >
                <LoaderCircle size={13} className="animate-spin" />
                抓拍实时底图中…
              </div>
            )}
          </div>

          {/* Drawn Rules List */}
          <div
            style={{
              border: '1px solid var(--sep)',
              borderRadius: 10,
              background: 'var(--surface-2)',
              padding: 10,
              display: 'grid',
              gap: 8,
            }}
          >
            <div className="row-between">
              <strong style={{ fontSize: 12.5 }}>已绘制规则</strong>
              <Badge tone="neutral">{totalRulesCount} 项</Badge>
            </div>

            {totalRulesCount === 0 && state.roi.length === 0 && state.draftExclude.length === 0 && !state.tripwire ? (
              <small style={{ padding: '12px 4px', textAlign: 'center' }}>
                暂无规则，请在左侧画布点击绘制检测区、屏蔽区或越界拌线
              </small>
            ) : (
              <div className="stack-sm" style={{ gap: 6, maxHeight: 360, overflowY: 'auto' }}>
                {/* ROI item */}
                {state.roi.length > 0 && (
                  <div
                    className="row-between"
                    style={{
                      padding: '6px 8px',
                      borderRadius: 8,
                      background: hoverRule?.kind === 'roi' ? 'var(--accent-soft)' : 'var(--surface)',
                      border: `1px solid ${state.roi.length < 3 ? 'var(--warn-dot)' : 'var(--sep)'}`,
                      fontSize: 12,
                    }}
                    onMouseEnter={() => setHoverRule({ kind: 'roi' })}
                    onMouseLeave={() => setHoverRule(null)}
                  >
                    <div className="row" style={{ gap: 6, minWidth: 0 }}>
                      <span
                        style={{
                          width: 8,
                          height: 8,
                          borderRadius: '50%',
                          background: '#10b981',
                          flexShrink: 0,
                        }}
                      />
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 500 }}>检测区 ROI</div>
                        <small style={{ fontSize: 11 }}>
                          {state.roi.length >= 3
                            ? `${state.roi.length} 个顶点`
                            : `未完成 (${state.roi.length}/3点)`}
                        </small>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="icon-btn btn-sm danger-ghost"
                      title="删除检测区 ROI"
                      disabled={saving}
                      onClick={() => commitState((prev) => ({ ...prev, roi: [] }))}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                )}

                {/* Exclude items */}
                {state.excludes.map((poly, idx) => (
                  <div
                    key={`ex-${idx}`}
                    className="row-between"
                    style={{
                      padding: '6px 8px',
                      borderRadius: 8,
                      background:
                        hoverRule?.kind === 'exclude' && hoverRule.polyIdx === idx
                          ? 'var(--danger-soft)'
                          : 'var(--surface)',
                      border: '1px solid var(--sep)',
                      fontSize: 12,
                    }}
                    onMouseEnter={() => setHoverRule({ kind: 'exclude', polyIdx: idx })}
                    onMouseLeave={() => setHoverRule(null)}
                  >
                    <div className="row" style={{ gap: 6, minWidth: 0 }}>
                      <span
                        style={{
                          width: 8,
                          height: 8,
                          borderRadius: '50%',
                          background: '#ef4444',
                          flexShrink: 0,
                        }}
                      />
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 500 }}>屏蔽区 #{idx + 1}</div>
                        <small style={{ fontSize: 11 }}>{poly.length} 个顶点</small>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="icon-btn btn-sm danger-ghost"
                      title={`删除屏蔽区 #${idx + 1}`}
                      disabled={saving}
                      onClick={() =>
                        commitState((prev) => ({
                          ...prev,
                          excludes: prev.excludes.filter((_, i) => i !== idx),
                        }))
                      }
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                ))}

                {/* Draft exclude item */}
                {state.draftExclude.length > 0 && (
                  <div
                    className="row-between"
                    style={{
                      padding: '6px 8px',
                      borderRadius: 8,
                      background: 'var(--surface)',
                      border: '1px dashed #f97316',
                      fontSize: 12,
                    }}
                    onMouseEnter={() => setHoverRule({ kind: 'draftExclude' })}
                    onMouseLeave={() => setHoverRule(null)}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontWeight: 500, color: '#ea580c' }}>绘制中屏蔽区</div>
                      <small style={{ fontSize: 11 }}>
                        {state.draftExclude.length >= 3
                          ? `${state.draftExclude.length}点 · 可点击闭合`
                          : `${state.draftExclude.length}/3点`}
                      </small>
                    </div>
                    <div className="row" style={{ gap: 2 }}>
                      {state.draftExclude.length >= 3 && (
                        <button
                          type="button"
                          className="icon-btn btn-sm"
                          title="闭合此屏蔽区"
                          disabled={saving}
                          onClick={finishExclude}
                        >
                          <Check size={13} />
                        </button>
                      )}
                      <button
                        type="button"
                        className="icon-btn btn-sm danger-ghost"
                        title="放弃绘制中屏蔽区"
                        disabled={saving}
                        onClick={() => commitState((prev) => ({ ...prev, draftExclude: [] }))}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </div>
                )}

                {/* Tripwire item */}
                {state.tripwire && state.tripwire.points.length > 0 && (
                  <div
                    className="row-between"
                    style={{
                      padding: '6px 8px',
                      borderRadius: 8,
                      background: hoverRule?.kind === 'tripwire' ? 'var(--warn-soft)' : 'var(--surface)',
                      border: `1px solid ${state.tripwire.points.length < 2 ? 'var(--warn-dot)' : 'var(--sep)'}`,
                      fontSize: 12,
                    }}
                    onMouseEnter={() => setHoverRule({ kind: 'tripwire' })}
                    onMouseLeave={() => setHoverRule(null)}
                  >
                    <div className="row" style={{ gap: 6, minWidth: 0 }}>
                      <span
                        style={{
                          width: 8,
                          height: 8,
                          borderRadius: '50%',
                          background: '#f59e0b',
                          flexShrink: 0,
                        }}
                      />
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 500 }}>越界拌线</div>
                        <small style={{ fontSize: 11 }}>
                          {state.tripwire.points.length === 2
                            ? dirLabel(state.tripwire.direction ?? tripDir)
                            : '未完成 (1/2点)'}
                        </small>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="icon-btn btn-sm danger-ghost"
                      title="删除越界拌线"
                      disabled={saving}
                      onClick={() => commitState((prev) => ({ ...prev, tripwire: null }))}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </Modal>
  )
}
