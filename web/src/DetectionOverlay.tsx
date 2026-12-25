import { useEffect, useRef } from 'react'
import type { Detection } from './api'

export type TargetCategory = 'person' | 'alert' | 'object'

export type TrackedDetection = Detection & {
  boxKey: string
  category: TargetCategory
  displayLabel: string
  rawLabel: string
  color: string
  widthPx: number
  heightPx: number
  areaPct: number
  centerX: number
  centerY: number
  speedPxS?: number
}

export type OverlayOptions = {
  showBoxes: boolean
  showScore: boolean
  showTrackDwell: boolean
  showSizeArea: boolean
  showCoords: boolean
  filterCategory: 'all' | 'person' | 'object'
}

export const DEFAULT_OVERLAY_OPTIONS: OverlayOptions = {
  showBoxes: true,
  showScore: true,
  showTrackDwell: true,
  showSizeArea: true,
  showCoords: false,
  filterCategory: 'all',
}

const PERSON_LABELS = new Set([
  'person',
  'human',
  'pedestrian',
  'worker',
  'people',
  'man',
  'woman',
  'child',
  'helmet_ok',
  'vest_ok',
])

const ALERT_LABELS = new Set([
  'no_helmet',
  'no_vest',
  'fire',
  'smoke',
  'defect',
  'scratch',
  'surface_anomaly',
])

const LABEL_ZH: Record<string, string> = {
  person: '人体',
  human: '人体',
  pedestrian: '行人',
  worker: '作业人员',
  helmet_ok: '佩戴安全帽',
  no_helmet: '未戴安全帽',
  vest_ok: '穿反光衣',
  no_vest: '未穿反光衣',
  car: '汽车',
  bus: '公交车',
  truck: '货车',
  bicycle: '自行车',
  motorcycle: '摩托车',
  train: '列车',
  traffic_light: '信号灯',
  'traffic light': '信号灯',
  'stop sign': '停车标志',
  bottle: '瓶装物',
  cup: '杯子',
  bowl: '容器',
  chair: '座椅',
  bench: '长椅',
  backpack: '背包',
  handbag: '手提包',
  suitcase: '行李箱',
  umbrella: '雨伞',
  'cell phone': '手机',
  laptop: '笔记本',
  keyboard: '键盘',
  mouse: '鼠标',
  tv: '显示器',
  book: '书本',
  clock: '时钟',
  dog: '犬类',
  cat: '猫',
  bird: '鸟类',
  fire: '明火',
  smoke: '烟雾',
  scratch: '划痕缺陷',
  surface_anomaly: '表面异常',
  defect: '缺陷',
}

const OBJECT_PALETTE = ['#3b82f6', '#f59e0b', '#8b5cf6', '#06b6d4', '#ec4899', '#14b8a6']

export function classifyDetection(label?: string): TargetCategory {
  const low = (label ?? '').trim().toLowerCase()
  if (ALERT_LABELS.has(low) || low.startsWith('no_')) return 'alert'
  if (PERSON_LABELS.has(low) || low.includes('person') || low.includes('worker')) return 'person'
  return 'object'
}

export function localizeLabel(label?: string): string {
  const raw = (label ?? 'target').trim()
  const low = raw.toLowerCase()
  return LABEL_ZH[low] ?? raw
}

export function categoryBadgeText(cat: TargetCategory): string {
  if (cat === 'person') return '人体'
  if (cat === 'alert') return '告警'
  return '物体'
}

export function colorForDetection(label?: string, category?: TargetCategory): string {
  const cat = category ?? classifyDetection(label)
  if (cat === 'person') return '#10b981'
  if (cat === 'alert') return '#ef4444'
  const raw = label ?? 'object'
  let sum = 0
  for (let i = 0; i < raw.length; i++) sum += raw.charCodeAt(i)
  return OBJECT_PALETTE[sum % OBJECT_PALETTE.length]
}

export function resolveSampleVideoUrl(url: string): string {
  if (url.startsWith('sample://')) {
    return `/samples/${url.slice('sample://'.length)}?v=h264`
  }
  return url
}

export function enrichDetections(
  detections: Detection[],
  frameWidth: number,
  frameHeight: number,
): TrackedDetection[] {
  const totalArea = Math.max(1, frameWidth * frameHeight)
  return detections
    .filter((d) => Array.isArray(d.box) && d.box.length >= 4)
    .map((d, idx) => {
      const [x1, y1, x2, y2] = d.box!
      const widthPx = Math.max(1, Math.round(x2 - x1))
      const heightPx = Math.max(1, Math.round(y2 - y1))
      const areaPct = Math.min(100, Math.max(0.1, ((widthPx * heightPx) / totalArea) * 100))
      const centerX = Math.round((x1 + x2) * 0.5)
      const centerY = Math.round((y1 + y2) * 0.5)
      const rawLabel = d.label ?? 'target'
      const category = classifyDetection(rawLabel)
      const displayLabel = localizeLabel(rawLabel)
      const color = colorForDetection(rawLabel, category)
      const boxKey = d.track_id !== undefined ? `t-${d.track_id}-${rawLabel}` : `d-${idx}-${rawLabel}`
      return {
        ...d,
        boxKey,
        category,
        displayLabel,
        rawLabel,
        color,
        widthPx,
        heightPx,
        areaPct,
        centerX,
        centerY,
      }
    })
}

export function filterTrackedDetections(
  detections: TrackedDetection[],
  filterCategory: OverlayOptions['filterCategory'],
): TrackedDetection[] {
  if (filterCategory === 'all') return detections
  if (filterCategory === 'person') {
    return detections.filter((d) => d.category === 'person' || d.category === 'alert')
  }
  return detections.filter((d) => d.category === 'object')
}

function iou(a: number[], b: number[]): number {
  const x1 = Math.max(a[0], b[0])
  const y1 = Math.max(a[1], b[1])
  const x2 = Math.min(a[2], b[2])
  const y2 = Math.min(a[3], b[3])
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  if (inter <= 0) return 0
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1])
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1])
  return inter / Math.max(1e-6, areaA + areaB - inter)
}

type TrackEntry = {
  box: number[]
  label: string
  firstSeen: number
  lastSeen: number
  cx: number
  cy: number
  speedPxS: number
}

/** Lightweight client-side IoU tracker for live HTML5 <video> inference */
export class ClientIoUTracker {
  private nextId = 1
  private tracks = new Map<number, TrackEntry>()
  private iouThreshold: number
  private maxAgeMs: number

  constructor(iouThreshold = 0.25, maxAgeMs = 2200) {
    this.iouThreshold = iouThreshold
    this.maxAgeMs = maxAgeMs
  }

  reset() {
    this.nextId = 1
    this.tracks.clear()
  }

  update(detections: Detection[], frameWidth: number, frameHeight: number, nowMs = performance.now()): TrackedDetection[] {
    for (const [tid, tr] of this.tracks.entries()) {
      if (nowMs - tr.lastSeen > this.maxAgeMs) this.tracks.delete(tid)
    }

    const ordered = [...detections]
      .filter((d) => Array.isArray(d.box) && d.box.length >= 4)
      .sort((a, b) => (b.score ?? 0) - (a.score ?? 0))

    const matched = new Set<number>()
    const enrichedBase: (Detection & { speedPxS?: number })[] = []

    for (const det of ordered) {
      const box = det.box!.slice(0, 4)
      const label = det.label ?? 'target'
      const cx = (box[0] + box[2]) * 0.5
      const cy = (box[1] + box[3]) * 0.5

      let bestTid: number | undefined
      let bestScore = this.iouThreshold

      if (det.track_id !== undefined && this.tracks.has(det.track_id) && !matched.has(det.track_id)) {
        bestTid = det.track_id
      } else {
        for (const [tid, tr] of this.tracks.entries()) {
          if (matched.has(tid) || tr.label !== label) continue
          const overlap = iou(box, tr.box)
          if (overlap > bestScore) {
            bestScore = overlap
            bestTid = tid
          }
        }
      }

      let speedPxS = 0
      let dwellSec = det.dwell_sec ?? 0

      if (bestTid === undefined) {
        bestTid = det.track_id ?? this.nextId++
        this.tracks.set(bestTid, {
          box,
          label,
          firstSeen: nowMs,
          lastSeen: nowMs,
          cx,
          cy,
          speedPxS: 0,
        })
      } else {
        const prev = this.tracks.get(bestTid)!
        const dtSec = Math.max(0.05, (nowMs - prev.lastSeen) / 1000)
        const dist = Math.hypot(cx - prev.cx, cy - prev.cy)
        const instantSpeed = dist / dtSec
        speedPxS = Math.round(prev.speedPxS * 0.55 + instantSpeed * 0.45)
        dwellSec = Number(((nowMs - prev.firstSeen) / 1000).toFixed(1))
        this.tracks.set(bestTid, {
          box,
          label,
          firstSeen: prev.firstSeen,
          lastSeen: nowMs,
          cx,
          cy,
          speedPxS,
        })
      }

      matched.add(bestTid)
      enrichedBase.push({
        ...det,
        track_id: bestTid,
        dwell_sec: dwellSec,
        speedPxS,
      })
    }

    const enriched = enrichDetections(enrichedBase, frameWidth, frameHeight)
    return enriched.map((item, i) => ({
      ...item,
      speedPxS: enrichedBase[i]?.speedPxS,
    }))
  }
}

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace('#', '')
  const num = parseInt(clean, 16)
  const r = (num >> 16) & 255
  const g = (num >> 8) & 255
  const b = num & 255
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  const radius = Math.min(r, w / 2, h / 2)
  ctx.beginPath()
  ctx.moveTo(x + radius, y)
  ctx.arcTo(x + w, y, x + w, y + h, radius)
  ctx.arcTo(x + w, y + h, x, y + h, radius)
  ctx.arcTo(x, y + h, x, y, radius)
  ctx.arcTo(x, y, x + w, y, radius)
  ctx.closePath()
}

export function DetectionOverlay({
  detections,
  frameWidth,
  frameHeight,
  options,
  roi,
  highlightedKey,
  compact = false,
}: {
  detections: TrackedDetection[]
  frameWidth: number
  frameHeight: number
  options: OverlayOptions
  roi?: number[][]
  highlightedKey?: string | null
  compact?: boolean
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const renderedBoxesRef = useRef<Map<string, [number, number, number, number]>>(new Map())

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const parent = canvas.parentElement
    if (!parent) return

    const visible = filterTrackedDetections(detections, options.filterCategory)
    const prevBoxes = renderedBoxesRef.current
    const startBoxes = new Map<string, [number, number, number, number]>()
    const maxJump = Math.hypot(frameWidth || 1, frameHeight || 1) * 0.35
    let needsAnim = false

    for (const det of visible) {
      if (!det.box || det.box.length < 4) continue
      const target: [number, number, number, number] = [det.box[0], det.box[1], det.box[2], det.box[3]]
      const prev = det.track_id !== undefined ? prevBoxes.get(det.boxKey) : undefined
      if (prev) {
        const pcx = (prev[0] + prev[2]) * 0.5
        const pcy = (prev[1] + prev[3]) * 0.5
        const tcx = (target[0] + target[2]) * 0.5
        const tcy = (target[1] + target[3]) * 0.5
        const dist = Math.hypot(tcx - pcx, tcy - pcy)
        if (dist > 1 && dist < maxJump) {
          startBoxes.set(det.boxKey, prev)
          needsAnim = true
          continue
        }
      }
      startBoxes.set(det.boxKey, target)
    }

    const animDurationMs = 140
    const animStart = performance.now()
    let rafId = 0

    const drawAt = (progress: number) => {
      const cw = parent.clientWidth
      const ch = parent.clientHeight
      if (cw <= 0 || ch <= 0) return

      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr)
        canvas.height = Math.round(ch * dpr)
      }
      const ctx = canvas.getContext('2d')
      if (!ctx) return

      ctx.save()
      ctx.scale(dpr, dpr)
      ctx.clearRect(0, 0, cw, ch)

      if (!options.showBoxes || frameWidth <= 0 || frameHeight <= 0) {
        renderedBoxesRef.current.clear()
        ctx.restore()
        return
      }

      // Compute exact object-fit: contain rendered rect
      const mediaRatio = frameWidth / frameHeight
      const boxRatio = cw / ch
      let dw = cw
      let dh = ch
      let dx = 0
      let dy = 0
      if (mediaRatio > boxRatio) {
        dw = cw
        dh = cw / mediaRatio
        dy = (ch - dh) / 2
      } else {
        dh = ch
        dw = ch * mediaRatio
        dx = (cw - dw) / 2
      }

      const sx = dw / frameWidth
      const sy = dh / frameHeight

      // Draw optional ROI region
      if (roi && roi.length >= 3) {
        ctx.save()
        ctx.beginPath()
        roi.forEach((pt, idx) => {
          if (pt.length < 2) return
          const px = dx + pt[0] * dw
          const py = dy + pt[1] * dh
          if (idx === 0) ctx.moveTo(px, py)
          else ctx.lineTo(px, py)
        })
        ctx.closePath()
        ctx.fillStyle = 'rgba(245, 158, 11, 0.12)'
        ctx.fill()
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.85)'
        ctx.lineWidth = 1.5
        ctx.setLineDash([6, 4])
        ctx.stroke()
        ctx.restore()
      }

      const eased = 1 - Math.pow(1 - Math.min(1, Math.max(0, progress)), 3)
      const nextRendered = new Map<string, [number, number, number, number]>()
      const fontMain = compact
        ? '600 10.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
        : '600 11.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'
      const fontSub = compact
        ? '500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace'
        : '500 10px ui-monospace, SFMono-Regular, Menlo, monospace'

      for (const det of visible) {
        if (!det.box || det.box.length < 4) continue
        const [tx1, ty1, tx2, ty2] = det.box
        const from = startBoxes.get(det.boxKey)
        const bx1 = from ? from[0] + (tx1 - from[0]) * eased : tx1
        const by1 = from ? from[1] + (ty1 - from[1]) * eased : ty1
        const bx2 = from ? from[2] + (tx2 - from[2]) * eased : tx2
        const by2 = from ? from[3] + (ty2 - from[3]) * eased : ty2
        nextRendered.set(det.boxKey, [bx1, by1, bx2, by2])

        const x = dx + bx1 * sx
        const y = dy + by1 * sy
        const w = Math.max(8, (bx2 - bx1) * sx)
        const h = Math.max(8, (by2 - by1) * sy)
        const isHot = Boolean(highlightedKey && det.boxKey === highlightedKey)
        const color = det.color

        // 1. Box fill & crisp outline
        ctx.fillStyle = hexToRgba(color, isHot ? 0.24 : 0.1)
        ctx.fillRect(x, y, w, h)

        ctx.strokeStyle = color
        ctx.lineWidth = isHot ? 3 : compact ? 1.75 : 2
        ctx.strokeRect(x, y, w, h)

        // 2. Corner L-brackets for visual precision
        const tick = Math.max(6, Math.min(16, Math.min(w, h) * 0.24))
        ctx.lineWidth = isHot ? 3.5 : compact ? 2.5 : 3
        ctx.beginPath()
        // Top-left
        ctx.moveTo(x, y + tick)
        ctx.lineTo(x, y)
        ctx.lineTo(x + tick, y)
        // Top-right
        ctx.moveTo(x + w - tick, y)
        ctx.lineTo(x + w, y)
        ctx.lineTo(x + w, y + tick)
        // Bottom-left
        ctx.moveTo(x, y + h - tick)
        ctx.lineTo(x, y + h)
        ctx.lineTo(x + tick, y + h)
        // Bottom-right
        ctx.moveTo(x + w - tick, y + h)
        ctx.lineTo(x + w, y + h)
        ctx.lineTo(x + w, y + h - tick)
        ctx.stroke()

        // 3. Build Primary Header Label
        const mainParts: string[] = []
        const catTag = categoryBadgeText(det.category)
        if (det.displayLabel === catTag) {
          mainParts.push(catTag)
        } else {
          mainParts.push(`${catTag}·${det.displayLabel}`)
        }
        if (options.showTrackDwell && det.track_id !== undefined) {
          mainParts.push(`#${det.track_id}`)
        }
        if (options.showScore && det.score !== undefined) {
          mainParts.push(`${(det.score * 100).toFixed(1)}%`)
        }
        const primaryText = mainParts.join(' ')

        // 4. Build Secondary Metrics Strip
        const metricParts: string[] = []
        if (options.showSizeArea) {
          metricParts.push(`${det.widthPx}×${det.heightPx}px`)
          if (!compact) metricParts.push(`${det.areaPct.toFixed(1)}%`)
        }
        if (options.showTrackDwell && det.dwell_sec !== undefined && det.dwell_sec > 0) {
          metricParts.push(`${det.dwell_sec.toFixed(1)}s`)
        }
        if (options.showCoords) {
          metricParts.push(`(${det.centerX},${det.centerY})`)
          if (det.speedPxS !== undefined && det.speedPxS > 2) {
            metricParts.push(`${det.speedPxS}px/s`)
          }
        }
        const secondaryText = metricParts.join(' · ')

        // Draw Primary Pill
        ctx.font = fontMain
        const padX = compact ? 5 : 7
        const pillH = compact ? 18 : 20
        const primaryW = Math.ceil(ctx.measureText(primaryText).width + padX * 2)
        const clampedX = Math.max(dx + 2, Math.min(dx + dw - primaryW - 2, x))
        const placeAbove = y - pillH - 3 >= dy + 2
        const pillY = placeAbove ? y - pillH - 3 : Math.min(dy + dh - pillH - 2, y + 3)

        drawRoundedRect(ctx, clampedX, pillY, primaryW, pillH, 4)
        ctx.fillStyle = isHot ? color : hexToRgba(color, 0.92)
        ctx.fill()

        ctx.fillStyle = '#ffffff'
        ctx.textBaseline = 'middle'
        ctx.fillText(primaryText, clampedX + padX, pillY + pillH / 2 + 0.5)

        // Draw Secondary Data Pill (right below box or inside bottom edge)
        if (secondaryText && (!compact || isHot || visible.length <= 6)) {
          ctx.font = fontSub
          const subPadX = compact ? 4 : 6
          const subH = compact ? 15 : 17
          const subW = Math.ceil(ctx.measureText(secondaryText).width + subPadX * 2)
          const subX = Math.max(dx + 2, Math.min(dx + dw - subW - 2, x))
          const canPlaceBelow = y + h + subH + 3 <= dy + dh - 2
          const subY = canPlaceBelow
            ? y + h + 3
            : Math.max(pillY + pillH + 2, y + h - subH - 3)

          drawRoundedRect(ctx, subX, subY, subW, subH, 4)
          ctx.fillStyle = 'rgba(11, 15, 25, 0.82)'
          ctx.fill()
          ctx.strokeStyle = hexToRgba(color, 0.65)
          ctx.lineWidth = 1
          ctx.stroke()

          ctx.fillStyle = '#e2e8f0'
          ctx.textBaseline = 'middle'
          ctx.fillText(secondaryText, subX + subPadX, subY + subH / 2 + 0.5)
        }
      }

      renderedBoxesRef.current = nextRendered
      ctx.restore()
    }

    const step = (now: number) => {
      rafId = 0
      const p = (now - animStart) / animDurationMs
      drawAt(p)
      if (p < 1) {
        rafId = requestAnimationFrame(step)
      }
    }

    if (needsAnim && options.showBoxes) {
      rafId = requestAnimationFrame(step)
    } else {
      drawAt(1)
    }

    const ro = new ResizeObserver(() => {
      if (!rafId) drawAt(1)
    })
    ro.observe(parent)
    return () => {
      if (rafId) cancelAnimationFrame(rafId)
      ro.disconnect()
    }
  }, [detections, frameWidth, frameHeight, options, roi, highlightedKey, compact])

  return <canvas ref={canvasRef} className="detection-overlay-canvas" aria-hidden="true" />
}

export function OverlayControls({
  options,
  onChange,
  compact = false,
}: {
  options: OverlayOptions
  onChange: (next: OverlayOptions) => void
  compact?: boolean
}) {
  const toggle = (key: 'showBoxes' | 'showScore' | 'showTrackDwell' | 'showSizeArea' | 'showCoords') =>
    onChange({ ...options, [key]: !options[key] })

  return (
    <div className="overlay-controls">
      <div className="overlay-chip-group" role="group" aria-label="目标筛选">
        {(
          [
            ['all', '全部'],
            ['person', '仅人体'],
            ['object', '仅物体'],
          ] as const
        ).map(([val, label]) => (
          <button
            key={val}
            type="button"
            className={`overlay-chip ${options.filterCategory === val ? 'active' : ''}`}
            onClick={() => onChange({ ...options, filterCategory: val })}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="overlay-chip-group" role="group" aria-label="框上数据展示">
        <button
          type="button"
          className={`overlay-chip ${options.showBoxes ? 'active' : ''}`}
          onClick={() => toggle('showBoxes')}
        >
          目标框
        </button>
        <button
          type="button"
          className={`overlay-chip ${options.showScore ? 'active' : ''}`}
          disabled={!options.showBoxes}
          onClick={() => toggle('showScore')}
        >
          置信度
        </button>
        <button
          type="button"
          className={`overlay-chip ${options.showTrackDwell ? 'active' : ''}`}
          disabled={!options.showBoxes}
          onClick={() => toggle('showTrackDwell')}
        >
          ID/停留
        </button>
        <button
          type="button"
          className={`overlay-chip ${options.showSizeArea ? 'active' : ''}`}
          disabled={!options.showBoxes}
          onClick={() => toggle('showSizeArea')}
        >
          尺寸/占比
        </button>
        {!compact && (
          <button
            type="button"
            className={`overlay-chip ${options.showCoords ? 'active' : ''}`}
            disabled={!options.showBoxes}
            onClick={() => toggle('showCoords')}
          >
            坐标/速度
          </button>
        )}
      </div>
    </div>
  )
}

export function TargetInspectorList({
  detections,
  highlightedKey,
  onHighlight,
  emptyText = '当前帧未检出目标',
}: {
  detections: TrackedDetection[]
  highlightedKey?: string | null
  onHighlight?: (key: string | null) => void
  emptyText?: string
}) {
  if (!detections.length) {
    return <small>{emptyText}</small>
  }

  return (
    <div className="target-list">
      {detections.map((d) => {
        const pct = ((d.score ?? 0) * 100).toFixed(1)
        const isHot = highlightedKey === d.boxKey
        return (
          <div
            key={d.boxKey}
            className={`target-row ${isHot ? 'active' : ''}`}
            onMouseEnter={() => onHighlight?.(d.boxKey)}
            onMouseLeave={() => onHighlight?.(null)}
          >
            <span className="target-dot" style={{ background: d.color }} />
            <div className="target-main">
              <div className="row" style={{ gap: 6 }}>
                <strong>
                  {d.displayLabel}
                  {d.track_id !== undefined ? ` #${d.track_id}` : ''}
                </strong>
                <span className={`target-cat cat-${d.category}`}>
                  {categoryBadgeText(d.category)}
                </span>
              </div>
              <small className="mono">
                {d.widthPx}×{d.heightPx}px · 占比 {d.areaPct.toFixed(1)}%
                {d.dwell_sec !== undefined && d.dwell_sec > 0 ? ` · 停留 ${d.dwell_sec.toFixed(1)}s` : ''}
                {d.speedPxS !== undefined && d.speedPxS > 2 ? ` · ${d.speedPxS}px/s` : ''}
              </small>
            </div>
            <div className="target-score">
              <span className="mono">{pct}%</span>
              <div className="meter" style={{ width: 52 }}>
                <div
                  className="meter-fill"
                  style={{ width: `${Math.min(100, Math.max(0, Number(pct)))}%`, background: d.color }}
                />
              </div>
            </div>
          </div>
        )
      })}
    </div>
  )
}
