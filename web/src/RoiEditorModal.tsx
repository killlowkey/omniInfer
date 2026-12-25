import { useEffect, useRef, useState } from 'react'
import { Check, Eraser, GitCommitHorizontal, Pentagon, ShieldOff, Undo2 } from 'lucide-react'
import { request, type Stream, type StreamSnapshot, type StreamTripwire } from './api'
import { Modal } from './ui'

type DrawTool = 'roi' | 'exclude' | 'tripwire'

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
  const [tool, setTool] = useState<DrawTool>('roi')
  const [roi, setRoi] = useState<number[][]>(stream.roi ?? [])
  const [excludes, setExcludes] = useState<number[][][]>(stream.exclude_rois ?? [])
  const [draftExclude, setDraftExclude] = useState<number[][]>([])
  const [tripwire, setTripwire] = useState<StreamTripwire | null>(stream.tripwire ?? null)
  const [tripDir, setTripDir] = useState<'both' | 'a_to_b' | 'b_to_a'>(
    stream.tripwire?.direction ?? 'both',
  )
  const [bgImg, setBgImg] = useState<HTMLImageElement | null>(null)
  const [saving, setSaving] = useState(false)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  // Try loading live snapshot as background canvas
  useEffect(() => {
    let alive = true
    if (!stream.running) return
    request<StreamSnapshot>(
      `streams/${encodeURIComponent(stream.id)}/snapshot?include_image=1&max_width=960`,
    )
      .then((snap) => {
        if (!alive || !snap.image) return
        const img = new Image()
        img.onload = () => {
          if (alive) setBgImg(img)
        }
        img.src = snap.image.startsWith('data:') ? snap.image : `data:image/jpeg;base64,${snap.image}`
      })
      .catch(() => {})
    return () => {
      alive = false
    }
  }, [stream.id, stream.running])

  // Render canvas
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const W = canvas.width
    const H = canvas.height

    ctx.clearRect(0, 0, W, H)
    if (bgImg) {
      ctx.drawImage(bgImg, 0, 0, W, H)
    } else {
      ctx.fillStyle = '#0f172a'
      ctx.fillRect(0, 0, W, H)
      ctx.strokeStyle = 'rgba(148,163,184,0.16)'
      ctx.lineWidth = 1
      for (let x = 0; x <= W; x += 48) {
        ctx.beginPath()
        ctx.moveTo(x, 0)
        ctx.lineTo(x, H)
        ctx.stroke()
      }
      for (let y = 0; y <= H; y += 48) {
        ctx.beginPath()
        ctx.moveTo(0, y)
        ctx.lineTo(W, y)
        ctx.stroke()
      }
      ctx.fillStyle = 'rgba(226,232,240,0.55)'
      ctx.font = '13px sans-serif'
      ctx.fillText('点击画面标定归一化区域（启动视频流后可自动叠加实时画面背景）', 18, 28)
    }

    const drawPoly = (
      pts: number[][],
      stroke: string,
      fill: string,
      label?: string,
      close = true,
    ) => {
      if (pts.length === 0) return
      ctx.beginPath()
      pts.forEach(([nx, ny], i) => {
        const x = nx * W
        const y = ny * H
        if (i === 0) ctx.moveTo(x, y)
        else ctx.lineTo(x, y)
      })
      if (close && pts.length >= 3) {
        ctx.closePath()
        ctx.fillStyle = fill
        ctx.fill()
      }
      ctx.strokeStyle = stroke
      ctx.lineWidth = 2.2
      ctx.stroke()
      pts.forEach(([nx, ny], idx) => {
        ctx.beginPath()
        ctx.arc(nx * W, ny * H, 4.5, 0, Math.PI * 2)
        ctx.fillStyle = stroke
        ctx.fill()
        ctx.strokeStyle = '#ffffff'
        ctx.lineWidth = 1.5
        ctx.stroke()
        if (idx === 0 && label) {
          ctx.fillStyle = stroke
          ctx.font = 'bold 12px sans-serif'
          ctx.fillText(label, nx * W + 8, ny * H - 6)
        }
      })
    }

    // 1. ROI polygon (green)
    drawPoly(roi, '#10b981', 'rgba(16, 185, 129, 0.22)', '检测区 ROI')

    // 2. Saved exclude polygons (red)
    excludes.forEach((poly, i) => {
      drawPoly(poly, '#ef4444', 'rgba(239, 68, 68, 0.26)', `屏蔽区 #${i + 1}`)
    })
    if (draftExclude.length > 0) {
      drawPoly(draftExclude, '#f97316', 'rgba(249, 115, 22, 0.2)', '绘制中屏蔽区', false)
    }

    // 3. Tripwire (amber)
    if (tripwire && tripwire.points.length > 0) {
      const pts = tripwire.points
      ctx.beginPath()
      ctx.moveTo(pts[0][0] * W, pts[0][1] * H)
      if (pts.length >= 2) {
        ctx.lineTo(pts[1][0] * W, pts[1][1] * H)
      }
      ctx.strokeStyle = '#f59e0b'
      ctx.lineWidth = 3
      ctx.stroke()
      pts.forEach(([nx, ny], i) => {
        ctx.beginPath()
        ctx.arc(nx * W, ny * H, 5.5, 0, Math.PI * 2)
        ctx.fillStyle = '#f59e0b'
        ctx.fill()
        ctx.fillStyle = '#fff'
        ctx.font = 'bold 12px sans-serif'
        ctx.fillText(i === 0 ? 'A' : 'B', nx * W + 8, ny * H - 6)
      })
    }
  }, [bgImg, roi, excludes, draftExclude, tripwire])

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    const nx = Number(Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)).toFixed(4))
    const ny = Number(Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)).toFixed(4))

    if (tool === 'roi') {
      setRoi((prev) => [...prev, [nx, ny]])
    } else if (tool === 'exclude') {
      setDraftExclude((prev) => [...prev, [nx, ny]])
    } else {
      setTripwire((prev) => {
        if (!prev || prev.points.length >= 2) {
          return { points: [[nx, ny]], direction: tripDir }
        }
        return { points: [prev.points[0], [nx, ny]], direction: tripDir }
      })
    }
  }

  const finishExclude = () => {
    if (draftExclude.length >= 3) {
      setExcludes((prev) => [...prev, draftExclude])
      setDraftExclude([])
    }
  }

  const undoPoint = () => {
    if (tool === 'roi') setRoi((prev) => prev.slice(0, -1))
    else if (tool === 'exclude') {
      if (draftExclude.length > 0) setDraftExclude((prev) => prev.slice(0, -1))
      else setExcludes((prev) => prev.slice(0, -1))
    } else {
      setTripwire(null)
    }
  }

  const clearCurrent = () => {
    if (tool === 'roi') setRoi([])
    else if (tool === 'exclude') {
      setDraftExclude([])
      setExcludes([])
    } else {
      setTripwire(null)
    }
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      const finalExcludes =
        draftExclude.length >= 3 ? [...excludes, draftExclude] : excludes
      const finalTripwire =
        tripwire && tripwire.points.length === 2
          ? { points: tripwire.points, direction: tripDir }
          : null
      await onSave({
        roi: roi.length >= 3 ? roi : null,
        exclude_rois: finalExcludes,
        tripwire: finalTripwire,
      })
      onClose()
    } finally {
      setSaving(false)
    }
  }

  return (
    <Modal title={`区域与规则画板 · ${stream.name}`} close={onClose}>
      <div className="stack" style={{ gap: 12 }}>
        <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="tabs" role="tablist">
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tool === 'roi'}
              onClick={() => setTool('roi')}
            >
              <Pentagon size={14} /> 检测区 ROI ({roi.length}点)
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tool === 'exclude'}
              onClick={() => setTool('exclude')}
            >
              <ShieldOff size={14} /> 屏蔽区 ({excludes.length}个)
            </button>
            <button
              type="button"
              role="tab"
              className="tab-btn"
              aria-selected={tool === 'tripwire'}
              onClick={() => setTool('tripwire')}
            >
              <GitCommitHorizontal size={14} /> 越界拌线
            </button>
          </div>

          <div className="row" style={{ gap: 6 }}>
            {tool === 'exclude' && draftExclude.length >= 3 && (
              <button type="button" className="primary btn-sm" onClick={finishExclude}>
                <Check size={13} /> 闭合当前屏蔽区
              </button>
            )}
            <button type="button" className="ghost btn-sm" onClick={undoPoint}>
              <Undo2 size={13} /> 撤销
            </button>
            <button type="button" className="ghost btn-sm" onClick={clearCurrent}>
              <Eraser size={13} /> 清空本类
            </button>
          </div>
        </div>

        {tool === 'tripwire' && (
          <div className="row" style={{ gap: 8, fontSize: 12.5 }}>
            <span>越界方向：</span>
            <select
              value={tripDir}
              onChange={(e) => {
                const d = e.target.value as 'both' | 'a_to_b' | 'b_to_a'
                setTripDir(d)
                setTripwire((prev) => (prev ? { ...prev, direction: d } : null))
              }}
            >
              <option value="both">双向越界触发</option>
              <option value="a_to_b">仅正向 (A→B)</option>
              <option value="b_to_a">仅反向 (B→A)</option>
            </select>
            <span className="muted">在画面点击 A、B 两点画线</span>
          </div>
        )}

        <canvas
          ref={canvasRef}
          width={760}
          height={428}
          onClick={handleCanvasClick}
          style={{
            width: '100%',
            height: 'auto',
            borderRadius: 10,
            cursor: 'crosshair',
            border: '1px solid var(--line)',
            display: 'block',
          }}
        />

        <div className="row-between" style={{ fontSize: 12 }}>
          <span className="muted">
            绿色=仅检测区域内目标 · 红色=屏蔽树影/反光干扰区 · 黄色=越界触发线
            {stream.running ? '（保存时将自动重启该路流生效）' : ''}
          </span>
          <div className="row" style={{ gap: 8 }}>
            <button type="button" className="ghost btn-sm" onClick={onClose}>
              取消
            </button>
            <button
              type="button"
              className="primary btn-sm"
              disabled={saving}
              onClick={handleSave}
            >
              {saving ? '保存中…' : '保存区域规则'}
            </button>
          </div>
        </div>
      </div>
    </Modal>
  )
}
