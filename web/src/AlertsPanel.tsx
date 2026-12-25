import { useCallback, useEffect, useState } from 'react'
import {
  CheckCircle2,
  Eye,
  Filter,
  Image as ImageIcon,
  Layers,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  X,
  XCircle,
} from 'lucide-react'
import {
  batchTriageAlerts,
  fetchEvidenceUrl,
  getAlertStats,
  listAlerts,
  searchAlertsSemantic,
  triageAlert,
  type AlertRecord,
  type AlertStats,
} from './api'
import { localizeLabel } from './DetectionOverlay'
import { Pagination } from './Pagination'
import { Badge, Drawer, Empty, relativeTime, time, useConsole } from './ui'

export function EvidenceImg({
  src,
  alt,
  className,
  style,
}: {
  src?: string
  alt: string
  className?: string
  style?: React.CSSProperties
}) {
  const [blobUrl, setBlobUrl] = useState<string>()
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!src) {
      setBlobUrl(undefined)
      setFailed(false)
      return
    }
    const ctrl = new AbortController()
    setFailed(false)
    fetchEvidenceUrl(src, ctrl.signal)
      .then((u) => {
        if (!ctrl.signal.aborted) setBlobUrl(u)
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setFailed(true)
      })
    return () => ctrl.abort()
  }, [src])

  if (!src || failed) {
    return (
      <div
        className={className}
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          background: 'var(--bg-subtle, rgba(148,163,184,0.12))',
          color: 'var(--muted)',
          fontSize: 12,
          gap: 6,
          ...style,
        }}
      >
        <ImageIcon size={16} />
        <span>无抓拍图</span>
      </div>
    )
  }

  if (!blobUrl) {
    return (
      <div
        className={className}
        style={{
          background: 'var(--bg-subtle, rgba(148,163,184,0.12))',
          ...style,
        }}
      />
    )
  }

  return <img src={blobUrl} alt={alt} className={className} style={style} />
}

const TRIAGE_BADGE: Record<
  AlertRecord['triage_result'],
  { label: string; tone: 'danger' | 'success' | 'warning' | 'info' | 'neutral' }
> = {
  confirmed: { label: 'VLM 确认真警', tone: 'danger' },
  filtered: { label: 'VLM 拦截误报', tone: 'success' },
  direct_confirmed: { label: '高置信直出', tone: 'warning' },
  rule_filtered: { label: '规则过滤', tone: 'neutral' },
  screened: { label: '小模型初筛', tone: 'info' },
}

const ROUTE_LABEL: Record<string, string> = {
  small_only: '只小模型直出',
  large_only: '纯大模型巡检',
  always_vlm: '全量 VLM 复核',
  gray_zone_vlm: '灰区 VLM 复核',
  gray_zone_direct: '高置信直出',
  gray_zone_drop: '低分规则过滤',
  label_vlm: '指定类别复核',
  label_direct: '非复核类直出',
}

const MODE_LABEL: Record<string, string> = {
  small_only: '只小模型',
  hybrid: '大小模型协同',
  large_only: '只大模型',
}

const DECISION_LABEL: Record<string, string> = {
  vlm_veto: '一票否决',
  vlm_enhance: '语义增强',
  consensus: '联合置信度',
}

const STATUS_BADGE: Record<
  AlertRecord['status'],
  { label: string; tone: 'danger' | 'success' | 'warning' | 'info' | 'neutral' }
> = {
  pending: { label: '待人工处置', tone: 'warning' },
  confirmed: { label: '人工确认真警', tone: 'danger' },
  false_positive: { label: '人工标为误报', tone: 'success' },
  ignored: { label: '已忽略', tone: 'neutral' },
  auto_filtered: { label: '自动拦截归档', tone: 'info' },
}

export default function AlertsPanel() {
  const { data, notice, navigate } = useConsole()
  const [items, setItems] = useState<AlertRecord[]>([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [pageSize, setPageSize] = useState(12)
  const [loading, setLoading] = useState(true)
  const [stats, setStats] = useState<AlertStats>()

  const [statusFilter, setStatusFilter] = useState<string>('')
  const [triageFilter, setTriageFilter] = useState<string>('')
  const [streamFilter, setStreamFilter] = useState<string>('')

  // Semantic search ("以文搜告警")
  const [searchInput, setSearchInput] = useState('')
  const [semanticActive, setSemanticActive] = useState(false)
  const [searching, setSearching] = useState(false)

  // Detail drawer & triage form
  const [selected, setSelected] = useState<AlertRecord | null>(null)
  const [evidenceTab, setEvidenceTab] = useState<'full' | 'annotated' | 'strip' | 'crops'>('full')
  const [correctedLabel, setCorrectedLabel] = useState('')
  const [note, setNote] = useState('')
  const [addMemory, setAddMemory] = useState(true)
  const [submitting, setSubmitting] = useState(false)

  // Batch selection
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set())

  const loadData = useCallback(async () => {
    setLoading(true)
    try {
      const [listRes, statsRes] = await Promise.all([
        listAlerts({
          status: statusFilter || undefined,
          triage_result: triageFilter || undefined,
          stream_id: streamFilter || undefined,
          page,
          page_size: pageSize,
        }),
        getAlertStats(),
      ])
      setItems(listRes.items)
      setTotal(listRes.total)
      setStats(statsRes)
    } catch (e) {
      notice(e instanceof Error ? e.message : '加载告警失败', 'error')
    } finally {
      setLoading(false)
    }
  }, [statusFilter, triageFilter, streamFilter, page, pageSize, notice])

  useEffect(() => {
    if (!semanticActive) {
      loadData()
    }
  }, [loadData, semanticActive])

  const runSemanticSearch = async (e?: React.FormEvent) => {
    e?.preventDefault()
    const q = searchInput.trim()
    if (!q) {
      setSemanticActive(false)
      return
    }
    setSearching(true)
    try {
      const res = await searchAlertsSemantic({
        query: q,
        top_k: 48,
        stream_id: streamFilter || undefined,
        triage_result: triageFilter || undefined,
        status: statusFilter || undefined,
      })
      setItems(res.items)
      setTotal(res.total)
      setSemanticActive(true)
    } catch (err) {
      notice(err instanceof Error ? err.message : '语义检索失败', 'error')
    } finally {
      setSearching(false)
    }
  }

  const clearSearch = () => {
    setSearchInput('')
    setSemanticActive(false)
    setPage(1)
  }

  const openDetail = (alert: AlertRecord) => {
    setSelected(alert)
    setCorrectedLabel(alert.human_feedback?.corrected_label ?? '')
    setNote(alert.human_feedback?.note ?? '')
    setAddMemory(true)
    if (alert.evidence?.annotated) setEvidenceTab('annotated')
    else if (alert.evidence?.full) setEvidenceTab('full')
    else if (alert.evidence?.strip) setEvidenceTab('strip')
    else setEvidenceTab('crops')
  }

  const handleTriage = useCallback(
    async (
      alert: AlertRecord,
      verdict: 'confirmed' | 'false_positive' | 'ignored',
      extra?: { corrected_label?: string; note?: string; add_to_negative_memory?: boolean },
    ) => {
      setSubmitting(true)
      try {
        const updated = await triageAlert(alert.id, {
          verdict,
          corrected_label: extra?.corrected_label || undefined,
          note: extra?.note || undefined,
          add_to_negative_memory: extra?.add_to_negative_memory ?? true,
        })
        setItems((prev) => prev.map((it) => (it.id === updated.id ? updated : it)))
        setSelected((cur) => (cur?.id === updated.id ? updated : cur))
        const nextStats = await getAlertStats()
        setStats(nextStats)
        notice(
          verdict === 'false_positive'
            ? '已标记为误报，样本已沉淀至数据飞轮并更新防误报记忆'
            : verdict === 'confirmed'
              ? '已确认真警，样本已归档至数据飞轮'
              : '已忽略该条告警',
          'success',
        )
      } catch (err) {
        notice(err instanceof Error ? err.message : '处置失败', 'error')
      } finally {
        setSubmitting(false)
      }
    },
    [notice],
  )

  const handleBatch = async (verdict: 'confirmed' | 'false_positive' | 'ignored') => {
    const ids = Array.from(checkedIds)
    if (!ids.length) return
    try {
      const res = await batchTriageAlerts({ ids, verdict })
      setCheckedIds(new Set())
      notice(`已批量处置 ${res.updated} 条告警`, 'success')
      loadData()
    } catch (err) {
      notice(err instanceof Error ? err.message : '批量处置失败', 'error')
    }
  }

  // Keyboard shortcuts while detail drawer is open (1=confirm, 2=false_positive, 3=ignore)
  useEffect(() => {
    if (!selected) return
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || submitting) return
      if (e.key === '1') handleTriage(selected, 'confirmed', { corrected_label: correctedLabel, note })
      else if (e.key === '2')
        handleTriage(selected, 'false_positive', {
          corrected_label: correctedLabel,
          note,
          add_to_negative_memory: addMemory,
        })
      else if (e.key === '3') handleTriage(selected, 'ignored', { note })
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [selected, correctedLabel, note, addMemory, submitting, handleTriage])

  const toggleCheck = (id: string) => {
    setCheckedIds((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const primaryThumb = (a: AlertRecord) =>
    a.evidence?.annotated || a.evidence?.full || a.evidence?.strip || a.evidence?.crops?.[0]

  return (
    <div className="stack">
      {/* Funnel KPI strip */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))',
          gap: 12,
        }}
      >
        <div className="surface" style={{ padding: '14px 16px' }}>
          <div className="muted" style={{ fontSize: 12 }}>小模型初筛总量</div>
          <div style={{ fontSize: 24, fontWeight: 700, marginTop: 4 }}>
            {(stats?.screened ?? 0).toLocaleString()}
          </div>
          <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
            高置信直出 {stats?.direct_confirmed ?? 0} · 规则过滤 {stats?.rule_filtered ?? 0}
          </div>
        </div>
        <div className="surface" style={{ padding: '14px 16px' }}>
          <div className="muted" style={{ fontSize: 12 }}>VLM 大模型复核</div>
          <div style={{ fontSize: 24, fontWeight: 700, marginTop: 4 }}>
            {(stats?.vlm_reviewed ?? 0).toLocaleString()}
          </div>
          <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
            平均耗时 {stats?.avg_vlm_latency_ms ?? 0} ms · {(stats?.vlm_tokens_total ?? 0).toLocaleString()} tokens
          </div>
        </div>
        <div className="surface" style={{ padding: '14px 16px' }}>
          <div className="muted" style={{ fontSize: 12 }}>VLM 拦截误报（降误报率）</div>
          <div style={{ fontSize: 24, fontWeight: 700, marginTop: 4, color: 'var(--success, #10b981)' }}>
            {stats?.vlm_filtered ?? 0}{' '}
            <span style={{ fontSize: 14, fontWeight: 600 }}>
              ({stats?.false_positive_reduction_rate ?? 0}%)
            </span>
          </div>
          <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
            困难样本 {stats?.feedback_samples ?? 0}
          </div>
        </div>
        <div className="surface" style={{ padding: '14px 16px' }}>
          <div className="muted" style={{ fontSize: 12 }}>待人工复核处置</div>
          <div style={{ fontSize: 24, fontWeight: 700, marginTop: 4, color: (stats?.pending ?? 0) > 0 ? 'var(--warning, #f59e0b)' : undefined }}>
            {stats?.pending ?? 0}
          </div>
          <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
            人工确认 {stats?.human_confirmed ?? 0} · 人工误报 {stats?.human_false_positive ?? 0}
          </div>
        </div>
      </div>

      {/* Semantic Search ("以文搜告警") + Filters */}
      <section className="surface stack" style={{ gap: 12 }}>
        <form onSubmit={runSemanticSearch} className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
          <div style={{ position: 'relative', flex: '1 1 320px' }}>
            <Search
              size={15}
              style={{
                position: 'absolute',
                left: 11,
                top: '50%',
                transform: 'translateY(-50%)',
                color: 'var(--muted)',
              }}
            />
            <input
              type="text"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder="以文搜告警：输入自然语言场景描述，如「车间未戴安全帽」「夜间东门人员入侵」「烟火」…"
              style={{ width: '100%', paddingLeft: 34 }}
            />
          </div>
          <button type="submit" className="primary btn-sm" disabled={searching}>
            <Sparkles size={14} />
            {searching ? '语义检索中…' : '以文搜告警'}
          </button>
          {semanticActive && (
            <button type="button" className="ghost btn-sm" onClick={clearSearch}>
              <X size={14} />
              退出检索
            </button>
          )}
          <button
            type="button"
            className="ghost btn-sm"
            onClick={() => navigate('#flywheel')}
          >
            <Layers size={14} />
            数据飞轮 ({stats?.feedback_samples ?? 0})
          </button>
          <button type="button" className="ghost btn-sm" onClick={loadData}>
            <RefreshCw size={14} />
            刷新
          </button>
        </form>

        <div className="row-between" style={{ flexWrap: 'wrap', gap: 8 }}>
          <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
            <Filter size={14} className="muted" />
            {(
              [
                ['', '', '全部'],
                ['pending', '', '待人工处置'],
                ['', 'confirmed', 'VLM 确认真警'],
                ['', 'filtered', 'VLM 拦截误报'],
                ['', 'direct_confirmed', '高置信直出'],
                ['confirmed', '', '人工确认'],
                ['false_positive', '', '人工误报'],
              ] as const
            ).map(([st, tr, lbl]) => {
              const active = statusFilter === st && triageFilter === tr
              return (
                <button
                  key={lbl}
                  type="button"
                  className={active ? 'primary btn-sm' : 'ghost btn-sm'}
                  onClick={() => {
                    setStatusFilter(st)
                    setTriageFilter(tr)
                    setSemanticActive(false)
                    setPage(1)
                  }}
                >
                  {lbl}
                </button>
              )
            })}
          </div>

          <div className="row" style={{ gap: 8 }}>
            <select
              value={streamFilter}
              onChange={(e) => {
                setStreamFilter(e.target.value)
                setSemanticActive(false)
                setPage(1)
              }}
              style={{ minWidth: 150 }}
            >
              <option value="">全部视频流点位</option>
              {data.streams.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        {checkedIds.size > 0 && (
          <div
            className="row-between"
            style={{
              padding: '8px 12px',
              borderRadius: 8,
              background: 'rgba(61, 90, 254, 0.08)',
            }}
          >
            <span style={{ fontSize: 13 }}>已勾选 {checkedIds.size} 条告警</span>
            <div className="row" style={{ gap: 6 }}>
              <button
                type="button"
                className="btn-sm"
                onClick={() => handleBatch('confirmed')}
              >
                <CheckCircle2 size={14} /> 批量确认真警
              </button>
              <button
                type="button"
                className="btn-sm"
                onClick={() => handleBatch('false_positive')}
              >
                <ShieldCheck size={14} /> 批量标为误报
              </button>
              <button
                type="button"
                className="ghost btn-sm"
                onClick={() => handleBatch('ignored')}
              >
                批量忽略
              </button>
              <button
                type="button"
                className="ghost btn-sm"
                onClick={() => setCheckedIds(new Set())}
              >
                取消
              </button>
            </div>
          </div>
        )}
      </section>

      {/* Alert Cards Grid */}
      {loading ? (
        <section className="surface" style={{ padding: 40, textAlign: 'center' }}>
          <span className="muted">加载告警证据中…</span>
        </section>
      ) : items.length === 0 ? (
        <section className="surface">
          <Empty
            title={semanticActive ? '未检索到匹配的告警事件' : '暂无视觉告警记录'}
            action={
              <button
                type="button"
                className="primary btn-sm"
                onClick={() => navigate('#streams')}
              >
                前往视频流
              </button>
            }
          />
        </section>
      ) : (
        <>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(300px, 1fr))',
              gap: 14,
            }}
          >
            {items.map((a) => {
              const tMeta = TRIAGE_BADGE[a.triage_result] ?? TRIAGE_BADGE.screened
              const sMeta = STATUS_BADGE[a.status] ?? STATUS_BADGE.pending
              const checked = checkedIds.has(a.id)
              const labels = Array.from(
                new Set((a.small_model.detections ?? []).map((d) => localizeLabel(d.label))),
              ).slice(0, 3)

              return (
                <article
                  key={a.id}
                  className="surface"
                  style={{
                    padding: 0,
                    overflow: 'hidden',
                    display: 'flex',
                    flexDirection: 'column',
                    border: checked ? '1.5px solid var(--accent, #3d5afe)' : undefined,
                  }}
                >
                  <div
                    style={{ position: 'relative', height: 172, cursor: 'pointer' }}
                    onClick={() => openDetail(a)}
                  >
                    <EvidenceImg
                      src={primaryThumb(a)}
                      alt={a.stream_name || a.pipeline_id}
                      style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
                    />
                    <label
                      onClick={(e) => e.stopPropagation()}
                      style={{
                        position: 'absolute',
                        top: 8,
                        left: 8,
                        background: 'rgba(15,23,42,0.72)',
                        borderRadius: 6,
                        padding: '3px 6px',
                        display: 'flex',
                        alignItems: 'center',
                      }}
                    >
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleCheck(a.id)}
                      />
                    </label>
                    <div
                      style={{
                        position: 'absolute',
                        top: 8,
                        right: 8,
                        display: 'flex',
                        gap: 4,
                      }}
                    >
                      <Badge tone={tMeta.tone}>{tMeta.label}</Badge>
                    </div>
                    {a.evidence?.strip && (
                      <span
                        style={{
                          position: 'absolute',
                          bottom: 8,
                          left: 8,
                          fontSize: 11,
                          padding: '2px 7px',
                          borderRadius: 999,
                          background: 'rgba(15,23,42,0.78)',
                          color: '#f8fafc',
                        }}
                      >
                        含 3 帧时序
                      </span>
                    )}
                    {a.search_score !== undefined && (
                      <span
                        style={{
                          position: 'absolute',
                          bottom: 8,
                          right: 8,
                          fontSize: 11,
                          padding: '2px 7px',
                          borderRadius: 999,
                          background: 'rgba(61,90,254,0.88)',
                          color: '#fff',
                        }}
                      >
                        语义匹配
                      </span>
                    )}
                  </div>

                  <div style={{ padding: '12px 14px', display: 'flex', flexDirection: 'column', gap: 8, flex: 1 }}>
                    <div className="row-between" style={{ gap: 6 }}>
                      <strong style={{ fontSize: 14, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {a.stream_name || a.pipeline_id}
                      </strong>
                      <span className="muted" style={{ fontSize: 11, whiteSpace: 'nowrap' }}>
                        {relativeTime(a.created)}
                      </span>
                    </div>

                    <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                      <Badge tone={sMeta.tone}>{sMeta.label}</Badge>
                      {a.trigger_route && ROUTE_LABEL[a.trigger_route] && (
                        <Badge tone="neutral">{ROUTE_LABEL[a.trigger_route]}</Badge>
                      )}
                      <span className="muted" style={{ fontSize: 12 }}>
                        小模型 {(a.small_model.score * 100).toFixed(0)}%
                        {typeof a.fused_score === 'number'
                          ? ` · 融合 ${(a.fused_score * 100).toFixed(0)}%`
                          : ''}
                        {labels.length > 0 ? ` · ${labels.join('/')}` : ''}
                      </span>
                    </div>

                    <p
                      style={{
                        margin: 0,
                        fontSize: 12.5,
                        lineHeight: 1.5,
                        color: 'var(--text-secondary, var(--muted))',
                        display: '-webkit-box',
                        WebkitLineClamp: 2,
                        WebkitBoxOrient: 'vertical',
                        overflow: 'hidden',
                        minHeight: 37,
                      }}
                    >
                      {a.vlm_review?.description || a.answer || '小模型检测触发，点击查看详情'}
                    </p>

                    <div className="row-between" style={{ marginTop: 'auto', paddingTop: 6, borderTop: '1px solid var(--line)' }}>
                      <div className="row" style={{ gap: 4 }}>
                        <button
                          type="button"
                          className="ghost btn-sm"
                          title="确认真警"
                          onClick={() => handleTriage(a, 'confirmed')}
                        >
                          <ShieldAlert size={13} /> 真警
                        </button>
                        <button
                          type="button"
                          className="ghost btn-sm"
                          title="标为误报并加入防误报记忆"
                          onClick={() => handleTriage(a, 'false_positive')}
                        >
                          <XCircle size={13} /> 误报
                        </button>
                      </div>
                      <button
                        type="button"
                        className="ghost btn-sm"
                        onClick={() => openDetail(a)}
                      >
                        <Eye size={13} /> 详情
                      </button>
                    </div>
                  </div>
                </article>
              )
            })}
          </div>

          {!semanticActive && (
            <Pagination
              total={total}
              page={page}
              pageSize={pageSize}
              onPageChange={setPage}
              onPageSizeChange={(sz) => {
                setPageSize(sz)
                setPage(1)
              }}
            />
          )}
        </>
      )}

      {/* Detail Triage Drawer */}
      {selected && (
      <Drawer
        title={`告警复核 · ${selected.stream_name || selected.pipeline_id}`}
        close={() => setSelected(null)}
      >
          <div className="stack" style={{ gap: 14 }}>
            <div className="row-between">
              <div className="row" style={{ gap: 6 }}>
                <Badge tone={(TRIAGE_BADGE[selected.triage_result] ?? TRIAGE_BADGE.screened).tone}>
                  {(TRIAGE_BADGE[selected.triage_result] ?? TRIAGE_BADGE.screened).label}
                </Badge>
                <Badge tone={(STATUS_BADGE[selected.status] ?? STATUS_BADGE.pending).tone}>
                  {(STATUS_BADGE[selected.status] ?? STATUS_BADGE.pending).label}
                </Badge>
              </div>
              <span className="muted" style={{ fontSize: 12 }}>
                {time(selected.created)}
              </span>
            </div>

            {/* Evidence Viewer Tabs */}
            <div className="tabs" role="tablist">
              {selected.evidence?.annotated && (
                <button
                  type="button"
                  role="tab"
                  className="tab-btn"
                  aria-selected={evidenceTab === 'annotated'}
                  onClick={() => setEvidenceTab('annotated')}
                >
                  标注框图
                </button>
              )}
              {selected.evidence?.full && (
                <button
                  type="button"
                  role="tab"
                  className="tab-btn"
                  aria-selected={evidenceTab === 'full'}
                  onClick={() => setEvidenceTab('full')}
                >
                  全景原图
                </button>
              )}
              {selected.evidence?.strip && (
                <button
                  type="button"
                  role="tab"
                  className="tab-btn"
                  aria-selected={evidenceTab === 'strip'}
                  onClick={() => setEvidenceTab('strip')}
                >
                  时序 3 帧
                </button>
              )}
              {(selected.evidence?.crops?.length ?? 0) > 0 && (
                <button
                  type="button"
                  role="tab"
                  className="tab-btn"
                  aria-selected={evidenceTab === 'crops'}
                  onClick={() => setEvidenceTab('crops')}
                >
                  目标特写 ({selected.evidence?.crops?.length})
                </button>
              )}
            </div>

            {evidenceTab === 'crops' ? (
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 8 }}>
                {(selected.evidence?.crops ?? []).map((url, idx) => (
                  <EvidenceImg
                    key={url}
                    src={url}
                    alt={`目标特写 ${idx + 1}`}
                    style={{ width: '100%', height: 160, objectFit: 'contain', borderRadius: 8, background: '#0f172a' }}
                  />
                ))}
              </div>
            ) : (
              <EvidenceImg
                src={
                  evidenceTab === 'annotated'
                    ? selected.evidence?.annotated
                    : evidenceTab === 'strip'
                      ? selected.evidence?.strip
                      : selected.evidence?.full
                }
                alt="证据画面"
                style={{ width: '100%', maxHeight: 320, objectFit: 'contain', borderRadius: 10, background: '#0f172a' }}
              />
            )}

            {/* Small model vs VLM comparison */}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <div className="surface" style={{ padding: 12 }}>
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 6 }}>小模型初筛</div>
                <div style={{ fontSize: 12.5 }} className="stack">
                  {selected.analysis_mode && (
                    <div>模式：{MODE_LABEL[selected.analysis_mode] ?? selected.analysis_mode}</div>
                  )}
                  {selected.engine && <div>引擎：{selected.engine}</div>}
                  <div>
                    插件/算法：
                    {selected.active_plugins && selected.active_plugins.length > 0
                      ? selected.active_plugins.join('、')
                      : selected.small_model.algorithm_id || '零样本巡检'}
                  </div>
                  {selected.trigger_route && (
                    <div>路由：{ROUTE_LABEL[selected.trigger_route] ?? selected.trigger_route}</div>
                  )}
                  {selected.decision_mode && (
                    <div>
                      融合：{DECISION_LABEL[selected.decision_mode] ?? selected.decision_mode}
                      {typeof selected.fused_score === 'number'
                        ? ` (${(selected.fused_score * 100).toFixed(1)}%)`
                        : ''}
                    </div>
                  )}
                  <div>最高置信度：{(selected.small_model.score * 100).toFixed(1)}%</div>
                  <div>目标数：{selected.small_model.detection_count}</div>
                  {(selected.small_model.detections ?? []).slice(0, 5).map((d, i) => (
                    <div key={i} className="muted" style={{ fontSize: 12 }}>
                      #{d.track_id ?? i + 1} {localizeLabel(d.label)} ({((d.score ?? 0) * 100).toFixed(0)}%)
                      {d.dwell_sec ? ` · 停留 ${d.dwell_sec}s` : ''}
                    </div>
                  ))}
                </div>
              </div>
              <div className="surface" style={{ padding: 12 }}>
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 6 }}>大模型复核 (VLM)</div>
                {selected.vlm_review ? (
                  <div style={{ fontSize: 12.5 }} className="stack">
                    <div>模型：{selected.vlm_review.model}</div>
                    <div>
                      结论：{selected.vlm_review.confirmed ? '确认为真实异常' : '判定为误报干扰'}
                    </div>
                    <div>
                      耗时：{selected.vlm_review.latency_ms} ms · Tokens：
                      {selected.vlm_review.input_tokens + selected.vlm_review.output_tokens}
                    </div>
                    <div style={{ lineHeight: 1.5 }}>{selected.vlm_review.description}</div>
                    {selected.vlm_review.reason && (
                      <div className="muted" style={{ fontSize: 12 }}>
                        理由：{selected.vlm_review.reason}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="muted" style={{ fontSize: 12 }}>本次未调用 VLM（规则直出或过滤）</div>
                )}
              </div>
            </div>

            {selected.answer && (
              <div className="surface" style={{ padding: 12 }}>
                <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 4 }}>研判处置建议</div>
                <div style={{ fontSize: 12.5, whiteSpace: 'pre-wrap', lineHeight: 1.55 }}>
                  {selected.answer}
                </div>
              </div>
            )}

            {/* Human Triage & Data Flywheel feedback */}
            <div className="surface stack" style={{ padding: 14, gap: 10 }}>
              <div className="row-between">
                <strong style={{ fontSize: 13 }}>人工复核与数据飞轮反馈</strong>
                <span className="muted" style={{ fontSize: 11 }}>快捷键：1 真警 · 2 误报 · 3 忽略</span>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                <label className="field">
                  <span>修正目标类别（可选）</span>
                  <input
                    value={correctedLabel}
                    onChange={(e) => setCorrectedLabel(e.target.value)}
                    placeholder="如 person / no_helmet / smoke"
                  />
                </label>
                <label className="field">
                  <span>复核说明 / 防误报规则（可选）</span>
                  <input
                    value={note}
                    onChange={(e) => setNote(e.target.value)}
                    placeholder="如：右下角树影摇晃属误报"
                  />
                </label>
              </div>
              <label className="row" style={{ gap: 8, fontSize: 12.5 }}>
                <input
                  type="checkbox"
                  checked={addMemory}
                  onChange={(e) => setAddMemory(e.target.checked)}
                />
                <span>标记误报时自动写入防误报提示记忆</span>
              </label>
              <div className="row" style={{ gap: 8 }}>
                <button
                  type="button"
                  className="primary btn-sm"
                  disabled={submitting}
                  onClick={() =>
                    handleTriage(selected, 'confirmed', {
                      corrected_label: correctedLabel,
                      note,
                    })
                  }
                >
                  <CheckCircle2 size={14} /> 确认真警 (1)
                </button>
                <button
                  type="button"
                  className="btn-sm"
                  disabled={submitting}
                  onClick={() =>
                    handleTriage(selected, 'false_positive', {
                      corrected_label: correctedLabel,
                      note,
                      add_to_negative_memory: addMemory,
                    })
                  }
                >
                  <ShieldCheck size={14} /> 标记误报并反哺 (2)
                </button>
                <button
                  type="button"
                  className="ghost btn-sm"
                  disabled={submitting}
                  onClick={() => handleTriage(selected, 'ignored', { note })}
                >
                  忽略 (3)
                </button>
              </div>
            </div>
          </div>
      </Drawer>
      )}
    </div>
  )
}
